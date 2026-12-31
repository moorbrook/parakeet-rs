#include "include/ParakeetRnntKernels.h"

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static atomic_int parakeet_rnnt_recording_flag = 0;

void parakeet_rnnt_set_recording(int recording)
{
    atomic_store_explicit(&parakeet_rnnt_recording_flag, recording, memory_order_relaxed);
}

int parakeet_rnnt_recording(void)
{
    return atomic_load_explicit(&parakeet_rnnt_recording_flag, memory_order_relaxed);
}

// MARK: - Persistent lightweight worker pool

#define PARAKEET_MAX_WORKERS 7
#define PARAKEET_STACK_COLUMNS 2048
#define PARAKEET_STACK_SEGMENTS 16
#define PARAKEET_SPIN_LIMIT 8000
#define PARAKEET_CACHELINE 128

typedef void (*parakeet_job_fn)(void *ctx, size_t rowBegin, size_t rowEnd);

typedef struct __attribute__((aligned(PARAKEET_CACHELINE))) {
    atomic_uint_fast64_t done_gen;
    uint64_t init_gen;
    pthread_t thread;
} parakeet_worker_slot_t;

typedef struct {
    pthread_mutex_t dispatch_lock;
    pthread_mutex_t wake_lock;
    pthread_cond_t wake_cond;
    size_t spawned;

    // Read-mostly job header on its own 128-byte cache line so workers reading
    // job metadata never contend with completion writes.
    struct __attribute__((aligned(PARAKEET_CACHELINE))) {
        atomic_uint_fast64_t generation;
        atomic_uint_fast64_t wake_epoch;
        atomic_size_t session_depth;
        atomic_size_t parked_count;
        parakeet_job_fn fn;
        void *ctx;
        size_t total_rows;
        size_t active_threads;
    } job;

    // One 128-byte cache line per worker: eliminates atomic RMW contention on completion.
    parakeet_worker_slot_t workers[PARAKEET_MAX_WORKERS];
} parakeet_pool_t;

static parakeet_pool_t g_pool;
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

static void pool_init_once(void)
{
    pthread_mutex_init(&g_pool.dispatch_lock, NULL);
    pthread_mutex_init(&g_pool.wake_lock, NULL);
    pthread_cond_init(&g_pool.wake_cond, NULL);
    g_pool.spawned = 0;
    atomic_init(&g_pool.job.generation, 0);
    atomic_init(&g_pool.job.wake_epoch, 0);
    atomic_init(&g_pool.job.session_depth, 0);
    atomic_init(&g_pool.job.parked_count, 0);
    for (size_t i = 0; i < PARAKEET_MAX_WORKERS; i++) {
        atomic_init(&g_pool.workers[i].done_gen, 0);
        g_pool.workers[i].init_gen = 0;
    }
}

static inline void cpu_relax(void)
{
    __asm__ volatile("yield" ::: "memory");
}

static void *pool_worker_main(void *arg)
{
    const size_t worker_id = (size_t)(uintptr_t)arg; // 1 .. PARAKEET_MAX_WORKERS
    parakeet_worker_slot_t *slot = &g_pool.workers[worker_id - 1];
    uint64_t seen_gen = slot->init_gen;
    uint64_t seen_wake = atomic_load_explicit(&g_pool.job.wake_epoch, memory_order_acquire);

    for (;;) {
        uint64_t gen = atomic_load_explicit(&g_pool.job.generation, memory_order_acquire);
        if (gen == seen_gen) {
            if (atomic_load_explicit(&g_pool.job.session_depth, memory_order_acquire) > 0) {
                for (int spin = 0; spin < PARAKEET_SPIN_LIMIT; spin++) {
                    gen = atomic_load_explicit(&g_pool.job.generation, memory_order_acquire);
                    if (gen != seen_gen) {
                        break;
                    }
                    if (atomic_load_explicit(&g_pool.job.session_depth, memory_order_relaxed) == 0) {
                        break;
                    }
                    cpu_relax();
                }
            }
            if (gen == seen_gen) {
                pthread_mutex_lock(&g_pool.wake_lock);
                atomic_fetch_add_explicit(&g_pool.job.parked_count, 1, memory_order_seq_cst);
                uint64_t wake = seen_wake;
                for (;;) {
                    gen = atomic_load_explicit(&g_pool.job.generation, memory_order_seq_cst);
                    wake = atomic_load_explicit(&g_pool.job.wake_epoch, memory_order_seq_cst);
                    if (gen != seen_gen || wake != seen_wake) {
                        break;
                    }
                    pthread_cond_wait(&g_pool.wake_cond, &g_pool.wake_lock);
                }
                seen_wake = wake;
                atomic_fetch_sub_explicit(&g_pool.job.parked_count, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_pool.wake_lock);
                if (gen == seen_gen) {
                    continue;
                }
            }
        }

        seen_gen = gen;
        const size_t n_threads = g_pool.job.active_threads;
        if (worker_id < n_threads) {
            const size_t total = g_pool.job.total_rows;
            const size_t stride = (total + n_threads - 1) / n_threads;
            const size_t start = worker_id * stride;
            if (start < total) {
                size_t end = start + stride;
                if (end > total) {
                    end = total;
                }
                g_pool.job.fn(g_pool.job.ctx, start, end);
            }
        }
        atomic_store_explicit(&slot->done_gen, gen, memory_order_release);
    }
    return NULL;
}

static void pool_ensure_workers_locked(size_t needed_workers)
{
    if (needed_workers > PARAKEET_MAX_WORKERS) {
        needed_workers = PARAKEET_MAX_WORKERS;
    }
    const uint64_t cur_gen = atomic_load_explicit(&g_pool.job.generation, memory_order_relaxed);
    while (g_pool.spawned < needed_workers) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
        size_t idx = g_pool.spawned;
        g_pool.workers[idx].init_gen = cur_gen;
        atomic_store_explicit(&g_pool.workers[idx].done_gen, cur_gen, memory_order_relaxed);
        if (pthread_create(
                &g_pool.workers[idx].thread,
                &attr,
                pool_worker_main,
                (void *)(uintptr_t)(idx + 1)) == 0) {
            g_pool.spawned++;
        } else {
            pthread_attr_destroy(&attr);
            break;
        }
        pthread_attr_destroy(&attr);
    }
}

void parakeet_rnnt_pool_enter(size_t threads)
{
    pthread_once(&g_pool_once, pool_init_once);
    if (threads > 1) {
        pthread_mutex_lock(&g_pool.dispatch_lock);
        pool_ensure_workers_locked(threads - 1);
        pthread_mutex_unlock(&g_pool.dispatch_lock);
    }
    atomic_fetch_add_explicit(&g_pool.job.session_depth, 1, memory_order_seq_cst);
    // Pre-wake parked workers in parallel with projectEncoder() so the first
    // matvec hits spinning workers with zero kernel wakeup delay.
    atomic_fetch_add_explicit(&g_pool.job.wake_epoch, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_pool.job.parked_count, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.wake_lock);
        pthread_cond_broadcast(&g_pool.wake_cond);
        pthread_mutex_unlock(&g_pool.wake_lock);
    }
}

void parakeet_rnnt_pool_leave(void)
{
    pthread_once(&g_pool_once, pool_init_once);
    size_t prev = atomic_load_explicit(&g_pool.job.session_depth, memory_order_relaxed);
    while (prev > 0 &&
           !atomic_compare_exchange_weak_explicit(
               &g_pool.job.session_depth, &prev, prev - 1,
               memory_order_release, memory_order_relaxed)) {
    }
}

static void pool_run(parakeet_job_fn fn, void *ctx, size_t total_rows, size_t threads)
{
    if (total_rows == 0) {
        return;
    }
    if (threads <= 1 || total_rows < threads) {
        fn(ctx, 0, total_rows);
        return;
    }
    pthread_once(&g_pool_once, pool_init_once);
    if (threads > PARAKEET_MAX_WORKERS + 1) {
        threads = PARAKEET_MAX_WORKERS + 1;
    }

    pthread_mutex_lock(&g_pool.dispatch_lock);
    pool_ensure_workers_locked(threads - 1);
    size_t actual_threads = g_pool.spawned + 1;
    if (actual_threads > threads) {
        actual_threads = threads;
    }
    if (actual_threads <= 1) {
        pthread_mutex_unlock(&g_pool.dispatch_lock);
        fn(ctx, 0, total_rows);
        return;
    }

    const size_t total_workers = g_pool.spawned;
    g_pool.job.fn = fn;
    g_pool.job.ctx = ctx;
    g_pool.job.total_rows = total_rows;
    g_pool.job.active_threads = actual_threads;

    const uint64_t next_gen =
        atomic_fetch_add_explicit(&g_pool.job.generation, 1, memory_order_seq_cst) + 1;
    if (atomic_load_explicit(&g_pool.job.parked_count, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.wake_lock);
        pthread_cond_broadcast(&g_pool.wake_cond);
        pthread_mutex_unlock(&g_pool.wake_lock);
    }

    const size_t stride = (total_rows + actual_threads - 1) / actual_threads;
    const size_t end0 = stride < total_rows ? stride : total_rows;
    fn(ctx, 0, end0);

    for (size_t w = 0; w < total_workers; w++) {
        while (atomic_load_explicit(&g_pool.workers[w].done_gen, memory_order_acquire) < next_gen) {
            cpu_relax();
        }
    }
    pthread_mutex_unlock(&g_pool.dispatch_lock);
}

// MARK: - Per-segment symmetric INT8 (SDOT) 4-row unrolled matvec

void parakeet_rnnt_quantize_matrix_q8(
    const unsigned short *matrixFp16,
    int8_t *outQ8,
    float *outScales,
    size_t rows,
    size_t columns,
    size_t segmentCols)
{
    if (rows == 0 || columns == 0 || segmentCols == 0 || columns % segmentCols != 0) {
        return;
    }
    const __fp16 *src = (const __fp16 *)matrixFp16;
    const size_t segments = columns / segmentCols;
    for (size_t r = 0; r < rows; r++) {
        const __fp16 *rowPtr = src + r * columns;
        int8_t *dstRow = outQ8 + r * columns;
        for (size_t s = 0; s < segments; s++) {
            const __fp16 *segPtr = rowPtr + s * segmentCols;
            int8_t *dstSeg = dstRow + s * segmentCols;
            float maxAbs = 0.0f;
            for (size_t c = 0; c < segmentCols; c++) {
                float v = fabsf((float)segPtr[c]);
                if (v > maxAbs) {
                    maxAbs = v;
                }
            }
            if (maxAbs == 0.0f) {
                outScales[r * segments + s] = 0.0f;
                memset(dstSeg, 0, segmentCols);
                continue;
            }
            const float scale = maxAbs / 127.0f;
            const float invScale = 127.0f / maxAbs;
            outScales[r * segments + s] = scale;
            for (size_t c = 0; c < segmentCols; c++) {
                float q = rintf((float)segPtr[c] * invScale);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                dstSeg[c] = (int8_t)q;
            }
        }
    }
}

static inline void quantize_vector_segments(
    const float *vector,
    int8_t *qVec,
    float *segScales,
    size_t columns,
    size_t segmentCols)
{
    const size_t segments = columns / segmentCols;
    for (size_t s = 0; s < segments; s++) {
        const float *src = vector + s * segmentCols;
        int8_t *dst = qVec + s * segmentCols;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        size_t c = 0;
        for (; c + 16 <= segmentCols; c += 16) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + c)));
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + c + 4)));
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + c + 8)));
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + c + 12)));
        }
        float maxAbs = vmaxvq_f32(vmax);
        for (; c < segmentCols; c++) {
            float v = fabsf(src[c]);
            if (v > maxAbs) maxAbs = v;
        }
        if (maxAbs == 0.0f) {
            segScales[s] = 0.0f;
            memset(dst, 0, segmentCols);
            continue;
        }
        segScales[s] = maxAbs / 127.0f;
        const float inv = 127.0f / maxAbs;
        const float32x4_t vinv = vdupq_n_f32(inv);
        c = 0;
        for (; c + 16 <= segmentCols; c += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 12), vinv));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(dst + c, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
        for (; c < segmentCols; c++) {
            float q = rintf(src[c] * inv);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            dst[c] = (int8_t)q;
        }
    }
}

typedef struct {
    const int8_t *weights;
    const float *rowScales;
    const int8_t *qVec;
    const float *xScales;
    const float *bias;
    float *out;
    size_t columns;
    size_t segmentCols;
    size_t segments;
} q8_job_ctx_t;

__attribute__((target("arch=armv8.4-a+dotprod+fp16fml")))
static void q8_job_worker(void *raw, size_t rowBegin, size_t rowEnd)
{
    const q8_job_ctx_t *ctx = (const q8_job_ctx_t *)raw;
    const int8_t *weights = ctx->weights;
    const float *rowScales = ctx->rowScales;
    const int8_t *qVec = ctx->qVec;
    const float *xScales = ctx->xScales;
    const float *bias = ctx->bias;
    float *out = ctx->out;
    const size_t columns = ctx->columns;
    const size_t segCols = ctx->segmentCols;
    const size_t segments = ctx->segments;

    size_t row = rowBegin;
    for (; row + 4 <= rowEnd; row += 4) {
        const int8_t *w0 = weights + row * columns;
        const int8_t *w1 = w0 + columns;
        const int8_t *w2 = w1 + columns;
        const int8_t *w3 = w2 + columns;

        float f0 = bias[row];
        float f1 = bias[row + 1];
        float f2 = bias[row + 2];
        float f3 = bias[row + 3];

        for (size_t s = 0; s < segments; s++) {
            const float xs = xScales[s];
            if (xs == 0.0f) {
                continue;
            }
            const size_t off = s * segCols;
            const int8_t *xp = qVec + off;
            const int8_t *r0 = w0 + off;
            const int8_t *r1 = w1 + off;
            const int8_t *r2 = w2 + off;
            const int8_t *r3 = w3 + off;

            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t b0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0);
            int32x4_t b1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0);
            int32x4_t b2 = vdupq_n_s32(0);
            int32x4_t a3 = vdupq_n_s32(0);
            int32x4_t b3 = vdupq_n_s32(0);

            size_t c = 0;
            for (; c + 32 <= segCols; c += 32) {
                int8x16_t x0 = vld1q_s8(xp + c);
                int8x16_t x1 = vld1q_s8(xp + c + 16);

                a0 = vdotq_s32(a0, vld1q_s8(r0 + c), x0);
                b0 = vdotq_s32(b0, vld1q_s8(r0 + c + 16), x1);

                a1 = vdotq_s32(a1, vld1q_s8(r1 + c), x0);
                b1 = vdotq_s32(b1, vld1q_s8(r1 + c + 16), x1);

                a2 = vdotq_s32(a2, vld1q_s8(r2 + c), x0);
                b2 = vdotq_s32(b2, vld1q_s8(r2 + c + 16), x1);

                a3 = vdotq_s32(a3, vld1q_s8(r3 + c), x0);
                b3 = vdotq_s32(b3, vld1q_s8(r3 + c + 16), x1);
            }
            for (; c + 16 <= segCols; c += 16) {
                int8x16_t x0 = vld1q_s8(xp + c);
                a0 = vdotq_s32(a0, vld1q_s8(r0 + c), x0);
                a1 = vdotq_s32(a1, vld1q_s8(r1 + c), x0);
                a2 = vdotq_s32(a2, vld1q_s8(r2 + c), x0);
                a3 = vdotq_s32(a3, vld1q_s8(r3 + c), x0);
            }
            int32_t t0 = vaddvq_s32(vaddq_s32(a0, b0));
            int32_t t1 = vaddvq_s32(vaddq_s32(a1, b1));
            int32_t t2 = vaddvq_s32(vaddq_s32(a2, b2));
            int32_t t3 = vaddvq_s32(vaddq_s32(a3, b3));
            for (; c < segCols; c++) {
                int32_t xv = xp[c];
                t0 += (int32_t)r0[c] * xv;
                t1 += (int32_t)r1[c] * xv;
                t2 += (int32_t)r2[c] * xv;
                t3 += (int32_t)r3[c] * xv;
            }

            f0 += (float)t0 * (rowScales[row * segments + s] * xs);
            f1 += (float)t1 * (rowScales[(row + 1) * segments + s] * xs);
            f2 += (float)t2 * (rowScales[(row + 2) * segments + s] * xs);
            f3 += (float)t3 * (rowScales[(row + 3) * segments + s] * xs);
        }
        out[row] = (float)(__fp16)f0;
        out[row + 1] = (float)(__fp16)f1;
        out[row + 2] = (float)(__fp16)f2;
        out[row + 3] = (float)(__fp16)f3;
    }

    for (; row < rowEnd; row++) {
        const int8_t *w0 = weights + row * columns;
        float f0 = bias[row];
        for (size_t s = 0; s < segments; s++) {
            const float xs = xScales[s];
            if (xs == 0.0f) {
                continue;
            }
            const size_t off = s * segCols;
            const int8_t *xp = qVec + off;
            const int8_t *r0 = w0 + off;
            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t b0 = vdupq_n_s32(0);
            size_t c = 0;
            for (; c + 32 <= segCols; c += 32) {
                a0 = vdotq_s32(a0, vld1q_s8(r0 + c), vld1q_s8(xp + c));
                b0 = vdotq_s32(b0, vld1q_s8(r0 + c + 16), vld1q_s8(xp + c + 16));
            }
            for (; c + 16 <= segCols; c += 16) {
                a0 = vdotq_s32(a0, vld1q_s8(r0 + c), vld1q_s8(xp + c));
            }
            int32_t t0 = vaddvq_s32(vaddq_s32(a0, b0));
            for (; c < segCols; c++) {
                t0 += (int32_t)r0[c] * (int32_t)xp[c];
            }
            f0 += (float)t0 * (rowScales[row * segments + s] * xs);
        }
        out[row] = (float)(__fp16)f0;
    }
}

__attribute__((target("arch=armv8.4-a+dotprod+fp16fml")))
void parakeet_rnnt_matvec_q8_parallel(
    const int8_t *matrixQ8,
    const float *rowScales,
    const float *vector,
    const float *bias,
    float *out,
    size_t rows,
    size_t columns,
    size_t segmentCols,
    size_t threads)
{
    if (rows == 0 || columns == 0 || segmentCols == 0 || columns % segmentCols != 0) {
        return;
    }
    const size_t segments = columns / segmentCols;
    int8_t stackQVec[PARAKEET_STACK_COLUMNS];
    float stackScales[PARAKEET_STACK_SEGMENTS];
    int8_t *qVec = columns <= PARAKEET_STACK_COLUMNS ? stackQVec : (int8_t *)malloc(columns);
    float *xScales =
        segments <= PARAKEET_STACK_SEGMENTS ? stackScales : (float *)malloc(segments * sizeof(float));
    if (qVec == NULL || xScales == NULL) {
        if (qVec != stackQVec) free(qVec);
        if (xScales != stackScales) free(xScales);
        abort();
    }

    quantize_vector_segments(vector, qVec, xScales, columns, segmentCols);
    q8_job_ctx_t ctx = {
        .weights = matrixQ8,
        .rowScales = rowScales,
        .qVec = qVec,
        .xScales = xScales,
        .bias = bias,
        .out = out,
        .columns = columns,
        .segmentCols = segmentCols,
        .segments = segments,
    };
    pool_run(q8_job_worker, &ctx, rows, threads);

    if (qVec != stackQVec) free(qVec);
    if (xScales != stackScales) free(xScales);
}

// MARK: - Fused joint decision

__attribute__((target("arch=armv8.4-a+dotprod+fp16fml")))
int32_t parakeet_rnnt_joint_decide_q8(
    const float *encProj,
    const float *decProj,
    const int8_t *matrixQ8,
    const float *rowScales,
    const float *outputBias,
    float *logitsOut,
    size_t vocabulary,
    size_t decoderDim,
    int32_t blankIndex,
    const int32_t *biasTokens,
    const float *biasBoosts,
    size_t biasCount,
    size_t threads,
    float *outMaxLogit)
{
    if (vocabulary == 0 || decoderDim == 0) {
        if (outMaxLogit != NULL) {
            *outMaxLogit = 0.0f;
        }
        return blankIndex;
    }
    float stackActivated[PARAKEET_STACK_COLUMNS];
    int8_t stackQVec[PARAKEET_STACK_COLUMNS];
    float *activated =
        decoderDim <= PARAKEET_STACK_COLUMNS ? stackActivated : (float *)malloc(decoderDim * sizeof(float));
    int8_t *qVec = decoderDim <= PARAKEET_STACK_COLUMNS ? stackQVec : (int8_t *)malloc(decoderDim);
    if (activated == NULL || qVec == NULL) {
        if (activated != stackActivated) free(activated);
        if (qVec != stackQVec) free(qVec);
        abort();
    }

    // Fused: activated = relu(fp16(encProj + decProj)), tracking maxAbs simultaneously.
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t vmax = zero;
    size_t i = 0;
    for (; i + 8 <= decoderDim; i += 8) {
        float32x4_t s0 = vaddq_f32(vld1q_f32(encProj + i), vld1q_f32(decProj + i));
        float32x4_t s1 = vaddq_f32(vld1q_f32(encProj + i + 4), vld1q_f32(decProj + i + 4));
        float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(s0), s1);
        float32x4_t r0 = vmaxq_f32(vcvt_f32_f16(vget_low_f16(h)), zero);
        float32x4_t r1 = vmaxq_f32(vcvt_high_f32_f16(h), zero);
        vst1q_f32(activated + i, r0);
        vst1q_f32(activated + i + 4, r1);
        vmax = vmaxq_f32(vmax, vmaxq_f32(r0, r1));
    }
    float maxAbs = vmaxvq_f32(vmax);
    for (; i < decoderDim; i++) {
        float v = (float)(__fp16)(encProj[i] + decProj[i]);
        if (v < 0.0f) v = 0.0f;
        activated[i] = v;
        if (v > maxAbs) maxAbs = v;
    }

    float xScale = 0.0f;
    if (maxAbs > 0.0f) {
        xScale = maxAbs / 127.0f;
        const float inv = 127.0f / maxAbs;
        const float32x4_t vinv = vdupq_n_f32(inv);
        size_t c = 0;
        for (; c + 16 <= decoderDim; c += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(activated + c), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(activated + c + 4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(activated + c + 8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(activated + c + 12), vinv));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qVec + c, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
        for (; c < decoderDim; c++) {
            float q = rintf(activated[c] * inv);
            if (q > 127.0f) q = 127.0f;
            qVec[c] = (int8_t)q;
        }
    } else {
        memset(qVec, 0, decoderDim);
    }

    q8_job_ctx_t ctx = {
        .weights = matrixQ8,
        .rowScales = rowScales,
        .qVec = qVec,
        .xScales = &xScale,
        .bias = outputBias,
        .out = logitsOut,
        .columns = decoderDim,
        .segmentCols = decoderDim,
        .segments = 1,
    };
    pool_run(q8_job_worker, &ctx, vocabulary, threads);

    if (activated != stackActivated) free(activated);
    if (qVec != stackQVec) free(qVec);

    for (size_t b = 0; b < biasCount; b++) {
        int32_t tok = biasTokens[b];
        if (tok >= 0 && (size_t)tok < vocabulary) {
            logitsOut[tok] += biasBoosts[b];
        }
    }

    // First-index-wins argmax (matches `ios17.reduce_argmax`).
    float best = -3.40282347e+38f;
    int32_t token = 0;
    for (size_t v = 0; v < vocabulary; v++) {
        float val = logitsOut[v];
        if (val > best) {
            best = val;
            token = (int32_t)v;
        }
    }

    for (size_t b = 0; b < biasCount; b++) {
        int32_t tok = biasTokens[b];
        if (tok >= 0 && (size_t)tok < vocabulary) {
            logitsOut[tok] -= biasBoosts[b];
        }
    }

    if (token != blankIndex) {
        if (biasCount > 0) {
            float unbiasedBest = -3.40282347e+38f;
            for (size_t v = 0; v < vocabulary; v++) {
                if (logitsOut[v] > unbiasedBest) {
                    unbiasedBest = logitsOut[v];
                }
            }
            best = unbiasedBest;
        }
        *outMaxLogit = best;
    } else {
        *outMaxLogit = 0.0f;
    }
    return token;
}

void parakeet_rnnt_round_fp16(float *values, size_t count)
{
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        float32x4_t low = vld1q_f32(values + index);
        float32x4_t high = vld1q_f32(values + index + 4);
        float16x8_t rounded = vcvt_high_f16_f32(vcvt_f16_f32(low), high);
        vst1q_f32(values + index, vcvt_f32_f16(vget_low_f16(rounded)));
        vst1q_f32(values + index + 4, vcvt_high_f32_f16(rounded));
    }
    for (; index < count; index++) {
        values[index] = (float)(__fp16)values[index];
    }
}
