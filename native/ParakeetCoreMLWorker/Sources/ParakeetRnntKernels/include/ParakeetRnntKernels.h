#ifndef PARAKEET_RNNT_KERNELS_H
#define PARAKEET_RNNT_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/// Native C/NEON kernels and persistent thread pool for the RNNT decode loop.
///
/// The hot matrix-vector products and joint decision live in C with explicit
/// ARMv8.4 NEON `sdot` (`vdotq_s32`) intrinsics over per-segment symmetric int8
/// weights, 4-row unrolled so the quantized input vector is loaded once per
/// 4 rows and the entire active decoder+joint working set (~5.7 MiB) stays
/// resident inside Apple Silicon L2 cache. A lightweight persistent pthread
/// pool (active spin-barrier only while a decode session is open, parked on a
/// condvar at 0% CPU between utterances) replaces per-step GCD dispatches.

#ifdef __cplusplus
extern "C" {
#endif

/// Enter/leave an active decode session on the persistent worker pool.
/// Workers spin briefly between steps while active, then park on a condvar
/// (0% CPU) once all active sessions leave.
void parakeet_rnnt_pool_enter(size_t threads);
void parakeet_rnnt_pool_leave(void);

/// Quantize a row-major fp16 matrix `[rows, columns]` into per-segment
/// symmetric int8 weights. `columns` must be a multiple of `segmentCols`
/// (640 for single-matrix layers, 640 for each half of the 1280-wide layer-1
/// `[W_ih | W_hh]` matrix). `outScales` has length `rows * (columns / segmentCols)`.
void parakeet_rnnt_quantize_matrix_q8(
    const unsigned short *matrixFp16,
    int8_t *outQ8,
    float *outScales,
    size_t rows,
    size_t columns,
    size_t segmentCols);

/// Parallel per-segment symmetric int8 matvec (`vdotq_s32`) across `threads`.
/// `out[r] = fp16(bias[r] + row(r) . vector)`.
void parakeet_rnnt_matvec_q8_parallel(
    const int8_t *matrixQ8,
    const float *rowScales,
    const float *vector,
    const float *bias,
    float *out,
    size_t rows,
    size_t columns,
    size_t segmentCols,
    size_t threads);

/// Fused joint decision:
///   activated = relu(fp16(encProj + decProj))
///   logits    = fp16(W_out . activated + bias)
///   apply sparse bias, pick first-index-wins argmax, remove sparse bias.
/// Returns the winning token id and writes the unbiased maximum logit to
/// `*outMaxLogit` when the winner is not `blankIndex` (for softmax confidence).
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
    float *outMaxLogit);

/// Round `count` fp32 values in place to the nearest fp16.
void parakeet_rnnt_round_fp16(float *values, size_t count);

/// Whether the stage profiler is recording, as one relaxed atomic.
void parakeet_rnnt_set_recording(int recording);
int parakeet_rnnt_recording(void);

#ifdef __cplusplus
}
#endif

#endif
