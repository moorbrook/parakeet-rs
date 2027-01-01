//! Mic capture via cpal, converted to 16 kHz mono inside the capture callback.
//!
//! Core Audio hands us the device's native format — 48 kHz on the built-in
//! microphone, sometimes stereo — and every consumer downstream wants 16 kHz
//! mono. Folding and resampling here, per callback, means the conversion is
//! finished by the time the user stops speaking instead of sitting on the
//! endpoint path. See ADR-0030.
//!
//! Two consumers per session:
//! 1. a `Vec<f32>` buffer that accumulates the full 16 kHz mono recording,
//!    returned on `stop()` for the ASR pass;
//! 2. a `mpsc::Sender<Vec<f32>>` "tap" that hands the same 16 kHz chunks to the
//!    VAD watcher in `streamer.rs` so it can react in real time.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use parking_lot::Mutex;

use crate::qos;
use crate::resample::{Resampler, TARGET_SAMPLE_RATE};

/// Mono Float32 audio at [`TARGET_SAMPLE_RATE`], ready for the recognizer.
pub struct Recording {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

enum Cmd {
    Stop(Sender<Result<Recording>>),
}

const CUTOFF_FROZEN_BIT: u64 = 1 << 63;
const CUTOFF_IN_CALLBACK_BIT: u64 = 1 << 62;
const CUTOFF_COUNT_MASK: u64 = !(CUTOFF_FROZEN_BIT | CUTOFF_IN_CALLBACK_BIT);

/// Shared wait-free handle that lets Hold release (`Session::finalize`) freeze
/// the audio capture cutoff immediately at the physical release edge, before
/// the watcher thread finishes loading Hold VAD or drains queued frames.
///
/// Bit 63 encodes the frozen flag, bit 62 records an in-flight pre-release
/// callback that passed the source-acceptance fence BEFORE `freeze_now()`, and
/// the low 62 bits hold the exact count of accepted 16 kHz samples. Fencing
/// source input BEFORE pushing into the resampler keeps `freeze_now()` wait-free
/// while ensuring a post-release callback can never mutate or dirty the filter
/// state, so the pre-release resampler tail is always preserved cleanly.
#[derive(Clone)]
pub struct CaptureCutoffHandle {
    state: Arc<AtomicU64>,
    /// Shared maximum accepted 16 kHz sample count (`u64::MAX` while unbounded).
    /// Set immediately for Hold (`MAX_MANUAL_SAMPLES`) and at speech onset for
    /// Tap (`speech_start_sample + MAX_MANUAL_SAMPLES`) so CoreAudio acceptance
    /// and `drain_stopped_sinks` enforce the exact same deadline as the watcher.
    max_samples: Arc<AtomicU64>,
}

impl CaptureCutoffHandle {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(AtomicU64::new(0)),
            max_samples: Arc::new(AtomicU64::new(u64::MAX)),
        }
    }

    /// Publish or tighten the maximum accepted 16 kHz sample deadline. If the
    /// handle has already accepted at least `max_samples`, freezes immediately.
    pub(crate) fn set_max_samples(&self, max_samples: usize) {
        let cap = max_samples as u64;
        self.max_samples.fetch_min(cap, Ordering::AcqRel);
        let cur = self.state.load(Ordering::Acquire);
        if (cur & CUTOFF_COUNT_MASK) >= cap {
            let _ = self.freeze_now();
        }
    }

    pub(crate) fn max_samples(&self) -> Option<usize> {
        let cap = self.max_samples.load(Ordering::Acquire);
        (cap != u64::MAX).then_some(cap as usize)
    }

    /// Freeze capture so no future callback may enter the resampler or append
    /// samples. Wait-free and idempotent.
    pub fn freeze_now(&self) -> usize {
        let prev = self.state.fetch_or(CUTOFF_FROZEN_BIT, Ordering::AcqRel);
        (prev & CUTOFF_COUNT_MASK) as usize
    }

    pub(crate) fn is_frozen(&self) -> bool {
        (self.state.load(Ordering::Acquire) & CUTOFF_FROZEN_BIT) != 0
    }

    pub(crate) fn cutoff(&self) -> Option<usize> {
        let state = self.state.load(Ordering::Acquire);
        ((state & CUTOFF_FROZEN_BIT) != 0).then_some((state & CUTOFF_COUNT_MASK) as usize)
    }

    /// Source-acceptance fence called under `resampler.lock()` BEFORE pushing
    /// into the resampler. Succeeds iff capture is not yet frozen, claiming
    /// `CUTOFF_IN_CALLBACK_BIT` so this pre-release chunk can resample and
    /// commit cleanly without risking post-release filter contamination.
    pub(crate) fn try_enter_callback(&self) -> bool {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & (CUTOFF_FROZEN_BIT | CUTOFF_IN_CALLBACK_BIT)) != 0 {
                return false;
            }
            let next = cur | CUTOFF_IN_CALLBACK_BIT;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Complete an accepted pre-release callback, adding its emitted 16 kHz
    /// sample count and clearing `CUTOFF_IN_CALLBACK_BIT` (preserving any
    /// concurrent `CUTOFF_FROZEN_BIT` set while resampling ran).
    pub(crate) fn finish_callback(&self, sample_count: usize) {
        let add = sample_count as u64;
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            let frozen = cur & CUTOFF_FROZEN_BIT;
            let count = (cur & CUTOFF_COUNT_MASK).saturating_add(add) & CUTOFF_COUNT_MASK;
            let next = frozen | count;
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn try_accept(&self, sample_count: usize) -> bool {
        if !self.try_enter_callback() {
            return false;
        }
        self.finish_callback(sample_count);
        true
    }
}

pub struct AudioCapture {
    tx: Sender<Cmd>,
    cutoff: CaptureCutoffHandle,
    join: Option<JoinHandle<()>>,
}

impl AudioCapture {
    pub fn cutoff_handle(&self) -> CaptureCutoffHandle {
        self.cutoff.clone()
    }

    /// Start capture using a pre-allocated [`CaptureCutoffHandle`] published
    /// at session claim time so a Hold release or Cancel during mic/VAD setup
    /// freezes capture at the exact pre-release sample count.
    pub fn start_with_tap_and_cutoff(
        tap: Sender<Vec<f32>>,
        device_name: Option<&str>,
        cutoff: CaptureCutoffHandle,
    ) -> Result<Self> {
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<u32>>();
        let device_name = device_name.map(str::to_owned);
        let cutoff_for_thread = cutoff.clone();

        let join = std::thread::Builder::new()
            .name("audio-capture".into())
            .spawn(move || {
                qos::set_user_interactive();
                let (device, config) = match open_device(device_name.as_deref()) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let device_sample_rate = config.sample_rate().0;
                let resampler = match Resampler::new(device_sample_rate) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let sinks = Arc::new(CaptureSinks {
                    buffer: Mutex::new(Vec::with_capacity(TARGET_SAMPLE_RATE as usize * 30)),
                    resampler: Mutex::new(resampler),
                    tap,
                    cutoff: cutoff_for_thread,
                    channels: config.channels(),
                    callback: CallbackStats::new(),
                });
                let stream = match build_stream(&device, config, sinks.clone()) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if let Err(e) = stream.play().context("starting stream") {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
                let _ = ready_tx.send(Ok(device_sample_rate));

                if let Ok(Cmd::Stop(reply)) = rx.recv() {
                    drop(stream);
                    let samples = drain_stopped_sinks(&sinks);
                    let callback = sinks.callback.summary();
                    log::info!(
                        "capture_callback device_hz={device_sample_rate} chunks={} \
                         mean_us={:.1} max_us={} p99_us={}{}",
                        callback.count,
                        callback.mean_micros,
                        callback.max_micros,
                        callback.p99_micros,
                        if callback.p99_saturated { "+" } else { "" }
                    );
                    let _ = reply.send(Ok(Recording {
                        samples,
                        sample_rate: TARGET_SAMPLE_RATE,
                    }));
                }
            })
            .context("spawning audio thread")?;

        let device_sample_rate = ready_rx
            .recv()
            .map_err(|_| anyhow!("audio thread exited before ready"))??;
        log::info!(
            "capture device runs at {device_sample_rate} Hz; delivering {TARGET_SAMPLE_RATE} Hz mono"
        );

        Ok(Self {
            tx,
            cutoff,
            join: Some(join),
        })
    }

    pub fn stop(mut self) -> Result<Recording> {
        let (reply_tx, reply_rx) = channel();
        self.tx
            .send(Cmd::Stop(reply_tx))
            .map_err(|_| anyhow!("audio thread is gone"))?;
        let rec = reply_rx
            .recv()
            .map_err(|_| anyhow!("audio thread closed without replying"))??;
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
        Ok(rec)
    }
}

/// One microsecond per bucket. The last bucket collects everything at or above
/// its index, so a callback that runs long is counted but not mis-binned.
const CALLBACK_BUCKETS: usize = 512;

/// Duration histogram for the realtime capture callback.
///
/// The callback now folds to mono, filters, and copies twice, and the cost of
/// that has to be a measurement rather than an estimate: a cpal callback that
/// overruns its buffer period drops audio. Recording is three relaxed atomic
/// operations, so it does not add a lock or a syscall to the path it measures.
struct CallbackStats {
    buckets: Vec<AtomicU32>,
    max_micros: AtomicU64,
    total_micros: AtomicU64,
    count: AtomicU64,
}

/// What [`CallbackStats`] reports once capture stops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallbackSummary {
    pub count: u64,
    pub max_micros: u64,
    pub mean_micros: f64,
    pub p99_micros: u64,
    /// True when p99 fell in the final bucket, so the reported value is a
    /// lower bound rather than the figure itself.
    pub p99_saturated: bool,
}

impl CallbackStats {
    fn new() -> Self {
        Self {
            buckets: (0..CALLBACK_BUCKETS).map(|_| AtomicU32::new(0)).collect(),
            max_micros: AtomicU64::new(0),
            total_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn record(&self, micros: u64) {
        let index = usize::try_from(micros).unwrap_or(usize::MAX);
        let index = index.min(CALLBACK_BUCKETS - 1);
        self.buckets[index].fetch_add(1, Ordering::Relaxed);
        self.max_micros.fetch_max(micros, Ordering::Relaxed);
        self.total_micros.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// Read the histogram after the stream is dropped, so no callback is
    /// concurrently writing and the counts are a consistent snapshot.
    fn summary(&self) -> CallbackSummary {
        let count = self.count.load(Ordering::Relaxed);
        let max_micros = self.max_micros.load(Ordering::Relaxed);
        if count == 0 {
            return CallbackSummary {
                count: 0,
                max_micros: 0,
                mean_micros: 0.0,
                p99_micros: 0,
                p99_saturated: false,
            };
        }
        let mean_micros = self.total_micros.load(Ordering::Relaxed) as f64 / count as f64;
        // Rank of the p99 sample, counting from one: the smallest value with at
        // least 99% of the samples at or below it.
        let target = count.saturating_mul(99).div_ceil(100).max(1);
        let mut seen = 0_u64;
        for (index, bucket) in self.buckets.iter().enumerate() {
            seen = seen.saturating_add(u64::from(bucket.load(Ordering::Relaxed)));
            if seen >= target {
                return CallbackSummary {
                    count,
                    max_micros,
                    mean_micros,
                    p99_micros: index as u64,
                    p99_saturated: index == CALLBACK_BUCKETS - 1,
                };
            }
        }
        CallbackSummary {
            count,
            max_micros,
            mean_micros,
            p99_micros: (CALLBACK_BUCKETS - 1) as u64,
            p99_saturated: true,
        }
    }
}

/// Everything the realtime callback writes into, shared with the capture
/// thread so it can flush the resampler and take the buffer after `stop()`.
pub(crate) struct CaptureSinks {
    buffer: Mutex<Vec<f32>>,
    resampler: Mutex<Resampler>,
    tap: Sender<Vec<f32>>,
    cutoff: CaptureCutoffHandle,
    channels: u16,
    callback: CallbackStats,
}

#[cfg(test)]
impl CaptureSinks {
    pub(crate) fn new_for_test(
        device_rate: u32,
        channels: u16,
        cutoff: CaptureCutoffHandle,
        tap: Sender<Vec<f32>>,
    ) -> Self {
        Self {
            buffer: Mutex::new(Vec::new()),
            resampler: Mutex::new(Resampler::new(device_rate).expect("resampler")),
            tap,
            cutoff,
            channels,
            callback: CallbackStats::new(),
        }
    }
}

/// Drain the captured buffer once the Core Audio stream is stopped (no
/// callbacks can run). Because `forward_samples` fences source acceptance
/// BEFORE mutating the resampler, `resampler` only ever holds accepted
/// pre-release filter state, so flushing always recovers the exact pre-release
/// tail (~6 samples at 44.1/48 kHz) without ever leaking post-release audio.
pub(crate) fn drain_stopped_sinks(sinks: &CaptureSinks) -> Vec<f32> {
    let mut buffer = sinks.buffer.lock();
    if let Some(limit) = sinks.cutoff.cutoff() {
        buffer.truncate(limit);
    }
    let tail = sinks.resampler.lock().flush();
    buffer.extend_from_slice(&tail);
    if let Some(max) = sinks.cutoff.max_samples() {
        buffer.truncate(max);
    }
    std::mem::take(&mut *buffer)
}

/// Fold multi-channel input down to mono so the tap is mono. Keeps the
/// VAD math 1:1 and saves the resampler from doing it after the fact.
fn to_mono(data: &[f32], channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    let ch = channels as usize;
    let n = data.len() / ch;
    let mut out = Vec::with_capacity(n);
    for frame in data.chunks_exact(ch) {
        let sum: f32 = frame.iter().sum();
        out.push(sum / ch as f32);
    }
    out
}

/// Shared tail of every sample-format callback: fold to mono, drive the HUD
/// level meter, resample to 16 kHz, then append to the capture buffer and feed
/// the VAD tap. The three `build_input_stream` closures differ only in how they
/// convert their native sample type to f32.
///
/// The level meter reads the pre-resample mono chunk so the HUD keeps showing
/// the device's own peak, independent of the filter.
pub(crate) fn forward_samples(sinks: &CaptureSinks, floats: &[f32]) {
    forward_samples_inner(sinks, floats, || {});
}

#[cfg(test)]
pub(crate) fn forward_samples_with_mid_hook(
    sinks: &CaptureSinks,
    floats: &[f32],
    mid_hook: impl FnOnce(),
) {
    forward_samples_inner(sinks, floats, mid_hook);
}

fn forward_samples_inner(sinks: &CaptureSinks, floats: &[f32], mid_hook: impl FnOnce()) {
    if sinks.cutoff.is_frozen() {
        return;
    }
    let started = Instant::now();
    let mono = to_mono(floats, sinks.channels);
    crate::hud::set_audio_level(peak_amplitude(&mono));

    // Fence source acceptance BEFORE touching `resampler` so a callback that
    // loses the race against `freeze_now()` never mutates filter state and
    // can never cost the pre-release resampler tail.
    let mut resampler = sinks.resampler.lock();
    if !sinks.cutoff.try_enter_callback() {
        return;
    }
    mid_hook();
    let is_pass_through = resampler.is_pass_through();
    let mut converted = if is_pass_through {
        mono
    } else {
        resampler.push(&mono).into_owned()
    };
    if converted.is_empty() {
        sinks.cutoff.finish_callback(0);
        drop(resampler);
        sinks.callback.record(started.elapsed().as_micros() as u64);
        return;
    }
    let mut buffer = sinks.buffer.lock();
    let mut hit_deadline = false;
    if let Some(max) = sinks.cutoff.max_samples() {
        let remaining = max.saturating_sub(buffer.len());
        if remaining == 0 {
            sinks.cutoff.finish_callback(0);
            let _ = sinks.cutoff.freeze_now();
            drop(buffer);
            drop(resampler);
            sinks.callback.record(started.elapsed().as_micros() as u64);
            return;
        }
        if converted.len() >= remaining {
            converted.truncate(remaining);
            hit_deadline = true;
        }
    }
    buffer.extend_from_slice(&converted);
    sinks.cutoff.finish_callback(converted.len());
    if hit_deadline {
        let _ = sinks.cutoff.freeze_now();
    }
    drop(buffer);
    drop(resampler);
    let _ = sinks.tap.send(converted);
    sinks.callback.record(started.elapsed().as_micros() as u64);
}

fn open_device(device_name: Option<&str>) -> Result<(cpal::Device, cpal::SupportedStreamConfig)> {
    let host = cpal::default_host();
    let device = match device_name {
        Some(name) => host
            .input_devices()
            .context("enumerating input devices")?
            .find(|device| device.name().is_ok_and(|candidate| candidate == name))
            .ok_or_else(|| anyhow!("input device not found: {name}"))?,
        None => host
            .default_input_device()
            .ok_or_else(|| anyhow!("no default input device"))?,
    };
    // Deliberately the device's DEFAULT config, not a 16 kHz request. Asking
    // cpal for a rate the device does not list makes its Core Audio host set
    // the device's nominal sample rate, a system-wide change other apps see,
    // and the built-in microphone does not offer 16 kHz at all. ADR-0030.
    let config = device
        .default_input_config()
        .context("default input config")?;
    Ok((device, config))
}

fn build_stream(
    device: &cpal::Device,
    config: cpal::SupportedStreamConfig,
    sinks: Arc<CaptureSinks>,
) -> Result<cpal::Stream> {
    let err_fn = |err| log::error!("audio stream error: {err}");
    let sample_format = config.sample_format();
    let cfg: cpal::StreamConfig = config.into();

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            &cfg,
            move |data: &[f32], _| forward_samples(&sinks, data),
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            &cfg,
            move |data: &[i16], _| {
                let floats: Vec<f32> = data
                    .iter()
                    .map(|&s| f32::from(s) / f32::from(i16::MAX))
                    .collect();
                forward_samples(&sinks, &floats);
            },
            err_fn,
            None,
        )?,
        SampleFormat::U16 => device.build_input_stream(
            &cfg,
            move |data: &[u16], _| {
                let floats: Vec<f32> = data
                    .iter()
                    .map(|&s| {
                        let centered = f32::from(s) - f32::from(i16::MAX) - 1.0;
                        centered / (f32::from(i16::MAX) + 1.0)
                    })
                    .collect();
                forward_samples(&sinks, &floats);
            },
            err_fn,
            None,
        )?,
        other => anyhow::bail!("unsupported sample format: {other:?}"),
    };
    Ok(stream)
}

/// Peak absolute amplitude across a chunk, clamped to [0, 1]. Cheap
/// (one fold, no allocation) so the cpal realtime callback can call
/// it per chunk without risking xruns. Used to drive the HUD's
/// listening-state waveform bars.
fn peak_amplitude(samples: &[f32]) -> f32 {
    samples
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max)
        .min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_frames_average_to_mono() {
        let interleaved = [1.0, 0.0, 0.5, -0.5, -1.0, 1.0];
        assert_eq!(to_mono(&interleaved, 2), vec![0.5, 0.0, 0.0]);
    }

    #[test]
    fn mono_input_is_unchanged() {
        let samples = [0.25, -0.5, 1.0];
        assert_eq!(to_mono(&samples, 1), samples.to_vec());
    }

    #[test]
    fn callback_histogram_reports_max_and_p99() {
        let stats = CallbackStats::new();
        // 99 samples at 10 µs and one at 300 µs: p99 is the 99th-ranked
        // sample, which is still 10 µs, while max is the outlier.
        for _ in 0..99 {
            stats.record(10);
        }
        stats.record(300);
        let summary = stats.summary();
        assert_eq!(summary.count, 100);
        assert_eq!(summary.max_micros, 300);
        assert!(
            (summary.mean_micros - 12.9).abs() < 0.05,
            "{}",
            summary.mean_micros
        );
        assert_eq!(summary.p99_micros, 10);
        assert!(!summary.p99_saturated);
    }

    #[test]
    fn callback_histogram_flags_a_saturated_tail() {
        let stats = CallbackStats::new();
        for _ in 0..10 {
            stats.record(u64::from(u32::MAX));
        }
        let summary = stats.summary();
        assert_eq!(summary.max_micros, u64::from(u32::MAX));
        assert_eq!(summary.p99_micros, (CALLBACK_BUCKETS - 1) as u64);
        assert!(
            summary.p99_saturated,
            "a value past the last bucket must be reported as a lower bound"
        );
    }

    #[test]
    fn callback_histogram_is_empty_before_any_callback() {
        let summary = CallbackStats::new().summary();
        assert_eq!(summary.count, 0);
        assert_eq!(summary.max_micros, 0);
        assert_eq!(summary.mean_micros, 0.0);
        assert_eq!(summary.p99_micros, 0);
        assert!(!summary.p99_saturated);
    }

    /// The capture buffer must contain exactly what a single batch resample of
    /// the whole recording would contain, including the flushed tail. This is
    /// the callback-level version of the property `resample` proves for the
    /// filter itself: it also covers the mono fold and the "empty push" early
    /// return in `forward_samples`.
    #[test]
    fn callback_sequence_reproduces_a_batch_resample() {
        let device_rate = 48_000_u32;
        let frames: Vec<f32> = (0..device_rate as usize / 2)
            .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / device_rate as f32).sin() * 0.5)
            .collect();
        // Stereo interleave with a second channel that cancels to the same
        // mono signal, so the expected batch input is `frames` itself.
        let interleaved: Vec<f32> = frames.iter().flat_map(|&s| [s, s]).collect();

        let (tap, tap_rx) = channel::<Vec<f32>>();
        let sinks = CaptureSinks::new_for_test(device_rate, 2, CaptureCutoffHandle::new(), tap);

        let mut offset = 0;
        let mut sizes = [64_usize, 2, 1024, 7, 512].iter().copied().cycle();
        while offset < interleaved.len() {
            let take = sizes.next().unwrap_or(512).min(interleaved.len() - offset);
            // Keep the slice frame-aligned the way Core Audio delivers it.
            let take = take - take % 2;
            let take = if take == 0 { 2 } else { take };
            let take = take.min(interleaved.len() - offset);
            forward_samples(&sinks, &interleaved[offset..offset + take]);
            offset += take;
        }
        let tail = sinks.resampler.lock().flush();
        let mut captured = std::mem::take(&mut *sinks.buffer.lock());
        captured.extend_from_slice(&tail);

        let expected = crate::resample::to_target_rate(&frames, device_rate)
            .expect("batch resample")
            .into_owned();
        assert_eq!(captured.len(), expected.len());
        for (index, (a, b)) in captured.iter().zip(expected.iter()).enumerate() {
            assert!((a - b).abs() < 1e-6, "sample {index}: {a} vs {b}");
        }

        // The tap carries the same samples, minus the post-stop flush tail.
        let tapped: Vec<f32> = tap_rx.try_iter().flatten().collect();
        assert_eq!(tapped.len(), captured.len() - tail.len());
        assert_eq!(tapped.as_slice(), &captured[..tapped.len()]);
    }

    #[test]
    fn cutoff_freeze_blocks_post_release_samples_from_buffer_and_tap() {
        let (tap, tap_rx) = channel::<Vec<f32>>();
        let cutoff = CaptureCutoffHandle::new();
        let sinks = CaptureSinks::new_for_test(TARGET_SAMPLE_RATE, 1, cutoff.clone(), tap);

        let first = vec![0.25_f32; 512];
        let second = vec![0.5_f32; 512];
        let after_release = vec![0.75_f32; 1024];

        forward_samples(&sinks, &first);
        forward_samples(&sinks, &second);
        let limit = cutoff.freeze_now();
        assert_eq!(limit, 1024);
        // Idempotent second freeze keeps the first limit.
        assert_eq!(cutoff.freeze_now(), 1024);
        // Samples arriving after freeze must reach neither buffer nor tap.
        forward_samples(&sinks, &after_release);

        let captured = drain_stopped_sinks(&sinks);
        let tapped: Vec<f32> = tap_rx.try_iter().flatten().collect();
        assert_eq!(captured.len(), 1024);
        assert_eq!(tapped.len(), 1024);
        assert_eq!(captured, tapped);
        assert_eq!(cutoff.cutoff(), Some(1024));
    }

    #[test]
    fn frozen_stop_preserves_pre_release_resampler_tail_at_44k_and_48k_and_excludes_post_release() {
        for device_rate in [44_100_u32, 48_000_u32] {
            let pre_release = vec![0.5_f32; device_rate as usize / 2];
            let post_release = vec![-0.9_f32; device_rate as usize / 4];

            let (tap, _tap_rx) = channel::<Vec<f32>>();
            let cutoff = CaptureCutoffHandle::new();
            let sinks = CaptureSinks::new_for_test(device_rate, 1, cutoff.clone(), tap);

            for chunk in pre_release.chunks(512) {
                forward_samples(&sinks, chunk);
            }
            // Interleaving check: simulate `freeze_now()` racing while a
            // pre-release callback has entered `try_enter_callback` and then
            // completes, followed by post-release callbacks.
            assert!(cutoff.try_enter_callback());
            let _ = cutoff.freeze_now();
            cutoff.finish_callback(0);
            for chunk in post_release.chunks(512) {
                forward_samples(&sinks, chunk);
            }

            let frozen_out = drain_stopped_sinks(&sinks);
            let expected = crate::resample::to_target_rate(&pre_release, device_rate)
                .expect("batch resample")
                .into_owned();
            assert_eq!(
                frozen_out.len(),
                expected.len(),
                "device_rate={device_rate} must preserve full 8,000-sample pre-release tail"
            );
            for (idx, (a, b)) in frozen_out.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "device_rate={device_rate} sample {idx}: {a} vs {b}"
                );
            }
        }
    }
}
