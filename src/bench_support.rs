//! Shared CLI and loopback-playback helpers for the benchmark binaries.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

const SILENCE_AMPLITUDE: f32 = 0.0001;

/// Idle and keep-warm treatment applied before each measured repetition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Arm {
    Warm,
    Cold,
    Prime,
    Cadence,
}

impl Arm {
    pub fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "warm" => Ok(Self::Warm),
            "cold" => Ok(Self::Cold),
            "prime" => Ok(Self::Prime),
            "cadence" => Ok(Self::Cadence),
            _ => bail!("unknown arm {value:?}; expected warm, cold, prime, or cadence"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Cold => "cold",
            Self::Prime => "prime",
            Self::Cadence => "cadence",
        }
    }
}

/// Drops trailing near-silent samples (`|sample| < 0.0001`) so loopback
/// playback ends at the fixture's last audible sample.
pub fn trim_trailing_silence(samples: &[f32]) -> anyhow::Result<&[f32]> {
    let last_non_silent = samples
        .iter()
        .rposition(|sample| sample.abs() >= SILENCE_AMPLITUDE)
        .ok_or_else(|| anyhow!("fixture contains no audible samples"))?;
    Ok(&samples[..=last_non_silent])
}

/// Live loopback output stream paired with the acoustic-end timestamp written
/// by its render callback.
pub struct Playback {
    _stream: cpal::Stream,
    acoustic_end: Arc<Mutex<Option<Instant>>>,
}

impl Playback {
    /// Returns the predicted instant of the fixture's last audible sample, or
    /// `None` if playback has not yet rendered it. An `Err` indicates a
    /// poisoned mutex rather than a missing acoustic boundary.
    pub fn acoustic_end_marker(&self) -> anyhow::Result<Option<Instant>> {
        read_marker(&self.acoustic_end)
    }
}

/// Starts playing `samples` (mono, at `sample_rate`) to the named output
/// device, followed by silence once the fixture finishes.
pub fn start_playback(
    device_name: &str,
    samples: Arc<[f32]>,
    sample_rate: u32,
) -> anyhow::Result<Playback> {
    let host = cpal::default_host();
    let device = host
        .output_devices()
        .context("enumerating output devices")?
        .find(|device| {
            device
                .name()
                .is_ok_and(|candidate| candidate == device_name)
        })
        .ok_or_else(|| anyhow!("output device not found: {device_name}"))?;
    let supported = device
        .default_output_config()
        .with_context(|| format!("default output config for {device_name}"))?;
    if supported.sample_rate().0 != sample_rate {
        bail!(
            "{device_name} output is {} Hz but WAV is {sample_rate} Hz",
            supported.sample_rate().0
        );
    }
    let format = supported.sample_format();
    let config = supported.config();
    let acoustic_end = Arc::new(Mutex::new(None));
    let stream = match format {
        SampleFormat::F32 => {
            build_output_stream::<f32>(&device, &config, samples, acoustic_end.clone())?
        }
        SampleFormat::I16 => {
            build_output_stream::<i16>(&device, &config, samples, acoustic_end.clone())?
        }
        SampleFormat::U16 => {
            build_output_stream::<u16>(&device, &config, samples, acoustic_end.clone())?
        }
        other => bail!("unsupported output sample format: {other:?}"),
    };
    stream.play().context("starting loopback playback")?;
    Ok(Playback {
        _stream: stream,
        acoustic_end,
    })
}

/// Blocks until the output stream reports the predicted instant of the
/// fixture's last audible sample, or fails after `timeout`.
pub fn wait_for_acoustic_end(playback: &Playback, timeout: Duration) -> anyhow::Result<Instant> {
    wait_for_marker(&playback.acoustic_end, timeout)
}

fn read_marker(acoustic_end: &Mutex<Option<Instant>>) -> anyhow::Result<Option<Instant>> {
    Ok(*acoustic_end
        .lock()
        .map_err(|_| anyhow!("acoustic-end marker mutex poisoned"))?)
}

fn wait_for_marker(
    acoustic_end: &Mutex<Option<Instant>>,
    timeout: Duration,
) -> anyhow::Result<Instant> {
    const POLL: Duration = Duration::from_millis(2);
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(end) = read_marker(acoustic_end)? {
            return Ok(end);
        }
        std::thread::sleep(POLL);
    }
    bail!("playback never reported an acoustic-end marker")
}

struct PlaybackCursor {
    samples: Arc<[f32]>,
    channels: usize,
    sample_rate: f64,
    cursor: usize,
    acoustic_end: Arc<Mutex<Option<Instant>>>,
}

impl PlaybackCursor {
    fn new(
        samples: Arc<[f32]>,
        channels: usize,
        sample_rate: f64,
        acoustic_end: Arc<Mutex<Option<Instant>>>,
    ) -> Self {
        Self {
            samples,
            channels,
            sample_rate,
            cursor: 0,
            acoustic_end,
        }
    }

    fn fill<T>(&mut self, output: &mut [T], callback_started: Instant, playback_delay: Duration)
    where
        T: SizedSample + Sample + FromSample<f32>,
    {
        let start_cursor = self.cursor;
        for frame in output.chunks_mut(self.channels) {
            let value = self.samples.get(self.cursor).copied().unwrap_or(0.0);
            self.cursor = self.cursor.saturating_add(1);
            let value = T::from_sample(value);
            for sample in frame {
                *sample = value;
            }
        }
        if start_cursor < self.samples.len() && self.cursor >= self.samples.len() {
            let frames_to_end = self.samples.len().saturating_sub(start_cursor);
            let within_buffer = Duration::from_secs_f64(frames_to_end as f64 / self.sample_rate);
            if let Ok(mut marker) = self.acoustic_end.lock() {
                *marker = callback_started.checked_add(playback_delay + within_buffer);
            }
        }
    }
}

fn build_output_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    samples: Arc<[f32]>,
    acoustic_end: Arc<Mutex<Option<Instant>>>,
) -> anyhow::Result<cpal::Stream>
where
    T: SizedSample + Sample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    if channels == 0 {
        bail!("loopback output stream has zero channels");
    }
    let sample_rate = f64::from(config.sample_rate.0);
    let mut playback_cursor = PlaybackCursor::new(samples, channels, sample_rate, acoustic_end);
    let error_callback = |error| log::error!("loopback output error: {error}");
    device
        .build_output_stream(
            config,
            move |output: &mut [T], info| {
                let callback_started = Instant::now();
                let timestamp = info.timestamp();
                let playback_delay = timestamp
                    .playback
                    .duration_since(&timestamp.callback)
                    .unwrap_or_default();
                playback_cursor.fill(output, callback_started, playback_delay);
            },
            error_callback,
            None,
        )
        .context("building loopback output stream")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_round_trips_all_variants() {
        let cases = [
            ("warm", Arm::Warm),
            ("cold", Arm::Cold),
            ("prime", Arm::Prime),
            ("cadence", Arm::Cadence),
        ];
        for (text, expected) in cases {
            let parsed = Arm::parse(text).expect("known arm parses");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), text);
        }
    }

    #[test]
    fn arm_parse_rejects_unknown_values() {
        for bad in ["", "Warm", "hot", "warm "] {
            let error = Arm::parse(bad).expect_err("unknown arm must fail");
            let message = error.to_string();
            assert!(message.contains("unknown arm"));
            assert!(message.contains("expected warm, cold, prime, or cadence"));
        }
    }

    #[test]
    fn trim_trailing_silence_keeps_last_audible_sample_and_drops_silent_tail() {
        let samples = [0.0_f32, 0.25, 0.0, -0.0001, 0.00009, 0.0];
        let trimmed = trim_trailing_silence(&samples).expect("audible fixture trims");
        assert_eq!(trimmed, &[0.0_f32, 0.25, 0.0, -0.0001]);
    }

    #[test]
    fn trim_trailing_silence_rejects_empty_and_silent_fixtures() {
        for samples in [&[][..], &[0.0, 0.00005, -0.00009][..]] {
            let error = trim_trailing_silence(samples).expect_err("inaudible fixture must fail");
            assert!(error
                .to_string()
                .contains("fixture contains no audible samples"));
        }
    }

    #[test]
    fn playback_cursor_duplicates_channels_pads_silence_and_marks_end_once() {
        let samples: Arc<[f32]> = Arc::from([0.5_f32, -0.25, 0.75]);
        let acoustic_end = Arc::new(Mutex::new(None));
        let mut cursor = PlaybackCursor::new(samples, 2, 1000.0, acoustic_end.clone());

        let t0 = Instant::now();
        let delay = Duration::from_millis(10);

        let mut first = [0.0_f32; 4];
        cursor.fill(&mut first, t0, delay);
        assert_eq!(first, [0.5, 0.5, -0.25, -0.25]);
        assert_eq!(read_marker(&acoustic_end).unwrap(), None);

        let t1 = t0 + Duration::from_millis(2);
        let mut second = [9.0_f32; 4];
        cursor.fill(&mut second, t1, delay);
        assert_eq!(second, [0.75, 0.75, 0.0, 0.0]);
        let expected_end = t1 + delay + Duration::from_millis(1);
        assert_eq!(read_marker(&acoustic_end).unwrap(), Some(expected_end));

        let t2 = t1 + Duration::from_millis(5);
        let mut third = [9.0_f32; 4];
        cursor.fill(&mut third, t2, delay);
        assert_eq!(third, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(read_marker(&acoustic_end).unwrap(), Some(expected_end));
    }

    #[test]
    fn playback_cursor_supports_i16_and_u16_sample_formats() {
        let samples: Arc<[f32]> = Arc::from([0.5_f32]);
        let acoustic_end_i16 = Arc::new(Mutex::new(None));
        let mut cursor_i16 = PlaybackCursor::new(samples.clone(), 1, 16_000.0, acoustic_end_i16);
        let mut buf_i16 = [0_i16; 2];
        cursor_i16.fill(&mut buf_i16, Instant::now(), Duration::ZERO);
        assert_eq!(
            buf_i16,
            [i16::from_sample(0.5_f32), i16::from_sample(0.0_f32)]
        );

        let acoustic_end_u16 = Arc::new(Mutex::new(None));
        let mut cursor_u16 = PlaybackCursor::new(samples, 1, 16_000.0, acoustic_end_u16);
        let mut buf_u16 = [0_u16; 2];
        cursor_u16.fill(&mut buf_u16, Instant::now(), Duration::ZERO);
        assert_eq!(
            buf_u16,
            [u16::from_sample(0.5_f32), u16::from_sample(0.0_f32)]
        );
    }

    #[test]
    fn wait_for_marker_returns_when_populated_and_times_out_when_empty() {
        let marker = Arc::new(Mutex::new(None));
        let empty_err = wait_for_marker(&marker, Duration::from_millis(5))
            .expect_err("unset marker must time out");
        assert!(empty_err
            .to_string()
            .contains("playback never reported an acoustic-end marker"));

        let expected = Instant::now();
        *marker.lock().unwrap() = Some(expected);
        let got = wait_for_marker(&marker, Duration::from_millis(20)).expect("set marker returns");
        assert_eq!(got, expected);
    }

    #[test]
    fn poisoned_marker_mutex_reports_error_instead_of_none() {
        let marker = Arc::new(Mutex::new(None));
        let poisoned = marker.clone();
        let _ = std::thread::spawn(move || {
            let _guard = poisoned.lock().unwrap();
            panic!("poison test mutex");
        })
        .join();

        let read_err = read_marker(&marker).expect_err("poisoned mutex must error");
        assert!(read_err
            .to_string()
            .contains("acoustic-end marker mutex poisoned"));
        let wait_err =
            wait_for_marker(&marker, Duration::from_millis(20)).expect_err("wait must fail fast");
        assert!(wait_err
            .to_string()
            .contains("acoustic-end marker mutex poisoned"));
    }
}
