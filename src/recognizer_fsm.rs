//! Atomic single-lock state machine for the recogniser lifecycle:
//! boot, atomic publication of `(asr, inputs, buckets, vocabulary)`,
//! encoder-bucket approval, save-generation tracking, failure cooldown,
//! and single-flight stale-reload coordination.
//!
//! Replacing the seven separate mutexes/atomics formerly on `App` enforces
//! two invariants by construction:
//! - Consumers (`start_session`, `transcribe_and_paste`, `prime_engine`)
//!   always observe a consistent `(asr, inputs, buckets, terms)` bundle;
//!   torn publications are unrepresentable.
//! - At most one reload runs at a time, an in-flight reload of the exact
//!   current `(inputs, save_generation)` never triggers a spurious deferred
//!   double-reload, and a panicking reload worker cleanly restores `Ready`.

use parking_lot::Mutex;

/// Consistent snapshot of the loaded recogniser and the exact metadata it
/// was built from. Always published atomically as one value.
#[derive(Clone, Debug)]
pub struct LoadedRecognizer<A, I> {
    pub asr: A,
    pub inputs: I,
    pub buckets: Option<Vec<u32>>,
    pub terms: Vec<String>,
}

/// Coarse lifecycle phase name for logging and TLA+ trace conformance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecognizerPhaseName {
    Booting,
    BootFailed,
    Ready,
    Reloading,
}

/// Decision returned by [`RecognizerFsm::check_reload`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReloadCheck<I> {
    /// Still booting or boot failed — nothing to reload yet.
    NotReady,
    /// Loaded inputs already match `current`.
    UpToDate,
    /// This exact `(current, save_generation)` already failed to load; wait
    /// until inputs change or the user explicitly clicks Save.
    CooldownBlocked,
    /// A reload for the exact same `(current, save_generation)` is already
    /// in flight — do NOT record a spurious deferred reload.
    AlreadyReloadingCurrent,
    /// A reload is in flight, but `current` or `save_generation` moved ahead
    /// of it — defer a follow-up reload for when the current one finishes.
    SupersededWhileReloading,
    /// `Ready` and stale — caller may claim the DictationFsm and start reload.
    Needed { loaded_inputs: I, current_gen: u64 },
}

enum Phase<A, I> {
    Booting,
    BootFailed,
    Ready(LoadedRecognizer<A, I>),
    Reloading {
        active: LoadedRecognizer<A, I>,
        attempt_inputs: I,
        attempt_gen: u64,
    },
}

impl<A, I> Phase<A, I> {
    fn name(&self) -> RecognizerPhaseName {
        match self {
            Self::Booting => RecognizerPhaseName::Booting,
            Self::BootFailed => RecognizerPhaseName::BootFailed,
            Self::Ready(_) => RecognizerPhaseName::Ready,
            Self::Reloading { .. } => RecognizerPhaseName::Reloading,
        }
    }

    fn active(&self) -> Option<&LoadedRecognizer<A, I>> {
        match self {
            Self::Booting | Self::BootFailed => None,
            Self::Ready(loaded) | Self::Reloading { active: loaded, .. } => Some(loaded),
        }
    }
}

struct Inner<A, I> {
    phase: Phase<A, I>,
    approved_buckets: Vec<u32>,
    save_generation: u64,
    failed_attempt: Option<(I, u64)>,
}

pub struct RecognizerFsm<A, I> {
    inner: Mutex<Inner<A, I>>,
}

impl<A: Clone, I: Clone + PartialEq> RecognizerFsm<A, I> {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                phase: Phase::Booting,
                approved_buckets: Vec::new(),
                save_generation: 0,
                failed_attempt: None,
            }),
        }
    }

    pub fn phase(&self) -> RecognizerPhaseName {
        self.inner.lock().phase.name()
    }

    pub fn is_ready(&self) -> bool {
        self.inner.lock().phase.active().is_some()
    }

    /// Atomically clone the active `(asr, inputs, buckets, terms)` bundle.
    pub fn snapshot(&self) -> Option<LoadedRecognizer<A, I>> {
        self.inner.lock().phase.active().cloned()
    }

    /// Clone only the active recogniser handle (`Arc<Asr>` in production).
    pub fn active_asr(&self) -> Option<A> {
        self.inner.lock().phase.active().map(|l| l.asr.clone())
    }

    /// Clone only the encoder buckets loaded by the active recogniser.
    pub fn loaded_buckets(&self) -> Option<Vec<u32>> {
        self.inner
            .lock()
            .phase
            .active()
            .and_then(|l| l.buckets.clone())
    }

    /// Clone the vocabulary terms loaded by the active recogniser.
    pub fn loaded_terms(&self) -> Vec<String> {
        self.inner
            .lock()
            .phase
            .active()
            .map(|l| l.terms.clone())
            .unwrap_or_default()
    }

    pub fn approved_buckets(&self) -> Vec<u32> {
        self.inner.lock().approved_buckets.clone()
    }

    pub fn save_generation(&self) -> u64 {
        self.inner.lock().save_generation
    }

    pub fn failed_attempt(&self) -> Option<(I, u64)> {
        self.inner.lock().failed_attempt.clone()
    }

    /// Complete initial boot successfully, returning any replaced `A` so the
    /// caller drops it *outside* the lock.
    pub fn finish_boot_ok(
        &self,
        loaded: LoadedRecognizer<A, I>,
        failed_fallback: Option<(I, u64)>,
    ) -> Option<A> {
        let mut inner = self.inner.lock();
        let prev = std::mem::replace(&mut inner.phase, Phase::Ready(loaded));
        inner.failed_attempt = failed_fallback;
        match prev {
            Phase::Ready(old) | Phase::Reloading { active: old, .. } => Some(old.asr),
            Phase::Booting | Phase::BootFailed => None,
        }
    }

    /// Record a fatal initial boot failure (`Booting -> BootFailed`).
    pub fn finish_boot_failed(&self) {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, Phase::Booting) {
            inner.phase = Phase::BootFailed;
        }
    }

    /// Record an explicit Settings Save: advances `save_generation` and clears
    /// any prior failure cooldown so the user can always force one retry.
    pub fn note_settings_saved(&self) -> u64 {
        let mut inner = self.inner.lock();
        inner.save_generation = inner.save_generation.saturating_add(1);
        inner.failed_attempt = None;
        inner.save_generation
    }

    /// Publish pre-warmed encoder buckets approved for future builds.
    pub fn set_approved_buckets(&self, buckets: Vec<u32>) -> bool {
        let mut inner = self.inner.lock();
        if inner.approved_buckets == buckets {
            return false;
        }
        inner.approved_buckets = buckets;
        true
    }

    /// Decide whether a reload should start, be deferred, or be skipped.
    pub fn check_reload(&self, current: &I) -> ReloadCheck<I> {
        let inner = self.inner.lock();
        let current_gen = inner.save_generation;
        match &inner.phase {
            Phase::Booting | Phase::BootFailed => ReloadCheck::NotReady,
            Phase::Reloading {
                attempt_inputs,
                attempt_gen,
                ..
            } => {
                if attempt_inputs == current && *attempt_gen == current_gen {
                    ReloadCheck::AlreadyReloadingCurrent
                } else {
                    ReloadCheck::SupersededWhileReloading
                }
            }
            Phase::Ready(loaded) => {
                if loaded.inputs == *current {
                    return ReloadCheck::UpToDate;
                }
                if inner
                    .failed_attempt
                    .as_ref()
                    .is_some_and(|(failed_inputs, failed_gen)| {
                        failed_inputs == current && *failed_gen == current_gen
                    })
                {
                    return ReloadCheck::CooldownBlocked;
                }
                ReloadCheck::Needed {
                    loaded_inputs: loaded.inputs.clone(),
                    current_gen,
                }
            }
        }
    }

    /// Transition `Ready -> Reloading` for `(attempt_inputs, attempt_gen)`.
    /// Returns `false` if not currently `Ready` (preserving single-flight).
    pub fn begin_reload(&self, attempt_inputs: I, attempt_gen: u64) -> bool {
        let mut inner = self.inner.lock();
        let prev = std::mem::replace(&mut inner.phase, Phase::Booting);
        match prev {
            Phase::Ready(active) => {
                inner.phase = Phase::Reloading {
                    active,
                    attempt_inputs,
                    attempt_gen,
                };
                true
            }
            other => {
                inner.phase = other;
                false
            }
        }
    }

    /// Complete an in-flight reload with a freshly built bundle (`Reloading -> Ready`),
    /// clearing failure cooldown and returning the previous `A` so the caller
    /// drops it *outside* the lock.
    pub fn finish_reload_ok(&self, loaded: LoadedRecognizer<A, I>) -> Option<A> {
        let mut inner = self.inner.lock();
        let prev = std::mem::replace(&mut inner.phase, Phase::Ready(loaded));
        inner.failed_attempt = None;
        match prev {
            Phase::Reloading { active, .. } | Phase::Ready(active) => Some(active.asr),
            Phase::Booting | Phase::BootFailed => None,
        }
    }

    /// Complete a failed reload (`Reloading -> Ready(active)`), keeping the
    /// previous recogniser active and recording the failed `(inputs, gen)` so
    /// identical unedited inputs do not spin.
    pub fn finish_reload_err(&self) {
        let mut inner = self.inner.lock();
        let prev = std::mem::replace(&mut inner.phase, Phase::Booting);
        match prev {
            Phase::Reloading {
                active,
                attempt_inputs,
                attempt_gen,
            } => {
                // Only record cooldown if the failed attempt wasn't already
                // identical to the active loaded inputs.
                if active.inputs != attempt_inputs {
                    inner.failed_attempt = Some((attempt_inputs, attempt_gen));
                }
                inner.phase = Phase::Ready(active);
            }
            other => {
                inner.phase = other;
            }
        }
    }

    /// Recover from a panicked reload worker (`Reloading -> Ready(active)`)
    /// without marking cooldown so a subsequent attempt can proceed.
    pub fn abort_reload_panic(&self) {
        let mut inner = self.inner.lock();
        let prev = std::mem::replace(&mut inner.phase, Phase::Booting);
        match prev {
            Phase::Reloading { active, .. } => {
                inner.phase = Phase::Ready(active);
            }
            other => {
                inner.phase = other;
            }
        }
    }
}

impl<A: Clone, I: Clone + PartialEq> Default for RecognizerFsm<A, I> {
    fn default() -> Self {
        Self::new()
    }
}
