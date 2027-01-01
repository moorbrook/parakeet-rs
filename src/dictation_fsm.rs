//! Atomic state machine that coordinates the dictation pipeline's co-varying
//! pieces: the user-facing `DictationState`, the active `Session` slot, the
//! monotonic `session_gen`, the pinned `ActiveSessionMode`, the cold-start
//! `pending_terminate` queue, and the `ListeningVeto` latch.
//!
//! [`DictationFsm`] folds all of these into one `parking_lot::Mutex` and
//! exposes typed transitions. Live [`Session`] values are NEVER dropped while
//! holding the mutex, preventing any lock-order inversion or shutdown deadlock
//! with capture watcher threads.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::audio::CaptureCutoffHandle;
use crate::streamer::{EndpointTargetSlot, Session};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DictationState {
    /// Model still downloading / loading.
    ModelLoading,
    /// Ready, no active session.
    Idle,
    /// Currently capturing audio.
    Listening,
    /// Capture stopped, ASR running.
    Transcribing,
    /// ASR done; the OpenCode rewrite is running.
    Rewriting,
}

/// Pre-populated stop edge — fired during the gap between the FSM
/// claiming `Listening` and the starter worker populating the session
/// slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminateKind {
    /// Tap-mode 2nd press or Secure Input interruption during cold-start.
    Cancel,
    /// Hold-mode release, Caps Lock 2nd tap, or menu Stop during cold-start.
    Finalize,
}

/// Unified outcome of [`DictationFsm::on_press_for_mode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressOutcome {
    /// State transitioned Idle → Listening with monotonic `session_gen` and
    /// authoritative HUD sequence number allocated under the FSM lock.
    /// Caller MUST spawn the session starter — no other caller will.
    ClaimedListening {
        session_gen: u64,
        mode: ActiveSessionMode,
        ui_seq: u64,
    },
    /// Active Tap session was cancelled live.
    CancelledLive,
    /// Active starting Tap session queued Cancel.
    QueuedCancel,
    /// Active Caps Lock session was finalized live.
    FinalisedLive,
    /// Active starting Caps Lock session queued Finalize.
    QueuedFinalize,
    /// Press ignored in the current phase or active mode.
    Ignored(DictationState),
}

impl PressOutcome {
    /// Whether this press should wake the Neural Engine.
    pub fn primes_engine(self) -> bool {
        matches!(
            self,
            Self::ClaimedListening { .. } | Self::CancelledLive | Self::QueuedCancel
        )
    }
}

/// Outcome of [`DictationFsm::on_press_tap`].
#[derive(Debug)]
pub enum TapPressOutcome {
    /// State transitioned Idle → Listening. Caller MUST spawn the
    /// session starter — no other caller will.
    ClaimedListening,
    /// We were already listening in Tap mode with a live session; the FSM sent
    /// Cancel through it.
    CancelledLive,
    /// We were already listening in Tap mode in the cold-start gap; Cancel
    /// queued for the starter to drain.
    QueuedCancel,
    /// Wrong state or non-Tap active session; nothing happened.
    Ignored(DictationState),
}

impl TapPressOutcome {
    pub fn primes_engine(&self) -> bool {
        match self {
            Self::ClaimedListening | Self::CancelledLive | Self::QueuedCancel => true,
            Self::Ignored(_) => false,
        }
    }
}

/// Outcome of [`DictationFsm::on_press_hold`].
#[derive(Debug)]
pub enum HoldPressOutcome {
    /// State transitioned Idle → Listening. Caller MUST spawn the
    /// session starter.
    ClaimedListening,
    /// Wrong state for a hold press; nothing happened.
    Ignored(DictationState),
}

impl HoldPressOutcome {
    pub fn primes_engine(&self) -> bool {
        match self {
            Self::ClaimedListening => true,
            Self::Ignored(_) => false,
        }
    }
}

/// Outcome of [`DictationFsm::on_release_hold`] / [`DictationFsm::on_release_active_hold`].
#[derive(Debug)]
pub enum HoldReleaseOutcome {
    /// Live session was finalised.
    Finalised,
    /// Release fired in the cold-start gap; Finalize queued for the
    /// starter to drain.
    QueuedFinalize,
    /// Release fired outside a matching listening window — no-op.
    Ignored,
}

/// Outcome of [`DictationFsm::install_session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    /// Session was installed into the FSM's `Listening` slot. Carries any
    /// cold-start terminate edge drained atomically at install time.
    Installed(Option<TerminateKind>),
    /// FSM had left `Listening` (or already held a live session, or belonged
    /// to a different generation) before the starter finished; the supplied
    /// session was cancelled and dropped.
    Rejected(DictationState),
}

pub struct DictationFsm {
    inner: Mutex<Inner>,
}

/// Which trigger mode owns the currently listening session. Pinned at
/// session start so changing Settings mid-session never lets a fresh press or
/// release edge misroute an active Hold, Tap, or Caps Lock session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveSessionMode {
    Tap,
    Hold,
    CapsLock,
}

/// Atomic verdict returned by [`DictationFsm::finish_session_checked`] when a
/// session watcher delivers its outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionFinishVerdict {
    /// No late cancellation or secure-input interruption won; proceed with the
    /// session outcome.
    Accepted,
    /// A late Tap cancel raced with speech end; veto `Outcome::Speech`.
    Cancelled,
    /// Secure Keyboard Entry or `AXSecureTextField` interrupted the session;
    /// veto `Outcome::Speech` and surface a protected-input notice.
    SecureInterrupted,
}

/// Slot ownership while in `DictationPhase::Listening`.
enum ListeningSlot {
    Starting {
        pending_terminate: Option<TerminateKind>,
    },
    Live(Session),
}

/// Latched veto that can race with `Outcome::Speech` while `Listening`.
/// `SecureInterrupted` strictly dominates `Cancelled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListeningVeto {
    None,
    Cancelled,
    SecureInterrupted,
}

enum DictationPhase {
    ModelLoading,
    Idle,
    Listening {
        session_gen: u64,
        mode: ActiveSessionMode,
        cutoff: CaptureCutoffHandle,
        endpoint_target: Arc<EndpointTargetSlot>,
        slot: ListeningSlot,
        veto: ListeningVeto,
    },
    Transcribing {
        session_gen: Option<u64>,
    },
    Rewriting {
        session_gen: Option<u64>,
    },
}

impl DictationPhase {
    fn as_state(&self) -> DictationState {
        match self {
            Self::ModelLoading => DictationState::ModelLoading,
            Self::Idle => DictationState::Idle,
            Self::Listening { .. } => DictationState::Listening,
            Self::Transcribing { .. } => DictationState::Transcribing,
            Self::Rewriting { .. } => DictationState::Rewriting,
        }
    }

    fn from_non_listening(state: DictationState) -> Self {
        match state {
            DictationState::ModelLoading => Self::ModelLoading,
            DictationState::Idle => Self::Idle,
            DictationState::Transcribing => Self::Transcribing { session_gen: None },
            DictationState::Rewriting => Self::Rewriting { session_gen: None },
            DictationState::Listening => {
                unreachable!("Listening must be entered via on_press_*")
            }
        }
    }

    fn into_live_session(self) -> Option<Session> {
        match self {
            Self::Listening {
                slot: ListeningSlot::Live(session),
                ..
            } => Some(session),
            _ => None,
        }
    }
}

struct Inner {
    phase: DictationPhase,
    next_session_gen: u64,
    /// A recogniser reload was requested while the app was busy. Set by the
    /// failed claim under this lock and taken under it at the next `Idle`.
    reload_deferred: bool,
}

impl DictationFsm {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                phase: DictationPhase::ModelLoading,
                next_session_gen: 1,
                reload_deferred: false,
            }),
        }
    }

    pub fn state(&self) -> DictationState {
        self.inner.lock().phase.as_state()
    }

    /// Atomically read the current state and allocate a monotonic UI sequence
    /// number under `DictationFsm`'s lock so menu refreshes linearized against
    /// concurrent FSM transitions can never overwrite a newer state (Finding R).
    pub fn state_with_seq(&self) -> (DictationState, u64) {
        let inner = self.inner.lock();
        (inner.phase.as_state(), crate::hud::next_state_seq())
    }

    pub fn has_live_session(&self) -> bool {
        matches!(
            self.inner.lock().phase,
            DictationPhase::Listening {
                slot: ListeningSlot::Live(_),
                ..
            }
        )
    }

    pub fn active_mode(&self) -> Option<ActiveSessionMode> {
        match self.inner.lock().phase {
            DictationPhase::Listening { mode, .. } => Some(mode),
            _ => None,
        }
    }

    /// Active generation while `Listening` (used by capture monitors).
    pub fn active_session_gen(&self) -> Option<u64> {
        match self.inner.lock().phase {
            DictationPhase::Listening { session_gen, .. } => Some(session_gen),
            _ => None,
        }
    }

    /// Active generation across Listening, Transcribing, and Rewriting.
    pub fn current_pipeline_gen(&self) -> Option<u64> {
        match self.inner.lock().phase {
            DictationPhase::Listening { session_gen, .. } => Some(session_gen),
            DictationPhase::Transcribing { session_gen }
            | DictationPhase::Rewriting { session_gen } => session_gen,
            DictationPhase::ModelLoading | DictationPhase::Idle => None,
        }
    }

    /// Retrieve the pre-allocated capture cutoff handle and endpoint target
    /// slot for `expected_gen` so `session-starter` binds `AudioCapture` to
    /// the exact cutoff that a startup Hold release or Cancel may already have
    /// frozen.
    pub(crate) fn active_session_handles(
        &self,
        expected_gen: u64,
    ) -> Option<(CaptureCutoffHandle, Arc<EndpointTargetSlot>)> {
        match &self.inner.lock().phase {
            DictationPhase::Listening {
                session_gen,
                cutoff,
                endpoint_target,
                ..
            } if *session_gen == expected_gen => {
                Some((cutoff.clone(), Arc::clone(endpoint_target)))
            }
            _ => None,
        }
    }

    pub fn pending_terminate(&self) -> Option<TerminateKind> {
        match self.inner.lock().phase {
            DictationPhase::Listening {
                slot: ListeningSlot::Starting { pending_terminate },
                ..
            } => pending_terminate,
            _ => None,
        }
    }

    pub fn listening_veto(&self) -> ListeningVeto {
        match self.inner.lock().phase {
            DictationPhase::Listening { veto, .. } => veto,
            _ => ListeningVeto::None,
        }
    }

    pub fn reload_deferred(&self) -> bool {
        self.inner.lock().reload_deferred
    }

    pub fn set_state(&self, new_state: DictationState) {
        let _ = self.set_state_with_seq(new_state);
    }

    pub fn set_state_with_seq(&self, new_state: DictationState) -> Option<u64> {
        debug_assert!(
            !matches!(new_state, DictationState::Listening),
            "DictationFsm::set_state cannot enter Listening directly"
        );
        if matches!(new_state, DictationState::Listening) {
            return None;
        }
        let mut inner = self.inner.lock();
        if matches!(inner.phase, DictationPhase::Listening { .. }) {
            return None;
        }
        inner.phase = DictationPhase::from_non_listening(new_state);
        Some(crate::hud::next_state_seq())
    }

    /// Transition `Transcribing(expected_gen) -> Rewriting(expected_gen)`
    /// atomically, returning the authoritative HUD sequence number iff
    /// `expected_gen` still owns the FSM.
    pub fn enter_rewriting_for(&self, expected_gen: u64) -> Option<u64> {
        let mut inner = self.inner.lock();
        match inner.phase {
            DictationPhase::Transcribing {
                session_gen: Some(g),
            } if g == expected_gen => {
                inner.phase = DictationPhase::Rewriting {
                    session_gen: Some(expected_gen),
                };
                Some(crate::hud::next_state_seq())
            }
            _ => None,
        }
    }

    /// Complete `Transcribing(expected_gen)` / `Rewriting(expected_gen)` ->
    /// `resting_state`, returning the authoritative HUD sequence number iff
    /// `expected_gen` still owns the FSM (stale completions are ignored).
    pub fn complete_session_for(
        &self,
        expected_gen: u64,
        resting_state: DictationState,
    ) -> Option<u64> {
        let mut inner = self.inner.lock();
        let owns = matches!(
            inner.phase,
            DictationPhase::Transcribing {
                session_gen: Some(g),
            } | DictationPhase::Rewriting {
                session_gen: Some(g),
            } if g == expected_gen
        );
        if !owns {
            return None;
        }
        inner.phase = DictationPhase::from_non_listening(resting_state);
        Some(crate::hud::next_state_seq())
    }

    /// Mark a model reload as deferred ONLY if the FSM is currently busy (NOT
    /// `Idle`). Never transitions `Idle -> ModelLoading` without a worker.
    pub fn defer_model_reload_if_busy(&self) -> bool {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, DictationPhase::Idle) {
            false
        } else {
            inner.reload_deferred = true;
            true
        }
    }

    pub fn claim_model_reload_or_defer(&self) -> bool {
        self.claim_model_reload_or_defer_with_seq().is_some()
    }

    pub fn claim_model_reload_or_defer_with_seq(&self) -> Option<u64> {
        let mut inner = self.inner.lock();
        if !matches!(inner.phase, DictationPhase::Idle) {
            inner.reload_deferred = true;
            return None;
        }
        inner.phase = DictationPhase::ModelLoading;
        inner.reload_deferred = false;
        Some(crate::hud::next_state_seq())
    }

    pub fn take_deferred_reload(&self) -> bool {
        let mut inner = self.inner.lock();
        if matches!(inner.phase, DictationPhase::Idle) && inner.reload_deferred {
            inner.reload_deferred = false;
            return true;
        }
        false
    }

    /// Unified hotkey-press handler routing subsequent presses by the ACTIVE
    /// session's pinned mode rather than current Settings:
    /// - `Idle`: claims `Listening` in `desired_start_mode` with a fresh
    ///   monotonic `session_gen`.
    /// - `Listening(Tap)`: cancels (even if Settings later changed to Hold).
    /// - `Listening(Hold)`: ignores fresh presses (even if rebound to Tap).
    /// - `Listening(CapsLock)`: finalizes on a Caps Lock press, ignores other
    ///   fresh presses.
    pub fn on_press_for_mode(&self, desired_start_mode: ActiveSessionMode) -> PressOutcome {
        let mut trigger_target: Option<Arc<EndpointTargetSlot>> = None;
        let outcome = {
            let mut inner = self.inner.lock();
            match &mut inner.phase {
                DictationPhase::Idle => {
                    let session_gen = inner.next_session_gen;
                    inner.next_session_gen = inner.next_session_gen.wrapping_add(1).max(1);
                    let ui_seq = crate::hud::next_state_seq();
                    let cutoff = CaptureCutoffHandle::new();
                    let endpoint_target = Arc::new(
                        EndpointTargetSlot::for_session_with_cutoff(session_gen, cutoff.clone()),
                    );
                    inner.phase = DictationPhase::Listening {
                        session_gen,
                        mode: desired_start_mode,
                        cutoff,
                        endpoint_target,
                        slot: ListeningSlot::Starting {
                            pending_terminate: None,
                        },
                        veto: ListeningVeto::None,
                    };
                    PressOutcome::ClaimedListening {
                        session_gen,
                        mode: desired_start_mode,
                        ui_seq,
                    }
                }
                DictationPhase::Listening {
                    mode: ActiveSessionMode::Tap,
                    cutoff,
                    slot,
                    veto,
                    ..
                } => {
                    let _ = cutoff.freeze_now();
                    if *veto == ListeningVeto::None {
                        *veto = ListeningVeto::Cancelled;
                    }
                    match slot {
                        ListeningSlot::Live(s) => {
                            s.cancel();
                            PressOutcome::CancelledLive
                        }
                        ListeningSlot::Starting { pending_terminate } => {
                            *pending_terminate = Some(TerminateKind::Cancel);
                            PressOutcome::QueuedCancel
                        }
                    }
                }
                DictationPhase::Listening {
                    mode: ActiveSessionMode::CapsLock,
                    cutoff,
                    endpoint_target,
                    slot,
                    veto,
                    ..
                } if desired_start_mode == ActiveSessionMode::CapsLock => {
                    let (res, slot_to_trigger) =
                        Self::finalize_listening_slot(slot, *veto, cutoff, endpoint_target);
                    trigger_target = slot_to_trigger;
                    match res {
                        HoldReleaseOutcome::Finalised => PressOutcome::FinalisedLive,
                        HoldReleaseOutcome::QueuedFinalize => PressOutcome::QueuedFinalize,
                        HoldReleaseOutcome::Ignored => {
                            PressOutcome::Ignored(DictationState::Listening)
                        }
                    }
                }
                DictationPhase::Listening { .. } => {
                    PressOutcome::Ignored(DictationState::Listening)
                }
                other => PressOutcome::Ignored(other.as_state()),
            }
        };
        if let Some(target_slot) = trigger_target {
            target_slot.trigger_async_capture();
        }
        outcome
    }

    /// Tap-mode press handler. Cancels an active Tap session; ignores an
    /// active Hold or Caps Lock session so a mid-Hold rebind/press can never
    /// cancel an active Hold.
    pub fn on_press_tap(&self) -> TapPressOutcome {
        match self.on_press_for_mode(ActiveSessionMode::Tap) {
            PressOutcome::ClaimedListening { .. } => TapPressOutcome::ClaimedListening,
            PressOutcome::CancelledLive => TapPressOutcome::CancelledLive,
            PressOutcome::QueuedCancel => TapPressOutcome::QueuedCancel,
            PressOutcome::FinalisedLive
            | PressOutcome::QueuedFinalize
            | PressOutcome::Ignored(_) => TapPressOutcome::Ignored(self.state()),
        }
    }

    /// Hold-mode press handler. Claims a fresh Hold session from Idle; does
    /// not claim a second session while busy. (When routed via
    /// [`Self::on_press_for_mode`] in production, a Tap session switched to
    /// Hold still cancels on the 2nd press.)
    pub fn on_press_hold(&self) -> HoldPressOutcome {
        let mut inner = self.inner.lock();
        match inner.phase {
            DictationPhase::Idle => {
                let session_gen = inner.next_session_gen;
                inner.next_session_gen = inner.next_session_gen.wrapping_add(1).max(1);
                let cutoff = CaptureCutoffHandle::new();
                let endpoint_target = Arc::new(
                    EndpointTargetSlot::for_session_with_cutoff(session_gen, cutoff.clone()),
                );
                inner.phase = DictationPhase::Listening {
                    session_gen,
                    mode: ActiveSessionMode::Hold,
                    cutoff,
                    endpoint_target,
                    slot: ListeningSlot::Starting {
                        pending_terminate: None,
                    },
                    veto: ListeningVeto::None,
                };
                HoldPressOutcome::ClaimedListening
            }
            ref other => HoldPressOutcome::Ignored(other.as_state()),
        }
    }

    /// Finalize an active Caps Lock session matching `owner_gen` even if
    /// Settings has since rebound away from Caps Lock.
    pub fn finalize_capslock_for(&self, owner_gen: u64) -> HoldReleaseOutcome {
        let (outcome, trigger_target) = {
            let mut inner = self.inner.lock();
            let DictationPhase::Listening {
                session_gen,
                mode: ActiveSessionMode::CapsLock,
                cutoff,
                endpoint_target,
                slot,
                veto,
            } = &mut inner.phase
            else {
                return HoldReleaseOutcome::Ignored;
            };
            if *session_gen != owner_gen {
                return HoldReleaseOutcome::Ignored;
            }
            Self::finalize_listening_slot(slot, *veto, cutoff, endpoint_target)
        };
        if let Some(target_slot) = trigger_target {
            target_slot.trigger_async_capture();
        }
        outcome
    }

    /// Release handler for hotkey key-up scoped to an optional `owner_gen`:
    /// only finalizes when the active session was started in `Hold` mode AND
    /// matches `owner_gen` (if provided). Freezes capture immediately at the
    /// release edge even before `install_session`.
    pub fn on_release_active_hold_for(&self, owner_gen: Option<u64>) -> HoldReleaseOutcome {
        let (outcome, trigger_target) = {
            let mut inner = self.inner.lock();
            let DictationPhase::Listening {
                session_gen,
                mode,
                cutoff,
                endpoint_target,
                slot,
                veto,
            } = &mut inner.phase
            else {
                return HoldReleaseOutcome::Ignored;
            };
            if *mode != ActiveSessionMode::Hold {
                return HoldReleaseOutcome::Ignored;
            }
            if owner_gen.is_some_and(|g| g != *session_gen) {
                return HoldReleaseOutcome::Ignored;
            }
            Self::finalize_listening_slot(slot, *veto, cutoff, endpoint_target)
        };
        if let Some(target_slot) = trigger_target {
            target_slot.trigger_async_capture();
        }
        outcome
    }

    /// Release handler for hotkey key-up without an explicit owner generation.
    pub fn on_release_active_hold(&self) -> HoldReleaseOutcome {
        self.on_release_active_hold_for(None)
    }

    /// Cancel an active or starting session matching `owner_gen` (or any
    /// active session when `None`) because macOS Secure Keyboard Entry or
    /// `AXSecureTextField` became active. Freezes capture immediately and
    /// latches interruption so any racing Speech outcome is vetoed atomically.
    pub fn cancel_for_secure_input_for(&self, owner_gen: Option<u64>) -> bool {
        let mut inner = self.inner.lock();
        let DictationPhase::Listening {
            session_gen,
            cutoff,
            slot,
            veto,
            ..
        } = &mut inner.phase
        else {
            return false;
        };
        if owner_gen.is_some_and(|g| g != *session_gen) {
            return false;
        }
        let _ = cutoff.freeze_now();
        *veto = ListeningVeto::SecureInterrupted;
        match slot {
            ListeningSlot::Live(s) => s.cancel(),
            ListeningSlot::Starting { pending_terminate } => {
                *pending_terminate = Some(TerminateKind::Cancel);
            }
        }
        true
    }

    pub fn cancel_for_secure_input(&self) -> bool {
        self.cancel_for_secure_input_for(None)
    }

    /// Menu Stop Dictation finalizer: finalizes any active Listening session
    /// unless already vetoed by Cancel or SecureInterrupted.
    pub fn on_release_hold(&self) -> HoldReleaseOutcome {
        let (outcome, trigger_target) = {
            let mut inner = self.inner.lock();
            let DictationPhase::Listening {
                cutoff,
                endpoint_target,
                slot,
                veto,
                ..
            } = &mut inner.phase
            else {
                return HoldReleaseOutcome::Ignored;
            };
            Self::finalize_listening_slot(slot, *veto, cutoff, endpoint_target)
        };
        if let Some(target_slot) = trigger_target {
            target_slot.trigger_async_capture();
        }
        outcome
    }

    fn finalize_listening_slot(
        slot: &mut ListeningSlot,
        veto: ListeningVeto,
        cutoff: &CaptureCutoffHandle,
        endpoint_target: &Arc<EndpointTargetSlot>,
    ) -> (HoldReleaseOutcome, Option<Arc<EndpointTargetSlot>>) {
        // Cancel / SecureInterrupted strictly dominates Finalize.
        if veto != ListeningVeto::None {
            return (HoldReleaseOutcome::Ignored, None);
        }
        let _ = cutoff.freeze_now();
        // Synchronously pin frontmost PID inside `endpoint_target` BEFORE
        // releasing `DictationFsm`'s lock so a concurrent app switch cannot
        // steal the target while the async AX enrichment thread schedules.
        endpoint_target.pin_edge_synchronously();
        match slot {
            ListeningSlot::Live(s) => {
                s.finalize();
                (HoldReleaseOutcome::Finalised, Some(Arc::clone(endpoint_target)))
            }
            ListeningSlot::Starting { pending_terminate } => {
                if *pending_terminate != Some(TerminateKind::Cancel) {
                    *pending_terminate = Some(TerminateKind::Finalize);
                }
                (
                    HoldReleaseOutcome::QueuedFinalize,
                    Some(Arc::clone(endpoint_target)),
                )
            }
        }
    }

    /// Install a newly built [`Session`] for `expected_gen` (if supplied),
    /// draining any cold-start terminate edge atomically under the FSM lock.
    pub fn install_session_for(
        &self,
        expected_gen: Option<u64>,
        session: Session,
    ) -> InstallOutcome {
        let mut inner = self.inner.lock();
        let DictationPhase::Listening {
            session_gen, slot, ..
        } = &mut inner.phase
        else {
            let state = inner.phase.as_state();
            drop(inner);
            session.cancel();
            return InstallOutcome::Rejected(state);
        };
        if expected_gen.is_some_and(|g| g != *session_gen) {
            let state = inner.phase.as_state();
            drop(inner);
            session.cancel();
            return InstallOutcome::Rejected(state);
        }
        let drained = match slot {
            ListeningSlot::Starting { pending_terminate } => *pending_terminate,
            ListeningSlot::Live(_) => {
                drop(inner);
                session.cancel();
                return InstallOutcome::Rejected(DictationState::Listening);
            }
        };
        if let Some(kind) = drained {
            match kind {
                TerminateKind::Cancel => session.cancel(),
                TerminateKind::Finalize => session.finalize(),
            }
        }
        *slot = ListeningSlot::Live(session);
        InstallOutcome::Installed(drained)
    }

    pub fn install_session(&self, session: Session) -> InstallOutcome {
        self.install_session_for(None, session)
    }

    /// Abort a failed starter worker ONLY if `expected_gen` still owns
    /// `Listening`, returning the authoritative HUD sequence number when the
    /// transition took effect and dropping any displaced session outside lock.
    pub fn abort_starter_for(&self, expected_gen: u64, next_state: DictationState) -> Option<u64> {
        let (seq, displaced) = {
            let mut inner = self.inner.lock();
            let owns = matches!(
                inner.phase,
                DictationPhase::Listening { session_gen, .. } if session_gen == expected_gen
            );
            if !owns {
                return None;
            }
            let displaced = std::mem::replace(
                &mut inner.phase,
                DictationPhase::from_non_listening(next_state),
            )
            .into_live_session();
            (crate::hud::next_state_seq(), displaced)
        };
        drop(displaced);
        Some(seq)
    }

    /// Abort a failed starter worker and drop any displaced session outside
    /// the FSM lock.
    pub fn abort_starter(&self, next_state: DictationState) {
        let displaced = {
            let mut inner = self.inner.lock();
            std::mem::replace(
                &mut inner.phase,
                DictationPhase::from_non_listening(next_state),
            )
            .into_live_session()
        };
        drop(displaced);
    }

    /// Generation-fenced session finish: transitions `Listening(expected_gen)`
    /// atomically to `Transcribing(expected_gen)` or `resting_state`, allocating
    /// the authoritative HUD sequence number under the FSM lock. Returns `None`
    /// if `expected_gen` no longer owns `Listening` (e.g. shutdown or recovery
    /// already removed it), preventing a stale outcome from clobbering state.
    pub fn finish_session_checked_for(
        &self,
        expected_gen: u64,
        speech_target_state: DictationState,
        resting_state: DictationState,
    ) -> Option<(SessionFinishVerdict, DictationState, u64)> {
        let (result, displaced) = {
            let mut inner = self.inner.lock();
            let veto = match inner.phase {
                DictationPhase::Listening {
                    session_gen, veto, ..
                } if session_gen == expected_gen => veto,
                _ => return None,
            };
            let (verdict, next_state) = match veto {
                ListeningVeto::SecureInterrupted => {
                    (SessionFinishVerdict::SecureInterrupted, resting_state)
                }
                ListeningVeto::Cancelled => (SessionFinishVerdict::Cancelled, resting_state),
                ListeningVeto::None => (SessionFinishVerdict::Accepted, speech_target_state),
            };
            let next_phase = match next_state {
                DictationState::Transcribing => DictationPhase::Transcribing {
                    session_gen: Some(expected_gen),
                },
                DictationState::Rewriting => DictationPhase::Rewriting {
                    session_gen: Some(expected_gen),
                },
                other => DictationPhase::from_non_listening(other),
            };
            let displaced = std::mem::replace(&mut inner.phase, next_phase).into_live_session();
            let ui_seq = crate::hud::next_state_seq();
            ((verdict, next_state, ui_seq), displaced)
        };
        drop(displaced);
        Some(result)
    }

    /// Atomically finalize a session while checking whether a late Tap cancel
    /// or Secure Input interruption won the race against `Outcome::Speech`.
    /// Returns `(verdict, finished_session_gen)` and drops the replaced
    /// `Session` AFTER releasing the FSM lock.
    pub fn finish_session_checked_with_gen(
        &self,
        speech_target_state: DictationState,
        resting_state: DictationState,
    ) -> (SessionFinishVerdict, Option<u64>) {
        let (verdict, finished_gen, displaced) = {
            let mut inner = self.inner.lock();
            let (veto, finished_gen) = match inner.phase {
                DictationPhase::Listening {
                    session_gen, veto, ..
                } => (veto, Some(session_gen)),
                _ => (ListeningVeto::None, None),
            };
            let (verdict, next_state) = match veto {
                ListeningVeto::SecureInterrupted => {
                    (SessionFinishVerdict::SecureInterrupted, resting_state)
                }
                ListeningVeto::Cancelled => (SessionFinishVerdict::Cancelled, resting_state),
                ListeningVeto::None => (SessionFinishVerdict::Accepted, speech_target_state),
            };
            let next_phase = match next_state {
                DictationState::Transcribing => DictationPhase::Transcribing {
                    session_gen: finished_gen,
                },
                DictationState::Rewriting => DictationPhase::Rewriting {
                    session_gen: finished_gen,
                },
                other => DictationPhase::from_non_listening(other),
            };
            let displaced = std::mem::replace(&mut inner.phase, next_phase).into_live_session();
            (verdict, finished_gen, displaced)
        };
        drop(displaced);
        (verdict, finished_gen)
    }

    pub fn finish_session_checked(
        &self,
        speech_target_state: DictationState,
        resting_state: DictationState,
    ) -> SessionFinishVerdict {
        self.finish_session_checked_with_gen(speech_target_state, resting_state)
            .0
    }

    /// Extract any live session under the FSM lock and transition to
    /// `next_state`, returning `(session, authoritative_ui_seq)`.
    pub fn take_for_shutdown_with_seq(&self, next_state: DictationState) -> (Option<Session>, u64) {
        let mut inner = self.inner.lock();
        let displaced = std::mem::replace(
            &mut inner.phase,
            DictationPhase::from_non_listening(next_state),
        )
        .into_live_session();
        (displaced, crate::hud::next_state_seq())
    }

    pub fn take_for_shutdown(&self, next_state: DictationState) -> Option<Session> {
        self.take_for_shutdown_with_seq(next_state).0
    }

    /// Generation-fenced worker-thread panic recovery: resets the FSM ONLY if
    /// `expected_gen` still owns `Listening`, `Transcribing`, or `Rewriting`,
    /// guaranteeing a stale session-1 panic can never retire session 2 (Finding R).
    /// Drops any displaced `Session` AFTER releasing the FSM lock.
    pub fn recover_for_with_seq(
        &self,
        expected_gen: u64,
        next_state: DictationState,
    ) -> Option<u64> {
        let (displaced, seq) = {
            let mut inner = self.inner.lock();
            let owns = match inner.phase {
                DictationPhase::Listening { session_gen, .. } => session_gen == expected_gen,
                DictationPhase::Transcribing { session_gen }
                | DictationPhase::Rewriting { session_gen } => session_gen == Some(expected_gen),
                DictationPhase::ModelLoading | DictationPhase::Idle => false,
            };
            if !owns {
                return None;
            }
            let displaced = std::mem::replace(
                &mut inner.phase,
                DictationPhase::from_non_listening(next_state),
            )
            .into_live_session();
            (displaced, crate::hud::next_state_seq())
        };
        drop(displaced);
        Some(seq)
    }

    /// Panic recovery scoped strictly to `ModelLoading` (for `asr-reload`),
    /// so a reload panic can never retire an unrelated active dictation session.
    pub fn recover_model_loading_with_seq(&self, next_state: DictationState) -> Option<u64> {
        let mut inner = self.inner.lock();
        if !matches!(inner.phase, DictationPhase::ModelLoading) {
            return None;
        }
        inner.phase = DictationPhase::from_non_listening(next_state);
        Some(crate::hud::next_state_seq())
    }

    /// Unconditional panic recovery (for tests / non-scoped shutdown). Clears
    /// all pieces of state under one lock and drops any displaced `Session`
    /// AFTER releasing the lock.
    pub fn recover_with_seq(&self, next_state: DictationState) -> u64 {
        let (displaced, seq) = self.take_for_shutdown_with_seq(next_state);
        drop(displaced);
        seq
    }

    pub fn recover(&self, next_state: DictationState) {
        let _ = self.recover_with_seq(next_state);
    }
}

impl Default for DictationFsm {
    fn default() -> Self {
        Self::new()
    }
}

// DictationFsm transitions, concurrency invariants, and TLA+ trace conformance are
// verified by `state_machine_pbt` (`dictation_state_machine_pbt`,
// `dictation_randomized_traces_conform_to_tla_spec`).
