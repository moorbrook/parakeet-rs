//! Atomic state machine that coordinates the dictation pipeline's three
//! co-varying pieces: the user-facing `DictationState`, the active
//! `Session` slot, and the cold-start `pending_terminate` queue.
//!
//! ## Why one type
//!
//! Before this module landed these were three separate `Mutex`es on
//! `App`. The lock order (`session → current_state → pending_terminate`)
//! was a *comment-only* invariant, and at least three TOCTOU bugs got
//! reintroduced over time:
//!
//! - "state=Listening ∧ session=None ∧ no starter in flight": queue
//!   writes leaked into the next session.
//! - "state=Idle ∧ session=Some": hotkey claims a slot the old watcher
//!   is about to clear; the watcher then cancels the new session.
//! - Tap-cancel during the cold-start gap dropped the edge because the
//!   queue write raced with the starter populating the slot.
//!
//! [`DictationFsm`] folds all three into one `parking_lot::Mutex` and
//! exposes typed transitions. Every transition is the single source of
//! truth for the lock order — adding a new state edge means changing
//! one method here, not re-deriving the protocol at every call site.
//!
//! ## Scope
//!
//! The FSM owns the state ↔ session ↔ pending-terminate triple. It
//! does NOT own:
//!
//! - The recogniser (`Asr`) — it has monotonic
//!   "ready or not" semantics and doesn't interact with session state.
//!   Callers pass `asr_ready: bool` (or a precomputed next state) on
//!   transitions where it matters.
//! - UI side-effects (`menubar::refresh`, `hud::show_state`). Callers
//!   are responsible for invoking those *outside* the FSM lock, since
//!   AppKit calls can re-enter Rust and must not be held under a
//!   `Mutex`.

use parking_lot::Mutex;

use crate::streamer::Session;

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
/// slot. Without this queue a fast hold-release or tap-cancel during
/// the cold-start window is silently dropped and recording runs to the
/// 30 s VAD cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminateKind {
    /// Tap-mode 2nd press during the cold-start gap.
    Cancel,
    /// Hold-mode release during the cold-start gap.
    Finalize,
}

/// Outcome of [`DictationFsm::on_press_tap`].
#[derive(Debug)]
pub enum TapPressOutcome {
    /// State transitioned Idle → Listening. Caller MUST spawn the
    /// session starter — no other caller will.
    ClaimedListening,
    /// We were already listening with a live session; the FSM sent
    /// Cancel through it.
    CancelledLive,
    /// We were already listening but in the cold-start gap (no session
    /// slot yet); Cancel queued for the starter to drain.
    QueuedCancel,
    /// Wrong state for a tap press; nothing happened.
    Ignored(DictationState),
}

impl TapPressOutcome {
    /// Whether this press should wake the Neural Engine.
    ///
    /// Every outcome that changed the FSM does: the user who just started a
    /// session is about to speak into it, and the one who cancelled is usually
    /// about to press again. `Ignored` does not. A press the FSM refused
    /// arrives while a decode is already running — a final decode in
    /// `Transcribing`, or a Hold tail window — and the Core ML worker
    /// serializes on one pipe, so a prime spawned there queues in front of the
    /// transcript the user is waiting for.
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
    /// Whether this press should wake the Neural Engine. See
    /// [`TapPressOutcome::primes_engine`] for why `Ignored` must not.
    pub fn primes_engine(&self) -> bool {
        match self {
            Self::ClaimedListening => true,
            Self::Ignored(_) => false,
        }
    }
}

/// Outcome of [`DictationFsm::on_release_hold`].
#[derive(Debug)]
pub enum HoldReleaseOutcome {
    /// Live session was finalised.
    Finalised,
    /// Release fired in the cold-start gap; Finalize queued for the
    /// starter to drain.
    QueuedFinalize,
    /// Release fired outside a listening window — no-op.
    Ignored,
}

/// Outcome of [`DictationFsm::install_session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    /// Session was installed into the FSM's `Listening` slot. Carries any
    /// cold-start terminate edge drained atomically at install time.
    Installed(Option<TerminateKind>),
    /// FSM had left `Listening` (or already held a live session) before the
    /// starter finished; the supplied session was cancelled and dropped.
    Rejected(DictationState),
}

pub struct DictationFsm {
    inner: Mutex<Inner>,
}

struct Inner {
    state: DictationState,
    session: Option<Session>,
    pending_terminate: Option<TerminateKind>,
    /// A recogniser reload was requested while the app was busy. Set by the
    /// failed claim under this lock and taken under it at the next `Idle`,
    /// so no return to `Idle` can run between "busy" and "recorded".
    reload_deferred: bool,
}

impl DictationFsm {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                state: DictationState::ModelLoading,
                session: None,
                pending_terminate: None,
                reload_deferred: false,
            }),
        }
    }

    /// Snapshot the current user-facing state. Used by the menubar
    /// refresh path that has to render a state label.
    pub fn state(&self) -> DictationState {
        self.inner.lock().state
    }

    /// True iff a live session slot is populated. Doesn't mean the
    /// session is healthy — only that some watcher hasn't cleared it
    /// yet.
    pub fn has_live_session(&self) -> bool {
        self.inner.lock().session.is_some()
    }

    /// Force-set the state without touching session/pending_terminate.
    /// Used by:
    /// - Boot transition `ModelLoading → Idle` once the ASR is warm.
    /// - `Transcribing → Rewriting` while the OpenCode rewrite runs (no
    ///   session involved at that point).
    /// - `on_session_finished` to return to Idle/ModelLoading after
    ///   the transcribe worker completes.
    pub fn set_state(&self, new_state: DictationState) {
        self.inner.lock().state = new_state;
    }

    /// Atomically take the app out of `Idle` and into `ModelLoading` so
    /// the recogniser can be swapped (vocabulary change → rebuild with
    /// new contextual biasing).
    ///
    /// From any other state it returns `false` and records the request,
    /// in the same critical section that saw the app busy, for
    /// [`Self::take_deferred_reload`] at the next `Idle`. Recording it
    /// after the lock was released let a session return to `Idle` and
    /// drain in between, stranding the reload. A successful claim
    /// subsumes any earlier deferred request.
    ///
    /// The claim has to be atomic against `on_press_tap` /
    /// `on_press_hold`, which both gate on `state == Idle`: a
    /// check-then-set would let a hotkey press start a session against
    /// the recogniser we're about to drop.
    pub fn claim_model_reload_or_defer(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Idle {
            inner.reload_deferred = true;
            return false;
        }
        inner.state = DictationState::ModelLoading;
        inner.reload_deferred = false;
        true
    }

    /// Take a deferred reload request, only while `Idle`. Returns `true`
    /// at most once per request; from any other state it leaves the
    /// request for a later `Idle`.
    pub fn take_deferred_reload(&self) -> bool {
        let mut inner = self.inner.lock();
        if inner.state == DictationState::Idle && inner.reload_deferred {
            inner.reload_deferred = false;
            return true;
        }
        false
    }

    /// Tap-mode press handler. Atomically observes both `session` and
    /// `state` so the cancel-vs-claim decision can't race with the
    /// watcher clearing the slot.
    ///
    /// Returns the action the caller now needs to take (spawn the
    /// starter, or nothing).
    pub fn on_press_tap(&self) -> TapPressOutcome {
        let mut inner = self.inner.lock();
        if inner.state == DictationState::Listening {
            if inner.session.is_some() {
                // SAFETY: just checked is_some. Send Cancel through
                // the live session under the FSM lock so a concurrent
                // hotkey edge sees a consistent view.
                if let Some(s) = inner.session.as_ref() {
                    s.cancel();
                }
                return TapPressOutcome::CancelledLive;
            }
            inner.pending_terminate = Some(TerminateKind::Cancel);
            return TapPressOutcome::QueuedCancel;
        }
        if inner.state != DictationState::Idle {
            return TapPressOutcome::Ignored(inner.state);
        }
        inner.state = DictationState::Listening;
        TapPressOutcome::ClaimedListening
    }

    /// Hold-mode press handler. Only ever claims a fresh session —
    /// release is the commit edge, not a second press.
    pub fn on_press_hold(&self) -> HoldPressOutcome {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Idle {
            return HoldPressOutcome::Ignored(inner.state);
        }
        inner.state = DictationState::Listening;
        HoldPressOutcome::ClaimedListening
    }

    /// Hold-mode release handler. Finalises a live session or queues
    /// the edge for the starter if we're in the cold-start gap.
    pub fn on_release_hold(&self) -> HoldReleaseOutcome {
        let mut inner = self.inner.lock();
        if let Some(s) = inner.session.as_ref() {
            s.finalize();
            return HoldReleaseOutcome::Finalised;
        }
        if inner.state == DictationState::Listening {
            inner.pending_terminate = Some(TerminateKind::Finalize);
            return HoldReleaseOutcome::QueuedFinalize;
        }
        HoldReleaseOutcome::Ignored
    }

    /// The starter worker finished creating the session. Atomically
    /// installs it in the slot AND drains any terminate edge that
    /// arrived during the cold-start gap, sending the drained edge
    /// straight through the freshly-installed session under the same
    /// lock. No window opens between install and drain.
    ///
    /// Rejects (and cancels) the session if the FSM left `Listening` or
    /// already holds a live session before the starter finished.
    pub fn install_session(&self, session: Session) -> InstallOutcome {
        let mut inner = self.inner.lock();
        if inner.state != DictationState::Listening || inner.session.is_some() {
            let state = inner.state;
            drop(inner);
            session.cancel();
            return InstallOutcome::Rejected(state);
        }
        inner.session = Some(session);
        let drained = inner.pending_terminate.take();
        if let (Some(kind), Some(s)) = (drained, inner.session.as_ref()) {
            match kind {
                TerminateKind::Cancel => s.cancel(),
                TerminateKind::Finalize => s.finalize(),
            }
        }
        InstallOutcome::Installed(drained)
    }

    /// The starter worker failed before it could install the session
    /// (e.g. cpal couldn't open the mic, Silero VAD failed to load).
    /// Reset state to the post-boot baseline and clear any queued
    /// terminate so the next session doesn't inherit it.
    pub fn abort_starter(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.pending_terminate = None;
        inner.state = next_state;
    }

    /// The watcher received the session outcome. Atomically transitions
    /// state out of Listening AND clears the session slot under one
    /// lock so a concurrent hotkey claim can't observe "state=Idle ∧
    /// session=Some".
    pub fn finish_session(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.state = next_state;
        inner.session = None;
    }

    /// Worker-thread panic recovery. Clears all three pieces of state
    /// under one lock so the next hotkey press sees a clean baseline.
    pub fn recover(&self, next_state: DictationState) {
        let mut inner = self.inner.lock();
        inner.state = next_state;
        inner.session = None;
        inner.pending_terminate = None;
    }
}

impl Default for DictationFsm {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The FSM unit tests below cover the state-and-pending-terminate
    // half of the invariant (no `Session` involved). The
    // session-installation / drain path is covered by tests in
    // `app::tests` where a real `Session` is convenient to build via
    // the streamer module.

    #[test]
    fn new_starts_in_model_loading_with_no_session() {
        let fsm = DictationFsm::new();
        assert_eq!(fsm.state(), DictationState::ModelLoading);
        assert!(!fsm.has_live_session());
    }

    /// The lost wake-up: the reload's claim sees the app busy, and before
    /// the reload thread does anything else the session returns to `Idle`
    /// and drains. The drain must find the request.
    #[test]
    fn a_reload_deferred_while_busy_is_found_by_a_drain_right_after_the_claim() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Listening);
        assert!(!fsm.claim_model_reload_or_defer());
        assert!(!fsm.take_deferred_reload(), "taken while busy");

        fsm.set_state(DictationState::Idle);
        assert!(fsm.take_deferred_reload(), "deferred reload lost");
        assert!(!fsm.take_deferred_reload(), "taken twice");
    }

    #[test]
    fn a_reload_claimed_at_idle_runs_now_and_clears_an_older_deferral() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Transcribing);
        assert!(!fsm.claim_model_reload_or_defer());
        fsm.set_state(DictationState::Idle);
        assert!(fsm.claim_model_reload_or_defer());
        assert_eq!(fsm.state(), DictationState::ModelLoading);
        fsm.set_state(DictationState::Idle);
        assert!(!fsm.take_deferred_reload());
    }

    #[test]
    fn boot_transition_model_loading_to_idle() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert_eq!(fsm.state(), DictationState::Idle);
    }

    #[test]
    fn tap_press_from_idle_claims_listening() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        match fsm.on_press_tap() {
            TapPressOutcome::ClaimedListening => {}
            other => panic!("expected ClaimedListening, got {other:?}"),
        }
        assert_eq!(fsm.state(), DictationState::Listening);
    }

    #[test]
    fn tap_press_from_listening_with_no_session_queues_cancel() {
        // Cold-start gap: state=Listening but session not yet
        // installed. The next press should queue Cancel for the
        // starter to drain, NOT race into a second ClaimedListening.
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        let _ = fsm.on_press_tap();
        match fsm.on_press_tap() {
            TapPressOutcome::QueuedCancel => {}
            other => panic!("expected QueuedCancel, got {other:?}"),
        }
    }

    #[test]
    fn tap_press_from_transcribing_is_ignored() {
        // Pressing during Transcribing/Rewriting must NOT spawn a
        // second session — the prior session's watcher would later
        // overwrite the new Listening with Idle.
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Transcribing);
        match fsm.on_press_tap() {
            TapPressOutcome::Ignored(DictationState::Transcribing) => {}
            other => panic!("expected Ignored(Transcribing), got {other:?}"),
        }
        assert_eq!(fsm.state(), DictationState::Transcribing);
    }

    #[test]
    fn hold_press_only_claims_from_idle() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert!(matches!(
            fsm.on_press_hold(),
            HoldPressOutcome::ClaimedListening
        ));
        // Second hold-press while Listening must NOT re-claim.
        assert!(matches!(
            fsm.on_press_hold(),
            HoldPressOutcome::Ignored(DictationState::Listening)
        ));
    }

    #[test]
    fn hold_release_in_cold_start_gap_queues_finalize() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        let _ = fsm.on_press_hold();
        match fsm.on_release_hold() {
            HoldReleaseOutcome::QueuedFinalize => {}
            other => panic!("expected QueuedFinalize, got {other:?}"),
        }
    }

    #[test]
    fn hold_release_outside_listening_is_ignored() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert!(matches!(fsm.on_release_hold(), HoldReleaseOutcome::Ignored));
        fsm.set_state(DictationState::Transcribing);
        assert!(matches!(fsm.on_release_hold(), HoldReleaseOutcome::Ignored));
    }

    #[test]
    fn abort_starter_clears_pending_terminate() {
        // Starter failure: any queued cancel/finalize must be dropped
        // so a future session can't inherit it.
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        let _ = fsm.on_press_tap();
        let _ = fsm.on_press_tap(); // queue Cancel
        fsm.abort_starter(DictationState::Idle);
        assert_eq!(fsm.state(), DictationState::Idle);
        // A subsequent press doesn't see a stale queued edge — claim
        // succeeds cleanly.
        assert!(matches!(
            fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
    }

    #[test]
    fn recover_clears_everything() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Listening);
        // Simulate a queued terminate (no real session needed).
        let _ = fsm.on_press_tap(); // queues Cancel since state is Listening but no session
        fsm.recover(DictationState::Idle);
        assert_eq!(fsm.state(), DictationState::Idle);
        assert!(!fsm.has_live_session());
        // Pending was cleared too — next claim sees clean baseline.
        assert!(matches!(
            fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));
    }

    #[test]
    fn every_acting_tap_outcome_primes_the_engine() {
        assert!(TapPressOutcome::ClaimedListening.primes_engine());
        assert!(TapPressOutcome::CancelledLive.primes_engine());
        assert!(TapPressOutcome::QueuedCancel.primes_engine());
        assert!(HoldPressOutcome::ClaimedListening.primes_engine());
    }

    #[test]
    fn ignored_press_never_primes_the_engine() {
        // A prime spawned here would queue on the worker's single pipe in
        // front of the decode that made the FSM ignore the press.
        for state in [
            DictationState::ModelLoading,
            DictationState::Idle,
            DictationState::Listening,
            DictationState::Transcribing,
            DictationState::Rewriting,
        ] {
            assert!(
                !TapPressOutcome::Ignored(state).primes_engine(),
                "tap Ignored({state:?}) must not prime"
            );
            assert!(
                !HoldPressOutcome::Ignored(state).primes_engine(),
                "hold Ignored({state:?}) must not prime"
            );
        }
    }

    #[test]
    fn tap_press_while_transcribing_is_ignored_and_does_not_prime() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Transcribing);
        let outcome = fsm.on_press_tap();
        assert!(matches!(outcome, TapPressOutcome::Ignored(_)));
        assert!(!outcome.primes_engine());
    }

    #[test]
    fn hold_press_while_listening_is_ignored_and_does_not_prime() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Listening);
        let outcome = fsm.on_press_hold();
        assert!(matches!(outcome, HoldPressOutcome::Ignored(_)));
        assert!(!outcome.primes_engine());
    }

    #[test]
    fn first_press_of_a_new_session_still_primes() {
        // The prime is what hides the ANE re-wake; gating it on the outcome
        // must not cost the cold press its wake.
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert!(fsm.on_press_tap().primes_engine());

        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert!(fsm.on_press_hold().primes_engine());
    }

    #[test]
    fn install_session_rejects_and_cancels_when_state_is_not_listening() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        let (session, signals) = Session::test_stub();
        let outcome = fsm.install_session(session);

        assert_eq!(outcome, InstallOutcome::Rejected(DictationState::Idle));
        assert!(
            !fsm.has_live_session(),
            "session installed while Idle violates state-session invariant"
        );
        assert!(matches!(
            signals.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Cancel)
        ));
    }

    #[test]
    fn install_session_rejects_and_cancels_when_session_slot_already_occupied() {
        let fsm = DictationFsm::new();
        fsm.set_state(DictationState::Idle);
        assert!(matches!(
            fsm.on_press_tap(),
            TapPressOutcome::ClaimedListening
        ));

        let (session1, signals1) = Session::test_stub();
        assert_eq!(
            fsm.install_session(session1),
            InstallOutcome::Installed(None)
        );

        let (session2, signals2) = Session::test_stub();
        assert_eq!(
            fsm.install_session(session2),
            InstallOutcome::Rejected(DictationState::Listening)
        );
        assert!(fsm.has_live_session());
        assert!(matches!(
            signals2.recv_timeout(std::time::Duration::from_secs(1)),
            Ok(crate::streamer::TestSessionSignal::Cancel)
        ));
        assert!(
            signals1.try_recv().is_err(),
            "rejecting duplicate session2 must not cancel live session1"
        );
    }
}
