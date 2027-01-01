//! Global hotkey detection. Two sources cover all the keys we care about:
//!
//! 1. **`CGEventTap` at the HID level** sees every regular keyboard event
//!    (`KeyDown` / `KeyUp` / `FlagsChanged`) with full left/right modifier
//!    discrimination. Handles chord hotkeys like `⌘⇧Space` and Caps Lock.
//! 2. **`NSEvent.addGlobalMonitorForEventsMatchingMask:handler:`** sees
//!    system-defined events (`NSEventType::SystemDefined`, subtype 8 =
//!    `AuxControlButtons`). Handles media keys like Eject, which never appear
//!    in CGEvent KeyDown streams.

use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use block2::RcBlock;
use core_foundation::base::TCFType;
use core_foundation::runloop::{kCFRunLoopCommonModes, CFRunLoop};
use core_graphics::event::{
    CGEvent, CGEventFlags, CGEventRef, CGEventTap, CGEventTapLocation, CGEventTapOptions,
    CGEventTapPlacement, CGEventType, CGKeyCode, EventField, KeyCode,
};
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::{NSEvent, NSEventMask, NSEventSubtype, NSEventType};
use objc2_foundation::MainThreadMarker;
use parking_lot::Mutex;

use crate::dictation_fsm::ActiveSessionMode;
use crate::settings::TriggerMode;

unsafe extern "C" {
    fn CGEventTapEnable(tap: *mut c_void, enable: bool);
    fn CGEventGetTimestamp(event: *const c_void) -> u64;
}

/// Immutable press snapshot captured atomically under `HotkeyLatchFsm`'s lock
/// at the exact instant a physical shortcut edge matches, so a concurrent
/// Settings rebind can never reinterpret a Hold press as Tap/CapsLock or drop
/// an active Caps Lock session's completion gesture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressTrigger {
    pub latch_id: Option<u64>,
    pub mode: ActiveSessionMode,
    pub trigger_mode: TriggerMode,
    pub capslock_completion_gen: Option<u64>,
}

/// Closure type fired on press edges, carrying the atomic [`PressTrigger`].
pub type PressFn = Arc<dyn Fn(PressTrigger) + Send + Sync + 'static>;

/// Closure type fired on release edges, carrying the optional `session_gen`
/// that owned the released physical key.
pub type ReleaseFn = Arc<dyn Fn(Option<u64>) + Send + Sync + 'static>;

fn cg_timestamp_ns_to_secs(ns: u64) -> f64 {
    ns as f64 / 1_000_000_000.0
}

/// Read the native monotonic event timestamp (seconds since boot) from a
/// `CGEvent`, matching `NSEvent::timestamp()` on macOS.
pub(crate) fn cg_event_timestamp_secs(event: &CGEvent) -> f64 {
    let raw_ref: *const CGEventRef = &**event;
    // SAFETY: `event` is a live `CGEvent`; `&**event` as `*const CGEventRef`
    // is the underlying `CGEventRef` pointer per `foreign-types` contract.
    let ns = unsafe { CGEventGetTimestamp(raw_ref.cast::<c_void>()) };
    cg_timestamp_ns_to_secs(ns)
}

/// The hotkey can be three shapes today:
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Standard chord — modifier(s) + a non-modifier key, e.g. `⌘⇧Space`.
    Chord {
        required_mods: CGEventFlags,
        main_key: CGKeyCode,
    },
    /// Caps Lock as a dictation toggle.
    CapsLockToggle,
    /// The Eject key via `NSEvent` system-defined monitor (`NX_KEYTYPE_EJECT = 14`).
    Eject,
}

/// Which trigger key is currently latched held across HID and Eject monitors,
/// tagged with its monotonic `latch_id` and owning `session_gen` so a delayed
/// cleanup from an earlier session can NEVER clear a newer session's held key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldTrigger {
    Idle,
    Chord {
        keycode: CGKeyCode,
        latch_id: u64,
        session_gen: Option<u64>,
    },
    Eject {
        latch_id: u64,
        session_gen: Option<u64>,
    },
}

/// Health of the HID `CGEventTap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TapHealth {
    Active,
    DisabledByUserInput,
}

/// Availability of the macOS `NSEvent` global/local media-key monitors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MediaMonitorAvailability {
    pub has_global: bool,
    pub has_local: bool,
}

impl MediaMonitorAvailability {
    pub(crate) fn any_available(self) -> bool {
        self.has_global || self.has_local
    }
}

/// Pure transition effect emitted by [`HotkeyLatchFsm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LatchAction {
    None,
    FirePress(PressTrigger),
    FireRelease {
        session_gen: Option<u64>,
    },
    ReenableTap {
        fire_release: bool,
        release_gen: Option<u64>,
    },
    NotifyTapDisabled {
        fire_release: bool,
        release_gen: Option<u64>,
    },
}

/// Atomic state machine unifying the active hotkey [`Binding`], its configured
/// [`TriggerMode`], the currently latched [`HeldTrigger`] (with owner
/// generation), any active Caps Lock session generation (preserving its
/// completion gesture across rebinds), and [`TapHealth`] under one lock.
pub(crate) struct HotkeyLatchFsm {
    binding: Binding,
    trigger_mode: TriggerMode,
    held: HeldTrigger,
    active_capslock_gen: Option<u64>,
    next_latch_id: u64,
    tap_health: TapHealth,
}

impl HotkeyLatchFsm {
    #[cfg(test)]
    pub(crate) fn new(binding: Binding) -> Self {
        Self::with_mode(binding, TriggerMode::Tap)
    }

    pub(crate) fn with_mode(binding: Binding, trigger_mode: TriggerMode) -> Self {
        Self {
            binding,
            trigger_mode,
            held: HeldTrigger::Idle,
            active_capslock_gen: None,
            next_latch_id: 1,
            tap_health: TapHealth::Active,
        }
    }

    fn alloc_latch_id(&mut self) -> u64 {
        let id = self.next_latch_id;
        self.next_latch_id = self.next_latch_id.wrapping_add(1).max(1);
        id
    }

    fn active_mode_for_non_capslock(&self) -> ActiveSessionMode {
        match self.trigger_mode {
            TriggerMode::Tap | TriggerMode::TapFast => ActiveSessionMode::Tap,
            TriggerMode::Hold => ActiveSessionMode::Hold,
        }
    }

    pub(crate) fn rebind_with_mode(&mut self, binding: Binding, trigger_mode: TriggerMode) {
        self.binding = binding;
        self.trigger_mode = trigger_mode;
    }

    /// Reset detector health to `TapHealth::Active` when a new HID tap
    /// installation is acknowledged so rebinding after `DisabledByUserInput`
    /// restores hotkey detection (Finding N).
    pub(crate) fn mark_tap_active(&mut self) {
        self.tap_health = TapHealth::Active;
    }

    /// Record that `owner_gen` started in Caps Lock mode so pressing Caps Lock
    /// still completes the active session even if Settings rebinds mid-session.
    pub(crate) fn bind_capslock_session(&mut self, owner_gen: u64) {
        self.active_capslock_gen = Some(owner_gen);
    }

    /// Bind an already-latched physical key press (`latch_id`) to the
    /// `DictationFsm` session (`session_gen`) that claimed it.
    pub(crate) fn bind_latch_to_session(&mut self, latch_id: u64, owner_gen: u64) {
        match &mut self.held {
            HeldTrigger::Chord {
                latch_id: id,
                session_gen,
                ..
            }
            | HeldTrigger::Eject {
                latch_id: id,
                session_gen,
            } if *id == latch_id => {
                *session_gen = Some(owner_gen);
            }
            _ => {}
        }
    }

    /// Release a latch whose press callback was ignored/rejected before
    /// claiming any session so it cannot steal a future release edge.
    pub(crate) fn release_unclaimed_latch(&mut self, latch_id: u64) {
        let matches_unclaimed = matches!(
            self.held,
            HeldTrigger::Chord {
                latch_id: id,
                session_gen: None,
                ..
            } | HeldTrigger::Eject {
                latch_id: id,
                session_gen: None,
            } if id == latch_id
        );
        if matches_unclaimed {
            self.held = HeldTrigger::Idle;
        }
    }

    /// Clear held/active Caps Lock state ONLY if it belongs to `owner_gen`,
    /// guaranteeing a delayed Idle cleanup from session A can never clear
    /// session B's latch.
    pub(crate) fn clear_held_for_session(&mut self, owner_gen: u64) -> bool {
        let mut cleared = false;
        if self.active_capslock_gen == Some(owner_gen) {
            self.active_capslock_gen = None;
            cleared = true;
        }
        let matches_owner = matches!(
            self.held,
            HeldTrigger::Chord {
                session_gen: Some(g),
                ..
            } | HeldTrigger::Eject {
                session_gen: Some(g),
                ..
            } if g == owner_gen
        );
        if matches_owner {
            self.held = HeldTrigger::Idle;
            cleared = true;
        }
        cleared
    }

    #[cfg(test)]
    pub(crate) fn active_capslock_gen(&self) -> Option<u64> {
        self.active_capslock_gen
    }

    #[cfg(test)]
    pub(crate) fn bound_session_gen(&self) -> Option<u64> {
        match self.held {
            HeldTrigger::Chord { session_gen, .. } | HeldTrigger::Eject { session_gen, .. } => {
                session_gen
            }
            HeldTrigger::Idle => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> HeldTrigger {
        self.held
    }

    #[cfg(test)]
    pub(crate) fn tap_health(&self) -> TapHealth {
        self.tap_health
    }

    #[cfg(test)]
    pub(crate) fn binding(&self) -> Binding {
        self.binding
    }

    pub(crate) fn on_tap_disabled_timeout(&mut self) -> LatchAction {
        let (fire_release, release_gen) = match self.held {
            HeldTrigger::Chord { session_gen, .. } => {
                self.held = HeldTrigger::Idle;
                (true, session_gen)
            }
            _ => (false, None),
        };
        LatchAction::ReenableTap {
            fire_release,
            release_gen,
        }
    }

    pub(crate) fn on_tap_disabled_user_input(&mut self) -> LatchAction {
        self.tap_health = TapHealth::DisabledByUserInput;
        let (fire_release, release_gen) = match self.held {
            HeldTrigger::Chord { session_gen, .. } => {
                self.held = HeldTrigger::Idle;
                (true, session_gen)
            }
            _ => (false, None),
        };
        LatchAction::NotifyTapDisabled {
            fire_release,
            release_gen,
        }
    }

    pub(crate) fn on_hid_key_up(&mut self, keycode: CGKeyCode) -> LatchAction {
        match self.held {
            HeldTrigger::Chord {
                keycode: held_code,
                session_gen,
                ..
            } if held_code == keycode => {
                self.held = HeldTrigger::Idle;
                LatchAction::FireRelease { session_gen }
            }
            _ => LatchAction::None,
        }
    }

    pub(crate) fn on_hid_key_down(
        &mut self,
        keycode: CGKeyCode,
        flags: CGEventFlags,
        is_repeat: bool,
        suppressed: bool,
    ) -> LatchAction {
        if self.tap_health != TapHealth::Active || is_repeat || suppressed {
            return LatchAction::None;
        }
        if self.held != HeldTrigger::Idle {
            return LatchAction::None;
        }
        match self.binding {
            Binding::Chord {
                required_mods,
                main_key,
            } if keycode == main_key && mods_match(flags, required_mods) => {
                let latch_id = self.alloc_latch_id();
                self.held = HeldTrigger::Chord {
                    keycode: main_key,
                    latch_id,
                    session_gen: None,
                };
                LatchAction::FirePress(PressTrigger {
                    latch_id: Some(latch_id),
                    mode: self.active_mode_for_non_capslock(),
                    trigger_mode: self.trigger_mode,
                    capslock_completion_gen: None,
                })
            }
            _ => LatchAction::None,
        }
    }

    pub(crate) fn on_hid_capslock(&mut self, suppressed: bool) -> LatchAction {
        if self.tap_health != TapHealth::Active || suppressed || self.held != HeldTrigger::Idle {
            return LatchAction::None;
        }
        // If a Caps Lock session is already running, pressing Caps Lock STILL
        // completes it even if the user rebound away from Caps Lock mid-session.
        if let Some(active_gen) = self.active_capslock_gen {
            return LatchAction::FirePress(PressTrigger {
                latch_id: None,
                mode: ActiveSessionMode::CapsLock,
                trigger_mode: TriggerMode::Hold,
                capslock_completion_gen: Some(active_gen),
            });
        }
        if matches!(self.binding, Binding::CapsLockToggle) {
            LatchAction::FirePress(PressTrigger {
                latch_id: None,
                mode: ActiveSessionMode::CapsLock,
                trigger_mode: TriggerMode::Hold,
                capslock_completion_gen: None,
            })
        } else {
            LatchAction::None
        }
    }

    pub(crate) fn on_eject_up(&mut self) -> LatchAction {
        match self.held {
            HeldTrigger::Eject { session_gen, .. } => {
                self.held = HeldTrigger::Idle;
                LatchAction::FireRelease { session_gen }
            }
            _ => LatchAction::None,
        }
    }

    pub(crate) fn on_eject_down(&mut self, is_repeat: bool, suppressed: bool) -> LatchAction {
        if is_repeat || suppressed || self.held != HeldTrigger::Idle {
            return LatchAction::None;
        }
        if matches!(self.binding, Binding::Eject) {
            let latch_id = self.alloc_latch_id();
            self.held = HeldTrigger::Eject {
                latch_id,
                session_gen: None,
            };
            LatchAction::FirePress(PressTrigger {
                latch_id: Some(latch_id),
                mode: self.active_mode_for_non_capslock(),
                trigger_mode: self.trigger_mode,
                capslock_completion_gen: None,
            })
        } else {
            LatchAction::None
        }
    }
}

pub struct HotkeyHandle {
    latch: Arc<Mutex<HotkeyLatchFsm>>,
    on_press: PressFn,
    on_release: ReleaseFn,
    input_monitoring_granted_at_registration: bool,
    media_availability: MediaMonitorAvailability,
}

impl HotkeyHandle {
    /// Swap the active hotkey and trigger mode atomically. Verifies that the
    /// required OS detector (HID tap for chords/CapsLock, media monitor for
    /// Eject) is actually available before accepting the rebind.
    pub fn rebind_with_mode(&self, new_spec: &str, trigger_mode: TriggerMode) -> Result<()> {
        let new = parse(new_spec).with_context(|| format!("parsing hotkey: {new_spec}"))?;
        match new {
            Binding::Eject => {
                if !self.media_availability.any_available() {
                    return Err(anyhow!(
                        "Eject media-key monitor is unavailable on this session"
                    ));
                }
            }
            Binding::Chord { .. } | Binding::CapsLockToggle => {
                if !HID_TAP_FENCE.is_ready() {
                    ensure_hid_tap_started(
                        Arc::clone(&self.latch),
                        Arc::clone(&self.on_press),
                        Arc::clone(&self.on_release),
                    )
                    .map_err(|err| anyhow!("HID hotkey tap is unavailable: {err}"))?;
                }
            }
        }
        self.latch.lock().rebind_with_mode(new, trigger_mode);
        Ok(())
    }

    pub fn rebind(&self, new_spec: &str) -> Result<()> {
        let mode = self.latch.lock().trigger_mode;
        self.rebind_with_mode(new_spec, mode)
    }

    /// Update only the configured trigger mode atomically inside the latch.
    pub fn set_trigger_mode(&self, trigger_mode: TriggerMode) {
        self.latch.lock().trigger_mode = trigger_mode;
    }

    /// Bind an accepted press's physical latch to the owning session
    /// generation.
    pub fn bind_latch_to_session(&self, latch_id: u64, session_gen: u64) {
        self.latch.lock().bind_latch_to_session(latch_id, session_gen);
    }

    /// Record an active Caps Lock session generation so Caps Lock still
    /// completes it even after a mid-session rebind.
    pub fn bind_capslock_session(&self, session_gen: u64) {
        self.latch.lock().bind_capslock_session(session_gen);
    }

    /// Release a press latch that was ignored/rejected before claiming a
    /// session.
    pub fn release_unclaimed_latch(&self, latch_id: u64) {
        self.latch.lock().release_unclaimed_latch(latch_id);
    }

    /// Clear latched key-down / Caps Lock state ONLY if it belongs to
    /// `session_gen` (e.g. when a session terminates via safety cap, menu
    /// Stop, or Secure Input interruption where macOS may have hidden
    /// physical KeyUp).
    pub fn clear_held_for_session(&self, session_gen: u64) {
        let _ = self.latch.lock().clear_held_for_session(session_gen);
    }

    pub fn input_monitoring_granted_at_registration(&self) -> bool {
        self.input_monitoring_granted_at_registration
    }
}

/// Generation-fenced HID tap installation state so a timed-out startup attempt
/// can never clear readiness or corrupt health for a newer installed tap, and
/// a tap that disables or exits before acknowledgement can never be resurrected
/// as `ready = true` / `TapHealth::Active` (Finding N).
struct TapFenceState {
    generation: u64,
    ready: bool,
}

struct TapInstallFence {
    state: Mutex<TapFenceState>,
}

impl TapInstallFence {
    const fn new() -> Self {
        Self {
            state: Mutex::new(TapFenceState {
                generation: 0,
                ready: false,
            }),
        }
    }

    fn is_ready(&self) -> bool {
        self.state.lock().ready
    }

    fn is_current(&self, gen: u64) -> bool {
        self.state.lock().generation == gen
    }

    fn begin_attempt(&self) -> u64 {
        let mut state = self.state.lock();
        state.ready = false;
        state.generation = state.generation.wrapping_add(1);
        state.generation
    }

    /// Acknowledge tap startup under the unified `fence -> latch` lock order.
    /// Returns `false` if `gen` was invalidated or already stopped/disabled.
    fn acknowledge_install(&self, gen: u64, latch: &Mutex<HotkeyLatchFsm>) -> bool {
        let mut state = self.state.lock();
        if state.generation != gen {
            return false;
        }
        latch.lock().mark_tap_active();
        state.ready = true;
        true
    }

    fn invalidate_attempt(&self, gen: u64) {
        let mut state = self.state.lock();
        if state.generation == gen {
            state.ready = false;
            state.generation = state.generation.wrapping_add(1);
        }
    }

    /// Mark the current tap attempt inactive AND advance `generation` under the
    /// unified `fence -> latch` lock order so a late `acknowledge_install(gen)`
    /// can never resurrect a disabled or exited tap.
    fn mark_inactive_if_current(
        &self,
        gen: u64,
        disable_latch: Option<&Mutex<HotkeyLatchFsm>>,
    ) -> bool {
        let mut state = self.state.lock();
        if state.generation != gen {
            return false;
        }
        state.ready = false;
        state.generation = state.generation.wrapping_add(1);
        if let Some(latch) = disable_latch {
            let _ = latch.lock().on_tap_disabled_user_input();
        }
        true
    }
}

/// Process-wide shared hotkey latch so any retry/rebind uses one single state
/// machine instead of allocating orphaned latches.
static SHARED_LATCH: OnceLock<Arc<Mutex<HotkeyLatchFsm>>> = OnceLock::new();
static TAP_START_LOCK: Mutex<()> = Mutex::new(());
static HID_TAP_FENCE: TapInstallFence = TapInstallFence::new();
static MEDIA_AVAILABILITY: Mutex<Option<MediaMonitorAvailability>> = Mutex::new(None);

fn shared_latch(initial: Binding, trigger_mode: TriggerMode) -> Arc<Mutex<HotkeyLatchFsm>> {
    let latch = Arc::clone(
        SHARED_LATCH.get_or_init(|| Arc::new(Mutex::new(HotkeyLatchFsm::with_mode(initial, trigger_mode)))),
    );
    latch.lock().rebind_with_mode(initial, trigger_mode);
    latch
}

fn ensure_hid_tap_started(
    latch: Arc<Mutex<HotkeyLatchFsm>>,
    on_press: PressFn,
    on_release: ReleaseFn,
) -> std::result::Result<(), String> {
    let _guard = TAP_START_LOCK.lock();
    ensure_hid_tap_started_with(&HID_TAP_FENCE, latch, Duration::from_secs(2), move |install_gen, latch, ready_tx| {
        thread::Builder::new()
            .name("hotkey-tap".into())
            .spawn(move || {
                crate::qos::set_user_interactive();
                run_tap(install_gen, latch, on_press, on_release, ready_tx);
            })
            .map(|_| ())
            .map_err(|e| format!("spawn hotkey-tap thread: {e}"))
    })
}

fn ensure_hid_tap_started_with<F>(
    fence: &TapInstallFence,
    latch: Arc<Mutex<HotkeyLatchFsm>>,
    ready_timeout: Duration,
    spawn_tap: F,
) -> std::result::Result<(), String>
where
    F: FnOnce(
        u64,
        Arc<Mutex<HotkeyLatchFsm>>,
        mpsc::SyncSender<std::result::Result<(), String>>,
    ) -> std::result::Result<(), String>,
{
    if fence.is_ready() {
        return Ok(());
    }
    let install_gen = fence.begin_attempt();
    let latch_for_ack = Arc::clone(&latch);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<std::result::Result<(), String>>(1);
    match spawn_tap(install_gen, latch, ready_tx) {
        Ok(()) => match ready_rx.recv_timeout(ready_timeout) {
            Ok(Ok(())) => {
                if fence.acknowledge_install(install_gen, &latch_for_ack) {
                    Ok(())
                } else {
                    Err("hotkey-tap became inactive before acknowledgement".into())
                }
            }
            Ok(Err(reason)) => {
                fence.invalidate_attempt(install_gen);
                Err(reason)
            }
            Err(e) => {
                fence.invalidate_attempt(install_gen);
                Err(format!("hotkey-tap readiness wait failed: {e}"))
            }
        },
        Err(e) => {
            fence.invalidate_attempt(install_gen);
            Err(e)
        }
    }
}

/// Pure helper checking detector startup results so tap/runloop failures and
/// missing media monitors are cleanly unit-tested.
fn finalize_registration_status(
    initial: Binding,
    tap_ready: Result<(), String>,
    media: MediaMonitorAvailability,
) -> Result<()> {
    match initial {
        Binding::Eject => {
            if !media.any_available() {
                return Err(anyhow!(
                    "media-key monitors failed to install; Eject hotkey unavailable"
                ));
            }
            if let Err(err) = tap_ready {
                log::warn!("HID CGEventTap unavailable ({err}); Eject monitor remains active");
            }
            Ok(())
        }
        Binding::Chord { .. } | Binding::CapsLockToggle => {
            tap_ready.map_err(|err| anyhow!("HID hotkey tap failed to start: {err}"))
        }
    }
}

/// Install both detectors and return a handle. Waits for real `CGEventTap` +
/// `CFRunLoopSource` readiness before marking `HID_TAP_READY = true` so tap
/// creation failures propagate to the menu bar and remain retryable.
pub fn register(
    spec: &str,
    trigger_mode: TriggerMode,
    on_press: PressFn,
    on_release: ReleaseFn,
    mtm: MainThreadMarker,
) -> Result<HotkeyHandle> {
    let initial = parse(spec).with_context(|| format!("parsing hotkey: {spec}"))?;
    let latch = shared_latch(initial, trigger_mode);

    // ---------- 0. Input Monitoring preflight ----------
    let granted = crate::permissions::input_monitoring_granted();
    if !granted {
        log::warn!(
            "Input Monitoring permission not yet granted; global hotkey \
             detectors will remain inert. Use Parakeet → Check Permissions… \
             to enable it, then relaunch Parakeet once for the hotkey to \
             start working. Menu-bar dictation remains available."
        );
    } else {
        log::info!("Input Monitoring permission granted");
    }

    // ---------- 1. CGEventTap thread with real readiness ack ----------
    let tap_ready = ensure_hid_tap_started(
        Arc::clone(&latch),
        Arc::clone(&on_press),
        Arc::clone(&on_release),
    );

    // ---------- 2. NSEvent system-defined monitor (media keys) ----------
    let media_availability = {
        let mut guard = MEDIA_AVAILABILITY.lock();
        if let Some(existing) = *guard {
            existing
        } else {
            let avail = install_media_key_monitor(
                mtm,
                Arc::clone(&latch),
                Arc::clone(&on_press),
                Arc::clone(&on_release),
            );
            if avail.any_available() {
                *guard = Some(avail);
            }
            avail
        }
    };

    finalize_registration_status(initial, tap_ready, media_availability)?;

    Ok(HotkeyHandle {
        latch,
        on_press,
        on_release,
        input_monitoring_granted_at_registration: granted,
        media_availability,
    })
}

/// CGEventTap callback runs on its own dedicated thread. Sends `Ok(())` on
/// `ready_tx` ONLY after `CGEventTap::new` and `create_runloop_source` both
/// succeed.
fn run_tap(
    install_gen: u64,
    latch: Arc<Mutex<HotkeyLatchFsm>>,
    on_press: PressFn,
    on_release: ReleaseFn,
    ready_tx: mpsc::SyncSender<Result<(), String>>,
) {
    let tap_port = Arc::new(AtomicPtr::<c_void>::new(ptr::null_mut()));
    let tap_port_for_cb = Arc::clone(&tap_port);

    let tap = CGEventTap::new(
        CGEventTapLocation::HID,
        CGEventTapPlacement::HeadInsertEventTap,
        CGEventTapOptions::ListenOnly,
        vec![
            CGEventType::KeyDown,
            CGEventType::KeyUp,
            CGEventType::FlagsChanged,
        ],
        move |_proxy, event_type, event| {
            if !HID_TAP_FENCE.is_current(install_gen) {
                CFRunLoop::get_current().stop();
                return Some(event.clone());
            }
            let action = if matches!(event_type, CGEventType::TapDisabledByTimeout) {
                latch.lock().on_tap_disabled_timeout()
            } else if matches!(event_type, CGEventType::TapDisabledByUserInput) {
                latch.lock().on_tap_disabled_user_input()
            } else {
                let flags = event.get_flags();
                let keycode =
                    event.get_integer_value_field(EventField::KEYBOARD_EVENT_KEYCODE) as CGKeyCode;
                let is_repeat =
                    event.get_integer_value_field(EventField::KEYBOARD_EVENT_AUTOREPEAT) != 0;
                let event_ts = cg_event_timestamp_secs(event);

                log::trace!(
                    "tap event: type={:?} keycode={} repeat={} flags={:#010x}",
                    event_type,
                    keycode,
                    is_repeat,
                    flags.bits()
                );

                match event_type {
                    CGEventType::KeyUp => latch.lock().on_hid_key_up(keycode),
                    CGEventType::KeyDown => {
                        let suppressed =
                            crate::settings_ui::should_suppress_hid_trigger(keycode, event_ts);
                        latch
                            .lock()
                            .on_hid_key_down(keycode, flags, is_repeat, suppressed)
                    }
                    CGEventType::FlagsChanged if keycode == KeyCode::CAPS_LOCK => {
                        let suppressed =
                            crate::settings_ui::should_suppress_hid_trigger(keycode, event_ts);
                        latch.lock().on_hid_capslock(suppressed)
                    }
                    _ => LatchAction::None,
                }
            };

            match action {
                LatchAction::None => {}
                LatchAction::FirePress(trigger) => on_press(trigger),
                LatchAction::FireRelease { session_gen } => on_release(session_gen),
                LatchAction::ReenableTap {
                    fire_release,
                    release_gen,
                } => {
                    if fire_release {
                        on_release(release_gen);
                    }
                    let port = tap_port_for_cb.load(Ordering::Acquire);
                    if !port.is_null() {
                        // SAFETY: `port` is the live `CFMachPortRef` owned by `tap`
                        // on this thread's stack while `CFRunLoop::run_current()`
                        // executes; re-enabling it from the tap callback is
                        // CoreGraphics's documented timeout recovery path.
                        unsafe { CGEventTapEnable(port, true) };
                        log::warn!("CGEventTap disabled by timeout — re-enabled automatically");
                    } else {
                        log::error!("CGEventTap disabled by timeout before port was stored");
                    }
                }
                LatchAction::NotifyTapDisabled {
                    fire_release,
                    release_gen,
                } => {
                    if !HID_TAP_FENCE.mark_inactive_if_current(install_gen, Some(&latch)) {
                        return Some(event.clone());
                    }
                    if fire_release {
                        on_release(release_gen);
                    }
                    log::error!(
                        "CGEventTap disabled by macOS user input — hotkey detection stopped"
                    );
                    crate::menubar::set_notice(
                        "Global shortcut disabled by macOS — check Input Monitoring",
                    );
                }
            }
            Some(event.clone())
        },
    );

    let Ok(tap) = tap else {
        let msg = "CGEventTap::new failed — Input Monitoring permission may be missing".to_string();
        log::error!("{msg}");
        let _ = ready_tx.send(Err(msg));
        return;
    };

    tap_port.store(
        tap.mach_port.as_concrete_TypeRef().cast::<c_void>(),
        Ordering::Release,
    );

    let Ok(loop_source) = tap.mach_port.create_runloop_source(0) else {
        let msg = "create_runloop_source failed; hotkey detector inactive".to_string();
        log::error!("{msg}");
        let _ = ready_tx.send(Err(msg));
        return;
    };
    let current = CFRunLoop::get_current();
    // SAFETY: `loop_source` is a live source created from `tap` and both stay
    // in scope while the current run loop runs below; the common-modes pointer
    // is a framework-owned process-lifetime constant.
    unsafe { current.add_source(&loop_source, kCFRunLoopCommonModes) };
    tap.enable();
    if !HID_TAP_FENCE.is_current(install_gen) || ready_tx.send(Ok(())).is_err() {
        log::warn!("hotkey-tap readiness receiver timed out before ack; exiting cleanly");
        let _ = HID_TAP_FENCE.mark_inactive_if_current(install_gen, None);
        return;
    }

    if crate::permissions::input_monitoring_granted() {
        log::info!("hotkey tap active (CGEventTap at HID level, Input Monitoring granted)");
    } else {
        log::warn!(
            "hotkey tap created but Input Monitoring is not yet granted — events \
             will NOT be delivered. Grant permission in System Settings → Privacy \
             & Security → Input Monitoring and relaunch."
        );
    }
    CFRunLoop::run_current(); // blocks until run loop exits
    let _ = HID_TAP_FENCE.mark_inactive_if_current(install_gen, None);
}

fn handle_media_key_event(
    event: &NSEvent,
    latch: &Mutex<HotkeyLatchFsm>,
    on_press: &PressFn,
    on_release: &ReleaseFn,
) {
    if event.r#type() != NSEventType::SystemDefined {
        return;
    }
    if event.subtype() != NSEventSubtype::ScreenChanged {
        return;
    }
    let data1 = event.data1();
    let keytype = ((data1 & 0xFFFF_0000) >> 16) as i32;
    let keystate = ((data1 & 0xFF00) >> 8) as i32;
    let is_repeat = (data1 & 0x0001) != 0;
    let is_down = keystate == 0x0A; // NX_KEYDOWN
    let is_up = keystate == 0x0B; // NX_KEYUP
    if (!is_down && !is_up) || keytype != 14 {
        return;
    }

    let action = if is_up {
        latch.lock().on_eject_up()
    } else {
        let suppressed = crate::settings_ui::should_suppress_eject_trigger(event.timestamp());
        latch.lock().on_eject_down(is_repeat, suppressed)
    };
    match action {
        LatchAction::FirePress(trigger) => on_press(trigger),
        LatchAction::FireRelease { session_gen } => on_release(session_gen),
        _ => {}
    }
}

/// NSEvent global + local monitors for media keys (Eject). Tracks global and
/// local monitor availability independently.
fn install_media_key_monitor(
    _mtm: MainThreadMarker,
    latch: Arc<Mutex<HotkeyLatchFsm>>,
    on_press: PressFn,
    on_release: ReleaseFn,
) -> MediaMonitorAvailability {
    let latch_global = Arc::clone(&latch);
    let press_global = Arc::clone(&on_press);
    let release_global = Arc::clone(&on_release);
    let global_block = RcBlock::new(move |event: NonNull<NSEvent>| {
        // SAFETY: AppKit invokes the block with a non-null NSEvent valid for
        // this synchronous callback.
        let event: &NSEvent = unsafe { event.as_ref() };
        handle_media_key_event(event, &latch_global, &press_global, &release_global);
    });

    let global_handle = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(
        NSEventMask::SystemDefined,
        &global_block,
    );
    if global_handle.is_none() {
        log::warn!(
            "NSEvent global monitor install returned nil — Input Monitoring \
             permission probably not granted yet. Global Eject will be inert \
             until granted; local Eject monitor still installed."
        );
    }

    let local_block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        // SAFETY: AppKit invokes the block with a non-null NSEvent valid for
        // this synchronous callback; returning the original pointer forwards it.
        let event_ref: &NSEvent = unsafe { event.as_ref() };
        handle_media_key_event(event_ref, &latch, &on_press, &on_release);
        event.as_ptr()
    });
    // SAFETY: `local_block` always returns the valid incoming `NSEvent` pointer.
    let local_handle = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(
            NSEventMask::SystemDefined,
            &local_block,
        )
    };

    let avail = MediaMonitorAvailability {
        has_global: global_handle.is_some(),
        has_local: local_handle.is_some(),
    };

    if !avail.any_available() {
        log::error!("both NSEvent global and local media-key monitors returned nil");
        return avail;
    }

    if MEDIA_KEY_MONITOR
        .set(MediaKeyMonitor {
            global_token: global_handle,
            local_token: local_handle,
        })
        .is_err()
    {
        log::warn!("media-key monitor already installed — ignoring duplicate install");
    } else {
        log::info!(
            "media-key monitor active (global={}, local={})",
            avail.has_global,
            avail.has_local
        );
    }
    avail
}

struct MediaKeyMonitor {
    global_token: Option<Retained<AnyObject>>,
    local_token: Option<Retained<AnyObject>>,
}

impl Drop for MediaKeyMonitor {
    fn drop(&mut self) {
        // SAFETY: tokens were returned by the matching monitor install calls.
        unsafe {
            if let Some(global) = &self.global_token {
                NSEvent::removeMonitor(global);
            }
            if let Some(local) = &self.local_token {
                NSEvent::removeMonitor(local);
            }
        }
    }
}

// SAFETY: written once on the main thread inside `MEDIA_KEY_MONITOR` and never
// aliased or mutated thereafter; `removeMonitor:` is documented thread-safe.
unsafe impl Send for MediaKeyMonitor {}
// SAFETY: same immutable once-initialized lifetime contract.
unsafe impl Sync for MediaKeyMonitor {}

static MEDIA_KEY_MONITOR: OnceLock<MediaKeyMonitor> = OnceLock::new();

fn mods_match(actual: CGEventFlags, required: CGEventFlags) -> bool {
    let mod_mask = CGEventFlags::CGEventFlagShift
        | CGEventFlags::CGEventFlagControl
        | CGEventFlags::CGEventFlagAlternate
        | CGEventFlags::CGEventFlagCommand;
    (actual & mod_mask) == (required & mod_mask)
}

/// Parse a token of the form `CmdOrCtrl+Shift+Space`, or a single bare key
/// name like `CapsLock`, `Eject`, `F5`, `Space`.
pub fn parse(spec: &str) -> Result<Binding> {
    let trimmed = spec.trim();
    if !trimmed.contains('+') {
        match trimmed.to_ascii_lowercase().as_str() {
            "capslock" | "caps_lock" | "caps-lock" => return Ok(Binding::CapsLockToggle),
            "eject" => return Ok(Binding::Eject),
            _ => {}
        }
    }

    let mut required_mods = CGEventFlags::empty();
    let mut main_key: Option<CGKeyCode> = None;
    for raw in trimmed.split('+').map(str::trim) {
        match raw.to_ascii_lowercase().as_str() {
            "cmd" | "command" | "cmdorctrl" | "commandorcontrol" | "super" | "meta" => {
                required_mods |= CGEventFlags::CGEventFlagCommand;
            }
            "ctrl" | "control" => required_mods |= CGEventFlags::CGEventFlagControl,
            "alt" | "option" => required_mods |= CGEventFlags::CGEventFlagAlternate,
            "shift" => required_mods |= CGEventFlags::CGEventFlagShift,
            other => {
                if main_key.is_some() {
                    return Err(anyhow!(
                        "hotkey contains multiple keys (extra token: {other})"
                    ));
                }
                main_key = Some(parse_key(other)?);
            }
        }
    }
    let main_key =
        main_key.ok_or_else(|| anyhow!("hotkey missing a key (no non-modifier component)"))?;
    Ok(Binding::Chord {
        required_mods,
        main_key,
    })
}

fn parse_key(s: &str) -> Result<CGKeyCode> {
    Ok(match s {
        "space" => KeyCode::SPACE,
        "enter" | "return" => KeyCode::RETURN,
        "tab" => KeyCode::TAB,
        "esc" | "escape" => KeyCode::ESCAPE,
        "backspace" | "delete" => KeyCode::DELETE,
        "f1" => KeyCode::F1,
        "f2" => KeyCode::F2,
        "f3" => KeyCode::F3,
        "f4" => KeyCode::F4,
        "f5" => KeyCode::F5,
        "f6" => KeyCode::F6,
        "f7" => KeyCode::F7,
        "f8" => KeyCode::F8,
        "f9" => KeyCode::F9,
        "f10" => KeyCode::F10,
        "f11" => KeyCode::F11,
        "f12" => KeyCode::F12,
        "f13" => KeyCode::F13,
        "f14" => KeyCode::F14,
        "f15" => KeyCode::F15,
        "f16" => KeyCode::F16,
        "f17" => KeyCode::F17,
        "f18" => KeyCode::F18,
        "f19" => KeyCode::F19,
        "f20" => KeyCode::F20,
        "a" => 0x00,
        "s" => 0x01,
        "d" => 0x02,
        "f" => 0x03,
        "h" => 0x04,
        "g" => 0x05,
        "z" => 0x06,
        "x" => 0x07,
        "c" => 0x08,
        "v" => 0x09,
        "b" => 0x0B,
        "q" => 0x0C,
        "w" => 0x0D,
        "e" => 0x0E,
        "r" => 0x0F,
        "y" => 0x10,
        "t" => 0x11,
        "1" => 0x12,
        "2" => 0x13,
        "3" => 0x14,
        "4" => 0x15,
        "6" => 0x16,
        "5" => 0x17,
        "=" => 0x18,
        "9" => 0x19,
        "7" => 0x1A,
        "-" => 0x1B,
        "8" => 0x1C,
        "0" => 0x1D,
        "]" => 0x1E,
        "o" => 0x1F,
        "u" => 0x20,
        "[" => 0x21,
        "i" => 0x22,
        "p" => 0x23,
        "l" => 0x25,
        "j" => 0x26,
        "'" => 0x27,
        "k" => 0x28,
        ";" => 0x29,
        "\\" => 0x2A,
        "," => 0x2B,
        "/" => 0x2C,
        "n" => 0x2D,
        "m" => 0x2E,
        "." => 0x2F,
        "`" => 0x32,
        other => return Err(anyhow!("unsupported key token: {other}")),
    })
}

pub fn key_name_for_keycode(code: CGKeyCode) -> Option<&'static str> {
    Some(match code {
        KeyCode::SPACE => "Space",
        KeyCode::RETURN => "Enter",
        KeyCode::TAB => "Tab",
        KeyCode::ESCAPE => "Escape",
        KeyCode::DELETE => "Backspace",
        KeyCode::F1 => "F1",
        KeyCode::F2 => "F2",
        KeyCode::F3 => "F3",
        KeyCode::F4 => "F4",
        KeyCode::F5 => "F5",
        KeyCode::F6 => "F6",
        KeyCode::F7 => "F7",
        KeyCode::F8 => "F8",
        KeyCode::F9 => "F9",
        KeyCode::F10 => "F10",
        KeyCode::F11 => "F11",
        KeyCode::F12 => "F12",
        KeyCode::F13 => "F13",
        KeyCode::F14 => "F14",
        KeyCode::F15 => "F15",
        KeyCode::F16 => "F16",
        KeyCode::F17 => "F17",
        KeyCode::F18 => "F18",
        KeyCode::F19 => "F19",
        KeyCode::F20 => "F20",
        0x00 => "A",
        0x01 => "S",
        0x02 => "D",
        0x03 => "F",
        0x04 => "H",
        0x05 => "G",
        0x06 => "Z",
        0x07 => "X",
        0x08 => "C",
        0x09 => "V",
        0x0B => "B",
        0x0C => "Q",
        0x0D => "W",
        0x0E => "E",
        0x0F => "R",
        0x10 => "Y",
        0x11 => "T",
        0x12 => "1",
        0x13 => "2",
        0x14 => "3",
        0x15 => "4",
        0x16 => "6",
        0x17 => "5",
        0x18 => "=",
        0x19 => "9",
        0x1A => "7",
        0x1B => "-",
        0x1C => "8",
        0x1D => "0",
        0x1E => "]",
        0x1F => "O",
        0x20 => "U",
        0x21 => "[",
        0x22 => "I",
        0x23 => "P",
        0x25 => "L",
        0x26 => "J",
        0x27 => "'",
        0x28 => "K",
        0x29 => ";",
        0x2A => "\\",
        0x2B => ",",
        0x2C => "/",
        0x2D => "N",
        0x2E => "M",
        0x2F => ".",
        0x32 => "`",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chord_with_modifiers() {
        let binding = parse("CmdOrCtrl+Shift+Space").unwrap();
        assert_eq!(
            binding,
            Binding::Chord {
                required_mods: CGEventFlags::CGEventFlagCommand | CGEventFlags::CGEventFlagShift,
                main_key: KeyCode::SPACE,
            }
        );
    }

    #[test]
    fn parse_special_and_rejects_malformed() {
        assert_eq!(parse("CapsLock").unwrap(), Binding::CapsLockToggle);
        assert_eq!(parse("eject").unwrap(), Binding::Eject);
        assert!(parse("Cmd+A+B").is_err());
        assert!(parse("Cmd+Shift").is_err());
    }

    #[test]
    fn delayed_session_a_cleanup_cannot_clear_session_b_latch() {
        let mut fsm = HotkeyLatchFsm::new(Binding::Chord {
            required_mods: CGEventFlags::CGEventFlagCommand,
            main_key: KeyCode::SPACE,
        });
        let LatchAction::FirePress(PressTrigger {
            latch_id: Some(latch_b),
            ..
        }) = fsm.on_hid_key_down(
            KeyCode::SPACE,
            CGEventFlags::CGEventFlagCommand,
            false,
            false,
        )
        else {
            panic!("expected FirePress");
        };
        fsm.bind_latch_to_session(latch_b, 2);

        // Session A (gen 1) delayed Idle cleanup MUST NOT clear session B (gen 2).
        assert!(!fsm.clear_held_for_session(1));
        assert!(matches!(
            fsm.held(),
            HeldTrigger::Chord {
                keycode: KeyCode::SPACE,
                session_gen: Some(2),
                ..
            }
        ));

        // Session B's physical key-up fires FireRelease { session_gen: Some(2) }.
        assert_eq!(
            fsm.on_hid_key_up(KeyCode::SPACE),
            LatchAction::FireRelease {
                session_gen: Some(2)
            }
        );
        assert_eq!(fsm.held(), HeldTrigger::Idle);
    }

    #[test]
    fn ignored_press_unclaimed_latch_clears_without_affecting_bound_hold() {
        let mut fsm = HotkeyLatchFsm::new(Binding::Chord {
            required_mods: CGEventFlags::CGEventFlagCommand,
            main_key: KeyCode::SPACE,
        });
        let LatchAction::FirePress(PressTrigger {
            latch_id: Some(id1),
            ..
        }) = fsm.on_hid_key_down(
            KeyCode::SPACE,
            CGEventFlags::CGEventFlagCommand,
            false,
            false,
        )
        else {
            panic!("expected FirePress");
        };
        // Press was rejected before claiming a session -> unclaimed latch clears cleanly.
        fsm.release_unclaimed_latch(id1);
        assert_eq!(fsm.held(), HeldTrigger::Idle);
    }

    #[test]
    fn registration_status_fails_when_tap_or_eject_monitors_unavailable() {
        let chord = parse("CmdOrCtrl+Shift+Space").unwrap();
        assert!(finalize_registration_status(
            chord,
            Err("CGEventTap::new failed".into()),
            MediaMonitorAvailability {
                has_global: true,
                has_local: true,
            },
        )
        .is_err());

        // Eject fails when BOTH global and local monitors returned nil.
        assert!(finalize_registration_status(
            Binding::Eject,
            Ok(()),
            MediaMonitorAvailability {
                has_global: false,
                has_local: false,
            },
        )
        .is_err());

        // Eject succeeds when local monitor is available even if global was nil.
        assert!(finalize_registration_status(
            Binding::Eject,
            Err("tap failed".into()),
            MediaMonitorAvailability {
                has_global: false,
                has_local: true,
            },
        )
        .is_ok());
    }

    #[test]
    fn cg_timestamp_conversion_and_capslock_rebind_completion_behave_accurately() {
        assert!((cg_timestamp_ns_to_secs(12_345_678_900) - 12.345_678_9).abs() < 1e-9);
        assert_eq!(cg_timestamp_ns_to_secs(1_000_000_000), 1.0);

        // Press snapshots mode atomically inside HotkeyLatchFsm, and an active
        // Caps Lock session keeps its completion gesture across rebinds.
        let mut fsm = HotkeyLatchFsm::with_mode(Binding::CapsLockToggle, TriggerMode::Tap);
        let LatchAction::FirePress(t1) = fsm.on_hid_capslock(false) else {
            panic!("expected CapsLock start trigger");
        };
        assert_eq!(t1.mode, ActiveSessionMode::CapsLock);
        assert_eq!(t1.capslock_completion_gen, None);
        fsm.bind_capslock_session(7);

        // Rebind away from Caps Lock to Cmd+Space (Hold) mid-session.
        fsm.rebind_with_mode(
            parse("CmdOrCtrl+Space").unwrap(),
            TriggerMode::Hold,
        );
        // Pressing Caps Lock still delivers completion for active session 7.
        let LatchAction::FirePress(t2) = fsm.on_hid_capslock(false) else {
            panic!("expected CapsLock completion trigger after rebind");
        };
        assert_eq!(t2.capslock_completion_gen, Some(7));
        assert!(fsm.clear_held_for_session(7));
        assert_eq!(fsm.on_hid_capslock(false), LatchAction::None);
    }

    #[test]
    fn reinstalled_hid_tap_resets_disabled_health_and_fences_timed_out_attempt() {
        let fence = TapInstallFence::new();
        let chord = parse("CmdOrCtrl+Space").unwrap();
        let latch = Mutex::new(HotkeyLatchFsm::with_mode(chord, TriggerMode::Tap));

        // Attempt 1 installs and later gets DisabledByUserInput.
        let gen1 = fence.begin_attempt();
        assert!(fence.acknowledge_install(gen1, &latch));
        assert!(fence.is_ready());
        let _ = latch.lock().on_tap_disabled_user_input();
        assert!(fence.mark_inactive_if_current(gen1, Some(&latch)));
        assert_eq!(latch.lock().tap_health(), TapHealth::DisabledByUserInput);
        assert_eq!(
            latch.lock().on_hid_key_down(
                KeyCode::SPACE,
                CGEventFlags::CGEventFlagCommand,
                false,
                false,
            ),
            LatchAction::None
        );

        // Attempt 2 times out and is invalidated before Attempt 3 installs.
        let gen2 = fence.begin_attempt();
        fence.invalidate_attempt(gen2);
        let gen3 = fence.begin_attempt();
        assert!(fence.acknowledge_install(gen3, &latch));
        assert!(fence.is_ready());
        assert_eq!(latch.lock().tap_health(), TapHealth::Active);

        // Stale attempt 2 finishing late MUST NOT clear readiness or disable gen3!
        assert!(!fence.is_current(gen2));
        assert!(!fence.mark_inactive_if_current(gen2, Some(&latch)));
        assert!(fence.is_ready());

        // Fresh press on the reinstalled tap MUST now fire!
        assert!(matches!(
            latch.lock().on_hid_key_down(
                KeyCode::SPACE,
                CGEventFlags::CGEventFlagCommand,
                false,
                false,
            ),
            LatchAction::FirePress(_)
        ));
    }

    #[test]
    fn ensure_hid_tap_started_acknowledges_reinstall_and_refuses_pre_ack_disabled_tap() {
        let chord = parse("CmdOrCtrl+Space").unwrap();
        let latch = Arc::new(Mutex::new(HotkeyLatchFsm::with_mode(
            chord,
            TriggerMode::Tap,
        )));
        let fence = Arc::new(TapInstallFence::new());

        // Start disabled (simulating an earlier TapDisabledByUserInput).
        let _ = latch.lock().on_tap_disabled_user_input();
        assert_eq!(latch.lock().tap_health(), TapHealth::DisabledByUserInput);

        // Case 1 (Finding N): tap sends Ok(()) and immediately disables/exits
        // BEFORE ensure_hid_tap_started runs acknowledge_install -> MUST fail
        // and leave ready=false, TapHealth=DisabledByUserInput!
        let fence_for_race = Arc::clone(&fence);
        let race_res = ensure_hid_tap_started_with(
            &fence,
            Arc::clone(&latch),
            Duration::from_secs(1),
            move |install_gen, latch_arg, ready_tx| {
                ready_tx.send(Ok(())).expect("send ready");
                assert!(fence_for_race.mark_inactive_if_current(install_gen, Some(&latch_arg)));
                Ok(())
            },
        );
        assert!(race_res.is_err());
        assert!(!fence.is_ready());
        assert_eq!(latch.lock().tap_health(), TapHealth::DisabledByUserInput);

        // Case 2 (kills `install_ack` mutation): live tap sends Ok(()) and stays
        // current -> ensure_hid_tap_started MUST acknowledge_install, restoring
        // TapHealth::Active and allowing key presses to fire!
        let ok_res = ensure_hid_tap_started_with(
            &fence,
            Arc::clone(&latch),
            Duration::from_secs(1),
            move |_install_gen, _latch_arg, ready_tx| {
                ready_tx.send(Ok(())).expect("send ready");
                Ok(())
            },
        );
        assert!(ok_res.is_ok());
        assert!(fence.is_ready());
        assert_eq!(latch.lock().tap_health(), TapHealth::Active);
        assert!(matches!(
            latch.lock().on_hid_key_down(
                KeyCode::SPACE,
                CGEventFlags::CGEventFlagCommand,
                false,
                false,
            ),
            LatchAction::FirePress(_)
        ));
    }
}
