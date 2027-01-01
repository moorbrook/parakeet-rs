//! Native NSWindow Settings UI.
//!
//! Opened from the menu bar's "Settings…" item. Lets the user:
//!
//! - Pick a new global hotkey by clicking the shortcut button and pressing
//!   any combo (the window catches the keystroke locally, doesn't fire the
//!   dictation flow).
//! - Switch among pause-friendly Tap, low-latency Tap Fast, and Hold
//!   (press-and-hold, release-to-paste) trigger modes.
//!
//! Save persists to `~/Library/Application Support/com.parakeet.rs/settings.json`
//! AND rebinds the global hotkey live without restarting the app.
//!
//! Threading: every method here must run on the main thread. Use the
//! `open(mtm)` entry point — it's called from a `#[unsafe(method)]` on the
//! menu controller, which AppKit guarantees runs on main.

use std::cell::{Cell, RefCell};
use std::ptr::{self, NonNull};

use block2::RcBlock;
use core_graphics::event::KeyCode;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{define_class, msg_send, sel, DefinedClass, MainThreadOnly, Message};
use objc2_app_kit::{
    NSAlert, NSAlertStyle, NSApplication, NSBackingStoreType, NSButton, NSColor, NSEvent,
    NSEventMask, NSEventModifierFlags, NSEventSubtype, NSEventType, NSPopUpButton, NSResponder,
    NSScreen, NSTextField, NSView, NSWindow, NSWindowDelegate, NSWindowStyleMask,
};
use objc2_foundation::{
    MainThreadMarker, NSNotification, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize, NSString,
};
use parking_lot::Mutex;

use crate::app::{
    glyphs_for_shortcut, is_capslock_token, validate_rewrite_settings, AppHandle,
};
use crate::hotkey::key_name_for_keycode;
use crate::settings::TriggerMode;

/// Monotonic system uptime in seconds (`CLOCK_UPTIME_RAW`), matching the clock
/// domain used by both `NSEvent::timestamp()` and `CGEventGetTimestamp()`.
fn monotonic_uptime_secs() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec` for Darwin `CLOCK_UPTIME_RAW`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) };
    if rc == 0 {
        ts.tv_sec as f64 + ts.tv_nsec as f64 / 1_000_000_000.0
    } else {
        0.0
    }
}

/// Exact hardware-timestamped edge captured by the Settings shortcut recorder.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CapturedEdge {
    keycode: Option<u16>,
    eject: bool,
    event_ts: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RecordingInterval {
    start_ts: f64,
    end_ts: f64,
    /// `true` for idle/close disarms (`[start_ts, end_ts]`), `false` for the
    /// preceding interval of a completed capture (`[start_ts, event_ts)`) so
    /// unrelated keys at `event_ts` are never falsely suppressed while delayed
    /// pre-capture keys inside `[start_ts, event_ts)` remain suppressed.
    closed_end: bool,
}

/// Tolerance (seconds) between `NSEvent::timestamp()` and
/// `CGEventGetTimestamp() / 1e9` for the same underlying HID event.
const EVENT_TS_MATCH_TOLERANCE_S: f64 = 0.005;

/// Maximum age (seconds) for retaining unmatched captured edges and recent
/// armed intervals before pruning (prevents unbounded stale matches while
/// surviving long callback stalls).
const CAPTURE_RETENTION_S: f64 = 15.0;

/// Maximum number of recent captured edges / intervals retained concurrently
/// so a second capture or idle cancel never overwrites an unprocessed one.
const MAX_RECENT_CAPTURES: usize = 8;
const MAX_RECENT_INTERVALS: usize = 8;

/// Single source of truth for shortcut-recording armed state and native
/// event-timestamp suppression checked across threads by the global HID tap,
/// Eject monitor, and main-thread Settings controller.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecorderSuppressor {
    recording_started_ts: Option<f64>,
    recent_captures: Vec<CapturedEdge>,
    recent_intervals: Vec<RecordingInterval>,
}

impl RecorderSuppressor {
    pub(crate) const fn new() -> Self {
        Self {
            recording_started_ts: None,
            recent_captures: Vec::new(),
            recent_intervals: Vec::new(),
        }
    }

    pub(crate) fn is_recording(&self) -> bool {
        self.recording_started_ts.is_some()
    }

    pub(crate) fn arm(&mut self, now_ts: f64) {
        self.recording_started_ts = Some(now_ts);
    }

    /// Disarm without a captured shortcut, preserving `[start_ts, now_ts]` so
    /// delayed HID/media callbacks that occurred while armed are still
    /// classified accurately against the recording interval.
    pub(crate) fn disarm_idle(&mut self, now_ts: f64) {
        if let Some(start_ts) = self.recording_started_ts.take() {
            let end_ts = now_ts.max(start_ts);
            self.prune_older_than(end_ts - CAPTURE_RETENTION_S);
            self.push_interval(RecordingInterval {
                start_ts,
                end_ts,
                closed_end: true,
            });
        }
    }

    pub(crate) fn record_capture(&mut self, keycode: Option<u16>, eject: bool, event_ts: f64) {
        let started_ts = self.recording_started_ts.take();
        self.prune_older_than(event_ts - CAPTURE_RETENTION_S);
        if let Some(start_ts) = started_ts {
            if event_ts > start_ts {
                self.push_interval(RecordingInterval {
                    start_ts,
                    end_ts: event_ts,
                    closed_end: false,
                });
            }
        }
        self.recent_captures.push(CapturedEdge {
            keycode,
            eject,
            event_ts,
        });
        if self.recent_captures.len() > MAX_RECENT_CAPTURES {
            let excess = self.recent_captures.len() - MAX_RECENT_CAPTURES;
            self.recent_captures.drain(..excess);
        }
    }

    fn push_interval(&mut self, interval: RecordingInterval) {
        self.recent_intervals.push(interval);
        if self.recent_intervals.len() > MAX_RECENT_INTERVALS {
            let excess = self.recent_intervals.len() - MAX_RECENT_INTERVALS;
            self.recent_intervals.drain(..excess);
        }
    }

    fn prune_older_than(&mut self, cutoff_ts: f64) {
        self.recent_captures.retain(|c| c.event_ts >= cutoff_ts);
        self.recent_intervals.retain(|iv| iv.end_ts >= cutoff_ts);
    }

    fn matches_active_or_recent_interval(&self, event_ts: f64) -> bool {
        if let Some(start_ts) = self.recording_started_ts {
            if event_ts + EVENT_TS_MATCH_TOLERANCE_S >= start_ts {
                return true;
            }
        }
        self.recent_intervals.iter().any(|iv| {
            let after_start = event_ts + EVENT_TS_MATCH_TOLERANCE_S >= iv.start_ts;
            let before_end = if iv.closed_end {
                event_ts <= iv.end_ts + EVENT_TS_MATCH_TOLERANCE_S
            } else {
                event_ts < iv.end_ts
            };
            after_start && before_end
        })
    }

    pub(crate) fn should_suppress_hid(&mut self, keycode: u16, event_ts: f64) -> bool {
        self.prune_older_than(event_ts - CAPTURE_RETENTION_S);
        // Classify preceding armed intervals `[start_ts, capture_ts)` BEFORE
        // matching `recent_captures` so a delayed same-key event arriving 4 ms
        // early inside the armed window cannot consume the captured edge
        // (Finding N).
        if self.matches_active_or_recent_interval(event_ts) {
            return true;
        }
        if let Some(pos) = self.recent_captures.iter().position(|c| {
            !c.eject
                && c.keycode == Some(keycode)
                && (event_ts - c.event_ts).abs() <= EVENT_TS_MATCH_TOLERANCE_S
        }) {
            self.recent_captures.remove(pos);
            return true;
        }
        false
    }

    pub(crate) fn should_suppress_eject(&mut self, event_ts: f64) -> bool {
        self.prune_older_than(event_ts - CAPTURE_RETENTION_S);
        if self.matches_active_or_recent_interval(event_ts) {
            return true;
        }
        if let Some(pos) = self.recent_captures.iter().position(|c| {
            c.eject && (event_ts - c.event_ts).abs() <= EVENT_TS_MATCH_TOLERANCE_S
        }) {
            self.recent_captures.remove(pos);
            return true;
        }
        false
    }
}

static RECORDER_STATE: Mutex<RecorderSuppressor> = Mutex::new(RecorderSuppressor::new());

pub fn is_recording_shortcut() -> bool {
    RECORDER_STATE.lock().is_recording()
}

fn arm_shortcut_recorder() {
    RECORDER_STATE.lock().arm(monotonic_uptime_secs());
}

fn disarm_shortcut_recorder_idle() {
    RECORDER_STATE.lock().disarm_idle(monotonic_uptime_secs());
}

fn disarm_with_captured_event(keycode: Option<u16>, eject: bool, event_ts: f64) {
    RECORDER_STATE
        .lock()
        .record_capture(keycode, eject, event_ts);
}

/// True when the passive HID event tap should ignore a fresh `KeyDown` /
/// Caps Lock `FlagsChanged` because shortcut recording is armed or `event_ts`
/// matches a recently recorded event.
pub fn should_suppress_hid_trigger(keycode: u16, event_ts: f64) -> bool {
    RECORDER_STATE.lock().should_suppress_hid(keycode, event_ts)
}

/// True when the Eject media monitor should ignore a fresh press because
/// shortcut recording is armed or `event_ts` matches a recently recorded
/// Eject event.
pub fn should_suppress_eject_trigger(event_ts: f64) -> bool {
    RECORDER_STATE.lock().should_suppress_eject(event_ts)
}

/// Explicit state of the trigger-mode popup so selecting Caps Lock temporarily
/// locks the popup visually to Hold without ever overwriting the user's saved
/// Tap/TapFast/Hold choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModePopupState {
    Editable(TriggerMode),
    LockedForCapsLock { preserved: TriggerMode },
}

impl Default for ModePopupState {
    fn default() -> Self {
        Self::Editable(TriggerMode::Tap)
    }
}

impl ModePopupState {
    pub(crate) fn on_hotkey_selected(self, is_capslock: bool, current_popup: TriggerMode) -> Self {
        if is_capslock {
            let preserved = match self {
                Self::Editable(_) => current_popup,
                Self::LockedForCapsLock { preserved } => preserved,
            };
            Self::LockedForCapsLock { preserved }
        } else {
            match self {
                Self::Editable(_) => Self::Editable(current_popup),
                Self::LockedForCapsLock { preserved } => Self::Editable(preserved),
            }
        }
    }

    pub(crate) fn persisted_mode(self, current_popup: TriggerMode) -> TriggerMode {
        match self {
            Self::Editable(_) => current_popup,
            Self::LockedForCapsLock { preserved } => preserved,
        }
    }
}

const WINDOW_W: f64 = 480.0;
const WINDOW_H: f64 = 560.0;
const ROW_H: f64 = 26.0;
const LABEL_W: f64 = 130.0;
const PAD: f64 = 20.0;

#[derive(Default)]
struct Ivars {
    /// Newly captured hotkey token waiting for Save, or `None` if unchanged.
    pending_hotkey: RefCell<Option<String>>,
    /// Explicit popup lock state preserving the user's non-Caps-Lock mode.
    mode_popup_state: Cell<ModePopupState>,
    shortcut_button: RefCell<Option<Retained<NSButton>>>,
    mode_popup: RefCell<Option<Retained<NSPopUpButton>>>,
    rewrite_popup: RefCell<Option<Retained<NSPopUpButton>>>,
    rewrite_model_field: RefCell<Option<Retained<NSTextField>>>,
    rewrite_variant_field: RefCell<Option<Retained<NSTextField>>>,
}

/// Single-instance handle to the live settings window + its controller.
/// Held in a `thread_local!` because both objects are AppKit and must only
/// be touched from the main thread — that constraint also makes the
/// "exactly one instance" semantics automatic.
struct LiveSettings {
    controller: Retained<SettingsController>,
    window: Retained<RecordingWindow>,
}

thread_local! {
    static LIVE_SETTINGS: RefCell<Option<LiveSettings>> = const { RefCell::new(None) };
    /// Detached closing Settings instances retained on the main thread until
    /// `windowWillClose:` returns, so deferred drops never touch a newly opened
    /// `LIVE_SETTINGS` window.
    static CLOSING_SETTINGS: RefCell<Vec<LiveSettings>> = const { RefCell::new(Vec::new()) };
    /// Local NSEvent monitor installed only while shortcut recording is armed.
    /// Kept in main-thread TLS so teardown can be safely deferred past the
    /// monitor's own dispatch frame.
    static LOCAL_RECORDER_MONITOR: RefCell<Option<Retained<AnyObject>>> = const { RefCell::new(None) };
}

fn with_live_controller<R>(f: impl FnOnce(&SettingsController) -> R) -> Option<R> {
    LIVE_SETTINGS.with(|slot| slot.borrow().as_ref().map(|l| f(&l.controller)))
}

fn remove_local_recorder_monitor() {
    let token = LOCAL_RECORDER_MONITOR.with(|slot| slot.borrow_mut().take());
    if let Some(token) = token {
        // SAFETY: `token` was created by `addLocalMonitorForEventsMatchingMask_handler`
        // on the main thread and is removed once here on the main thread.
        unsafe { NSEvent::removeMonitor(&token) };
    }
}

define_class!(
    /// Window delegate + action target. One per Settings window.
    #[unsafe(super = NSResponder)]
    #[thread_kind = MainThreadOnly]
    #[ivars = Ivars]
    struct SettingsController;

    unsafe impl NSObjectProtocol for SettingsController {}

    unsafe impl NSWindowDelegate for SettingsController {
        #[unsafe(method(windowDidResignKey:))]
        fn window_did_resign_key(&self, _note: &NSNotification) {
            crate::objc_util::selector_guard("windowDidResignKey:", || {
                if is_recording_shortcut() {
                    self.cancel_recording();
                }
            });
        }

        #[unsafe(method(windowWillClose:))]
        fn window_will_close(&self, _note: &NSNotification) {
            crate::objc_util::selector_guard("windowWillClose:", || {
                self.stop_recording();
                // Detach `LIVE_SETTINGS` synchronously into `CLOSING_SETTINGS`
                // so a racing `open()` immediately creates a fresh window
                // instead of resurrecting this closing one, while deferring the
                // actual `Drop` of the detached handles past `windowWillClose:`
                // so ObjC's active receiver pointer stays valid until return.
                let closing = LIVE_SETTINGS.with(|slot| slot.borrow_mut().take());
                if let Some(closing) = closing {
                    CLOSING_SETTINGS.with(|queue| queue.borrow_mut().push(closing));
                    DispatchQueue::main().exec_async(|| {
                        CLOSING_SETTINGS.with(|queue| queue.borrow_mut().clear());
                    });
                }
            });
        }
    }

    impl SettingsController {
        /// "Save" button action. Read controls, call App::apply_settings.
        /// Body in `save_inner` so the selector itself is just the
        /// panic-guard wrapper.
        #[unsafe(method(save:))]
        fn save(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("save:", || self.save_inner());
        }

        /// "Edit Vocabulary…" — hand `vocabulary.txt` to whatever the
        /// user's default editor for .txt is.
        ///
        /// A plain text file beats an in-window text view here: the
        /// list is something people paste into, sort, diff, and keep in
        /// their dotfiles, and NSTextView would give us a worse editor
        /// than the one they already have. The tradeoff is that edits
        /// land out-of-band, which is why Save re-fingerprints the file
        /// and rebuilds the recogniser (see `App::apply_settings`).
        #[unsafe(method(editVocabulary:))]
        fn edit_vocabulary(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("editVocabulary:", || {
                let Some(app) = AppHandle::get() else { return };
                let path = app.settings.vocabulary_path();
                // Seed the starter file so the editor never opens on a
                // blank buffer with no hint about the format.
                if let Err(e) = crate::vocabulary::ensure_template(&path) {
                    log::error!("creating vocabulary template: {e:#}");
                    return;
                }
                let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(
                    &path.to_string_lossy(),
                ));
                let ws = objc2_app_kit::NSWorkspace::sharedWorkspace();
                if !ws.openURL(&url) {
                    log::error!("NSWorkspace refused to open {}", path.display());
                }
            });
        }

        #[unsafe(method(cancel:))]
        fn cancel(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("cancel:", || {
                self.stop_recording();
                self.close_window();
            });
        }

        /// "Record Shortcut" button. Ends active field editing, arms the
        /// recorder, and installs a local event monitor so shortcuts (including
        /// `⌘`-chords and `Esc`) are captured before field editors or menu
        /// equivalents consume them.
        #[unsafe(method(beginRecording:))]
        fn begin_recording(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("beginRecording:", || {
                // Commit and dismiss any active NSTextField field editor so
                // keystrokes never land in the model/variant fields.
                LIVE_SETTINGS.with(|slot| {
                    if let Some(live) = slot.borrow().as_ref() {
                        let _ = live.window.makeFirstResponder(None);
                    }
                });
                arm_shortcut_recorder();
                install_local_recorder_monitor();
                if let Some(btn) = self.ivars().shortcut_button.borrow().as_ref() {
                    btn.setTitle(&NSString::from_str("Press a shortcut… (Esc to cancel)"));
                }
            });
        }

        /// Processes a captured shortcut event while armed. Disarms immediately
        /// after the first valid non-repeat shortcut or on bare Escape.
        #[unsafe(method(captureKey:))]
        fn capture_key(&self, event: &NSEvent) {
            crate::objc_util::selector_guard("captureKey:", || {
                if !is_recording_shortcut() {
                    return;
                }
                if is_bare_escape(event) {
                    disarm_with_captured_event(Some(KeyCode::ESCAPE), false, event.timestamp());
                    self.cancel_recording();
                    return;
                }
                if let Some(token) = ns_event_to_token(event) {
                    let is_eject = is_eject_keydown(event);
                    let captured_code = (!is_eject).then(|| event.keyCode());
                    disarm_with_captured_event(captured_code, is_eject, event.timestamp());
                    let glyphs = glyphs_for_shortcut(&token);
                    *self.ivars().pending_hotkey.borrow_mut() = Some(token.clone());
                    self.stop_recording();
                    if let Some(btn) = self.ivars().shortcut_button.borrow().as_ref() {
                        btn.setTitle(&NSString::from_str(&glyphs));
                    }
                    self.refresh_mode_popup_for(&token);
                } else if event.r#type() == NSEventType::KeyDown && !event.isARepeat() {
                    if let Some(btn) = self.ivars().shortcut_button.borrow().as_ref() {
                        btn.setTitle(&NSString::from_str(
                            "Unsupported key — try another (Esc to cancel)",
                        ));
                    }
                }
            });
        }
    }
);

impl SettingsController {
    fn current_displayed_hotkey(&self) -> String {
        if let Some(pending) = self.ivars().pending_hotkey.borrow().as_ref() {
            return pending.clone();
        }
        AppHandle::get()
            .map_or_else(|| "CmdOrCtrl+Shift+Space".to_string(), |a| a.settings.load().hotkey)
    }

    fn stop_recording(&self) {
        disarm_shortcut_recorder_idle();
        // Remove the local event monitor on the next main-queue turn so we
        // never call `removeMonitor:` re-entrantly from inside its own block.
        DispatchQueue::main().exec_async(|| {
            if !is_recording_shortcut() {
                remove_local_recorder_monitor();
            }
        });
    }

    fn cancel_recording(&self) {
        self.stop_recording();
        let current = self.current_displayed_hotkey();
        if let Some(btn) = self.ivars().shortcut_button.borrow().as_ref() {
            btn.setTitle(&NSString::from_str(&glyphs_for_shortcut(&current)));
        }
    }

    /// Inner body of the `save:` selector. Validates inputs before saving; on
    /// validation or persistence failure, displays an alert and keeps the
    /// Settings window open so the user can correct the problem.
    fn save_inner(&self) {
        if is_recording_shortcut() {
            self.cancel_recording();
        } else {
            self.stop_recording();
        }
        let Some(app) = AppHandle::get() else {
            return;
        };
        let mut new = app.settings.load();

        if let Some(token) = self.ivars().pending_hotkey.borrow().clone() {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                if let Err(e) = crate::hotkey::parse(trimmed) {
                    self.show_error_alert("Invalid Hotkey", &format!("Could not use shortcut {trimmed:?}: {e}"));
                    return;
                }
                new.hotkey = trimmed.to_string();
            }
        }
        // Preserve the user's underlying Tap/TapFast/Hold preference when Caps
        // Lock is bound (Caps Lock's Hold semantics are applied at runtime only).
        let current_popup_mode = self
            .ivars()
            .mode_popup
            .borrow()
            .as_ref()
            .map_or(new.trigger_mode, |p| popup_index_to_mode(p.indexOfSelectedItem()));
        new.trigger_mode = self
            .ivars()
            .mode_popup_state
            .get()
            .persisted_mode(current_popup_mode);
        if !is_capslock_token(&new.hotkey) {
            self.ivars()
                .mode_popup_state
                .set(ModePopupState::Editable(new.trigger_mode));
        }
        if let Some(popup) = self.ivars().rewrite_popup.borrow().as_ref() {
            new.rewrite_enabled = popup.indexOfSelectedItem() == 1;
        }
        let raw_model = self
            .ivars()
            .rewrite_model_field
            .borrow()
            .as_ref()
            .map_or_else(String::new, |f| f.stringValue().to_string());
        let raw_variant = self
            .ivars()
            .rewrite_variant_field
            .borrow()
            .as_ref()
            .map_or_else(String::new, |f| f.stringValue().to_string());

        match validate_rewrite_settings(&raw_model, &raw_variant) {
            Ok((model, variant)) => {
                new.rewrite_model = model;
                new.rewrite_variant = variant;
            }
            Err(msg) => {
                self.show_error_alert("Invalid Rewrite Settings", &msg);
                return;
            }
        }

        if let Err(e) = app.apply_settings(&new) {
            log::error!("save settings failed: {e:#}");
            self.show_error_alert("Could Not Save Settings", &format!("{e:#}"));
            return;
        }
        self.close_window();
    }

    fn show_error_alert(&self, title: &str, message: &str) {
        let mtm = self.mtm();
        let alert = NSAlert::new(mtm);
        alert.setMessageText(&NSString::from_str(title));
        alert.setInformativeText(&NSString::from_str(message));
        alert.setAlertStyle(NSAlertStyle::Warning);
        let _ = alert.addButtonWithTitle(&NSString::from_str("OK"));
        let _ = alert.runModal();
    }
}

impl SettingsController {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Ivars::default());
        // SAFETY: `this` is freshly allocated with initialized Rust ivars;
        // NSResponder's `init` is the designated superclass initializer.
        unsafe { msg_send![super(this), init] }
    }

    /// Lock or unlock the trigger-mode popup based on the active binding while
    /// preserving the user's underlying preference inside [`ModePopupState`].
    fn refresh_mode_popup_for(&self, token: &str) {
        let Some(popup) = self.ivars().mode_popup.borrow().clone() else {
            return;
        };
        let current_popup = popup_index_to_mode(popup.indexOfSelectedItem());
        let next = self
            .ivars()
            .mode_popup_state
            .get()
            .on_hotkey_selected(is_capslock_token(token), current_popup);
        self.ivars().mode_popup_state.set(next);
        match next {
            ModePopupState::LockedForCapsLock { .. } => {
                popup.selectItemAtIndex(2); // 2 = Hold (visual indicator only)
                popup.setEnabled(false);
            }
            ModePopupState::Editable(mode) => {
                popup.selectItemAtIndex(mode_to_popup_index(mode));
                popup.setEnabled(true);
            }
        }
    }

    fn close_window(&self) {
        // Defer the close + drop to the next runloop tick.
        //
        // Why: callers reach `close_window` from inside an ObjC selector
        // on `self`. The only strong ref to `self` lives in
        // LIVE_SETTINGS. Dropping it synchronously here would release
        // `self` while ObjC is still mid-dispatch on it — a textbook
        // use-after-free, even though `self` is just a `&` borrow.
        //
        // `DispatchQueue::main().exec_async` runs the closure on the
        // next runloop iteration, after the current selector has
        // returned. By then ObjC no longer holds the receiver pointer.
        DispatchQueue::main().exec_async(move || {
            // Same take-before-close ordering as before, for the same
            // reason: windowWillClose fires synchronously from `close()`
            // and re-enters `drop_live_settings`; if the slot is already
            // empty that re-entry short-circuits.
            let live = LIVE_SETTINGS.with(|slot| slot.borrow_mut().take());
            if let Some(live) = live {
                live.window.close();
                // `live` drops here; the controller + window both
                // deallocate at this point.
            }
        });
    }
}

// Custom NSWindow subclass for Settings. Normal key handling delegates
// straight to `NSWindow` (`super`) so keyboard navigation and text fields
// work normally; armed shortcut recording uses a window-scoped local
// NSEvent monitor installed for the duration of recording.
define_class!(
    #[unsafe(super = NSWindow)]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct RecordingWindow;

    unsafe impl NSObjectProtocol for RecordingWindow {}

    impl RecordingWindow {
        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &NSEvent) {
            crate::objc_util::selector_guard("RecordingWindow.keyDown:", || {
                if is_recording_shortcut() {
                    forward_to_live_controller(event);
                } else {
                    // SAFETY: forwarding unhandled keyDown to superclass `NSWindow`.
                    unsafe {
                        let _: () = msg_send![super(self), keyDown: event];
                    }
                }
            });
        }

        #[unsafe(method(flagsChanged:))]
        fn flags_changed(&self, event: &NSEvent) {
            crate::objc_util::selector_guard("RecordingWindow.flagsChanged:", || {
                if is_recording_shortcut() && event.keyCode() == KeyCode::CAPS_LOCK {
                    forward_to_live_controller(event);
                } else {
                    // SAFETY: forwarding unhandled flagsChanged to superclass `NSWindow`.
                    unsafe {
                        let _: () = msg_send![super(self), flagsChanged: event];
                    }
                }
            });
        }
    }
);

fn event_targets_settings_window(event: &NSEvent) -> bool {
    LIVE_SETTINGS.with(|slot| {
        let slot = slot.borrow();
        let Some(live) = slot.as_ref() else {
            return false;
        };
        if !live.window.isKeyWindow() {
            return false;
        }
        // SystemDefined events (Eject) arrive with `window == nil` even while
        // Settings is the key window; require key window above.
        if event.r#type() == NSEventType::SystemDefined {
            return true;
        }
        // SAFETY: `event.window` returns an optional `NSWindow*`; compare
        // pointer identity against our live Settings window.
        let event_win: Option<Retained<NSWindow>> = unsafe { msg_send![event, window] };
        let Some(event_win) = event_win else {
            return false;
        };
        let settings_ptr: *const NSWindow = (&*live.window as &NSWindow) as *const NSWindow;
        let event_ptr: *const NSWindow = (&*event_win) as *const NSWindow;
        std::ptr::eq(settings_ptr, event_ptr)
    })
}

fn install_local_recorder_monitor() {
    let already_installed = LOCAL_RECORDER_MONITOR.with(|slot| slot.borrow().is_some());
    if already_installed {
        return;
    }
    let block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        if !is_recording_shortcut() {
            return event.as_ptr();
        }
        // SAFETY: AppKit passes a valid non-null NSEvent for this synchronous callback.
        let event_ref: &NSEvent = unsafe { event.as_ref() };
        if !event_targets_settings_window(event_ref) {
            return event.as_ptr();
        }
        let event_type = event_ref.r#type();
        let should_consume = match event_type {
            NSEventType::KeyDown => true,
            NSEventType::FlagsChanged => event_ref.keyCode() == KeyCode::CAPS_LOCK,
            NSEventType::SystemDefined => is_eject_keydown(event_ref),
            _ => false,
        };
        if !should_consume {
            return event.as_ptr();
        }
        forward_to_live_controller(event_ref);
        ptr::null_mut()
    });
    let mask = NSEventMask::KeyDown | NSEventMask::FlagsChanged | NSEventMask::SystemDefined;
    // SAFETY: `block` returns either the original `NSEvent` pointer or null to consume it.
    let token = unsafe { NSEvent::addLocalMonitorForEventsMatchingMask_handler(mask, &block) };
    LOCAL_RECORDER_MONITOR.with(|slot| {
        *slot.borrow_mut() = token;
    });
}

fn is_eject_keydown(event: &NSEvent) -> bool {
    if event.r#type() != NSEventType::SystemDefined
        || event.subtype() != NSEventSubtype::ScreenChanged
    {
        return false;
    }
    let data1 = event.data1();
    let keytype = ((data1 & 0xFFFF_0000) >> 16) as i32;
    let keystate = ((data1 & 0xFF00) >> 8) as i32;
    let is_repeat = (data1 & 0x0001) != 0;
    keytype == 14 && keystate == 0x0A && !is_repeat
}

fn is_bare_escape(event: &NSEvent) -> bool {
    if event.r#type() != NSEventType::KeyDown || event.keyCode() != KeyCode::ESCAPE {
        return false;
    }
    let mods = event.modifierFlags()
        & (NSEventModifierFlags::Command
            | NSEventModifierFlags::Option
            | NSEventModifierFlags::Shift
            | NSEventModifierFlags::Control);
    mods.is_empty()
}

fn popup_index_to_mode(index: isize) -> TriggerMode {
    match index {
        1 => TriggerMode::TapFast,
        2 => TriggerMode::Hold,
        _ => TriggerMode::Tap,
    }
}

fn mode_to_popup_index(mode: TriggerMode) -> isize {
    match mode {
        TriggerMode::Tap => 0,
        TriggerMode::TapFast => 1,
        TriggerMode::Hold => 2,
    }
}

fn forward_to_live_controller(event: &NSEvent) {
    // objc2 0.6 sends typed `&NSEvent` arguments through `msg_send!`
    // without a manual pointer cast — the runtime glue marshalls it
    // as an ObjC `id`. The previous `obj as *mut NSObject` cast
    // bypassed retain tracking for no benefit.
    let _ = with_live_controller(|c| {
        // SAFETY: `c` is the live main-thread controller retained in
        // LIVE_SETTINGS, `event` is valid for this synchronous dispatch, and
        // captureKey: is declared with the matching NSEvent argument type.
        unsafe {
            let _: () = msg_send![c, captureKey: event];
        }
    });
}

/// Open the Settings window, or focus the existing one if it's already up.
/// This is the only public entry point; the menu-action selector and any
/// future call site both flow through here.
pub fn open(mtm: MainThreadMarker) {
    // Dedupe: if a window is already live, just bring it back to the front.
    let already_open = LIVE_SETTINGS.with(|slot| slot.borrow().as_ref().map(|l| l.window.clone()));
    if let Some(existing) = already_open {
        let ns_app = NSApplication::sharedApplication(mtm);
        // Use the non-deprecated `activate` (matches main.rs). The old
        // `activateIgnoringOtherApps(true)` is documented for removal in
        // a future objc2-app-kit minor bump.
        ns_app.activate();
        existing.makeKeyAndOrderFront(None);
        // See `orderFrontRegardless` rationale in the create path below.
        existing.orderFrontRegardless();
        return;
    }

    let controller = SettingsController::new(mtm);

    // Window frame: NSWindow expects bottom-left origin. We center after.
    let frame = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(WINDOW_W, WINDOW_H));
    let mask =
        NSWindowStyleMask::Titled | NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable;
    // SAFETY: `alloc` is consumed exactly once after its Rust ivars are set;
    // the selector and typed arguments match NSWindow's designated frame
    // initializer and `mtm` proves main-thread execution.
    let window: Retained<RecordingWindow> = unsafe {
        let alloc = RecordingWindow::alloc(mtm).set_ivars(());
        msg_send![
            super(alloc),
            initWithContentRect: frame,
            styleMask: mask,
            backing: NSBackingStoreType::Buffered,
            defer: false,
        ]
    };
    // SAFETY: `window` is fully initialized and main-thread confined. Keeping
    // AppKit from releasing it on close is required because LIVE_SETTINGS owns
    // the corresponding retained Rust handle.
    unsafe { window.setReleasedWhenClosed(false) };
    window.setTitle(&NSString::from_str("Parakeet Settings"));
    // State restoration: AppKit autosaves the frame (position + size)
    // under this name into NSUserDefaults, restored on the next open.
    // Cheaper than implementing NSWindowRestoration for a single
    // floating settings window.
    window.setFrameAutosaveName(&NSString::from_str("ParakeetSettings"));

    // Build form contents.
    let content = window.contentView().expect("window must have content view");
    let settings = AppHandle::get().map(|a| a.settings.load());

    // --- Row 1: Hotkey -----------------------------------------------------
    let row1_y = WINDOW_H - PAD - ROW_H - 30.0;
    add_label(mtm, &content, "Hotkey", PAD, row1_y);

    let shortcut_initial = settings
        .as_ref()
        .map_or_else(|| "⌘⇧Space".to_string(), |s| glyphs_for_shortcut(&s.hotkey));
    let shortcut_btn = make_button(
        mtm,
        &shortcut_initial,
        &controller,
        sel!(beginRecording:),
        NSPoint::new(PAD + LABEL_W, row1_y - 4.0),
        NSSize::new(WINDOW_W - PAD * 2.0 - LABEL_W, ROW_H + 4.0),
    );
    content.addSubview(&shortcut_btn);
    *controller.ivars().shortcut_button.borrow_mut() = Some(shortcut_btn);

    // --- Row 2: Trigger mode ----------------------------------------------
    let row2_y = row1_y - ROW_H - 20.0;
    add_label(mtm, &content, "Trigger", PAD, row2_y);

    let saved_mode = settings
        .as_ref()
        .map_or(TriggerMode::Tap, |s| s.trigger_mode);
    controller
        .ivars()
        .mode_popup_state
        .set(ModePopupState::Editable(saved_mode));

    let popup = make_popup(
        mtm,
        &[
            "Tap — pause-friendly auto-stop",
            "Tap Fast — 90 ms auto-stop",
            "Hold — release to paste",
        ],
        mode_to_popup_index(saved_mode),
        NSPoint::new(PAD + LABEL_W, row2_y - 4.0),
        NSSize::new(WINDOW_W - PAD * 2.0 - LABEL_W, ROW_H + 4.0),
    );
    content.addSubview(&popup);
    *controller.ivars().mode_popup.borrow_mut() = Some(popup);

    // If the persisted binding is Caps Lock, lock the popup visually to Hold
    // without overwriting `saved_trigger_mode`.
    if let Some(s) = settings.as_ref() {
        controller.refresh_mode_popup_for(&s.hotkey);
    }

    // --- Row 3: Hint text --------------------------------------------------
    let row3_y = row2_y - ROW_H - 10.0;
    add_hint(
        mtm,
        &content,
        "Tap: waits through natural pauses before stopping.\n\
         Tap Fast: lowest latency for short commands; long pauses may stop.\n\
         Hold: press and hold while speaking, release to paste.\n\
         Caps Lock: tap to start, tap again to paste. Trigger mode locked.",
        PAD,
        row3_y - 50.0,
        WINDOW_W - PAD * 2.0,
        76.0,
    );

    // --- Section divider: Post-processing --------------------------------
    let section_y = row3_y - 80.0;
    add_section_label(mtm, &content, "Post-processing", PAD, section_y);

    // --- Row 4: Rewrite popup ---------------------------------------------
    let row4_y = section_y - ROW_H - 10.0;
    add_label(mtm, &content, "Rewrite", PAD, row4_y);
    let rewrite_popup = make_popup(
        mtm,
        &[
            "Off — paste the local transcript",
            "On — rewrite through running OpenCode",
        ],
        if settings.as_ref().is_some_and(|s| s.rewrite_enabled) {
            1
        } else {
            0
        },
        NSPoint::new(PAD + LABEL_W, row4_y - 4.0),
        NSSize::new(WINDOW_W - PAD * 2.0 - LABEL_W, ROW_H + 4.0),
    );
    content.addSubview(&rewrite_popup);
    *controller.ivars().rewrite_popup.borrow_mut() = Some(rewrite_popup);

    // --- Row 5: Rewrite model ---------------------------------------------
    let row5_y = row4_y - ROW_H - 8.0;
    add_label(mtm, &content, "OpenCode model", PAD, row5_y);
    let model_field = NSTextField::textFieldWithString(
        &NSString::from_str(settings.as_ref().map_or("", |s| s.rewrite_model.as_str())),
        mtm,
    );
    model_field.setUsesSingleLineMode(true);
    model_field.setPlaceholderString(Some(&NSString::from_str("provider/model (empty: default)")));
    let variant_w = 70.0;
    let model_w = WINDOW_W - PAD * 2.0 - LABEL_W - variant_w - 8.0;
    model_field.setFrame(NSRect::new(
        NSPoint::new(PAD + LABEL_W, row5_y - 4.0),
        NSSize::new(model_w, ROW_H),
    ));
    content.addSubview(&model_field);
    *controller.ivars().rewrite_model_field.borrow_mut() = Some(model_field);
    let variant_field = NSTextField::textFieldWithString(
        &NSString::from_str(settings.as_ref().map_or("", |s| s.rewrite_variant.as_str())),
        mtm,
    );
    variant_field.setUsesSingleLineMode(true);
    variant_field.setPlaceholderString(Some(&NSString::from_str("variant")));
    variant_field.setFrame(NSRect::new(
        NSPoint::new(PAD + LABEL_W + model_w + 8.0, row5_y - 4.0),
        NSSize::new(variant_w, ROW_H),
    ));
    content.addSubview(&variant_field);
    *controller.ivars().rewrite_variant_field.borrow_mut() = Some(variant_field);

    // --- Rewrite hint ----------------------------------------------------
    let hint_y = row5_y - 28.0;
    add_hint(
        mtm,
        &content,
        "Uses the OpenCode service already running on this Mac; never starts it.\n\
         If it is absent, slow or fails, the local transcript is pasted.",
        PAD,
        hint_y - 32.0,
        WINDOW_W - PAD * 2.0,
        44.0,
    );

    // --- Section divider: Vocabulary --------------------------------------
    let vocab_section_y = hint_y - 48.0;
    add_section_label(mtm, &content, "Vocabulary", PAD, vocab_section_y);

    // --- Row 6: Edit-vocabulary button ------------------------------------
    let row6_y = vocab_section_y - ROW_H - 10.0;
    add_label(mtm, &content, "Custom terms", PAD, row6_y);
    let vocab_btn = make_button(
        mtm,
        "Edit Vocabulary…",
        &controller,
        sel!(editVocabulary:),
        NSPoint::new(PAD + LABEL_W, row6_y - 4.0),
        NSSize::new(WINDOW_W - PAD * 2.0 - LABEL_W, ROW_H + 4.0),
    );
    content.addSubview(&vocab_btn);

    // --- Row 7: Vocabulary hint -------------------------------------------
    let row7_y = row6_y - 30.0;
    add_hint(
        mtm,
        &content,
        "Names, jargon, and product names Parakeet mishears. One per\n\
         line, spelled how you want them transcribed. Opens in your\n\
         text editor; click Save here afterwards to apply.",
        PAD,
        row7_y - 50.0,
        WINDOW_W - PAD * 2.0,
        60.0,
    );

    // --- Row 8: Buttons (bottom-right) ------------------------------------
    let btn_w = 90.0;
    let btn_h = 28.0;
    let btn_y = PAD;
    let save_btn = make_button(
        mtm,
        "Save",
        &controller,
        sel!(save:),
        NSPoint::new(WINDOW_W - PAD - btn_w, btn_y),
        NSSize::new(btn_w, btn_h),
    );
    save_btn.setKeyEquivalent(&NSString::from_str("\r")); // Return
    let cancel_btn = make_button(
        mtm,
        "Cancel",
        &controller,
        sel!(cancel:),
        NSPoint::new(WINDOW_W - PAD * 2.0 - btn_w * 2.0 + 10.0, btn_y),
        NSSize::new(btn_w, btn_h),
    );
    cancel_btn.setKeyEquivalent(&NSString::from_str("\u{1b}")); // Escape
    content.addSubview(&save_btn);
    content.addSubview(&cancel_btn);

    // Wire the window delegate and store both halves in the singleton
    // slot. No back-pointer from the window to the controller — that was
    // the retain cycle. The window's keyDown / flagsChanged forwarders
    // read the controller out of the slot on each event.
    let delegate_proto = ProtocolObject::from_ref(&*controller);
    window.setDelegate(Some(delegate_proto));
    LIVE_SETTINGS.with(|slot| {
        *slot.borrow_mut() = Some(LiveSettings {
            controller: controller.clone(),
            window: window.clone(),
        });
    });

    // Position on the screen containing the user's cursor (where they
    // just clicked our menu-bar item), not necessarily the "main"
    // screen. `NSWindow::center` uses `NSScreen::mainScreen`, which on
    // a multi-display Mac is whichever screen has the keyboard focus —
    // often NOT the screen the user is looking at when they invoke us.
    center_on_cursor_screen(mtm, &window);
    let ns_app = NSApplication::sharedApplication(mtm);
    ns_app.activate();
    window.makeKeyAndOrderFront(None);
    // LSUIElement apps (menu-bar agents) don't reliably steal focus
    // from another foreground app via `activate()` alone — observed
    // symptom: Settings opens BEHIND the previously-active window.
    // `orderFrontRegardless` skips the cooperative activation check
    // and forces the window above whatever's currently frontmost.
    // The window still doesn't become key in another app's space,
    // but the user can see it and click to focus, which is the
    // important part.
    window.orderFrontRegardless();
}

/// Center `window` on whichever `NSScreen` currently contains the
/// mouse cursor. Falls back to the main screen if no screen contains
/// the cursor (rare; happens during display reconfiguration).
fn center_on_cursor_screen(mtm: MainThreadMarker, window: &RecordingWindow) {
    let mouse = NSEvent::mouseLocation();
    let screen = NSScreen::screens(mtm)
        .iter()
        .find(|s| {
            let frame = s.frame();
            mouse.x >= frame.origin.x
                && mouse.x < frame.origin.x + frame.size.width
                && mouse.y >= frame.origin.y
                && mouse.y < frame.origin.y + frame.size.height
        })
        .map(|s| s.retain())
        .or_else(|| NSScreen::mainScreen(mtm));
    let Some(screen) = screen else {
        return;
    };
    let visible = screen.visibleFrame();
    let win_frame = window.frame();
    let x = visible.origin.x + (visible.size.width - win_frame.size.width) / 2.0;
    let y = visible.origin.y + (visible.size.height - win_frame.size.height) / 2.0;
    let target = NSRect::new(NSPoint::new(x, y), win_frame.size);
    window.setFrame_display(target, true);
}

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------

fn add_label(mtm: MainThreadMarker, parent: &NSView, text: &str, x: f64, y: f64) {
    let label = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    label.setFrame(NSRect::new(NSPoint::new(x, y), NSSize::new(LABEL_W, ROW_H)));
    label.setTextColor(Some(&NSColor::labelColor()));
    parent.addSubview(&label);
}

fn add_hint(mtm: MainThreadMarker, parent: &NSView, text: &str, x: f64, y: f64, w: f64, h: f64) {
    let label = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    label.setFrame(NSRect::new(NSPoint::new(x, y), NSSize::new(w, h)));
    label.setTextColor(Some(&NSColor::secondaryLabelColor()));
    // 11pt secondary text for the description; the system label colour gives
    // appropriate contrast in light and dark.
    parent.addSubview(&label);
}

/// Bold section heading, full-width above its rows. Used to break the
/// window up into Hotkey / Post-processing groups.
fn add_section_label(mtm: MainThreadMarker, parent: &NSView, text: &str, x: f64, y: f64) {
    let label = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    label.setFrame(NSRect::new(
        NSPoint::new(x, y),
        NSSize::new(WINDOW_W - PAD * 2.0, ROW_H),
    ));
    label.setTextColor(Some(&NSColor::labelColor()));
    // System font, bold, slightly larger than the row labels.
    let font = objc2_app_kit::NSFont::boldSystemFontOfSize(13.0);
    label.setFont(Some(&font));
    parent.addSubview(&label);
}

fn make_button(
    mtm: MainThreadMarker,
    title: &str,
    target: &SettingsController,
    action: objc2::runtime::Sel,
    origin: NSPoint,
    size: NSSize,
) -> Retained<NSButton> {
    let btn = NSButton::new(mtm);
    btn.setTitle(&NSString::from_str(title));
    btn.setFrame(NSRect::new(origin, size));
    // SAFETY: LIVE_SETTINGS retains the target while its controls are live,
    // and each caller supplies a selector declared on SettingsController with
    // the standard single-sender action ABI.
    unsafe {
        btn.setTarget(Some(target.as_ref()));
        btn.setAction(Some(action));
    }
    // System rounded button (Rounded is the modern alias of the older
    // "Rounded" bezel style; the deprecation note is just about naming, the
    // visual is unchanged).
    btn.setBezelStyle(objc2_app_kit::NSBezelStyle::Push);
    btn
}

fn make_popup(
    mtm: MainThreadMarker,
    items: &[&str],
    selected: isize,
    origin: NSPoint,
    size: NSSize,
) -> Retained<NSPopUpButton> {
    let frame = NSRect::new(origin, size);
    // SAFETY: the allocated object is consumed once by NSPopUpButton's public
    // designated initializer with matching NSRect and BOOL encodings; `mtm`
    // proves main-thread construction.
    let popup: Retained<NSPopUpButton> = unsafe {
        msg_send![
            NSPopUpButton::alloc(mtm),
            initWithFrame: frame,
            pullsDown: false,
        ]
    };
    for item in items {
        popup.addItemWithTitle(&NSString::from_str(item));
    }
    if selected >= 0 && (selected as usize) < items.len() {
        popup.selectItemAtIndex(selected);
    }
    popup
}

/// Build a persisted hotkey token from modifier flags + physical virtual
/// keycode. Extracted as pure Rust so chord formatting (including `Cmd+Ctrl`,
/// shifted digits, punctuation, and F20) is directly unit-testable.
fn format_chord_token(flags: NSEventModifierFlags, keycode: u16) -> Option<String> {
    let key = key_name_for_keycode(keycode)?;
    let mut parts: Vec<&'static str> = Vec::with_capacity(5);
    if flags.contains(NSEventModifierFlags::Command) {
        parts.push("CmdOrCtrl");
    }
    if flags.contains(NSEventModifierFlags::Option) {
        parts.push("Alt");
    }
    if flags.contains(NSEventModifierFlags::Shift) {
        parts.push("Shift");
    }
    if flags.contains(NSEventModifierFlags::Control) {
        parts.push("Ctrl");
    }
    parts.push(key);
    Some(parts.join("+"))
}

/// Convert an NSEvent into our internal hotkey token. Accepts:
///   - Non-repeat `KeyDown` → chord token built from physical `keyCode()`
///   - `FlagsChanged` with keycode 57 → `CapsLock`
///   - `SystemDefined` Eject key-down → `Eject`
fn ns_event_to_token(event: &NSEvent) -> Option<String> {
    let event_type = event.r#type();
    if event_type == NSEventType::FlagsChanged {
        return (event.keyCode() == KeyCode::CAPS_LOCK).then(|| "CapsLock".to_string());
    }
    if is_eject_keydown(event) {
        return Some("Eject".to_string());
    }
    if event_type != NSEventType::KeyDown || event.isARepeat() {
        return None;
    }
    format_chord_token(event.modifierFlags(), event.keyCode())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_and_control_both_survive_chord_recording() {
        let token = format_chord_token(
            NSEventModifierFlags::Command | NSEventModifierFlags::Control,
            KeyCode::SPACE,
        )
        .unwrap();
        assert_eq!(token, "CmdOrCtrl+Ctrl+Space");
        let parsed = crate::hotkey::parse(&token).unwrap();
        let crate::hotkey::Binding::Chord {
            required_mods,
            main_key,
        } = parsed
        else {
            panic!("expected Chord");
        };
        assert_eq!(main_key, KeyCode::SPACE);
        assert!(required_mods.contains(core_graphics::event::CGEventFlags::CGEventFlagCommand));
        assert!(required_mods.contains(core_graphics::event::CGEventFlags::CGEventFlagControl));
    }

    #[test]
    fn physical_keycode_mapping_handles_shifted_digits_punctuation_and_f20() {
        // Keycode 0x12 is '1' even when Shift is held (where charactersIgnoringModifiers yields '!').
        assert_eq!(
            format_chord_token(
                NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
                0x12
            )
            .as_deref(),
            Some("CmdOrCtrl+Shift+1")
        );
        // Keycode 0x2C is '/'.
        assert_eq!(
            format_chord_token(NSEventModifierFlags::Command, 0x2C).as_deref(),
            Some("CmdOrCtrl+/")
        );
        // F20 is supported.
        assert_eq!(
            format_chord_token(NSEventModifierFlags::empty(), KeyCode::F20).as_deref(),
            Some("F20")
        );
    }

    #[test]
    fn event_timestamp_suppressor_survives_stalls_allows_fresh_press_and_keeps_multiple_captures() {
        let mut sup = RecorderSuppressor::new();

        // Capture 1: Space at t=100.000s.
        sup.arm(99.5);
        sup.record_capture(Some(KeyCode::SPACE), false, 100.000);
        // Capture 2: F5 at t=100.200s (must NOT erase Capture 1!).
        sup.arm(100.1);
        sup.record_capture(Some(KeyCode::F5), false, 100.200);

        // Even after a 500ms stall, the recorded Space (t=100.001s) is suppressed.
        assert!(sup.should_suppress_hid(KeyCode::SPACE, 100.001));
        // A genuinely fresh Space immediately afterwards (t=100.050s) is NOT suppressed.
        assert!(!sup.should_suppress_hid(KeyCode::SPACE, 100.050));
        // Capture 2 (F5 at t=100.200s) is still independently suppressed.
        assert!(sup.should_suppress_hid(KeyCode::F5, 100.200));
        // Fresh Eject is not suppressed; captured Eject is suppressed by exact timestamp.
        sup.record_capture(None, true, 101.000);
        assert!(sup.should_suppress_eject(101.002));
        assert!(!sup.should_suppress_eject(101.040));

        // Pre-arm event delayed while armed is NOT suppressed; in-interval event IS suppressed
        // even after idle disarm without a captured shortcut.
        sup.arm(200.000);
        assert!(!sup.should_suppress_hid(KeyCode::SPACE, 199.500));
        assert!(sup.should_suppress_hid(KeyCode::SPACE, 200.100));
        sup.disarm_idle(200.300);
        assert!(sup.should_suppress_hid(KeyCode::SPACE, 200.200));
        assert!(!sup.should_suppress_hid(KeyCode::SPACE, 200.400));

        // Finding N: a completed capture preserves its preceding armed interval
        // `[start_ts, event_ts)` without suppressing unrelated keys at `event_ts`.
        sup.arm(300.000);
        sup.record_capture(Some(KeyCode::F5), false, 300.500);
        // Delayed press of another key during `[300.000, 300.500)` IS suppressed.
        assert!(sup.should_suppress_hid(KeyCode::SPACE, 300.250));
        assert!(sup.should_suppress_eject(300.100));
        // Mismatched key at exact capture timestamp 300.500 is NOT falsely suppressed.
        assert!(!sup.should_suppress_hid(KeyCode::SPACE, 300.500));
        // Captured F5 at 300.500 IS suppressed once and consumed.
        assert!(sup.should_suppress_hid(KeyCode::F5, 300.500));
        assert!(!sup.should_suppress_hid(KeyCode::F5, 300.500));

        // Finding N (reverify2): a delayed same-key callback 4 ms earlier inside
        // `[400.000, 400.500)` is suppressed by the interval WITHOUT consuming
        // the recorded capture at 400.500, so the exact captured edge at 400.500
        // is still suppressed!
        sup.arm(400.000);
        sup.record_capture(Some(KeyCode::F5), false, 400.500);
        assert!(sup.should_suppress_hid(KeyCode::F5, 400.496));
        assert!(sup.should_suppress_hid(KeyCode::F5, 400.500));
        assert!(!sup.should_suppress_hid(KeyCode::F5, 400.500));
        assert!(!sup.should_suppress_hid(KeyCode::F5, 400.520));
    }
}
