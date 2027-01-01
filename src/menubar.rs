//! Menu-bar status item via `NSStatusBar` / `NSStatusItem` / `NSMenu`.
//!
//! Replaces what Tauri's `tray-icon` plugin used to do for us, native: the
//! status item lives in the system menu bar, shows an SF Symbol (mic /
//! mic.fill / arrow.down.circle), and presents a small menu on click.
//!
//! Action handlers (Start/Stop Dictation, Quit) are wired through a tiny
//! Objective-C subclass declared with `objc2::define_class!`. The subclass
//! forwards each action to the singleton `App` registered in `app::AppHandle`,
//! so the AppKit runtime doesn't have to carry any Rust state.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::{define_class, msg_send, sel, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSMenu, NSMenuItem, NSStatusBar, NSStatusItem, NSVariableStatusItemLength,
};
use objc2_foundation::{MainThreadMarker, NSObject, NSObjectProtocol, NSString};

use crate::app::{AppHandle, DictationState};
use crate::permissions;
use crate::settings::TriggerMode;
use crate::settings_ui;
use crate::sf_symbol;

define_class!(
    /// Receives the two menu-action selectors (`toggleDictation:` and
    /// `quit:`) and forwards them to the singleton `App` from
    /// `crate::app::AppHandle`.
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    struct MenuController;

    unsafe impl NSObjectProtocol for MenuController {}

    impl MenuController {
        #[unsafe(method(toggleDictation:))]
        fn toggle_dictation(&self, _sender: *mut NSObject) {
            // Menu clicks can't express a real hold/release pair, so we
            // dispatch based on current state instead. Driving the
            // press/release pair back-to-back on Idle+Hold would (and
            // previously did) start a session and immediately finalize
            // it, recording near-zero audio.
            crate::objc_util::selector_guard("toggleDictation:", || {
                if let Some(app) = AppHandle::get() {
                    let state = app.fsm.state();
                    match state {
                        // Click while idle: start a session. Press
                        // handler decides Tap vs Hold internally.
                        DictationState::Idle => {
                            if permissions::ensure_dictation_ready() {
                                app.on_hotkey_press();
                            }
                        }
                        // Click while listening: finalize and transcribe
                        // any captured speech in every mode (Tap, Tap Fast,
                        // Hold, Caps Lock) instead of discarding Tap speech.
                        DictationState::Listening => app.on_menu_stop(),
                        // Click while post-processing: ignore. A new
                        // session has to wait for the in-flight one
                        // to finish (matches the hotkey gate in
                        // App::on_hotkey_press).
                        DictationState::Transcribing
                        | DictationState::Rewriting
                        | DictationState::ModelLoading => {
                            log::debug!(
                                "toggleDictation: ignored from state {state:?}"
                            );
                        }
                    }
                }
            });
        }

        #[unsafe(method(retryCopy:))]
        fn retry_copy(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("retryCopy:", || {
                if let Some(app) = AppHandle::get() {
                    app.retry_copy_pending_transcript();
                }
            });
        }

        #[unsafe(method(discardRescue:))]
        fn discard_rescue(&self, _sender: *mut NSObject) {
            crate::objc_util::selector_guard("discardRescue:", || {
                if let Some(app) = AppHandle::get() {
                    app.discard_pending_rescue();
                }
            });
        }

        #[unsafe(method(openSettings:))]
        fn open_settings(&self, _sender: *mut NSObject) {
            let mtm = self.mtm();
            crate::objc_util::selector_guard("openSettings:", || {
                settings_ui::open(mtm);
            });
        }

        #[unsafe(method(checkPermissions:))]
        fn check_permissions(&self, _sender: *mut NSObject) {
            let mtm = self.mtm();
            crate::objc_util::selector_guard("checkPermissions:", || {
                permissions::show_dashboard(mtm);
            });
        }

        #[unsafe(method(quit:))]
        fn quit(&self, _sender: *mut NSObject) {
            let mtm = self.mtm();
            crate::objc_util::selector_guard("quit:", || {
                let ns_app = NSApplication::sharedApplication(mtm);
                ns_app.terminate(None);
            });
        }
    }
);

impl MenuController {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `this` is freshly allocated with initialized Rust ivars;
        // NSObject's `init` is the designated superclass initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// Owns the status item + the strong-retained menu items we mutate over
/// time. Kept in `MENU_BAR` for the lifetime of the app.
struct MenuBar {
    status_item: Retained<NSStatusItem>,
    status_header: Retained<NSMenuItem>,
    /// Persistent dictation outcome/warning line (clipboard rescue, secure
    /// input, empty recognition, rewrite fallback) that survives `Idle`
    /// refreshes and is never overwritten by background maintenance notices.
    notice_item: Retained<NSMenuItem>,
    /// Separate maintenance status line (vocabulary applied/failed, short
    /// encoder buckets ready) so deferred reloads never erase a dictation
    /// failure notice.
    maintenance_item: Retained<NSMenuItem>,
    /// Shown only when a clipboard rescue write also failed so the user can
    /// retry copying or explicitly discard the unsent transcript kept in memory.
    retry_copy_item: Retained<NSMenuItem>,
    discard_rescue_item: Retained<NSMenuItem>,
    toggle_item: Retained<NSMenuItem>,
    mode_item: Retained<NSMenuItem>,
    _controller: Retained<MenuController>,
    refresh_gate: SeqGate,
    status_gate: SeqGate,
    applied_notice_seq: u64,
    applied_maintenance_seq: u64,
    applied_retry_seq: u64,
}

static NOTICE_SEQ: AtomicU64 = AtomicU64::new(0);
static MAINTENANCE_SEQ: AtomicU64 = AtomicU64::new(0);
static RETRY_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pure monotonicity gate verifying that stale menu snapshots acquired before
/// a newer FSM state transition can never overwrite the menu bar.
#[derive(Default)]
struct SeqGate {
    applied: u64,
}

impl SeqGate {
    fn try_advance(&mut self, seq: u64) -> bool {
        if seq < self.applied {
            return false;
        }
        self.applied = seq;
        true
    }
}

// The `MenuBar` holds AppKit objects that aren't `Send` and must only be
// mutated from the main thread. A `thread_local!` slot keeps the storage
// in the main thread's TLS; the public `refresh` / `set_status_text`
// entry points either run the work inline (when already on main) or
// bounce it onto main via GCD before touching anything.
//
// The previous design fabricated a `MainThreadMarker` with `new_unchecked()`
// from off-main callers and gated access through a `Mutex<Option<MenuBar>>`
// with manual `Send` / `Sync` impls — Undefined Behaviour as far as AppKit
// is concerned, even if it survived in practice on recent macOS releases.
thread_local! {
    static MENU_BAR: RefCell<Option<MenuBar>> = const { RefCell::new(None) };
}

use crate::objc_util::dispatch_to_main;

/// Run `f` on the main thread with a usable `MainThreadMarker`. The
/// argument-taking variant avoids the impl-Trait dance for callers that
/// also need to capture state by `Send` `'static`.
fn on_main<F: FnOnce(MainThreadMarker) + Send + 'static>(f: F) {
    dispatch_to_main(move || {
        let mtm =
            MainThreadMarker::new().expect("dispatch_to_main ran the closure off the main thread");
        f(mtm);
    });
}

pub fn install(mtm: MainThreadMarker) -> Result<(), anyhow::Error> {
    let bar = NSStatusBar::systemStatusBar();
    let status_item = bar.statusItemWithLength(NSVariableStatusItemLength);

    if let Some(img) = sf_symbol::load("arrow.down.circle", 18.0) {
        if let Some(button) = status_item.button(mtm) {
            button.setImage(Some(&img));
        }
    }

    let controller = MenuController::new(mtm);

    let menu = NSMenu::new(mtm);

    let status_header = make_menu_item(mtm, "Model: loading…", None, None, false);
    let notice_item = make_menu_item(mtm, "", None, None, false);
    notice_item.setHidden(true);
    let maintenance_item = make_menu_item(mtm, "", None, None, false);
    maintenance_item.setHidden(true);
    let retry_copy_item = make_menu_item(
        mtm,
        "Retry Copy Last Transcript",
        Some(&controller),
        Some(sel!(retryCopy:)),
        true,
    );
    retry_copy_item.setHidden(true);
    let discard_rescue_item = make_menu_item(
        mtm,
        "Discard Unsent Transcript",
        Some(&controller),
        Some(sel!(discardRescue:)),
        true,
    );
    discard_rescue_item.setHidden(true);
    let mode_item = make_menu_item(mtm, "Mode: Tap (VAD)", None, None, false);
    let separator_1 = NSMenuItem::separatorItem(mtm);
    let toggle_item = make_menu_item(
        mtm,
        "Dictation unavailable",
        Some(&controller),
        Some(sel!(toggleDictation:)),
        false,
    );
    let separator_2 = NSMenuItem::separatorItem(mtm);
    let settings_item = make_menu_item(
        mtm,
        "Settings…",
        Some(&controller),
        Some(sel!(openSettings:)),
        true,
    );
    let permissions_item = make_menu_item(
        mtm,
        "Check Permissions…",
        Some(&controller),
        Some(sel!(checkPermissions:)),
        true,
    );
    let separator_3 = NSMenuItem::separatorItem(mtm);
    let quit_item = make_menu_item(
        mtm,
        "Quit Parakeet",
        Some(&controller),
        Some(sel!(quit:)),
        true,
    );

    menu.addItem(&status_header);
    menu.addItem(&notice_item);
    menu.addItem(&retry_copy_item);
    menu.addItem(&discard_rescue_item);
    menu.addItem(&maintenance_item);
    menu.addItem(&mode_item);
    menu.addItem(&separator_1);
    menu.addItem(&toggle_item);
    menu.addItem(&separator_2);
    menu.addItem(&settings_item);
    menu.addItem(&permissions_item);
    menu.addItem(&separator_3);
    menu.addItem(&quit_item);

    status_item.setMenu(Some(&menu));

    MENU_BAR.with(|slot| {
        if slot.borrow().is_some() {
            return Err(anyhow::anyhow!("MenuBar installed twice"));
        }
        *slot.borrow_mut() = Some(MenuBar {
            status_item,
            status_header,
            notice_item,
            maintenance_item,
            retry_copy_item,
            discard_rescue_item,
            toggle_item,
            mode_item,
            _controller: controller,
            refresh_gate: SeqGate::default(),
            status_gate: SeqGate::default(),
            applied_notice_seq: 0,
            applied_maintenance_seq: 0,
            applied_retry_seq: 0,
        });
        Ok(())
    })
}

fn make_menu_item(
    mtm: MainThreadMarker,
    title: &str,
    target: Option<&MenuController>,
    action: Option<objc2::runtime::Sel>,
    enabled: bool,
) -> Retained<NSMenuItem> {
    let title_ns = NSString::from_str(title);
    let key_ns = NSString::from_str("");
    // SAFETY: the selector and argument encodings match NSMenuItem's
    // designated initializer; both strings and the optional selector remain
    // valid for the synchronous call.
    let item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &title_ns,
            action,
            &key_ns,
        )
    };
    if let Some(target) = target {
        // SAFETY: every targeted item is installed in the same MenuBar that
        // retains its MenuController, so the non-owning target outlives the
        // item; action selectors are declared on that controller.
        unsafe { item.setTarget(Some(target.as_ref())) };
    }
    item.setEnabled(enabled);
    item
}

/// Refresh icon + labels using a sequence number allocated at exact snapshot
/// acquisition time (typically under `DictationFsm`'s lock via
/// `crate::hud::next_state_seq()`), so a stale menu snapshot can never
/// overwrite a newer FSM transition (Finding R).
pub fn refresh_seq(
    seq: u64,
    state: DictationState,
    asr_ready: bool,
    shortcut: &str,
    trigger_mode: TriggerMode,
    is_capslock: bool,
) {
    let shortcut = shortcut.to_string();
    on_main(move |mtm| {
        refresh_on_main(
            mtm,
            seq,
            seq,
            state,
            asr_ready,
            &shortcut,
            trigger_mode,
            is_capslock,
        );
    });
}

fn mode_labels(trigger_mode: TriggerMode, is_capslock: bool) -> (&'static str, &'static str) {
    if is_capslock {
        ("Start", "Mode: Caps Lock (tap to start, tap to finish)")
    } else {
        match trigger_mode {
            TriggerMode::Tap => ("Start", "Mode: Tap (pause-friendly auto-stop)"),
            TriggerMode::TapFast => ("Start", "Mode: Tap Fast (90 ms auto-stop)"),
            TriggerMode::Hold => ("Hold", "Mode: Hold (release to paste)"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn refresh_on_main(
    mtm: MainThreadMarker,
    seq: u64,
    status_seq: u64,
    state: DictationState,
    asr_ready: bool,
    shortcut: &str,
    trigger_mode: TriggerMode,
    is_capslock: bool,
) {
    MENU_BAR.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(bar) = slot.as_mut() else {
            return;
        };
        if !bar.refresh_gate.try_advance(seq) {
            return;
        }

        let (mode_verb, mode_label) = mode_labels(trigger_mode, is_capslock);
        let (symbol, header_label, toggle_label, toggle_enabled) = match state {
            DictationState::ModelLoading => (
                "arrow.down.circle",
                "Model: downloading…".to_string(),
                format!("Dictation unavailable ({shortcut})"),
                false,
            ),
            DictationState::Idle => (
                "mic",
                if asr_ready {
                    "Model: ready".to_string()
                } else {
                    "Model: loading…".to_string()
                },
                format!("{mode_verb} Dictation  {shortcut}"),
                asr_ready,
            ),
            DictationState::Listening => (
                "mic.fill",
                "Model: ready".to_string(),
                format!("Stop Dictation  {shortcut}"),
                true,
            ),
            DictationState::Transcribing => (
                "mic.fill",
                "Transcribing…".to_string(),
                "Working…".to_string(),
                false,
            ),
            DictationState::Rewriting => (
                "wand.and.stars",
                "Rewriting…".to_string(),
                "Working…".to_string(),
                false,
            ),
        };

        if let Some(img) = sf_symbol::load(symbol, 18.0) {
            if let Some(button) = bar.status_item.button(mtm) {
                button.setImage(Some(&img));
            }
        }
        if bar.status_gate.try_advance(status_seq) {
            bar.status_header
                .setTitle(&NSString::from_str(&header_label));
        }
        bar.mode_item.setTitle(&NSString::from_str(mode_label));
        bar.toggle_item.setTitle(&NSString::from_str(&toggle_label));
        bar.toggle_item.setEnabled(toggle_enabled);
    });
}

/// Update the transient status header (e.g. model download/warm-up progress).
pub fn set_status_text(text: &str) {
    let seq = crate::hud::next_state_seq();
    let text = text.to_string();
    on_main(move |_mtm| {
        MENU_BAR.with(|slot| {
            if let Some(bar) = slot.borrow_mut().as_mut() {
                if !bar.status_gate.try_advance(seq) {
                    return;
                }
                bar.status_header.setTitle(&NSString::from_str(&text));
            }
        });
    });
}

/// Show a persistent dictation outcome/warning line below the status header
/// that survives returning to `Idle` (delivery failure, clipboard rescue,
/// secure input, empty recognition, rewrite fallback). Pass an empty string
/// (or call [`clear_notice`]) to hide it.
pub fn set_notice(text: &str) {
    let seq = NOTICE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    let text = text.to_string();
    on_main(move |_mtm| {
        MENU_BAR.with(|slot| {
            if let Some(bar) = slot.borrow_mut().as_mut() {
                if seq < bar.applied_notice_seq {
                    return;
                }
                bar.applied_notice_seq = seq;
                bar.notice_item.setTitle(&NSString::from_str(&text));
                bar.notice_item.setHidden(text.is_empty());
            }
        });
    });
}

/// Show a maintenance status line (vocabulary applied/failed, encoder buckets
/// ready) without overwriting any dictation outcome notice.
pub fn set_maintenance_notice(text: &str) {
    let seq = MAINTENANCE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    let text = text.to_string();
    on_main(move |_mtm| {
        MENU_BAR.with(|slot| {
            if let Some(bar) = slot.borrow_mut().as_mut() {
                if seq < bar.applied_maintenance_seq {
                    return;
                }
                bar.applied_maintenance_seq = seq;
                bar.maintenance_item.setTitle(&NSString::from_str(&text));
                bar.maintenance_item.setHidden(text.is_empty());
            }
        });
    });
}

/// Hide the dictation notice line without discarding any pending Retry Copy
/// transcript (which stays available until copied, explicitly discarded, or
/// replaced by a newer transcript).
pub fn clear_notice() {
    set_notice("");
}

/// Show or hide the "Retry Copy Last Transcript" and "Discard Unsent Transcript"
/// items after a clipboard rescue failure.
pub fn set_retry_copy_available(available: bool) {
    let seq = RETRY_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    on_main(move |_mtm| {
        MENU_BAR.with(|slot| {
            if let Some(bar) = slot.borrow_mut().as_mut() {
                if seq < bar.applied_retry_seq {
                    return;
                }
                bar.applied_retry_seq = seq;
                bar.retry_copy_item.setHidden(!available);
                bar.discard_rescue_item.setHidden(!available);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capslock_mode_label_reflects_tap_to_start_and_finish() {
        let (verb, label) = mode_labels(TriggerMode::Hold, true);
        assert_eq!(verb, "Start");
        assert!(label.contains("Caps Lock"));
        assert!(label.contains("tap to start"));
        assert!(label.contains("tap to finish"));
    }

    #[test]
    fn non_capslock_mode_labels_match_trigger_mode() {
        assert_eq!(mode_labels(TriggerMode::Hold, false).0, "Hold");
        assert_eq!(mode_labels(TriggerMode::Tap, false).0, "Start");
        assert_eq!(mode_labels(TriggerMode::TapFast, false).0, "Start");
    }

    #[test]
    fn menu_seq_gate_rejects_stale_snapshot_acquired_before_newer_transition() {
        let mut gate = SeqGate::default();
        assert!(gate.try_advance(10));
        assert!(!gate.try_advance(9), "stale pre-transition menu snapshot must be dropped");
        assert!(gate.try_advance(10));
        assert!(gate.try_advance(11));
    }
}
