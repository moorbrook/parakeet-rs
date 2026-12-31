//! Global hotkey detection. Two sources cover all the keys we care about:
//!
//! 1. **`CGEventTap` at the HID level** sees every regular keyboard event
//!    (`KeyDown` / `KeyUp` / `FlagsChanged`) with full left/right modifier
//!    discrimination. Handles chord hotkeys like `⌘⇧Space` and Caps Lock.
//! 2. **`NSEvent.addGlobalMonitorForEventsMatchingMask:handler:`** sees
//!    system-defined events (`NSEventType::SystemDefined`, subtype 8 =
//!    `AuxControlButtons`). Handles media keys like Eject, Play, Vol+/Vol-,
//!    Brightness, which never appear in CGEvent KeyDown streams.
//!
//! **Permissions.** macOS 10.15+ requires the **Input Monitoring** TCC
//! permission for HID-level taps *and* global NSEvent monitors. The
//! Accessibility permission we already grab for the CGEvent keystroke
//! paste path (`src/ax_paste.rs`, ADR-0019) is *not* sufficient — Input
//! Monitoring is a separate TCC bucket. Parakeet's permission dashboard
//! explains why it is needed and lets the user request it; simply launching
//! the process never triggers a system permission prompt.

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;
use std::thread;

use objc2::rc::Retained;
use objc2::runtime::AnyObject;

use anyhow::{anyhow, Context, Result};
use block2::RcBlock;
use core_foundation::base::TCFType;
use core_foundation::runloop::{kCFRunLoopCommonModes, CFRunLoop};
use core_graphics::event::{
    CGEventFlags, CGEventTap, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement,
    CGEventType, CGKeyCode, EventField, KeyCode,
};
use objc2_app_kit::{NSEvent, NSEventMask, NSEventSubtype, NSEventType};
use objc2_foundation::MainThreadMarker;
use parking_lot::Mutex;

unsafe extern "C" {
    fn CGEventTapEnable(tap: *mut c_void, enable: bool);
}

/// Closure type that the tap fires on press/release edges.
pub type EventFn = Arc<dyn Fn() + Send + Sync + 'static>;

/// The hotkey can be three shapes today:
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Standard chord — modifier(s) + a non-modifier key, e.g. `⌘⇧Space`.
    Chord {
        required_mods: CGEventFlags,
        main_key: CGKeyCode,
    },
    /// Caps Lock as a dictation toggle. Each physical tap of the key flips
    /// the AlphaShift bit and produces a single `FlagsChanged` event; we
    /// alternate `on_press` / `on_release` on consecutive taps and swallow
    /// the event so the system's Caps Lock state never actually toggles.
    /// (True press-and-hold momentary on Caps Lock would need IOHIDManager;
    /// the toggle path here matches how Wispr Flow and SuperWhisper do it.)
    CapsLockToggle,
    /// The Eject key. Reaches us via the `NSEvent` system-defined monitor
    /// (subtype 8 = `AUX_CONTROL_BUTTONS`, key type `NX_KEYTYPE_EJECT = 14`).
    /// Other media keys (Play, Next, Volume, etc.) intentionally aren't
    /// supported — Parakeet has no use for them as dictation triggers, and
    /// binding them would steal a system function the user actually wants.
    Eject,
}

pub struct HotkeyHandle {
    binding: Arc<Mutex<Binding>>,
    input_monitoring_granted_at_registration: bool,
}

impl HotkeyHandle {
    /// Swap the active hotkey for a new one. Both the CGEventTap thread and
    /// the NSEvent monitor read the binding through this shared `Arc<Mutex>`
    /// on every event, so the change takes effect on the next keypress.
    pub fn rebind(&self, new_spec: &str) -> Result<()> {
        let new = parse(new_spec).with_context(|| format!("parsing hotkey: {new_spec}"))?;
        *self.binding.lock() = new;
        Ok(())
    }

    /// The authoritative preflight captured before either detector started.
    /// Re-querying while the event-tap thread is being created can produce a
    /// transient false result on macOS, so permission onboarding consumes this
    /// snapshot instead of racing detector installation.
    pub fn input_monitoring_granted_at_registration(&self) -> bool {
        self.input_monitoring_granted_at_registration
    }
}

static TAP_STARTED: OnceLock<()> = OnceLock::new();
static NS_MONITOR_INSTALLED: OnceLock<()> = OnceLock::new();
// The NSEvent monitor handle returned by AppKit isn't `Send` (it's a raw
// objc reference to a NSCFType), so it can't live in a static. AppKit
// holds its own strong reference via the monitor's internal list — so as
// long as we don't drop our handle, the monitor stays installed. We
// `std::mem::forget` it after install so it stays alive for the program's
// lifetime without needing a static.

/// Install both detectors and return a handle. Subsequent calls in the same
/// process replace the binding rather than spawning new detectors. The
/// `MainThreadMarker` is required because `NSEvent::addGlobalMonitorFor…`
/// must be invoked on the main thread.
pub fn register(
    spec: &str,
    on_press: EventFn,
    on_release: EventFn,
    mtm: MainThreadMarker,
) -> Result<HotkeyHandle> {
    let initial = parse(spec).with_context(|| format!("parsing hotkey: {spec}"))?;
    let binding = Arc::new(Mutex::new(initial));

    // ---------- 0. Input Monitoring preflight ----------
    // CGEventTapCreate returns a "valid" mach port even without Input
    // Monitoring permission, but the tap never delivers events. Check up
    // front so we can surface a clear log line instead of failing silently.
    // Permission requests belong to the dashboard, where the user first sees
    // what the permission enables and has a clear recovery path.
    let granted = crate::permissions::input_monitoring_granted();
    if !granted {
        log::warn!(
            "Input Monitoring permission not yet granted; global hotkey \
             detectors will remain inert. Use Parakeet → Check Permissions… \
             to enable it, then relaunch Parakeet once for the hotkey to \
             start working. Menu-bar dictation remains available."
        );
        // Continue starting the detectors so the rest of the app remains
        // usable. They stay inert until permission lands and the app is
        // relaunched; the dashboard explains that one-time relaunch.
    } else {
        log::info!("Input Monitoring permission granted");
    }

    // ---------- 1. CGEventTap thread ----------
    if TAP_STARTED.set(()).is_ok() {
        let binding_for_tap = binding.clone();
        let on_press_for_tap = on_press.clone();
        let on_release_for_tap = on_release.clone();
        thread::Builder::new()
            .name("hotkey-tap".into())
            .spawn(move || {
                crate::qos::set_user_interactive();
                run_tap(binding_for_tap, on_press_for_tap, on_release_for_tap);
            })
            .context("spawn hotkey-tap thread")?;
    }

    // ---------- 2. NSEvent system-defined monitor (media keys) ----------
    if NS_MONITOR_INSTALLED.set(()).is_ok() {
        install_media_key_monitor(mtm, binding.clone(), on_press, on_release)?;
    }

    Ok(HotkeyHandle {
        binding,
        input_monitoring_granted_at_registration: granted,
    })
}

/// CGEventTap callback runs on its own dedicated thread (we spawn it). The
/// callback fires the user-supplied closures on each press / release edge.
fn run_tap(binding: Arc<Mutex<Binding>>, on_press: EventFn, on_release: EventFn) {
    // Physical keycode of a currently-held chord press. Storing the pressed
    // keycode ensures a Settings rebind mid-Hold still routes that key's
    // release edge cleanly without stranding the active recording.
    let active_chord_key: Cell<Option<CGKeyCode>> = Cell::new(None);
    // Raw `CFMachPortRef` populated immediately after `CGEventTap::new`
    // succeeds so a `TapDisabledByTimeout` event can re-enable the tap on the
    // spot. `tap` lives on this thread's stack for the lifetime of the runloop.
    let tap_port = Arc::new(AtomicPtr::<c_void>::new(ptr::null_mut()));
    let tap_port_for_cb = Arc::clone(&tap_port);

    let tap = CGEventTap::new(
        CGEventTapLocation::HID,
        CGEventTapPlacement::HeadInsertEventTap,
        // `ListenOnly` so the tap never modifies or swallows events.
        // `Default` mode (which would let us suppress Caps Lock's
        // AlphaShift toggle) trips a stricter TCC pathway on macOS that
        // silently drops the tap into "permission pending" even when
        // Input Monitoring is allowed — observed empirically: no events
        // delivered at all. We accept the Caps Lock state toggling for
        // now in exchange for the tap actually working.
        CGEventTapOptions::ListenOnly,
        vec![
            CGEventType::KeyDown,
            CGEventType::KeyUp,
            CGEventType::FlagsChanged,
        ],
        move |_proxy, event_type, event| {
            if matches!(event_type, CGEventType::TapDisabledByTimeout) {
                if active_chord_key.take().is_some() {
                    on_release();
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
                return Some(event.clone());
            }
            if matches!(event_type, CGEventType::TapDisabledByUserInput) {
                if active_chord_key.take().is_some() {
                    on_release();
                }
                log::error!("CGEventTap disabled by macOS user input — hotkey detection stopped");
                crate::menubar::set_notice(
                    "Global shortcut disabled by macOS — check Input Monitoring",
                );
                return Some(event.clone());
            }

            let bind = *binding.lock();
            let flags = event.get_flags();
            let keycode =
                event.get_integer_value_field(EventField::KEYBOARD_EVENT_KEYCODE) as CGKeyCode;
            let is_repeat =
                event.get_integer_value_field(EventField::KEYBOARD_EVENT_AUTOREPEAT) != 0;

            // Trace every keyboard event the tap sees. Useful for
            // diagnosing "I pressed X but nothing happened" — e.g. F-keys
            // being intercepted as media keys by the system. Turn on with
            // RUST_LOG=parakeet_dictation::hotkey=trace.
            log::trace!(
                "tap event: type={:?} keycode={} repeat={} flags={:#010x}",
                event_type,
                keycode,
                is_repeat,
                flags.bits()
            );

            // Always honor release of an already-held key even if the user
            // rebound the shortcut or opened shortcut recording mid-hold.
            if matches!(event_type, CGEventType::KeyUp) && active_chord_key.get() == Some(keycode) {
                active_chord_key.set(None);
                on_release();
                return Some(event.clone());
            }

            // Do not fire fresh dictation triggers while the user is recording
            // a new shortcut in Settings.
            if crate::settings_ui::is_recording_shortcut() {
                return Some(event.clone());
            }

            match bind {
                Binding::Chord {
                    required_mods,
                    main_key,
                } => {
                    if matches!(event_type, CGEventType::KeyDown)
                        && !is_repeat
                        && keycode == main_key
                        && mods_match(flags, required_mods)
                        && active_chord_key.get().is_none()
                    {
                        active_chord_key.set(Some(main_key));
                        on_press();
                    }
                    Some(event.clone())
                }
                Binding::CapsLockToggle => {
                    if matches!(event_type, CGEventType::FlagsChanged)
                        && keycode == KeyCode::CAPS_LOCK
                    {
                        // Stateless dispatch: `App::on_hotkey_press` checks
                        // the actual FSM state so Caps Lock never drifts out
                        // of phase when stopped from the menu or pressed while
                        // transcribing.
                        on_press();
                    }
                    Some(event.clone())
                }
                Binding::Eject => Some(event.clone()),
            }
        },
    );

    let Ok(tap) = tap else {
        log::error!(
            "CGEventTap::new failed — usually means the Input Monitoring \
             permission hasn't been granted. Open System Settings → \
             Privacy & Security → Input Monitoring and enable Parakeet, \
             then relaunch."
        );
        return;
    };

    tap_port.store(
        tap.mach_port.as_concrete_TypeRef().cast::<c_void>(),
        Ordering::Release,
    );

    let Ok(loop_source) = tap.mach_port.create_runloop_source(0) else {
        log::error!("create_runloop_source failed; hotkey detector inactive");
        return;
    };
    let current = CFRunLoop::get_current();
    // SAFETY: `loop_source` is a live source created from `tap` and both stay
    // in scope while the current run loop runs below; the common-modes pointer
    // is a framework-owned process-lifetime constant.
    unsafe { current.add_source(&loop_source, kCFRunLoopCommonModes) };
    tap.enable();
    // Re-check Input Monitoring here so the line we log reflects whether the
    // tap will ACTUALLY deliver events, not just whether create() succeeded
    // (which it does even without permission).
    if crate::permissions::input_monitoring_granted() {
        log::info!("hotkey tap active (CGEventTap at HID level, Input Monitoring granted)");
    } else {
        log::warn!(
            "hotkey tap created but Input Monitoring is not yet granted — events \
             will NOT be delivered. Grant permission in System Settings → Privacy \
             & Security → Input Monitoring and relaunch."
        );
    }
    CFRunLoop::run_current(); // blocks forever
}

fn handle_media_key_event(
    event: &NSEvent,
    binding: &Mutex<Binding>,
    media_held: &Mutex<bool>,
    on_press: &EventFn,
    on_release: &EventFn,
) {
    if event.r#type() != NSEventType::SystemDefined {
        return;
    }
    // Subtype 8 (= NSEventSubtype::ScreenChanged numerically; the same
    // integer value is `NX_SUBTYPE_AUX_CONTROL_BUTTONS` when the event
    // is SystemDefined — Apple's constants are overloaded by integer).
    if event.subtype() != NSEventSubtype::ScreenChanged {
        return;
    }
    let data1 = event.data1();
    let keytype = ((data1 & 0xFFFF_0000) >> 16) as i32;
    let keystate = ((data1 & 0xFF00) >> 8) as i32;
    let is_down = keystate == 0x0A; // NX_KEYDOWN
    let is_up = keystate == 0x0B; // NX_KEYUP
    if !is_down && !is_up {
        return;
    }
    // NX_KEYTYPE_EJECT = 14
    if keytype != 14 {
        return;
    }

    let mut held = media_held.lock();
    if is_up && *held {
        *held = false;
        drop(held);
        on_release();
        return;
    }
    if crate::settings_ui::is_recording_shortcut() {
        return;
    }
    let bind = *binding.lock();
    if !matches!(bind, Binding::Eject) {
        return;
    }
    if is_down && !*held {
        *held = true;
        drop(held);
        on_press();
    }
}

/// NSEvent global + local monitors for media keys (Eject). Sharing edge state
/// across both ensures Eject still works when Parakeet itself is frontmost.
fn install_media_key_monitor(
    _mtm: MainThreadMarker,
    binding: Arc<Mutex<Binding>>,
    on_press: EventFn,
    on_release: EventFn,
) -> Result<()> {
    let media_held = Arc::new(Mutex::new(false));

    let binding_global = Arc::clone(&binding);
    let held_global = Arc::clone(&media_held);
    let press_global = Arc::clone(&on_press);
    let release_global = Arc::clone(&on_release);
    let global_block = RcBlock::new(move |event: NonNull<NSEvent>| {
        // SAFETY: AppKit invokes the block with a non-null NSEvent that stays
        // alive for the duration of this synchronous callback.
        let event: &NSEvent = unsafe { event.as_ref() };
        handle_media_key_event(
            event,
            &binding_global,
            &held_global,
            &press_global,
            &release_global,
        );
    });

    let global_handle = NSEvent::addGlobalMonitorForEventsMatchingMask_handler(
        NSEventMask::SystemDefined,
        &global_block,
    );
    let Some(global_handle) = global_handle else {
        log::warn!(
            "NSEvent global monitor install returned nil — Input Monitoring \
             permission probably not granted yet. Media-key bindings will be inert."
        );
        return Ok(());
    };

    let local_block = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        // SAFETY: AppKit invokes the block with a non-null NSEvent valid for
        // this synchronous callback; returning the original pointer forwards it.
        let event_ref: &NSEvent = unsafe { event.as_ref() };
        handle_media_key_event(event_ref, &binding, &media_held, &on_press, &on_release);
        event.as_ptr()
    });
    // SAFETY: `local_block` always returns the valid incoming `NSEvent` pointer.
    let local_handle = unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(
            NSEventMask::SystemDefined,
            &local_block,
        )
    };

    if MEDIA_KEY_MONITOR
        .set(MediaKeyMonitor {
            global_token: global_handle,
            local_token: local_handle,
        })
        .is_err()
    {
        log::warn!("media-key monitor already installed — ignoring duplicate install");
    } else {
        log::info!("media-key monitor active (NSEvent global + local, system-defined)");
    }
    Ok(())
}

/// RAII wrapper for the NSEvent global + local monitor tokens.
struct MediaKeyMonitor {
    global_token: Retained<AnyObject>,
    local_token: Option<Retained<AnyObject>>,
}

impl Drop for MediaKeyMonitor {
    fn drop(&mut self) {
        // SAFETY: tokens were returned by the matching monitor install calls.
        unsafe {
            NSEvent::removeMonitor(&self.global_token);
            if let Some(local) = &self.local_token {
                NSEvent::removeMonitor(local);
            }
        }
    }
}

// SAFETY: `Retained<AnyObject>` isn't `Send + Sync` because Cocoa
// object access generally needs care across threads, but our specific
// access pattern is single-threaded: this token is *set* exactly
// once (on the main thread, from `install_media_key_monitor`), is
// only *read* by `Drop` (which only runs when the `OnceLock` itself
// is being torn down, which doesn't happen — the static lives for
// the program's life), and is never aliased or mutated thereafter.
// `removeMonitor:` itself is documented as thread-safe.
unsafe impl Send for MediaKeyMonitor {}
// SAFETY: as above, no thread observes or mutates the token after the one-time
// main-thread installation, and static teardown never runs during execution.
unsafe impl Sync for MediaKeyMonitor {}

static MEDIA_KEY_MONITOR: std::sync::OnceLock<MediaKeyMonitor> = std::sync::OnceLock::new();

/// Side-agnostic modifier match. The required modifier bits must all be set
/// on the event; AlphaShift (Caps Lock state), NumericPad, Help, SecondaryFn
/// and the NonCoalesced bit don't disqualify a chord.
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
            _ => {} // fall through to chord parser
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
        // Bare letter / digit / punctuation keys map to Carbon virtual
        // keycodes from HIToolbox/Events.h. Inline since core-graphics
        // `KeyCode` only exposes constants for special keys.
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

/// Inverse of [`parse_key`]: maps a macOS virtual keycode (`NSEvent.keyCode`)
/// to our canonical persisted token name so shortcut recording stays
/// layout-independent and handles shifted digits, punctuation, and F20.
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
        let b = parse("CmdOrCtrl+Shift+Space").unwrap();
        let Binding::Chord {
            required_mods,
            main_key,
        } = b
        else {
            panic!("expected Chord, got {b:?}");
        };
        assert_eq!(main_key, KeyCode::SPACE);
        assert!(required_mods.contains(CGEventFlags::CGEventFlagCommand));
        assert!(required_mods.contains(CGEventFlags::CGEventFlagShift));
        assert!(!required_mods.contains(CGEventFlags::CGEventFlagControl));
    }

    #[test]
    fn parse_bare_function_key() {
        let b = parse("F5").unwrap();
        let Binding::Chord {
            required_mods,
            main_key,
        } = b
        else {
            panic!("expected Chord");
        };
        assert_eq!(main_key, KeyCode::F5);
        assert!(required_mods.is_empty());
    }

    #[test]
    fn parse_caps_lock() {
        assert!(matches!(
            parse("CapsLock").unwrap(),
            Binding::CapsLockToggle
        ));
        assert!(matches!(
            parse("caps_lock").unwrap(),
            Binding::CapsLockToggle
        ));
    }

    #[test]
    fn parse_eject() {
        assert!(matches!(parse("Eject").unwrap(), Binding::Eject));
        assert!(matches!(parse("eject").unwrap(), Binding::Eject));
    }

    #[test]
    fn parse_rejects_modifier_only_chord() {
        // "Shift" alone has no main key; should error rather than silently
        // produce a useless binding.
        assert!(parse("Shift").is_err());
        assert!(parse("Shift+Ctrl").is_err());
    }

    #[test]
    fn parse_rejects_multiple_non_modifier_keys() {
        assert!(parse("Cmd+A+B").is_err());
        assert!(parse("F5+Space").is_err());
        assert!(parse("Ctrl+1+2").is_err());
    }

    #[test]
    fn keycode_table_round_trips_every_supported_key() {
        let mut count = 0;
        for code in 0..=127u16 {
            if let Some(name) = key_name_for_keycode(code) {
                let parsed = parse(name).expect("round-trip parse must succeed");
                assert_eq!(
                    parsed,
                    Binding::Chord {
                        required_mods: CGEventFlags::empty(),
                        main_key: code,
                    },
                    "keycode {code:#04x} -> {name:?} failed round-trip"
                );
                count += 1;
            }
        }
        assert!(count >= 70, "expected full ANSI+F1..F20 table, got {count}");
    }

    #[test]
    fn mods_match_is_side_agnostic_and_ignores_capslock() {
        let required = CGEventFlags::CGEventFlagCommand | CGEventFlags::CGEventFlagShift;
        // Cmd + Shift, no AlphaShift — should match.
        assert!(mods_match(required, required));
        // Same Cmd + Shift but with Caps Lock state set — irrelevant, should match.
        assert!(mods_match(
            required | CGEventFlags::CGEventFlagAlphaShift,
            required
        ));
        // Missing Shift — should NOT match.
        assert!(!mods_match(CGEventFlags::CGEventFlagCommand, required));
        // Extra Ctrl — should NOT match.
        assert!(!mods_match(
            required | CGEventFlags::CGEventFlagControl,
            required
        ));
    }
}
