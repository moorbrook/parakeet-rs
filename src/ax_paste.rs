//! Direct text insertion into the focused app via synthetic Unicode keystrokes
//! (`CGEventCreateKeyboardEvent` + `CGEventKeyboardSetUnicodeString`).
//!
//! Uses a private `CGEventSourceStateID::Private` with explicitly cleared
//! modifier flags (`CGEventFlagNull`) so held physical modifiers (such as a
//! release edge from `⌘⇧Space` or an active Caps Lock state) never turn
//! inserted text into shortcuts. Strings are split into <=20 UTF-16 code-unit
//! chunks preserving UAX #29 extended grapheme clusters via
//! `unicode-segmentation`. Preflight and per-chunk checks guard against Secure
//! Keyboard Entry, `AXSecureTextField`, unverified AX identity, revoked
//! post-event access, focus/field/role/caret drift, and unsafe control
//! characters outside positively verified multiline editors.

use std::borrow::Cow;
use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use core_foundation::array::CFArray;
use core_foundation::base::{CFEqual, CFGetTypeID, CFRelease, CFRetain, CFTypeRef, TCFType};
use core_foundation::string::{CFString, CFStringGetTypeID};
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use dispatch2::DispatchQueue;
use objc2::msg_send;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::AnyObject;
use objc2_app_kit::NSWorkspace;
use objc2_foundation::{MainThreadMarker, NSString};
use parking_lot::{Condvar, Mutex};
use unicode_segmentation::UnicodeSegmentation;

/// Conservative per-event UTF-16 code-unit ceiling for
/// `CGEventKeyboardSetUnicodeString`. Receiver frameworks (AppKit, Chromium,
/// Carbon) impose receiver-dependent limits and Quartz wraps at 65,536 units;
/// 20 UTF-16 units stays safely inside every known macOS text pipeline.
pub const MAX_EVENT_UTF16_UNITS: usize = 20;

/// Small inter-chunk pacing delay when an utterance spans multiple events,
/// preventing receiver event queues from dropping or reordering rapid bursts.
const MULTI_CHUNK_PACING: Duration = Duration::from_micros(500);

/// Maximum time an off-main thread waits for the main queue to answer
/// `IsSecureEventInputEnabled()`. Failing closed on timeout guarantees we
/// never miss protection AND never deadlock if the main thread is busy or
/// terminating.
const SECURE_QUERY_TIMEOUT: Duration = Duration::from_millis(50);

/// Maximum bounded time to wait for a receiver app to reflect a posted chunk's
/// UTF-16 caret progression before advancing to the next chunk.
const MAX_CARET_SYNC_WAIT: Duration = Duration::from_millis(16);

/// Set to `true` once `NSApplication` has launched and is pumping the main
/// queue so background workers can query Carbon HIToolbox
/// (`IsSecureEventInputEnabled`) asynchronously on main.
static MAIN_LOOP_RUNNING: AtomicBool = AtomicBool::new(false);

/// Set to `true` in `applicationWillTerminate:` before tearing down active
/// sessions so off-main protection queries fail closed immediately without
/// waiting on the terminating main queue.
static APP_TERMINATING: AtomicBool = AtomicBool::new(false);

/// Last observed Carbon Secure Keyboard Entry state, updated whenever main
/// answers a query (and used directly by headless unit tests without an AppKit
/// run loop).
static SECURE_INPUT_CACHE: AtomicBool = AtomicBool::new(false);

pub fn mark_main_loop_running() {
    MAIN_LOOP_RUNNING.store(true, Ordering::Release);
}

pub fn mark_app_terminating() {
    APP_TERMINATING.store(true, Ordering::Release);
}

pub(crate) fn is_app_terminating() -> bool {
    APP_TERMINATING.load(Ordering::Acquire)
}

/// Owned, retained Accessibility UI element reference (`AXUIElementRef`).
/// CoreFoundation UI elements are immutable value handles that support
/// cross-thread `CFRetain` / `CFEqual` / `CFRelease`.
pub struct AxElementHandle(CFTypeRef);

// SAFETY: `AXUIElementRef` is an immutable CoreFoundation handle wrapping a
// target PID + element token; `CFRetain`, `CFEqual`, and `CFRelease` are
// thread-safe per CoreFoundation's threading contract.
unsafe impl Send for AxElementHandle {}
// SAFETY: same immutable CF handle contract; no unsynchronized mutation occurs.
unsafe impl Sync for AxElementHandle {}

impl Clone for AxElementHandle {
    fn clone(&self) -> Self {
        // SAFETY: `self.0` is a live retained `AXUIElementRef`.
        let retained = unsafe { CFRetain(self.0) };
        Self(retained)
    }
}

impl PartialEq for AxElementHandle {
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: both pointers are live retained CoreFoundation objects.
        unsafe { CFEqual(self.0, other.0) != 0 }
    }
}

impl Eq for AxElementHandle {}

impl fmt::Debug for AxElementHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AxElementHandle").field(&self.0).finish()
    }
}

impl Drop for AxElementHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was obtained via Create/Copy/CFRetain and is
            // released once here.
            unsafe { CFRelease(self.0) };
        }
    }
}

#[cfg(test)]
impl AxElementHandle {
    /// Construct a real retained CoreFoundation object (`CFString`) for unit
    /// tests so `CFEqual` / `CFRetain` / `CFRelease` exercise real CF identity
    /// without touching live macOS Accessibility windows.
    pub(crate) fn from_test_tag(tag: &str) -> Self {
        use core_foundation::base::TCFType;
        use core_foundation::string::CFString;
        let s = CFString::new(tag);
        let ptr = s.as_concrete_TypeRef().cast::<c_void>();
        // SAFETY: `s` is a valid live `CFString`; `CFRetain` yields a +1 owned
        // reference that `AxElementHandle::drop` will release once.
        let retained = unsafe { CFRetain(ptr) };
        Self(retained)
    }
}

/// Accessibility selection range (`location`, `length`) in UTF-16 code units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectionRange {
    pub location: isize,
    pub length: isize,
}

/// Three-valued protection classification so unknown/unreadable targets are
/// never conflated with verified ordinary fields.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProtectionStatus {
    /// Carbon Secure Keyboard Entry is off AND a focused AX element owned by
    /// the frontmost application was verified not to be `AXSecureTextField`.
    VerifiedOrdinary,
    /// Carbon Secure Keyboard Entry is on OR the focused AX element has
    /// `AXSubrole == "AXSecureTextField"`.
    Protected,
    /// Foreground application or AX focused element/ownership could not be
    /// verified (e.g., AX access missing, timeout, app switched mid-probe, or
    /// type mismatch). Never eligible for automatic clipboard copy.
    Unknown,
}

/// Captured foreground application + focused AX element/ownership/selection
/// snapshot used to confirm focus has not moved to a different app, field,
/// role, or selection between speech end and delivery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FocusTarget {
    pub pid: i32,
    pub bundle_id: Option<String>,
    pub ax_element: Option<AxElementHandle>,
    pub ax_owner_pid: Option<i32>,
    pub selection: Option<SelectionRange>,
    pub protection: ProtectionStatus,
}

/// Classification of control characters in text prior to synthetic posting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlCharClass {
    /// Contains no control or line-separator characters.
    None,
    /// Contains only `\n` and/or `\r` control characters (allowed only in
    /// positively verified multiline editor `AXTextArea` views).
    NewlinesOnly,
    /// Contains an unsafe editing/navigation control character (Tab, Backspace,
    /// Delete, Backtab, Escape, other C0/C1 controls, U+2028/U+2029) that must
    /// never be posted via synthetic key events.
    UnsafeControl,
}

/// Classify control characters across the entire candidate string before any
/// event is constructed or posted.
pub fn classify_control_chars(text: &str) -> ControlCharClass {
    let mut has_newline = false;
    for ch in text.chars() {
        if matches!(ch, '\n' | '\r') {
            has_newline = true;
        } else if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
            return ControlCharClass::UnsafeControl;
        }
    }
    if has_newline {
        ControlCharClass::NewlinesOnly
    } else {
        ControlCharClass::None
    }
}

/// Typed delivery failure carrying the exact unsent UTF-8 suffix so the app
/// never rescues protected or unverified destinations to the system clipboard,
/// while preserving ordinary dictation's exact unposted suffix privately for
/// explicit Retry Copy or Discard once safe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeliveryError {
    /// macOS Secure Keyboard Entry or an `AXSecureTextField` became active at
    /// delivery time: withhold both synthetic typing and automatic clipboard
    /// writes, retaining the exact unposted suffix privately for explicit
    /// Retry Copy or Discard once the user leaves the protected field.
    SecureInput { unsent: String },
    /// Destination PID, AX element identity, ownership, or protection status
    /// could not be verified (`ProtectionStatus::Unknown`): withhold both
    /// synthetic typing and automatic clipboard writes, retaining privately.
    UnverifiedTarget { unsent: String },
    /// Post-event Accessibility access is missing or was revoked mid-session.
    AccessibilityDenied { unsent: String },
    /// Verified ordinary foreground app, focused element, or selection changed
    /// before or during delivery.
    FocusChanged { unsent: String },
    /// Text contains unsafe editing controls, or line breaks targeting an
    /// app/field not positively verified as a safe multiline `AXTextArea`.
    ControlCharsRequirePaste { unsent: String },
    /// A single extended grapheme cluster exceeded the per-event UTF-16 cap
    /// or Quartz event construction failed before posting.
    EventCreationFailed { message: String, unsent: String },
}

impl DeliveryError {
    /// Exact unsent text eligible for automatic clipboard rescue, or `None`
    /// when automatic clipboard copy is forbidden (`SecureInput` and
    /// `UnverifiedTarget`). Callers must ALSO recheck
    /// `current_protection_status() == ProtectionStatus::VerifiedOrdinary`
    /// immediately before writing to the pasteboard.
    pub fn unsent_for_clipboard(&self) -> Option<&str> {
        match self {
            Self::SecureInput { .. } | Self::UnverifiedTarget { .. } => None,
            Self::AccessibilityDenied { unsent }
            | Self::FocusChanged { unsent }
            | Self::ControlCharsRequirePaste { unsent }
            | Self::EventCreationFailed { unsent, .. } => Some(unsent.as_str()),
        }
    }

    /// Exact unposted UTF-8 suffix eligible for private volatile in-memory
    /// recovery (explicit user Retry Copy / Discard once safe).
    pub fn private_rescue_suffix(&self) -> Option<&str> {
        let unsent = match self {
            Self::SecureInput { unsent }
            | Self::UnverifiedTarget { unsent }
            | Self::AccessibilityDenied { unsent }
            | Self::FocusChanged { unsent }
            | Self::ControlCharsRequirePaste { unsent }
            | Self::EventCreationFailed { unsent, .. } => unsent.as_str(),
        };
        (!unsent.is_empty()).then_some(unsent)
    }

    /// Short status-bar notice describing why automatic delivery stopped.
    pub fn user_notice(&self) -> &'static str {
        match self {
            Self::SecureInput { .. } => {
                "Secure input active — use Retry Copy after leaving password field"
            }
            Self::UnverifiedTarget { .. } => "Target unverified — use Retry Copy in menu",
            Self::AccessibilityDenied { .. } => {
                "Accessibility blocked — transcript on clipboard (⌘V)"
            }
            Self::FocusChanged { .. } => "Focus changed — transcript on clipboard (⌘V)",
            Self::ControlCharsRequirePaste { .. } => {
                "Special characters copied to clipboard (⌘V)"
            }
            Self::EventCreationFailed { .. } => "Paste blocked — transcript on clipboard (⌘V)",
        }
    }
}

impl fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SecureInput { .. } => {
                f.write_str("Secure Keyboard Entry or secure text field active")
            }
            Self::UnverifiedTarget { .. } => {
                f.write_str("destination identity or protection status could not be verified")
            }
            Self::AccessibilityDenied { .. } => {
                f.write_str("CGPreflightPostEventAccess returned false")
            }
            Self::FocusChanged { .. } => {
                f.write_str("focused application/field/selection changed during delivery")
            }
            Self::ControlCharsRequirePaste { .. } => {
                f.write_str("text contains control characters requiring manual paste")
            }
            Self::EventCreationFailed { message, .. } => {
                write!(f, "CGEvent delivery error: {message}")
            }
        }
    }
}

impl std::error::Error for DeliveryError {}

// Carbon `Boolean` is `unsigned char` (`u8`), never Rust `bool` (MacTypes.h:311).
// `IsSecureEventInputEnabled` is marked non-thread-safe in CarbonEventsCore.h:3056,
// so off-main callers dispatch asynchronously to the main queue with a bounded
// wait and fail closed on timeout or app termination (never `exec_sync`, which
// would deadlock against `applicationWillTerminate:`).
#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn IsSecureEventInputEnabled() -> u8;
}

unsafe extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CFRange {
    location: isize,
    length: isize,
}

const K_AX_ERROR_SUCCESS: i32 = 0;
const K_AX_ERROR_ATTRIBUTE_UNSUPPORTED: i32 = -25205;
const K_AX_ERROR_NO_VALUE: i32 = -25212;
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;
const K_AX_VALUE_AX_ERROR_TYPE: u32 = 5;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringGetLength(the_string: CFTypeRef) -> isize;
    fn CFStringGetCharacters(the_string: CFTypeRef, range: CFRange, buffer: *mut u16);
    fn CFArrayGetTypeID() -> usize;
    fn CFArrayGetCount(the_array: CFTypeRef) -> isize;
    fn CFArrayGetValueAtIndex(the_array: CFTypeRef, idx: isize) -> CFTypeRef;
    fn CFBooleanGetTypeID() -> usize;
    fn CFBooleanGetValue(boolean: CFTypeRef) -> u8;
    fn CFNullGetTypeID() -> usize;
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXUIElementGetTypeID() -> usize;
    fn AXUIElementCreateSystemWide() -> *mut c_void;
    fn AXUIElementSetMessagingTimeout(element: *mut c_void, timeout_in_seconds: f32) -> i32;
    fn AXUIElementGetPid(element: *mut c_void, pid: *mut i32) -> i32;
    fn AXUIElementCopyAttributeValue(
        element: *mut c_void,
        attribute: *const c_void,
        value: *mut CFTypeRef,
    ) -> i32;
    fn AXUIElementCopyMultipleAttributeValues(
        element: *mut c_void,
        attributes: CFTypeRef,
        options: u32,
        values: *mut CFTypeRef,
    ) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(
        element: *mut c_void,
        parameterized_attribute: *const c_void,
        parameter: CFTypeRef,
        result: *mut CFTypeRef,
    ) -> i32;
    fn AXValueGetTypeID() -> usize;
    fn AXValueGetType(value: CFTypeRef) -> u32;
    fn AXValueCreate(value_type: u32, value_ptr: *const c_void) -> CFTypeRef;
    fn AXValueGetValue(value: CFTypeRef, value_type: u32, value_ptr: *mut c_void) -> u8;
}

/// Query Carbon `IsSecureEventInputEnabled()` directly on the main thread and
/// refresh `SECURE_INPUT_CACHE`.
pub fn poll_secure_input_on_main(_mtm: MainThreadMarker) -> bool {
    // SAFETY: `MainThreadMarker` proves execution on the main thread; Carbon
    // `Boolean` is `u8`.
    let enabled = unsafe { IsSecureEventInputEnabled() != 0 };
    SECURE_INPUT_CACHE.store(enabled, Ordering::Release);
    enabled
}

/// True while macOS Secure Keyboard Entry is active anywhere in the session
/// (or failing closed when the app is terminating / main queue does not answer
/// within `SECURE_QUERY_TIMEOUT`). Never uses `DispatchQueue::main().exec_sync`,
/// eliminating the shutdown deadlock cycle between main termination and
/// background watchers.
pub fn is_secure_event_input_enabled() -> bool {
    if APP_TERMINATING.load(Ordering::Acquire) {
        return true;
    }
    if let Some(mtm) = MainThreadMarker::new() {
        return poll_secure_input_on_main(mtm);
    }
    if MAIN_LOOP_RUNNING.load(Ordering::Acquire) {
        let reply = Arc::new((Mutex::new(None::<bool>), Condvar::new()));
        let reply_for_main = Arc::clone(&reply);
        DispatchQueue::main().exec_async(move || {
            let val = if APP_TERMINATING.load(Ordering::Acquire) {
                true
            } else {
                // SAFETY: executing on the main queue; Carbon `Boolean` is `u8`.
                let enabled = unsafe { IsSecureEventInputEnabled() != 0 };
                SECURE_INPUT_CACHE.store(enabled, Ordering::Release);
                enabled
            };
            let (lock, cv) = &*reply_for_main;
            *lock.lock() = Some(val);
            cv.notify_all();
        });
        let (lock, cv) = &*reply;
        let mut guard = lock.lock();
        let deadline = Instant::now() + SECURE_QUERY_TIMEOUT;
        while guard.is_none() {
            if APP_TERMINATING.load(Ordering::Acquire) {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || cv.wait_for(&mut guard, remaining).timed_out() {
                // Fail closed on main-queue stall or termination.
                return true;
            }
        }
        return guard.unwrap_or(true);
    }
    SECURE_INPUT_CACHE.load(Ordering::Acquire)
}

/// Fast check returning `true` if EITHER Carbon Secure Keyboard Entry OR an
/// `AXSecureTextField` is currently active. Used by capture-time protection
/// monitoring where only a positive protected signal discards audio.
pub fn is_protected_input_active() -> bool {
    if is_secure_event_input_enabled() {
        return true;
    }
    ax_probe_focused_element_quick(0.02).0 == ProtectionStatus::Protected
}

/// Verified pre-release focused field and selection snapshot bound to an
/// active dictation session generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ObservedFieldSnapshot {
    pub owner_pid: i32,
    pub element: AxElementHandle,
    pub selection: SelectionRange,
}

/// Fast 3-state probe returning `(ProtectionStatus, Option<ObservedFieldSnapshot>)`
/// so capture monitors and release snapshots can distinguish `Protected`,
/// `VerifiedOrdinary`, and `Unknown` (never conflating AX IPC timeouts/errors
/// with ordinary text fields) while capturing the exact focused element and
/// selection range prior to release/endpoint.
pub(crate) fn probe_protection_and_element(
    timeout_seconds: f32,
) -> (ProtectionStatus, Option<ObservedFieldSnapshot>) {
    if is_secure_event_input_enabled() {
        return (ProtectionStatus::Protected, None);
    }
    ax_probe_focused_element_quick(timeout_seconds)
}

/// Classify the currently focused destination as `Protected`,
/// `VerifiedOrdinary`, or `Unknown`. Automatic clipboard rescue and external
/// rewrite are allowed ONLY when this returns `ProtectionStatus::VerifiedOrdinary`.
/// Queries `AXFocusedUIElement` -> `frontmost_app()` -> single atomic
/// `AXUIElementCopyMultipleAttributeValues(elem, ["AXFocused", "AXSubrole"])`
/// (zero `AXRole` or `AXSelectedTextRange` IPCs), so same-element protection
/// transitions and focus changes during `AXFocusedUIElement` or
/// `frontmost_app()` all fail closed.
pub fn current_protection_status() -> ProtectionStatus {
    current_protection_status_for_target(None)
}

/// Classify live protection status while optionally requiring the focused
/// element and owning PID to match a captured dictation `FocusTarget`.
pub fn current_protection_status_for_target(expected: Option<&FocusTarget>) -> ProtectionStatus {
    let expected_identity = expected.map(|t| (t.pid, t.ax_element.as_ref()));
    current_protection_status_with(
        expected_identity,
        is_secure_event_input_enabled,
        || frontmost_app().map(|(pid, _)| pid),
        ax_query_focused_element,
        ax_element_focused_and_subrole,
        ax_element_subrole,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxFocusedCheck {
    Focused,
    NotFocused,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AxSubroleCheck {
    Secure,
    Ordinary,
    Unknown,
}

fn current_protection_status_with<E: PartialEq>(
    expected_target: Option<(i32, Option<&E>)>,
    mut is_secure: impl FnMut() -> bool,
    mut frontmost_pid: impl FnMut() -> Option<i32>,
    mut query_focused: impl FnMut() -> Option<(Option<i32>, E)>,
    mut query_focused_and_subrole: impl FnMut(&E) -> (AxFocusedCheck, AxSubroleCheck),
    mut query_subrole: impl FnMut(&E) -> AxSubroleCheck,
) -> ProtectionStatus {
    if is_secure() {
        return ProtectionStatus::Protected;
    }
    // Query `AXFocusedUIElement` BEFORE `frontmost_app()` so a same-application
    // field switch during `frontmost_app()` is detected by the atomic
    // `(AXFocused, AXSubrole)` confirmation on `elem1` below.
    let Some((owner1, elem1)) = query_focused() else {
        return if is_secure() {
            ProtectionStatus::Protected
        } else {
            ProtectionStatus::Unknown
        };
    };
    if is_secure() {
        return ProtectionStatus::Protected;
    }
    if let Some((expected_pid, expected_elem)) = expected_target {
        let matches_expected =
            owner1 == Some(expected_pid) && expected_elem.is_some_and(|exp| *exp == elem1);
        if !matches_expected {
            return if query_subrole(&elem1) == AxSubroleCheck::Secure || is_secure() {
                ProtectionStatus::Protected
            } else {
                ProtectionStatus::Unknown
            };
        }
    }
    let Some(pid1) = frontmost_pid() else {
        return if is_secure() || query_subrole(&elem1) == AxSubroleCheck::Secure {
            ProtectionStatus::Protected
        } else {
            ProtectionStatus::Unknown
        };
    };
    if is_secure() {
        return ProtectionStatus::Protected;
    }
    if owner1 != Some(pid1) {
        return if query_subrole(&elem1) == AxSubroleCheck::Secure || is_secure() {
            ProtectionStatus::Protected
        } else {
            ProtectionStatus::Unknown
        };
    }
    // Single atomic final AX IPC reading BOTH `AXFocused` and `AXSubrole` on
    // `elem1` (zero `AXRole` or `AXSelectedTextRange` IPCs, zero subsequent
    // AX or `frontmost_app()` calls on the `VerifiedOrdinary` path).
    match query_focused_and_subrole(&elem1) {
        (_, AxSubroleCheck::Secure) => ProtectionStatus::Protected,
        (AxFocusedCheck::Focused, AxSubroleCheck::Ordinary) => {
            if is_secure() {
                ProtectionStatus::Protected
            } else {
                ProtectionStatus::VerifiedOrdinary
            }
        }
        (AxFocusedCheck::NotFocused, _) => {
            if is_secure() {
                return ProtectionStatus::Protected;
            }
            // Reject path only: inspect current focused element strictly to
            // classify `Protected` vs `Unknown` (never `VerifiedOrdinary`).
            if let Some((_, elem2)) = query_focused() {
                if query_subrole(&elem2) == AxSubroleCheck::Secure {
                    return ProtectionStatus::Protected;
                }
            }
            if is_secure() {
                ProtectionStatus::Protected
            } else {
                ProtectionStatus::Unknown
            }
        }
        _ => {
            if is_secure() {
                ProtectionStatus::Protected
            } else {
                ProtectionStatus::Unknown
            }
        }
    }
}

fn ax_query_focused_element() -> Option<(Option<i32>, AxElementHandle)> {
    // SAFETY: `AXUIElementCreateSystemWide` returns an owned `AXUIElementRef`.
    let system_wide = unsafe { AXUIElementCreateSystemWide() };
    if system_wide.is_null() {
        return None;
    }
    let _sys_guard = CfGuard(system_wide.cast());
    // SAFETY: valid `AXUIElementRef`; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(system_wide, 0.05) };

    let focused_attr = CFString::new("AXFocusedUIElement");
    let mut focused_ref: CFTypeRef = ptr::null();
    // SAFETY: valid system-wide element, valid CFString attribute, valid out pointer.
    let err = unsafe {
        AXUIElementCopyAttributeValue(
            system_wide,
            focused_attr.as_concrete_TypeRef().cast(),
            &mut focused_ref,
        )
    };
    if err != K_AX_ERROR_SUCCESS {
        return None;
    }
    let focused_handle = try_wrap_ax_element(focused_ref)?;
    let owner_pid = ax_element_pid(focused_handle.0 as *mut c_void);
    Some((owner_pid, focused_handle))
}

fn classify_borrowed_focused_value(val: CFTypeRef) -> AxFocusedCheck {
    if val.is_null() {
        return AxFocusedCheck::Unknown;
    }
    // SAFETY: `val` is a live non-null CoreFoundation object borrowed from the
    // `CFArray` returned by `AXUIElementCopyMultipleAttributeValues`.
    let tid = unsafe { CFGetTypeID(val) as usize };
    // SAFETY: `CFBooleanGetTypeID` returns a process-constant CFTypeID.
    if tid == unsafe { CFBooleanGetTypeID() as usize } {
        // SAFETY: `val` is verified to be a `CFBooleanRef`.
        if unsafe { CFBooleanGetValue(val) != 0 } {
            AxFocusedCheck::Focused
        } else {
            AxFocusedCheck::NotFocused
        }
    } else {
        AxFocusedCheck::Unknown
    }
}

fn classify_borrowed_subrole_value(val: CFTypeRef) -> AxSubroleCheck {
    if val.is_null() {
        return AxSubroleCheck::Unknown;
    }
    // SAFETY: `val` is a live non-null CoreFoundation object borrowed from the
    // `CFArray` returned by `AXUIElementCopyMultipleAttributeValues`.
    let tid = unsafe { CFGetTypeID(val) as usize };
    // SAFETY: `CFStringGetTypeID` returns a process-constant CFTypeID.
    if tid == unsafe { CFStringGetTypeID() as usize } {
        // SAFETY: `val` is verified to be a `CFStringRef`; Get rule does not release.
        let subrole = unsafe { CFString::wrap_under_get_rule(val.cast()) }.to_string();
        if subrole == "AXSecureTextField" {
            AxSubroleCheck::Secure
        } else {
            AxSubroleCheck::Ordinary
        }
    // SAFETY: `AXValueGetTypeID` returns a process-constant CFTypeID.
    } else if tid == unsafe { AXValueGetTypeID() } {
        // SAFETY: `val` is verified to be an `AXValueRef`.
        if unsafe { AXValueGetType(val) } == K_AX_VALUE_AX_ERROR_TYPE {
            let mut ax_err: i32 = 0;
            // SAFETY: `val` is an `AXValue` of type `kAXValueAXErrorType`, which holds `AXError` (`i32`).
            let ok = unsafe {
                AXValueGetValue(
                    val,
                    K_AX_VALUE_AX_ERROR_TYPE,
                    (&mut ax_err as *mut i32).cast(),
                )
            };
            if ok != 0
                && matches!(
                    ax_err,
                    K_AX_ERROR_ATTRIBUTE_UNSUPPORTED | K_AX_ERROR_NO_VALUE
                )
            {
                AxSubroleCheck::Ordinary
            } else {
                AxSubroleCheck::Unknown
            }
        } else {
            AxSubroleCheck::Unknown
        }
    // SAFETY: `CFNullGetTypeID` returns a process-constant CFTypeID.
    } else if tid == unsafe { CFNullGetTypeID() as usize } {
        // Per AXUIElement.h, `CFNull` in `CopyMultipleAttributeValues` marks
        // an unsupported/absent attribute (standard for ordinary controls with
        // no `AXSubrole`).
        AxSubroleCheck::Ordinary
    } else {
        AxSubroleCheck::Unknown
    }
}

fn ax_element_focused_and_subrole(elem: &AxElementHandle) -> (AxFocusedCheck, AxSubroleCheck) {
    let focused_elem = elem.0 as *mut c_void;
    // SAFETY: verified `AXUIElementRef`; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, 0.05) };
    let attrs = CFArray::from_CFTypes(&[CFString::new("AXFocused"), CFString::new("AXSubrole")]);
    let mut values_ref: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFArray of CFString attribute names,
    // options = 0 so per-attribute errors are returned inside the array, valid out pointer.
    let err = unsafe {
        AXUIElementCopyMultipleAttributeValues(
            focused_elem,
            attrs.as_concrete_TypeRef().cast(),
            0,
            &mut values_ref,
        )
    };
    if err != K_AX_ERROR_SUCCESS || values_ref.is_null() {
        return (AxFocusedCheck::Unknown, AxSubroleCheck::Unknown);
    }
    let _values_guard = CfGuard(values_ref);
    // SAFETY: `values_ref` is a live retained CF object owned by `_values_guard`.
    if unsafe { CFGetTypeID(values_ref) as usize } != unsafe { CFArrayGetTypeID() as usize } {
        return (AxFocusedCheck::Unknown, AxSubroleCheck::Unknown);
    }
    // SAFETY: `values_ref` is verified to be a `CFArrayRef`.
    if unsafe { CFArrayGetCount(values_ref) } < 2 {
        return (AxFocusedCheck::Unknown, AxSubroleCheck::Unknown);
    }
    // SAFETY: index 0 and 1 are in bounds; `CFArrayGetValueAtIndex` follows the Get rule.
    let focused_val = unsafe { CFArrayGetValueAtIndex(values_ref, 0) };
    let subrole_val = unsafe { CFArrayGetValueAtIndex(values_ref, 1) };
    (
        classify_borrowed_focused_value(focused_val),
        classify_borrowed_subrole_value(subrole_val),
    )
}

fn ax_element_subrole(elem: &AxElementHandle) -> AxSubroleCheck {
    let focused_elem = elem.0 as *mut c_void;
    // SAFETY: verified `AXUIElementRef`; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, 0.05) };
    let subrole_attr = CFString::new("AXSubrole");
    let mut subrole_ref: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
    let subrole_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            subrole_attr.as_concrete_TypeRef().cast(),
            &mut subrole_ref,
        )
    };
    match subrole_err {
        K_AX_ERROR_SUCCESS => match try_wrap_cf_string(subrole_ref) {
            Some(subrole) if subrole == "AXSecureTextField" => AxSubroleCheck::Secure,
            Some(_) => AxSubroleCheck::Ordinary,
            None => AxSubroleCheck::Unknown,
        },
        K_AX_ERROR_ATTRIBUTE_UNSUPPORTED | K_AX_ERROR_NO_VALUE => AxSubroleCheck::Ordinary,
        _ => AxSubroleCheck::Unknown,
    }
}

/// True when the process currently has Accessibility / post-event permission.
pub fn has_post_event_access() -> bool {
    // SAFETY: `CGPreflightPostEventAccess` is a read-only CoreGraphics query.
    unsafe { CGPreflightPostEventAccess() }
}

/// Snapshot the currently frontmost macOS application (PID + bundle ID).
pub fn frontmost_app() -> Option<(i32, Option<String>)> {
    autoreleasepool(|_| {
        let workspace = NSWorkspace::sharedWorkspace();
        // SAFETY: `frontmostApplication` returns an optional retained/autoreleased
        // `NSRunningApplication`.
        let app: Option<Retained<AnyObject>> =
            unsafe { msg_send![&workspace, frontmostApplication] };
        let app = app?;
        // SAFETY: `app` is a valid retained `NSRunningApplication`; `processIdentifier` returns `pid_t`.
        let pid: i32 = unsafe { msg_send![&app, processIdentifier] };
        // SAFETY: `app` is a valid retained `NSRunningApplication`; `bundleIdentifier` returns optional `NSString`.
        let bundle_ns: Option<Retained<NSString>> =
            unsafe { msg_send![&app, bundleIdentifier] };
        Some((pid, bundle_ns.map(|s| s.to_string())))
    })
}

/// Pure field/selection verification shared by pinned async enrichment and
/// generation-bound endpoint capture so missing expected identity NEVER
/// matches an arbitrary later field when `require_expected` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matches_expected_field<E: PartialEq>(
    pinned_pid: i32,
    frontmost_pid: Option<i32>,
    subrole_verified: bool,
    current_element: Option<&E>,
    current_owner_pid: Option<i32>,
    current_selection: Option<SelectionRange>,
    expected: Option<(i32, &E, SelectionRange)>,
    require_expected: bool,
) -> bool {
    let Some(cur_sel) = current_selection else {
        return false;
    };
    if frontmost_pid != Some(pinned_pid)
        || !subrole_verified
        || current_element.is_none()
        || current_owner_pid != Some(pinned_pid)
    {
        return false;
    }
    match expected {
        Some((exp_pid, exp_elem, exp_sel)) => {
            exp_pid == pinned_pid && current_element == Some(exp_elem) && cur_sel == exp_sel
        }
        None => !require_expected,
    }
}

/// Enrich a synchronously pinned `(pinned_pid, pinned_bundle)` with AX element
/// identity, owning PID, selection range, and protection status. Requires a
/// previously observed pre-release field+selection snapshot (`expected_field`)
/// matching `pinned_pid`; if no pre-release snapshot was observed, if the
/// active app/field/selection changed, or if AX subrole/ownership could not be
/// verified, the target fails closed with `ProtectionStatus::Unknown` so
/// delivery never adopts a later field.
pub(crate) fn capture_focus_target_for_pinned_with_expected(
    pinned_pid: i32,
    pinned_bundle: Option<String>,
    expected_field: Option<&ObservedFieldSnapshot>,
) -> FocusTarget {
    capture_focus_target_for_pinned_inner(pinned_pid, pinned_bundle, expected_field, true)
}

fn capture_focus_target_for_pinned_inner(
    pinned_pid: i32,
    pinned_bundle: Option<String>,
    expected_field: Option<&ObservedFieldSnapshot>,
    require_expected: bool,
) -> FocusTarget {
    if is_secure_event_input_enabled() {
        return FocusTarget {
            pid: pinned_pid,
            bundle_id: pinned_bundle,
            ax_element: None,
            ax_owner_pid: None,
            selection: None,
            protection: ProtectionStatus::Protected,
        };
    }
    let ax = ax_focused_context(false);
    if ax.is_secure_field && ax.owner_pid.map_or(true, |p| p == pinned_pid) {
        return FocusTarget {
            pid: pinned_pid,
            bundle_id: pinned_bundle,
            ax_element: None,
            ax_owner_pid: None,
            selection: None,
            protection: ProtectionStatus::Protected,
        };
    }
    let frontmost_pid = frontmost_app().map(|(p, _)| p);
    let expected = expected_field.map(|obs| (obs.owner_pid, &obs.element, obs.selection));
    if matches_expected_field(
        pinned_pid,
        frontmost_pid,
        ax.subrole_verified,
        ax.element.as_ref(),
        ax.owner_pid,
        ax.selection,
        expected,
        require_expected,
    ) {
        FocusTarget {
            pid: pinned_pid,
            bundle_id: pinned_bundle,
            ax_element: ax.element,
            ax_owner_pid: ax.owner_pid,
            selection: ax.selection,
            protection: ProtectionStatus::VerifiedOrdinary,
        }
    } else {
        FocusTarget {
            pid: pinned_pid,
            bundle_id: pinned_bundle,
            ax_element: None,
            ax_owner_pid: None,
            selection: None,
            protection: ProtectionStatus::Unknown,
        }
    }
}

/// Capture the full target snapshot (frontmost app PID + bundle ID + focused
/// AX element + owning PID + selection + protection) at dictation end before
/// any blocking ASR or rewrite runs. Generation-bound endpoint slots reconcile
/// this snapshot against their pre-release observation (or fail closed when
/// none was observed).
pub fn capture_focus_target() -> Option<FocusTarget> {
    let (pid, bundle_id) = frontmost_app()?;
    Some(capture_focus_target_for_pinned_inner(
        pid, bundle_id, None, false,
    ))
}

/// Positively identified multiline plain/rich-text editors where literal
/// newlines in `AXTextArea` views do not execute commands or submit forms.
/// Unknown apps, terminals (including Ghostty, Rex, iTerm, Terminal, Warp,
/// Kitty, WezTerm, IDE integrated terminals), and chat apps are excluded and
/// route multiline text to clipboard rescue instead.
pub fn is_safe_multiline_editor(bundle_id: &str) -> bool {
    matches!(
        bundle_id,
        "com.apple.Notes"
            | "com.apple.TextEdit"
            | "com.apple.mail"
            | "md.obsidian"
            | "com.apple.iWork.Pages"
    )
}

/// True when `text` is a single non-whitespace token (`file.tar.gz`,
/// `api.getUser`, `PART.RS`, `ID7b12`), as opposed to multi-word prose.
fn is_single_token(text: &str) -> bool {
    !text.is_empty() && !text.chars().any(char::is_whitespace)
}

/// Strip trailing sentence punctuation from a single token while keeping
/// internal dots (`file.rs.` -> `file.rs`, `tar.gz` -> `tar.gz`).
fn trim_trailing_sentence_punct(text: &str) -> &str {
    let trimmed = text.trim_end_matches(['.', ',', '!', '?', ';', ':']);
    if trimmed.is_empty() {
        text
    } else {
        trimmed
    }
}

/// True when `text` is a single ALL-CAPS code/extension token with no spaces
/// or lowercase letters (e.g. `"AB"`, `"CD"`, `"RS"`, `"PDF"`, `"RC1"`), as
/// opposed to ordinary prose (`"NASA is ready."`, `"launched"`, `"Next"`).
fn is_single_all_caps_code_token(text: &str) -> bool {
    !text.is_empty()
        && text.chars().any(|c| c.is_ascii_uppercase())
        && text
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// Whether prepending a single space avoids gluing `next_text` onto the
/// character immediately before the caret (`prev_char`), while keeping
/// replacement selections, numeric/code runs (`3` + `5`, `AB` + `12`,
/// `12` + `AB`, `AB` + `CD`, `ID7` + `b12`), numeric commas (`3,` + `5`),
/// decimals (`3.` + `5`), and dotted identifiers/extensions (`part.` + `rs`,
/// `file.` + `tar.gz`, `api.` + `getUser`, `PART.` + `RS`, `bolt2.` + `PDF`,
/// `v2.` + `RC1`, `file.` + `rs.`, `data.` + `items[0]`) intact, and
/// preserving ordinary word/sentence separation (`5` + `boxes`,
/// `NASA` + `launched`, `OK.` + `NASA is ready.`, `OK.` + `NASA`,
/// `3.` + `Next`, `end.` + `Second.`, `hello` + `world`).
pub fn needs_leading_space(
    prev_prev: Option<char>,
    prev_char: Option<char>,
    selection_non_empty: bool,
    next_text: &str,
) -> bool {
    if selection_non_empty {
        return false;
    }
    let Some(prev) = prev_char else {
        return false;
    };
    let Some(next) = next_text.chars().next() else {
        return false;
    };
    let next_starts_word = next.is_alphanumeric()
        || matches!(next, '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '$' | '@' | '#');
    if !next_starts_word {
        return false;
    }

    let single_token = is_single_token(next_text);

    // Keep numeric runs (`3` + `5`), digit+ALL-CAPS code tokens (`12` + `AB`),
    // and identifier continuations (`ID7` + `b12`) intact, while separating
    // digits from ordinary prose (`5` + `boxes`).
    if prev.is_ascii_digit() {
        if next.is_ascii_digit() || is_single_all_caps_code_token(next_text) {
            return false;
        }
        if single_token
            && prev_prev.is_some_and(|c| c.is_ascii_uppercase() || c == '_')
            && next_text.chars().any(|c| c.is_ascii_digit())
        {
            return false;
        }
        return true;
    }

    // Keep numeric commas (`3,` + `5`) intact.
    if prev == ',' && prev_prev.is_some_and(|c| c.is_ascii_digit()) && next.is_ascii_digit() {
        return false;
    }

    // Distinguish decimals (`3.` + `5`, `.` + `5`) and dotted identifiers /
    // extensions (`part.` + `rs`, `file.` + `tar.gz`, `api.` + `getUser`,
    // `pkg.` + `v2.beta`, `file.` + `rs.`, `data.` + `items[0]`, `part.` + `RS`,
    // `bolt2.` + `PDF`, `v2.` + `RC1`, `PART.` + `RS`) from ordinary sentences
    // (`OK.` + `NASA is ready.`, `OK.` + `NASA`, `3.` + `Next`, `end.` + `Second.`,
    // `end.` + `I went`, `done.` + `(note)`).
    if prev == '.' {
        if next.is_ascii_digit() {
            return false;
        }
        if single_token {
            let stem = trim_trailing_sentence_punct(next_text);
            if stem.starts_with(|c: char| c.is_ascii_lowercase()) {
                return false;
            }
            if is_single_all_caps_code_token(stem) {
                if prev_prev
                    .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                {
                    return false;
                }
                if prev_prev.is_some_and(|c| c.is_ascii_uppercase())
                    && (stem.len() <= 3 || stem.chars().any(|c| c.is_ascii_digit()))
                {
                    return false;
                }
            }
        }
        return true;
    }

    // Keep code tokens (`AB` + `12`, `AB` + `CD`) intact, while separating
    // uppercase acronyms/pronouns from ordinary prose (`NASA` + `launched`,
    // `NASA` + `2 missions`, `I` + `went`).
    if prev.is_ascii_uppercase() {
        if next.is_ascii_digit() && single_token {
            return false;
        }
        let prev_is_caps_run = prev_prev
            .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
        if prev_is_caps_run && is_single_all_caps_code_token(next_text) {
            return false;
        }
        return true;
    }

    prev.is_alphabetic()
        || matches!(prev, '!' | '?' | ',' | ';' | ')' | ']' | '}' | '”' | '’')
}

/// Decode the character ending at `last_unit`, using `prev_unit` ONLY when
/// `last_unit` is a UTF-16 trailing low surrogate (`0xDC00..=0xDFFF`). Returns
/// `None` on unpaired surrogates instead of panicking.
pub fn decode_ax_utf16_tail(last_unit: u16, prev_unit: Option<u16>) -> Option<char> {
    if (0xDC00..=0xDFFF).contains(&last_unit) {
        let hi = prev_unit?;
        if !(0xD800..=0xDBFF).contains(&hi) {
            return None;
        }
        char::decode_utf16([hi, last_unit]).next()?.ok()
    } else if (0xD800..=0xDBFF).contains(&last_unit) {
        None
    } else {
        char::decode_utf16([last_unit]).next()?.ok()
    }
}

struct CfGuard(CFTypeRef);
impl Drop for CfGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created/retained by a CoreFoundation or
            // Accessibility Copy/Create function and is released once here.
            unsafe { CFRelease(self.0) };
        }
    }
}

/// Validate a freshly copied `CFTypeRef` against `CFStringGetTypeID()` before
/// transferring ownership to `CFString`. Releases and returns `None` on type
/// mismatch.
fn try_wrap_cf_string(raw: CFTypeRef) -> Option<CFString> {
    if raw.is_null() {
        return None;
    }
    let guard = CfGuard(raw);
    // SAFETY: `raw` is a live retained CF object; `CFGetTypeID` and
    // `CFStringGetTypeID` are read-only runtime type queries.
    let matches = unsafe { CFGetTypeID(raw) == CFStringGetTypeID() };
    if !matches {
        return None;
    }
    std::mem::forget(guard);
    // SAFETY: type ID verified as `CFString`; ownership transferred once.
    Some(unsafe { CFString::wrap_under_create_rule(raw.cast()) })
}

/// Validate a freshly copied `CFTypeRef` against `AXUIElementGetTypeID()`
/// before transferring ownership to `AxElementHandle`. Releases and returns
/// `None` on type mismatch.
fn try_wrap_ax_element(raw: CFTypeRef) -> Option<AxElementHandle> {
    if raw.is_null() {
        return None;
    }
    let guard = CfGuard(raw);
    // SAFETY: `raw` is a live retained CF object; `CFGetTypeID` and
    // `AXUIElementGetTypeID` are read-only runtime type queries.
    let matches = unsafe { CFGetTypeID(raw) == AXUIElementGetTypeID() as core_foundation::base::CFTypeID };
    if !matches {
        return None;
    }
    std::mem::forget(guard);
    Some(AxElementHandle(raw))
}

/// Validate a freshly copied `CFTypeRef` against `AXValueGetTypeID()` and
/// `kAXValueCFRangeType` before calling `AXValueGetValue`. Always releases
/// `raw` before returning.
fn try_extract_ax_range(raw: CFTypeRef) -> Option<SelectionRange> {
    if raw.is_null() {
        return None;
    }
    let _guard = CfGuard(raw);
    // SAFETY: `raw` is a live retained CF object; dynamic type checked before
    // calling `AXValueGetType` and `AXValueGetValue`.
    let is_range_value = unsafe {
        CFGetTypeID(raw) == AXValueGetTypeID() as core_foundation::base::CFTypeID
            && AXValueGetType(raw) == K_AX_VALUE_CF_RANGE_TYPE
    };
    if !is_range_value {
        return None;
    }
    let mut sel = CFRange::default();
    // SAFETY: `raw` verified as `AXValueRef` of subtype `kAXValueCFRangeType`;
    // `sel` matches `CFRange`; AX `Boolean` is `u8`.
    let got_range = unsafe {
        AXValueGetValue(
            raw,
            K_AX_VALUE_CF_RANGE_TYPE,
            (&mut sel as *mut CFRange).cast(),
        ) != 0
    };
    if !got_range || sel.location < 0 || sel.length < 0 {
        return None;
    }
    Some(SelectionRange {
        location: sel.location,
        length: sel.length,
    })
}

fn ax_element_pid(elem: *mut c_void) -> Option<i32> {
    let mut pid: i32 = 0;
    // SAFETY: `elem` is a verified live `AXUIElementRef`; `pid` is a valid out pointer.
    let err = unsafe { AXUIElementGetPid(elem, &mut pid) };
    (err == K_AX_ERROR_SUCCESS && pid > 0).then_some(pid)
}

/// Read a single UTF-16 code unit at `location` from `focused_elem` via
/// `AXStringForRange` + `CFStringGetCharacters`, validating `CFStringGetTypeID`
/// and never invoking UTF-8 conversion on potentially split surrogate pairs.
fn ax_read_single_utf16(focused_elem: *mut c_void, location: isize) -> Option<u16> {
    if location < 0 {
        return None;
    }
    let probe_range = CFRange {
        location,
        length: 1,
    };
    // SAFETY: `probe_range` matches `kAXValueCFRangeType`.
    let ax_range = unsafe {
        AXValueCreate(
            K_AX_VALUE_CF_RANGE_TYPE,
            (&probe_range as *const CFRange).cast(),
        )
    };
    if ax_range.is_null() {
        return None;
    }
    let _ax_range_guard = CfGuard(ax_range);

    let str_attr = CFString::new("AXStringForRange");
    let mut out_str: CFTypeRef = ptr::null();
    // SAFETY: valid focused element, valid CFString attribute, valid AXValueRef.
    let err = unsafe {
        AXUIElementCopyParameterizedAttributeValue(
            focused_elem,
            str_attr.as_concrete_TypeRef().cast(),
            ax_range,
            &mut out_str,
        )
    };
    if err != K_AX_ERROR_SUCCESS || out_str.is_null() {
        return None;
    }
    let out_cf = try_wrap_cf_string(out_str)?;
    let out_ref: CFTypeRef = out_cf.as_concrete_TypeRef().cast();
    // SAFETY: `out_cf` is a verified live `CFString`.
    let len = unsafe { CFStringGetLength(out_ref) };
    if len <= 0 {
        return None;
    }
    let mut unit: u16 = 0;
    let range = CFRange {
        location: len - 1,
        length: 1,
    };
    // SAFETY: `out_cf` is a verified `CFString` of length >= 1; `unit` holds 1 u16.
    unsafe { CFStringGetCharacters(out_ref, range, &mut unit) };
    Some(unit)
}

/// Read the single character ending immediately before `utf16_end`, returning
/// `(ch, next_end_location)` where `next_end_location` is the UTF-16 offset
/// immediately before `ch`. Never panics on surrogate boundaries (e.g. `😀a`).
fn ax_read_char_before(focused_elem: *mut c_void, utf16_end: isize) -> Option<(char, isize)> {
    if utf16_end <= 0 {
        return None;
    }
    let last_unit = ax_read_single_utf16(focused_elem, utf16_end - 1)?;
    if (0xDC00..=0xDFFF).contains(&last_unit) {
        let prev_unit = ax_read_single_utf16(focused_elem, utf16_end - 2)?;
        let ch = decode_ax_utf16_tail(last_unit, Some(prev_unit))?;
        Some((ch, utf16_end - 2))
    } else {
        let ch = decode_ax_utf16_tail(last_unit, None)?;
        Some((ch, utf16_end - 1))
    }
}

/// Fast 3-state focused-element probe returning `(ProtectionStatus, Option<ObservedFieldSnapshot>)`.
/// Distinguishes `Protected` (`AXSecureTextField`), `VerifiedOrdinary`
/// (`AXSubrole` verified non-secure or explicitly unsupported/absent), and
/// `Unknown` (AX IPC failure/timeout or missing owning PID), capturing both
/// element identity and `AXSelectedTextRange` when available.
fn ax_probe_focused_element_quick(
    timeout_seconds: f32,
) -> (ProtectionStatus, Option<ObservedFieldSnapshot>) {
    // SAFETY: `AXUIElementCreateSystemWide` returns an owned `AXUIElementRef`.
    let system_wide = unsafe { AXUIElementCreateSystemWide() };
    if system_wide.is_null() {
        return (ProtectionStatus::Unknown, None);
    }
    let _sys_guard = CfGuard(system_wide.cast());
    // SAFETY: valid `AXUIElementRef`; bounds AX IPC latency.
    unsafe { AXUIElementSetMessagingTimeout(system_wide, timeout_seconds) };

    let focused_attr = CFString::new("AXFocusedUIElement");
    let mut focused_ref: CFTypeRef = ptr::null();
    // SAFETY: valid system-wide element, valid CFString attribute, valid out pointer.
    let err = unsafe {
        AXUIElementCopyAttributeValue(
            system_wide,
            focused_attr.as_concrete_TypeRef().cast(),
            &mut focused_ref,
        )
    };
    if err != K_AX_ERROR_SUCCESS {
        return (ProtectionStatus::Unknown, None);
    }
    let Some(focused_handle) = try_wrap_ax_element(focused_ref) else {
        return (ProtectionStatus::Unknown, None);
    };
    let focused_elem = focused_handle.0 as *mut c_void;
    // SAFETY: verified `AXUIElementRef`; bounds AX IPC latency.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, timeout_seconds) };
    let owner_pid = ax_element_pid(focused_elem);

    let subrole_attr = CFString::new("AXSubrole");
    let mut subrole_ref: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
    let subrole_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            subrole_attr.as_concrete_TypeRef().cast(),
            &mut subrole_ref,
        )
    };
    let subrole_verified = match subrole_err {
        K_AX_ERROR_SUCCESS => match try_wrap_cf_string(subrole_ref) {
            Some(subrole) if subrole == "AXSecureTextField" => {
                return (ProtectionStatus::Protected, None);
            }
            Some(_) => true,
            None => false,
        },
        K_AX_ERROR_ATTRIBUTE_UNSUPPORTED | K_AX_ERROR_NO_VALUE => true,
        _ => false,
    };

    if subrole_verified {
        if let Some(pid) = owner_pid {
            let range_attr = CFString::new("AXSelectedTextRange");
            let mut range_val: CFTypeRef = ptr::null();
            // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
            let range_err = unsafe {
                AXUIElementCopyAttributeValue(
                    focused_elem,
                    range_attr.as_concrete_TypeRef().cast(),
                    &mut range_val,
                )
            };
            let selection = if range_err == K_AX_ERROR_SUCCESS {
                try_extract_ax_range(range_val)
            } else {
                None
            };
            let observed = selection.map(|sel| ObservedFieldSnapshot {
                owner_pid: pid,
                element: focused_handle,
                selection: sel,
            });
            return (ProtectionStatus::VerifiedOrdinary, observed);
        }
    }
    (ProtectionStatus::Unknown, None)
}

/// Read-only Accessibility snapshot of the focused UI element.
#[derive(Default)]
struct FocusedAxContext {
    element: Option<AxElementHandle>,
    owner_pid: Option<i32>,
    subrole_verified: bool,
    is_secure_field: bool,
    is_multiline_text_area: bool,
    selection: Option<SelectionRange>,
    prev_char: Option<char>,
    prev_prev_char: Option<char>,
}

/// Query the focused element's identity, owning PID, security subrole, role,
/// selection range, and optionally the 1–2 characters immediately before the
/// caret, bounded by a 50 ms AX IPC timeout and strict `CFGetTypeID` guards.
fn ax_focused_context(read_context_chars: bool) -> FocusedAxContext {
    let mut ctx = FocusedAxContext::default();

    // SAFETY: `AXUIElementCreateSystemWide` returns an owned `AXUIElementRef`.
    let system_wide = unsafe { AXUIElementCreateSystemWide() };
    if system_wide.is_null() {
        return ctx;
    }
    let _sys_guard = CfGuard(system_wide.cast());
    // SAFETY: valid `AXUIElementRef`; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(system_wide, 0.05) };

    let focused_attr = CFString::new("AXFocusedUIElement");
    let mut focused_ref: CFTypeRef = ptr::null();
    // SAFETY: valid system-wide element, valid CFString attribute, valid out pointer.
    let err = unsafe {
        AXUIElementCopyAttributeValue(
            system_wide,
            focused_attr.as_concrete_TypeRef().cast(),
            &mut focused_ref,
        )
    };
    if err != K_AX_ERROR_SUCCESS {
        return ctx;
    }
    let Some(focused_handle) = try_wrap_ax_element(focused_ref) else {
        return ctx;
    };
    let focused_elem = focused_handle.0 as *mut c_void;
    // SAFETY: verified `AXUIElementRef`; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, 0.05) };
    ctx.owner_pid = ax_element_pid(focused_elem);
    ctx.element = Some(focused_handle);

    let subrole_attr = CFString::new("AXSubrole");
    let mut subrole_ref: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
    let subrole_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            subrole_attr.as_concrete_TypeRef().cast(),
            &mut subrole_ref,
        )
    };
    match subrole_err {
        K_AX_ERROR_SUCCESS => {
            if let Some(subrole) = try_wrap_cf_string(subrole_ref) {
                if subrole == "AXSecureTextField" {
                    ctx.is_secure_field = true;
                    return ctx;
                }
                ctx.subrole_verified = true;
            }
        }
        K_AX_ERROR_ATTRIBUTE_UNSUPPORTED | K_AX_ERROR_NO_VALUE => {
            ctx.subrole_verified = true;
        }
        _ => {}
    }

    let role_attr = CFString::new("AXRole");
    let mut role_ref: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
    let role_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            role_attr.as_concrete_TypeRef().cast(),
            &mut role_ref,
        )
    };
    if role_err == K_AX_ERROR_SUCCESS {
        if let Some(role) = try_wrap_cf_string(role_ref) {
            ctx.is_multiline_text_area = role == "AXTextArea";
        }
    }

    let range_attr = CFString::new("AXSelectedTextRange");
    let mut range_val: CFTypeRef = ptr::null();
    // SAFETY: verified focused element, valid CFString attribute, valid out pointer.
    let err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            range_attr.as_concrete_TypeRef().cast(),
            &mut range_val,
        )
    };
    if err != K_AX_ERROR_SUCCESS {
        return ctx;
    }
    let Some(sel) = try_extract_ax_range(range_val) else {
        return ctx;
    };
    ctx.selection = Some(sel);

    if read_context_chars
        && ctx.subrole_verified
        && !ctx.is_secure_field
        && sel.length == 0
        && sel.location > 0
    {
        if let Some((prev, next_end)) = ax_read_char_before(focused_elem, sel.location) {
            ctx.prev_char = Some(prev);
            if next_end > 0 {
                if let Some((prev_prev, _)) = ax_read_char_before(focused_elem, next_end) {
                    ctx.prev_prev_char = Some(prev_prev);
                }
            }
        }
    }
    ctx
}

/// Pack `text` into ordered `(byte_offset, slice)` chunks for
/// `CGEventKeyboardSetUnicodeString`, each fitting within `max_utf16_units`
/// UTF-16 code units without ever splitting a UAX #29 extended grapheme
/// cluster or UTF-16 surrogate pair.
///
/// Returns `Err` if any single extended grapheme cluster exceeds
/// `max_utf16_units` so the caller can rescue the full buffer before posting
/// anything.
pub fn chunk_for_cgevent(
    text: &str,
    max_utf16_units: usize,
) -> Result<Vec<(usize, &str)>, String> {
    let limit = max_utf16_units.max(2);
    let mut chunks = Vec::new();
    let mut chunk_start: Option<usize> = None;
    let mut chunk_end: usize = 0;
    let mut chunk_units: usize = 0;

    for (offset, cluster) in UnicodeSegmentation::grapheme_indices(text, true) {
        let units = cluster.encode_utf16().count();
        if units > limit {
            return Err(format!(
                "single grapheme cluster ({units} UTF-16 units) exceeds {limit}-unit event cap"
            ));
        }
        if let Some(start) = chunk_start {
            if chunk_units + units > limit {
                chunks.push((start, &text[start..chunk_end]));
                chunk_start = Some(offset);
                chunk_end = offset + cluster.len();
                chunk_units = units;
                continue;
            }
            chunk_end = offset + cluster.len();
            chunk_units += units;
        } else {
            chunk_start = Some(offset);
            chunk_end = offset + cluster.len();
            chunk_units = units;
        }
    }

    if let Some(start) = chunk_start {
        chunks.push((start, &text[start..chunk_end]));
    }
    Ok(chunks)
}

struct TargetSnapshot<'a, E> {
    pid: Option<i32>,
    element: Option<&'a E>,
    owner_pid: Option<i32>,
    selection: Option<SelectionRange>,
    protection: ProtectionStatus,
}

/// Tracks expected UTF-16 caret progression across multi-chunk posts, handling
/// initial selection replacement and bounded asynchronous reflection while
/// immediately catching mid-burst caret jumps or newly made selections.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CaretExpectation {
    initial: SelectionRange,
    /// Total UTF-16 code units already posted in prior chunks.
    posted_utf16: isize,
    /// Highest post-replacement caret location (`length == 0`) already
    /// observed from the target app, preventing silent backward jumps.
    max_observed_loc: isize,
    /// True once at least one chunk has been reflected as a collapsed caret
    /// (`length == 0`).
    saw_collapsed: bool,
}

impl CaretExpectation {
    fn new(initial: SelectionRange) -> Self {
        Self {
            initial,
            posted_utf16: 0,
            max_observed_loc: initial.location,
            saw_collapsed: initial.length == 0,
        }
    }

    fn record_posted(&mut self, utf16_units: usize) {
        self.posted_utf16 = self.posted_utf16.saturating_add(utf16_units as isize);
    }

    fn expected_end(&self) -> isize {
        self.initial.location.saturating_add(self.posted_utf16)
    }

    /// Returns `Ok(reached_expected_end)` if `current` is consistent with the
    /// posted prefix, or `Err(())` if the user/app unexpectedly moved the caret
    /// or altered the selection.
    fn check_and_advance(&mut self, current: SelectionRange) -> Result<bool, ()> {
        if self.posted_utf16 == 0 {
            return if current == self.initial {
                Ok(true)
            } else {
                Err(())
            };
        }

        // Before the app has processed chunk 0 replacing a non-empty initial
        // selection, the exact initial selection is momentarily valid.
        if !self.saw_collapsed && current == self.initial {
            return Ok(false);
        }

        if current.length != 0 {
            return Err(());
        }
        let max_allowed = self.expected_end();
        if current.location < self.max_observed_loc || current.location > max_allowed {
            return Err(());
        }
        self.saw_collapsed = true;
        self.max_observed_loc = self.max_observed_loc.max(current.location);
        Ok(current.location == max_allowed)
    }
}

fn verify_target_match<E: PartialEq>(
    expected: TargetSnapshot<'_, E>,
    current: TargetSnapshot<'_, E>,
    self_pid: i32,
    caret: Option<&mut CaretExpectation>,
    unsent_text: &str,
) -> Result<bool, DeliveryError> {
    if current.protection == ProtectionStatus::Protected
        || expected.protection == ProtectionStatus::Protected
    {
        log::warn!("ax_paste: protected input active; withholding synthetic keystrokes");
        return Err(DeliveryError::SecureInput {
            unsent: unsent_text.to_string(),
        });
    }

    // Verify original target identity and protection FIRST so an unverified
    // original destination NEVER produces clipboard-eligible `FocusChanged`,
    // even if focus later moved to another app or to Parakeet itself.
    let Some(expected_pid) = expected.pid else {
        log::warn!(
            "ax_paste: original dictation target unavailable; withholding synthetic keystrokes"
        );
        return Err(DeliveryError::UnverifiedTarget {
            unsent: unsent_text.to_string(),
        });
    };
    if expected.protection != ProtectionStatus::VerifiedOrdinary
        || expected.element.is_none()
        || expected.owner_pid != Some(expected_pid)
    {
        log::warn!(
            "ax_paste: original target AX identity/protection unverified for pid {expected_pid}; withholding"
        );
        return Err(DeliveryError::UnverifiedTarget {
            unsent: unsent_text.to_string(),
        });
    }

    let Some(current_pid) = current.pid else {
        log::warn!("ax_paste: foreground application unknown; withholding synthetic keystrokes");
        return Err(DeliveryError::UnverifiedTarget {
            unsent: unsent_text.to_string(),
        });
    };
    if current_pid == self_pid {
        log::warn!("ax_paste: Parakeet itself is frontmost; withholding synthetic keystrokes");
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }
    if current_pid != expected_pid {
        log::warn!(
            "ax_paste: focus moved from pid {expected_pid} to pid {current_pid}; withholding"
        );
        if current.protection == ProtectionStatus::VerifiedOrdinary {
            return Err(DeliveryError::FocusChanged {
                unsent: unsent_text.to_string(),
            });
        }
        return Err(DeliveryError::UnverifiedTarget {
            unsent: unsent_text.to_string(),
        });
    }

    // Require verified AX element identity AND owning-PID consistency on the
    // current snapshot too — missing AX identity never acts as a wildcard.
    if current.protection != ProtectionStatus::VerifiedOrdinary
        || current.element.is_none()
        || current.owner_pid != Some(current_pid)
    {
        log::warn!(
            "ax_paste: current AX element/ownership unverified for pid {current_pid}; withholding"
        );
        return Err(DeliveryError::UnverifiedTarget {
            unsent: unsent_text.to_string(),
        });
    }

    if current.element != expected.element {
        log::warn!("ax_paste: focused AX element changed within pid {current_pid}; withholding");
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }

    match (expected.selection, current.selection, caret) {
        (None, None, _) => {
            log::warn!(
                "ax_paste: AXSelectedTextRange unavailable; withholding unverified insertion"
            );
            Err(DeliveryError::UnverifiedTarget {
                unsent: unsent_text.to_string(),
            })
        }
        (Some(_), None, _) | (None, Some(_), _) => {
            log::warn!(
                "ax_paste: selection availability changed from {:?} to {:?}; withholding",
                expected.selection,
                current.selection
            );
            Err(DeliveryError::FocusChanged {
                unsent: unsent_text.to_string(),
            })
        }
        (Some(_), Some(cur_sel), Some(tracker)) => match tracker.check_and_advance(cur_sel) {
            Ok(caught_up) => Ok(caught_up),
            Err(()) => {
                log::warn!(
                    "ax_paste: focused selection moved unexpectedly to {cur_sel:?} (expected {}..={}, initial {:?}); withholding",
                    tracker.max_observed_loc,
                    tracker.expected_end(),
                    tracker.initial
                );
                Err(DeliveryError::FocusChanged {
                    unsent: unsent_text.to_string(),
                })
            }
        },
        (Some(exp_sel), Some(cur_sel), None) => {
            if cur_sel == exp_sel {
                Ok(true)
            } else {
                log::warn!(
                    "ax_paste: focused selection moved from {exp_sel:?} to {cur_sel:?}; withholding"
                );
                Err(DeliveryError::FocusChanged {
                    unsent: unsent_text.to_string(),
                })
            }
        }
    }
}

fn verify_target_precondition(
    expected_target: Option<&FocusTarget>,
    read_context_chars: bool,
    caret: Option<&mut CaretExpectation>,
    unsent_text: &str,
) -> Result<(Option<String>, FocusedAxContext, bool), DeliveryError> {
    // Protected status ALWAYS takes precedence over every clipboard-eligible
    // error (including FocusChanged) so text is never copied when a password
    // field or Secure Keyboard Entry becomes active.
    if is_secure_event_input_enabled() {
        log::warn!("ax_paste: Secure Keyboard Entry active; withholding insertion");
        return Err(DeliveryError::SecureInput {
            unsent: unsent_text.to_string(),
        });
    }

    let ax_ctx = ax_focused_context(read_context_chars);
    if ax_ctx.is_secure_field {
        log::warn!("ax_paste: focused element is AXSecureTextField; withholding insertion");
        return Err(DeliveryError::SecureInput {
            unsent: unsent_text.to_string(),
        });
    }

    let current = frontmost_app();
    let current_pid = current.as_ref().map(|(pid, _)| *pid);
    let current_bundle = current.and_then(|(_, bundle)| bundle);
    let current_protection = match (
        current_pid,
        ax_ctx.subrole_verified,
        ax_ctx.element.is_some(),
        ax_ctx.owner_pid,
    ) {
        (Some(pid), true, true, Some(owner)) if owner == pid => ProtectionStatus::VerifiedOrdinary,
        _ => ProtectionStatus::Unknown,
    };
    let self_pid = std::process::id() as i32;

    let caught_up = verify_target_match(
        TargetSnapshot {
            pid: expected_target.map(|t| t.pid),
            element: expected_target.and_then(|t| t.ax_element.as_ref()),
            owner_pid: expected_target.and_then(|t| t.ax_owner_pid),
            selection: expected_target.and_then(|t| t.selection),
            protection: expected_target.map_or(ProtectionStatus::Unknown, |t| t.protection),
        },
        TargetSnapshot {
            pid: current_pid,
            element: ax_ctx.element.as_ref(),
            owner_pid: ax_ctx.owner_pid,
            selection: ax_ctx.selection,
            protection: current_protection,
        },
        self_pid,
        caret,
        unsent_text,
    )?;

    if !has_post_event_access() {
        log::warn!("ax_paste: CGPreflightPostEventAccess returned false; withholding insertion");
        return Err(DeliveryError::AccessibilityDenied {
            unsent: unsent_text.to_string(),
        });
    }

    Ok((current_bundle, ax_ctx, caught_up))
}

fn check_controls_for_target(
    unsent_text: &str,
    current_bundle: Option<&str>,
    is_multiline_text_area: bool,
) -> Result<(), DeliveryError> {
    match classify_control_chars(unsent_text) {
        ControlCharClass::None => Ok(()),
        ControlCharClass::UnsafeControl => {
            log::warn!(
                "ax_paste: unsafe control character in text targeted at {current_bundle:?}; withholding synthetic keystrokes"
            );
            Err(DeliveryError::ControlCharsRequirePaste {
                unsent: unsent_text.to_string(),
            })
        }
        ControlCharClass::NewlinesOnly => {
            let safe_multiline =
                current_bundle.is_some_and(is_safe_multiline_editor) && is_multiline_text_area;
            if !safe_multiline {
                log::warn!(
                    "ax_paste: newline control chars targeted at {current_bundle:?} (multiline_area={is_multiline_text_area}); routing to manual paste"
                );
                return Err(DeliveryError::ControlCharsRequirePaste {
                    unsent: unsent_text.to_string(),
                });
            }
            Ok(())
        }
    }
}

/// Insert `text` at the focused element's caret, verifying protection status,
/// target focus/element/owning-PID/role/caret progression, Accessibility
/// access, control-character safety, and UAX #29 grapheme chunking before and
/// during posting.
pub fn insert_text_with_target(
    text: &str,
    expected_target: Option<&FocusTarget>,
) -> std::result::Result<(), DeliveryError> {
    if text.is_empty() {
        return Ok(());
    }

    let mut caret_tracker = expected_target
        .and_then(|t| t.selection)
        .map(CaretExpectation::new);

    let (current_bundle, ax_ctx, _) =
        verify_target_precondition(expected_target, true, caret_tracker.as_mut(), text)?;

    // Preflight ALL control characters before building or posting any chunk.
    check_controls_for_target(text, current_bundle.as_deref(), ax_ctx.is_multiline_text_area)?;

    let selection_non_empty = ax_ctx.selection.is_some_and(|s| s.length > 0);
    let added_leading_space = needs_leading_space(
        ax_ctx.prev_prev_char,
        ax_ctx.prev_char,
        selection_non_empty,
        text,
    );
    let deliver_text: Cow<'_, str> = if added_leading_space {
        Cow::Owned(format!(" {text}"))
    } else {
        Cow::Borrowed(text)
    };

    let preview = text_preview(&deliver_text);
    let chunks = chunk_for_cgevent(&deliver_text, MAX_EVENT_UTF16_UNITS).map_err(|message| {
        DeliveryError::EventCreationFailed {
            message,
            unsent: text.to_string(),
        }
    })?;
    if expected_target.and_then(|t| t.selection).is_none() {
        return Err(DeliveryError::UnverifiedTarget {
            unsent: text.to_string(),
        });
    }

    // Private event source isolates synthetic insertion from physical held
    // modifiers (e.g. a lingering Command/Shift from the Hold hotkey release).
    let source = CGEventSource::new(CGEventSourceStateID::Private).map_err(|()| {
        DeliveryError::EventCreationFailed {
            message: "CGEventSource::new failed".into(),
            unsent: text.to_string(),
        }
    })?;

    // Construct EVERY (keydown, keyup, orig_byte_offset, utf16_units) tuple
    // before posting ANY event so creation errors remain atomic.
    let mut pairs: Vec<(CGEvent, CGEvent, usize, usize)> = Vec::with_capacity(chunks.len());
    for (byte_offset, chunk) in &chunks {
        let keydown = CGEvent::new_keyboard_event(source.clone(), 0, true).map_err(|()| {
            DeliveryError::EventCreationFailed {
                message: "CGEventCreateKeyboardEvent keydown failed".into(),
                unsent: text.to_string(),
            }
        })?;
        let keyup = CGEvent::new_keyboard_event(source.clone(), 0, false).map_err(|()| {
            DeliveryError::EventCreationFailed {
                message: "CGEventCreateKeyboardEvent keyup failed".into(),
                unsent: text.to_string(),
            }
        })?;
        keydown.set_flags(CGEventFlags::CGEventFlagNull);
        keyup.set_flags(CGEventFlags::CGEventFlagNull);
        keydown.set_string(chunk);
        keyup.set_string("");
        let orig_offset = if added_leading_space {
            byte_offset.saturating_sub(1)
        } else {
            *byte_offset
        };
        let utf16_units = chunk.encode_utf16().count();
        pairs.push((keydown, keyup, orig_offset, utf16_units));
    }

    let chunk_count = pairs.len();
    for (idx, (keydown, keyup, orig_offset, utf16_units)) in pairs.into_iter().enumerate() {
        // Re-verify protection, foreground PID/element/owning-PID, role
        // multiline eligibility, expected UTF-16 caret progression, and post
        // access right before EVERY chunk so any drift mid-burst halts
        // immediately and keeps only the exact unposted UTF-8 suffix.
        let unsent_slice = &text[orig_offset..];
        let sync_deadline = Instant::now() + MAX_CARET_SYNC_WAIT;
        loop {
            let (bundle_now, ctx_now, caught_up) = verify_target_precondition(
                expected_target,
                false,
                caret_tracker.as_mut(),
                unsent_slice,
            )?;
            check_controls_for_target(
                unsent_slice,
                bundle_now.as_deref(),
                ctx_now.is_multiline_text_area,
            )?;
            if caught_up || idx == 0 {
                break;
            }
            if Instant::now() >= sync_deadline {
                log::warn!(
                    "ax_paste: caret did not advance to expected UTF-16 position within {MAX_CARET_SYNC_WAIT:?}; withholding suffix"
                );
                return Err(DeliveryError::FocusChanged {
                    unsent: unsent_slice.to_string(),
                });
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        keydown.post(CGEventTapLocation::AnnotatedSession);
        keyup.post(CGEventTapLocation::AnnotatedSession);
        if let Some(tracker) = caret_tracker.as_mut() {
            tracker.record_posted(utf16_units);
        }
        if idx + 1 < chunk_count {
            std::thread::sleep(MULTI_CHUNK_PACING);
        }
    }

    log::info!(
        "ax_paste: keystroke posted ({} chars in {chunk_count} chunk(s): {preview}) → AnnotatedSession",
        deliver_text.len()
    );
    Ok(())
}

/// Short, log-safe preview of `text` — first ~32 chars, no
/// newlines, control chars escaped. Used for telemetry only.
fn text_preview(text: &str) -> String {
    const MAX: usize = 32;
    let mut out = String::with_capacity(MAX + 4);
    out.push('"');
    for (count, ch) in text.chars().enumerate() {
        if count >= MAX {
            out.push('…');
            break;
        }
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push('?'),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_foundation::number::CFNumber;

    fn chunk_slices(text: &str, max_units: usize) -> Vec<&str> {
        chunk_for_cgevent(text, max_units)
            .unwrap()
            .into_iter()
            .map(|(_, s)| s)
            .collect()
    }

    #[test]
    fn chunking_respects_utf16_limit_and_preserves_surrogate_pairs() {
        let emojis = "😀".repeat(11);
        let chunks = chunk_slices(&emojis, 20);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].encode_utf16().count(), 20);
        assert_eq!(chunks[1].encode_utf16().count(), 2);
        assert_eq!(chunks.concat(), emojis);

        let mixed = format!("{}🚀tail", "a".repeat(19));
        let chunks = chunk_slices(&mixed, 20);
        assert_eq!(chunks, vec!["a".repeat(19).as_str(), "🚀tail"]);
        for c in &chunks {
            assert!(c.encode_utf16().count() <= 20);
        }
    }

    #[test]
    fn chunking_handles_65537_utf16_units_without_wrap_or_corruption() {
        let huge = format!("😀{}", "x".repeat(65_535));
        let chunks = chunk_slices(&huge, MAX_EVENT_UTF16_UNITS);
        assert!(chunks.len() > 3_000);
        assert!(chunks
            .iter()
            .all(|c| !c.is_empty() && c.encode_utf16().count() <= MAX_EVENT_UTF16_UNITS));
        assert_eq!(chunks.concat(), huge);
    }

    #[test]
    fn chunking_preserves_uax29_extended_graphemes_matching_swift_character() {
        // Devanagari conjunct `क्ष`, ZWNJ `b\u{200C}`, repeated `a\u{200D}` (11 separate clusters),
        // Arabic fatha, Devanagari aa matra, US flag, ZWJ family emoji, Hangul Jamo, CRLF.
        assert_eq!(
            chunk_slices(&format!("{}क्ष", "x".repeat(18)), 20),
            vec!["x".repeat(18).as_str(), "क्ष"]
        );
        assert_eq!(
            chunk_slices(&format!("{}b\u{200C}", "x".repeat(19)), 20),
            vec!["x".repeat(19).as_str(), "b\u{200C}"]
        );
        let eleven_zwj = "a\u{200D}".repeat(11);
        let zwj_chunks = chunk_slices(&eleven_zwj, 20);
        assert_eq!(zwj_chunks.len(), 2);
        assert_eq!(zwj_chunks[0], "a\u{200D}".repeat(10));
        assert_eq!(zwj_chunks[1], "a\u{200D}");

        assert_eq!(
            chunk_slices(&format!("{}ب\u{064E}", "x".repeat(19)), 20),
            vec!["x".repeat(19).as_str(), "ب\u{064E}"]
        );
        assert_eq!(
            chunk_slices(&format!("{}क\u{093E}", "x".repeat(19)), 20),
            vec!["x".repeat(19).as_str(), "क\u{093E}"]
        );
        assert_eq!(
            chunk_slices(&format!("{}🇺🇸", "x".repeat(18)), 20),
            vec!["x".repeat(18).as_str(), "🇺🇸"]
        );
        assert_eq!(
            chunk_slices(&format!("{}e\u{0301}", "x".repeat(19)), 20),
            vec!["x".repeat(19).as_str(), "e\u{0301}"]
        );
        assert_eq!(
            chunk_slices(&format!("{}\r\n", "x".repeat(19)), 20),
            vec!["x".repeat(19).as_str(), "\r\n"]
        );
        assert_eq!(
            chunk_slices(&format!("{}\u{1100}\u{1161}\u{11A8}", "x".repeat(18)), 20),
            vec!["x".repeat(18).as_str(), "\u{1100}\u{1161}\u{11A8}"]
        );
        // Single cluster exceeding cap returns Err instead of splitting inside the cluster.
        let oversized = format!("e{}", "\u{0301}".repeat(25));
        assert!(chunk_for_cgevent(&oversized, 20).is_err());
    }

    #[test]
    fn control_char_classifier_rejects_backspace_delete_backtab_and_tab() {
        assert_eq!(classify_control_chars("hello world"), ControlCharClass::None);
        assert_eq!(
            classify_control_chars("line 1\nline 2\r\n"),
            ControlCharClass::NewlinesOnly
        );
        for bad in ["abc\u{0008}", "abc\u{007F}", "abc\u{0019}", "a\tb", "a\x1bb"] {
            assert_eq!(
                classify_control_chars(bad),
                ControlCharClass::UnsafeControl,
                "must reject editing control in {bad:?}"
            );
            assert!(matches!(
                check_controls_for_target(bad, Some("com.apple.TextEdit"), true),
                Err(DeliveryError::ControlCharsRequirePaste { .. })
            ));
        }
        // Newlines allowed ONLY in allowlisted bundle + AXTextArea; rejected when role changes.
        assert!(check_controls_for_target("a\nb", Some("com.apple.TextEdit"), true).is_ok());
        assert!(check_controls_for_target("a\nb", Some("com.apple.TextEdit"), false).is_err());
        assert!(check_controls_for_target("a\nb", Some("com.superlogical.rex"), true).is_err());
    }

    #[test]
    fn cf_type_guards_reject_wrong_dynamic_cf_types_safely() {
        let num = CFNumber::from(42_i32);
        // Retain once to simulate an owned Copy result passed to each guard.
        let num_ref = num.as_concrete_TypeRef().cast::<c_void>();
        // SAFETY: `num` is live; `CFRetain` transfers one ownership to the guard.
        assert!(try_wrap_cf_string(unsafe { CFRetain(num_ref) }).is_none());
        // SAFETY: same live CFNumber retained for the range guard.
        assert!(try_extract_ax_range(unsafe { CFRetain(num_ref) }).is_none());
        // SAFETY: same live CFNumber retained for the AXUIElement guard.
        assert!(try_wrap_ax_element(unsafe { CFRetain(num_ref) }).is_none());

        let s = CFString::new("not-an-ax-value");
        let s_ref = s.as_concrete_TypeRef().cast::<c_void>();
        // SAFETY: `s` is live; `CFRetain` transfers one ownership to each guard.
        assert!(try_extract_ax_range(unsafe { CFRetain(s_ref) }).is_none());
        // SAFETY: same live CFString retained for the AXUIElement guard.
        assert!(try_wrap_ax_element(unsafe { CFRetain(s_ref) }).is_none());
        // SAFETY: same live CFString retained for the CFString guard (succeeds).
        let wrapped = try_wrap_cf_string(unsafe { CFRetain(s_ref) }).expect("valid CFString");
        assert_eq!(wrapped.to_string(), "not-an-ax-value");
    }

    #[test]
    fn utf16_tail_decoder_handles_surrogates_and_ascii_after_emoji_without_panic() {
        assert_eq!(decode_ax_utf16_tail(0x0061, None), Some('a'));
        assert_eq!(decode_ax_utf16_tail(0xDE00, Some(0xD83D)), Some('😀'));
        assert_eq!(decode_ax_utf16_tail(0xDE00, None), None);
        assert_eq!(decode_ax_utf16_tail(0xDE00, Some(0x0061)), None);
        assert_eq!(decode_ax_utf16_tail(0xD83D, None), None);
    }

    #[test]
    fn leading_space_skips_selections_numeric_runs_identifiers_and_separates_sentences() {
        assert!(needs_leading_space(Some('t'), Some('.'), false, "Second."));
        assert!(needs_leading_space(Some('3'), Some('.'), false, "Next"));
        assert!(needs_leading_space(Some('l'), Some('o'), false, "world"));
        assert!(needs_leading_space(None, Some(')'), false, "next"));
        assert!(needs_leading_space(None, Some('!'), false, "(note)"));

        // Non-empty replacement selection must not insert space.
        assert!(!needs_leading_space(Some('o'), Some('o'), true, "baz"));
        // Numeric runs, code tokens, numeric commas, decimals, and dotted
        // identifiers/extensions stay intact.
        assert!(!needs_leading_space(None, Some('3'), false, "5"));
        assert!(!needs_leading_space(Some('A'), Some('B'), false, "12"));
        assert!(!needs_leading_space(Some('A'), Some('B'), false, "CD"));
        assert!(!needs_leading_space(Some('1'), Some('2'), false, "AB"));
        assert!(!needs_leading_space(Some('3'), Some(','), false, "5"));
        assert!(!needs_leading_space(Some('3'), Some('.'), false, "5"));
        assert!(!needs_leading_space(None, Some('.'), false, "5"));
        assert!(!needs_leading_space(Some('t'), Some('.'), false, "rs"));
        assert!(!needs_leading_space(Some('t'), Some('.'), false, "RS"));
        assert!(!needs_leading_space(Some('3'), Some('.'), false, "five"));
        assert!(needs_leading_space(Some('d'), Some('.'), false, "I went"));

        // Finding S regressions: ordinary prose after uppercase acronyms, digits,
        // or acronym-terminated sentences MUST remain separated.
        assert!(needs_leading_space(Some('S'), Some('A'), false, "launched"));
        assert!(needs_leading_space(None, Some('5'), false, "boxes"));
        assert!(needs_leading_space(Some('K'), Some('.'), false, "NASA is ready."));
        assert!(needs_leading_space(Some('K'), Some('.'), false, "NASA"));
        assert!(needs_leading_space(Some('d'), Some('.'), false, "NASA is ready."));
        assert!(needs_leading_space(Some('A'), Some('B'), false, "CD ef"));
        assert!(needs_leading_space(Some('S'), Some('A'), false, "2 missions"));
        // Astra reverify2 S: compound/camelCase/digit-alnum identifiers stay joined.
        assert!(!needs_leading_space(Some('e'), Some('.'), false, "tar.gz"));
        assert!(!needs_leading_space(Some('i'), Some('.'), false, "getUser"));
        assert!(!needs_leading_space(Some('T'), Some('.'), false, "RS"));
        assert!(!needs_leading_space(Some('2'), Some('.'), false, "PDF"));
        assert!(!needs_leading_space(Some('g'), Some('.'), false, "v2.beta"));
        assert!(!needs_leading_space(Some('e'), Some('.'), false, "rs."));
        assert!(!needs_leading_space(Some('a'), Some('.'), false, "items[0]"));
        assert!(!needs_leading_space(Some('2'), Some('.'), false, "RC1"));
        assert!(!needs_leading_space(Some('D'), Some('7'), false, "b12"));

        // Do not add space after whitespace, opening delimiters, quotes, or unknown context.
        assert!(!needs_leading_space(None, None, false, "Hello"));
        assert!(!needs_leading_space(None, Some(' '), false, "Hello"));
        assert!(!needs_leading_space(None, Some('\n'), false, "Hello"));
        assert!(!needs_leading_space(None, Some('('), false, "Hello"));
        assert!(!needs_leading_space(None, Some('"'), false, "Hello"));
        assert!(!needs_leading_space(None, Some(':'), false, "value"));
        assert!(!needs_leading_space(None, Some('/'), false, "path"));
        assert!(!needs_leading_space(None, Some('a'), false, ", right?"));
    }

    #[test]
    fn multiline_editor_allowlist_excludes_terminals_including_rex() {
        assert!(is_safe_multiline_editor("com.apple.Notes"));
        assert!(is_safe_multiline_editor("com.apple.TextEdit"));
        assert!(!is_safe_multiline_editor("com.superlogical.rex"));
        assert!(!is_safe_multiline_editor("com.mitchellh.ghostty"));
        assert!(!is_safe_multiline_editor("com.apple.Terminal"));
        assert!(!is_safe_multiline_editor("com.tinyspeck.slackmacgap"));
        assert!(!is_safe_multiline_editor("com.unknown.app"));
    }

    #[test]
    fn protected_and_unverified_errors_withhold_auto_clipboard_but_keep_private_suffix() {
        let sec = DeliveryError::SecureInput {
            unsent: "残りの文".into(),
        };
        assert_eq!(sec.unsent_for_clipboard(), None);
        assert_eq!(sec.private_rescue_suffix(), Some("残りの文"));

        let unv = DeliveryError::UnverifiedTarget {
            unsent: "private".into(),
        };
        assert_eq!(unv.unsent_for_clipboard(), None);
        assert_eq!(unv.private_rescue_suffix(), Some("private"));

        let focus = DeliveryError::FocusChanged {
            unsent: "remaining suffix".into(),
        };
        assert_eq!(focus.unsent_for_clipboard(), Some("remaining suffix"));
        assert_eq!(focus.private_rescue_suffix(), Some("remaining suffix"));
    }

    #[test]
    fn target_match_requires_verified_ax_identity_owning_pid_and_caret_progression() {
        let sel_a = SelectionRange {
            location: 10,
            length: 0,
        };
        let sel_b = SelectionRange {
            location: 400,
            length: 7,
        };
        let snap = |pid, element: Option<&'static u32>, owner_pid, selection, protection| {
            TargetSnapshot {
                pid,
                element,
                owner_pid,
                selection,
                protection,
            }
        };

        // Verified exact match passes chunk 0.
        let mut tracker = CaretExpectation::new(sel_a);
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                Some(&mut tracker),
                "hello",
            ),
            Ok(true)
        );

        // After posting 20 UTF-16 units, advancing to (30, 0) passes; jumping to (400, 7) fails!
        tracker.record_posted(20);
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(SelectionRange {
                        location: 30,
                        length: 0,
                    }),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                Some(&mut tracker),
                "suffix",
            ),
            Ok(true)
        );
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_b),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                Some(&mut tracker),
                "suffix",
            ),
            Err(DeliveryError::FocusChanged {
                unsent: "suffix".into(),
            })
        );

        // Missing original AX identity MUST fail closed as UnverifiedTarget even
        // if focus moved to another verified ordinary app or Parakeet itself.
        assert_eq!(
            verify_target_match(
                snap(Some(100), None, None, None, ProtectionStatus::Unknown),
                snap(
                    Some(200),
                    Some(&2_u32),
                    Some(200),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                None,
                "private",
            ),
            Err(DeliveryError::UnverifiedTarget {
                unsent: "private".into(),
            })
        );

        // Missing AX selection range fails closed as UnverifiedTarget.
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    None,
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    None,
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                None,
                "single-chunk",
            ),
            Err(DeliveryError::UnverifiedTarget {
                unsent: "single-chunk".into(),
            })
        );

        // Owning PID mismatch fails closed as UnverifiedTarget.
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(200),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                999,
                None,
                "private",
            ),
            Err(DeliveryError::UnverifiedTarget {
                unsent: "private".into(),
            })
        );

        // Protected current field takes precedence over PID mismatch and carries exact suffix.
        assert_eq!(
            verify_target_match(
                snap(
                    Some(100),
                    Some(&1_u32),
                    Some(100),
                    Some(sel_a),
                    ProtectionStatus::VerifiedOrdinary,
                ),
                snap(Some(200), None, None, None, ProtectionStatus::Protected),
                999,
                None,
                "残りの文",
            ),
            Err(DeliveryError::SecureInput {
                unsent: "残りの文".into(),
            })
        );
    }

    #[test]
    fn caret_expectation_handles_initial_selection_replacement_and_blocks_backward_jump() {
        let orig = SelectionRange {
            location: 10,
            length: 5,
        };
        let mut tracker = CaretExpectation::new(orig);
        assert_eq!(tracker.check_and_advance(orig), Ok(true));
        tracker.record_posted(20);
        // App has not yet processed chunk 0 -> momentarily still at orig (not caught up).
        assert_eq!(tracker.check_and_advance(orig), Ok(false));
        // App replaced the 5-unit selection with 20 units -> caret at (30, 0).
        assert_eq!(
            tracker.check_and_advance(SelectionRange {
                location: 30,
                length: 0,
            }),
            Ok(true)
        );
        tracker.record_posted(10);
        // Moving backwards to 25 after observing 30 is rejected.
        assert_eq!(
            tracker.check_and_advance(SelectionRange {
                location: 25,
                length: 0,
            }),
            Err(())
        );
    }

    #[test]
    fn pinned_field_verification_rejects_missing_expected_identity_and_selection_drift() {
        let sel_a = SelectionRange {
            location: 10,
            length: 0,
        };
        let sel_b = SelectionRange {
            location: 25,
            length: 0,
        };
        // Exact pre-release match succeeds.
        assert!(matches_expected_field(
            100,
            Some(100),
            true,
            Some(&1_u32),
            Some(100),
            Some(sel_a),
            Some((100, &1_u32, sel_a)),
            true,
        ));
        // Missing expected pre-release identity MUST NOT match any later field when required (Finding F).
        assert!(!matches_expected_field(
            100,
            Some(100),
            true,
            Some(&1_u32),
            Some(100),
            Some(sel_a),
            None,
            true,
        ));
        // Field switch within same PID is rejected.
        assert!(!matches_expected_field(
            100,
            Some(100),
            true,
            Some(&2_u32),
            Some(100),
            Some(sel_a),
            Some((100, &1_u32, sel_a)),
            true,
        ));
        // Caret/selection drift between pre-release observation and enrichment is rejected.
        assert!(!matches_expected_field(
            100,
            Some(100),
            true,
            Some(&1_u32),
            Some(100),
            Some(sel_b),
            Some((100, &1_u32, sel_a)),
            true,
        ));
        // Missing selection snapshot is rejected.
        assert!(!matches_expected_field(
            100,
            Some(100),
            true,
            Some(&1_u32),
            Some(100),
            None,
            Some((100, &1_u32, sel_a)),
            true,
        ));
    }

    #[test]
    fn secure_query_off_main_never_deadlocks_when_main_loop_is_not_pumping() {
        // Simulate main-loop-running without an active AppKit runloop:
        // off-main query MUST return within ~SECURE_QUERY_TIMEOUT (fail closed)
        // rather than deadlocking forever like `DispatchQueue::main().exec_sync`.
        let prev_running = MAIN_LOOP_RUNNING.swap(true, Ordering::AcqRel);
        let started = Instant::now();
        let val = std::thread::spawn(is_secure_event_input_enabled)
            .join()
            .unwrap();
        let elapsed = started.elapsed();
        MAIN_LOOP_RUNNING.store(prev_running, Ordering::Release);
        assert!(val, "stalled main queue must fail closed as protected");
        assert!(
            elapsed < Duration::from_secs(1),
            "bounded secure query took too long: {elapsed:?}"
        );
    }

    #[test]
    fn current_protection_status_requires_focus_stability_across_ax_query() {
        use std::cell::{Cell, RefCell};

        // Stable ordinary element across AXFocusedUIElement -> frontmost_app() ->
        // single atomic (AXFocused, AXSubrole) confirmation -> VerifiedOrdinary.
        let mut focus_calls = 0usize;
        let mut front_calls = 0usize;
        let mut multi_calls = 0usize;
        let mut subrole_calls = 0usize;
        let order: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        assert_eq!(
            current_protection_status_with(
                None,
                || false,
                || {
                    front_calls += 1;
                    order.borrow_mut().push("front");
                    Some(100)
                },
                || {
                    focus_calls += 1;
                    order.borrow_mut().push("focus");
                    Some((Some(100), "field-A"))
                },
                |_| {
                    multi_calls += 1;
                    order.borrow_mut().push("multi");
                    (AxFocusedCheck::Focused, AxSubroleCheck::Ordinary)
                },
                |_| {
                    subrole_calls += 1;
                    AxSubroleCheck::Ordinary
                },
            ),
            ProtectionStatus::VerifiedOrdinary
        );
        assert_eq!(focus_calls, 1);
        assert_eq!(front_calls, 1);
        assert_eq!(multi_calls, 1);
        assert_eq!(subrole_calls, 0);
        assert_eq!(*order.borrow(), vec!["focus", "front", "multi"]);

        // Same-app field move during frontmost_app(): elem1 ("field-A") loses
        // AXFocused before atomic (AXFocused, AXSubrole) -> Unknown.
        let moved_during_front = Cell::new(false);
        assert_eq!(
            current_protection_status_with(
                None,
                || false,
                || {
                    moved_during_front.set(true);
                    Some(100)
                },
                || {
                    if moved_during_front.get() {
                        Some((Some(100), "field-B"))
                    } else {
                        Some((Some(100), "field-A"))
                    }
                },
                |elem| {
                    if moved_during_front.get() && *elem == "field-A" {
                        (AxFocusedCheck::NotFocused, AxSubroleCheck::Ordinary)
                    } else {
                        (AxFocusedCheck::Focused, AxSubroleCheck::Ordinary)
                    }
                },
                |_| AxSubroleCheck::Ordinary,
            ),
            ProtectionStatus::Unknown
        );

        // Focus moves to a protected field during AXFocusedUIElement/frontmost_app():
        // atomic (AXFocused, AXSubrole) sees NotFocused, reject branch classifies Protected.
        let mut focus_calls2 = 0usize;
        assert_eq!(
            current_protection_status_with(
                None,
                || false,
                || Some(100),
                || {
                    focus_calls2 += 1;
                    if focus_calls2 == 1 {
                        Some((Some(100), "field-A"))
                    } else {
                        Some((Some(100), "password-B"))
                    }
                },
                |_| (AxFocusedCheck::NotFocused, AxSubroleCheck::Ordinary),
                |elem| {
                    if *elem == "password-B" {
                        AxSubroleCheck::Secure
                    } else {
                        AxSubroleCheck::Ordinary
                    }
                },
            ),
            ProtectionStatus::Protected
        );

        // Same element transitions to Secure or Unknown in place -> caught by
        // atomic (AXFocused, AXSubrole) without ever returning VerifiedOrdinary.
        assert_eq!(
            current_protection_status_with(
                None,
                || false,
                || Some(100),
                || Some((Some(100), "field-A")),
                |_| (AxFocusedCheck::Focused, AxSubroleCheck::Secure),
                |_| AxSubroleCheck::Secure,
            ),
            ProtectionStatus::Protected
        );
        assert_eq!(
            current_protection_status_with(
                None,
                || false,
                || Some(100),
                || Some((Some(100), "field-A")),
                |_| (AxFocusedCheck::Focused, AxSubroleCheck::Unknown),
                |_| AxSubroleCheck::Unknown,
            ),
            ProtectionStatus::Unknown
        );

        // Expected-target mismatch even BEFORE the first AX snapshot -> Unknown.
        assert_eq!(
            current_protection_status_with(
                Some((100, Some(&"field-A"))),
                || false,
                || Some(100),
                || Some((Some(100), "field-B")),
                |_| (AxFocusedCheck::Focused, AxSubroleCheck::Ordinary),
                |_| AxSubroleCheck::Ordinary,
            ),
            ProtectionStatus::Unknown
        );
    }
}
