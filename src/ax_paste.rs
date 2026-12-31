//! Direct text insertion into the focused app via synthetic Unicode keystrokes
//! (`CGEventCreateKeyboardEvent` + `CGEventKeyboardSetUnicodeString`).
//!
//! Uses a private `CGEventSourceStateID::Private` with explicitly cleared
//! modifier flags (`CGEventFlagNull`) so held physical modifiers (such as a
//! release edge from `⌘⇧Space` or an active Caps Lock state) never turn
//! inserted text into shortcuts. Strings are split into <=20 UTF-16 code-unit
//! chunks preserving extended grapheme clusters (combining marks, regional-
//! indicator flags, ZWJ sequences, CRLF). Preflight and per-chunk checks guard
//! against Secure Keyboard Entry, `AXSecureTextField`, revoked post-event
//! access, focus/field/selection changes, and unsafe control characters
//! (`\t`, `\n`, `\r`) outside positively verified multiline editors.

use std::borrow::Cow;
use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use core_foundation::base::{CFEqual, CFRetain, CFRelease, CFTypeRef, TCFType};
use core_foundation::string::CFString;
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use dispatch2::DispatchQueue;
use objc2::msg_send;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::AnyObject;
use objc2_app_kit::NSWorkspace;
use objc2_foundation::{MainThreadMarker, NSString};
use unicode_normalization::char::is_combining_mark;

/// Conservative per-event UTF-16 code-unit ceiling for
/// `CGEventKeyboardSetUnicodeString`. Receiver frameworks (AppKit, Chromium,
/// Carbon) impose receiver-dependent limits and Quartz wraps at 65,536 units;
/// 20 UTF-16 units stays safely inside every known macOS text pipeline.
pub const MAX_EVENT_UTF16_UNITS: usize = 20;

/// Small inter-chunk pacing delay when an utterance spans multiple events,
/// preventing receiver event queues from dropping or reordering rapid bursts.
const MULTI_CHUNK_PACING: Duration = Duration::from_micros(500);

/// Set to `true` once `NSApplication` has launched and is pumping the main
/// queue so background workers can safely bounce Carbon HIToolbox queries
/// (`IsSecureEventInputEnabled`) onto the main queue without deadlocking
/// headless unit tests that have no main run loop.
static MAIN_LOOP_RUNNING: AtomicBool = AtomicBool::new(false);

pub fn mark_main_loop_running() {
    MAIN_LOOP_RUNNING.store(true, Ordering::Release);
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

/// Accessibility selection range (`location`, `length`) in UTF-16 code units.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectionRange {
    pub location: isize,
    pub length: isize,
}

/// Captured foreground application + focused AX element/selection snapshot used
/// to confirm focus has not moved to a different app, field, or selection
/// between speech end and delivery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FocusTarget {
    pub pid: i32,
    pub bundle_id: Option<String>,
    pub ax_element: Option<AxElementHandle>,
    pub selection: Option<SelectionRange>,
}

/// Typed delivery failure carrying the exact unsent suffix (when clipboard
/// rescue is allowed) so the app never rescues protected text or duplicates an
/// already-typed prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeliveryError {
    /// macOS Secure Keyboard Entry or an `AXSecureTextField` is active:
    /// withhold both synthetic typing and automatic clipboard writes.
    SecureInput,
    /// Post-event Accessibility access is missing or was revoked mid-session.
    AccessibilityDenied { unsent: String },
    /// Foreground app, focused element, or selection changed (or could not be
    /// verified) before or during delivery.
    FocusChanged { unsent: String },
    /// Text contains Tab or line breaks targeting an app/field not positively
    /// confirmed to accept them literally without submitting or moving focus.
    ControlCharsRequirePaste { unsent: String },
    /// A single extended grapheme cluster exceeded the per-event UTF-16 cap
    /// or Quartz event construction failed before posting.
    EventCreationFailed { message: String, unsent: String },
}

impl DeliveryError {
    /// Exact unsent text eligible for clipboard rescue, or `None` when rescue
    /// must be withheld (`SecureInput`).
    pub fn unsent_for_clipboard(&self) -> Option<&str> {
        match self {
            Self::SecureInput => None,
            Self::AccessibilityDenied { unsent }
            | Self::FocusChanged { unsent }
            | Self::ControlCharsRequirePaste { unsent }
            | Self::EventCreationFailed { unsent, .. } => Some(unsent.as_str()),
        }
    }

    /// Short status-bar notice describing why automatic delivery stopped.
    pub fn user_notice(&self) -> &'static str {
        match self {
            Self::SecureInput => "Secure input active — paste withheld",
            Self::AccessibilityDenied { .. } => {
                "Accessibility blocked — transcript on clipboard (⌘V)"
            }
            Self::FocusChanged { .. } => "Focus changed — transcript on clipboard (⌘V)",
            Self::ControlCharsRequirePaste { .. } => {
                "Multiline/tabbed text copied to clipboard (⌘V)"
            }
            Self::EventCreationFailed { .. } => "Paste blocked — transcript on clipboard (⌘V)",
        }
    }
}

impl fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SecureInput => f.write_str("Secure Keyboard Entry or secure text field active"),
            Self::AccessibilityDenied { .. } => {
                f.write_str("CGPreflightPostEventAccess returned false")
            }
            Self::FocusChanged { .. } => {
                f.write_str("focused application/field changed or could not be verified")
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
// so off-main callers bounce synchronously to the main queue once the run loop
// is active.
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
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringGetLength(the_string: CFTypeRef) -> isize;
    fn CFStringGetCharacters(the_string: CFTypeRef, range: CFRange, buffer: *mut u16);
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXUIElementCreateSystemWide() -> *mut c_void;
    fn AXUIElementSetMessagingTimeout(element: *mut c_void, timeout_in_seconds: f32) -> i32;
    fn AXUIElementCopyAttributeValue(
        element: *mut c_void,
        attribute: *const c_void,
        value: *mut CFTypeRef,
    ) -> i32;
    fn AXUIElementCopyParameterizedAttributeValue(
        element: *mut c_void,
        parameterized_attribute: *const c_void,
        parameter: CFTypeRef,
        result: *mut CFTypeRef,
    ) -> i32;
    fn AXValueCreate(value_type: u32, value_ptr: *const c_void) -> CFTypeRef;
    fn AXValueGetValue(value: CFTypeRef, value_type: u32, value_ptr: *mut c_void) -> u8;
}

/// True while macOS Secure Keyboard Entry is active anywhere in the session.
/// Bounces to the main queue when called off-main once the AppKit run loop is
/// running, honoring `CarbonEventsCore.h`'s main-thread-only contract.
pub fn is_secure_event_input_enabled() -> bool {
    if MainThreadMarker::new().is_some() {
        // SAFETY: executing on the main thread; Carbon `Boolean` is `u8`.
        return unsafe { IsSecureEventInputEnabled() != 0 };
    }
    if MAIN_LOOP_RUNNING.load(Ordering::Acquire) {
        let mut enabled = false;
        DispatchQueue::main().exec_sync(|| {
            // SAFETY: executing on the main queue; Carbon `Boolean` is `u8`.
            enabled = unsafe { IsSecureEventInputEnabled() != 0 };
        });
        return enabled;
    }
    false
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

/// Capture the full target snapshot (frontmost app PID + bundle ID + focused
/// AX element + selection range) at dictation end before any blocking ASR or
/// rewrite runs.
pub fn capture_focus_target() -> Option<FocusTarget> {
    let (pid, bundle_id) = frontmost_app()?;
    let ax = ax_focused_context(false);
    Some(FocusTarget {
        pid,
        bundle_id,
        ax_element: ax.element,
        selection: ax.selection,
    })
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

/// Whether prepending a single space avoids gluing `next_text` onto the
/// character immediately before the caret (`prev_char`), without corrupting
/// replacement selections (`foobar` -> `foo baz`) or numeric/identifier
/// continuations (`3.5` -> `3. 5`).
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
    // Never insert a space after a decimal point before digits (`3.` + `5` or
    // `.` + `5`), or after a digit-dot sequence (`3.` + `something`).
    if prev == '.' && (next.is_ascii_digit() || prev_prev.is_some_and(|c| c.is_ascii_digit())) {
        return false;
    }
    let prev_ends_prose = prev.is_alphanumeric()
        || matches!(
            prev,
            '.' | '!' | '?' | ',' | ';' | ')' | ']' | '}' | '”' | '’'
        );
    let next_starts_word = next.is_alphanumeric()
        || matches!(next, '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '$' | '@' | '#');
    prev_ends_prose && next_starts_word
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

/// Read a single UTF-16 code unit at `location` from `focused_elem` via
/// `AXStringForRange` + `CFStringGetCharacters`, never invoking UTF-8
/// conversion on potentially split surrogate pairs.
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
    let _str_guard = CfGuard(out_str);
    // SAFETY: `AXStringForRange` returns a `CFStringRef` on success.
    let len = unsafe { CFStringGetLength(out_str) };
    if len <= 0 {
        return None;
    }
    let mut unit: u16 = 0;
    let range = CFRange {
        location: len - 1,
        length: 1,
    };
    // SAFETY: `out_str` is a valid CFString of length >= 1; `unit` holds 1 u16.
    unsafe { CFStringGetCharacters(out_str, range, &mut unit) };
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

/// Read-only Accessibility snapshot of the focused UI element.
#[derive(Default)]
struct FocusedAxContext {
    element: Option<AxElementHandle>,
    is_secure_field: bool,
    is_multiline_text_area: bool,
    selection: Option<SelectionRange>,
    prev_char: Option<char>,
    prev_prev_char: Option<char>,
}

/// Query the focused element's identity, security subrole, role, selection
/// range, and optionally the 1–2 characters immediately before the caret,
/// bounded by a 50 ms AX IPC timeout.
fn ax_focused_context(read_context_chars: bool) -> FocusedAxContext {
    let mut ctx = FocusedAxContext::default();

    // SAFETY: `AXUIElementCreateSystemWide` returns an owned AXUIElementRef.
    let system_wide = unsafe { AXUIElementCreateSystemWide() };
    if system_wide.is_null() {
        return ctx;
    }
    let _sys_guard = CfGuard(system_wide.cast());
    // SAFETY: valid AXUIElementRef; caps IPC wait to 50 ms.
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
    if err != K_AX_ERROR_SUCCESS || focused_ref.is_null() {
        return ctx;
    }
    let focused_handle = AxElementHandle(focused_ref);
    let focused_elem = focused_ref as *mut c_void;
    // SAFETY: valid AXUIElementRef; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, 0.05) };
    ctx.element = Some(focused_handle);

    let subrole_attr = CFString::new("AXSubrole");
    let mut subrole_ref: CFTypeRef = ptr::null();
    // SAFETY: valid focused element, valid CFString attribute, valid out pointer.
    let subrole_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            subrole_attr.as_concrete_TypeRef().cast(),
            &mut subrole_ref,
        )
    };
    if subrole_err == K_AX_ERROR_SUCCESS && !subrole_ref.is_null() {
        // SAFETY: `AXSubrole` is a retained `CFStringRef` on success.
        let subrole = unsafe { CFString::wrap_under_create_rule(subrole_ref.cast()) };
        if subrole == "AXSecureTextField" {
            ctx.is_secure_field = true;
            return ctx;
        }
    }

    let role_attr = CFString::new("AXRole");
    let mut role_ref: CFTypeRef = ptr::null();
    // SAFETY: valid focused element, valid CFString attribute, valid out pointer.
    let role_err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            role_attr.as_concrete_TypeRef().cast(),
            &mut role_ref,
        )
    };
    if role_err == K_AX_ERROR_SUCCESS && !role_ref.is_null() {
        // SAFETY: `AXRole` is a retained `CFStringRef` on success.
        let role = unsafe { CFString::wrap_under_create_rule(role_ref.cast()) };
        ctx.is_multiline_text_area = role == "AXTextArea";
    }

    let range_attr = CFString::new("AXSelectedTextRange");
    let mut range_val: CFTypeRef = ptr::null();
    // SAFETY: valid focused element, valid CFString attribute, valid out pointer.
    let err = unsafe {
        AXUIElementCopyAttributeValue(
            focused_elem,
            range_attr.as_concrete_TypeRef().cast(),
            &mut range_val,
        )
    };
    if err != K_AX_ERROR_SUCCESS || range_val.is_null() {
        return ctx;
    }
    let _range_guard = CfGuard(range_val);

    let mut sel = CFRange::default();
    // SAFETY: `range_val` is an AXValueRef; `sel` matches `kAXValueCFRangeType`;
    // AX `Boolean` is `u8`.
    let got_range = unsafe {
        AXValueGetValue(
            range_val,
            K_AX_VALUE_CF_RANGE_TYPE,
            (&mut sel as *mut CFRange).cast(),
        ) != 0
    };
    if !got_range || sel.location < 0 || sel.length < 0 {
        return ctx;
    }
    ctx.selection = Some(SelectionRange {
        location: sel.location,
        length: sel.length,
    });

    if read_context_chars && sel.length == 0 && sel.location > 0 {
        if let Some((prev, next_end)) = ax_read_char_before(focused_elem, sel.location) {
            ctx.prev_char = Some(prev);
            if prev == '.' && next_end > 0 {
                if let Some((prev_prev, _)) = ax_read_char_before(focused_elem, next_end) {
                    ctx.prev_prev_char = Some(prev_prev);
                }
            }
        }
    }
    ctx
}

fn is_regional_indicator(ch: char) -> bool {
    (0x1F1E6..=0x1F1FF).contains(&(ch as u32))
}

fn is_grapheme_extender(ch: char) -> bool {
    let cp = ch as u32;
    is_combining_mark(ch)
        || matches!(
            cp,
            0x200D                // Zero-Width Joiner
                | 0xFE00..=0xFE0F // Variation Selectors
                | 0xE0100..=0xE01EF // Variation Selectors Supplement
                | 0x1F3FB..=0x1F3FF // Emoji Fitzpatrick skin-tone modifiers
                | 0xE0020..=0xE007F // Emoji tag characters
                | 0x1160..=0x11FF // Hangul Jungseong/Jongseong Jamo
        )
}

/// Iterate extended grapheme cluster byte slices of `text` in a single pass.
/// Keeps CRLF, Unicode combining marks (`Mn`/`Mc`/`Me`, including Arabic and
/// Devanagari vowel signs), paired regional-indicator flags (`🇺🇸`), ZWJ
/// emoji sequences, variation selectors, and skin-tone modifiers intact.
fn grapheme_clusters(text: &str) -> Vec<(usize, &str)> {
    let mut clusters = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
            clusters.push((i, &text[i..i + 2]));
            i += 2;
            continue;
        }
        let start = i;
        let mut chars = text[i..].char_indices();
        let Some((_, first)) = chars.next() else {
            break;
        };
        let mut end = start + first.len_utf8();
        let mut prev_was_zwj = first == '\u{200D}';
        let mut ri_count = usize::from(is_regional_indicator(first));

        for (rel_idx, ch) in chars {
            if matches!(ch, '\r' | '\n') {
                break;
            }
            if ri_count == 1 && is_regional_indicator(ch) {
                end = start + rel_idx + ch.len_utf8();
                ri_count = 2;
                prev_was_zwj = false;
                continue;
            }
            if prev_was_zwj || is_grapheme_extender(ch) {
                end = start + rel_idx + ch.len_utf8();
                prev_was_zwj = ch == '\u{200D}';
                ri_count = 0;
            } else {
                break;
            }
        }
        clusters.push((start, &text[start..end]));
        i = end;
    }

    clusters
}

/// Pack `text` into ordered `(byte_offset, slice)` chunks for
/// `CGEventKeyboardSetUnicodeString`, each fitting within `max_utf16_units`
/// UTF-16 code units without ever splitting an extended grapheme cluster or
/// UTF-16 surrogate pair.
///
/// Returns `Err` if any single extended grapheme cluster exceeds
/// `max_utf16_units` so the caller can rescue the full buffer before posting
/// anything.
pub fn chunk_for_cgevent(
    text: &str,
    max_utf16_units: usize,
) -> Result<Vec<(usize, &str)>, String> {
    let limit = max_utf16_units.max(2);
    let clusters = grapheme_clusters(text);
    let mut chunks = Vec::new();
    let mut chunk_start: Option<usize> = None;
    let mut chunk_end: usize = 0;
    let mut chunk_units: usize = 0;

    for (offset, cluster) in clusters {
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
    selection: Option<SelectionRange>,
}

fn verify_target_match<E: PartialEq>(
    expected: TargetSnapshot<'_, E>,
    current: TargetSnapshot<'_, E>,
    self_pid: i32,
    check_selection: bool,
    unsent_text: &str,
) -> Result<(), DeliveryError> {
    let Some(current_pid) = current.pid else {
        log::warn!("ax_paste: foreground application unknown; withholding synthetic keystrokes");
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    };
    if current_pid == self_pid {
        log::warn!("ax_paste: Parakeet itself is frontmost; withholding synthetic keystrokes");
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }
    let Some(expected_pid) = expected.pid else {
        log::warn!(
            "ax_paste: original dictation target unavailable; withholding synthetic keystrokes"
        );
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    };
    if current_pid != expected_pid {
        log::warn!(
            "ax_paste: focus moved from pid {expected_pid} to pid {current_pid}; withholding"
        );
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }
    if expected.element.is_some() && current.element != expected.element {
        log::warn!("ax_paste: focused AX element changed within pid {current_pid}; withholding");
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }
    if check_selection && expected.selection.is_some() && current.selection != expected.selection {
        log::warn!(
            "ax_paste: focused selection moved from {:?} to {:?}; withholding",
            expected.selection,
            current.selection
        );
        return Err(DeliveryError::FocusChanged {
            unsent: unsent_text.to_string(),
        });
    }
    Ok(())
}

fn verify_target_precondition(
    expected_target: Option<&FocusTarget>,
    check_selection: bool,
    unsent_text: &str,
) -> Result<(Option<String>, FocusedAxContext), DeliveryError> {
    // Protected status ALWAYS takes precedence over every clipboard-eligible
    // error (including FocusChanged) so text is never copied when a password
    // field or Secure Keyboard Entry becomes active.
    if is_secure_event_input_enabled() {
        log::warn!("ax_paste: Secure Keyboard Entry active; withholding insertion");
        return Err(DeliveryError::SecureInput);
    }

    let ax_ctx = ax_focused_context(check_selection);
    if ax_ctx.is_secure_field {
        log::warn!("ax_paste: focused element is AXSecureTextField; withholding insertion");
        return Err(DeliveryError::SecureInput);
    }

    let current = frontmost_app();
    let current_pid = current.as_ref().map(|(pid, _)| *pid);
    let current_bundle = current.and_then(|(_, bundle)| bundle);
    let self_pid = std::process::id() as i32;

    verify_target_match(
        TargetSnapshot {
            pid: expected_target.map(|t| t.pid),
            element: expected_target.and_then(|t| t.ax_element.as_ref()),
            selection: expected_target.and_then(|t| t.selection),
        },
        TargetSnapshot {
            pid: current_pid,
            element: ax_ctx.element.as_ref(),
            selection: ax_ctx.selection,
        },
        self_pid,
        check_selection,
        unsent_text,
    )?;

    if !has_post_event_access() {
        log::warn!("ax_paste: CGPreflightPostEventAccess returned false; routing to clipboard rescue");
        return Err(DeliveryError::AccessibilityDenied {
            unsent: unsent_text.to_string(),
        });
    }

    Ok((current_bundle, ax_ctx))
}

/// Insert `text` at the focused element's caret, verifying protection status,
/// target focus/element/selection, Accessibility access, control-character
/// safety, and grapheme chunking before and during posting.
pub fn insert_text_with_target(
    text: &str,
    expected_target: Option<&FocusTarget>,
) -> std::result::Result<(), DeliveryError> {
    if text.is_empty() {
        return Ok(());
    }

    let (current_bundle, ax_ctx) = verify_target_precondition(expected_target, true, text)?;

    // Reject Tab unconditionally (moves focus in AppKit/Web fields) and reject
    // newlines unless targeting a positively identified multiline editor's
    // `AXTextArea` view.
    let has_tab = text.contains('\t');
    let has_newline = text.contains(['\n', '\r']);
    let safe_multiline = current_bundle
        .as_deref()
        .is_some_and(is_safe_multiline_editor)
        && ax_ctx.is_multiline_text_area;
    if has_tab || (has_newline && !safe_multiline) {
        log::warn!(
            "ax_paste: control chars (tab={has_tab}, nl={has_newline}) targeted at {:?} (multiline_area={}); routing to clipboard rescue",
            current_bundle,
            ax_ctx.is_multiline_text_area
        );
        return Err(DeliveryError::ControlCharsRequirePaste {
            unsent: text.to_string(),
        });
    }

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

    // Private event source isolates synthetic insertion from physical held
    // modifiers (e.g. a lingering Command/Shift from the Hold hotkey release).
    let source = CGEventSource::new(CGEventSourceStateID::Private).map_err(|()| {
        DeliveryError::EventCreationFailed {
            message: "CGEventSource::new failed".into(),
            unsent: text.to_string(),
        }
    })?;

    // Construct EVERY (keydown, keyup, orig_byte_offset) tuple before posting
    // ANY event so creation errors remain atomic.
    let mut pairs: Vec<(CGEvent, CGEvent, usize)> = Vec::with_capacity(chunks.len());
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
        pairs.push((keydown, keyup, orig_offset));
    }

    let chunk_count = pairs.len();
    for (idx, (keydown, keyup, orig_offset)) in pairs.into_iter().enumerate() {
        // Re-verify protection, foreground PID/element, and post access right
        // before every chunk so a focus switch or Secure Input toggle mid-burst
        // halts immediately and rescues only the unposted suffix.
        let unsent_slice = &text[orig_offset..];
        let _ = verify_target_precondition(expected_target, idx == 0, unsent_slice)?;
        keydown.post(CGEventTapLocation::AnnotatedSession);
        keyup.post(CGEventTapLocation::AnnotatedSession);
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
    fn chunking_preserves_arabic_devanagari_flags_and_combining_clusters() {
        // Astra grapheme counterexamples: Arabic fatha, Devanagari aa matra, US flag, combining acute.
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
        // Single cluster exceeding cap returns Err instead of splitting inside the cluster.
        let oversized = format!("e{}", "\u{0301}".repeat(25));
        assert!(chunk_for_cgevent(&oversized, 20).is_err());
    }

    #[test]
    fn utf16_tail_decoder_handles_surrogates_and_ascii_after_emoji_without_panic() {
        // "😀a" ends with UTF-16 units [0xD83D, 0xDE00, 0x0061]: last unit is 0x0061 ('a').
        assert_eq!(decode_ax_utf16_tail(0x0061, None), Some('a'));
        // "x😀" ends with UTF-16 units [0xD83D, 0xDE00].
        assert_eq!(decode_ax_utf16_tail(0xDE00, Some(0xD83D)), Some('😀'));
        // Unpaired low or high surrogate returns None instead of panicking.
        assert_eq!(decode_ax_utf16_tail(0xDE00, None), None);
        assert_eq!(decode_ax_utf16_tail(0xDE00, Some(0x0061)), None);
        assert_eq!(decode_ax_utf16_tail(0xD83D, None), None);
    }

    #[test]
    fn leading_space_skips_selections_decimals_and_non_prose() {
        assert!(needs_leading_space(Some('t'), Some('.'), false, "Second."));
        assert!(needs_leading_space(Some('l'), Some('o'), false, "world"));
        assert!(needs_leading_space(None, Some(')'), false, "next"));
        assert!(needs_leading_space(None, Some('!'), false, "(note)"));

        // Non-empty replacement selection ("bar" in "foobar" -> "baz") must not insert space.
        assert!(!needs_leading_space(Some('o'), Some('o'), true, "baz"));
        // Decimal continuation ("3." + "5" -> "3.5", not "3. 5").
        assert!(!needs_leading_space(Some('3'), Some('.'), false, "5"));
        assert!(!needs_leading_space(None, Some('.'), false, "5"));
        assert!(!needs_leading_space(Some('3'), Some('.'), false, "five"));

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
    fn secure_input_withholds_clipboard_while_other_errors_carry_unsent_suffix() {
        assert_eq!(DeliveryError::SecureInput.unsent_for_clipboard(), None);
        let err = DeliveryError::FocusChanged {
            unsent: "remaining suffix".into(),
        };
        assert_eq!(err.unsent_for_clipboard(), Some("remaining suffix"));
    }

    #[test]
    fn target_match_fails_closed_on_missing_target_pid_element_or_selection_drift() {
        let sel_a = SelectionRange {
            location: 10,
            length: 0,
        };
        let sel_b = SelectionRange {
            location: 12,
            length: 0,
        };
        let snap = |pid, element: Option<&'static u32>, selection| TargetSnapshot {
            pid,
            element,
            selection,
        };
        // Exact match passes.
        assert!(verify_target_match(
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            999,
            true,
            "hello",
        )
        .is_ok());

        // Missing original target fails closed (never skips check).
        assert_eq!(
            verify_target_match(
                snap(None, None, None),
                snap(Some(100), None, None),
                999,
                true,
                "hello",
            ),
            Err(DeliveryError::FocusChanged {
                unsent: "hello".into()
            })
        );

        // Missing current foreground app fails closed.
        assert_eq!(
            verify_target_match(
                snap(Some(100), None, None),
                snap(None, None, None),
                999,
                true,
                "hello",
            ),
            Err(DeliveryError::FocusChanged {
                unsent: "hello".into()
            })
        );

        // Self PID fails closed.
        assert!(verify_target_match(
            snap(Some(999), None, None),
            snap(Some(999), None, None),
            999,
            true,
            "hello",
        )
        .is_err());

        // PID switch fails closed.
        assert!(verify_target_match(
            snap(Some(100), None, None),
            snap(Some(200), None, None),
            999,
            true,
            "hello",
        )
        .is_err());

        // AX element change or loss within same PID fails closed.
        assert!(verify_target_match(
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            snap(Some(100), Some(&2_u32), Some(sel_a)),
            999,
            true,
            "hello",
        )
        .is_err());
        assert!(verify_target_match(
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            snap(Some(100), None, Some(sel_a)),
            999,
            true,
            "hello",
        )
        .is_err());

        // Selection move fails initial check (`check_selection=true`), but is
        // allowed on subsequent chunks (`check_selection=false`) because our
        // own prior chunk advances the caret.
        assert!(verify_target_match(
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            snap(Some(100), Some(&1_u32), Some(sel_b)),
            999,
            true,
            "hello",
        )
        .is_err());
        assert!(verify_target_match(
            snap(Some(100), Some(&1_u32), Some(sel_a)),
            snap(Some(100), Some(&1_u32), Some(sel_b)),
            999,
            false,
            "suffix",
        )
        .is_ok());
    }
}
