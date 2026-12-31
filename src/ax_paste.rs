//! Direct text insertion into the focused app via synthetic Unicode keystrokes
//! (`CGEventCreateKeyboardEvent` + `CGEventKeyboardSetUnicodeString`).
//!
//! Uses a private `CGEventSourceStateID::Private` with explicitly cleared
//! modifier flags (`CGEventFlagNull`) so held physical modifiers (such as a
//! release edge from `⌘⇧Space` or an active Caps Lock state) never turn
//! inserted text into shortcuts. Strings are split into <=20 UTF-16 code-unit
//! chunks preserving scalar/surrogate/combining/CRLF boundaries, and preflight
//! checks guard against Secure Keyboard Entry, revoked post-event access,
//! focus changes during delayed transcription/rewrite, and multiline injection
//! into terminal emulators.

use std::borrow::Cow;
use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::time::Duration;

use core_foundation::base::{CFRelease, CFTypeRef, TCFType};
use core_foundation::string::CFString;
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use objc2::msg_send;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::AnyObject;
use objc2_app_kit::NSWorkspace;
use objc2_foundation::NSString;

/// Conservative per-event UTF-16 code-unit ceiling for
/// `CGEventKeyboardSetUnicodeString`. Receiver frameworks (AppKit, Chromium,
/// Carbon) impose receiver-dependent limits and Quartz wraps at 65,536 units;
/// 20 UTF-16 units stays safely inside every known macOS text pipeline.
pub const MAX_EVENT_UTF16_UNITS: usize = 20;

/// Small inter-chunk pacing delay when an utterance spans multiple events,
/// preventing receiver event queues from dropping or reordering rapid bursts.
const MULTI_CHUNK_PACING: Duration = Duration::from_micros(500);

/// Captured foreground application identity used to confirm focus has not
/// moved to a different app between speech end and delivery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FocusTarget {
    pub pid: i32,
    pub bundle_id: Option<String>,
}

/// Typed delivery failure so the app can distinguish safety-withheld Secure
/// Keyboard Entry from recoverable failures that should rescue to clipboard.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeliveryError {
    /// macOS Secure Keyboard Entry is active (e.g. password field or secure
    /// terminal mode): withhold both synthetic typing and automatic clipboard
    /// writes.
    SecureInput,
    /// Post-event Accessibility access is missing or was revoked mid-session.
    AccessibilityDenied,
    /// Focus moved to another application (or into Parakeet itself) while
    /// recognition or rewrite was running.
    FocusChanged,
    /// Text contains line breaks while targeting a terminal emulator where
    /// synthetic newlines would execute commands without bracketed paste.
    MultilineInTerminal,
    /// Quartz event source or keyboard event construction failed before any
    /// event was posted.
    EventCreationFailed(String),
}

impl DeliveryError {
    /// Whether the caller should rescue the unsent transcript to the clipboard.
    pub fn should_rescue_to_clipboard(&self) -> bool {
        !matches!(self, Self::SecureInput)
    }

    /// Short status-bar notice describing why automatic delivery stopped.
    pub fn user_notice(&self) -> &'static str {
        match self {
            Self::SecureInput => "Secure input active — paste withheld",
            Self::AccessibilityDenied => "Accessibility blocked — transcript on clipboard (⌘V)",
            Self::FocusChanged => "Focus changed — transcript on clipboard (⌘V)",
            Self::MultilineInTerminal => "Multiline text in terminal — copied to clipboard (⌘V)",
            Self::EventCreationFailed(_) => "Paste blocked — transcript on clipboard (⌘V)",
        }
    }
}

impl fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SecureInput => f.write_str("Secure Keyboard Entry is active"),
            Self::AccessibilityDenied => f.write_str("CGPreflightPostEventAccess returned false"),
            Self::FocusChanged => f.write_str("focused application changed before delivery"),
            Self::MultilineInTerminal => {
                f.write_str("refusing to type multiline text into terminal emulator")
            }
            Self::EventCreationFailed(msg) => write!(f, "CGEvent creation failed: {msg}"),
        }
    }
}

impl std::error::Error for DeliveryError {}

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn IsSecureEventInputEnabled() -> bool;
}

unsafe extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
}

// Read-only Accessibility FFI for checking the single character immediately
// before the caret so successive dictations do not glue together (`First.Second.`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CFRange {
    location: isize,
    length: isize,
}

const K_AX_ERROR_SUCCESS: i32 = 0;
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;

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
    fn AXValueGetValue(value: CFTypeRef, value_type: u32, value_ptr: *mut c_void) -> bool;
}

/// True while macOS Secure Keyboard Entry is active anywhere in the session.
pub fn is_secure_event_input_enabled() -> bool {
    // SAFETY: `IsSecureEventInputEnabled` is a thread-safe Carbon HIToolbox
    // query taking no arguments.
    unsafe { IsSecureEventInputEnabled() }
}

/// True when the process currently has Accessibility / post-event permission.
pub fn has_post_event_access() -> bool {
    // SAFETY: `CGPreflightPostEventAccess` is a read-only CoreGraphics query.
    unsafe { CGPreflightPostEventAccess() }
}

/// Snapshot the currently frontmost macOS application (PID + bundle ID).
pub fn frontmost_app() -> Option<FocusTarget> {
    autoreleasepool(|_| {
        let workspace = NSWorkspace::sharedWorkspace();
        // SAFETY: `frontmostApplication` returns an optional retained/autoreleased
        // `NSRunningApplication` object on any thread; `processIdentifier` returns
        // `pid_t` (`i32`) and `bundleIdentifier` returns an optional `NSString`.
        let app: Option<Retained<AnyObject>> = unsafe { msg_send![&workspace, frontmostApplication] };
        let app = app?;
        // SAFETY: `app` is a valid retained `NSRunningApplication`; `processIdentifier` returns `pid_t` (`i32`).
        let pid: i32 = unsafe { msg_send![&app, processIdentifier] };
        // SAFETY: `app` is a valid retained `NSRunningApplication`; `bundleIdentifier` returns an optional `NSString`.
        let bundle_ns: Option<Retained<NSString>> = unsafe { msg_send![&app, bundleIdentifier] };
        Some(FocusTarget {
            pid,
            bundle_id: bundle_ns.map(|s| s.to_string()),
        })
    })
}

/// Terminal emulators where raw synthetic newlines execute shell commands
/// without going through bracketed-paste confirmation.
pub fn is_terminal_bundle(bundle_id: &str) -> bool {
    matches!(
        bundle_id,
        "com.mitchellh.ghostty"
            | "com.apple.Terminal"
            | "com.googlecode.iterm2"
            | "dev.warp.Warp-Stable"
            | "dev.warp.Warp"
            | "org.alacritty"
            | "net.kovidgoyal.kitty"
            | "com.github.wez.wezterm"
            | "co.zeit.hyper"
            | "org.tabby"
            | "io.alacritty"
    )
}

/// Whether prepending a single space avoids gluing `next_text` onto the
/// character immediately before the caret (`prev_char`).
///
/// Only inserts a space when the context is positively known to be prose
/// (`prev_char` is a word or closing/sentence punctuation character and
/// `next_text` opens a word or quoted/parenthesized phrase). Unknown contexts
/// (`None`), existing whitespace, and opening punctuation are left untouched.
pub fn needs_leading_space(prev_char: Option<char>, next_text: &str) -> bool {
    let Some(prev) = prev_char else {
        return false;
    };
    let Some(next) = next_text.chars().next() else {
        return false;
    };
    let prev_ends_prose = prev.is_alphanumeric()
        || matches!(
            prev,
            '.' | '!' | '?' | ',' | ';' | ')' | ']' | '}' | '”' | '’'
        );
    let next_starts_word = next.is_alphanumeric()
        || matches!(next, '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '$' | '@' | '#');
    prev_ends_prose && next_starts_word
}

/// Read-only Accessibility snapshot of the focused UI element: whether it is a
/// password field (`AXSecureTextField`) and the character immediately before
/// the caret (when readable within 50 ms).
#[derive(Default)]
struct FocusedAxContext {
    is_secure_field: bool,
    char_before_caret: Option<char>,
}

/// Query the focused element's subrole and the character immediately before
/// its selection via Accessibility, with a 50 ms IPC timeout. Returns default
/// (`is_secure_field: false, char_before_caret: None`) whenever the element is
/// unreadable or does not expose AX text ranges.
fn ax_focused_context() -> FocusedAxContext {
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
    let _focused_guard = CfGuard(focused_ref);
    let focused_elem = focused_ref as *mut c_void;
    // SAFETY: valid AXUIElementRef; caps IPC wait to 50 ms.
    unsafe { AXUIElementSetMessagingTimeout(focused_elem, 0.05) };

    // Check AXSubrole == "AXSecureTextField" so password fields are caught even
    // when the host app hasn't turned on global Secure Keyboard Entry.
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
    // SAFETY: `range_val` is an AXValueRef; `sel` matches `kAXValueCFRangeType`.
    let got_range = unsafe {
        AXValueGetValue(
            range_val,
            K_AX_VALUE_CF_RANGE_TYPE,
            (&mut sel as *mut CFRange).cast(),
        )
    };
    if !got_range || sel.location <= 0 {
        return ctx;
    }

    // Read up to 2 UTF-16 code units before `sel.location` (handles surrogate pairs).
    let read_len = sel.location.min(2);
    let probe_range = CFRange {
        location: sel.location - read_len,
        length: read_len,
    };
    // SAFETY: `probe_range` matches `kAXValueCFRangeType`.
    let ax_range = unsafe {
        AXValueCreate(
            K_AX_VALUE_CF_RANGE_TYPE,
            (&probe_range as *const CFRange).cast(),
        )
    };
    if ax_range.is_null() {
        return ctx;
    }
    let _ax_range_guard = CfGuard(ax_range);

    let str_attr = CFString::new("AXStringForRange");
    let mut out_str: CFTypeRef = ptr::null();
    // SAFETY: valid focused element, valid CFString parameterized attribute, valid AXValueRef.
    let err = unsafe {
        AXUIElementCopyParameterizedAttributeValue(
            focused_elem,
            str_attr.as_concrete_TypeRef().cast(),
            ax_range,
            &mut out_str,
        )
    };
    if err != K_AX_ERROR_SUCCESS || out_str.is_null() {
        return ctx;
    }
    // SAFETY: `AXStringForRange` returns a retained `CFStringRef` on success.
    let cf_string = unsafe { CFString::wrap_under_create_rule(out_str.cast()) };
    ctx.char_before_caret = cf_string.to_string().chars().last();
    ctx
}

/// Split `text` into ordered chunks for `CGEventKeyboardSetUnicodeString`:
/// - Every chunk fits within `max_utf16_units` UTF-16 code units (preserving
///   UTF-8 scalar / UTF-16 surrogate boundaries).
/// - `\r\n`, `\n`, `\r`, and `\t` are emitted as standalone chunks so control
///   characters are never glued onto ordinary text.
/// - Extending characters (combining marks, variation selectors, ZWJ sequences,
///   and emoji skin-tone modifiers) stay attached to their preceding base scalar
///   whenever doing so fits within `max_utf16_units`.
pub fn chunk_for_cgevent(text: &str, max_utf16_units: usize) -> Vec<&str> {
    let limit = max_utf16_units.max(2);
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Isolate CRLF / LF / CR / Tab as standalone chunks.
        if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                chunks.push(&text[i..i + 2]);
                i += 2;
            } else {
                chunks.push(&text[i..i + 1]);
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'\n' || bytes[i] == b'\t' {
            chunks.push(&text[i..i + 1]);
            i += 1;
            continue;
        }

        // Accumulate non-control scalars up to `limit` UTF-16 code units,
        // keeping grapheme-extending clusters together when possible.
        let start = i;
        let mut units = 0usize;
        while i < bytes.len() {
            if matches!(bytes[i], b'\r' | b'\n' | b'\t') {
                break;
            }
            let cluster_start = i;
            let mut cluster_end = i;
            let mut cluster_units = 0usize;
            let mut chars = text[i..].char_indices();
            if let Some((_, first)) = chars.next() {
                cluster_end = i + first.len_utf8();
                cluster_units = first.len_utf16();
                let mut prev_was_zwj = first == '\u{200D}';
                for (rel_idx, ch) in chars {
                    if matches!(ch, '\r' | '\n' | '\t') {
                        break;
                    }
                    if prev_was_zwj || is_cluster_extender(ch) {
                        cluster_end = i + rel_idx + ch.len_utf8();
                        cluster_units += ch.len_utf16();
                        prev_was_zwj = ch == '\u{200D}';
                    } else {
                        break;
                    }
                }
            }

            if units > 0 && units + cluster_units > limit {
                break;
            }
            if units == 0 && cluster_units > limit {
                // Single grapheme cluster exceeds `limit` (pathological ZWJ
                // sequence): split cleanly on scalar boundaries so we still
                // respect `limit` without ever splitting a UTF-16 surrogate.
                let mut s_end = cluster_start;
                let mut s_units = 0;
                for (rel_idx, ch) in text[cluster_start..cluster_end].char_indices() {
                    let u = ch.len_utf16();
                    if s_units > 0 && s_units + u > limit {
                        break;
                    }
                    s_end = cluster_start + rel_idx + ch.len_utf8();
                    s_units += u;
                }
                i = s_end;
                break;
            }
            i = cluster_end;
            units += cluster_units;
        }
        if i > start {
            chunks.push(&text[start..i]);
        }
    }

    chunks
}

fn is_cluster_extender(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F      // Combining Diacritical Marks
            | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
            | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
            | 0x200D          // Zero-Width Joiner
            | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols
            | 0xFE00..=0xFE0F // Variation Selectors
            | 0xFE20..=0xFE2F // Combining Half Marks
            | 0x1F3FB..=0x1F3FF // Emoji Fitzpatrick skin-tone modifiers
    )
}

/// Insert `text` at the focused element's caret, verifying target focus,
/// Secure Keyboard Entry, Accessibility access, and terminal multiline safety
/// before posting any events.
pub fn insert_text_with_target(
    text: &str,
    expected_target: Option<&FocusTarget>,
) -> std::result::Result<(), DeliveryError> {
    if text.is_empty() {
        return Ok(());
    }

    if is_secure_event_input_enabled() {
        log::warn!("ax_paste: Secure Keyboard Entry active; withholding insertion");
        return Err(DeliveryError::SecureInput);
    }

    let current_target = frontmost_app();
    let is_terminal = current_target
        .as_ref()
        .and_then(|c| c.bundle_id.as_deref())
        .is_some_and(is_terminal_bundle);

    if let Some(current) = &current_target {
        let self_pid = std::process::id() as i32;
        if current.pid == self_pid {
            log::warn!("ax_paste: Parakeet itself is frontmost; withholding synthetic keystrokes");
            return Err(DeliveryError::FocusChanged);
        }
        if let Some(expected) = expected_target {
            if current.pid != expected.pid {
                log::warn!(
                    "ax_paste: focus moved from pid {} ({:?}) to pid {} ({:?}); withholding",
                    expected.pid,
                    expected.bundle_id,
                    current.pid,
                    current.bundle_id
                );
                return Err(DeliveryError::FocusChanged);
            }
        }
        if is_terminal && text.contains(['\n', '\r']) {
            log::warn!(
                "ax_paste: multiline text targeted at terminal {:?}; routing to clipboard rescue",
                current.bundle_id
            );
            return Err(DeliveryError::MultilineInTerminal);
        }
    }

    if !has_post_event_access() {
        log::warn!("ax_paste: CGPreflightPostEventAccess returned false; routing to clipboard rescue");
        return Err(DeliveryError::AccessibilityDenied);
    }

    let ax_ctx = ax_focused_context();
    if ax_ctx.is_secure_field {
        log::warn!("ax_paste: focused element is AXSecureTextField; withholding insertion");
        return Err(DeliveryError::SecureInput);
    }

    let text: Cow<'_, str> =
        if !is_terminal && needs_leading_space(ax_ctx.char_before_caret, text) {
            Cow::Owned(format!(" {text}"))
        } else {
            Cow::Borrowed(text)
        };

    let preview = text_preview(&text);
    let chunks = chunk_for_cgevent(&text, MAX_EVENT_UTF16_UNITS);

    // Private event source isolates synthetic insertion from physical held
    // modifiers (e.g. a lingering Command/Shift from the Hold hotkey release).
    let source = CGEventSource::new(CGEventSourceStateID::Private)
        .map_err(|()| DeliveryError::EventCreationFailed("CGEventSource::new failed".into()))?;

    // Construct EVERY (keydown, keyup) pair before posting ANY of them so a
    // creation failure stays atomic and never leaves half-typed text behind.
    let mut pairs: Vec<(CGEvent, CGEvent)> = Vec::with_capacity(chunks.len());
    for chunk in &chunks {
        let keydown = CGEvent::new_keyboard_event(source.clone(), 0, true).map_err(|()| {
            DeliveryError::EventCreationFailed("CGEventCreateKeyboardEvent keydown failed".into())
        })?;
        let keyup = CGEvent::new_keyboard_event(source.clone(), 0, false).map_err(|()| {
            DeliveryError::EventCreationFailed("CGEventCreateKeyboardEvent keyup failed".into())
        })?;
        keydown.set_flags(CGEventFlags::CGEventFlagNull);
        keyup.set_flags(CGEventFlags::CGEventFlagNull);
        keydown.set_string(chunk);
        keyup.set_string("");
        pairs.push((keydown, keyup));
    }

    let chunk_count = pairs.len();
    for (idx, (keydown, keyup)) in pairs.into_iter().enumerate() {
        keydown.post(CGEventTapLocation::AnnotatedSession);
        keyup.post(CGEventTapLocation::AnnotatedSession);
        if idx + 1 < chunk_count {
            std::thread::sleep(MULTI_CHUNK_PACING);
        }
    }

    log::info!(
        "ax_paste: keystroke posted ({} chars in {chunk_count} chunk(s): {preview}) → AnnotatedSession",
        text.len()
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

    #[test]
    fn chunking_respects_utf16_limit_and_preserves_surrogate_pairs() {
        // Emoji take 2 UTF-16 code units each; 11 emojis = 22 UTF-16 units -> must split at 10 + 1.
        let emojis = "😀".repeat(11);
        let chunks = chunk_for_cgevent(&emojis, 20);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].encode_utf16().count(), 20);
        assert_eq!(chunks[1].encode_utf16().count(), 2);
        assert_eq!(chunks.concat(), emojis);

        // 19 ASCII + 1 emoji (2 units) must break BEFORE the emoji rather than splitting or exceeding 20.
        let mixed = format!("{}🚀tail", "a".repeat(19));
        let chunks = chunk_for_cgevent(&mixed, 20);
        assert_eq!(chunks, vec!["a".repeat(19).as_str(), "🚀tail"]);
        for c in &chunks {
            assert!(c.encode_utf16().count() <= 20);
        }
    }

    #[test]
    fn chunking_handles_65537_utf16_units_without_wrap_or_corruption() {
        // Astra D4 reproduction: emoji + 65,535 ASCII = 65,537 UTF-16 units.
        let huge = format!("😀{}", "x".repeat(65_535));
        let chunks = chunk_for_cgevent(&huge, MAX_EVENT_UTF16_UNITS);
        assert!(chunks.len() > 3_000);
        assert!(chunks
            .iter()
            .all(|c| !c.is_empty() && c.encode_utf16().count() <= MAX_EVENT_UTF16_UNITS));
        assert_eq!(chunks.concat(), huge);
    }

    #[test]
    fn chunking_isolates_crlf_lf_cr_and_tab_and_keeps_combining_marks() {
        let text = "hello\r\nworld\nfoo\tbar\rbaz";
        let chunks = chunk_for_cgevent(text, 20);
        assert_eq!(
            chunks,
            vec!["hello", "\r\n", "world", "\n", "foo", "\t", "bar", "\r", "baz"]
        );

        // Combining acute accent stays attached to its base 'e' across the 20-unit boundary.
        let combining = format!("{}e\u{0301}x", "a".repeat(19));
        let chunks = chunk_for_cgevent(&combining, 20);
        assert_eq!(chunks, vec!["a".repeat(19).as_str(), "e\u{0301}x"]);
    }

    #[test]
    fn leading_space_inserts_only_in_confirmed_prose_contexts() {
        assert!(needs_leading_space(Some('.'), "Second."));
        assert!(needs_leading_space(Some('o'), "world"));
        assert!(needs_leading_space(Some(')'), "next"));
        assert!(needs_leading_space(Some('!'), "(note)"));

        // Do not add space after whitespace, opening delimiters, or unknown context.
        assert!(!needs_leading_space(None, "Hello"));
        assert!(!needs_leading_space(Some(' '), "Hello"));
        assert!(!needs_leading_space(Some('\n'), "Hello"));
        assert!(!needs_leading_space(Some('('), "Hello"));
        assert!(!needs_leading_space(Some('"'), "Hello"));
        assert!(!needs_leading_space(Some(':'), "value"));
        assert!(!needs_leading_space(Some('/'), "path"));
        // Do not add space before punctuation.
        assert!(!needs_leading_space(Some('a'), ", right?"));
        assert!(!needs_leading_space(Some('a'), "."));
    }

    #[test]
    fn terminal_bundle_detection_covers_common_macos_terminals() {
        assert!(is_terminal_bundle("com.mitchellh.ghostty"));
        assert!(is_terminal_bundle("com.apple.Terminal"));
        assert!(is_terminal_bundle("com.googlecode.iterm2"));
        assert!(!is_terminal_bundle("com.apple.Notes"));
        assert!(!is_terminal_bundle("com.tinyspeck.slackmacgap"));
    }

    #[test]
    fn secure_input_withholds_clipboard_while_other_errors_rescue() {
        assert!(!DeliveryError::SecureInput.should_rescue_to_clipboard());
        assert!(DeliveryError::AccessibilityDenied.should_rescue_to_clipboard());
        assert!(DeliveryError::FocusChanged.should_rescue_to_clipboard());
        assert!(DeliveryError::MultilineInTerminal.should_rescue_to_clipboard());
        assert!(DeliveryError::EventCreationFailed("err".into()).should_rescue_to_clipboard());
    }
}
