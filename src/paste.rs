//! Deliver a transcript to the focused window. Production hands the
//! text to [`crate::ax_paste::insert_text_with_target`], which posts synthetic
//! Unicode keystrokes via `CGEventKeyboardSetUnicodeString` at the
//! `AnnotatedSession` event-tap layer.
//!
//! `deliver` routes through the [`TextSink`] seam. Production wires
//! [`AxKeystrokeSink`] in; tests wire in a recording sink that captures
//! the exact insert calls without needing Accessibility entitlements or
//! a focused window.

use crate::ax_paste::{DeliveryError, FocusTarget};

/// Seam between the paste path and the OS-level text injection.
/// Production wires [`AxKeystrokeSink`]; tests wire a recording sink.
pub trait TextSink: Send {
    fn insert(
        &mut self,
        text: &str,
        expected_target: Option<&FocusTarget>,
    ) -> std::result::Result<(), DeliveryError>;
}

/// Production sink: posts synthetic Unicode keystrokes through `CGEventPost`
/// at the `AnnotatedSession` layer. See `ax_paste.rs`.
pub struct AxKeystrokeSink;

impl TextSink for AxKeystrokeSink {
    fn insert(
        &mut self,
        text: &str,
        expected_target: Option<&FocusTarget>,
    ) -> std::result::Result<(), DeliveryError> {
        crate::ax_paste::insert_text_with_target(text, expected_target)
    }
}

/// Production delivery with focus/secure-input/terminal guards, returning a
/// typed [`DeliveryError`] so the app decides between clipboard rescue and
/// withholding.
pub fn deliver_to_target(
    text: &str,
    expected_target: Option<&FocusTarget>,
) -> std::result::Result<(), DeliveryError> {
    deliver_via(text, expected_target, &mut AxKeystrokeSink)
}

fn deliver_via<S: TextSink + ?Sized>(
    text: &str,
    expected_target: Option<&FocusTarget>,
    sink: &mut S,
) -> std::result::Result<(), DeliveryError> {
    if text.is_empty() {
        return Ok(());
    }
    sink.insert(text, expected_target)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test sink that records every `insert` call.
    #[derive(Default)]
    struct RecordingSink {
        calls: Vec<(String, Option<FocusTarget>)>,
    }

    impl TextSink for RecordingSink {
        fn insert(
            &mut self,
            text: &str,
            expected_target: Option<&FocusTarget>,
        ) -> std::result::Result<(), DeliveryError> {
            self.calls.push((text.to_string(), expected_target.cloned()));
            Ok(())
        }
    }

    #[test]
    fn deliver_routes_empty_text_through_without_calling_sink() {
        let mut sink = RecordingSink::default();
        deliver_via("", None, &mut sink).unwrap();
        assert!(sink.calls.is_empty());
    }

    #[test]
    fn deliver_routes_text_and_target_through_the_sink_once() {
        let mut sink = RecordingSink::default();
        let target = FocusTarget {
            pid: 42,
            bundle_id: Some("com.apple.Notes".into()),
            ax_element: None,
            ax_owner_pid: Some(42),
            selection: None,
            protection: crate::ax_paste::ProtectionStatus::VerifiedOrdinary,
        };
        deliver_via("hello world", Some(&target), &mut sink).unwrap();
        assert_eq!(sink.calls, vec![("hello world".to_string(), Some(target))]);
    }
}
