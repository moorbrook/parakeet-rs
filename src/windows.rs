//! Incremental window cutting and seam merging for Hold-mode dictation.
//!
//! Hold mode used to be strictly serial: nothing ran until the hotkey was
//! released, so the user waited for the whole recording to be encoded. This
//! module lets the session close a window early — at a VAD-confirmed pause, or
//! at a hard length cap when the speaker never pauses — decode it in the
//! background while capture continues, and join the pieces on the words the
//! neighbouring windows agree on. On release only the tail window is left to
//! decode.
//!
//! This is the Voz long-audio recipe applied incrementally. It changes *when*
//! windows are submitted and *how* they are joined; the recognizer is still the
//! same offline full-attention encoder. It is not the streaming-model swap
//! rejected in ADR-0009. See ADR-0032.
//!
//! Everything here is pure: the planner consumes VAD verdicts one Silero frame
//! at a time and emits cuts, and the merge consumes word spans. Neither touches
//! audio, threads, or the recognizer, so both are unit-testable without a model.

use crate::endpointing::{EndpointEvent, EndpointTracker, SAMPLE_RATE};

/// Silence a pause must hold before it may close a window.
///
/// Deliberately its own number rather than `EndpointPolicy::Fast`'s. That one
/// is a product decision about when Tap stops listening and has already been
/// retuned once (150 ms to 90 ms, ADR-0031); window cutting is a different
/// question with different evidence behind it, and a future Tap tuning must not
/// silently move where Hold splits a recording. 150 ms is what the pause path
/// was measured with.
pub const PAUSE_CONFIRMATION_MS: u32 = 150;

/// Overlap given to a forced (mid-speech) cut, so the word straddling the cut
/// is decoded whole by the following window and the merge has real words to
/// agree on. A pause cut carries the confirmation silence as its overlap
/// instead, which is usually wordless.
pub const FORCED_CUT_OVERLAP_S: f32 = 1.5;

/// Upper bound on a configured window, set by the encoder's own window.
///
/// The Core ML encoder is compiled at a fixed 15 s mel window and the worker
/// already splits anything longer across several of them
/// ([`crate::asr::StageReport::windows`]). A hold window past that length
/// therefore buys nothing the recognizer was not doing anyway, while the tail
/// the user waits for on release — the thing `max_seconds` exists to bound —
/// grows with it. Reject such a setting instead of accepting one that quietly
/// undoes the point of windowing.
pub const MAX_WINDOW_SECONDS: f32 = 15.0;

/// Longest common run of words required before the merge splices on agreement.
///
/// A hard floor, not a preference scaled to the overlap size. One shared word
/// is far too easy to match by chance, and a one-word overlap that falls to the
/// disagreement path loses nothing: that path deduplicates by text, so the
/// single word is reconciled there without risking a splice at the wrong
/// occurrence.
const MIN_AGREEMENT_WORDS: usize = 2;

/// One encoder frame (80 ms) of boundary tolerance so a word emitted one frame
/// apart across the seam is still considered overlapping rather than duplicated.
const FRAME_TOLERANCE_S: f32 = 0.085;

/// Maximum emission-time offset (seconds) allowed when pairing duplicate words
/// across a seam (in BOTH agreement runs and `leading_repeat` fallback),
/// preventing short disjoint repetitions (~200 ms+ apart) from collapsing.
const PAIR_TIME_TOLERANCE_S: f32 = 0.17;

/// Near-seam delay horizon (seconds) within which a leading right phrase that
/// matches the trailing left words is treated as a possible delayed echo
/// (forcing full decode instead of committing an `EmptyOverlap` duplication).
const ECHO_CHECK_HORIZON_S: f32 = 0.40;

/// Metadata about the preceding window cut so punctuation reconciliation only
/// overrides a terminal period when the matched word actually touched a forced
/// cut and continues credibly on the right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamCut {
    pub reason: CutReason,
    pub left_end_s: f32,
}

/// One decoded word with its span on the recording's timeline, in seconds.
///
/// Built from the worker's RNNT token timings, which are *emission* times: a
/// token is timestamped at the encoder frame that produced it, so a span can
/// sit slightly after the word's acoustic onset. The merge therefore matches on
/// text and only uses the times to bound the search region.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start_s: f32,
    pub end_s: f32,
    /// True when the first token of this word carried no leading word-start
    /// marker (for instance, a window beginning with a bare `.` or `,`). Across
    /// a seam, markerless closing punctuation attaches to the preceding word.
    pub attached_to_previous: bool,
}

impl Word {
    pub fn new(text: impl Into<String>, start_s: f32, end_s: f32) -> Self {
        Self {
            text: text.into(),
            start_s,
            end_s,
            attached_to_previous: false,
        }
    }
}

/// Render a merged word sequence back to a transcript.
///
/// Word texts are built by [`words_from_tokens`], which keeps punctuation
/// attached to the word it follows, so a single space between them reproduces
/// the recognizer's own spacing.
pub fn words_to_text(words: &[Word]) -> String {
    words
        .iter()
        .map(|word| word.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// One RNNT token as the worker reports it: the detokenized piece, with a
/// leading space where the tokenizer's word-start marker was, and the emission
/// span in seconds relative to the window's own start.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenSpan {
    pub text: String,
    pub start_s: f32,
    pub end_s: f32,
}

/// Group tokens into words and shift them onto the recording's timeline.
///
/// A token whose piece begins with a space starts a new word; everything else —
/// including punctuation, which the tokenizer emits without a leading space —
/// joins the word in progress. `offset_s` is where this window starts in the
/// recording.
///
/// The bare word-start marker is its own token in this vocabulary: the model
/// spells "30" as `▁`, `3`, `0`, which arrives here as `" "`, `"3"`, `"0"`. Such
/// a token carries no letters but does carry the boundary, so it has to open the
/// next word rather than be skipped — otherwise the digits attach to the
/// preceding word and "for 30" comes back as "for30".
pub fn words_from_tokens(tokens: &[TokenSpan], offset_s: f32) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut pending_boundary = false;
    for token in tokens {
        let has_marker = token.text.starts_with(' ');
        let piece = token.text.trim();
        if piece.is_empty() {
            pending_boundary |= has_marker;
            continue;
        }
        let explicit_boundary = pending_boundary || has_marker;
        pending_boundary = false;
        match words.last_mut() {
            Some(last) if !explicit_boundary => {
                last.text.push_str(piece);
                last.end_s = token.end_s + offset_s;
            }
            _ => words.push(Word {
                text: piece.to_string(),
                start_s: token.start_s + offset_s,
                end_s: token.end_s + offset_s,
                attached_to_previous: words.is_empty() && !explicit_boundary,
            }),
        }
    }
    words
}

/// Where a window boundary came from. Only used for logging and the bench
/// tables, but the two cases have genuinely different merge behaviour so it is
/// worth naming them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CutReason {
    /// Silero confirmed a pause and enough audio had accumulated to be worth a
    /// window. The overlap handed to the next window is the confirmation
    /// silence.
    Pause,
    /// No pause arrived before the length cap. The cut lands mid-speech, and
    /// the next window is backed up by [`FORCED_CUT_OVERLAP_S`].
    Forced,
}

/// A window the planner wants decoded, on the 16 kHz sample timeline of the
/// recording.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WindowCut {
    /// First sample of this window.
    pub start: u64,
    /// One past the last sample of this window.
    pub end: u64,
    /// First sample of the *next* window. Always `<= end`; the difference is
    /// the overlap the merge works on.
    pub next_start: u64,
    pub reason: CutReason,
}

impl WindowCut {
    pub fn start_seconds(&self) -> f32 {
        self.start as f32 / SAMPLE_RATE as f32
    }

    pub fn overlap_start_seconds(&self) -> f32 {
        self.next_start as f32 / SAMPLE_RATE as f32
    }
}

/// Window-cutting policy for Hold mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldWindowConfig {
    /// Off leaves Hold on the original path: nothing is decoded until the key
    /// is released, and the whole recording is decoded at once. Kept as an
    /// explicit switch so the benchmark can measure both through one binary.
    pub enabled: bool,
    /// Never cut at a pause until the speech in the current window reaches at
    /// least this much audio.
    ///
    /// The shipping default sets this equal to [`Self::max_seconds`], which
    /// leaves the length cap to win every race and so turns pause cutting off.
    /// That is a measured decision, not a placeholder: at 3.0 the gold corpus
    /// went from 5.43% to 6.52% WER because a pause inside a three-second
    /// command split it in half, and FluidAudio measured the same effect on
    /// long-form audio. See ADR-0032.
    pub min_seconds: f32,
    /// Cut regardless once the current window reaches this length. This is what
    /// bounds the tail decode the user actually waits for on release, so it is
    /// the number that sets the release-to-text ceiling. Capped at
    /// [`MAX_WINDOW_SECONDS`].
    pub max_seconds: f32,
}

impl Default for HoldWindowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_seconds: 6.0,
            max_seconds: 6.0,
        }
    }
}

impl HoldWindowConfig {
    /// Reject a configuration that cannot produce a sane cut sequence rather
    /// than silently clamping it: a max below the forced-cut overlap would make
    /// every window start before the previous one ended, and one above
    /// [`MAX_WINDOW_SECONDS`] hands the recognizer a window it splits anyway
    /// while leaving the release tail unbounded.
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if !(self.min_seconds.is_finite() && self.min_seconds > 0.0) {
            return Err(format!(
                "hold window minimum must be a positive number of seconds, got {}",
                self.min_seconds
            ));
        }
        if !(self.max_seconds.is_finite() && self.max_seconds >= self.min_seconds) {
            return Err(format!(
                "hold window maximum ({}) must be at least the minimum ({})",
                self.max_seconds, self.min_seconds
            ));
        }
        if self.max_seconds <= FORCED_CUT_OVERLAP_S {
            return Err(format!(
                "hold window maximum ({}) must exceed the forced-cut overlap of \
                 {FORCED_CUT_OVERLAP_S}s",
                self.max_seconds
            ));
        }
        if self.max_seconds > MAX_WINDOW_SECONDS {
            return Err(format!(
                "hold window maximum ({}) must not exceed the encoder window of \
                 {MAX_WINDOW_SECONDS}s",
                self.max_seconds
            ));
        }
        Ok(())
    }
}

fn seconds_to_samples(seconds: f32) -> u64 {
    (seconds * SAMPLE_RATE as f32).round().max(0.0) as u64
}

/// Decides where to cut the held recording, one Silero frame at a time.
///
/// Pause detection reuses [`EndpointTracker`] with the `Fast` policy: it fires
/// `Confirmed` once per pause after 160 ms of silence and reports the sample
/// where the silence began. The tracker re-arms itself when speech resumes, so
/// one instance covers the whole session. Tap's own endpoint policy is
/// untouched — this tracker only chooses window boundaries and can never stop a
/// recording.
pub struct WindowPlanner {
    config: HoldWindowConfig,
    tracker: EndpointTracker,
    frame_samples: u64,
    processed: u64,
    window_start: u64,
    min_samples: u64,
    max_samples: u64,
    overlap_samples: u64,
}

impl WindowPlanner {
    pub fn new(config: HoldWindowConfig, frame_samples: u64) -> Self {
        Self {
            config,
            tracker: EndpointTracker::new(PAUSE_CONFIRMATION_MS),
            frame_samples,
            processed: 0,
            window_start: 0,
            min_samples: seconds_to_samples(config.min_seconds),
            max_samples: seconds_to_samples(config.max_seconds),
            overlap_samples: seconds_to_samples(FORCED_CUT_OVERLAP_S),
        }
    }

    pub fn config(&self) -> HoldWindowConfig {
        self.config
    }

    /// First sample of the window still being accumulated. On release this is
    /// exactly where the tail window starts.
    pub fn open_window_start(&self) -> u64 {
        self.window_start
    }

    /// Feed one Silero frame's verdict. Returns a cut when this frame closes a
    /// window.
    pub fn observe_frame(&mut self, speech_detected: bool) -> Option<WindowCut> {
        self.processed = self.processed.saturating_add(self.frame_samples);
        let event = self.tracker.observe(speech_detected);

        if let EndpointEvent::Confirmed { speech_end_sample } = event {
            // Cut only if the *speech* in this window is long enough to be
            // worth a decode; the trailing silence should not count toward the
            // minimum or a long pause would let a two-word window through.
            if speech_end_sample.saturating_sub(self.window_start) >= self.min_samples {
                let cut = WindowCut {
                    start: self.window_start,
                    end: self.processed,
                    // The next window starts where the silence started, so any
                    // word this window emitted late (RNNT emission lags the
                    // acoustics) is also inside the next window's audio and the
                    // merge can recognize it.
                    next_start: speech_end_sample.max(self.window_start),
                    reason: CutReason::Pause,
                };
                self.window_start = cut.next_start;
                return Some(cut);
            }
        }

        if self.processed.saturating_sub(self.window_start) >= self.max_samples {
            let next_start = self.processed.saturating_sub(self.overlap_samples);
            let cut = WindowCut {
                start: self.window_start,
                end: self.processed,
                next_start: next_start.max(self.window_start),
                reason: CutReason::Forced,
            };
            self.window_start = cut.next_start;
            return Some(cut);
        }

        None
    }
}

fn is_sentence_edge_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ','
            | '!'
            | '?'
            | ';'
            | ':'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '"'
            | '\''
            | '“'
            | '”'
            | '‘'
            | '’'
            | '«'
            | '»'
            | '…'
            | '—'
            | '–'
    )
}

/// Pure sentence-edge punctuation that may safely be ignored if redundant
/// across a seam. Operators (`-`, `*`, `+`, `/`, `=`), unit/quote marks
/// (`"`, `'`, `%`, `$`), and identifiers are NEVER discardable.
fn is_discardable_edge_punct(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
}

/// Normalized form used to decide whether two decoded words are the same word.
/// Folds case and strips ONLY outer sentence/quoting punctuation while keeping
/// leading dots before letters or digits (`.5` != `5`, `.env` != `env`),
/// internal decimals/slashes/apostrophes (`1.5`, `1/5`, `don't`), signs (`-5`),
/// and units/currency (`10%`, `$5`). Pure-punctuation/symbol tokens normalize
/// to empty so they never pad an anchor run.
fn normalize(word: &str) -> String {
    if !word.chars().any(char::is_alphanumeric) {
        return String::new();
    }
    let chars: Vec<char> = word.chars().collect();
    let mut start = 0;
    let mut end = chars.len();
    while start < end {
        let ch = chars[start];
        // Keep a leading dot before any digit or letter (`.5` != `5`, `.env` != `env`).
        if ch == '.' && start + 1 < end && chars[start + 1].is_alphanumeric() {
            break;
        }
        if is_sentence_edge_punct(ch) {
            start += 1;
        } else {
            break;
        }
    }
    while end > start {
        let ch = chars[end - 1];
        // Preserve attached unit marks (`10"`, `6'`, `10''`, `10”`, `6’`)
        // immediately following a digit.
        if ends_with_digit_attached_unit(&chars, start, end) {
            break;
        }
        if is_sentence_edge_punct(ch) {
            end -= 1;
        } else {
            break;
        }
    }
    chars[start..end]
        .iter()
        .copied()
        .flat_map(char::to_lowercase)
        .collect()
}

fn words_temporally_compatible(left: &Word, right: &Word) -> bool {
    (left.start_s - right.start_s).abs() <= PAIR_TIME_TOLERANCE_S
}

/// True when `chars[start..end]` ends with a digit-attached unit mark
/// (`10"`, `6'`, `10''`, `10”`, `6’`, `10’’`, `10″`, `6′`).
fn ends_with_digit_attached_unit(chars: &[char], start: usize, end: usize) -> bool {
    if end < start + 2 {
        return false;
    }
    let last = chars[end - 1];
    if matches!(last, '"' | '\'' | '”' | '’' | '″' | '′') && chars[end - 2].is_ascii_digit() {
        return true;
    }
    // Double ASCII/curly prime (`10''`, `10’’`) immediately after a digit.
    matches!(last, '\'' | '’')
        && end >= start + 3
        && chars[end - 2] == last
        && chars[end - 3].is_ascii_digit()
}

fn words_spans_overlap(left: &Word, right: &Word) -> bool {
    left.start_s <= right.end_s && right.start_s <= left.end_s
}

/// Longest contiguous run of equal, temporally compatible normalized words
/// between `tail` and `head`. Returns `(tail_index, head_index, length)`.
///
/// Tie-break: longer run > smaller total emission-time distance > seam-nearest
/// (`largest i`, then `smallest j`).
fn longest_common_run(
    tail_words: &[Word],
    tail: &[String],
    head_words: &[Word],
    head: &[String],
) -> (usize, usize, usize) {
    let mut best = (0_usize, 0_usize, 0_usize);
    let mut best_dist = f32::INFINITY;
    for (i, tail_word) in tail.iter().enumerate() {
        for (j, head_word) in head.iter().enumerate() {
            if tail_word != head_word
                || tail_word.is_empty()
                || !words_temporally_compatible(&tail_words[i], &head_words[j])
            {
                continue;
            }
            let mut length = 0;
            let mut dist = 0.0_f32;
            let mut overlap_pairs = 0_usize;
            while i + length < tail.len()
                && j + length < head.len()
                && tail[i + length] == head[j + length]
                && !tail[i + length].is_empty()
                && words_temporally_compatible(&tail_words[i + length], &head_words[j + length])
            {
                if words_spans_overlap(&tail_words[i + length], &head_words[j + length]) {
                    overlap_pairs += 1;
                }
                dist += (tail_words[i + length].start_s - head_words[j + length].start_s).abs();
                length += 1;
            }
            if length >= MIN_AGREEMENT_WORDS && overlap_pairs < MIN_AGREEMENT_WORDS {
                continue;
            }
            let better = match length.cmp(&best.2) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    length > 0
                        && (dist + 1e-4 < best_dist
                            || ((dist - best_dist).abs() <= 1e-4
                                && (i, std::cmp::Reverse(j)) > (best.0, std::cmp::Reverse(best.1))))
                }
            };
            if better {
                best = (i, j, length);
                best_dist = dist;
            }
        }
    }
    best
}

/// How a seam was resolved. Logged per session and asserted in tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeamOutcome {
    /// One of the two sides had no words inside the overlap, so the windows
    /// concatenate with nothing to reconcile. This is the normal result of a
    /// pause cut.
    EmptyOverlap,
    /// The windows agreed on a run of >=2 words with no unmatched whole words
    /// discarded from either side.
    Agreed { words: usize },
    /// No >=2-word run, but the overlap resolved cleanly via an exact
    /// suffix/prefix repeat with no competing words left behind.
    Repeated { words: usize },
    /// Competing or unmatched words remain across the overlap; callers with
    /// access to the full recording should fall back to a single-pass decode.
    Disagreed,
}

impl SeamOutcome {
    /// True when the seam could not be reconciled cleanly without risking
    /// dropped or duplicated speech, so the caller should run a full-recording
    /// decode instead of trusting the windowed merge.
    pub fn needs_full_redecode(self) -> bool {
        matches!(self, Self::Disagreed)
    }
}

fn is_closing_punct_only(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '”' | '’'))
}

/// Append `next` onto `merged`, attaching a markerless leading closing-punctuation
/// word (e.g. a window that started with bare `"."`) directly onto the last
/// kept word and coalescing identical punctuation.
fn append_with_seam_attachment(merged: &mut Vec<Word>, next: &[Word]) {
    let Some(first) = next.first() else {
        return;
    };
    if first.attached_to_previous && is_closing_punct_only(&first.text) {
        if let Some(last) = merged.last_mut() {
            if !last.text.ends_with(&first.text) {
                last.text.push_str(&first.text);
            }
            last.end_s = last.end_s.max(first.end_s);
            merged.extend_from_slice(&next[1..]);
            return;
        }
    }
    merged.extend_from_slice(next);
}

/// Trailing sentence punctuation only, stopping BEFORE any digit-attached
/// unit mark (`10"`, `6'`, `10''`, `10”`, `6’`) so `10".` reports `"."` and
/// `10"` reports `""` (preventing `set 10".` + `set 10" off` -> `set 10"" off`).
fn trailing_sentence_punct(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut start = chars.len();
    while start > 0 {
        let ch = chars[start - 1];
        if ends_with_digit_attached_unit(&chars, 0, start) {
            break;
        }
        if is_sentence_edge_punct(ch) {
            start -= 1;
        } else {
            break;
        }
    }
    chars[start..].iter().collect()
}

/// True when the leading token(s) of `next` cannot splice cleanly onto `merged`
/// (explicitly marked standalone closing punctuation like `we can. , Next` or
/// `, Next` after an empty window, markerless closing punctuation followed by
/// another closing punctuation token like `done. , Next`, conflicting
/// markerless closing punctuation like `done., Next`, or a markerless
/// lexical/numeric continuation fragment like `walking ed`).
fn has_invalid_seam_continuation(merged: &[Word], next: &[Word]) -> bool {
    let Some(first) = next.first() else {
        return false;
    };
    if is_closing_punct_only(&first.text) {
        if !first.attached_to_previous || merged.is_empty() {
            return true;
        }
        if let Some(last) = merged.last() {
            let last_punct = trailing_sentence_punct(&last.text);
            if !last_punct.is_empty() && last_punct != first.text {
                return true;
            }
        }
        if let Some(second) = next.get(1) {
            if is_closing_punct_only(&second.text) || second.attached_to_previous {
                return true;
            }
        }
    } else if first.attached_to_previous {
        return true;
    } else if first.text.chars().all(is_sentence_edge_punct) {
        if let Some(second) = next.get(1) {
            if is_closing_punct_only(&second.text) && !second.attached_to_previous {
                return true;
            }
        }
    }
    false
}

/// Result of attempting to reconcile trailing punctuation at a matched seam.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PunctDecision {
    Resolved,
    BorderlineDispute,
}

/// Reconcile trailing punctuation on a matched word touching the left window's
/// end using within-right-window continuation evidence and cut reason:
/// - Never strip a period at a `Pause` cut or across a long pause.
/// - Preserve terminal punctuation at end-of-utterance (`right_after_match.is_empty()`).
/// - Measure continuation gaps inside the RIGHT window (`next_word.start_s - right_word.end_s`)
///   so late right emission cannot create a false mid-sentence period.
/// - Require close continuation support before replacing a period with a comma,
///   and return `BorderlineDispute` when forced-cut windows disagree right near
///   the pause threshold so full decoding resolves it cleanly.
fn adopt_continuation_punctuation(
    left_word: &mut Word,
    right_word: &Word,
    right_after_match: &[Word],
    cut_info: Option<SeamCut>,
) -> PunctDecision {
    let left_punct = trailing_sentence_punct(&left_word.text);
    let right_punct = trailing_sentence_punct(&right_word.text);
    if left_punct == right_punct {
        return PunctDecision::Resolved;
    }

    let forced_cut_touched = match cut_info {
        Some(SeamCut {
            reason: CutReason::Pause,
            ..
        }) => false,
        Some(SeamCut {
            reason: CutReason::Forced,
            left_end_s,
        }) => (left_end_s - left_word.end_s) <= 0.40,
        None => true,
    };

    // End of input: adopt terminal punctuation whenever left was cut bare and
    // this was not a pause cut (`"we can"` + `"we can."` -> `"we can."`),
    // regardless of how far earlier in the window the final word ended.
    let Some(next_word) = right_after_match.first() else {
        if left_punct.is_empty()
            && right_punct.ends_with(['.', '?', '!'])
            && !matches!(
                cut_info,
                Some(SeamCut {
                    reason: CutReason::Pause,
                    ..
                })
            )
        {
            left_word.text.push_str(&right_punct);
        }
        return PunctDecision::Resolved;
    };

    let right_gap_s = next_word.start_s - right_word.end_s;
    let next_first_alpha = next_word.text.chars().find(|c| c.is_alphabetic());
    let next_starts_upper = next_first_alpha.is_some_and(char::is_uppercase);
    let next_starts_lower = next_first_alpha.is_some_and(char::is_lowercase);

    // Case 1: left was cut bare (no trailing punctuation) and right has
    // terminal punctuation followed by a capitalized sentence, OR right has a
    // close comma right at an explicit forced cut.
    let explicit_forced_cut = matches!(
        cut_info,
        Some(SeamCut {
            reason: CutReason::Forced,
            ..
        })
    );
    if left_punct.is_empty() && !right_punct.is_empty() && forced_cut_touched {
        let right_is_terminal = right_punct.ends_with(['.', '?', '!']);
        if (right_is_terminal && next_starts_upper)
            || (explicit_forced_cut && right_punct == "," && right_gap_s <= 0.60)
        {
            left_word.text.push_str(&right_punct);
        }
        return PunctDecision::Resolved;
    }

    // Case 2: left has a period right at a forced cut while right drops it or
    // replaces it with non-terminal punctuation (e.g. `,`).
    if left_word.text.ends_with('.') && !right_word.text.ends_with('.') && forced_cut_touched {
        if !right_punct.is_empty() {
            // Require close continuation support before replacing `.` with `,`
            // (so a 2.7 s pause before `Next` keeps the supported `.`).
            if right_gap_s <= 0.80 {
                let stem = left_word.text.trim_end_matches('.');
                if !stem.is_empty() {
                    left_word.text = format!("{stem}{right_punct}");
                }
            }
            return PunctDecision::Resolved;
        }
        if next_starts_lower {
            if right_gap_s <= 0.55 {
                let stem = left_word.text.trim_end_matches('.');
                if !stem.is_empty() {
                    left_word.text = stem.to_string();
                }
                return PunctDecision::Resolved;
            }
            if right_gap_s <= 0.90 {
                return PunctDecision::BorderlineDispute;
            }
        }
    }
    PunctDecision::Resolved
}

/// True if `words` contains ANY non-discardable token (any lexical word OR
/// standalone operator/unit/quote mark such as `-`, `*`, `"`, `%`, `$`).
/// Only pure redundant sentence punctuation (`. , ! ? ; :`) may be discarded.
fn has_non_discardable_word(words: &[Word]) -> bool {
    words.iter().any(|w| !is_discardable_edge_punct(&w.text))
}

/// True when `next` starts right after `prev` (within `ECHO_CHECK_HORIZON_S`)
/// with ANY prefix (1..=N words) repeating `prev`'s trailing words, indicating
/// a delayed acoustic echo across the cut that should trigger full redecode
/// rather than committing an `EmptyOverlap` duplication (`"and the And the height"`,
/// `"we can do it We can do it"`).
fn has_near_seam_echo(prev: &[Word], next: &[Word], prev_end_s: f32) -> bool {
    let Some(first_next) = next.first() else {
        return false;
    };
    if first_next.start_s - prev_end_s > ECHO_CHECK_HORIZON_S {
        return false;
    }
    let max_k = prev.len().min(next.len());
    for k in (1..=max_k).rev() {
        let matches = prev[prev.len() - k..]
            .iter()
            .zip(next[..k].iter())
            .all(|(l, r)| {
                let ln = normalize(&l.text);
                !ln.is_empty() && ln == normalize(&r.text)
            });
        if matches {
            return true;
        }
    }
    false
}

/// Join `next` onto `prev`, where the two windows share the audio from
/// `overlap_start_s` to the end of `prev`.
pub fn merge_words(prev: &[Word], next: &[Word], overlap_start_s: f32) -> (Vec<Word>, SeamOutcome) {
    merge_words_at_cut(prev, next, overlap_start_s, None)
}

/// Cut-aware variant of [`merge_words`] carrying the preceding window's cut
/// reason and end timestamp for accurate seam punctuation reconciliation.
pub fn merge_words_at_cut(
    prev: &[Word],
    next: &[Word],
    overlap_start_s: f32,
    cut_info: Option<SeamCut>,
) -> (Vec<Word>, SeamOutcome) {
    if prev.is_empty() {
        // Distinguish a genuine first window (`overlap_start_s == 0 && cut_info.is_none()`)
        // from an empty preceding window whose next window opens with a markerless
        // fragment (`ed now`) or standalone closing punctuation (`, Next`) —
        // request full decoding for the latter.
        if (overlap_start_s > 0.0 || cut_info.is_some())
            && has_invalid_seam_continuation(&[], next)
        {
            return (next.to_vec(), SeamOutcome::Disagreed);
        }
        return (next.to_vec(), SeamOutcome::EmptyOverlap);
    }
    if next.is_empty() {
        return (prev.to_vec(), SeamOutcome::EmptyOverlap);
    }

    let prev_end_s = prev
        .iter()
        .map(|word| word.end_s)
        .fold(f32::NEG_INFINITY, f32::max);
    let overlap_end_s = match cut_info {
        Some(SeamCut { left_end_s, .. }) => prev_end_s.max(left_end_s),
        None => prev_end_s,
    };

    let tail_start = prev
        .iter()
        .position(|word| word.end_s > overlap_start_s - FRAME_TOLERANCE_S)
        .unwrap_or(prev.len());
    let head_len = next
        .iter()
        .position(|word| word.start_s >= overlap_end_s + FRAME_TOLERANCE_S)
        .unwrap_or(next.len());

    if tail_start == prev.len() || head_len == 0 {
        // Detect markerless fragments, standalone/conflicting closing
        // punctuation (`done., Next`, `done. , Next`, `walking ed now`,
        // `take 1 .5 mg`), and near-seam delayed echoes (`and the And the height`,
        // 4+ word repeats) and request full decoding instead of committing an
        // unverified splice.
        let mut merged = prev.to_vec();
        let bad_continuation = has_invalid_seam_continuation(&merged, next);
        let near_echo = has_near_seam_echo(prev, next, prev_end_s);
        append_with_seam_attachment(&mut merged, next);
        if bad_continuation || near_echo {
            return (merged, SeamOutcome::Disagreed);
        }
        return (merged, SeamOutcome::EmptyOverlap);
    }

    let tail_words = &prev[tail_start..];
    let head_words = &next[..head_len];
    let tail: Vec<String> = tail_words.iter().map(|word| normalize(&word.text)).collect();
    let head: Vec<String> = head_words.iter().map(|word| normalize(&word.text)).collect();
    let (i, j, length) = longest_common_run(tail_words, &tail, head_words, &head);
    if length >= MIN_AGREEMENT_WORDS {
        let left_match_end = tail_start + i + length;
        let discarded_left = &prev[left_match_end..];
        let discarded_right = &next[..j];
        // Also ensure right didn't decode an extra unmatched overlap word or
        // symbol (e.g. `not`, `%`, split `. 3`) inside left's emitted time
        // range right after the matched run.
        let unmatched_right_in_overlap: Vec<&Word> = next[j + length..head_len]
            .iter()
            .filter(|w| w.start_s < prev_end_s + FRAME_TOLERANCE_S)
            .collect();
        let has_extra_overlap_right = unmatched_right_in_overlap
            .iter()
            .any(|w| !is_discardable_edge_punct(&w.text) || w.text == ".");
        if discarded_left.len() <= 1
            && !has_non_discardable_word(discarded_left)
            && !has_non_discardable_word(discarded_right)
            && !has_extra_overlap_right
        {
            let mut merged = prev[..left_match_end].to_vec();
            let right_after_match = &next[j + length..];
            let mut punct_decision = PunctDecision::Resolved;
            if let Some(last_kept) = merged.last_mut() {
                // If `prev` emitted a standalone trailing sentence-punctuation
                // token immediately after the matched word (`["we", "can", "."]`),
                // fold it onto `last_kept` before reconciling against `right`
                // so terminal punctuation present on both sides never vanishes.
                if let [punct_word] = discarded_left {
                    if is_closing_punct_only(&punct_word.text)
                        && trailing_sentence_punct(&last_kept.text).is_empty()
                    {
                        last_kept.text.push_str(&punct_word.text);
                        last_kept.end_s = last_kept.end_s.max(punct_word.end_s);
                    }
                }
                punct_decision = adopt_continuation_punctuation(
                    last_kept,
                    &next[j + length - 1],
                    right_after_match,
                    cut_info,
                );
            }
            let bad_continuation = has_invalid_seam_continuation(&merged, right_after_match);
            append_with_seam_attachment(&mut merged, right_after_match);
            if punct_decision == PunctDecision::BorderlineDispute || bad_continuation {
                return (merged, SeamOutcome::Disagreed);
            }
            return (merged, SeamOutcome::Agreed { words: length });
        }
    }

    let repeat_tail_start = prev
        .iter()
        .position(|word| word.end_s > overlap_start_s.min(next[0].start_s) - FRAME_TOLERANCE_S)
        .unwrap_or(tail_start);
    let repeated = leading_repeat(&prev[repeat_tail_start..], &next[..head_len]);
    let mut merged = prev.to_vec();
    if repeated > 0 {
        let right_after_repeat = &next[repeated..];
        let mut punct_decision = PunctDecision::Resolved;
        if let Some(last_kept) = merged.last_mut() {
            punct_decision = adopt_continuation_punctuation(
                last_kept,
                &next[repeated - 1],
                right_after_repeat,
                cut_info,
            );
        }
        let bad_continuation = has_invalid_seam_continuation(&merged, right_after_repeat);
        append_with_seam_attachment(&mut merged, right_after_repeat);
        let overlap_with_next_start = prev
            .iter()
            .position(|word| word.end_s > next[0].start_s - FRAME_TOLERANCE_S)
            .unwrap_or(prev.len());
        let overlap_tail_words = &prev[overlap_with_next_start..];
        let unmatched_tail = if repeated < overlap_tail_words.len() {
            &overlap_tail_words[..overlap_tail_words.len() - repeated]
        } else {
            &[]
        };
        let unmatched_head = &next[repeated..head_len];
        let has_extra_overlap_head = unmatched_head.iter().any(|w| {
            w.start_s < prev_end_s + FRAME_TOLERANCE_S
                && (!is_discardable_edge_punct(&w.text) || w.text == ".")
        });
        if !has_non_discardable_word(unmatched_tail)
            && !has_extra_overlap_head
            && punct_decision == PunctDecision::Resolved
            && !bad_continuation
        {
            return (merged, SeamOutcome::Repeated { words: repeated });
        }
    } else {
        append_with_seam_attachment(&mut merged, next);
    }
    (merged, SeamOutcome::Disagreed)
}

/// How many leading words of `next_head` repeat the trailing words of `kept_tail`,
/// bounded to the overlap region and requiring each paired word to describe the
/// same audio interval. For an isolated 1-word repeat, require the two spans to
/// actually overlap (within 40 ms half-frame slack) so disjoint short repeats
/// like `go@5.600..5.680` vs `go@5.476..5.556` never collapse.
fn leading_repeat(kept_tail: &[Word], next_head: &[Word]) -> usize {
    let limit = kept_tail.len().min(next_head.len());
    for count in (1..=limit).rev() {
        let mut overlap_pairs = 0_usize;
        let matches = kept_tail[kept_tail.len() - count..]
            .iter()
            .zip(next_head[..count].iter())
            .all(|(left, right)| {
                let left_norm = normalize(&left.text);
                if left_norm.is_empty()
                    || left_norm != normalize(&right.text)
                    || !words_temporally_compatible(left, right)
                {
                    return false;
                }
                if words_spans_overlap(left, right) {
                    overlap_pairs += 1;
                }
                true
            });
        let required_overlaps = count.min(MIN_AGREEMENT_WORDS);
        if matches && overlap_pairs >= required_overlaps {
            return count;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::endpointing::WINDOW_SAMPLES;

    const FRAME: u64 = WINDOW_SAMPLES as u64;

    fn words(spec: &[(&str, f32, f32)]) -> Vec<Word> {
        spec.iter()
            .map(|(text, start, end)| Word::new(*text, *start, *end))
            .collect()
    }

    fn texts(words: &[Word]) -> Vec<&str> {
        words.iter().map(|word| word.text.as_str()).collect()
    }

    #[test]
    fn tokens_group_into_words_and_render_back_to_the_transcript() {
        // Pieces as the worker emits them: the tokenizer's word-start marker
        // has already become a leading space, and punctuation carries none.
        let tokens = [
            TokenSpan {
                text: " Hello".to_string(),
                start_s: 0.08,
                end_s: 0.16,
            },
            TokenSpan {
                text: " there".to_string(),
                start_s: 0.24,
                end_s: 0.32,
            },
            TokenSpan {
                text: ",".to_string(),
                start_s: 0.32,
                end_s: 0.40,
            },
            TokenSpan {
                text: " friend".to_string(),
                start_s: 0.48,
                end_s: 0.56,
            },
            TokenSpan {
                text: ".".to_string(),
                start_s: 0.56,
                end_s: 0.64,
            },
        ];
        let words = words_from_tokens(&tokens, 2.0);
        assert_eq!(texts(&words), ["Hello", "there,", "friend."]);
        assert_eq!(words_to_text(&words), "Hello there, friend.");
        // Offsets land on the recording's timeline, not the window's.
        assert!((words[0].start_s - 2.08).abs() < 1e-5);
        assert!((words[2].end_s - 2.64).abs() < 1e-5);
    }

    #[test]
    fn a_bare_word_start_marker_opens_the_next_word() {
        // The model spells numbers as a lone word-start marker followed by
        // digit pieces. Dropping the marker for having no letters glued the
        // digits onto the previous word ("for30").
        let tokens = [
            TokenSpan {
                text: " for".to_string(),
                start_s: 0.0,
                end_s: 0.08,
            },
            TokenSpan {
                text: " ".to_string(),
                start_s: 0.08,
                end_s: 0.16,
            },
            TokenSpan {
                text: "3".to_string(),
                start_s: 0.16,
                end_s: 0.24,
            },
            TokenSpan {
                text: "0".to_string(),
                start_s: 0.24,
                end_s: 0.32,
            },
            TokenSpan {
                text: " iterations".to_string(),
                start_s: 0.4,
                end_s: 0.48,
            },
        ];
        let words = words_from_tokens(&tokens, 0.0);
        assert_eq!(texts(&words), ["for", "30", "iterations"]);
        assert_eq!(words_to_text(&words), "for 30 iterations");
        // The digits' span is the digits', not the marker's.
        assert!((words[1].start_s - 0.16).abs() < 1e-6);
    }

    #[test]
    fn a_window_whose_first_token_carries_no_marker_still_opens_a_word() {
        let tokens = [
            TokenSpan {
                text: "lengths".to_string(),
                start_s: 0.0,
                end_s: 0.08,
            },
            TokenSpan {
                text: ",".to_string(),
                start_s: 0.08,
                end_s: 0.16,
            },
        ];
        let words = words_from_tokens(&tokens, 0.0);
        assert_eq!(texts(&words), ["lengths,"]);
    }

    #[test]
    fn empty_overlap_concatenates() {
        // A pause cut: the shared audio is silence, so neither window put a
        // word in it and there is nothing to reconcile.
        let prev = words(&[("first", 0.0, 0.5), ("half", 0.6, 1.0)]);
        let next = words(&[("second", 2.0, 2.5), ("half", 2.6, 3.0)]);
        let (merged, outcome) = merge_words(&prev, &next, 1.8);
        assert_eq!(outcome, SeamOutcome::EmptyOverlap);
        assert_eq!(texts(&merged), ["first", "half", "second", "half"]);
    }

    #[test]
    fn agreement_splices_once_and_keeps_both_sides_whole() {
        // A forced cut with 1.5 s of overlap. Both windows decoded "over the
        // lazy"; the merge must emit it exactly once and lose nothing.
        let prev = words(&[
            ("quick", 3.0, 3.3),
            ("brown", 3.4, 3.7),
            ("fox", 3.8, 4.1),
            ("jumps", 4.2, 4.6),
            ("over", 4.7, 5.0),
            ("the", 5.1, 5.3),
            ("lazy", 5.4, 5.8),
        ]);
        let next = words(&[
            ("over", 4.75, 5.05),
            ("the", 5.15, 5.35),
            ("lazy", 5.45, 5.85),
            ("dog", 6.0, 6.4),
            ("today", 6.5, 6.9),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 4.3);
        assert_eq!(outcome, SeamOutcome::Agreed { words: 3 });
        assert_eq!(
            texts(&merged),
            ["quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "today"]
        );
    }

    #[test]
    fn one_matching_word_is_reconciled_by_the_fallback_not_by_a_splice() {
        // A single shared word used to be accepted as agreement when the
        // overlap held only one word. It is not: one word matches by chance
        // far too easily, and splicing on the wrong occurrence loses speech.
        // The fallback handles it instead, and handles it correctly — the
        // duplicate "report" appears once, and nothing else moves.
        //
        // Matching is still on letters only: the two windows stamp the word a
        // frame apart and disagree on casing and trailing punctuation.
        let prev = words(&[("Ready", 3.0, 3.3), ("the", 3.4, 3.6), ("Report", 3.7, 4.1)]);
        let next = words(&[
            ("report,", 3.78, 4.18),
            ("please", 4.3, 4.7),
            ("send", 4.8, 5.1),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 3.5);
        assert_eq!(outcome, SeamOutcome::Repeated { words: 1 });
        assert!(!outcome.needs_full_redecode());
        // The earlier window's copy is kept and the later window's repeat of it
        // is skipped, so the word appears exactly once and the rest of `next`
        // follows untouched.
        assert_eq!(texts(&merged), ["Ready", "the", "Report", "please", "send"]);
    }

    #[test]
    fn a_repeated_phrase_splices_at_the_occurrence_nearest_the_seam() {
        // `prev` is truncated on its right, so its last "very good" is the one
        // the following window is describing. Splicing at the first repetition
        // instead silently deletes the second.
        let prev = words(&[
            ("x", 3.0, 3.2),
            ("very", 3.3, 3.5),
            ("good", 3.6, 3.8),
            ("very", 3.9, 4.1),
            ("good", 4.2, 4.4),
        ]);
        let next = words(&[
            ("very", 3.95, 4.15),
            ("good", 4.25, 4.45),
            ("news", 4.6, 4.9),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 3.1);
        assert_eq!(outcome, SeamOutcome::Agreed { words: 2 });
        assert_eq!(
            texts(&merged),
            ["x", "very", "good", "very", "good", "news"]
        );
    }

    #[test]
    fn a_repeated_phrase_in_the_later_window_is_not_emitted_twice() {
        // The mirror: `next` is truncated on its left, so its *first* "very
        // good" is the one adjacent to the seam. Matching the second one would
        // emit the phrase twice.
        let prev = words(&[("x", 3.0, 3.2), ("very", 3.3, 3.5), ("good", 3.6, 3.8)]);
        let next = words(&[
            ("very", 3.35, 3.55),
            ("good", 3.65, 3.85),
            ("very", 3.95, 4.15),
            ("good", 4.25, 4.45),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 3.1);
        assert_eq!(outcome, SeamOutcome::Agreed { words: 2 });
        assert_eq!(texts(&merged), ["x", "very", "good", "very", "good"]);
    }

    #[test]
    fn a_doubled_function_word_neither_duplicates_nor_disappears() {
        // "the the" is a real thing a speaker says and a real thing the model
        // emits. Both copies must survive exactly once.
        let prev = words(&[("said", 3.0, 3.3), ("the", 3.4, 3.6), ("the", 3.7, 3.9)]);
        let next = words(&[("the", 3.45, 3.65), ("the", 3.75, 3.95), ("end", 4.1, 4.4)]);
        let (merged, outcome) = merge_words(&prev, &next, 3.2);
        assert_eq!(outcome, SeamOutcome::Agreed { words: 2 });
        assert_eq!(texts(&merged), ["said", "the", "the", "end"]);
    }

    #[test]
    fn the_fallback_keeps_a_word_the_later_window_stamped_early() {
        // RNNT emission lags the acoustics by a variable amount, so a word only
        // the later window heard can carry a timestamp before the last word
        // kept from the earlier one. Filtering `next` by timestamp deleted it.
        // Nothing here matches by text, so nothing may be dropped.
        let prev = words(&[("alpha", 0.5, 1.0), ("bravo", 1.2, 1.7)]);
        let next = words(&[("charlie", 1.5, 1.9), ("delta", 2.0, 2.4)]);
        let (merged, outcome) = merge_words(&prev, &next, 1.1);
        assert_eq!(outcome, SeamOutcome::Disagreed);
        assert_eq!(texts(&merged), ["alpha", "bravo", "charlie", "delta"]);
    }

    #[test]
    fn the_fallback_drops_a_repeated_phrase_whole() {
        // What the fallback may remove is an exact repeat of what `prev` just
        // ended with, and it removes the whole run rather than one word.
        let prev = words(&[("open", 0.5, 0.9), ("the", 1.0, 1.2), ("door", 1.3, 1.7)]);
        let next = words(&[
            ("the", 1.15, 1.35),
            ("door", 1.45, 1.85),
            ("quickly", 2.0, 2.5),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 1.6);
        assert_eq!(outcome, SeamOutcome::Repeated { words: 2 });
        assert!(!outcome.needs_full_redecode());
        assert_eq!(texts(&merged), ["open", "the", "door", "quickly"]);
    }

    #[test]
    fn punctuation_only_words_never_pad_an_agreement_run() {
        // A token that normalizes to nothing matches any other such token.
        // Letting one extend a run would splice on evidence that is not there.
        let prev = words(&[("alpha", 3.0, 3.3), ("--", 3.4, 3.5), ("bravo", 3.6, 3.9)]);
        let next = words(&[
            ("--", 3.45, 3.55),
            ("charlie", 3.7, 4.0),
            ("delta", 4.1, 4.4),
        ]);
        let (_, outcome) = merge_words(&prev, &next, 3.2);
        assert_eq!(outcome, SeamOutcome::Disagreed);
    }

    #[test]
    fn disagreement_keeps_both_sides_whole() {
        // Two windows overlap in time but share no word. A disagreement is not
        // evidence that either side is wrong, so neither loses anything.
        let prev = words(&[
            ("alpha", 0.5, 1.0),
            ("bravo", 1.2, 1.7),
            ("charlie", 2.2, 2.7),
        ]);
        let next = words(&[("delta", 2.3, 2.8), ("echo", 3.0, 3.5)]);
        let (merged, outcome) = merge_words(&prev, &next, 2.0);
        assert_eq!(outcome, SeamOutcome::Disagreed);
        assert_eq!(
            texts(&merged),
            ["alpha", "bravo", "charlie", "delta", "echo"]
        );
    }

    #[test]
    fn a_lone_shared_function_word_is_not_treated_as_agreement() {
        // "the" appearing in both windows is chance, not agreement, so the
        // merge must not splice on it while longer evidence is available.
        let prev = words(&[("send", 3.0, 3.3), ("the", 3.4, 3.6), ("invoice", 3.7, 4.2)]);
        let next = words(&[
            ("returned", 3.75, 4.2),
            ("the", 4.3, 4.5),
            ("package", 4.6, 5.1),
        ]);
        let (_, outcome) = merge_words(&prev, &next, 3.5);
        assert_eq!(outcome, SeamOutcome::Disagreed);
    }

    #[test]
    fn an_empty_window_never_loses_the_other_side() {
        let spoken = words(&[("only", 0.0, 0.4), ("window", 0.5, 1.0)]);
        let (merged, outcome) = merge_words(&[], &spoken, 0.0);
        assert_eq!(outcome, SeamOutcome::EmptyOverlap);
        assert_eq!(texts(&merged), ["only", "window"]);
        let (merged, outcome) = merge_words(&spoken, &[], 0.5);
        assert_eq!(outcome, SeamOutcome::EmptyOverlap);
        assert_eq!(texts(&merged), ["only", "window"]);
    }

    #[test]
    fn a_pause_cuts_the_window_and_hands_the_silence_to_the_next_one() {
        let config = HoldWindowConfig {
            enabled: true,
            min_seconds: 1.0,
            max_seconds: 100.0,
        };
        let mut planner = WindowPlanner::new(config, FRAME);
        // 2 s of speech, then silence until the pause window confirms.
        let speech_frames = (2.0 * SAMPLE_RATE as f32 / FRAME as f32) as u64;
        for _ in 0..speech_frames {
            assert!(planner.observe_frame(true).is_none());
        }
        let mut cut = None;
        for _ in 0..crate::endpointing::confirmation_windows(PAUSE_CONFIRMATION_MS) {
            if let Some(found) = planner.observe_frame(false) {
                cut = Some(found);
                break;
            }
        }
        let cut = cut.expect("a 2 s utterance followed by silence must close a window");
        assert_eq!(cut.reason, CutReason::Pause);
        assert_eq!(cut.start, 0);
        // The window keeps the confirmation silence; the next window rewinds to
        // where that silence began.
        assert_eq!(cut.next_start, speech_frames * FRAME);
        assert!(cut.next_start < cut.end);
        assert_eq!(planner.open_window_start(), cut.next_start);
    }

    #[test]
    fn a_pause_before_the_minimum_does_not_cut() {
        let config = HoldWindowConfig {
            enabled: true,
            min_seconds: 3.0,
            max_seconds: 100.0,
        };
        let mut planner = WindowPlanner::new(config, FRAME);
        for _ in 0..30 {
            assert!(planner.observe_frame(true).is_none());
        }
        for _ in 0..200 {
            assert!(
                planner.observe_frame(false).is_none(),
                "under a second of speech is not worth its own window"
            );
        }
    }

    #[test]
    fn unbroken_speech_is_cut_at_the_cap_with_an_overlap() {
        let config = HoldWindowConfig {
            enabled: true,
            min_seconds: 3.0,
            max_seconds: 6.0,
        };
        let mut planner = WindowPlanner::new(config, FRAME);
        let mut cut = None;
        for _ in 0..1_000 {
            if let Some(found) = planner.observe_frame(true) {
                cut = Some(found);
                break;
            }
        }
        let cut = cut.expect("speech with no pause must still be cut at the cap");
        assert_eq!(cut.reason, CutReason::Forced);
        assert_eq!(cut.start, 0);
        assert!(cut.end >= seconds_to_samples(6.0));
        assert!(cut.end - cut.next_start == seconds_to_samples(FORCED_CUT_OVERLAP_S));
        assert_eq!(planner.open_window_start(), cut.next_start);
    }

    #[test]
    fn the_shipping_default_never_cuts_at_a_pause() {
        // min == max leaves the length cap to win every race. A short
        // utterance with a pause in it must come out as one window: splitting
        // one is what cost 1.09 points of gold WER. See ADR-0032.
        let mut planner = WindowPlanner::new(HoldWindowConfig::default(), FRAME);
        let mut reasons = Vec::new();
        for frame in 0..2_000_u64 {
            let detected = (frame / 60) % 3 != 2;
            if let Some(cut) = planner.observe_frame(detected) {
                reasons.push(cut.reason);
            }
        }
        assert!(!reasons.is_empty(), "the cap must still close windows");
        assert!(
            reasons.iter().all(|reason| *reason == CutReason::Forced),
            "default config cut at a pause: {reasons:?}"
        );
    }

    #[test]
    fn windows_tile_the_recording_with_no_gap() {
        // Whatever the mix of pause and forced cuts, each window must start
        // where the previous one's overlap begins — a gap would silently drop
        // audio, which no merge could recover.
        let mut planner = WindowPlanner::new(
            HoldWindowConfig {
                min_seconds: 3.0,
                ..HoldWindowConfig::default()
            },
            FRAME,
        );
        let mut expected_start = 0_u64;
        let mut cuts = 0;
        for frame in 0..2_000_u64 {
            // Speak in bursts with pauses between them.
            let detected = (frame / 60) % 3 != 2;
            if let Some(cut) = planner.observe_frame(detected) {
                assert_eq!(cut.start, expected_start, "window {cuts} skipped audio");
                assert!(cut.next_start <= cut.end);
                expected_start = cut.next_start;
                cuts += 1;
            }
        }
        assert!(cuts > 0, "a minute of bursty speech must produce cuts");
        assert_eq!(planner.open_window_start(), expected_start);
    }

    #[test]
    fn a_configuration_that_cannot_tile_is_rejected() {
        assert!(HoldWindowConfig::default().validate().is_ok());
        assert!(HoldWindowConfig {
            max_seconds: 1.0,
            ..HoldWindowConfig::default()
        }
        .validate()
        .is_err());
        assert!(HoldWindowConfig {
            min_seconds: 0.5,
            max_seconds: FORCED_CUT_OVERLAP_S,
            ..HoldWindowConfig::default()
        }
        .validate()
        .is_err());
        assert!(HoldWindowConfig {
            min_seconds: 0.0,
            ..HoldWindowConfig::default()
        }
        .validate()
        .is_err());
        // Off is always a legal configuration; the numbers beside it are then
        // never read.
        assert!(HoldWindowConfig {
            enabled: false,
            min_seconds: 0.0,
            max_seconds: 0.0,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn a_window_longer_than_the_encoder_window_is_rejected() {
        // The boundary itself is legal: one window, one encoder dispatch.
        assert!(HoldWindowConfig {
            min_seconds: MAX_WINDOW_SECONDS,
            max_seconds: MAX_WINDOW_SECONDS,
            ..HoldWindowConfig::default()
        }
        .validate()
        .is_ok());
        let too_long = HoldWindowConfig {
            min_seconds: 6.0,
            max_seconds: MAX_WINDOW_SECONDS + 0.01,
            ..HoldWindowConfig::default()
        }
        .validate()
        .expect_err("a window past the encoder window must be rejected");
        assert!(
            too_long.contains("encoder window"),
            "message should name the cap, got {too_long}"
        );
        // Disabled still short-circuits ahead of the cap.
        assert!(HoldWindowConfig {
            enabled: false,
            min_seconds: 6.0,
            max_seconds: 3600.0,
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn h1_shared_phrase_does_not_erase_unmatched_trailing_word() {
        // "we can not" + "we can go" must NOT silently splice away "not" as Agreed.
        let prev = words(&[("we", 4.5, 4.7), ("can", 4.8, 5.0), ("not", 5.1, 5.3)]);
        let next = words(&[("we", 4.55, 4.75), ("can", 4.85, 5.05), ("go", 5.5, 5.8)]);
        let (merged, outcome) = merge_words(&prev, &next, 4.5);
        assert_eq!(outcome, SeamOutcome::Disagreed);
        assert!(outcome.needs_full_redecode());
        assert!(texts(&merged).contains(&"not"));
    }

    #[test]
    fn h2_leading_repeat_never_deletes_phrase_outside_overlap() {
        // "go now" at 3.68..4.0 s is outside the overlap with "go now" at 6.0..6.4 s.
        let prev = words(&[("go", 3.68, 3.90), ("now", 3.95, 4.20)]);
        let next = words(&[
            ("go", 6.00, 6.20),
            ("now", 6.25, 6.45),
            ("please", 6.50, 6.80),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 4.5);
        assert_eq!(outcome, SeamOutcome::EmptyOverlap);
        assert_eq!(texts(&merged), ["go", "now", "go", "now", "please"]);

        // Even when another word enters the overlap window, a distant earlier
        // "go now" cannot match a much later "go now".
        let prev2 = words(&[
            ("alpha", 3.4, 3.6),
            ("go", 3.68, 3.90),
            ("now", 4.55, 4.75),
        ]);
        let next2 = words(&[
            ("go", 4.70, 4.90),
            ("now", 6.35, 6.55),
            ("please", 6.60, 6.90),
        ]);
        let (merged2, _) = merge_words(&prev2, &next2, 4.5);
        assert_eq!(texts(&merged2), ["alpha", "go", "now", "go", "now", "please"]);
    }

    #[test]
    fn h3_distinct_numbers_and_units_do_not_compare_equal() {
        assert_ne!(normalize("1.5"), normalize("15"));
        assert_ne!(normalize("10%"), normalize("10"));
        assert_ne!(normalize("$5"), normalize("5"));
        assert_ne!(normalize("-5"), normalize("5"));
        assert_ne!(normalize("1/5"), normalize("15"));
        // Sentence-edge punctuation still strips cleanly.
        assert_eq!(normalize("1.5."), normalize("1.5"));
        assert_eq!(normalize("10%,"), normalize("10%"));

        // "five 10" + "10% off" must not collapse "10%" into "10".
        let prev = words(&[("five", 4.5, 4.7), ("10", 4.8, 5.0)]);
        let next = words(&[("10%", 4.85, 5.05), ("off", 5.2, 5.5)]);
        let (merged, outcome) = merge_words(&prev, &next, 4.5);
        assert_eq!(outcome, SeamOutcome::Disagreed);
        assert!(texts(&merged).contains(&"10%"));
    }

    #[test]
    fn h4_forced_cut_adopts_continuation_punctuation_instead_of_mid_sentence_period() {
        let prev = words(&[
            ("they", 4.5, 4.7),
            ("were", 4.8, 5.0),
            ("invited.", 5.1, 5.5),
        ]);
        let next = words(&[
            ("were", 4.82, 5.02),
            ("invited", 5.12, 5.52),
            ("the", 5.6, 5.8),
            ("English", 5.9, 6.3),
        ]);
        let (merged, outcome) = merge_words(&prev, &next, 4.5);
        assert_eq!(outcome, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&merged), "they were invited the English");
    }

    #[test]
    fn h5_disputed_seam_flags_full_redecode() {
        let prev = words(&[("Then", 4.5, 4.7), ("at", 4.8, 5.0), ("right", 5.1, 5.4)]);
        let next = words(&[("Then", 4.52, 4.72), ("it", 4.82, 5.02), ("writes", 5.12, 5.42)]);
        let (_, outcome) = merge_words(&prev, &next, 4.5);
        assert_eq!(outcome, SeamOutcome::Disagreed);
        assert!(outcome.needs_full_redecode());
    }

    #[test]
    fn h6_markerless_leading_punctuation_attaches_to_previous_word() {
        let prev = words_from_tokens(
            &[TokenSpan {
                text: " done".to_string(),
                start_s: 0.5,
                end_s: 0.9,
            }],
            0.0,
        );
        let next = words_from_tokens(
            &[
                TokenSpan {
                    text: ".".to_string(),
                    start_s: 0.1,
                    end_s: 0.18,
                },
                TokenSpan {
                    text: " Next".to_string(),
                    start_s: 0.4,
                    end_s: 0.8,
                },
            ],
            1.5,
        );
        let (merged, outcome) = merge_words(&prev, &next, 1.5);
        assert_eq!(outcome, SeamOutcome::EmptyOverlap);
        assert_eq!(words_to_text(&merged), "done. Next");

        // Identical punctuation at the seam coalesces instead of producing "done..".
        let prev_punct = words(&[("done.", 0.5, 0.9)]);
        let (merged2, _) = merge_words(&prev_punct, &next, 1.5);
        assert_eq!(words_to_text(&merged2), "done. Next");

        // A real standalone word-start marker before punctuation stays separate.
        let marked_next = words_from_tokens(
            &[
                TokenSpan {
                    text: " ".to_string(),
                    start_s: 0.05,
                    end_s: 0.1,
                },
                TokenSpan {
                    text: ".".to_string(),
                    start_s: 0.1,
                    end_s: 0.18,
                },
                TokenSpan {
                    text: " Next".to_string(),
                    start_s: 0.4,
                    end_s: 0.8,
                },
            ],
            1.5,
        );
        assert!(!marked_next[0].attached_to_previous);
    }

    #[test]
    fn j1_one_frame_boundary_offset_deduplicates_seam_word() {
        let prev = words(&[("ready", 3.5, 3.8), ("go", 3.84, 4.00)]);
        let next = words(&[("go", 4.00, 4.16), ("now", 4.24, 4.50)]);
        let (merged, outcome) = merge_words(&prev, &next, 3.5);
        assert_eq!(outcome, SeamOutcome::Repeated { words: 1 });
        assert_eq!(words_to_text(&merged), "ready go now");
    }

    #[test]
    fn h3_leading_decimals_and_standalone_symbols_stay_distinct() {
        assert_ne!(normalize("5"), normalize(".5"));
        // hold-05 & hold-06: "5" vs ".5 mm" must disagree and force full decode.
        let (_, outcome) = merge_words(
            &words(&[("5", 5.12, 5.20)]),
            &words(&[(".5", 5.156, 5.236), ("mm", 5.956, 6.036)]),
            4.516,
        );
        assert_eq!(outcome, SeamOutcome::Disagreed);
        // hold-07: standalone "%" in "set 10 %" vs "set 10 off" cannot be silently discarded.
        let (_, outcome_pct) = merge_words(
            &words(&[("set", 4.96, 5.04), ("10", 5.20, 5.28), ("%", 5.36, 5.44)]),
            &words(&[("set", 4.996, 5.076), ("10", 5.236, 5.316), ("off", 6.196, 6.276)]),
            4.516,
        );
        assert_eq!(outcome_pct, SeamOutcome::Disagreed);
    }

    #[test]
    fn h2_temporal_compatibility_blocks_distant_agreement_and_repeat_collapses() {
        // hold-10: two "go now" phrases >1 s apart must NOT collapse as Agreed.
        let (_, outcome10) = merge_words(
            &words(&[("go", 5.60, 5.68), ("now", 5.84, 5.92)]),
            &words(&[
                ("go", 4.596, 4.676),
                ("now", 4.836, 4.916),
                ("please", 6.356, 6.436),
            ]),
            4.516,
        );
        assert_eq!(outcome10, SeamOutcome::Disagreed);

        // hold-14: two "go" words 0.524 s apart must NOT collapse as Repeated.
        let (_, outcome14) = merge_words(
            &words(&[("go", 5.60, 5.68)]),
            &words(&[("go", 5.076, 5.156), ("please", 6.116, 6.196)]),
            4.516,
        );
        assert_eq!(outcome14, SeamOutcome::Disagreed);
    }

    #[test]
    fn h4_cut_aware_punctuation_preserves_supported_periods_and_adopts_forced_cut_updates() {
        let cut = Some(SeamCut {
            reason: CutReason::Forced,
            left_end_s: 6.016,
        });
        // hold-15: "we can." ended 1.13 s before the cut, followed by "Next" 1.8 s later -> keep period.
        let (m15, o15) = merge_words_at_cut(
            &words(&[("we", 4.56, 4.64), ("can.", 4.80, 4.88)]),
            &words(&[("we", 4.596, 4.676), ("can", 4.836, 4.916), ("Next", 6.676, 6.756)]),
            4.516,
            cut,
        );
        assert_eq!(o15, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m15), "we can. Next");

        // hold-16: "we can" cut bare right at 5.92 s, right has "can. Next" -> adopt period.
        let (m16, o16) = merge_words_at_cut(
            &words(&[("we", 4.80, 4.88), ("can", 5.84, 5.92)]),
            &words(&[("we", 4.836, 4.916), ("can.", 5.876, 5.956), ("Next", 6.676, 6.756)]),
            4.516,
            cut,
        );
        assert_eq!(o16, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m16), "we can. Next");

        // hold-18: "we can." right at forced cut (6.00 s), right has "can," -> adopt comma.
        let (m18, o18) = merge_words_at_cut(
            &words(&[("we", 4.80, 4.88), ("can.", 5.92, 6.00)]),
            &words(&[("we", 4.836, 4.916), ("can,", 5.956, 6.036), ("Next", 6.676, 6.756)]),
            4.516,
            cut,
        );
        assert_eq!(o18, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m18), "we can, Next");
    }

    #[test]
    fn h11_h12_m10_m14_hold_reaudit_cases_never_drop_symbols_collapse_repeats_or_emit_fragments() {
        let cut = Some(SeamCut {
            reason: CutReason::Forced,
            left_end_s: 6.016,
        });
        let w80 = |spec: &[(&str, f32)]| -> Vec<Word> {
            spec.iter()
                .map(|(t, s)| Word::new(*t, *s, *s + 0.08))
                .collect()
        };

        // H11: operators (-, *), inch mark ("), identifier prefix (.env), split decimal, extra symbol -> Disagreed.
        for sym in ["-", "*", "\""] {
            let (_, out) = merge_words_at_cut(
                &w80(&[("set", 4.96), ("10", 5.20), (sym, 5.36)]),
                &w80(&[("set", 4.996), ("10", 5.236), ("5", 6.196)]),
                4.516,
                cut,
            );
            assert_eq!(out, SeamOutcome::Disagreed, "standalone {sym:?} must not be discarded");
        }
        let (_, out_env) = merge_words_at_cut(
            &w80(&[("read", 4.80), ("env", 5.20)]),
            &w80(&[("read", 4.836), (".env", 5.236), ("now", 6.196)]),
            4.516,
            cut,
        );
        assert_eq!(out_env, SeamOutcome::Disagreed);
        let (_, out_split_dec) = merge_words_at_cut(
            &w80(&[("set", 4.80), ("5", 5.20)]),
            &w80(&[("set", 4.836), ("5", 5.236), (".", 5.316), ("3", 5.396)]),
            4.516,
            cut,
        );
        assert_eq!(out_split_dec, SeamOutcome::Disagreed);
        let (_, out_simul_r) = merge_words_at_cut(
            &w80(&[("set", 4.96), ("10", 5.20)]),
            &w80(&[("set", 4.996), ("10", 5.236), ("%", 5.316), ("off", 5.476)]),
            4.516,
            cut,
        );
        assert_eq!(out_simul_r, SeamOutcome::Disagreed);
        let (_, out_unmatched_consume) = merge_words_at_cut(
            &w80(&[("we", 4.72), ("can", 5.04), ("go", 5.28)]),
            &w80(&[("can", 4.836), ("go", 5.076), ("not", 5.236), ("now", 6.356)]),
            4.516,
            cut,
        );
        assert_eq!(out_unmatched_consume, SeamOutcome::Disagreed);

        // H12: disjoint short repeat collapses neither 2-word nor 1-word; delayed echo triggers Disagreed.
        let (_, out_disj) = merge_words_at_cut(
            &w80(&[("go", 5.60), ("now", 5.68)]),
            &w80(&[("go", 5.316), ("now", 5.396), ("please", 6.356)]),
            4.516,
            cut,
        );
        assert_eq!(out_disj, SeamOutcome::Disagreed);
        let (_, out_240) = merge_words_at_cut(
            &w80(&[("go", 5.60)]),
            &w80(&[("go", 5.396), ("please", 6.356)]),
            4.516,
            cut,
        );
        assert_eq!(out_240, SeamOutcome::Disagreed);
        let (_, out_echo) = merge_words_at_cut(
            &w80(&[("and", 5.84), ("the", 5.92)]),
            &w80(&[("And", 6.116), ("the", 6.196), ("height", 6.40)]),
            4.516,
            cut,
        );
        assert_eq!(out_echo, SeamOutcome::Disagreed);

        // M10: LibriSpeech +10 (within-right-window gap 400ms <= 550ms strips spurious cut period),
        // missing-last-period, missing-comma, and unsupported-replacement (2.7s pause keeps period).
        let (m_ls10, o_ls10) = merge_words_at_cut(
            &[
                Word::new("made", 5.60, 5.76),
                Word::new("provision.", 5.84, 6.016),
            ],
            &[
                Word::new("made", 5.676, 5.836),
                Word::new("provision", 5.956, 6.196),
                Word::new("to", 6.596, 6.676),
                Word::new("greet", 6.756, 6.916),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_ls10, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_ls10), "made provision to greet");

        let (m_last_dot, o_last_dot) = merge_words_at_cut(
            &w80(&[("we", 4.80), ("can", 5.84)]),
            &w80(&[("we", 4.836), ("can.", 5.876)]),
            4.516,
            cut,
        );
        assert_eq!(o_last_dot, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_last_dot), "we can.");

        let (m_comma, o_comma) = merge_words_at_cut(
            &w80(&[("we", 4.80), ("can", 5.84)]),
            &w80(&[("we", 4.836), ("can,", 5.876), ("yes", 6.196)]),
            4.516,
            cut,
        );
        assert_eq!(o_comma, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_comma), "we can, yes");

        let (m_unsup, o_unsup) = merge_words_at_cut(
            &w80(&[("we", 4.80), ("can.", 5.84)]),
            &w80(&[("we", 4.836), ("can,", 5.876), ("Next", 8.676)]),
            4.516,
            cut,
        );
        assert_eq!(o_unsup, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_unsup), "we can. Next");

        // M14: EmptyOverlap markerless / marked conflicting punct, lexical / numeric
        // fragments, and empty preceding window + markerless fragment -> Disagreed.
        // Use timestamps >= 6.15 (> 6.016 + 0.085) so we genuinely hit EmptyOverlap!
        let mut ml_comma = Word::new(",", 6.15, 6.23);
        ml_comma.attached_to_previous = true;
        let (_, o_ml_punct) = merge_words_at_cut(
            &w80(&[("done.", 5.04)]),
            &[ml_comma, Word::new("Next", 6.596, 6.676)],
            4.516,
            cut,
        );
        assert_eq!(o_ml_punct, SeamOutcome::Disagreed);

        let marked_comma = Word::new(",", 6.116, 6.196);
        let (_, o_marked_punct) = merge_words_at_cut(
            &w80(&[("done.", 5.04)]),
            &[marked_comma, Word::new("Next", 6.596, 6.676)],
            4.516,
            cut,
        );
        assert_eq!(o_marked_punct, SeamOutcome::Disagreed);

        let mut ml_ed = Word::new("ed", 6.15, 6.23);
        ml_ed.attached_to_previous = true;
        let (_, o_ml_lex) = merge_words_at_cut(
            &w80(&[("walking", 5.04)]),
            &[ml_ed.clone(), Word::new("now", 6.596, 6.676)],
            4.516,
            cut,
        );
        assert_eq!(o_ml_lex, SeamOutcome::Disagreed);

        // Preceding window returned no words (overlap_start_s > 0) + markerless `ed now` -> Disagreed.
        let (_, o_empty_prev_frag) =
            merge_words_at_cut(&[], &[ml_ed, Word::new("now", 6.596, 6.676)], 4.516, cut);
        assert_eq!(o_empty_prev_frag, SeamOutcome::Disagreed);

        let mut ml_num = Word::new(".5", 6.15, 6.23);
        ml_num.attached_to_previous = true;
        let (_, o_ml_num) = merge_words_at_cut(
            &w80(&[("take", 4.0), ("1", 5.12)]),
            &[ml_num, Word::new("mg", 6.25, 6.33)],
            4.516,
            cut,
        );
        assert_eq!(o_ml_num, SeamOutcome::Disagreed);

        // Astra final J & M: attached unit quote `10"`, disjoint 124ms single-word repeat,
        // 4-word echo, and terminal period outside 400ms cut proximity.
        let (_, o_unit_quote) = merge_words_at_cut(
            &w80(&[("set", 4.960), ("10", 5.200)]),
            &w80(&[("set", 4.996), ("10\"", 5.236), ("off", 6.196)]),
            4.516,
            cut,
        );
        assert_eq!(o_unit_quote, SeamOutcome::Disagreed);

        let (_, o_124ms_repeat) = merge_words_at_cut(
            &w80(&[("go", 5.600)]),
            &w80(&[("go", 5.476), ("please", 6.356)]),
            4.516,
            cut,
        );
        assert_eq!(o_124ms_repeat, SeamOutcome::Disagreed);

        let (_, o_4word_echo) = merge_words_at_cut(
            &w80(&[("we", 5.60), ("can", 5.72), ("do", 5.84), ("it", 5.92)]),
            &w80(&[
                ("we", 6.116),
                ("can", 6.20),
                ("do", 6.30),
                ("it", 6.40),
                ("now", 6.60),
            ]),
            4.516,
            cut,
        );
        assert_eq!(o_4word_echo, SeamOutcome::Disagreed);

        let (m_far_dot, o_far_dot) = merge_words_at_cut(
            &w80(&[("we", 4.80), ("can", 5.20)]),
            &w80(&[("we", 4.836), ("can.", 5.236)]),
            4.516,
            cut,
        );
        assert_eq!(o_far_dot, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_far_dot), "we can.");

        // Astra reverify J & M:
        // 1. `set 10".` + `set 10" off` must strip `.` without doubling `"` -> `set 10" off`.
        let (m_unit_punct, o_unit_punct) = merge_words_at_cut(
            &[Word::new("set", 5.60, 5.76), Word::new("10\".", 5.84, 6.00)],
            &[
                Word::new("set", 5.636, 5.796),
                Word::new("10\"", 5.876, 6.036),
                Word::new("off", 6.20, 6.32),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_unit_punct, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_unit_punct), "set 10\" off");

        // 2. Disjoint 80ms `go` occurrences separated by 116ms must NOT collapse as Repeated.
        let (_, o_116ms_repeat) = merge_words_at_cut(
            &w80(&[("go", 5.600)]),
            &w80(&[("go", 5.484), ("please", 6.356)]),
            4.516,
            cut,
        );
        assert_eq!(o_116ms_repeat, SeamOutcome::Disagreed);

        // 3. Explicitly marked comma right after Agreed splice (`we can. , Next`) -> Disagreed.
        let (_, o_agreed_marked_comma) = merge_words_at_cut(
            &w80(&[("we", 4.80), ("can.", 5.20)]),
            &[
                Word::new("we", 4.836, 4.916),
                Word::new("can.", 5.236, 5.316),
                Word::new(",", 6.15, 6.23),
                Word::new("Next", 6.50, 6.60),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_agreed_marked_comma, SeamOutcome::Disagreed);

        // Astra reverify2 J & M:
        // 1. Disjoint 2-word runs must NOT merge as Agreed (both simultaneous 0-duration and staggered).
        let (_, o_disjoint_2word_sim) = merge_words_at_cut(
            &[Word::new("go", 5.60, 5.60), Word::new("now", 5.60, 5.68)],
            &[
                Word::new("go", 5.476, 5.476),
                Word::new("now", 5.476, 5.556),
                Word::new("please", 6.356, 6.436),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_disjoint_2word_sim, SeamOutcome::Disagreed);

        let (_, o_disjoint_2word_stag) = merge_words_at_cut(
            &[Word::new("go", 5.60, 5.68), Word::new("now", 5.68, 5.76)],
            &[
                Word::new("go", 5.436, 5.516),
                Word::new("now", 5.516, 5.596),
                Word::new("please", 6.356, 6.436),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_disjoint_2word_stag, SeamOutcome::Disagreed);

        // 2. Single vs double ASCII apostrophe units (`10'` vs `10''`) must disagree;
        //    curly quote unit marks (`10”.` + `10”`) must strip `.` without doubling `”`.
        let (_, o_foot_vs_inch_ascii) = merge_words_at_cut(
            &[Word::new("set", 5.60, 5.76), Word::new("10'", 5.84, 6.00)],
            &[
                Word::new("set", 5.636, 5.796),
                Word::new("10''", 5.876, 6.036),
                Word::new("off", 6.20, 6.32),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_foot_vs_inch_ascii, SeamOutcome::Disagreed);

        let (m_curly_unit, o_curly_unit) = merge_words_at_cut(
            &[Word::new("set", 5.60, 5.76), Word::new("10”.", 5.84, 6.00)],
            &[
                Word::new("set", 5.636, 5.796),
                Word::new("10”", 5.876, 6.036),
                Word::new("off", 6.20, 6.32),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_curly_unit, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_curly_unit), "set 10” off");

        // 3. Marked comma after empty preceding window -> Disagreed.
        let (_, o_empty_marked_comma) = merge_words_at_cut(
            &[],
            &[
                Word::new(",", 6.116, 6.196),
                Word::new("Next", 6.596, 6.676),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_empty_marked_comma, SeamOutcome::Disagreed);

        // 4. Markerless period followed by marked comma (`done. , Next`) -> Disagreed.
        let mut bare_dot = Word::new(".", 6.116, 6.196);
        bare_dot.attached_to_previous = true;
        let (_, o_double_bare) = merge_words_at_cut(
            &[Word::new("done", 4.00, 4.08)],
            &[
                bare_dot,
                Word::new(",", 6.196, 6.276),
                Word::new("Next", 6.596, 6.676),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_double_bare, SeamOutcome::Disagreed);

        // 5. Left standalone `.` + right attached `can.` must keep terminal `.` (`we can.`).
        let (m_standalone_dot, o_standalone_dot) = merge_words_at_cut(
            &[
                Word::new("we", 4.80, 4.88),
                Word::new("can", 5.20, 5.28),
                Word::new(".", 5.36, 5.44),
            ],
            &[
                Word::new("we", 4.836, 4.916),
                Word::new("can.", 5.236, 5.396),
            ],
            4.516,
            cut,
        );
        assert_eq!(o_standalone_dot, SeamOutcome::Agreed { words: 2 });
        assert_eq!(words_to_text(&m_standalone_dot), "we can.");
    }
}
