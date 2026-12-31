# Privacy

Parakeet asks for three of the most powerful permissions macOS grants:
it listens to your microphone, watches every keystroke you type, and
synthesizes keystrokes into whatever app is focused. That combination
deserves a straight answer about what it does with them, not a bullet
in a README.

Short version: **your audio is never transmitted, your transcripts are
transmitted only if you turn on the OpenCode rewrite, and no audio or
transcript is written to disk.** Settings and downloaded models are on
disk, the rewrite hands each transcript to an OpenCode service you
already run, and there is one failure path that puts a transcript on
your clipboard — all covered below. The rest of this
document is the detail behind that claim, including the parts that are
less flattering.

## Network access

Parakeet makes internet requests in exactly one situation, the model
downloads over HTTPS:

| When | What | Where from |
|---|---|---|
| First launch | Parakeet Unified EN 0.6B int8 Core ML bundle (~595 MB) | `huggingface.co` |
| First launch | Parakeet TDT 0.6B v3 int8 + tokens (~640 MB) | `huggingface.co` |
| First launch | Silero VAD (~0.6 MB) | `github.com` |

Once those files are on disk Parakeet makes no further internet calls.
There is no telemetry, no crash reporting, no analytics, no update
check, and no license or activation server. There is no account to
create and no API key to enter.

The one other connection is the optional OpenCode rewrite, which talks
only to a loopback address (`127.0.0.1` or `::1`) on this Mac; see
[The OpenCode rewrite](#the-opencode-rewrite). You can verify this:
`src/model_fetch.rs` contains every internet URL the app knows about,
and `src/rewrite.rs` refuses any registered address that is not
loopback.

## Your audio

Recorded into memory while the hotkey session is active, passed to the
local recognizer, and dropped when the session ends. It is never
written to a file, never buffered between sessions, and never
transmitted.

Parakeet records only while a session is live — from the hotkey press
until the VAD detects end-of-speech (Tap mode) or you release the key
(Hold mode). The microphone is not held open between sessions, and the
macOS microphone indicator in the menu bar reflects this accurately.

## Your transcripts

Held in memory, delivered to the focused app, and dropped. Parakeet
keeps **no transcript history** — there is no log file, no database, no
"recent dictations" list, and therefore nothing to browse, export, or
leak. Dictation captured while Secure Keyboard Entry or a password field
(`AXSecureTextField`) is active is cancelled and discarded without
rewriting, pasting, or retaining any copy.

Three retention and recovery boundaries worth being explicit about:

- If delivery to a verified ordinary destination fails (for example,
  focus moved or the text contains unsupported control characters),
  Parakeet's fallback puts only the **unposted suffix** on your
  clipboard so your words aren't lost without duplicating text already
  typed (see below). That copy lives on the pasteboard until you copy
  something else.
- If automatic clipboard rescue is not allowed or fails — because the
  destination could not be verified, a protected field appeared
  mid-delivery, or the pasteboard write errored — Parakeet does **not**
  write to your clipboard. Instead, it keeps only the unposted suffix in
  volatile RAM (never on disk) and exposes **Retry Copy Last
  Transcript** and **Discard Unsent Transcript** in the menu bar. That
  single slot persists across subsequent sessions until you explicitly
  copy it (blocked while protected input is active), click **Discard
  Unsent Transcript**, supersede it with another failed delivery, or
  quit Parakeet.
- Once posted or discarded, there is no way to recover a transcript
  after the fact. That is the intended tradeoff, not an oversight.

Transcript text is written to the log at INFO level as a **32-character
preview** (`src/ax_paste.rs`) for debugging delivery problems. That goes
to stderr; the app does not write a log file, so this is only visible
if you launch the binary from a terminal.

## Permissions, and what each one is actually used for

Parakeet does **not** ask macOS for all three merely because it launched.
Onboarding first explains Input Monitoring, which enables the global hotkey;
the app and its menu remain usable if you defer it. Microphone and
Accessibility are explained and requested only when you try to start
dictation. A **Check Permissions…** menu command always shows current state
and recovery actions. Parakeet refreshes that state after you return from
System Settings and if a previously granted permission is later revoked.

Microphone and Accessibility are required for a complete dictation. Input
Monitoring is required only for the global hotkey; menu-bar dictation works
without it. macOS requires one explained quit/reopen when Input Monitoring is
granted after Parakeet has already created its event tap.

**Microphone** — capture audio while a session is active. Nothing else.

**Input Monitoring** — Parakeet installs a `CGEventTap` to detect its
global hotkey (`src/hotkey.rs`). An event tap at this level *does* see
every keystroke in every app, which is what makes this permission
frightening, and the concern is legitimate.

Two things constrain what Parakeet can do with it:

- The tap is registered as **`CGEventTapOptions::ListenOnly`**. That is
  an OS-enforced mode, not a promise about our code: a listen-only tap
  is structurally incapable of modifying or suppressing events. It
  cannot alter what you type.
- The callback reads four non-text metadata fields per event — keycode,
  modifier flags, autorepeat flag, and monotonic event timestamp — compares
  them against your configured shortcut (and any active Settings shortcut
  recorder interval), and returns. No characters or typed text are read or
  accumulated across events. There is no keystroke buffer, counter, or
  history to inspect.

One disclosure: the callback contains a `log::trace!` that prints each
event's keycode and modifier flags, for diagnosing "I pressed my
shortcut and nothing happened". It is off unless you explicitly set
`RUST_LOG=parakeet_dictation::hotkey=trace`, and even then it goes to stderr,
which the bundled app discards. If you turn it on from a terminal, that
terminal will show keycodes for everything you type until you close it.

**Accessibility** — required to post the synthesized keystroke that
inserts your transcript at the cursor and to verify that the destination
is safe before and during delivery. Parakeet performs only tightly
scoped, read-only Accessibility checks on the focused UI element:

- Element identity (`AXFocusedUIElement`, owning PID), role (`AXRole`),
  and security subrole (`AXSubrole`) so Parakeet detects password fields
  (`AXSecureTextField`), verifies multiline `AXTextArea` eligibility,
  and halts immediately if focus moves to another app or field.
- Caret range (`AXSelectedTextRange`) to confirm the selection did not
  move unexpectedly before or during multi-chunk posting.
- At most the **1–2 characters immediately before the caret** via
  `AXStringForRange` (only when no text is selected, `length == 0`, and
  the field is verified non-secure) so Parakeet can decide whether to
  prepend a space between sentences without breaking decimals or
  identifiers.

Parakeet never reads whole documents, window hierarchies, or contents of
protected fields, and never caches those 1–2 characters past the single
spacing decision. An earlier version used `AXUIElementSetAttributeValue`
to write text directly; that path was removed (see
[ADR-0019](docs/ADR.md#0019--paste-delivery-synthetic-unicode-keystroke-annotatedsession)).

The exact macOS state model and recovery/QA matrix are documented in
[`docs/macos-permissions.md`](docs/macos-permissions.md).

## Clipboard

On the normal path, Parakeet **does not touch your clipboard.** Text is
inserted as a synthetic Unicode keystroke, so whatever you had copied
stays copied.

The exception is delivery failure to a **verified ordinary** destination.
If the keystroke can't be constructed or posted (or focus moved after
verification), Parakeet rechecks that neither Secure Keyboard Entry nor
an `AXSecureTextField` is active and that the destination status is not
unknown, then writes only the **unposted suffix** to the clipboard and
says so in the menu bar. Your previous clipboard contents are **not**
restored afterwards: the suffix stays there until you paste or replace
it. When protection status is active or unknown, Parakeet never writes
to the clipboard automatically; instead it retains only the unposted
suffix privately in memory until you explicitly choose **Retry Copy Last
Transcript** (when no protected field is active) or **Discard Unsent
Transcript**.

**With the rewrite off, this is the one path where a transcript can
leave your Mac.** The
general pasteboard participates in Handoff / Universal Clipboard, so if
you have that enabled and are signed into iCloud, macOS may sync the
rescued transcript to your other Apple devices. Parakeet does not
initiate or control that — it is the OS behaving normally for anything
you copy — but it is a real consequence of the rescue and you should
know about it. Turn off Handoff in System Settings → General →
AirDrop & Handoff if that matters to you.

Note also what the rescue **cannot** catch. `CGEventPost` is
fire-and-forget: macOS gives no delivery receipt, so if the focused app
receives the keystroke and discards it (password fields, apps that
filter synthetic input), Parakeet has no way to know. It reports
success and no clipboard copy is made. The rescue covers failures we
can observe, not every way text can fail to appear.

## Files on disk

Everything lives under
`~/Library/Application Support/com.parakeet.rs/`:

| Path | Contents |
|---|---|
| `settings.json` | Your hotkey, trigger mode, rewrite on/off with its OpenCode model and variant, hotword score, and reserved language hint. No secrets — there is no API key to store. |
| `vocabulary.txt` | Custom terms you added, if any. Parakeet creates it with a commented-out template the first time you click "Edit Vocabulary…", and only reads it after that — it never modifies content you write. |
| `models/` | Downloaded Core ML ASR, encoder buckets, and Silero VAD weights. |

No audio, no transcripts. Deleting the whole directory resets Parakeet
to a fresh install; it will re-download the models on next launch.

Note that `vocabulary.txt` is unencrypted plain text, and its contents
are inferable from what Parakeet transcribes well. If the names you
dictate are themselves sensitive, that file is worth knowing about.

## The OpenCode rewrite

Optional, off by default. When you turn it on, each transcript, with
the words from `vocabulary.txt`, is sent over local HTTP to the OpenCode
service already running on this Mac (if the primary route returns HTTP
404, Parakeet sends one retry POST to the fallback route on that same
configured loopback server), and the text it returns is pasted instead
of the local transcript.

- Parakeet never starts OpenCode. It reads OpenCode's registration file
  (`~/.local/state/opencode/service.json`, or under `$XDG_STATE_HOME`),
  uses it only if the file belongs to you and nobody else can read it,
  and only if the registered process answers on a loopback address.
- The registration holds a password that OpenCode generated for its
  local server. Parakeet sends it to that loopback address as HTTP
  Basic authentication and nowhere else. It never reads OpenCode's
  provider keys or any API key, and stores nothing.
- **OpenCode then sends the prompt to whichever model provider it is
  configured for**, under that provider's terms and your account or
  subscription there. That is where the transcript leaves your Mac.
  Parakeet does not see or control what the provider keeps.
- If OpenCode is not running, takes longer than 5 seconds, or answers
  with an error, Parakeet pastes the local transcript unchanged and
  nothing else is attempted.

## What this document does not promise

- Parakeet is not audited. These claims are checkable by reading the
  source, which is the level of assurance a single-maintainer project
  can honestly offer.
- Builds are ad-hoc signed, not notarized. You are trusting the build
  you made from source, which is the right way around, but it does mean
  there is no Apple-verified chain from this repository to the binary
  you ran.
- macOS itself, your keyboard, and the apps you dictate into all have
  their own privacy behavior that Parakeet has no visibility into or
  control over.

Found something that contradicts the above? That is a bug, and a
serious one. Please open an issue.
