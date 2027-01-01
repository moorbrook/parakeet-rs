---- MODULE AudioCaptureCutoff ----
EXTENDS Integers

\* Models src/audio.rs CaptureCutoffHandle (single AtomicU64 packing
\* CUTOFF_FROZEN_BIT | CUTOFF_IN_CALLBACK_BIT | accepted) across concurrent
\* CoreAudio callback `forward_samples`, Hold release `freeze_now`, and
\* `drain_stopped_sinks`:
\* - `forward_samples` checks `try_enter_callback()` BEFORE pushing into the
\*   resampler so post-freeze audio can never enter or contaminate filter state.
\* - A pre-release callback that entered before `freeze_now()` finishes cleanly
\*   via `finish_callback(n)`, updating accepted while preserving FROZEN_BIT.
\* - `drain_stopped_sinks` runs once the stream is stopped (~cbInFlight),
\*   truncates `buffer` to `cutoff` if frozen, and ALWAYS flushes the clean
\*   pre-release resampler tail into `buffer` only (never `tap`).

MaxChunks == 4
FlushTail == 1

VARIABLES
  frozen,
  cbInFlight,
  accepted,
  cutoff,
  bufferLen,
  tapLen,
  resamplerHasAudio,
  postReleaseMutatedResampler,
  streamStopped,
  flushed

vars == <<
  frozen, cbInFlight, accepted, cutoff, bufferLen, tapLen,
  resamplerHasAudio, postReleaseMutatedResampler, streamStopped, flushed
>>

Init ==
  /\ frozen = FALSE
  /\ cbInFlight = FALSE
  /\ accepted = 0
  /\ cutoff = -1
  /\ bufferLen = 0
  /\ tapLen = 0
  /\ resamplerHasAudio = FALSE
  /\ postReleaseMutatedResampler = FALSE
  /\ streamStopped = FALSE
  /\ flushed = FALSE

\* CoreAudio callback runs try_enter_callback() under resampler.lock() BEFORE
\* resampler.push(&mono). If frozen, rejects immediately without touching filter.
CallbackEnter ==
  /\ ~streamStopped
  /\ ~cbInFlight
  /\ accepted < MaxChunks
  /\ IF frozen
     THEN UNCHANGED vars
     ELSE /\ cbInFlight' = TRUE
          /\ resamplerHasAudio' = TRUE
          /\ postReleaseMutatedResampler' = (postReleaseMutatedResampler \/ frozen)
          /\ UNCHANGED <<frozen, accepted, cutoff, bufferLen, tapLen, streamStopped, flushed>>

\* Accepted pre-release callback appends resampled chunk to buffer and tap,
\* then runs finish_callback(1) preserving any concurrent FROZEN_BIT.
CallbackFinish ==
  /\ cbInFlight
  /\ accepted' = accepted + 1
  /\ cutoff' = IF frozen THEN accepted + 1 ELSE cutoff
  /\ bufferLen' = bufferLen + 1
  /\ tapLen' = tapLen + 1
  /\ cbInFlight' = FALSE
  /\ UNCHANGED <<frozen, resamplerHasAudio, postReleaseMutatedResampler, streamStopped, flushed>>

\* Accepted pre-release callback whose resampler push produced zero output
\* samples (e.g. a 3-sample 48 kHz initial chunk) completes finish_callback(0)
\* while keeping clean filter state so StopCapture still flushes its tail.
CallbackFinishEmpty ==
  /\ cbInFlight
  /\ cbInFlight' = FALSE
  /\ UNCHANGED <<
       frozen, accepted, cutoff, bufferLen, tapLen,
       resamplerHasAudio, postReleaseMutatedResampler, streamStopped, flushed
     >>

\* Hold release / Cancel calls wait-free `freeze_now()` at ANY interleaving
\* (including while a pre-release callback is in-flight inside resampler.push).
FreezeNow ==
  /\ IF frozen
     THEN UNCHANGED vars
     ELSE /\ frozen' = TRUE
          /\ cutoff' = accepted
          /\ UNCHANGED <<
               cbInFlight, accepted, bufferLen, tapLen,
               resamplerHasAudio, postReleaseMutatedResampler, streamStopped, flushed
             >>

\* Capture thread stops the Core Audio stream (guaranteeing ~cbInFlight), then
\* calls drain_stopped_sinks: truncates buffer to cutoff if frozen and flushes
\* the clean pre-release resampler tail into buffer only.
StopCapture ==
  /\ ~streamStopped
  /\ ~cbInFlight
  /\ streamStopped' = TRUE
  /\ flushed' = TRUE
  /\ \E tail \in (IF resamplerHasAudio THEN {0, FlushTail} ELSE {0}) :
       LET base == IF frozen /\ bufferLen > cutoff THEN cutoff ELSE bufferLen
       IN bufferLen' = base + tail
  /\ UNCHANGED <<
       frozen, cbInFlight, accepted, cutoff, tapLen,
       resamplerHasAudio, postReleaseMutatedResampler
     >>

Done ==
  /\ streamStopped
  /\ UNCHANGED vars

Next ==
  \/ CallbackEnter
  \/ CallbackFinish
  \/ CallbackFinishEmpty
  \/ FreezeNow
  \/ StopCapture
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ frozen \in BOOLEAN
  /\ cbInFlight \in BOOLEAN
  /\ accepted \in 0..MaxChunks
  /\ cutoff \in (-1)..MaxChunks
  /\ bufferLen \in 0..(MaxChunks + FlushTail)
  /\ tapLen \in 0..MaxChunks
  /\ resamplerHasAudio \in BOOLEAN
  /\ postReleaseMutatedResampler \in BOOLEAN
  /\ streamStopped \in BOOLEAN
  /\ flushed \in BOOLEAN

PreStopBufferAndTapMatch ==
  ~streamStopped => (bufferLen = tapLen /\ bufferLen = accepted)

FrozenCutoffMatchesAccepted ==
  frozen => cutoff = accepted

PostReleaseNeverMutatesResampler ==
  ~postReleaseMutatedResampler

StoppedPreservesPreReleaseTailOnly ==
  streamStopped =>
    /\ flushed
    /\ tapLen = accepted
    /\ bufferLen >= accepted
    /\ bufferLen <= accepted + (IF resamplerHasAudio THEN FlushTail ELSE 0)
    /\ (~frozen \/ cutoff = accepted)
====
