---- MODULE AudioCaptureCutoff ----
EXTENDS Integers

\* Models src/audio.rs CaptureCutoffHandle (single AtomicU64 packing CUTOFF_FROZEN_BIT | accepted)
\* across concurrent CoreAudio callback `forward_samples`, Hold release `freeze_now`, and `stop()`:
\* - `forward_samples` checks `try_accept` under `buffer.lock()` before extending `buffer` and `tap`.
\* - `freeze_now` atomically sets FROZEN_BIT via `fetch_or` and returns the exact accepted count.
\* - `stop()` drops the stream first, truncates to `cutoff` if frozen (skipping resampler flush),
\*   or flushes once if unfrozen.

MaxChunks == 4

VARIABLES
  frozen,
  accepted,
  cutoff,
  bufferLen,
  tapLen,
  cbInLock,
  cbPendingChunk,
  streamStopped,
  stoppedFrozen,
  flushed

vars == <<
  frozen, accepted, cutoff, bufferLen, tapLen, cbInLock,
  cbPendingChunk, streamStopped, stoppedFrozen, flushed
>>

Init ==
  /\ frozen = FALSE
  /\ accepted = 0
  /\ cutoff = -1
  /\ bufferLen = 0
  /\ tapLen = 0
  /\ cbInLock = FALSE
  /\ cbPendingChunk = 0
  /\ streamStopped = FALSE
  /\ stoppedFrozen = FALSE
  /\ flushed = FALSE

\* CoreAudio callback enters forward_samples, acquires buffer.lock(), and runs try_accept(1).
CallbackTryAccept ==
  /\ ~streamStopped
  /\ ~cbInLock
  /\ accepted < MaxChunks
  /\ IF frozen
     THEN UNCHANGED vars
     ELSE /\ accepted' = accepted + 1
          /\ cbInLock' = TRUE
          /\ cbPendingChunk' = 1
          /\ UNCHANGED <<frozen, cutoff, bufferLen, tapLen, streamStopped, stoppedFrozen, flushed>>

\* Callback appends accepted chunk to buffer and sends the same chunk to tap.
CallbackCommitChunk ==
  /\ cbInLock
  /\ bufferLen' = bufferLen + cbPendingChunk
  /\ tapLen' = tapLen + cbPendingChunk
  /\ cbInLock' = FALSE
  /\ cbPendingChunk' = 0
  /\ UNCHANGED <<frozen, accepted, cutoff, streamStopped, stoppedFrozen, flushed>>

\* Hold release / Cancel calls wait-free `freeze_now()` at ANY interleaving (even mid-callback!).
FreezeNow ==
  /\ IF frozen
     THEN UNCHANGED vars
     ELSE /\ frozen' = TRUE
          /\ cutoff' = accepted
          /\ UNCHANGED <<accepted, bufferLen, tapLen, cbInLock, cbPendingChunk, streamStopped, stoppedFrozen, flushed>>

\* Capture thread receives Cmd::Stop, drops stream (waits for any active callback to finish),
\* then truncates to cutoff (if frozen) or flushes resampler tail (if unfrozen).
StopCapture ==
  /\ ~streamStopped
  /\ ~cbInLock
  /\ streamStopped' = TRUE
  /\ stoppedFrozen' = frozen
  /\ IF frozen
     THEN /\ bufferLen' = IF bufferLen > cutoff THEN cutoff ELSE bufferLen
          /\ flushed' = FALSE
     ELSE /\ flushed' = TRUE
          /\ UNCHANGED bufferLen
  /\ UNCHANGED <<frozen, accepted, cutoff, tapLen, cbInLock, cbPendingChunk>>

Done ==
  /\ streamStopped
  /\ UNCHANGED vars

Next ==
  \/ CallbackTryAccept
  \/ CallbackCommitChunk
  \/ FreezeNow
  \/ StopCapture
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ frozen \in BOOLEAN
  /\ accepted \in 0..MaxChunks
  /\ cutoff \in (-1)..MaxChunks
  /\ bufferLen \in 0..MaxChunks
  /\ tapLen \in 0..MaxChunks
  /\ cbInLock \in BOOLEAN
  /\ cbPendingChunk \in {0, 1}
  /\ streamStopped \in BOOLEAN
  /\ stoppedFrozen \in BOOLEAN
  /\ flushed \in BOOLEAN

BufferAndTapMatch ==
  bufferLen = tapLen

FrozenImpliesCutoffExact ==
  frozen => (cutoff = accepted /\ bufferLen <= cutoff /\ tapLen <= cutoff)

StoppedMatchesCutoffWhenFrozen ==
  (streamStopped /\ frozen) => (bufferLen = cutoff /\ tapLen = cutoff)

FrozenBeforeStopSkipsFlush ==
  stoppedFrozen => ~flushed

AcceptedMatchesInFlight ==
  accepted = bufferLen + cbPendingChunk
====
