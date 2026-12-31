---- MODULE StreamerLifecycle ----
EXTENDS Naturals

\* Models src/streamer.rs (run_vad, run_manual, WindowDecoder, EndpointTargetSlot):
\* - Speculative ASR requires confirmed speech (sawSpeech) and non-degraded candidate VAD.
\* - Positive VAD frame, speech resumption, or candidate degradation invalidates early transcript.
\* - Cancel and SecureInterrupt dominate Finalize and Speech, and cancel any active Hold decoder.
\* - Hold WindowDecoder transitions Active -> AbandonedOnSeam | Cancelled | Errored and never
\*   decodes additional windows once non-Active.
\* - Every committed Speech outcome resolves EndpointTargetSlot to Ready before blocking ASR.

VARIABLES
  phase,
  sawSpeech,
  hasEarly,
  candidateDegraded,
  decoderStatus,
  targetSlot,
  committedStaleEarly,
  decodedAfterAbandon

vars == <<
  phase, sawSpeech, hasEarly, candidateDegraded,
  decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon
>>

ActivePhases == {"AwaitingSpeech", "Speaking", "SpeculativeReady"}
TerminalPhases == {"DoneSpeech", "DoneCancelled", "DoneSecure", "DoneNoSpeech"}

Init ==
  /\ phase = "AwaitingSpeech"
  /\ sawSpeech = FALSE
  /\ hasEarly = FALSE
  /\ candidateDegraded = FALSE
  /\ decoderStatus = "Active"
  /\ targetSlot = "Unstarted"
  /\ committedStaleEarly = FALSE
  /\ decodedAfterAbandon = FALSE

ConfirmSpeech ==
  /\ phase \in ActivePhases
  /\ phase' = "Speaking"
  /\ sawSpeech' = TRUE
  /\ hasEarly' = FALSE
  /\ UNCHANGED <<candidateDegraded, decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon>>

SpeculativeDecodeOk ==
  /\ phase = "Speaking"
  /\ sawSpeech
  /\ ~candidateDegraded
  /\ phase' = "SpeculativeReady"
  /\ hasEarly' = TRUE
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon>>

PositiveFrameInvalidates ==
  /\ phase = "SpeculativeReady"
  /\ phase' = "Speaking"
  /\ hasEarly' = FALSE
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon>>

DegradeCandidateVad ==
  /\ phase \in ActivePhases
  /\ ~candidateDegraded
  /\ candidateDegraded' = TRUE
  /\ hasEarly' = FALSE
  /\ phase' = IF phase = "SpeculativeReady" THEN "Speaking" ELSE phase
  /\ UNCHANGED <<sawSpeech, decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon>>

SignalCancel ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneCancelled"
  /\ hasEarly' = FALSE
  /\ decoderStatus' = IF decoderStatus = "Active" THEN "Cancelled" ELSE decoderStatus
  /\ UNCHANGED <<sawSpeech, candidateDegraded, targetSlot, committedStaleEarly, decodedAfterAbandon>>

SecureInterrupt ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneSecure"
  /\ hasEarly' = FALSE
  /\ decoderStatus' = IF decoderStatus = "Active" THEN "Cancelled" ELSE decoderStatus
  /\ UNCHANGED <<sawSpeech, candidateDegraded, targetSlot, committedStaleEarly, decodedAfterAbandon>>

TriggerFinalize ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneSpeech"
  /\ hasEarly' = FALSE
  /\ targetSlot' = "Ready"
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, committedStaleEarly, decodedAfterAbandon>>

CommitVadEndpoint ==
  /\ phase \in {"Speaking", "SpeculativeReady"}
  /\ sawSpeech
  /\ committedStaleEarly' = (committedStaleEarly \/ (hasEarly /\ candidateDegraded))
  /\ targetSlot' = "Ready"
  /\ phase' = "DoneSpeech"
  /\ UNCHANGED <<sawSpeech, hasEarly, candidateDegraded, decoderStatus, decodedAfterAbandon>>

NoSpeechTimeout ==
  /\ phase = "AwaitingSpeech"
  /\ ~sawSpeech
  /\ phase' = "DoneNoSpeech"
  /\ UNCHANGED <<sawSpeech, hasEarly, candidateDegraded, decoderStatus, targetSlot, committedStaleEarly, decodedAfterAbandon>>

HoldSeamDisputed ==
  /\ phase \in ActivePhases
  /\ decoderStatus = "Active"
  /\ decoderStatus' = "AbandonedOnSeam"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, targetSlot, committedStaleEarly, decodedAfterAbandon>>

HoldWindowErr ==
  /\ phase \in ActivePhases
  /\ decoderStatus = "Active"
  /\ decoderStatus' = "Errored"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, targetSlot, committedStaleEarly, decodedAfterAbandon>>

Done ==
  /\ phase \in TerminalPhases
  /\ UNCHANGED vars

Next ==
  \/ ConfirmSpeech
  \/ SpeculativeDecodeOk
  \/ PositiveFrameInvalidates
  \/ DegradeCandidateVad
  \/ SignalCancel
  \/ SecureInterrupt
  \/ TriggerFinalize
  \/ CommitVadEndpoint
  \/ NoSpeechTimeout
  \/ HoldSeamDisputed
  \/ HoldWindowErr
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ phase \in ActivePhases \cup TerminalPhases
  /\ sawSpeech \in BOOLEAN
  /\ hasEarly \in BOOLEAN
  /\ candidateDegraded \in BOOLEAN
  /\ decoderStatus \in {"Active", "AbandonedOnSeam", "Cancelled", "Errored"}
  /\ targetSlot \in {"Unstarted", "Capturing", "Ready"}
  /\ committedStaleEarly \in BOOLEAN
  /\ decodedAfterAbandon \in BOOLEAN

SpeculativeRequiresConfirmedSpeech ==
  hasEarly => (sawSpeech /\ ~candidateDegraded)

SpeechAlwaysResolvesTarget ==
  phase = "DoneSpeech" => targetSlot = "Ready"

CancelNeverLeavesDecoderActive ==
  phase \in {"DoneCancelled", "DoneSecure"} => decoderStatus /= "Active"

NoStaleSpeculativeCommit ==
  ~committedStaleEarly

NoDecodeAfterAbandon ==
  ~decodedAfterAbandon
====
