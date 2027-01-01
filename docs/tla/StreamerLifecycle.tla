---- MODULE StreamerLifecycle ----
EXTENDS Naturals

\* Models src/streamer.rs (run_vad_core, run_manual, WindowDecoder, EndpointTargetSlot):
\* - Speculative ASR requires confirmed speech (sawSpeech) and non-degraded candidate VAD.
\* - Positive VAD frame, speech resumption, or candidate degradation invalidates early transcript.
\* - Cancel and SecureInterrupt dominate Finalize and Speech, and cancel any active Hold decoder.
\* - Hold WindowDecoder transitions Active -> AbandonedOnSeam | Cancelled | Errored and never
\*   decodes additional windows once non-Active.
\* - Finalize on an empty capture returns DoneCancelled (not DoneSpeech).
\* - EndpointTargetSlot moves Unstarted -> Pinned -> Capturing -> Ready, and wait_or_else
\*   either resolves Ready (SlotReady / DirectCaptured) or times out safely while Capturing
\*   (SlotTimedOut -> fail-closed None target).

VARIABLES
  phase,
  sawSpeech,
  hasEarly,
  candidateDegraded,
  decoderStatus,
  targetSlot,
  speechTargetOutcome,
  committedWithEarly

vars == <<
  phase, sawSpeech, hasEarly, candidateDegraded,
  decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly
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
  /\ speechTargetOutcome = "None"
  /\ committedWithEarly = FALSE

ConfirmSpeech ==
  /\ phase \in ActivePhases
  /\ phase' = "Speaking"
  /\ sawSpeech' = TRUE
  /\ hasEarly' = FALSE
  /\ UNCHANGED <<candidateDegraded, decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly>>

SpeculativeDecodeOk ==
  /\ phase = "Speaking"
  /\ sawSpeech
  /\ ~candidateDegraded
  /\ phase' = "SpeculativeReady"
  /\ hasEarly' = TRUE
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly>>

PositiveFrameInvalidates ==
  /\ phase = "SpeculativeReady"
  /\ phase' = "Speaking"
  /\ hasEarly' = FALSE
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly>>

DegradeCandidateVad ==
  /\ phase \in ActivePhases
  /\ ~candidateDegraded
  /\ candidateDegraded' = TRUE
  /\ hasEarly' = FALSE
  /\ phase' = IF phase = "SpeculativeReady" THEN "Speaking" ELSE phase
  /\ UNCHANGED <<sawSpeech, decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly>>

PinEndpointTarget ==
  /\ phase \in ActivePhases
  /\ targetSlot = "Unstarted"
  /\ targetSlot' = "Pinned"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, decoderStatus, speechTargetOutcome, committedWithEarly>>

StartTargetCapture ==
  /\ phase \in ActivePhases
  /\ targetSlot \in {"Unstarted", "Pinned"}
  /\ targetSlot' = "Capturing"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, decoderStatus, speechTargetOutcome, committedWithEarly>>

FinishTargetCapture ==
  /\ targetSlot = "Capturing"
  /\ targetSlot' = "Ready"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, decoderStatus, speechTargetOutcome, committedWithEarly>>

SignalCancel ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneCancelled"
  /\ hasEarly' = FALSE
  /\ decoderStatus' = IF decoderStatus = "Active" THEN "Cancelled" ELSE decoderStatus
  /\ UNCHANGED <<sawSpeech, candidateDegraded, targetSlot, speechTargetOutcome, committedWithEarly>>

SecureInterrupt ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneSecure"
  /\ hasEarly' = FALSE
  /\ decoderStatus' = IF decoderStatus = "Active" THEN "Cancelled" ELSE decoderStatus
  /\ UNCHANGED <<sawSpeech, candidateDegraded, targetSlot, speechTargetOutcome, committedWithEarly>>

\* Explicit Finalize on an empty capture returns Outcome::Cancelled.
TriggerFinalizeEmpty ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneCancelled"
  /\ hasEarly' = FALSE
  /\ decoderStatus' = IF decoderStatus = "Active" THEN "Cancelled" ELSE decoderStatus
  /\ UNCHANGED <<sawSpeech, candidateDegraded, targetSlot, speechTargetOutcome, committedWithEarly>>

\* Explicit Finalize with audio where wait_or_else resolves Ready.
TriggerFinalizeSpeech ==
  /\ phase \in ActivePhases
  /\ phase' = "DoneSpeech"
  /\ hasEarly' = FALSE
  /\ committedWithEarly' = FALSE
  /\ targetSlot' = "Ready"
  /\ speechTargetOutcome' =
       IF targetSlot = "Unstarted" THEN "DirectCaptured" ELSE "SlotReady"
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus>>

\* Explicit Finalize with audio where an in-flight async AX capture times out
\* (slot remains Capturing, fail-closed None target returned to delivery).
TriggerFinalizeTargetTimedOut ==
  /\ phase \in ActivePhases
  /\ targetSlot = "Capturing"
  /\ phase' = "DoneSpeech"
  /\ hasEarly' = FALSE
  /\ committedWithEarly' = FALSE
  /\ speechTargetOutcome' = "SlotTimedOut"
  /\ UNCHANGED <<sawSpeech, candidateDegraded, decoderStatus, targetSlot>>

\* Automatic VAD endpoint (or 30s max-speech cap): waits on EndpointTargetSlot
\* or captures directly when Unstarted. When the 30s ceiling or candidate VAD
\* disqualifies an available provisional transcript, production commits with
\* committedWithEarly = FALSE even when hasEarly = TRUE.
CommitVadEndpoint ==
  /\ phase \in {"Speaking", "SpeculativeReady"}
  /\ sawSpeech
  /\ phase' = "DoneSpeech"
  /\ committedWithEarly' \in (IF hasEarly THEN {FALSE, TRUE} ELSE {FALSE})
  /\ targetSlot' = "Ready"
  /\ speechTargetOutcome' =
       IF targetSlot = "Unstarted" THEN "DirectCaptured" ELSE "SlotReady"
  /\ UNCHANGED <<sawSpeech, hasEarly, candidateDegraded, decoderStatus>>

CommitVadEndpointTargetTimedOut ==
  /\ phase \in {"Speaking", "SpeculativeReady"}
  /\ sawSpeech
  /\ targetSlot = "Capturing"
  /\ phase' = "DoneSpeech"
  /\ committedWithEarly' \in (IF hasEarly THEN {FALSE, TRUE} ELSE {FALSE})
  /\ speechTargetOutcome' = "SlotTimedOut"
  /\ UNCHANGED <<sawSpeech, hasEarly, candidateDegraded, decoderStatus, targetSlot>>

NoSpeechTimeout ==
  /\ phase = "AwaitingSpeech"
  /\ ~sawSpeech
  /\ phase' = "DoneNoSpeech"
  /\ UNCHANGED <<sawSpeech, hasEarly, candidateDegraded, decoderStatus, targetSlot, speechTargetOutcome, committedWithEarly>>

HoldWindowDecode ==
  /\ phase \in ActivePhases
  /\ decoderStatus = "Active"
  /\ UNCHANGED vars

HoldSeamDisputed ==
  /\ phase \in ActivePhases
  /\ decoderStatus = "Active"
  /\ decoderStatus' = "AbandonedOnSeam"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, targetSlot, speechTargetOutcome, committedWithEarly>>

HoldWindowErr ==
  /\ phase \in ActivePhases
  /\ decoderStatus = "Active"
  /\ decoderStatus' = "Errored"
  /\ UNCHANGED <<phase, sawSpeech, hasEarly, candidateDegraded, targetSlot, speechTargetOutcome, committedWithEarly>>

Done ==
  /\ phase \in TerminalPhases
  /\ UNCHANGED vars

Next ==
  \/ ConfirmSpeech
  \/ SpeculativeDecodeOk
  \/ PositiveFrameInvalidates
  \/ DegradeCandidateVad
  \/ PinEndpointTarget
  \/ StartTargetCapture
  \/ FinishTargetCapture
  \/ SignalCancel
  \/ SecureInterrupt
  \/ TriggerFinalizeEmpty
  \/ TriggerFinalizeSpeech
  \/ TriggerFinalizeTargetTimedOut
  \/ CommitVadEndpoint
  \/ CommitVadEndpointTargetTimedOut
  \/ NoSpeechTimeout
  \/ HoldWindowDecode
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
  /\ targetSlot \in {"Unstarted", "Pinned", "Capturing", "Ready"}
  /\ speechTargetOutcome \in {"None", "SlotReady", "DirectCaptured", "SlotTimedOut"}
  /\ committedWithEarly \in BOOLEAN

SpeculativeRequiresConfirmedSpeech ==
  hasEarly => (sawSpeech /\ ~candidateDegraded)

SpeculativeCommitValid ==
  committedWithEarly => (phase = "DoneSpeech" /\ sawSpeech /\ ~candidateDegraded)

SpeechTargetWellFormed ==
  (phase = "DoneSpeech") <=>
    (speechTargetOutcome /= "None")

SpeechTargetSlotMatchesOutcome ==
  /\ (speechTargetOutcome \in {"SlotReady", "DirectCaptured"} => targetSlot = "Ready")
  /\ (speechTargetOutcome = "SlotTimedOut" => targetSlot \in {"Capturing", "Ready"})

CancelNeverLeavesDecoderActive ==
  phase \in {"DoneCancelled", "DoneSecure"} => decoderStatus /= "Active"
====
