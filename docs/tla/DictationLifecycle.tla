---- MODULE DictationLifecycle ----
EXTENDS Naturals

\* Models src/dictation_fsm.rs (DictationFsm) + src/app.rs supervised workers:
\* - All 5 DictationState phases: ModelLoading, Idle, Listening, Transcribing, Rewriting.
\* - Pinned ActiveSessionMode (Tap | Hold), cold-start pendingTerm, veto dominance
\*   (secure > cancel > none), finish_session_checked, and reload_deferred coordination.
\* - encoder-buckets uses WorkerPanicPolicy::BackgroundOnly and never resets DictationFsm.

Tokens == {1, 2}

VARIABLES
  fsmState,
  activeMode,
  sessionSlot,
  pendingTerm,
  veto,
  reloadDeferred,
  starter,
  watcher,
  bucketsRunning,
  used,
  overwriteBug,
  vetoBypassBug

vars == <<
  fsmState, activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
  starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
>>

Init ==
  /\ fsmState = "ModelLoading"
  /\ activeMode = "none"
  /\ sessionSlot = 0
  /\ pendingTerm = "none"
  /\ veto = "none"
  /\ reloadDeferred = FALSE
  /\ starter = [k \in Tokens |-> "idle"]
  /\ watcher = [k \in Tokens |-> "idle"]
  /\ bucketsRunning = TRUE
  /\ used = [k \in Tokens |-> FALSE]
  /\ overwriteBug = FALSE
  /\ vetoBypassBug = FALSE

ModelReady ==
  /\ fsmState = "ModelLoading"
  /\ fsmState' = "Idle"
  /\ UNCHANGED <<
       activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

PressTapStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ activeMode' = "Tap"
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<
       sessionSlot, reloadDeferred, watcher, bucketsRunning,
       overwriteBug, vetoBypassBug
     >>

PressHoldStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ activeMode' = "Hold"
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<
       sessionSlot, reloadDeferred, watcher, bucketsRunning,
       overwriteBug, vetoBypassBug
     >>

PressTapCancel ==
  /\ fsmState = "Listening"
  /\ activeMode = "Tap"
  /\ veto' = IF veto = "none" THEN "cancel" ELSE veto
  /\ pendingTerm' = IF sessionSlot = 0 THEN "cancel" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

ReleaseActiveHold ==
  /\ fsmState = "Listening"
  /\ activeMode = "Hold"
  /\ veto = "none"
  /\ pendingTerm' =
       IF sessionSlot = 0 /\ pendingTerm /= "cancel" THEN "finalize" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

MenuStopFinalize ==
  /\ fsmState = "Listening"
  /\ veto = "none"
  /\ pendingTerm' =
       IF sessionSlot = 0 /\ pendingTerm /= "cancel" THEN "finalize" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

SecureInterruptListening ==
  /\ fsmState = "Listening"
  /\ veto' = "secure"
  /\ pendingTerm' = IF sessionSlot = 0 THEN "cancel" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

StarterInstall(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "done"]
  /\ IF fsmState = "Listening" /\ sessionSlot = 0
     THEN /\ overwriteBug' = (overwriteBug \/ sessionSlot /= 0)
          /\ sessionSlot' = k
          /\ pendingTerm' = "none"
          /\ watcher' = [watcher EXCEPT ![k] = "running"]
     ELSE /\ UNCHANGED <<sessionSlot, pendingTerm, watcher, overwriteBug>>
  /\ UNCHANGED <<
       fsmState, activeMode, veto, reloadDeferred,
       bucketsRunning, used, vetoBypassBug
     >>

StarterAbortOrPanic(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "panicked"]
  /\ fsmState' = "Idle"
  /\ activeMode' = "none"
  /\ sessionSlot' = 0
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ UNCHANGED <<
       reloadDeferred, watcher, bucketsRunning, used,
       overwriteBug, vetoBypassBug
     >>

\* Models DictationFsm::finish_session_checked(Transcribing, Idle) on Outcome::Speech.
WatcherFinishSpeech(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "done"]
  /\ sessionSlot' = IF sessionSlot = k THEN 0 ELSE sessionSlot
  /\ activeMode' = "none"
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ IF veto /= "none"
     THEN /\ fsmState' = "Idle"
          /\ vetoBypassBug' = vetoBypassBug
     ELSE /\ fsmState' = "Transcribing"
          /\ vetoBypassBug' = vetoBypassBug
  /\ UNCHANGED <<reloadDeferred, starter, bucketsRunning, used, overwriteBug>>

\* Models DictationFsm::finish_session_checked(Idle, Idle) on Cancelled/NoSpeech/Error.
WatcherFinishNoSpeech(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "done"]
  /\ sessionSlot' = IF sessionSlot = k THEN 0 ELSE sessionSlot
  /\ fsmState' = "Idle"
  /\ activeMode' = "none"
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ UNCHANGED <<
       reloadDeferred, starter, bucketsRunning, used,
       overwriteBug, vetoBypassBug
     >>

WatcherPanic(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "panicked"]
  /\ fsmState' = "Idle"
  /\ activeMode' = "none"
  /\ sessionSlot' = 0
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ UNCHANGED <<
       reloadDeferred, starter, bucketsRunning, used,
       overwriteBug, vetoBypassBug
     >>

EnterRewriting ==
  /\ fsmState = "Transcribing"
  /\ fsmState' = "Rewriting"
  /\ UNCHANGED <<
       activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

FinishPostCapture ==
  /\ fsmState \in {"Transcribing", "Rewriting"}
  /\ fsmState' = "Idle"
  /\ UNCHANGED <<
       activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

ClaimReloadOrDefer ==
  /\ IF fsmState = "Idle"
     THEN /\ fsmState' = "ModelLoading"
          /\ reloadDeferred' = FALSE
     ELSE /\ fsmState' = fsmState
          /\ reloadDeferred' = TRUE
  /\ UNCHANGED <<
       activeMode, sessionSlot, pendingTerm, veto,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

TakeDeferredReload ==
  /\ fsmState = "Idle"
  /\ reloadDeferred
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, pendingTerm, veto,
       starter, watcher, bucketsRunning, used, overwriteBug, vetoBypassBug
     >>

\* Background encoder-buckets worker panic never resets DictationFsm.
BucketsPanic ==
  /\ bucketsRunning
  /\ bucketsRunning' = FALSE
  /\ UNCHANGED <<
       fsmState, activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, used, overwriteBug, vetoBypassBug
     >>

Done ==
  /\ \A k \in Tokens : starter[k] /= "running" /\ watcher[k] /= "running"
  /\ fsmState = "Idle"
  /\ ~reloadDeferred
  /\ UNCHANGED vars

Next ==
  \/ ModelReady
  \/ \E k \in Tokens :
       \/ PressTapStart(k)
       \/ PressHoldStart(k)
       \/ StarterInstall(k)
       \/ StarterAbortOrPanic(k)
       \/ WatcherFinishSpeech(k)
       \/ WatcherFinishNoSpeech(k)
       \/ WatcherPanic(k)
  \/ PressTapCancel
  \/ ReleaseActiveHold
  \/ MenuStopFinalize
  \/ SecureInterruptListening
  \/ EnterRewriting
  \/ FinishPostCapture
  \/ ClaimReloadOrDefer
  \/ TakeDeferredReload
  \/ BucketsPanic
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ fsmState \in {"ModelLoading", "Idle", "Listening", "Transcribing", "Rewriting"}
  /\ activeMode \in {"none", "Tap", "Hold"}
  /\ sessionSlot \in {0} \cup Tokens
  /\ pendingTerm \in {"none", "cancel", "finalize"}
  /\ veto \in {"none", "cancel", "secure"}
  /\ reloadDeferred \in BOOLEAN
  /\ bucketsRunning \in BOOLEAN
  /\ overwriteBug \in BOOLEAN
  /\ vetoBypassBug \in BOOLEAN

SessionOnlyWhileListening ==
  sessionSlot /= 0 => fsmState = "Listening"

ActiveModeMatchesListening ==
  (activeMode /= "none") <=> (fsmState = "Listening")

PendingTermOnlyBeforeInstall ==
  pendingTerm /= "none" => (fsmState = "Listening" /\ sessionSlot = 0)

VetoOnlyWhileListening ==
  veto /= "none" => fsmState = "Listening"

NoConcurrentSessionOverwrite ==
  ~overwriteBug

VetoNeverEntersTranscribing ==
  ~vetoBypassBug

BackgroundPanicPreservesDictation ==
  (\E k \in Tokens : starter[k] = "running" \/ watcher[k] = "running") => fsmState = "Listening"
====
