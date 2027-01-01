---- MODULE DictationLifecycle ----
EXTENDS Naturals

\* Models src/dictation_fsm.rs (DictationFsm) + src/app.rs supervised workers:
\* - All 5 DictationState phases: ModelLoading, Idle, Listening, Transcribing, Rewriting.
\* - Pinned ActiveSessionMode (Tap | Hold | CapsLock), generation ownership (activeGen),
\*   cold-start pendingTerm, veto dominance (secure > cancel > none), generation-fenced
\*   starter abort / watcher completion / rewriting / post-capture completion, shutdown
\*   (take_for_shutdown) with stale completion rejection, defer-only reload while busy,
\*   and background worker isolation.

Tokens == {1, 2}

VARIABLES
  fsmState,
  activeMode,
  activeGen,
  sessionSlot,
  pendingTerm,
  veto,
  reloadDeferred,
  starter,
  watcher,
  bucketsRunning,
  used,
  vetoed,
  transcribed

vars == <<
  fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto,
  reloadDeferred, starter, watcher, bucketsRunning, used, vetoed, transcribed
>>

Init ==
  /\ fsmState = "ModelLoading"
  /\ activeMode = "none"
  /\ activeGen = 0
  /\ sessionSlot = 0
  /\ pendingTerm = "none"
  /\ veto = "none"
  /\ reloadDeferred = FALSE
  /\ starter = [k \in Tokens |-> "idle"]
  /\ watcher = [k \in Tokens |-> "idle"]
  /\ bucketsRunning = TRUE
  /\ used = [k \in Tokens |-> FALSE]
  /\ vetoed = [k \in Tokens |-> FALSE]
  /\ transcribed = [k \in Tokens |-> FALSE]

ModelReady ==
  /\ fsmState = "ModelLoading"
  /\ fsmState' = "Idle"
  /\ UNCHANGED <<
       activeMode, activeGen, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

PressTapStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ activeMode' = "Tap"
  /\ activeGen' = k
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<
       sessionSlot, reloadDeferred, watcher, bucketsRunning, vetoed, transcribed
     >>

PressHoldStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ activeMode' = "Hold"
  /\ activeGen' = k
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<
       sessionSlot, reloadDeferred, watcher, bucketsRunning, vetoed, transcribed
     >>

PressCapsLockStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ activeMode' = "CapsLock"
  /\ activeGen' = k
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<
       sessionSlot, reloadDeferred, watcher, bucketsRunning, vetoed, transcribed
     >>

PressTapCancel ==
  /\ fsmState = "Listening"
  /\ activeMode = "Tap"
  /\ veto' = IF veto = "none" THEN "cancel" ELSE veto
  /\ vetoed' = [vetoed EXCEPT ![activeGen] = TRUE]
  /\ pendingTerm' = IF sessionSlot = 0 THEN "cancel" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, reloadDeferred,
       starter, watcher, bucketsRunning, used, transcribed
     >>

ReleaseActiveHold ==
  /\ fsmState = "Listening"
  /\ activeMode = "Hold"
  /\ veto = "none"
  /\ pendingTerm' =
       IF sessionSlot = 0 /\ pendingTerm /= "cancel" THEN "finalize" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

PressCapsLockFinish ==
  /\ fsmState = "Listening"
  /\ activeMode = "CapsLock"
  /\ veto = "none"
  /\ pendingTerm' =
       IF sessionSlot = 0 /\ pendingTerm /= "cancel" THEN "finalize" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

MenuStopFinalize ==
  /\ fsmState = "Listening"
  /\ veto = "none"
  /\ pendingTerm' =
       IF sessionSlot = 0 /\ pendingTerm /= "cancel" THEN "finalize" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

SecureInterruptListening ==
  /\ fsmState = "Listening"
  /\ veto' = "secure"
  /\ vetoed' = [vetoed EXCEPT ![activeGen] = TRUE]
  /\ pendingTerm' = IF sessionSlot = 0 THEN "cancel" ELSE pendingTerm
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, reloadDeferred,
       starter, watcher, bucketsRunning, used, transcribed
     >>

StarterInstall(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "done"]
  /\ IF fsmState = "Listening" /\ activeGen = k /\ sessionSlot = 0
     THEN /\ sessionSlot' = k
          /\ pendingTerm' = "none"
          /\ watcher' = [watcher EXCEPT ![k] = "running"]
     ELSE /\ UNCHANGED <<sessionSlot, pendingTerm, watcher>>
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, veto, reloadDeferred,
       bucketsRunning, used, vetoed, transcribed
     >>

\* Generation-fenced starter abort: ignored if k no longer owns Listening.
StarterAbortOrPanic(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "panicked"]
  /\ IF fsmState = "Listening" /\ activeGen = k
     THEN /\ fsmState' = "Idle"
          /\ activeMode' = "none"
          /\ activeGen' = 0
          /\ sessionSlot' = 0
          /\ pendingTerm' = "none"
          /\ veto' = "none"
     ELSE UNCHANGED <<fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto>>
  /\ UNCHANGED <<reloadDeferred, watcher, bucketsRunning, used, vetoed, transcribed>>

\* Generation-fenced finish_session_checked_for(k, Transcribing, Idle).
WatcherFinishSpeech(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "done"]
  /\ IF fsmState = "Listening" /\ activeGen = k
     THEN /\ sessionSlot' = 0
          /\ activeMode' = "none"
          /\ pendingTerm' = "none"
          /\ veto' = "none"
          /\ IF veto /= "none"
             THEN /\ fsmState' = "Idle"
                  /\ activeGen' = 0
                  /\ UNCHANGED transcribed
             ELSE /\ fsmState' = "Transcribing"
                  /\ activeGen' = k
                  /\ transcribed' = [transcribed EXCEPT ![k] = TRUE]
     ELSE UNCHANGED <<fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto, transcribed>>
  /\ UNCHANGED <<reloadDeferred, starter, bucketsRunning, used, vetoed>>

\* Generation-fenced finish_session_checked_for(k, Idle, Idle).
WatcherFinishNoSpeech(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "done"]
  /\ IF fsmState = "Listening" /\ activeGen = k
     THEN /\ sessionSlot' = 0
          /\ fsmState' = "Idle"
          /\ activeMode' = "none"
          /\ activeGen' = 0
          /\ pendingTerm' = "none"
          /\ veto' = "none"
     ELSE UNCHANGED <<fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto>>
  /\ UNCHANGED <<reloadDeferred, starter, bucketsRunning, used, vetoed, transcribed>>

WatcherPanic(k) ==
  /\ watcher[k] \in {"running", "done"}
  /\ watcher' = [watcher EXCEPT ![k] = "panicked"]
  /\ IF activeGen = k /\ fsmState \in {"Listening", "Transcribing", "Rewriting"}
     THEN /\ fsmState' = "Idle"
          /\ activeMode' = "none"
          /\ activeGen' = 0
          /\ sessionSlot' = 0
          /\ pendingTerm' = "none"
          /\ veto' = "none"
     ELSE UNCHANGED <<fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto>>
  /\ UNCHANGED <<reloadDeferred, starter, bucketsRunning, used, vetoed, transcribed>>

\* Generation-fenced enter_rewriting_for(k).
EnterRewriting(k) ==
  /\ k \in Tokens
  /\ fsmState = "Transcribing"
  /\ activeGen = k
  /\ fsmState' = "Rewriting"
  /\ UNCHANGED <<
       activeMode, activeGen, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

\* Generation-fenced complete_session_for(k, Idle).
FinishPostCapture(k) ==
  /\ k \in Tokens
  /\ fsmState \in {"Transcribing", "Rewriting"}
  /\ activeGen = k
  /\ fsmState' = "Idle"
  /\ activeGen' = 0
  /\ UNCHANGED <<
       activeMode, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

\* Models take_for_shutdown(Idle) / recover(Idle): atomically clears any live
\* session, post-capture owner, or ModelLoading state; stale workers remain
\* fenced by activeGen.
Shutdown ==
  /\ fsmState \in {"ModelLoading", "Listening", "Transcribing", "Rewriting"}
  /\ fsmState' = "Idle"
  /\ activeMode' = "none"
  /\ activeGen' = 0
  /\ sessionSlot' = 0
  /\ pendingTerm' = "none"
  /\ veto' = "none"
  /\ UNCHANGED <<reloadDeferred, starter, watcher, bucketsRunning, used, vetoed, transcribed>>

ClaimReloadOrDefer ==
  /\ IF fsmState = "Idle"
     THEN /\ fsmState' = "ModelLoading"
          /\ reloadDeferred' = FALSE
     ELSE /\ fsmState' = fsmState
          /\ reloadDeferred' = TRUE
  /\ UNCHANGED <<
       activeMode, activeGen, sessionSlot, pendingTerm, veto,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

\* Defer-only operation used on SupersededWhileReloading (never claims Idle).
DeferReloadIfBusy ==
  /\ IF fsmState = "Idle"
     THEN UNCHANGED reloadDeferred
     ELSE reloadDeferred' = TRUE
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

TakeDeferredReload ==
  /\ fsmState = "Idle"
  /\ reloadDeferred
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto,
       starter, watcher, bucketsRunning, used, vetoed, transcribed
     >>

\* Background encoder-buckets worker panic never resets DictationFsm.
BucketsPanic ==
  /\ bucketsRunning
  /\ bucketsRunning' = FALSE
  /\ UNCHANGED <<
       fsmState, activeMode, activeGen, sessionSlot, pendingTerm, veto, reloadDeferred,
       starter, watcher, used, vetoed, transcribed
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
       \/ PressCapsLockStart(k)
       \/ StarterInstall(k)
       \/ StarterAbortOrPanic(k)
       \/ WatcherFinishSpeech(k)
       \/ WatcherFinishNoSpeech(k)
       \/ WatcherPanic(k)
       \/ EnterRewriting(k)
       \/ FinishPostCapture(k)
  \/ PressTapCancel
  \/ ReleaseActiveHold
  \/ PressCapsLockFinish
  \/ MenuStopFinalize
  \/ SecureInterruptListening
  \/ Shutdown
  \/ ClaimReloadOrDefer
  \/ DeferReloadIfBusy
  \/ TakeDeferredReload
  \/ BucketsPanic
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ fsmState \in {"ModelLoading", "Idle", "Listening", "Transcribing", "Rewriting"}
  /\ activeMode \in {"none", "Tap", "Hold", "CapsLock"}
  /\ activeGen \in {0} \cup Tokens
  /\ sessionSlot \in {0} \cup Tokens
  /\ pendingTerm \in {"none", "cancel", "finalize"}
  /\ veto \in {"none", "cancel", "secure"}
  /\ reloadDeferred \in BOOLEAN
  /\ bucketsRunning \in BOOLEAN
  /\ vetoed \in [Tokens -> BOOLEAN]
  /\ transcribed \in [Tokens -> BOOLEAN]

SessionOnlyWhileListening ==
  sessionSlot /= 0 => fsmState = "Listening"

ActiveModeMatchesListening ==
  (activeMode /= "none") <=> (fsmState = "Listening")

ActiveGenMatchesBusy ==
  (activeGen /= 0) <=> (fsmState \in {"Listening", "Transcribing", "Rewriting"})

SessionMatchesActiveGen ==
  sessionSlot /= 0 => sessionSlot = activeGen

PendingTermOnlyBeforeInstall ==
  pendingTerm /= "none" => (fsmState = "Listening" /\ sessionSlot = 0)

VetoOnlyWhileListening ==
  veto /= "none" => fsmState = "Listening"

VetoNeverEntersTranscribing ==
  \A k \in Tokens : ~(vetoed[k] /\ transcribed[k])

BackgroundPanicPreservesDictation ==
  (activeGen /= 0 /\ (starter[activeGen] = "running" \/ watcher[activeGen] = "running")) =>
    fsmState = "Listening"
====
