---- MODULE DictationLifecycle ----
EXTENDS Naturals

\* Models the fixed dictation FSM and supervised worker isolation in
\* src/dictation_fsm.rs and src/app.rs:
\* - encoder-buckets uses WorkerPanicPolicy::BackgroundOnly and never resets DictationFsm.
\* - DictationFsm::install_session requires state = Listening; otherwise rejects and cancels.
\* - A panicked session-starter or session-watcher invokes recover_from_panic and retires.

Tokens == {1, 2}

VARIABLES
  fsmState,
  sessionSlot,
  pendingTerm,
  starter,
  watcher,
  bucketsRunning,
  used,
  overwriteBug

vars == <<fsmState, sessionSlot, pendingTerm, starter, watcher, bucketsRunning, used, overwriteBug>>

Init ==
  /\ fsmState = "Idle"
  /\ sessionSlot = 0
  /\ pendingTerm = "none"
  /\ starter = [k \in Tokens |-> "idle"]
  /\ watcher = [k \in Tokens |-> "idle"]
  /\ bucketsRunning = TRUE
  /\ used = [k \in Tokens |-> FALSE]
  /\ overwriteBug = FALSE

PressTapStart(k) ==
  /\ k \in Tokens
  /\ ~used[k]
  /\ fsmState = "Idle"
  /\ used' = [used EXCEPT ![k] = TRUE]
  /\ fsmState' = "Listening"
  /\ starter' = [starter EXCEPT ![k] = "running"]
  /\ UNCHANGED <<sessionSlot, pendingTerm, watcher, bucketsRunning, overwriteBug>>

PressTapCancel ==
  /\ fsmState = "Listening"
  /\ IF sessionSlot /= 0
     THEN pendingTerm' = pendingTerm
     ELSE pendingTerm' = "cancel"
  /\ UNCHANGED <<fsmState, sessionSlot, starter, watcher, bucketsRunning, used, overwriteBug>>

\* Fixed install_session: requires fsmState = "Listening". Otherwise rejects and cancels
\* without mutating sessionSlot or pendingTerm and without spawning watcher[k].
StarterInstall(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "done"]
  /\ IF fsmState = "Listening"
     THEN /\ overwriteBug' = (overwriteBug \/ sessionSlot /= 0)
          /\ sessionSlot' = k
          /\ pendingTerm' = "none"
          /\ watcher' = [watcher EXCEPT ![k] = "running"]
     ELSE /\ UNCHANGED <<sessionSlot, pendingTerm, watcher, overwriteBug>>
  /\ UNCHANGED <<fsmState, bucketsRunning, used>>

StarterAbortOrPanic(k) ==
  /\ starter[k] = "running"
  /\ starter' = [starter EXCEPT ![k] = "panicked"]
  /\ fsmState' = "Idle"
  /\ sessionSlot' = 0
  /\ pendingTerm' = "none"
  /\ UNCHANGED <<watcher, bucketsRunning, used, overwriteBug>>

WatcherFinish(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "done"]
  /\ sessionSlot' = IF sessionSlot = k THEN 0 ELSE sessionSlot
  /\ fsmState' = "Idle"
  /\ UNCHANGED <<pendingTerm, starter, bucketsRunning, used, overwriteBug>>

WatcherPanic(k) ==
  /\ watcher[k] = "running"
  /\ watcher' = [watcher EXCEPT ![k] = "panicked"]
  /\ fsmState' = "Idle"
  /\ sessionSlot' = 0
  /\ pendingTerm' = "none"
  /\ UNCHANGED <<starter, bucketsRunning, used, overwriteBug>>

\* Fixed encoder-buckets background worker: panic does not reset DictationFsm.
BucketsPanic ==
  /\ bucketsRunning
  /\ bucketsRunning' = FALSE
  /\ UNCHANGED <<fsmState, sessionSlot, pendingTerm, starter, watcher, used, overwriteBug>>

Done ==
  /\ \A k \in Tokens : starter[k] /= "running" /\ watcher[k] /= "running"
  /\ fsmState = "Idle"
  /\ UNCHANGED vars

Next ==
  \/ \E k \in Tokens :
       \/ PressTapStart(k)
       \/ StarterInstall(k)
       \/ StarterAbortOrPanic(k)
       \/ WatcherFinish(k)
       \/ WatcherPanic(k)
  \/ PressTapCancel
  \/ BucketsPanic
  \/ Done

Spec == Init /\ [][Next]_vars

SessionOnlyWhileListening == sessionSlot /= 0 => fsmState = "Listening"
NoConcurrentSessionOverwrite == ~overwriteBug
BackgroundPanicPreservesDictation ==
  (\E k \in Tokens : starter[k] = "running" \/ watcher[k] = "running") => fsmState = "Listening"
====
