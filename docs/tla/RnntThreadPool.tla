---- MODULE RnntThreadPool ----
EXTENDS Naturals

\* Models native/ParakeetCoreMLWorker/Sources/ParakeetRnntKernels/kernels.c:
\* Persistent spin-then-park thread pool with seq_cst generation + parked_count
\* Dekker handshake and wake_lock/wake_cond barrier.
\*
\* Checks both safety (no concurrent job clobber, valid done_gen bounds, zero
\* lost-wakeup deadlock) and liveness (every dispatched job eventually completes
\* under weak fairness).

Workers == {1, 2}
MaxJobs == 2

VARIABLES
  generation,
  wakeEpoch,
  parkedCount,
  wakeLockHolder,
  doneGen,
  wPc,
  wSeenGen,
  wSeenWake,
  wJobGen,
  dPc,
  dNextGen,
  dSawParked,
  dataRaceBug

vars == <<
  generation, wakeEpoch, parkedCount, wakeLockHolder, doneGen,
  wPc, wSeenGen, wSeenWake, wJobGen,
  dPc, dNextGen, dSawParked, dataRaceBug
>>

Init ==
  /\ generation = 0
  /\ wakeEpoch = 0
  /\ parkedCount = 0
  /\ wakeLockHolder = 0
  /\ doneGen = [w \in Workers |-> 0]
  /\ wPc = [w \in Workers |-> "CheckGen"]
  /\ wSeenGen = [w \in Workers |-> 0]
  /\ wSeenWake = [w \in Workers |-> 0]
  /\ wJobGen = [w \in Workers |-> 0]
  /\ dPc = "Idle"
  /\ dNextGen = 0
  /\ dSawParked = FALSE
  /\ dataRaceBug = FALSE

\* --- Dispatcher (pool_run) ---

DispatchPublishGen ==
  /\ dPc = "Idle"
  /\ generation < MaxJobs
  /\ generation' = generation + 1
  /\ dNextGen' = generation + 1
  /\ dPc' = "CheckParked"
  /\ UNCHANGED <<
       wakeEpoch, parkedCount, wakeLockHolder, doneGen,
       wPc, wSeenGen, wSeenWake, wJobGen, dSawParked, dataRaceBug
     >>

DispatchCheckParked ==
  /\ dPc = "CheckParked"
  /\ IF parkedCount > 0
     THEN /\ dSawParked' = TRUE
          /\ dPc' = "AcquireWake"
     ELSE /\ dSawParked' = FALSE
          /\ dPc' = "WaitDone"
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, wakeLockHolder, doneGen,
       wPc, wSeenGen, wSeenWake, wJobGen, dNextGen, dataRaceBug
     >>

DispatchAcquireWakeAndBroadcast ==
  /\ dPc = "AcquireWake"
  /\ wakeLockHolder = 0
  \* Acquiring wake_lock, broadcasting wake_cond to all Sleeping workers, and releasing:
  /\ wPc' = [w \in Workers |-> IF wPc[w] = "Sleeping" THEN "LockReacquired" ELSE wPc[w]]
  /\ dPc' = "WaitDone"
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, wakeLockHolder, doneGen,
       wSeenGen, wSeenWake, wJobGen, dNextGen, dSawParked, dataRaceBug
     >>

\* parakeet_rnnt_pool_enter pre-wake: bumps wake_epoch and broadcasts if parkedCount > 0.
PoolEnterPreWake ==
  /\ wakeEpoch < MaxJobs
  /\ wakeLockHolder = 0
  /\ wakeEpoch' = wakeEpoch + 1
  /\ wPc' =
       IF parkedCount > 0
       THEN [w \in Workers |-> IF wPc[w] = "Sleeping" THEN "LockReacquired" ELSE wPc[w]]
       ELSE wPc
  /\ UNCHANGED <<
       generation, parkedCount, wakeLockHolder, doneGen,
       wSeenGen, wSeenWake, wJobGen, dPc, dNextGen, dSawParked, dataRaceBug
     >>

DispatchWaitAllDone ==
  /\ dPc = "WaitDone"
  /\ \A w \in Workers : doneGen[w] >= dNextGen
  /\ dPc' = "Idle"
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, wakeLockHolder, doneGen,
       wPc, wSeenGen, wSeenWake, wJobGen, dNextGen, dSawParked, dataRaceBug
     >>

\* --- Worker w (pool_worker_main) ---

WorkerCheckGen(w) ==
  /\ wPc[w] = "CheckGen"
  /\ IF generation /= wSeenGen[w]
     THEN /\ wJobGen' = [wJobGen EXCEPT ![w] = generation]
          /\ wPc' = [wPc EXCEPT ![w] = "RunWork"]
     ELSE /\ wPc' = [wPc EXCEPT ![w] = "AcquireWake"]
          /\ UNCHANGED wJobGen
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, wakeLockHolder, doneGen,
       wSeenGen, wSeenWake, dPc, dNextGen, dSawParked, dataRaceBug
     >>

WorkerAcquireWakeAndIncParked(w) ==
  /\ wPc[w] = "AcquireWake"
  /\ wakeLockHolder = 0
  /\ wakeLockHolder' = w
  /\ parkedCount' = parkedCount + 1
  /\ wPc' = [wPc EXCEPT ![w] = "RecheckInLock"]
  /\ UNCHANGED <<
       generation, wakeEpoch, doneGen, wSeenGen, wSeenWake, wJobGen,
       dPc, dNextGen, dSawParked, dataRaceBug
     >>

WorkerRecheckInLock(w) ==
  /\ wPc[w] = "RecheckInLock"
  /\ wakeLockHolder = w
  /\ IF generation /= wSeenGen[w] \/ wakeEpoch /= wSeenWake[w]
     THEN /\ wSeenWake' = [wSeenWake EXCEPT ![w] = wakeEpoch]
          /\ parkedCount' = parkedCount - 1
          /\ wakeLockHolder' = 0
          /\ IF generation /= wSeenGen[w]
             THEN /\ wJobGen' = [wJobGen EXCEPT ![w] = generation]
                  /\ wPc' = [wPc EXCEPT ![w] = "RunWork"]
             ELSE /\ wPc' = [wPc EXCEPT ![w] = "CheckGen"]
                  /\ UNCHANGED wJobGen
     ELSE \* pthread_cond_wait atomically releases wake_lock and sleeps
          /\ wakeLockHolder' = 0
          /\ wPc' = [wPc EXCEPT ![w] = "Sleeping"]
          /\ UNCHANGED <<parkedCount, wSeenWake, wJobGen>>
  /\ UNCHANGED <<generation, wakeEpoch, doneGen, wSeenGen, dPc, dNextGen, dSawParked, dataRaceBug>>

WorkerReacquireAfterWake(w) ==
  /\ wPc[w] = "LockReacquired"
  /\ wakeLockHolder = 0
  /\ wakeLockHolder' = w
  /\ wPc' = [wPc EXCEPT ![w] = "RecheckInLock"]
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, doneGen,
       wSeenGen, wSeenWake, wJobGen, dPc, dNextGen, dSawParked, dataRaceBug
     >>

WorkerFinishWork(w) ==
  /\ wPc[w] = "RunWork"
  /\ dataRaceBug' = (dataRaceBug \/ dPc = "Idle" \/ wJobGen[w] /= generation)
  /\ wSeenGen' = [wSeenGen EXCEPT ![w] = wJobGen[w]]
  /\ doneGen' = [doneGen EXCEPT ![w] = wJobGen[w]]
  /\ wPc' = [wPc EXCEPT ![w] = "CheckGen"]
  /\ UNCHANGED <<
       generation, wakeEpoch, parkedCount, wakeLockHolder,
       wSeenWake, wJobGen, dPc, dNextGen, dSawParked
     >>

Done ==
  /\ dPc = "Idle"
  /\ generation = MaxJobs
  /\ \A w \in Workers : doneGen[w] = MaxJobs
  /\ UNCHANGED vars

Next ==
  \/ DispatchPublishGen
  \/ DispatchCheckParked
  \/ DispatchAcquireWakeAndBroadcast
  \/ DispatchWaitAllDone
  \/ PoolEnterPreWake
  \/ \E w \in Workers :
       \/ WorkerCheckGen(w)
       \/ WorkerAcquireWakeAndIncParked(w)
       \/ WorkerRecheckInLock(w)
       \/ WorkerReacquireAfterWake(w)
       \/ WorkerFinishWork(w)
  \/ Done

Fairness ==
  /\ WF_vars(DispatchCheckParked)
  /\ WF_vars(DispatchAcquireWakeAndBroadcast)
  /\ WF_vars(DispatchWaitAllDone)
  /\ \A w \in Workers :
       /\ WF_vars(WorkerCheckGen(w))
       /\ WF_vars(WorkerAcquireWakeAndIncParked(w))
       /\ WF_vars(WorkerRecheckInLock(w))
       /\ WF_vars(WorkerReacquireAfterWake(w))
       /\ WF_vars(WorkerFinishWork(w))

Spec == Init /\ [][Next]_vars /\ Fairness

TypeOK ==
  /\ generation \in 0..MaxJobs
  /\ wakeEpoch \in 0..MaxJobs
  /\ parkedCount \in 0..2
  /\ wakeLockHolder \in {0} \cup Workers
  /\ \A w \in Workers : doneGen[w] \in 0..MaxJobs
  /\ \A w \in Workers : wPc[w] \in {"CheckGen", "AcquireWake", "RecheckInLock", "Sleeping", "LockReacquired", "RunWork"}
  /\ dPc \in {"Idle", "CheckParked", "AcquireWake", "WaitDone"}
  /\ dataRaceBug \in BOOLEAN

NoJobDataRace == ~dataRaceBug

DoneNeverExceedsGeneration ==
  \A w \in Workers : doneGen[w] <= generation

IdleMeansAllWorkersCaughtUp ==
  dPc = "Idle" => \A w \in Workers : doneGen[w] = generation

\* Liveness: every dispatched job eventually returns to Idle (no lost-wakeup hang).
EveryDispatchCompletes ==
  [](dPc /= "Idle" => <>(dPc = "Idle"))
====
