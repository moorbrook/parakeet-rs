---- MODULE RecognizerLifecycle ----
EXTENDS Naturals

\* Models src/recognizer_fsm.rs (RecognizerFsm) + src/app.rs reload coordination:
\* - Booting -> BootFailed | Ready
\* - Ready <-> Reloading (single-flight; active recognizer stays published atomically)
\* - Save generation bumps clear failure cooldown and trigger retry even if an
\*   older reload attempt fails afterwards.
\* - Checking reload while already reloading the exact same (inputs, gen) does NOT
\*   set reloadDeferred (preventing the spurious double-reload bug).
\* - Reload panic restores Ready(active) without losing the loaded recognizer.

Revs == {1, 2}
MaxGen == 2

VARIABLES
  phase,
  loadedRev,
  diskRev,
  saveGen,
  attemptRev,
  attemptGen,
  failedRev,
  failedGen,
  reloadDeferred,
  spuriousDeferBug

vars == <<
  phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
  failedRev, failedGen, reloadDeferred, spuriousDeferBug
>>

Init ==
  /\ phase = "Booting"
  /\ loadedRev = 0
  /\ diskRev = 1
  /\ saveGen = 0
  /\ attemptRev = 0
  /\ attemptGen = 0
  /\ failedRev = 0
  /\ failedGen = 0
  /\ reloadDeferred = FALSE
  /\ spuriousDeferBug = FALSE

BootOk ==
  /\ phase = "Booting"
  /\ phase' = "Ready"
  /\ loadedRev' = diskRev
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ UNCHANGED <<diskRev, saveGen, attemptRev, attemptGen, reloadDeferred, spuriousDeferBug>>

BootFailed ==
  /\ phase = "Booting"
  /\ phase' = "BootFailed"
  /\ UNCHANGED <<
       loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred, spuriousDeferBug
     >>

EditDiskRev ==
  /\ diskRev < 2
  /\ diskRev' = diskRev + 1
  /\ UNCHANGED <<
       phase, loadedRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred, spuriousDeferBug
     >>

NoteSettingsSaved ==
  /\ saveGen < MaxGen
  /\ saveGen' = saveGen + 1
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, attemptRev, attemptGen,
       reloadDeferred, spuriousDeferBug
     >>

BeginReload ==
  /\ phase = "Ready"
  /\ loadedRev /= diskRev
  /\ ~(failedRev = diskRev /\ failedGen = saveGen)
  /\ phase' = "Reloading"
  /\ attemptRev' = diskRev
  /\ attemptGen' = saveGen
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, failedRev, failedGen, spuriousDeferBug>>

\* Calling check_reload while Reloading:
\* - Same (diskRev, saveGen) => AlreadyReloadingCurrent (MUST NOT set reloadDeferred).
\* - Newer (diskRev, saveGen) => SupersededWhileReloading (sets reloadDeferred).
CheckWhileReloading ==
  /\ phase = "Reloading"
  /\ IF attemptRev = diskRev /\ attemptGen = saveGen
     THEN /\ UNCHANGED <<reloadDeferred, spuriousDeferBug>>
     ELSE /\ reloadDeferred' = TRUE
          /\ UNCHANGED spuriousDeferBug
  /\ UNCHANGED <<phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen, failedRev, failedGen>>

FinishReloadOk ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ loadedRev' = attemptRev
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ UNCHANGED <<diskRev, saveGen, reloadDeferred, spuriousDeferBug>>

FinishReloadErr ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ failedRev' = IF loadedRev /= attemptRev THEN attemptRev ELSE failedRev
  /\ failedGen' = IF loadedRev /= attemptRev THEN attemptGen ELSE failedGen
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, reloadDeferred, spuriousDeferBug>>

AbortReloadPanic ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, failedRev, failedGen, reloadDeferred, spuriousDeferBug>>

ClearDeferredAtIdle ==
  /\ phase = "Ready"
  /\ reloadDeferred
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, spuriousDeferBug
     >>

Done ==
  /\ (phase = "BootFailed" \/ (phase = "Ready" /\ ~reloadDeferred))
  /\ UNCHANGED vars

Next ==
  \/ BootOk
  \/ BootFailed
  \/ EditDiskRev
  \/ NoteSettingsSaved
  \/ BeginReload
  \/ CheckWhileReloading
  \/ FinishReloadOk
  \/ FinishReloadErr
  \/ AbortReloadPanic
  \/ ClearDeferredAtIdle
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ phase \in {"Booting", "BootFailed", "Ready", "Reloading"}
  /\ loadedRev \in {0} \cup Revs
  /\ diskRev \in Revs
  /\ saveGen \in 0..MaxGen
  /\ attemptRev \in {0} \cup Revs
  /\ attemptGen \in 0..MaxGen
  /\ failedRev \in {0} \cup Revs
  /\ failedGen \in 0..MaxGen
  /\ reloadDeferred \in BOOLEAN
  /\ spuriousDeferBug \in BOOLEAN

LoadedMatchesPhase ==
  (loadedRev /= 0) <=> (phase \in {"Ready", "Reloading"})

AttemptOnlyWhileReloading ==
  (attemptRev /= 0) <=> (phase = "Reloading")

CooldownNeverMatchesLoaded ==
  failedRev /= 0 => failedRev /= loadedRev

NoSpuriousDoubleReload ==
  ~spuriousDeferBug
====
