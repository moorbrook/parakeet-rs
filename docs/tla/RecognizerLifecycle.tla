---- MODULE RecognizerLifecycle ----
EXTENDS Naturals

\* Models src/recognizer_fsm.rs (RecognizerFsm) + src/app.rs reload coordination
\* with DictationFsm:
\* - Booting -> BootFailed | Ready (either loaded diskRev OR unbiased fallback
\*   loadedRev = 0 preserving failedRev = diskRev, failedGen = saveGen).
\* - Ready <-> Reloading (single-flight; active recognizer stays published).
\* - DictationFsm coordination: SupersededWhileReloading uses defer-only
\*   `defer_model_reload_if_busy` so an Idle DictationFsm is NEVER moved to
\*   ModelLoading without a scheduled reload worker (preventing Finding D).
\* - Checking reload while already reloading the exact same (diskRev, saveGen)
\*   does NOT set reloadDeferred.

\* 0 represents unbiased fallback; 1..2 represent disk vocabulary revisions.
DiskRevs == {1, 2}
LoadedRevs == {0, 1, 2}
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
  dictationPhase,
  reloadDeferred

vars == <<
  phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
  failedRev, failedGen, dictationPhase, reloadDeferred
>>

Init ==
  /\ phase = "Booting"
  /\ loadedRev = 99
  /\ diskRev = 1
  /\ saveGen = 0
  /\ attemptRev = 0
  /\ attemptGen = 0
  /\ failedRev = 0
  /\ failedGen = 0
  /\ dictationPhase = "ModelLoading"
  /\ reloadDeferred = FALSE

BootOk ==
  /\ phase = "Booting"
  /\ phase' = "Ready"
  /\ loadedRev' = diskRev
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<diskRev, saveGen, attemptRev, attemptGen, reloadDeferred>>

\* Boot falls back to unbiased greedy decoding (loadedRev = 0) when the initial
\* vocabulary is unreadable/invalid/rejected, recording the failed disk revision
\* so auto-reload does not spin until the file is edited or Settings are saved.
BootOkUnbiasedFallback ==
  /\ phase = "Booting"
  /\ phase' = "Ready"
  /\ loadedRev' = 0
  /\ failedRev' = diskRev
  /\ failedGen' = saveGen
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<diskRev, saveGen, attemptRev, attemptGen, reloadDeferred>>

BootFailed ==
  /\ phase = "Booting"
  /\ phase' = "BootFailed"
  /\ UNCHANGED <<
       loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadDeferred
     >>

DictationStartBusy ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ dictationPhase' = "Busy"
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred
     >>

DictationFinishBusy ==
  /\ dictationPhase = "Busy"
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred
     >>

EditDiskRev ==
  /\ diskRev < 2
  /\ diskRev' = diskRev + 1
  /\ UNCHANGED <<
       phase, loadedRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadDeferred
     >>

NoteSettingsSaved ==
  /\ saveGen < MaxGen
  /\ saveGen' = saveGen + 1
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, attemptRev, attemptGen,
       dictationPhase, reloadDeferred
     >>

\* Reload check when Ready & Needed: claims Idle -> ModelLoading if Idle,
\* or defers when dictation is Busy.
BeginReload ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ loadedRev /= diskRev
  /\ ~(failedRev = diskRev /\ failedGen = saveGen)
  /\ phase' = "Reloading"
  /\ attemptRev' = diskRev
  /\ attemptGen' = saveGen
  /\ dictationPhase' = "ModelLoading"
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, failedRev, failedGen>>

DeferReloadWhileDictationBusy ==
  /\ phase = "Ready"
  /\ dictationPhase = "Busy"
  /\ loadedRev /= diskRev
  /\ ~(failedRev = diskRev /\ failedGen = saveGen)
  /\ reloadDeferred' = TRUE
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase
     >>

\* Calling check_reload while Reloading:
\* - Same (diskRev, saveGen) => AlreadyReloadingCurrent (MUST NOT set reloadDeferred).
\* - Newer (diskRev, saveGen) => SupersededWhileReloading: calls defer-only
\*   `defer_model_reload_if_busy`, NEVER claiming Idle -> ModelLoading.
CheckWhileReloading ==
  /\ phase = "Reloading"
  /\ IF attemptRev = diskRev /\ attemptGen = saveGen
     THEN UNCHANGED reloadDeferred
     ELSE reloadDeferred' =
            IF dictationPhase /= "Idle" THEN TRUE ELSE reloadDeferred
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase
     >>

FinishReloadOk ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ loadedRev' = attemptRev
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<diskRev, saveGen, reloadDeferred>>

FinishReloadErr ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ failedRev' = IF loadedRev /= attemptRev THEN attemptRev ELSE failedRev
  /\ failedGen' = IF loadedRev /= attemptRev THEN attemptGen ELSE failedGen
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, reloadDeferred>>

AbortReloadPanic ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, failedRev, failedGen, reloadDeferred>>

ClearDeferredAtIdle ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ reloadDeferred
  /\ reloadDeferred' = FALSE
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase
     >>

Done ==
  /\ (phase = "BootFailed" \/ (phase = "Ready" /\ dictationPhase = "Idle" /\ ~reloadDeferred))
  /\ UNCHANGED vars

Next ==
  \/ BootOk
  \/ BootOkUnbiasedFallback
  \/ BootFailed
  \/ DictationStartBusy
  \/ DictationFinishBusy
  \/ EditDiskRev
  \/ NoteSettingsSaved
  \/ BeginReload
  \/ DeferReloadWhileDictationBusy
  \/ CheckWhileReloading
  \/ FinishReloadOk
  \/ FinishReloadErr
  \/ AbortReloadPanic
  \/ ClearDeferredAtIdle
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ phase \in {"Booting", "BootFailed", "Ready", "Reloading"}
  /\ loadedRev \in {99} \cup LoadedRevs
  /\ diskRev \in DiskRevs
  /\ saveGen \in 0..MaxGen
  /\ attemptRev \in {0} \cup DiskRevs
  /\ attemptGen \in 0..MaxGen
  /\ failedRev \in {0} \cup DiskRevs
  /\ failedGen \in 0..MaxGen
  /\ dictationPhase \in {"ModelLoading", "Idle", "Busy"}
  /\ reloadDeferred \in BOOLEAN

LoadedMatchesPhase ==
  (loadedRev /= 99) <=> (phase \in {"Ready", "Reloading"})

AttemptOnlyWhileReloading ==
  (attemptRev /= 0) <=> (phase = "Reloading")

CooldownNeverMatchesLoaded ==
  failedRev /= 0 => failedRev /= loadedRev

LoadingNeverOrphaned ==
  (dictationPhase = "ModelLoading") => (phase \in {"Booting", "BootFailed", "Reloading"})

NoSpuriousDoubleReload ==
  (phase = "Reloading" /\ attemptRev = diskRev /\ attemptGen = saveGen) => ~reloadDeferred
====
