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
  reloadDeferred,
  reloadTicket,
  competingClaim

vars == <<
  phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
  failedRev, failedGen, dictationPhase, reloadDeferred, reloadTicket,
  competingClaim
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
  /\ reloadTicket = "none"
  /\ competingClaim = FALSE

\* Step 1 of boot completion: publishes LoadedRecognizer under RecognizerFsm's
\* lock while DictationFsm is still ModelLoading (reloadTicket = "finishing").
\* Boot may complete with an earlier disk revision when diskRev changed during boot.
BootOk ==
  /\ phase = "Booting"
  /\ phase' = "Ready"
  /\ \E rev \in 1..diskRev : loadedRev' = rev
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ reloadTicket' = "finishing"
  /\ UNCHANGED <<
       diskRev, saveGen, attemptRev, attemptGen, dictationPhase,
       reloadDeferred, competingClaim
     >>

\* Boot falls back to unbiased greedy decoding (loadedRev = 0) when the initial
\* vocabulary is unreadable/invalid/rejected, recording the exact failed disk
\* revision (which may predate a concurrent disk edit) so auto-reload does not spin.
BootOkUnbiasedFallback ==
  /\ phase = "Booting"
  /\ phase' = "Ready"
  /\ loadedRev' = 0
  /\ \E rev \in 1..diskRev : failedRev' = rev
  /\ \E g \in 0..saveGen : failedGen' = g
  /\ reloadTicket' = "finishing"
  /\ UNCHANGED <<
       diskRev, saveGen, attemptRev, attemptGen, dictationPhase,
       reloadDeferred, competingClaim
     >>

BootFailed ==
  /\ phase = "Booting"
  /\ phase' = "BootFailed"
  /\ UNCHANGED <<
       loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadDeferred, reloadTicket,
       competingClaim
     >>

DictationStartBusy ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ reloadTicket = "none"
  /\ dictationPhase' = "Busy"
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred, reloadTicket, competingClaim
     >>

DictationFinishBusy ==
  /\ dictationPhase = "Busy"
  /\ dictationPhase' = "Idle"
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred, reloadTicket, competingClaim
     >>

EditDiskRev ==
  /\ diskRev < 2
  /\ diskRev' = diskRev + 1
  /\ UNCHANGED <<
       phase, loadedRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadDeferred, reloadTicket,
       competingClaim
     >>

NoteSettingsSaved ==
  /\ saveGen < MaxGen
  /\ saveGen' = saveGen + 1
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, attemptRev, attemptGen,
       dictationPhase, reloadDeferred, reloadTicket, competingClaim
     >>

\* Step 1 of reload_asr (two-lock schedule): claims DictationFsm Idle -> ModelLoading
\* BEFORE acquiring RecognizerFsm's lock, producing the legitimate intermediate
\* (phase = "Ready", dictationPhase = "ModelLoading", reloadTicket = "starting") state.
ClaimReloadStart ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ reloadTicket = "none"
  /\ loadedRev /= diskRev
  /\ ~(failedRev = diskRev /\ failedGen = saveGen)
  /\ dictationPhase' = "ModelLoading"
  /\ reloadTicket' = "starting"
  /\ reloadDeferred' = FALSE
  /\ competingClaim' = FALSE
  /\ UNCHANGED <<phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen, failedRev, failedGen>>

\* Step 2 of reload_asr: enters RecognizerFsm Reloading after claiming DictationFsm.
\* Because saveGen/diskRev may advance between check_reload/ClaimReloadStart and
\* begin_reload, attemptRev/attemptGen reflect the values captured before entry.
EnterReloading ==
  /\ phase = "Ready"
  /\ dictationPhase = "ModelLoading"
  /\ reloadTicket = "starting"
  /\ phase' = "Reloading"
  /\ \E rev \in 1..diskRev : attemptRev' = rev
  /\ \E g \in 0..saveGen : attemptGen' = g
  /\ reloadTicket' = "none"
  /\ UNCHANGED <<
       loadedRev, diskRev, saveGen, failedRev, failedGen, dictationPhase,
       reloadDeferred, competingClaim
     >>

DeferReloadWhileDictationBusy ==
  /\ phase = "Ready"
  /\ dictationPhase \in {"Busy", "ModelLoading"}
  /\ loadedRev /= diskRev
  /\ ~(failedRev = diskRev /\ failedGen = saveGen)
  /\ reloadDeferred' = TRUE
  /\ competingClaim' = (competingClaim \/ (reloadTicket = "starting"))
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadTicket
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
       failedRev, failedGen, dictationPhase, reloadTicket, competingClaim
     >>

\* Step 1 of reload completion: updates RecognizerFsm Reloading -> Ready BEFORE
\* DictationFsm returns ModelLoading -> Idle (reloadTicket = "finishing").
FinishReloadOk ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ \E rev \in 1..diskRev : loadedRev' = rev
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ failedRev' = 0
  /\ failedGen' = 0
  /\ reloadTicket' = "finishing"
  /\ UNCHANGED <<diskRev, saveGen, dictationPhase, reloadDeferred, competingClaim>>

FinishReloadErr ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ \E blamed \in 1..diskRev :
       /\ failedRev' = IF loadedRev /= blamed THEN blamed ELSE failedRev
       /\ failedGen' = IF loadedRev /= blamed THEN attemptGen ELSE failedGen
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ reloadTicket' = "finishing"
  /\ UNCHANGED <<loadedRev, diskRev, saveGen, dictationPhase, reloadDeferred, competingClaim>>

AbortReloadPanic ==
  /\ phase = "Reloading"
  /\ phase' = "Ready"
  /\ attemptRev' = 0
  /\ attemptGen' = 0
  /\ reloadTicket' = "finishing"
  /\ UNCHANGED <<
       loadedRev, diskRev, saveGen, failedRev, failedGen, dictationPhase,
       reloadDeferred, competingClaim
     >>

\* Step 2 of boot/reload completion: returns DictationFsm ModelLoading -> Idle
\* after RecognizerFsm is Ready.
CompleteReloadToIdle ==
  /\ phase = "Ready"
  /\ dictationPhase = "ModelLoading"
  /\ reloadTicket = "finishing"
  /\ dictationPhase' = "Idle"
  /\ reloadTicket' = "none"
  /\ competingClaim' = FALSE
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, reloadDeferred
     >>

ClearDeferredAtIdle ==
  /\ phase = "Ready"
  /\ dictationPhase = "Idle"
  /\ reloadTicket = "none"
  /\ reloadDeferred
  /\ reloadDeferred' = FALSE
  /\ competingClaim' = FALSE
  /\ UNCHANGED <<
       phase, loadedRev, diskRev, saveGen, attemptRev, attemptGen,
       failedRev, failedGen, dictationPhase, reloadTicket
     >>

Done ==
  /\ (phase = "BootFailed" \/ (phase = "Ready" /\ dictationPhase = "Idle" /\ reloadTicket = "none" /\ ~reloadDeferred))
  /\ UNCHANGED vars

Next ==
  \/ BootOk
  \/ BootOkUnbiasedFallback
  \/ BootFailed
  \/ DictationStartBusy
  \/ DictationFinishBusy
  \/ EditDiskRev
  \/ NoteSettingsSaved
  \/ ClaimReloadStart
  \/ EnterReloading
  \/ DeferReloadWhileDictationBusy
  \/ CheckWhileReloading
  \/ FinishReloadOk
  \/ FinishReloadErr
  \/ AbortReloadPanic
  \/ CompleteReloadToIdle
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
  /\ reloadTicket \in {"none", "starting", "finishing"}
  /\ competingClaim \in BOOLEAN

LoadedMatchesPhase ==
  (loadedRev /= 99) <=> (phase \in {"Ready", "Reloading"})

AttemptOnlyWhileReloading ==
  (attemptRev /= 0) <=> (phase = "Reloading")

CooldownNeverMatchesLoaded ==
  failedRev /= 0 => failedRev /= loadedRev

LoadingNeverOrphaned ==
  (dictationPhase = "ModelLoading") =>
    (phase \in {"Booting", "BootFailed", "Reloading"} \/ reloadTicket /= "none")

NoSpuriousDoubleReload ==
  (phase = "Reloading" /\ attemptRev = diskRev /\ attemptGen = saveGen /\ ~competingClaim) =>
    ~reloadDeferred
====
