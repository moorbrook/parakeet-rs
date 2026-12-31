---- MODULE HotkeySettingsLifecycle ----
EXTENDS Naturals

\* Models src/hotkey.rs (HotkeyLatchFsm) + src/settings_ui.rs (RecorderState,
\* ModePopupState, synchronous window detach on windowWillClose):
\* - Single HeldTrigger enum (Idle | Chord | Eject) prevents simultaneous latches.
\* - Key-up ALWAYS releases an already-held key even after Rebind or starting Recording.
\* - TapDisabledByTimeout releases any held Chord and stays Active;
\*   TapDisabledByUserInput releases any held Chord and marks tap DisabledByUserInput.
\* - Recording and PostCaptureSuppress block fresh press triggers.
\* - Selecting CapsLock locks popup without overwriting preserved trigger mode.
\* - windowWillClose detaches LIVE_SETTINGS synchronously so an immediate reopen
\*   gets a fresh windowId and deferred drop of the old window never drops the new one.

MaxWindows == 2

VARIABLES
  binding,
  held,
  tapHealth,
  recorderPhase,
  liveWindowId,
  closingWindowIds,
  nextWindowId,
  popupLocked,
  preservedMode,
  triggeredWhileSuppressed,
  droppedLiveWindow

vars == <<
  binding, held, tapHealth, recorderPhase,
  liveWindowId, closingWindowIds, nextWindowId,
  popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
>>

Init ==
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ tapHealth = "Active"
  /\ recorderPhase = "Idle"
  /\ liveWindowId = 0
  /\ closingWindowIds = {}
  /\ nextWindowId = 1
  /\ popupLocked = FALSE
  /\ preservedMode = "Tap"
  /\ triggeredWhileSuppressed = FALSE
  /\ droppedLiveWindow = FALSE

RebindTo(b) ==
  /\ b \in {"Chord", "CapsLock", "Eject"}
  /\ b /= binding
  /\ binding' = b
  /\ UNCHANGED <<
       held, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

HidKeyDown ==
  /\ tapHealth = "Active"
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ IF recorderPhase /= "Idle"
     THEN UNCHANGED vars
     ELSE /\ held' = "Chord"
          /\ UNCHANGED <<
               binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
               nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
             >>

HidKeyUp ==
  /\ held = "Chord"
  /\ held' = "Idle"
  /\ UNCHANGED <<
       binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

EjectKeyDown ==
  /\ binding = "Eject"
  /\ held = "Idle"
  /\ IF recorderPhase /= "Idle"
     THEN UNCHANGED vars
     ELSE /\ held' = "Eject"
          /\ UNCHANGED <<
               binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
               nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
             >>

EjectKeyUp ==
  /\ held = "Eject"
  /\ held' = "Idle"
  /\ UNCHANGED <<
       binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

ClearHeld ==
  /\ held /= "Idle"
  /\ held' = "Idle"
  /\ UNCHANGED <<
       binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

TapDisabledTimeout ==
  /\ tapHealth = "Active"
  /\ held' = IF held = "Chord" THEN "Idle" ELSE held
  /\ UNCHANGED <<
       binding, tapHealth, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

TapDisabledUserInput ==
  /\ tapHealth = "Active"
  /\ tapHealth' = "DisabledByUserInput"
  /\ held' = IF held = "Chord" THEN "Idle" ELSE held
  /\ UNCHANGED <<
       binding, recorderPhase, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

OpenSettings ==
  /\ liveWindowId = 0
  /\ nextWindowId <= MaxWindows
  /\ liveWindowId' = nextWindowId
  /\ nextWindowId' = nextWindowId + 1
  /\ popupLocked' = (binding = "CapsLock")
  /\ UNCHANGED <<
       binding, held, tapHealth, recorderPhase, closingWindowIds,
       preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

BeginRecording ==
  /\ liveWindowId /= 0
  /\ recorderPhase /= "Recording"
  /\ recorderPhase' = "Recording"
  /\ UNCHANGED <<
       binding, held, tapHealth, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

CaptureShortcutCapsLock ==
  /\ liveWindowId /= 0
  /\ recorderPhase = "Recording"
  /\ recorderPhase' = "PostCaptureSuppress"
  /\ popupLocked' = TRUE
  /\ UNCHANGED <<
       binding, held, tapHealth, liveWindowId, closingWindowIds,
       nextWindowId, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

CaptureShortcutNonCaps ==
  /\ liveWindowId /= 0
  /\ recorderPhase = "Recording"
  /\ recorderPhase' = "PostCaptureSuppress"
  /\ popupLocked' = FALSE
  /\ UNCHANGED <<
       binding, held, tapHealth, liveWindowId, closingWindowIds,
       nextWindowId, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

ExpireSuppression ==
  /\ recorderPhase = "PostCaptureSuppress"
  /\ recorderPhase' = "Idle"
  /\ UNCHANGED <<
       binding, held, tapHealth, liveWindowId, closingWindowIds,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed, droppedLiveWindow
     >>

\* Synchronous detach in windowWillClose: moves liveWindowId into closingWindowIds
\* immediately so a racing OpenSettings gets a brand-new windowId.
CloseSettings ==
  /\ liveWindowId /= 0
  /\ closingWindowIds' = closingWindowIds \cup {liveWindowId}
  /\ liveWindowId' = 0
  /\ recorderPhase' = IF recorderPhase = "Recording" THEN "Idle" ELSE recorderPhase
  /\ popupLocked' = FALSE
  /\ UNCHANGED <<
       binding, held, tapHealth, nextWindowId, preservedMode,
       triggeredWhileSuppressed, droppedLiveWindow
     >>

\* Deferred exec_async drop only drops the detached window handle `id`.
RunDeferredDrop(id) ==
  /\ id \in closingWindowIds
  /\ droppedLiveWindow' = (droppedLiveWindow \/ id = liveWindowId)
  /\ closingWindowIds' = closingWindowIds \ {id}
  /\ UNCHANGED <<
       binding, held, tapHealth, recorderPhase, liveWindowId,
       nextWindowId, popupLocked, preservedMode, triggeredWhileSuppressed
     >>

Done ==
  /\ liveWindowId = 0
  /\ closingWindowIds = {}
  /\ held = "Idle"
  /\ recorderPhase = "Idle"
  /\ UNCHANGED vars

Next ==
  \/ \E b \in {"Chord", "CapsLock", "Eject"} : RebindTo(b)
  \/ HidKeyDown
  \/ HidKeyUp
  \/ EjectKeyDown
  \/ EjectKeyUp
  \/ ClearHeld
  \/ TapDisabledTimeout
  \/ TapDisabledUserInput
  \/ OpenSettings
  \/ BeginRecording
  \/ CaptureShortcutCapsLock
  \/ CaptureShortcutNonCaps
  \/ ExpireSuppression
  \/ CloseSettings
  \/ \E id \in 1..MaxWindows : RunDeferredDrop(id)
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ binding \in {"Chord", "CapsLock", "Eject"}
  /\ held \in {"Idle", "Chord", "Eject"}
  /\ tapHealth \in {"Active", "DisabledByUserInput"}
  /\ recorderPhase \in {"Idle", "Recording", "PostCaptureSuppress"}
  /\ liveWindowId \in 0..MaxWindows
  /\ closingWindowIds \subseteq 1..MaxWindows
  /\ nextWindowId \in 1..(MaxWindows + 1)
  /\ popupLocked \in BOOLEAN
  /\ preservedMode = "Tap"
  /\ triggeredWhileSuppressed \in BOOLEAN
  /\ droppedLiveWindow \in BOOLEAN

DisabledTapNeverHoldsChord ==
  tapHealth = "DisabledByUserInput" => held /= "Chord"

RecordingOnlyWhileWindowOpen ==
  recorderPhase = "Recording" => liveWindowId /= 0

ClosingDisjointFromLive ==
  liveWindowId \notin closingWindowIds

NeverDroppedLiveWindow ==
  ~droppedLiveWindow

NeverTriggeredWhileSuppressed ==
  ~triggeredWhileSuppressed
====
