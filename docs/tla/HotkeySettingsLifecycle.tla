---- MODULE HotkeySettingsLifecycle ----
EXTENDS Naturals

\* Models src/hotkey.rs (HotkeyLatchFsm) + src/settings_ui.rs (RecorderSuppressor,
\* ModePopupState, synchronous window detach on windowWillClose):
\* - Single HeldTrigger enum (Idle | Chord | Eject) with latch/session generation ownership.
\* - Key-up ALWAYS releases an already-held key even after Rebind or starting Recording.
\* - Stale session cleanup (`ClearHeldForSession(g)`) cannot clear a newer session's latch.
\* - Caps Lock press starts or completes an active Caps Lock session even after mid-session
\*   Rebind away from CapsLock.
\* - Timestamp-specific RecorderSuppressor: suppresses events at ts >= recordingStartTs while
\*   armed, exact captured edges in `capturedTicks` (consumed on matching delayed edge), and
\*   bounded disarmed intervals in `intervalTicks` (preserved on disarm_idle / CloseSettings),
\*   while allowing fresh presses at unrelated timestamps.
\* - ModePopupState preserves Tap | TapFast | Hold across CapsLock lock/unlock.
\* - windowWillClose detaches LIVE_SETTINGS synchronously so an immediate reopen gets a fresh
\*   windowId and deferred drop never drops the live window.

MaxWindows == 2
Ticks == {1, 2, 3}
Gens == {1, 2}
Modes == {"Tap", "TapFast", "Hold"}

VARIABLES
  binding,
  held,
  boundSessionGen,
  activeCapsGen,
  nextGen,
  tapHealth,
  recorderArmed,
  recordingStartTs,
  capturedTicks,
  intervalTicks,
  liveWindowId,
  closingWindowIds,
  nextWindowId,
  popupLocked,
  preservedMode

vars == <<
  binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
  recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
  liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
>>

IsSuppressed(ts) ==
  (recorderArmed /\ ts >= recordingStartTs) \/ (ts \in capturedTicks) \/ (ts \in intervalTicks)

Init ==
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ boundSessionGen = 0
  /\ activeCapsGen = 0
  /\ nextGen = 1
  /\ tapHealth = "Active"
  /\ recorderArmed = FALSE
  /\ recordingStartTs = 0
  /\ capturedTicks = {}
  /\ intervalTicks = {}
  /\ liveWindowId = 0
  /\ closingWindowIds = {}
  /\ nextWindowId = 1
  /\ popupLocked = FALSE
  /\ preservedMode = "Tap"

RebindTo(b) ==
  /\ b \in {"Chord", "CapsLock", "Eject"}
  /\ b /= binding
  /\ binding' = b
  /\ UNCHANGED <<
       held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

\* HID chord press at timestamp `ts`: suppressed iff IsSuppressed(ts).
\* Matching a recorded capture consumes it from `capturedTicks` (mirroring
\* `recent_captures.remove(pos)` in RecorderSuppressor::should_suppress_hid).
\* Fresh presses at an unsuppressed tick succeed even while older ticks remain suppressed.
HidKeyDownAt(ts) ==
  /\ ts \in Ticks
  /\ tapHealth = "Active"
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ IF IsSuppressed(ts)
     THEN /\ capturedTicks' = IF ts \in capturedTicks THEN capturedTicks \ {ts} ELSE capturedTicks
          /\ UNCHANGED <<
               binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>
     ELSE /\ held' = "Chord"
          /\ boundSessionGen' = 0
          /\ UNCHANGED <<
               binding, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

HidKeyUp ==
  /\ held = "Chord"
  /\ held' = "Idle"
  /\ boundSessionGen' = 0
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

\* HID Caps Lock press at timestamp `ts`: completes an active Caps Lock session even if
\* binding changed away from CapsLock mid-session, or starts one when bound to CapsLock.
HidCapsLockDownAt(ts) ==
  /\ ts \in Ticks
  /\ tapHealth = "Active"
  /\ held = "Idle"
  /\ IF IsSuppressed(ts)
     THEN /\ capturedTicks' = IF ts \in capturedTicks THEN capturedTicks \ {ts} ELSE capturedTicks
          /\ UNCHANGED <<
               binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>
     ELSE /\ IF activeCapsGen /= 0
             THEN /\ activeCapsGen' = 0
                  /\ UNCHANGED nextGen
             ELSE /\ binding = "CapsLock"
                  /\ nextGen <= 2
                  /\ activeCapsGen' = nextGen
                  /\ nextGen' = nextGen + 1
          /\ UNCHANGED <<
               binding, held, boundSessionGen, tapHealth,
               recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

EjectKeyDownAt(ts) ==
  /\ ts \in Ticks
  /\ binding = "Eject"
  /\ held = "Idle"
  /\ IF IsSuppressed(ts)
     THEN /\ capturedTicks' = IF ts \in capturedTicks THEN capturedTicks \ {ts} ELSE capturedTicks
          /\ UNCHANGED <<
               binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>
     ELSE /\ held' = "Eject"
          /\ boundSessionGen' = 0
          /\ UNCHANGED <<
               binding, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

EjectKeyUp ==
  /\ held = "Eject"
  /\ held' = "Idle"
  /\ boundSessionGen' = 0
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

BindLatchToSession ==
  /\ held /= "Idle"
  /\ boundSessionGen = 0
  /\ nextGen <= 2
  /\ boundSessionGen' = nextGen
  /\ nextGen' = nextGen + 1
  /\ UNCHANGED <<
       binding, held, activeCapsGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

ReleaseUnclaimedLatch ==
  /\ held /= "Idle"
  /\ boundSessionGen = 0
  /\ held' = "Idle"
  /\ UNCHANGED <<
       binding, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

ClearHeldForSession(g) ==
  /\ g \in Gens
  /\ IF boundSessionGen = g
     THEN /\ held' = "Idle"
          /\ boundSessionGen' = 0
     ELSE UNCHANGED <<held, boundSessionGen>>
  /\ activeCapsGen' = IF activeCapsGen = g THEN 0 ELSE activeCapsGen
  /\ UNCHANGED <<
       binding, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

TapDisabledTimeout ==
  /\ tapHealth = "Active"
  /\ IF held = "Chord"
     THEN /\ held' = "Idle"
          /\ boundSessionGen' = 0
     ELSE UNCHANGED <<held, boundSessionGen>>
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

TapDisabledUserInput ==
  /\ tapHealth = "Active"
  /\ tapHealth' = "DisabledByUserInput"
  /\ IF held = "Chord"
     THEN /\ held' = "Idle"
          /\ boundSessionGen' = 0
     ELSE UNCHANGED <<held, boundSessionGen>>
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

OpenSettings ==
  /\ liveWindowId = 0
  /\ nextWindowId <= MaxWindows
  /\ liveWindowId' = nextWindowId
  /\ nextWindowId' = nextWindowId + 1
  /\ popupLocked' = (binding = "CapsLock")
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       closingWindowIds, preservedMode
     >>

SelectMode(m) ==
  /\ liveWindowId /= 0
  /\ ~popupLocked
  /\ m \in Modes
  /\ m /= preservedMode
  /\ preservedMode' = m
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked
     >>

BeginRecordingAt(ts) ==
  /\ liveWindowId /= 0
  /\ ts \in Ticks
  /\ ~recorderArmed
  /\ recorderArmed' = TRUE
  /\ recordingStartTs' = ts
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       capturedTicks, intervalTicks, liveWindowId, closingWindowIds, nextWindowId,
       popupLocked, preservedMode
     >>

CaptureShortcutCapsLockAt(ts) ==
  /\ liveWindowId /= 0
  /\ recorderArmed
  /\ ts \in Ticks
  /\ ts >= recordingStartTs
  /\ recorderArmed' = FALSE
  /\ recordingStartTs' = 0
  /\ capturedTicks' = capturedTicks \cup {ts}
  /\ popupLocked' = TRUE
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       intervalTicks, liveWindowId, closingWindowIds, nextWindowId, preservedMode
     >>

CaptureShortcutNonCapsAt(ts) ==
  /\ liveWindowId /= 0
  /\ recorderArmed
  /\ ts \in Ticks
  /\ ts >= recordingStartTs
  /\ recorderArmed' = FALSE
  /\ recordingStartTs' = 0
  /\ capturedTicks' = capturedTicks \cup {ts}
  /\ popupLocked' = FALSE
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       intervalTicks, liveWindowId, closingWindowIds, nextWindowId, preservedMode
     >>

\* Disarming without capturing a key (Cancel / Escape) records the armed
\* interval into `intervalTicks` and preserves all existing `capturedTicks`.
DisarmRecorderIdle ==
  /\ recorderArmed
  /\ recorderArmed' = FALSE
  /\ intervalTicks' = intervalTicks \cup {recordingStartTs}
  /\ recordingStartTs' = 0
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       capturedTicks, liveWindowId, closingWindowIds, nextWindowId,
       popupLocked, preservedMode
     >>

\* Synchronous detach in windowWillClose disarms recording (recording the armed
\* interval if armed) while preserving `capturedTicks` and `intervalTicks`.
CloseSettings ==
  /\ liveWindowId /= 0
  /\ closingWindowIds' = closingWindowIds \cup {liveWindowId}
  /\ liveWindowId' = 0
  /\ intervalTicks' = IF recorderArmed THEN intervalTicks \cup {recordingStartTs} ELSE intervalTicks
  /\ recorderArmed' = FALSE
  /\ recordingStartTs' = 0
  /\ popupLocked' = FALSE
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       capturedTicks, nextWindowId, preservedMode
     >>

RunDeferredDrop(id) ==
  /\ id \in closingWindowIds
  /\ closingWindowIds' = closingWindowIds \ {id}
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedTicks, intervalTicks,
       liveWindowId, nextWindowId, popupLocked, preservedMode
     >>

Done ==
  /\ liveWindowId = 0
  /\ closingWindowIds = {}
  /\ held = "Idle"
  /\ activeCapsGen = 0
  /\ ~recorderArmed
  /\ UNCHANGED vars

Next ==
  \/ \E b \in {"Chord", "CapsLock", "Eject"} : RebindTo(b)
  \/ \E ts \in Ticks :
       \/ HidKeyDownAt(ts)
       \/ HidCapsLockDownAt(ts)
       \/ EjectKeyDownAt(ts)
       \/ BeginRecordingAt(ts)
       \/ CaptureShortcutCapsLockAt(ts)
       \/ CaptureShortcutNonCapsAt(ts)
  \/ HidKeyUp
  \/ EjectKeyUp
  \/ BindLatchToSession
  \/ ReleaseUnclaimedLatch
  \/ \E g \in Gens : ClearHeldForSession(g)
  \/ TapDisabledTimeout
  \/ TapDisabledUserInput
  \/ OpenSettings
  \/ \E m \in Modes : SelectMode(m)
  \/ DisarmRecorderIdle
  \/ CloseSettings
  \/ \E id \in 1..MaxWindows : RunDeferredDrop(id)
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ binding \in {"Chord", "CapsLock", "Eject"}
  /\ held \in {"Idle", "Chord", "Eject"}
  /\ boundSessionGen \in {0} \cup Gens
  /\ activeCapsGen \in {0} \cup Gens
  /\ nextGen \in 1..3
  /\ tapHealth \in {"Active", "DisabledByUserInput"}
  /\ recorderArmed \in BOOLEAN
  /\ recordingStartTs \in {0} \cup Ticks
  /\ capturedTicks \subseteq Ticks
  /\ intervalTicks \subseteq Ticks
  /\ liveWindowId \in 0..MaxWindows
  /\ closingWindowIds \subseteq 1..MaxWindows
  /\ nextWindowId \in 1..(MaxWindows + 1)
  /\ popupLocked \in BOOLEAN
  /\ preservedMode \in Modes

DisabledTapNeverHoldsChord ==
  tapHealth = "DisabledByUserInput" => held /= "Chord"

BoundGenRequiresHeld ==
  boundSessionGen /= 0 => held /= "Idle"

RecordingOnlyWhileWindowOpen ==
  recorderArmed => (liveWindowId /= 0 /\ recordingStartTs \in Ticks)

ClosingDisjointFromLive ==
  liveWindowId \notin closingWindowIds
====
