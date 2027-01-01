---- MODULE HotkeySettingsLifecycle ----
EXTENDS Naturals, FiniteSets

\* Models src/hotkey.rs (HotkeyLatchFsm, ReinstallTap) + src/settings_ui.rs
\* (RecorderSuppressor, ModePopupState, synchronous window detach on windowWillClose):
\* - Single HeldTrigger enum (Idle | Chord | Eject) with latch/session generation ownership.
\* - Key-up ALWAYS releases an already-held key even after Rebind or starting Recording.
\* - Stale session cleanup (`ClearHeldForSession(g)`) cannot clear a newer session's latch.
\* - Caps Lock press starts or completes an active Caps Lock session even after mid-session
\*   Rebind away from CapsLock.
\* - Reinstalling the HID tap resets TapHealth DisabledByUserInput -> Active (Finding N).
\* - Key-aware, interval-preserving RecorderSuppressor:
\*   - Suppresses events at ts >= recordingStartTs while armed;
\*   - Tracks exact (keyKind, ts) captured edges in `capturedEdges` (consumed ONLY on a
\*     matching keyKind at ts — mismatched keys at ts are NOT falsely suppressed);
\*   - Preserves preceding `[recordingStartTs, ts)` intervals on capture AND nonzero
\*     `[recordingStartTs, endTs]` intervals on disarm_idle / CloseSettings in `intervalTicks`.
\* - ModePopupState preserves Tap | TapFast | Hold across CapsLock lock/unlock.
\* - windowWillClose detaches LIVE_SETTINGS synchronously so an immediate reopen gets a fresh
\*   windowId and deferred drop never drops the live window.

MaxWindows == 2
MaxCaptures == 2
Ticks == {1, 2, 3}
KeyKinds == {"Chord", "CapsLock", "Eject"}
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
  capturedEdges,
  intervalTicks,
  liveWindowId,
  closingWindowIds,
  nextWindowId,
  popupLocked,
  preservedMode

vars == <<
  binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
  recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
  liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
>>

\* Unconditional interval suppression (armed window or preceding recorded
\* intervals) suppresses EVERY key without consuming `capturedEdges` (Finding N).
HardSuppressed(ts) ==
  (recorderArmed /\ ts >= recordingStartTs) \/ (ts \in intervalTicks)

IsSuppressed(k, ts) ==
  HardSuppressed(ts) \/ (<<k, ts>> \in capturedEdges)

Init ==
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ boundSessionGen = 0
  /\ activeCapsGen = 0
  /\ nextGen = 1
  /\ tapHealth = "Active"
  /\ recorderArmed = FALSE
  /\ recordingStartTs = 0
  /\ capturedEdges = {}
  /\ intervalTicks = {}
  /\ liveWindowId = 0
  /\ closingWindowIds = {}
  /\ nextWindowId = 1
  /\ popupLocked = FALSE
  /\ preservedMode = "Tap"

RebindTo(b) ==
  /\ b \in KeyKinds
  /\ b /= binding
  /\ binding' = b
  /\ UNCHANGED <<
       held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

\* Reinstalling the HID tap acknowledges installation and restores TapHealth = Active.
ReinstallTap ==
  /\ tapHealth = "DisabledByUserInput"
  /\ tapHealth' = "Active"
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

\* HID chord press at timestamp `ts`:
\* - Unconditionally suppressed during armed/interval ticks without consuming
\*   `capturedEdges` (Finding N).
\* - When `<<"Chord", ts>> \in capturedEdges` (outside armed/interval ticks),
\*   either the incoming HID chord has the SAME keycode (suppressed & consumes
\*   the captured edge) OR a DIFFERENT chord keycode (not suppressed — e.g. F5
\*   captured while Cmd+Space arrives at `ts`).
HidKeyDownAt(ts) ==
  /\ ts \in Ticks
  /\ tapHealth = "Active"
  /\ binding = "Chord"
  /\ held = "Idle"
  /\ IF HardSuppressed(ts)
     THEN UNCHANGED vars
     ELSE IF <<"Chord", ts>> \in capturedEdges
     THEN \/ /\ capturedEdges' = capturedEdges \ {<<"Chord", ts>>}
             /\ UNCHANGED <<
                  binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
                  recorderArmed, recordingStartTs, intervalTicks,
                  liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
                >>
          \/ /\ held' = "Chord"
             /\ boundSessionGen' = 0
             /\ UNCHANGED <<
                  binding, activeCapsGen, nextGen, tapHealth,
                  recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
                  liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
                >>
     ELSE /\ held' = "Chord"
          /\ boundSessionGen' = 0
          /\ UNCHANGED <<
               binding, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

HidKeyUp ==
  /\ held = "Chord"
  /\ held' = "Idle"
  /\ boundSessionGen' = 0
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

\* HID Caps Lock press at timestamp `ts`: completes an active Caps Lock session even if
\* binding changed away from CapsLock mid-session, or starts one when bound to CapsLock.
HidCapsLockDownAt(ts) ==
  /\ ts \in Ticks
  /\ tapHealth = "Active"
  /\ held = "Idle"
  /\ IF HardSuppressed(ts)
     THEN UNCHANGED vars
     ELSE IF <<"CapsLock", ts>> \in capturedEdges
     THEN /\ capturedEdges' = capturedEdges \ {<<"CapsLock", ts>>}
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
               recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

EjectKeyDownAt(ts) ==
  /\ ts \in Ticks
  /\ binding = "Eject"
  /\ held = "Idle"
  /\ IF HardSuppressed(ts)
     THEN UNCHANGED vars
     ELSE IF <<"Eject", ts>> \in capturedEdges
     THEN /\ capturedEdges' = capturedEdges \ {<<"Eject", ts>>}
          /\ UNCHANGED <<
               binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>
     ELSE /\ held' = "Eject"
          /\ boundSessionGen' = 0
          /\ UNCHANGED <<
               binding, activeCapsGen, nextGen, tapHealth,
               recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
               liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
             >>

EjectKeyUp ==
  /\ held = "Eject"
  /\ held' = "Idle"
  /\ boundSessionGen' = 0
  /\ UNCHANGED <<
       binding, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
       liveWindowId, closingWindowIds, nextWindowId, popupLocked, preservedMode
     >>

ReleaseUnclaimedLatch ==
  /\ held /= "Idle"
  /\ boundSessionGen = 0
  /\ held' = "Idle"
  /\ UNCHANGED <<
       binding, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
       capturedEdges, intervalTicks, liveWindowId, closingWindowIds, nextWindowId,
       popupLocked, preservedMode
     >>

\* Capturing key kind `k` at `ts` preserves the preceding armed interval
\* `[recordingStartTs, ts)` in `intervalTicks` and records `<<k, ts>>` in `capturedEdges`.
CaptureShortcutAt(k, ts) ==
  /\ liveWindowId /= 0
  /\ recorderArmed
  /\ k \in KeyKinds
  /\ ts \in Ticks
  /\ ts >= recordingStartTs
  /\ (<<k, ts>> \in capturedEdges \/ Cardinality(capturedEdges) < MaxCaptures)
  /\ recorderArmed' = FALSE
  /\ recordingStartTs' = 0
  /\ capturedEdges' = capturedEdges \cup {<<k, ts>>}
  /\ intervalTicks' = intervalTicks \cup {t \in Ticks : recordingStartTs <= t /\ t < ts}
  /\ popupLocked' = (k = "CapsLock")
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       liveWindowId, closingWindowIds, nextWindowId, preservedMode
     >>

\* Disarming without capturing records the full nonzero `[recordingStartTs, endTs]`
\* interval in `intervalTicks` and preserves all existing `capturedEdges`.
DisarmRecorderIdleAt(endTs) ==
  /\ recorderArmed
  /\ endTs \in Ticks
  /\ endTs >= recordingStartTs
  /\ recorderArmed' = FALSE
  /\ intervalTicks' = intervalTicks \cup {t \in Ticks : recordingStartTs <= t /\ t <= endTs}
  /\ recordingStartTs' = 0
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       capturedEdges, liveWindowId, closingWindowIds, nextWindowId,
       popupLocked, preservedMode
     >>

\* Synchronous detach in windowWillClose disarms recording (recording the full
\* `[recordingStartTs, endTs]` interval if armed) while preserving `capturedEdges`.
CloseSettingsAt(endTs) ==
  /\ liveWindowId /= 0
  /\ endTs \in Ticks
  /\ IF recorderArmed THEN endTs >= recordingStartTs ELSE endTs = 1
  /\ closingWindowIds' = closingWindowIds \cup {liveWindowId}
  /\ liveWindowId' = 0
  /\ intervalTicks' =
       IF recorderArmed
       THEN intervalTicks \cup {t \in Ticks : recordingStartTs <= t /\ t <= endTs}
       ELSE intervalTicks
  /\ recorderArmed' = FALSE
  /\ recordingStartTs' = 0
  /\ popupLocked' = FALSE
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       capturedEdges, nextWindowId, preservedMode
     >>

RunDeferredDrop(id) ==
  /\ id \in closingWindowIds
  /\ closingWindowIds' = closingWindowIds \ {id}
  /\ UNCHANGED <<
       binding, held, boundSessionGen, activeCapsGen, nextGen, tapHealth,
       recorderArmed, recordingStartTs, capturedEdges, intervalTicks,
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
  \/ \E b \in KeyKinds : RebindTo(b)
  \/ ReinstallTap
  \/ \E ts \in Ticks :
       \/ HidKeyDownAt(ts)
       \/ HidCapsLockDownAt(ts)
       \/ EjectKeyDownAt(ts)
       \/ BeginRecordingAt(ts)
       \/ DisarmRecorderIdleAt(ts)
       \/ CloseSettingsAt(ts)
       \/ \E k \in KeyKinds : CaptureShortcutAt(k, ts)
  \/ HidKeyUp
  \/ EjectKeyUp
  \/ BindLatchToSession
  \/ ReleaseUnclaimedLatch
  \/ \E g \in Gens : ClearHeldForSession(g)
  \/ TapDisabledTimeout
  \/ TapDisabledUserInput
  \/ OpenSettings
  \/ \E m \in Modes : SelectMode(m)
  \/ \E id \in 1..MaxWindows : RunDeferredDrop(id)
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ binding \in KeyKinds
  /\ held \in {"Idle", "Chord", "Eject"}
  /\ boundSessionGen \in {0} \cup Gens
  /\ activeCapsGen \in {0} \cup Gens
  /\ nextGen \in 1..3
  /\ tapHealth \in {"Active", "DisabledByUserInput"}
  /\ recorderArmed \in BOOLEAN
  /\ recordingStartTs \in {0} \cup Ticks
  /\ capturedEdges \subseteq (KeyKinds \X Ticks)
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
