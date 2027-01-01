---- MODULE PermissionLifecycle ----
EXTENDS Naturals

\* Models src/permissions.rs (PermissionMachine + PlatformPermissions TCC table)
\* across install, dashboard clicks, OS consent prompt, delayed 1500ms re-check,
\* generation superseding (with out-of-order stale timers firing in pendingRechecks),
\* consumed refresh (refreshCompleted prevents delayed recheck from reopening a
\* dismissed refreshed dashboard — Finding W), System Settings open + failure
\* fallback (both direct click and delayed recheck fallback), tccutil reset
\* clearing tccSuppressed, app signing identity changes, and app activate/deactivate.

Identities == {1, 2}
MaxGen == 2

VARIABLES
  installed,
  activeId,
  tccGranted,
  tccSuppressed,
  lastGranted,
  dialogVisible,
  refreshWhenActive,
  appActive,
  promptLive,
  recheckGen,
  pendingRechecks,
  activationObserved,
  refreshCompleted,
  justReset,
  openSettingsWhilePrompt

vars == <<
  installed, activeId, tccGranted, tccSuppressed, lastGranted,
  dialogVisible, refreshWhenActive, appActive, promptLive,
  recheckGen, pendingRechecks, activationObserved, refreshCompleted,
  justReset, openSettingsWhilePrompt
>>

Init ==
  /\ installed = FALSE
  /\ activeId = 1
  /\ tccGranted = [id \in Identities |-> FALSE]
  /\ tccSuppressed = [id \in Identities |-> FALSE]
  /\ lastGranted = FALSE
  /\ dialogVisible = FALSE
  /\ refreshWhenActive = FALSE
  /\ appActive = TRUE
  /\ promptLive = FALSE
  /\ recheckGen = 0
  /\ pendingRechecks = {}
  /\ activationObserved = FALSE
  /\ refreshCompleted = FALSE
  /\ justReset = FALSE
  /\ openSettingsWhilePrompt = FALSE

Install ==
  /\ ~installed
  /\ installed' = TRUE
  /\ lastGranted' = tccGranted[activeId]
  /\ dialogVisible' = (~tccGranted[activeId])
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       activeId, tccGranted, tccSuppressed, refreshWhenActive, appActive,
       promptLive, recheckGen, pendingRechecks, activationObserved,
       refreshCompleted, openSettingsWhilePrompt
     >>

ShowDashboard ==
  /\ installed
  /\ ~dialogVisible
  /\ ~promptLive
  /\ appActive
  /\ dialogVisible' = TRUE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       refreshWhenActive, appActive, promptLive, recheckGen, pendingRechecks,
       activationObserved, refreshCompleted, openSettingsWhilePrompt
     >>

DismissDashboard ==
  /\ installed
  /\ dialogVisible
  /\ dialogVisible' = FALSE
  /\ lastGranted' = tccGranted[activeId]
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       refreshCompleted, openSettingsWhilePrompt
     >>

ClickGrantImmediateGrant ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ ~tccGranted[activeId]
  /\ recheckGen < MaxGen
  /\ lastGranted' = FALSE
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = TRUE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ dialogVisible' \in {FALSE, TRUE}
  /\ refreshWhenActive' = FALSE
  /\ recheckGen' = recheckGen + 1
  /\ refreshCompleted' = TRUE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, appActive, promptLive, pendingRechecks,
       activationObserved, openSettingsWhilePrompt
     >>

ClickGrantPromptAppears ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ ~tccGranted[activeId]
  /\ ~tccSuppressed[activeId]
  /\ recheckGen < MaxGen
  /\ lastGranted' = FALSE
  /\ dialogVisible' = FALSE
  /\ refreshWhenActive' = TRUE
  /\ recheckGen' = recheckGen + 1
  /\ pendingRechecks' = pendingRechecks \cup {recheckGen + 1}
  /\ activationObserved' = FALSE
  /\ refreshCompleted' = FALSE
  /\ promptLive' = TRUE
  /\ appActive' = FALSE
  /\ justReset' = FALSE
  /\ UNCHANGED <<installed, activeId, tccGranted, tccSuppressed, openSettingsWhilePrompt>>

ClickGrantPromptSuppressed ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ ~tccGranted[activeId]
  /\ tccSuppressed[activeId]
  /\ recheckGen < MaxGen
  /\ lastGranted' = FALSE
  /\ dialogVisible' = FALSE
  /\ refreshWhenActive' = TRUE
  /\ recheckGen' = recheckGen + 1
  /\ pendingRechecks' = pendingRechecks \cup {recheckGen + 1}
  /\ activationObserved' = FALSE
  /\ refreshCompleted' = FALSE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, appActive, promptLive,
       openSettingsWhilePrompt
     >>

ClickOpenSettings ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ tccGranted[activeId]
  /\ lastGranted' = TRUE
  /\ dialogVisible' = FALSE
  /\ refreshWhenActive' = TRUE
  /\ openSettingsWhilePrompt' = (openSettingsWhilePrompt \/ promptLive)
  /\ appActive' = FALSE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, promptLive,
       recheckGen, pendingRechecks, activationObserved, refreshCompleted
     >>

ClickOpenSettingsFailed ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ tccGranted[activeId]
  /\ lastGranted' = TRUE
  /\ dialogVisible' = TRUE
  /\ refreshWhenActive' = FALSE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, appActive, promptLive,
       recheckGen, pendingRechecks, activationObserved, refreshCompleted,
       openSettingsWhilePrompt
     >>

PromptRespondGrant ==
  /\ promptLive
  /\ promptLive' = FALSE
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = TRUE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, recheckGen, pendingRechecks, activationObserved,
       refreshCompleted, openSettingsWhilePrompt
     >>

PromptRespondDeny ==
  /\ promptLive
  /\ promptLive' = FALSE
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = TRUE]
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, lastGranted, dialogVisible,
       refreshWhenActive, appActive, recheckGen, pendingRechecks,
       activationObserved, refreshCompleted, openSettingsWhilePrompt
     >>

UserGrantInSettings ==
  /\ installed
  /\ ~appActive
  /\ ~promptLive
  /\ ~tccGranted[activeId]
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = TRUE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       refreshCompleted, openSettingsWhilePrompt
     >>

AppDeactivate ==
  /\ installed
  /\ appActive
  /\ ~promptLive
  /\ appActive' = FALSE
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       dialogVisible, refreshWhenActive, promptLive, recheckGen,
       pendingRechecks, activationObserved, refreshCompleted,
       openSettingsWhilePrompt
     >>

AppReactivate ==
  /\ installed
  /\ ~appActive
  /\ ~promptLive
  /\ appActive' = TRUE
  /\ activationObserved' = TRUE
  /\ justReset' = FALSE
  /\ LET revoked == (lastGranted /\ ~tccGranted[activeId])
         shouldPresent == ((refreshWhenActive \/ revoked) /\ ~dialogVisible)
     IN /\ dialogVisible' = IF shouldPresent THEN TRUE ELSE dialogVisible
        /\ refreshWhenActive' = FALSE
        /\ lastGranted' = tccGranted[activeId]
        /\ refreshCompleted' =
             IF tccGranted[activeId] THEN TRUE ELSE refreshCompleted
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, promptLive,
       recheckGen, pendingRechecks, openSettingsWhilePrompt
     >>

\* Current recheck fires:
\* - Granted: clears refreshWhenActive (Finding W) and schedules/presents
\*   dashboard ONLY if refresh was not already completed (dialogVisible' may be
\*   FALSE while ScheduleDashboard is still queued on the main thread, or TRUE
\*   once presented).
\* - PromptLive (~appActive \/ activationObserved): pure no-op.
\* - NeedsSettingsFallback (not granted, active, no activation): opens System Settings.
RecheckFireCurrent ==
  /\ recheckGen > 0
  /\ recheckGen \in pendingRechecks
  /\ pendingRechecks' = pendingRechecks \ {recheckGen}
  /\ justReset' = FALSE
  /\ IF tccGranted[activeId]
     THEN /\ refreshWhenActive' = FALSE
          /\ IF refreshCompleted
             THEN UNCHANGED <<dialogVisible, refreshCompleted>>
             ELSE /\ dialogVisible' \in {FALSE, TRUE}
                  /\ refreshCompleted' = TRUE
          /\ UNCHANGED <<appActive, openSettingsWhilePrompt>>
     ELSE IF ~appActive \/ activationObserved
          THEN /\ UNCHANGED <<dialogVisible, appActive, refreshWhenActive, refreshCompleted, openSettingsWhilePrompt>>
          ELSE /\ openSettingsWhilePrompt' = (openSettingsWhilePrompt \/ promptLive)
               /\ appActive' = FALSE
               /\ UNCHANGED <<dialogVisible, refreshWhenActive, refreshCompleted>>
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       promptLive, recheckGen, activationObserved
     >>

\* Delayed recheck triggers NeedsSettingsFallback, both Settings URLs fail to open,
\* and OpenSettingsFailed clears refreshWhenActive and restores the dashboard.
RecheckFireCurrentOpenSettingsFailed ==
  /\ recheckGen > 0
  /\ recheckGen \in pendingRechecks
  /\ ~tccGranted[activeId]
  /\ appActive
  /\ ~activationObserved
  /\ pendingRechecks' = pendingRechecks \ {recheckGen}
  /\ dialogVisible' = TRUE
  /\ refreshWhenActive' = FALSE
  /\ openSettingsWhilePrompt' = (openSettingsWhilePrompt \/ promptLive)
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       appActive, promptLive, recheckGen, activationObserved, refreshCompleted
     >>

\* Superseded delayed timer fires out-of-order: pure no-op.
RecheckFireStale(g) ==
  /\ g \in pendingRechecks
  /\ g /= recheckGen
  /\ pendingRechecks' = pendingRechecks \ {g}
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       dialogVisible, refreshWhenActive, appActive, promptLive,
       recheckGen, activationObserved, refreshCompleted, openSettingsWhilePrompt
     >>

TccReset ==
  /\ installed
  /\ ~promptLive
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = FALSE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ justReset' = TRUE
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       refreshCompleted, openSettingsWhilePrompt
     >>

RebuildNewIdentity ==
  /\ installed
  /\ ~promptLive
  /\ activeId' = IF activeId = 1 THEN 2 ELSE 1
  /\ justReset' = FALSE
  /\ UNCHANGED <<
       installed, tccGranted, tccSuppressed, lastGranted, dialogVisible,
       refreshWhenActive, appActive, promptLive, recheckGen, pendingRechecks,
       activationObserved, refreshCompleted, openSettingsWhilePrompt
     >>

Done ==
  /\ installed
  /\ tccGranted[activeId]
  /\ ~dialogVisible
  /\ ~refreshWhenActive
  /\ ~promptLive
  /\ pendingRechecks = {}
  /\ appActive
  /\ UNCHANGED vars

Next ==
  \/ Install
  \/ ShowDashboard
  \/ DismissDashboard
  \/ ClickGrantImmediateGrant
  \/ ClickGrantPromptAppears
  \/ ClickGrantPromptSuppressed
  \/ ClickOpenSettings
  \/ ClickOpenSettingsFailed
  \/ PromptRespondGrant
  \/ PromptRespondDeny
  \/ UserGrantInSettings
  \/ AppDeactivate
  \/ AppReactivate
  \/ RecheckFireCurrent
  \/ RecheckFireCurrentOpenSettingsFailed
  \/ \E g \in 1..MaxGen : RecheckFireStale(g)
  \/ TccReset
  \/ RebuildNewIdentity
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ installed \in BOOLEAN
  /\ activeId \in Identities
  /\ tccGranted \in [Identities -> BOOLEAN]
  /\ tccSuppressed \in [Identities -> BOOLEAN]
  /\ lastGranted \in BOOLEAN
  /\ dialogVisible \in BOOLEAN
  /\ refreshWhenActive \in BOOLEAN
  /\ appActive \in BOOLEAN
  /\ promptLive \in BOOLEAN
  /\ recheckGen \in 0..MaxGen
  /\ pendingRechecks \subseteq 1..MaxGen
  /\ activationObserved \in BOOLEAN
  /\ refreshCompleted \in BOOLEAN
  /\ justReset \in BOOLEAN
  /\ openSettingsWhilePrompt \in BOOLEAN

NeverOpenSettingsWhilePromptShowing == ~openSettingsWhilePrompt
PromptTakesFocus == promptLive => ~appActive
PendingRecheckBounded == \A g \in pendingRechecks : g <= recheckGen
ResetClearsSuppressedState ==
  justReset => (~tccGranted[activeId] /\ ~tccSuppressed[activeId])
====
