---- MODULE PermissionLifecycle ----
EXTENDS Naturals

\* Models src/permissions.rs (PermissionMachine + PlatformPermissions TCC table)
\* across install, dashboard clicks, OS consent prompt, delayed 1500ms re-check,
\* generation superseding (with out-of-order stale timers firing in pendingRechecks),
\* System Settings open + failure fallback, tccutil reset, app signing identity
\* changes, and app activate/deactivate transitions.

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
  openSettingsWhilePrompt

vars == <<
  installed, activeId, tccGranted, tccSuppressed, lastGranted,
  dialogVisible, refreshWhenActive, appActive, promptLive,
  recheckGen, pendingRechecks, activationObserved, openSettingsWhilePrompt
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
  /\ openSettingsWhilePrompt = FALSE

Install ==
  /\ ~installed
  /\ installed' = TRUE
  /\ lastGranted' = tccGranted[activeId]
  /\ dialogVisible' = (~tccGranted[activeId])
  /\ UNCHANGED <<
       activeId, tccGranted, tccSuppressed, refreshWhenActive, appActive,
       promptLive, recheckGen, pendingRechecks, activationObserved,
       openSettingsWhilePrompt
     >>

ShowDashboard ==
  /\ installed
  /\ ~dialogVisible
  /\ ~promptLive
  /\ appActive
  /\ dialogVisible' = TRUE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       refreshWhenActive, appActive, promptLive, recheckGen, pendingRechecks,
       activationObserved, openSettingsWhilePrompt
     >>

DismissDashboard ==
  /\ installed
  /\ dialogVisible
  /\ dialogVisible' = FALSE
  /\ lastGranted' = tccGranted[activeId]
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       openSettingsWhilePrompt
     >>

\* Dismiss dashboard on Grant Input Monitoring click (button offers Grant only
\* when InputMonitoring is NotGranted):
\* CGRequestListenEventAccess returns FALSE; arm refresh, bump recheckGen,
\* add new generation to pendingRechecks (preserving older in-flight timers),
\* clear activationObserved, and OS either shows prompt (taking focus) or
\* suppresses it (app stays active).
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
  /\ promptLive' = TRUE
  /\ appActive' = FALSE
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
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, promptLive,
       recheckGen, pendingRechecks, activationObserved
     >>

ClickOpenSettingsFailed ==
  /\ installed
  /\ dialogVisible
  /\ ~promptLive
  /\ tccGranted[activeId]
  /\ lastGranted' = TRUE
  /\ dialogVisible' = TRUE
  /\ refreshWhenActive' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, appActive, promptLive,
       recheckGen, pendingRechecks, activationObserved, openSettingsWhilePrompt
     >>

PromptRespondGrant ==
  /\ promptLive
  /\ promptLive' = FALSE
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = TRUE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, recheckGen, pendingRechecks, activationObserved,
       openSettingsWhilePrompt
     >>

PromptRespondDeny ==
  /\ promptLive
  /\ promptLive' = FALSE
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = TRUE]
  /\ UNCHANGED <<
       installed, activeId, tccGranted, lastGranted, dialogVisible,
       refreshWhenActive, appActive, recheckGen, pendingRechecks,
       activationObserved, openSettingsWhilePrompt
     >>

UserGrantInSettings ==
  /\ installed
  /\ ~appActive
  /\ ~promptLive
  /\ ~tccGranted[activeId]
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = TRUE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       openSettingsWhilePrompt
     >>

AppDeactivate ==
  /\ installed
  /\ appActive
  /\ ~promptLive
  /\ appActive' = FALSE
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       dialogVisible, refreshWhenActive, promptLive, recheckGen,
       pendingRechecks, activationObserved, openSettingsWhilePrompt
     >>

AppReactivate ==
  /\ installed
  /\ ~appActive
  /\ ~promptLive
  /\ appActive' = TRUE
  /\ activationObserved' = TRUE
  /\ LET revoked == (lastGranted /\ ~tccGranted[activeId])
         shouldPresent == ((refreshWhenActive \/ revoked) /\ ~dialogVisible)
     IN /\ dialogVisible' = IF shouldPresent THEN TRUE ELSE dialogVisible
        /\ refreshWhenActive' = FALSE
        /\ lastGranted' = tccGranted[activeId]
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, promptLive,
       recheckGen, pendingRechecks, openSettingsWhilePrompt
     >>

RecheckFireCurrent ==
  /\ recheckGen > 0
  /\ recheckGen \in pendingRechecks
  /\ pendingRechecks' = pendingRechecks \ {recheckGen}
  /\ IF tccGranted[activeId]
     THEN /\ dialogVisible' = TRUE
          /\ UNCHANGED <<appActive, openSettingsWhilePrompt>>
     ELSE IF ~appActive \/ activationObserved
          THEN /\ UNCHANGED <<dialogVisible, appActive, openSettingsWhilePrompt>>
          ELSE /\ openSettingsWhilePrompt' = (openSettingsWhilePrompt \/ promptLive)
               /\ appActive' = FALSE
               /\ UNCHANGED <<dialogVisible>>
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       refreshWhenActive, promptLive, recheckGen, activationObserved
     >>

\* Superseded delayed timer fires out-of-order: must be a pure no-op.
RecheckFireStale(g) ==
  /\ g \in pendingRechecks
  /\ g /= recheckGen
  /\ pendingRechecks' = pendingRechecks \ {g}
  /\ UNCHANGED <<
       installed, activeId, tccGranted, tccSuppressed, lastGranted,
       dialogVisible, refreshWhenActive, appActive, promptLive,
       recheckGen, activationObserved, openSettingsWhilePrompt
     >>

TccReset ==
  /\ installed
  /\ ~promptLive
  /\ tccGranted' = [tccGranted EXCEPT ![activeId] = FALSE]
  /\ tccSuppressed' = [tccSuppressed EXCEPT ![activeId] = FALSE]
  /\ UNCHANGED <<
       installed, activeId, lastGranted, dialogVisible, refreshWhenActive,
       appActive, promptLive, recheckGen, pendingRechecks, activationObserved,
       openSettingsWhilePrompt
     >>

RebuildNewIdentity ==
  /\ installed
  /\ ~promptLive
  /\ activeId' = IF activeId = 1 THEN 2 ELSE 1
  /\ UNCHANGED <<
       installed, tccGranted, tccSuppressed, lastGranted, dialogVisible,
       refreshWhenActive, appActive, promptLive, recheckGen, pendingRechecks,
       activationObserved, openSettingsWhilePrompt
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
  \/ \E g \in 1..MaxGen : RecheckFireStale(g)
  \/ TccReset
  \/ RebuildNewIdentity
  \/ Done

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ installed \in BOOLEAN
  /\ activeId \in Identities
  /\ lastGranted \in BOOLEAN
  /\ dialogVisible \in BOOLEAN
  /\ refreshWhenActive \in BOOLEAN
  /\ appActive \in BOOLEAN
  /\ promptLive \in BOOLEAN
  /\ recheckGen \in 0..MaxGen
  /\ pendingRechecks \subseteq 1..MaxGen
  /\ activationObserved \in BOOLEAN
  /\ openSettingsWhilePrompt \in BOOLEAN

NeverOpenSettingsWhilePromptShowing == ~openSettingsWhilePrompt
PromptTakesFocus == promptLive => ~appActive
PendingRecheckBounded == \A g \in pendingRechecks : g <= recheckGen
ResetClearsSuppressedState ==
  (recheckGen \in pendingRechecks /\ recheckGen > 0 /\ promptLive) => ~tccGranted[activeId]
====
