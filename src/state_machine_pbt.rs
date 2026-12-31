use std::collections::HashMap;
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::process::Command;
use std::sync::{mpsc::Receiver, Arc, Mutex};
use std::time::Duration;

use hegel::generators as gs;
use hegel::{Database, Hegel, Settings, TestCase};
use serde_json::json;

use crate::audio::CaptureCutoffHandle;
use crate::coreml_worker::{WorkerLifecycleModel, WorkerPhase};
use crate::dictation_fsm::{
    ActiveSessionMode, DictationFsm, DictationState, HoldPressOutcome, HoldReleaseOutcome,
    InstallOutcome, ListeningVeto, SessionFinishVerdict, TapPressOutcome, TerminateKind,
};
use crate::hotkey::{Binding, HeldTrigger, HotkeyLatchFsm, LatchAction, TapHealth};
use crate::permissions::{
    primary_action_for, run_permission_event, DashboardScope, Permission, PermissionAction,
    PermissionEffect, PermissionEvent, PermissionMachine, PermissionState, PermissionStatus,
    PlatformPermissions,
};
use crate::recognizer_fsm::{
    LoadedRecognizer, RecognizerFsm, RecognizerPhaseName, ReloadCheck,
};
use crate::settings::TriggerMode;
use crate::settings_ui::ModePopupState;
use crate::streamer::{
    DecoderStatus, Session, StreamerPhase, StreamerPipelineModel, TargetSlotPhase,
    TestSessionSignal,
};

// ---------------------------------------------------------------------------
// 1. Permission state machine model + Hegel stateful PBT
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecheckRequest {
    permission: Permission,
    scope: DashboardScope,
    generation: u64,
}

struct FakePlatformPermissions {
    tcc_by_identity: HashMap<u32, PermissionState>,
    suppressed_input_prompt_by_identity: HashMap<u32, bool>,
    current_identity: u32,
    app_active: bool,
    consent_prompt_showing: Option<Permission>,
    open_settings_succeeds: bool,
    pending_rechecks: Vec<RecheckRequest>,
    pending_mic_callbacks: Vec<DashboardScope>,
    settings_opened_while_prompt_showing: bool,
    open_settings_count: usize,
    last_request_permission: Option<Permission>,
    // Enables the 0bb3 marker-file bug in negative verification tests.
    simulate_sticky_requested_marker: bool,
    sticky_input_requested: bool,
}

impl FakePlatformPermissions {
    fn new() -> Self {
        let mut tcc_by_identity = HashMap::new();
        tcc_by_identity.insert(
            1,
            PermissionState {
                input_monitoring: PermissionStatus::NotGranted,
                microphone: PermissionStatus::NotDetermined,
                accessibility: PermissionStatus::NotGranted,
            },
        );
        Self {
            tcc_by_identity,
            suppressed_input_prompt_by_identity: HashMap::new(),
            current_identity: 1,
            app_active: true,
            consent_prompt_showing: None,
            open_settings_succeeds: true,
            pending_rechecks: Vec::new(),
            pending_mic_callbacks: Vec::new(),
            settings_opened_while_prompt_showing: false,
            open_settings_count: 0,
            last_request_permission: None,
            simulate_sticky_requested_marker: false,
            sticky_input_requested: false,
        }
    }

    fn current_mut(&mut self) -> &mut PermissionState {
        self.tcc_by_identity
            .entry(self.current_identity)
            .or_insert(PermissionState {
                input_monitoring: PermissionStatus::NotGranted,
                microphone: PermissionStatus::NotDetermined,
                accessibility: PermissionStatus::NotGranted,
            })
    }

    fn set_permission_status(&mut self, permission: Permission, status: PermissionStatus) {
        let state = self.current_mut();
        match permission {
            Permission::InputMonitoring => state.input_monitoring = status,
            Permission::Microphone => state.microphone = status,
            Permission::Accessibility => state.accessibility = status,
        }
    }

    fn effective_primary_action(
        &self,
        permission: Permission,
        status: PermissionStatus,
    ) -> PermissionAction {
        if self.simulate_sticky_requested_marker
            && permission == Permission::InputMonitoring
            && self.sticky_input_requested
        {
            return PermissionAction::OpenSettings;
        }
        primary_action_for(permission, status)
    }
}

impl PlatformPermissions for FakePlatformPermissions {
    fn current_state(&self) -> PermissionState {
        self.tcc_by_identity
            .get(&self.current_identity)
            .copied()
            .unwrap_or(PermissionState {
                input_monitoring: PermissionStatus::NotGranted,
                microphone: PermissionStatus::NotDetermined,
                accessibility: PermissionStatus::NotGranted,
            })
    }

    fn request_input_monitoring(&mut self) -> bool {
        self.last_request_permission = Some(Permission::InputMonitoring);
        self.sticky_input_requested = true;
        let granted = self.current_state().input_monitoring.is_granted();
        if granted {
            return true;
        }
        let suppressed = self
            .suppressed_input_prompt_by_identity
            .get(&self.current_identity)
            .copied()
            .unwrap_or(false);
        if !suppressed {
            self.consent_prompt_showing = Some(Permission::InputMonitoring);
            self.app_active = false;
        }
        false
    }

    fn request_microphone(&mut self, scope: DashboardScope) {
        self.last_request_permission = Some(Permission::Microphone);
        let status = self.current_state().microphone;
        if status == PermissionStatus::NotDetermined {
            self.consent_prompt_showing = Some(Permission::Microphone);
            self.app_active = false;
        }
        self.pending_mic_callbacks.push(scope);
    }

    fn request_accessibility(&mut self) -> bool {
        self.last_request_permission = Some(Permission::Accessibility);
        let granted = self.current_state().accessibility.is_granted();
        if !granted {
            self.consent_prompt_showing = Some(Permission::Accessibility);
            self.app_active = false;
        }
        granted
    }

    fn open_settings(&mut self, _permission: Permission) -> bool {
        if self.consent_prompt_showing.is_some() {
            self.settings_opened_while_prompt_showing = true;
        }
        self.open_settings_count += 1;
        if self.open_settings_succeeds {
            self.app_active = false;
        }
        self.open_settings_succeeds
    }

    fn is_app_active(&self) -> bool {
        self.app_active
    }
}

struct PermissionModel {
    machine: PermissionMachine,
    platform: FakePlatformPermissions,
    installed: bool,
    active_scope: DashboardScope,
    next_identity: u32,
    tcc_reset_since_last_grant_click: bool,
    stale_recheck_opened_settings: bool,
    dashboard_stayed_wedged: bool,
    click_was_silent: bool,
}

impl PermissionModel {
    fn new(simulate_sticky_marker: bool) -> Self {
        let mut platform = FakePlatformPermissions::new();
        platform.simulate_sticky_requested_marker = simulate_sticky_marker;
        Self {
            machine: PermissionMachine::new(),
            platform,
            installed: false,
            active_scope: DashboardScope::All,
            next_identity: 2,
            tcc_reset_since_last_grant_click: false,
            stale_recheck_opened_settings: false,
            dashboard_stayed_wedged: false,
            click_was_silent: false,
        }
    }

    fn dispatch(&mut self, event: PermissionEvent) -> Vec<PermissionEffect> {
        let effects = run_permission_event(&mut self.machine, &mut self.platform, event);
        for effect in &effects {
            match *effect {
                PermissionEffect::PresentDashboard(scope)
                | PermissionEffect::ScheduleDashboard(scope) => {
                    self.active_scope = scope;
                }
                PermissionEffect::ScheduleInputRecheck {
                    permission,
                    scope,
                    generation,
                } => {
                    self.platform.pending_rechecks.push(RecheckRequest {
                        permission,
                        scope,
                        generation,
                    });
                }
                PermissionEffect::OpenSettings { .. }
                | PermissionEffect::RequestMicrophone(_)
                | PermissionEffect::RequestAccessibility { .. }
                | PermissionEffect::RequestInputMonitoring { .. } => {}
            }
        }
        effects
    }

    fn install_app(&mut self) -> Vec<PermissionEffect> {
        if self.installed {
            return Vec::new();
        }
        self.installed = true;
        let state = self.platform.current_state();
        self.dispatch(PermissionEvent::Install {
            state,
            preview_scope: None,
        })
    }

    fn draw_initial_state(tc: &TestCase) -> PermissionState {
        let input_monitoring = if tc.draw(gs::booleans()) {
            PermissionStatus::Granted
        } else {
            PermissionStatus::NotGranted
        };
        let microphone = match tc.draw(gs::integers::<u8>().min_value(0).max_value(3)) {
            0 => PermissionStatus::NotDetermined,
            1 => PermissionStatus::Denied,
            2 => PermissionStatus::Restricted,
            _ => PermissionStatus::Granted,
        };
        let accessibility = if tc.draw(gs::booleans()) {
            PermissionStatus::Granted
        } else {
            PermissionStatus::NotGranted
        };
        PermissionState {
            input_monitoring,
            microphone,
            accessibility,
        }
    }

    fn draw_permission(tc: &TestCase) -> Permission {
        match tc.draw(gs::integers::<u8>().min_value(0).max_value(2)) {
            0 => Permission::InputMonitoring,
            1 => Permission::Microphone,
            _ => Permission::Accessibility,
        }
    }
}

#[hegel::state_machine]
impl PermissionModel {
    #[rule]
    fn install(&mut self, tc: TestCase) {
        tc.assume(!self.installed);
        if !self.platform.simulate_sticky_requested_marker {
            let initial = Self::draw_initial_state(&tc);
            let id = self.platform.current_identity;
            self.platform.tcc_by_identity.insert(id, initial);
        }
        let state = self.platform.current_state();
        tc.note(&format!("install({state:?})"));
        let effects = self.install_app();
        if !state.input_monitoring.is_granted() {
            assert_eq!(
                effects,
                vec![PermissionEffect::PresentDashboard(DashboardScope::Startup)],
                "missing Input Monitoring at launch must present Startup onboarding"
            );
            assert!(self.machine.dialog_visible());
        } else {
            assert!(
                effects.is_empty(),
                "launch with Input Monitoring granted must not present onboarding: {effects:?}"
            );
            assert!(!self.machine.dialog_visible());
        }
    }

    #[rule(weight = 2)]
    fn show_dashboard(&mut self, tc: TestCase) {
        tc.assume(
            self.installed
                && !self.machine.dialog_visible()
                && self.platform.consent_prompt_showing.is_none()
                && self.platform.app_active,
        );
        tc.note("show_dashboard");
        self.dispatch(PermissionEvent::ShowDashboard);
        if !self.machine.dialog_visible() {
            self.dashboard_stayed_wedged = true;
        }
    }

    #[rule]
    fn dismiss_dashboard(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.machine.dialog_visible());
        tc.note("dismiss_dashboard");
        let state = self.platform.current_state();
        self.dispatch(PermissionEvent::DashboardDismissed { state });
    }

    #[rule(weight = 3)]
    fn click_grant(&mut self, tc: TestCase) {
        tc.assume(
            self.installed
                && self.machine.dialog_visible()
                && self.platform.consent_prompt_showing.is_none(),
        );
        let permission = Self::draw_permission(&tc);
        let state = self.platform.current_state();
        let status = state.status(permission);
        tc.note(&format!("click_grant({permission:?}, {status:?})"));

        let model = self.machine.dashboard_model(self.active_scope, state);
        if !model.permissions.contains(&permission) {
            self.active_scope = DashboardScope::All;
        }

        let was_reset = self.tcc_reset_since_last_grant_click;
        self.tcc_reset_since_last_grant_click = false;

        let action = self.platform.effective_primary_action(permission, status);
        if !self.platform.simulate_sticky_requested_marker {
            let expected_action = match permission {
                Permission::Microphone => match status {
                    PermissionStatus::NotDetermined => PermissionAction::Request,
                    PermissionStatus::Granted
                    | PermissionStatus::Denied
                    | PermissionStatus::Restricted
                    | PermissionStatus::NotGranted => PermissionAction::OpenSettings,
                },
                Permission::InputMonitoring | Permission::Accessibility => match status {
                    PermissionStatus::NotGranted => PermissionAction::Request,
                    PermissionStatus::Granted => PermissionAction::OpenSettings,
                    PermissionStatus::NotDetermined
                    | PermissionStatus::Denied
                    | PermissionStatus::Restricted => unreachable!(
                        "binary permission {permission:?} should never hold {status:?}"
                    ),
                },
            };
            assert_eq!(
                self.machine.primary_action(permission, status),
                expected_action,
                "primary_action mismatch for ({permission:?}, {status:?})"
            );
        }

        let effective_status = match (action, permission) {
            (PermissionAction::OpenSettings, Permission::InputMonitoring)
                if self.platform.simulate_sticky_requested_marker =>
            {
                PermissionStatus::Granted
            }
            _ => match (
                self.machine.primary_action(permission, status),
                permission,
                status,
            ) {
                (
                    PermissionAction::OpenSettings,
                    Permission::InputMonitoring,
                    PermissionStatus::NotGranted,
                ) => {
                    // Product PermissionMachine itself refused Request after NotGranted.
                    PermissionStatus::Granted
                }
                _ => status,
            },
        };

        self.dispatch(PermissionEvent::DashboardDismissed { state });
        let settings_before = self.platform.open_settings_count;
        self.platform.last_request_permission = None;
        let effects = self.dispatch(PermissionEvent::DashboardActionClicked {
            permission,
            status: effective_status,
            scope: self.active_scope,
        });

        let requested = self.platform.last_request_permission == Some(permission);
        let opened_settings = self.platform.open_settings_count > settings_before;
        let refreshed = effects.iter().any(|effect| {
            matches!(
                effect,
                PermissionEffect::PresentDashboard(_) | PermissionEffect::ScheduleDashboard(_)
            )
        });
        if !requested && !opened_settings && !refreshed {
            self.click_was_silent = true;
        }

        if !self.platform.simulate_sticky_requested_marker {
            match action {
                PermissionAction::Request => assert!(
                    requested,
                    "expected Request for ({permission:?}, {status:?}), effects={effects:?}"
                ),
                PermissionAction::OpenSettings => {
                    assert!(
                        opened_settings,
                        "expected OpenSettings for ({permission:?}, {status:?}), effects={effects:?}"
                    );
                    assert!(
                        !requested,
                        "OpenSettings action for ({permission:?}, {status:?}) must not issue Request"
                    );
                }
            }
        }

        if was_reset && permission == Permission::InputMonitoring && !status.is_granted() {
            assert!(
                requested,
                "after tccutil reset, clicking Input Monitoring must issue a fresh request rather than treating a stale marker as Denied; effects={effects:?}"
            );
        }
    }

    #[rule]
    fn click_open_settings(&mut self, tc: TestCase) {
        tc.assume(
            self.installed
                && self.machine.dialog_visible()
                && self.platform.consent_prompt_showing.is_none(),
        );
        let permission = Self::draw_permission(&tc);
        let settings_can_fail = tc.draw(gs::booleans());
        tc.note(&format!(
            "click_open_settings({permission:?}, settings_ok={})",
            !settings_can_fail
        ));
        self.platform.open_settings_succeeds = !settings_can_fail;
        let state = self.platform.current_state();
        let granted_status = match permission {
            Permission::InputMonitoring | Permission::Accessibility => PermissionStatus::Granted,
            Permission::Microphone => PermissionStatus::Denied,
        };
        self.dispatch(PermissionEvent::DashboardDismissed { state });
        let before_settings = self.platform.open_settings_count;
        let effects = self.dispatch(PermissionEvent::DashboardActionClicked {
            permission,
            status: granted_status,
            scope: self.active_scope,
        });
        self.platform.open_settings_succeeds = true;
        let opened = self.platform.open_settings_count > before_settings;
        let refreshed = effects.iter().any(|effect| {
            matches!(
                effect,
                PermissionEffect::PresentDashboard(_) | PermissionEffect::ScheduleDashboard(_)
            )
        });
        if !opened && !refreshed {
            self.click_was_silent = true;
        }
    }

    #[rule]
    fn user_grants_in_settings(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.platform.consent_prompt_showing.is_none());
        let permission = Self::draw_permission(&tc);
        tc.note(&format!("user_grants_in_settings({permission:?})"));
        self.platform
            .set_permission_status(permission, PermissionStatus::Granted);
        if permission == Permission::InputMonitoring {
            self.platform
                .suppressed_input_prompt_by_identity
                .insert(self.platform.current_identity, false);
        }
    }

    #[rule(weight = 2)]
    fn user_denies(&mut self, tc: TestCase) {
        tc.assume(self.installed);
        if let Some(prompt_perm) = self.platform.consent_prompt_showing.take() {
            tc.note(&format!("user_denies_prompt({prompt_perm:?})"));
            match prompt_perm {
                Permission::Microphone => {
                    self.platform
                        .set_permission_status(Permission::Microphone, PermissionStatus::Denied);
                }
                Permission::InputMonitoring => {
                    self.platform
                        .set_permission_status(prompt_perm, PermissionStatus::NotGranted);
                    self.platform
                        .suppressed_input_prompt_by_identity
                        .insert(self.platform.current_identity, true);
                }
                Permission::Accessibility => {
                    self.platform
                        .set_permission_status(prompt_perm, PermissionStatus::NotGranted);
                }
            }
        } else {
            let permission = Self::draw_permission(&tc);
            let denied = match permission {
                Permission::Microphone => {
                    if tc.draw(gs::booleans()) {
                        PermissionStatus::Restricted
                    } else {
                        PermissionStatus::Denied
                    }
                }
                Permission::InputMonitoring | Permission::Accessibility => {
                    PermissionStatus::NotGranted
                }
            };
            tc.note(&format!(
                "user_denies_in_settings({permission:?}, {denied:?})"
            ));
            self.platform.set_permission_status(permission, denied);
            if permission == Permission::InputMonitoring {
                self.platform
                    .suppressed_input_prompt_by_identity
                    .insert(self.platform.current_identity, true);
            }
        }
    }

    #[rule(weight = 2)]
    fn user_grants_active_prompt(&mut self, tc: TestCase) {
        tc.assume(self.platform.consent_prompt_showing.is_some());
        let prompt_perm = self.platform.consent_prompt_showing.take().unwrap();
        tc.note(&format!("user_grants_active_prompt({prompt_perm:?})"));
        self.platform
            .set_permission_status(prompt_perm, PermissionStatus::Granted);
        if prompt_perm == Permission::InputMonitoring {
            self.platform
                .suppressed_input_prompt_by_identity
                .insert(self.platform.current_identity, false);
        }
    }

    #[rule(weight = 2)]
    fn tccutil_reset(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.platform.consent_prompt_showing.is_none());
        tc.note("tccutil_reset");
        let id = self.platform.current_identity;
        self.platform.tcc_by_identity.insert(
            id,
            PermissionState {
                input_monitoring: PermissionStatus::NotGranted,
                microphone: PermissionStatus::NotDetermined,
                accessibility: PermissionStatus::NotGranted,
            },
        );
        self.platform
            .suppressed_input_prompt_by_identity
            .insert(id, false);
        self.tcc_reset_since_last_grant_click = true;
    }

    #[rule]
    fn rebuild_new_identity(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.platform.consent_prompt_showing.is_none());
        let next = self.next_identity;
        self.next_identity += 1;
        tc.note(&format!("rebuild_new_identity({next})"));
        self.platform.current_identity = next;
    }

    #[rule]
    fn rebuild_same_identity(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.platform.consent_prompt_showing.is_none());
        tc.note(&format!(
            "rebuild_same_identity({})",
            self.platform.current_identity
        ));
    }

    #[rule]
    fn app_deactivates(&mut self, tc: TestCase) {
        tc.assume(
            self.installed
                && self.platform.app_active
                && self.platform.consent_prompt_showing.is_none(),
        );
        tc.note("app_deactivates");
        self.platform.app_active = false;
    }

    #[rule(weight = 3)]
    fn app_reactivates(&mut self, tc: TestCase) {
        tc.assume(
            self.installed
                && !self.platform.app_active
                && self.platform.consent_prompt_showing.is_none(),
        );
        tc.note("app_reactivates");
        self.platform.app_active = true;
        let state = self.platform.current_state();
        let prev_last = self.machine.last_state();
        let was_refresh_armed = self.machine.refresh_when_active();
        let was_dialog_visible = self.machine.dialog_visible();
        let prev_return_scope = self.machine.return_scope();
        let expected_revoked = prev_last.is_some_and(|prev| {
            Permission::ALL
                .into_iter()
                .any(|p| prev.status(p).is_granted() && !state.status(p).is_granted())
        });
        let effects = self.dispatch(PermissionEvent::AppDidBecomeActive { state });
        if (was_refresh_armed || expected_revoked) && !was_dialog_visible {
            let expected_scope = if expected_revoked {
                DashboardScope::All
            } else {
                prev_return_scope
            };
            assert_eq!(
                effects,
                vec![PermissionEffect::PresentDashboard(expected_scope)],
                "expected PresentDashboard({expected_scope:?}) on reactivation (revoked={expected_revoked}, armed={was_refresh_armed})"
            );
        } else {
            assert!(
                effects.is_empty(),
                "expected no dashboard presentation on reactivation, got {effects:?}"
            );
        }
        assert!(!self.machine.refresh_when_active());
    }

    #[rule(weight = 3)]
    fn fire_input_recheck(&mut self, tc: TestCase) {
        tc.assume(!self.platform.pending_rechecks.is_empty());
        let idx = tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(self.platform.pending_rechecks.len() - 1),
        );
        let req = self.platform.pending_rechecks.remove(idx);
        let stale = req.generation != self.machine.input_request_generation();
        let activation_observed = self.machine.input_request_activation_observed();
        tc.note(&format!(
            "fire_input_recheck(gen={}, current={}, stale={stale}, active={}, activation_observed={activation_observed})",
            req.generation,
            self.machine.input_request_generation(),
            self.platform.app_active,
        ));
        let granted = self.platform.current_state().input_monitoring.is_granted();
        let app_active = self.platform.app_active;
        let refresh_completed_before = self.machine.input_request_refresh_completed();
        let before_settings = self.platform.open_settings_count;
        let effects = self.dispatch(PermissionEvent::InputMonitoringRecheckFired {
            permission: req.permission,
            scope: req.scope,
            generation: req.generation,
            granted,
            app_active,
        });
        if stale {
            if !effects.is_empty() || self.platform.open_settings_count > before_settings {
                self.stale_recheck_opened_settings = true;
            }
        } else if granted {
            if refresh_completed_before {
                assert!(
                    effects.is_empty(),
                    "superseded recheck after activation refresh must not reopen dismissed dashboard: {effects:?}"
                );
            } else {
                assert_eq!(
                    effects,
                    vec![PermissionEffect::ScheduleDashboard(req.scope)],
                    "granted at recheck without prior refresh must schedule dashboard refresh"
                );
            }
            assert_eq!(self.platform.open_settings_count, before_settings);
        } else if !app_active || activation_observed {
            assert!(
                effects.is_empty(),
                "live or observed prompt at recheck must not open Settings fallback: {effects:?}"
            );
            assert_eq!(self.platform.open_settings_count, before_settings);
        } else {
            assert_eq!(
                self.platform.open_settings_count,
                before_settings + 1,
                "suppressed prompt with app still active and no activation must open Settings fallback"
            );
            assert!(
                effects.contains(&PermissionEffect::OpenSettings {
                    permission: req.permission,
                    fallback_scope: req.scope,
                }),
                "expected OpenSettings fallback effect, got {effects:?}"
            );
        }
    }

    #[rule]
    fn complete_microphone_prompt(&mut self, tc: TestCase) {
        tc.assume(
            !self.platform.pending_mic_callbacks.is_empty()
                && self.platform.consent_prompt_showing != Some(Permission::Microphone),
        );
        let scope = self.platform.pending_mic_callbacks.remove(0);
        tc.note(&format!("complete_microphone_prompt({scope:?})"));
        self.dispatch(PermissionEvent::MicrophoneRequestCompleted { scope });
    }

    #[rule]
    fn ensure_dictation_ready(&mut self, tc: TestCase) {
        tc.assume(self.installed && self.platform.consent_prompt_showing.is_none());
        let state = self.platform.current_state();
        tc.note("ensure_dictation_ready");
        let effects = self.dispatch(PermissionEvent::EnsureDictationReady { state });
        let expected_ready = state.microphone.is_granted() && state.accessibility.is_granted();
        if expected_ready {
            assert!(
                effects.is_empty(),
                "dictation should be ready without Input Monitoring; got {effects:?}"
            );
        } else {
            assert_eq!(
                effects,
                vec![PermissionEffect::ScheduleDashboard(
                    DashboardScope::Dictation
                )],
                "missing microphone or accessibility must schedule Dictation dashboard"
            );
        }
    }

    #[invariant(always_run)]
    fn check_permission_invariants(&mut self, _tc: TestCase) {
        assert!(
            !self.platform.settings_opened_while_prompt_showing,
            "opened System Settings while an OS consent prompt was showing"
        );
        assert!(
            !self.click_was_silent,
            "dashboard button click produced neither a permission request, Settings open, nor dashboard refresh"
        );
        assert!(
            !self.stale_recheck_opened_settings,
            "superseded Input Monitoring recheck generation acted instead of being ignored"
        );
        assert!(
            !self.dashboard_stayed_wedged,
            "dashboard could not be presented after being dismissed"
        );
        if self.platform.consent_prompt_showing.is_some() {
            assert!(
                !self.platform.app_active,
                "consent prompt showing implies app lost focus"
            );
        }
    }
}

#[hegel::test(test_cases = 256)]
fn permission_state_machine_pbt(tc: TestCase) {
    let model = PermissionModel::new(false);
    hegel::stateful::machine(model).steps(36).run(tc);
}

// ---------------------------------------------------------------------------
// 2. Dictation FSM model + Hegel stateful PBT
// ---------------------------------------------------------------------------

struct LiveSessionRecord {
    id: usize,
    signals: Receiver<TestSessionSignal>,
    cancelled_or_finalized: bool,
}

struct DictationModel {
    fsm: DictationFsm,
    next_id: usize,
    in_flight_starter: Option<usize>,
    active_session: Option<LiveSessionRecord>,
    retired_sessions: Vec<LiveSessionRecord>,
    asr_ready: bool,
    hold_pressed: bool,
    expected_mode: Option<ActiveSessionMode>,
    expected_veto: ListeningVeto,
    expected_pending_terminate: Option<TerminateKind>,
    deferred_reload_expected: bool,
    double_session_observed: bool,
    primes_invariant_violated: bool,
    ignored_mutated_state: bool,
}

impl DictationModel {
    fn new() -> Self {
        let fsm = DictationFsm::new();
        assert_eq!(
            fsm.state(),
            DictationState::ModelLoading,
            "DictationFsm must start in ModelLoading"
        );
        assert!(
            !fsm.has_live_session(),
            "DictationFsm must start with no live session"
        );
        Self {
            fsm,
            next_id: 1,
            in_flight_starter: None,
            active_session: None,
            retired_sessions: Vec::new(),
            asr_ready: false,
            hold_pressed: false,
            expected_mode: None,
            expected_veto: ListeningVeto::None,
            expected_pending_terminate: None,
            deferred_reload_expected: false,
            double_session_observed: false,
            primes_invariant_violated: false,
            ignored_mutated_state: false,
        }
    }

    fn expect_signal(rec: &mut LiveSessionRecord) -> Option<TestSessionSignal> {
        match rec.signals.recv_timeout(Duration::from_millis(250)) {
            Ok(sig) => {
                rec.cancelled_or_finalized = true;
                Some(sig)
            }
            Err(_) => None,
        }
    }

    fn drain_signal(rec: &mut LiveSessionRecord) -> Option<TestSessionSignal> {
        let mut last = None;
        while let Ok(sig) = rec.signals.try_recv() {
            rec.cancelled_or_finalized = true;
            last = Some(sig);
        }
        last
    }

    fn signal_name(sig: Option<TestSessionSignal>) -> &'static str {
        match sig {
            Some(TestSessionSignal::Cancel) => "Cancel",
            Some(TestSessionSignal::Finalize) => "Finalize",
            None => "None",
        }
    }
}

#[hegel::state_machine]
impl DictationModel {
    #[rule(weight = 2)]
    fn boot_ready(&mut self, tc: TestCase) {
        tc.assume(self.fsm.state() == DictationState::ModelLoading);
        tc.note("boot_ready(Idle)");
        self.asr_ready = true;
        self.fsm.set_state(DictationState::Idle);
        assert_eq!(self.fsm.state(), DictationState::Idle);
    }

    #[rule(weight = 3)]
    fn press_tap(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let outcome = self.fsm.on_press_tap();
        tc.note(&format!("press_tap from {before_state:?} -> {outcome:?}"));
        match (before_state, before_live) {
            (DictationState::Idle, false) => {
                assert!(
                    matches!(outcome, TapPressOutcome::ClaimedListening),
                    "expected ClaimedListening from Idle, got {outcome:?}"
                );
                if !outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                assert_eq!(self.fsm.state(), DictationState::Listening);
                if self.in_flight_starter.is_some() || self.active_session.is_some() {
                    self.double_session_observed = true;
                }
                let id = self.next_id;
                self.next_id += 1;
                self.in_flight_starter = Some(id);
                self.expected_mode = Some(ActiveSessionMode::Tap);
                self.expected_veto = ListeningVeto::None;
                self.expected_pending_terminate = None;
            }
            (DictationState::Listening, true) if self.expected_mode == Some(ActiveSessionMode::Tap) => {
                assert!(
                    matches!(outcome, TapPressOutcome::CancelledLive),
                    "expected CancelledLive from Listening(Tap) with live session, got {outcome:?}"
                );
                if !outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                if self.expected_veto == ListeningVeto::None {
                    self.expected_veto = ListeningVeto::Cancelled;
                }
                let rec = self
                    .active_session
                    .as_mut()
                    .expect("CancelledLive requires live session");
                let sig = Self::expect_signal(rec);
                assert!(
                    matches!(sig, Some(TestSessionSignal::Cancel)),
                    "CancelledLive must emit TestSessionSignal::Cancel, got {}",
                    Self::signal_name(sig)
                );
            }
            (DictationState::Listening, false) if self.expected_mode == Some(ActiveSessionMode::Tap) => {
                assert!(
                    matches!(outcome, TapPressOutcome::QueuedCancel),
                    "expected QueuedCancel during Tap cold-start gap, got {outcome:?}"
                );
                if !outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                if self.expected_veto == ListeningVeto::None {
                    self.expected_veto = ListeningVeto::Cancelled;
                }
                self.expected_pending_terminate = Some(TerminateKind::Cancel);
            }
            (DictationState::Listening, _) => {
                // Active Hold or CapsLock session ignores Tap presses.
                assert!(
                    matches!(outcome, TapPressOutcome::Ignored(DictationState::Listening)),
                    "active {:?} session must ignore Tap press, got {outcome:?}",
                    self.expected_mode
                );
                if outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                if self.fsm.state() != before_state || self.fsm.has_live_session() != before_live {
                    self.ignored_mutated_state = true;
                }
            }
            (state, live) => {
                let expected = if live {
                    panic!("invariant broken: live session in {state:?}");
                } else {
                    state
                };
                let TapPressOutcome::Ignored(observed) = outcome else {
                    panic!("expected Ignored({expected:?}), got {outcome:?}");
                };
                if outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                if observed != before_state
                    || self.fsm.state() != before_state
                    || self.fsm.has_live_session() != before_live
                {
                    self.ignored_mutated_state = true;
                }
            }
        }
    }

    #[rule(weight = 2)]
    fn press_hold(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let outcome = self.fsm.on_press_hold();
        tc.note(&format!("press_hold from {before_state:?} -> {outcome:?}"));
        match before_state {
            DictationState::Idle => {
                assert!(
                    matches!(outcome, HoldPressOutcome::ClaimedListening),
                    "expected HoldPressOutcome::ClaimedListening from Idle, got {outcome:?}"
                );
                if !outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                assert_eq!(self.fsm.state(), DictationState::Listening);
                if self.in_flight_starter.is_some() || self.active_session.is_some() {
                    self.double_session_observed = true;
                }
                let id = self.next_id;
                self.next_id += 1;
                self.in_flight_starter = Some(id);
                self.hold_pressed = true;
                self.expected_mode = Some(ActiveSessionMode::Hold);
                self.expected_veto = ListeningVeto::None;
                self.expected_pending_terminate = None;
            }
            state => {
                let HoldPressOutcome::Ignored(observed) = outcome else {
                    panic!("expected HoldPressOutcome::Ignored({state:?}), got {outcome:?}");
                };
                if outcome.primes_engine() {
                    self.primes_invariant_violated = true;
                }
                if observed != before_state
                    || self.fsm.state() != before_state
                    || self.fsm.has_live_session() != before_live
                {
                    self.ignored_mutated_state = true;
                }
            }
        }
    }

    #[rule(weight = 2)]
    fn release_hold(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let outcome = self.fsm.on_release_hold();
        tc.note(&format!(
            "release_hold from {before_state:?} (veto={:?}) -> {outcome:?}",
            self.expected_veto
        ));
        self.hold_pressed = false;
        if before_state == DictationState::Listening && self.expected_veto == ListeningVeto::None {
            if before_live {
                assert!(
                    matches!(outcome, HoldReleaseOutcome::Finalised),
                    "expected Finalised with live session, got {outcome:?}"
                );
                let rec = self
                    .active_session
                    .as_mut()
                    .expect("Finalised requires active session");
                let sig = Self::expect_signal(rec);
                assert!(
                    matches!(sig, Some(TestSessionSignal::Finalize)),
                    "Finalised must emit TestSessionSignal::Finalize, got {}",
                    Self::signal_name(sig)
                );
            } else {
                assert!(
                    matches!(outcome, HoldReleaseOutcome::QueuedFinalize),
                    "expected QueuedFinalize during cold-start gap, got {outcome:?}"
                );
                if self.expected_pending_terminate != Some(TerminateKind::Cancel) {
                    self.expected_pending_terminate = Some(TerminateKind::Finalize);
                }
            }
        } else {
            assert!(
                matches!(outcome, HoldReleaseOutcome::Ignored),
                "expected HoldReleaseOutcome::Ignored from {before_state:?} (veto={:?}), got {outcome:?}",
                self.expected_veto
            );
            if self.fsm.state() != before_state || self.fsm.has_live_session() != before_live {
                self.ignored_mutated_state = true;
            }
        }
    }

    #[rule(weight = 2)]
    fn release_active_hold(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let outcome = self.fsm.on_release_active_hold();
        tc.note(&format!(
            "release_active_hold from {before_state:?} (mode={:?}, veto={:?}) -> {outcome:?}",
            self.expected_mode, self.expected_veto
        ));
        if before_state == DictationState::Listening
            && self.expected_mode == Some(ActiveSessionMode::Hold)
            && self.expected_veto == ListeningVeto::None
        {
            if before_live {
                assert!(matches!(outcome, HoldReleaseOutcome::Finalised));
                let rec = self
                    .active_session
                    .as_mut()
                    .expect("Finalised requires active session");
                let sig = Self::expect_signal(rec);
                assert!(matches!(sig, Some(TestSessionSignal::Finalize)));
            } else {
                assert!(matches!(outcome, HoldReleaseOutcome::QueuedFinalize));
                if self.expected_pending_terminate != Some(TerminateKind::Cancel) {
                    self.expected_pending_terminate = Some(TerminateKind::Finalize);
                }
            }
        } else {
            assert!(matches!(outcome, HoldReleaseOutcome::Ignored));
            if self.fsm.state() != before_state || self.fsm.has_live_session() != before_live {
                self.ignored_mutated_state = true;
            }
        }
    }

    #[rule]
    fn secure_interrupt(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let interrupted = self.fsm.cancel_for_secure_input();
        tc.note(&format!(
            "secure_interrupt from {before_state:?} -> {interrupted}"
        ));
        if before_state == DictationState::Listening {
            assert!(interrupted);
            self.expected_veto = ListeningVeto::SecureInterrupted;
            if before_live {
                let rec = self
                    .active_session
                    .as_mut()
                    .expect("live session expected");
                let sig = Self::expect_signal(rec);
                assert!(matches!(sig, Some(TestSessionSignal::Cancel)));
            } else {
                self.expected_pending_terminate = Some(TerminateKind::Cancel);
            }
        } else {
            assert!(!interrupted);
        }
    }

    #[rule(weight = 3)]
    fn starter_install(&mut self, tc: TestCase) {
        tc.assume(self.in_flight_starter.is_some());
        let id = self.in_flight_starter.take().unwrap();
        let (session, signals) = Session::test_stub();
        let outcome = self.fsm.install_session(session);
        tc.note(&format!("starter_install(id={id}) -> {outcome:?}"));
        let mut rec = LiveSessionRecord {
            id,
            signals,
            cancelled_or_finalized: false,
        };
        match outcome {
            InstallOutcome::Installed(drained) => {
                assert_eq!(
                    drained, self.expected_pending_terminate,
                    "install_session drained unexpected pending_terminate"
                );
                self.expected_pending_terminate = None;
                if self.active_session.is_some() {
                    self.double_session_observed = true;
                }
                if let Some(kind) = drained {
                    let sig = Self::expect_signal(&mut rec);
                    let matched = matches!(
                        (kind, sig.as_ref()),
                        (TerminateKind::Cancel, Some(TestSessionSignal::Cancel))
                            | (TerminateKind::Finalize, Some(TestSessionSignal::Finalize))
                    );
                    assert!(
                        matched,
                        "drained {kind:?} must emit matching signal, got {}",
                        Self::signal_name(sig)
                    );
                } else {
                    let leaked = Self::drain_signal(&mut rec);
                    assert!(
                        leaked.is_none(),
                        "clean install must not receive stale terminate signal: {}",
                        Self::signal_name(leaked)
                    );
                }
                self.active_session = Some(rec);
            }
            InstallOutcome::Rejected(_) => {
                let sig = Self::expect_signal(&mut rec);
                assert!(
                    matches!(sig, Some(TestSessionSignal::Cancel)),
                    "rejected session must immediately receive Cancel, got {}",
                    Self::signal_name(sig)
                );
                self.retired_sessions.push(rec);
            }
        }
    }

    #[rule]
    fn duplicate_late_install_is_rejected(&mut self, tc: TestCase) {
        tc.assume(self.fsm.has_live_session() || self.fsm.state() != DictationState::Listening);
        let before_state = self.fsm.state();
        let before_live = self.fsm.has_live_session();
        let (session, signals) = Session::test_stub();
        let outcome = self.fsm.install_session(session);
        tc.note(&format!("duplicate_late_install -> {outcome:?}"));
        assert_eq!(
            outcome,
            InstallOutcome::Rejected(before_state),
            "install outside Listening or with occupied slot must reject with {before_state:?}"
        );
        assert_eq!(self.fsm.has_live_session(), before_live);
        let mut rejected = LiveSessionRecord {
            id: self.next_id,
            signals,
            cancelled_or_finalized: false,
        };
        self.next_id += 1;
        let rej_sig = Self::expect_signal(&mut rejected);
        assert!(
            matches!(rej_sig, Some(TestSessionSignal::Cancel)),
            "rejected duplicate must receive Cancel, got {}",
            Self::signal_name(rej_sig)
        );
        if let Some(live) = self.active_session.as_mut() {
            let extra = Self::drain_signal(live);
            assert!(
                extra.is_none(),
                "rejecting a duplicate install must not signal live session {}: {}",
                live.id,
                Self::signal_name(extra)
            );
        }
        self.retired_sessions.push(rejected);
    }

    #[rule]
    fn starter_abort(&mut self, tc: TestCase) {
        tc.assume(self.in_flight_starter.is_some() && self.active_session.is_none());
        let id = self.in_flight_starter.take().unwrap();
        let next = if self.asr_ready {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        };
        tc.note(&format!("starter_abort(id={id}) -> {next:?}"));
        self.fsm.abort_starter(next);
        self.expected_mode = None;
        self.expected_veto = ListeningVeto::None;
        self.expected_pending_terminate = None;
        assert_eq!(self.fsm.state(), next);
    }

    #[rule(weight = 3)]
    fn watcher_finish_session(&mut self, tc: TestCase) {
        tc.assume(self.fsm.has_live_session() && self.active_session.is_some());
        let go_to_transcribing = tc.draw(gs::booleans());
        let baseline = if self.asr_ready {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        };
        let mut rec = self.active_session.take().unwrap();
        let _ = Self::drain_signal(&mut rec);
        rec.cancelled_or_finalized = true;
        self.retired_sessions.push(rec);

        let speech_target = if go_to_transcribing {
            DictationState::Transcribing
        } else {
            baseline
        };
        let expected_verdict = match self.expected_veto {
            ListeningVeto::SecureInterrupted => SessionFinishVerdict::SecureInterrupted,
            ListeningVeto::Cancelled => SessionFinishVerdict::Cancelled,
            ListeningVeto::None => SessionFinishVerdict::Accepted,
        };
        let expected_next = match expected_verdict {
            SessionFinishVerdict::Accepted => speech_target,
            SessionFinishVerdict::Cancelled | SessionFinishVerdict::SecureInterrupted => baseline,
        };
        tc.note(&format!(
            "watcher_finish_checked(speech_target={speech_target:?}, veto={:?}) -> {expected_verdict:?}",
            self.expected_veto
        ));
        let verdict = self.fsm.finish_session_checked(speech_target, baseline);
        assert_eq!(verdict, expected_verdict);
        assert_eq!(self.fsm.state(), expected_next);
        self.expected_mode = None;
        self.expected_veto = ListeningVeto::None;
        self.expected_pending_terminate = None;
        assert!(!self.fsm.has_live_session());
    }

    #[rule(weight = 2)]
    fn enter_rewriting(&mut self, tc: TestCase) {
        tc.assume(self.fsm.state() == DictationState::Transcribing);
        tc.note("enter_rewriting");
        self.fsm.set_state(DictationState::Rewriting);
        assert_eq!(self.fsm.state(), DictationState::Rewriting);
    }

    #[rule(weight = 3)]
    fn complete_post_session(&mut self, tc: TestCase) {
        tc.assume(matches!(
            self.fsm.state(),
            DictationState::Transcribing | DictationState::Rewriting
        ));
        let baseline = if self.asr_ready {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        };
        tc.note(&format!("complete_post_session({baseline:?})"));
        self.fsm.set_state(baseline);
        assert_eq!(self.fsm.state(), baseline);
    }

    #[rule]
    fn worker_panic_recover(&mut self, tc: TestCase) {
        tc.assume(
            self.fsm.state() != DictationState::Idle
                || self.in_flight_starter.is_some()
                || self.active_session.is_some(),
        );
        let next = if self.asr_ready {
            DictationState::Idle
        } else {
            DictationState::ModelLoading
        };
        tc.note(&format!("worker_panic_recover({next:?})"));
        self.in_flight_starter = None;
        self.expected_mode = None;
        self.expected_veto = ListeningVeto::None;
        self.expected_pending_terminate = None;
        if let Some(mut rec) = self.active_session.take() {
            rec.cancelled_or_finalized = true;
            self.retired_sessions.push(rec);
        }
        self.fsm.recover(next);
        assert_eq!(self.fsm.state(), next);
        assert!(!self.fsm.has_live_session());
    }

    #[rule(weight = 2)]
    fn claim_model_reload_or_defer(&mut self, tc: TestCase) {
        let before_state = self.fsm.state();
        let claimed = self.fsm.claim_model_reload_or_defer();
        tc.note(&format!(
            "claim_model_reload_or_defer(before={before_state:?}) -> {claimed}"
        ));
        if before_state == DictationState::Idle {
            assert!(claimed);
            assert!(
                self.in_flight_starter.is_none() && self.active_session.is_none(),
                "cannot claim reload at Idle while starter or session exists"
            );
            assert_eq!(self.fsm.state(), DictationState::ModelLoading);
            self.asr_ready = false;
            self.deferred_reload_expected = false;
        } else {
            assert!(!claimed);
            assert_eq!(self.fsm.state(), before_state);
            self.deferred_reload_expected = true;
        }
    }

    #[rule]
    fn take_deferred_reload(&mut self, tc: TestCase) {
        let is_idle = self.fsm.state() == DictationState::Idle;
        let taken = self.fsm.take_deferred_reload();
        tc.note(&format!("take_deferred_reload(idle={is_idle}) -> {taken}"));
        if is_idle {
            assert_eq!(taken, self.deferred_reload_expected);
            self.deferred_reload_expected = false;
            assert!(!self.fsm.take_deferred_reload());
        } else {
            assert!(!taken);
        }
    }

    #[invariant(always_run)]
    fn check_dictation_invariants(&mut self, _tc: TestCase) {
        assert!(
            !self.double_session_observed,
            "FSM permitted overlapping dictation sessions"
        );
        assert!(
            !self.primes_invariant_violated,
            "primes_engine() disagreed with outcome contract"
        );
        assert!(
            !self.ignored_mutated_state,
            "Ignored hotkey edge mutated FSM state or session slot"
        );
        if self.fsm.has_live_session() {
            assert_eq!(
                self.fsm.state(),
                DictationState::Listening,
                "live session cannot exist outside Listening state"
            );
        }
        assert_eq!(self.fsm.active_mode(), self.expected_mode);
        assert_eq!(self.fsm.listening_veto(), self.expected_veto);
        assert_eq!(
            self.fsm.pending_terminate(),
            self.expected_pending_terminate
        );
        for rec in &self.retired_sessions {
            assert!(
                rec.cancelled_or_finalized,
                "retired session {} ended without finalize or cancel",
                rec.id
            );
        }
    }
}

#[hegel::test(test_cases = 256)]
fn dictation_state_machine_pbt(tc: TestCase) {
    let model = DictationModel::new();
    hegel::stateful::machine(model).steps(32).run(tc);
}

// ---------------------------------------------------------------------------
// 3. Negative / planted-bug proof checks (disabled Hegel DB)
// ---------------------------------------------------------------------------

#[test]
fn planted_marker_file_bug_fails_permission_pbt_with_reset_then_click() {
    let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_lines = Arc::clone(&lines);
    let sink: Arc<dyn Fn(&str) + Send + Sync> =
        Arc::new(move |msg: &str| sink_lines.lock().unwrap().push(msg.to_string()));

    let result = catch_unwind(AssertUnwindSafe(|| {
        hegel::with_output_override(sink, || {
            Hegel::new(|tc: TestCase| {
                let model = PermissionModel::new(true);
                hegel::stateful::machine(model).steps(20).run(tc);
            })
            .settings(
                Settings::new()
                    .test_cases(256)
                    .database(Database::Disabled)
                    .derandomize(true),
            )
            .run();
        });
    }));

    assert!(
        result.is_err(),
        "marker-file bug surviving tccutil reset MUST fail permission PBT"
    );
    let trace = lines.lock().unwrap().join("\n");
    assert!(
        trace.contains("tccutil_reset") && trace.contains("click_grant"),
        "expected shrunk counterexample trace containing tccutil_reset followed by click_grant; got:\n{trace}"
    );
}

// ---------------------------------------------------------------------------
// 4. Randomized trace conformance against TLA+ specs via `everystate conform`
// ---------------------------------------------------------------------------

struct Rng64(u64);

impl Rng64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }
}

fn require_everystate_available() -> bool {
    Command::new("everystate")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_everystate_conform(
    spec: &str,
    cfg: &str,
    lines: &[serde_json::Value],
) -> std::process::Output {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut file = tempfile::NamedTempFile::new().expect("create temporary trace file");
    for line in lines {
        writeln!(file, "{line}").expect("write trace observation");
    }
    file.flush().expect("flush trace file");

    Command::new("everystate")
        .current_dir(manifest_dir)
        .args([
            "conform",
            "-trace",
            file.path().to_str().expect("UTF-8 temp path"),
            spec,
            "-config",
            cfg,
        ])
        .output()
        .expect("run everystate conform")
}

#[test]
fn dictation_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    let fsm_str = |s: DictationState| match s {
        DictationState::Idle => "Idle",
        DictationState::Listening => "Listening",
        DictationState::ModelLoading => "ModelLoading",
        DictationState::Transcribing => "Transcribing",
        DictationState::Rewriting => "Rewriting",
    };
    let mode_str = |m: Option<ActiveSessionMode>| match m {
        None => "none",
        Some(ActiveSessionMode::Tap) => "Tap",
        Some(ActiveSessionMode::Hold) => "Hold",
        Some(ActiveSessionMode::CapsLock) => "CapsLock",
    };
    let term_str = |t: Option<TerminateKind>| match t {
        None => "none",
        Some(TerminateKind::Cancel) => "cancel",
        Some(TerminateKind::Finalize) => "finalize",
    };
    let veto_str = |v: ListeningVeto| match v {
        ListeningVeto::None => "none",
        ListeningVeto::Cancelled => "cancel",
        ListeningVeto::SecureInterrupted => "secure",
    };

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let fsm = DictationFsm::new();
        let mut starter_running = [false; 3];
        let mut watcher_running = [false; 3];
        let mut used = [false; 3];
        let mut active_slot: usize = 0;
        let mut pending_session: Option<(usize, Session, Receiver<TestSessionSignal>)> = None;
        let mut live_session: Option<(usize, Receiver<TestSessionSignal>)> = None;

        let snapshot = |fsm: &DictationFsm, active_slot: usize| {
            json!({
                "fsmState": fsm_str(fsm.state()),
                "activeMode": mode_str(fsm.active_mode()),
                "sessionSlot": active_slot,
                "pendingTerm": term_str(fsm.pending_terminate()),
                "veto": veto_str(fsm.listening_veto()),
                "reloadDeferred": fsm.reload_deferred(),
                "overwriteBug": false,
                "vetoBypassBug": false
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(&fsm, active_slot)
        })];

        for _step in 0..36 {
            let mut choices: Vec<&'static str> = Vec::new();
            match fsm.state() {
                DictationState::ModelLoading => {
                    choices.push("ModelReady");
                    choices.push("ClaimReloadOrDefer");
                }
                DictationState::Idle => {
                    if !used[1] || !used[2] {
                        choices.push("PressTapStart");
                        choices.push("PressHoldStart");
                    }
                    choices.push("ClaimReloadOrDefer");
                    if fsm.reload_deferred() {
                        choices.push("TakeDeferredReload");
                    }
                }
                DictationState::Listening => {
                    if fsm.active_mode() == Some(ActiveSessionMode::Tap) {
                        choices.push("PressTapCancel");
                    }
                    if fsm.active_mode() == Some(ActiveSessionMode::Hold)
                        && fsm.listening_veto() == ListeningVeto::None
                    {
                        choices.push("ReleaseActiveHold");
                    }
                    if fsm.listening_veto() == ListeningVeto::None {
                        choices.push("MenuStopFinalize");
                    }
                    choices.push("SecureInterruptListening");
                    choices.push("ClaimReloadOrDefer");
                }
                DictationState::Transcribing => {
                    choices.push("EnterRewriting");
                    choices.push("FinishPostCapture");
                    choices.push("ClaimReloadOrDefer");
                }
                DictationState::Rewriting => {
                    choices.push("FinishPostCapture");
                    choices.push("ClaimReloadOrDefer");
                }
            }
            if starter_running[1] || starter_running[2] {
                choices.push("StarterInstall");
                choices.push("StarterAbortOrPanic");
            }
            if watcher_running[1] || watcher_running[2] {
                choices.push("WatcherFinishSpeech");
                choices.push("WatcherFinishNoSpeech");
                choices.push("WatcherPanic");
            }
            if choices.is_empty() {
                break;
            }
            let action = choices[rng.range(choices.len())];

            match action {
                "ModelReady" => {
                    fsm.set_state(DictationState::Idle);
                    trace.push(json!({
                        "action": "ModelReady",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "PressTapStart" => {
                    let k = if !used[1] { 1 } else { 2 };
                    used[k] = true;
                    assert!(matches!(fsm.on_press_tap(), TapPressOutcome::ClaimedListening));
                    starter_running[k] = true;
                    let (session, rx) = Session::test_stub();
                    pending_session = Some((k, session, rx));
                    trace.push(json!({
                        "action": "PressTapStart",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "PressHoldStart" => {
                    let k = if !used[1] { 1 } else { 2 };
                    used[k] = true;
                    assert!(matches!(fsm.on_press_hold(), HoldPressOutcome::ClaimedListening));
                    starter_running[k] = true;
                    let (session, rx) = Session::test_stub();
                    pending_session = Some((k, session, rx));
                    trace.push(json!({
                        "action": "PressHoldStart",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "PressTapCancel" => {
                    let _ = fsm.on_press_tap();
                    trace.push(json!({
                        "action": "PressTapCancel",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "ReleaseActiveHold" => {
                    let _ = fsm.on_release_active_hold();
                    trace.push(json!({
                        "action": "ReleaseActiveHold",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "MenuStopFinalize" => {
                    let _ = fsm.on_release_hold();
                    trace.push(json!({
                        "action": "MenuStopFinalize",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "SecureInterruptListening" => {
                    assert!(fsm.cancel_for_secure_input());
                    trace.push(json!({
                        "action": "SecureInterruptListening",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "StarterInstall" => {
                    let (k, session, rx) = pending_session.take().unwrap();
                    starter_running[k] = false;
                    if let InstallOutcome::Installed(_) = fsm.install_session(session) {
                        active_slot = k;
                        watcher_running[k] = true;
                        live_session = Some((k, rx));
                    }
                    trace.push(json!({
                        "action": "StarterInstall",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "StarterAbortOrPanic" => {
                    let (k, _s, _rx) = pending_session.take().unwrap();
                    starter_running[k] = false;
                    fsm.abort_starter(DictationState::Idle);
                    active_slot = 0;
                    trace.push(json!({
                        "action": "StarterAbortOrPanic",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherFinishSpeech" => {
                    let (k, _rx) = live_session.take().unwrap();
                    watcher_running[k] = false;
                    let _ = fsm.finish_session_checked(
                        DictationState::Transcribing,
                        DictationState::Idle,
                    );
                    if active_slot == k {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "WatcherFinishSpeech",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherFinishNoSpeech" => {
                    let (k, _rx) = live_session.take().unwrap();
                    watcher_running[k] = false;
                    let _ = fsm.finish_session_checked(DictationState::Idle, DictationState::Idle);
                    if active_slot == k {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "WatcherFinishNoSpeech",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherPanic" => {
                    let (k, _rx) = live_session.take().unwrap();
                    watcher_running[k] = false;
                    fsm.recover(DictationState::Idle);
                    active_slot = 0;
                    trace.push(json!({
                        "action": "WatcherPanic",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "EnterRewriting" => {
                    fsm.set_state(DictationState::Rewriting);
                    trace.push(json!({
                        "action": "EnterRewriting",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "FinishPostCapture" => {
                    fsm.set_state(DictationState::Idle);
                    trace.push(json!({
                        "action": "FinishPostCapture",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "ClaimReloadOrDefer" => {
                    let _ = fsm.claim_model_reload_or_defer();
                    trace.push(json!({
                        "action": "ClaimReloadOrDefer",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "TakeDeferredReload" => {
                    assert!(fsm.take_deferred_reload());
                    trace.push(json!({
                        "action": "TakeDeferredReload",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                _ => unreachable!(),
            }
        }

        let output = run_everystate_conform(
            "docs/tla/DictationLifecycle.tla",
            "docs/tla/DictationLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} dictation trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn permission_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x517c_c1b7_2722_0a95));
        let mut machine = PermissionMachine::new();
        let mut platform = FakePlatformPermissions::new();
        let mut installed = false;
        let mut pending_rechecks: Vec<u64> = Vec::new();

        let snapshot = |installed: bool,
                        machine: &PermissionMachine,
                        platform: &FakePlatformPermissions,
                        pending_rechecks: &[u64]| {
            json!({
                "installed": installed,
                "activeId": platform.current_identity,
                "dialogVisible": machine.dialog_visible(),
                "refreshWhenActive": machine.refresh_when_active(),
                "appActive": platform.app_active,
                "promptLive": platform.consent_prompt_showing.is_some(),
                "recheckGen": machine.input_request_generation(),
                "pendingRechecks": pending_rechecks,
                "activationObserved": machine.input_request_activation_observed(),
                "openSettingsWhilePrompt": platform.settings_opened_while_prompt_showing
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(installed, &machine, &platform, &pending_rechecks)
        })];

        installed = true;
        let st = platform.current_state();
        run_permission_event(
            &mut machine,
            &mut platform,
            PermissionEvent::Install {
                state: st,
                preview_scope: None,
            },
        );
        trace.push(json!({
            "action": "Install",
            "state": snapshot(installed, &machine, &platform, &pending_rechecks)
        }));

        for _ in 0..24 {
            let mut choices: Vec<&'static str> = Vec::new();
            let prompt_live = platform.consent_prompt_showing.is_some();
            let cur_gen = machine.input_request_generation();
            if !machine.dialog_visible() && !prompt_live && platform.app_active {
                choices.push("ShowDashboard");
            }
            if machine.dialog_visible() {
                choices.push("DismissDashboard");
            }
            if machine.dialog_visible()
                && !prompt_live
                && !platform.current_state().input_monitoring.is_granted()
                && cur_gen < 2
            {
                choices.push("ClickGrant");
            }
            if machine.dialog_visible()
                && !prompt_live
                && platform.current_state().input_monitoring.is_granted()
            {
                choices.push("ClickOpenSettings");
                choices.push("ClickOpenSettingsFailed");
            }
            if prompt_live {
                choices.push("PromptRespondGrant");
                choices.push("PromptRespondDeny");
            }
            if !platform.app_active
                && !prompt_live
                && !platform.current_state().input_monitoring.is_granted()
            {
                choices.push("UserGrantInSettings");
            }
            if platform.app_active && !prompt_live {
                choices.push("AppDeactivate");
            }
            if !platform.app_active && !prompt_live {
                choices.push("AppReactivate");
            }
            if cur_gen > 0 && pending_rechecks.contains(&cur_gen) {
                choices.push("RecheckFireCurrent");
            }
            if pending_rechecks.iter().any(|&g| g != cur_gen) {
                choices.push("RecheckFireStale");
            }
            if !prompt_live {
                choices.push("TccReset");
                choices.push("RebuildNewIdentity");
            }
            if choices.is_empty() {
                break;
            }

            let picked = choices[rng.range(choices.len())];
            let (tla_action, params): (&'static str, Option<serde_json::Value>) = match picked {
                "ShowDashboard" => {
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::ShowDashboard,
                    );
                    ("ShowDashboard", None)
                }
                "DismissDashboard" => {
                    let s = platform.current_state();
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardDismissed { state: s },
                    );
                    ("DismissDashboard", None)
                }
                "ClickGrant" => {
                    let s = platform.current_state();
                    let suppressed = platform
                        .suppressed_input_prompt_by_identity
                        .get(&platform.current_identity)
                        .copied()
                        .unwrap_or(false);
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardDismissed { state: s },
                    );
                    let effects = run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardActionClicked {
                            permission: Permission::InputMonitoring,
                            status: s.input_monitoring,
                            scope: DashboardScope::All,
                        },
                    );
                    for ef in effects {
                        if let PermissionEffect::ScheduleInputRecheck { generation, .. } = ef {
                            if !pending_rechecks.contains(&generation) {
                                pending_rechecks.push(generation);
                                pending_rechecks.sort_unstable();
                            }
                        }
                    }
                    if suppressed {
                        ("ClickGrantPromptSuppressed", None)
                    } else {
                        ("ClickGrantPromptAppears", None)
                    }
                }
                "ClickOpenSettings" => {
                    platform.open_settings_succeeds = true;
                    let s = platform.current_state();
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardDismissed { state: s },
                    );
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardActionClicked {
                            permission: Permission::InputMonitoring,
                            status: PermissionStatus::Granted,
                            scope: DashboardScope::All,
                        },
                    );
                    ("ClickOpenSettings", None)
                }
                "ClickOpenSettingsFailed" => {
                    platform.open_settings_succeeds = false;
                    let s = platform.current_state();
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardDismissed { state: s },
                    );
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::DashboardActionClicked {
                            permission: Permission::InputMonitoring,
                            status: PermissionStatus::Granted,
                            scope: DashboardScope::All,
                        },
                    );
                    platform.open_settings_succeeds = true;
                    ("ClickOpenSettingsFailed", None)
                }
                "PromptRespondGrant" => {
                    platform.consent_prompt_showing = None;
                    platform.set_permission_status(
                        Permission::InputMonitoring,
                        PermissionStatus::Granted,
                    );
                    platform
                        .suppressed_input_prompt_by_identity
                        .insert(platform.current_identity, false);
                    ("PromptRespondGrant", None)
                }
                "PromptRespondDeny" => {
                    platform.consent_prompt_showing = None;
                    platform.set_permission_status(
                        Permission::InputMonitoring,
                        PermissionStatus::NotGranted,
                    );
                    platform
                        .suppressed_input_prompt_by_identity
                        .insert(platform.current_identity, true);
                    ("PromptRespondDeny", None)
                }
                "UserGrantInSettings" => {
                    platform.set_permission_status(
                        Permission::InputMonitoring,
                        PermissionStatus::Granted,
                    );
                    platform
                        .suppressed_input_prompt_by_identity
                        .insert(platform.current_identity, false);
                    ("UserGrantInSettings", None)
                }
                "AppDeactivate" => {
                    platform.app_active = false;
                    ("AppDeactivate", None)
                }
                "AppReactivate" => {
                    platform.app_active = true;
                    let s = platform.current_state();
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::AppDidBecomeActive { state: s },
                    );
                    ("AppReactivate", None)
                }
                "RecheckFireCurrent" => {
                    let gen = cur_gen;
                    pending_rechecks.retain(|&g| g != gen);
                    let granted = platform.current_state().input_monitoring.is_granted();
                    let active = platform.app_active;
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::InputMonitoringRecheckFired {
                            permission: Permission::InputMonitoring,
                            scope: DashboardScope::All,
                            generation: gen,
                            granted,
                            app_active: active,
                        },
                    );
                    ("RecheckFireCurrent", None)
                }
                "RecheckFireStale" => {
                    let stale_gen = *pending_rechecks.iter().find(|&&g| g != cur_gen).unwrap();
                    pending_rechecks.retain(|&g| g != stale_gen);
                    let granted = platform.current_state().input_monitoring.is_granted();
                    let active = platform.app_active;
                    run_permission_event(
                        &mut machine,
                        &mut platform,
                        PermissionEvent::InputMonitoringRecheckFired {
                            permission: Permission::InputMonitoring,
                            scope: DashboardScope::All,
                            generation: stale_gen,
                            granted,
                            app_active: active,
                        },
                    );
                    ("RecheckFireStale", Some(json!([stale_gen])))
                }
                "TccReset" => {
                    let id = platform.current_identity;
                    platform.set_permission_status(
                        Permission::InputMonitoring,
                        PermissionStatus::NotGranted,
                    );
                    platform
                        .suppressed_input_prompt_by_identity
                        .insert(id, false);
                    ("TccReset", None)
                }
                "RebuildNewIdentity" => {
                    platform.current_identity = if platform.current_identity == 1 { 2 } else { 1 };
                    ("RebuildNewIdentity", None)
                }
                _ => unreachable!(),
            };

            let mut entry = json!({
                "action": tla_action,
                "state": snapshot(installed, &machine, &platform, &pending_rechecks)
            });
            if let Some(p) = params {
                entry["params"] = p;
            }
            trace.push(entry);
        }

        let output = run_everystate_conform(
            "docs/tla/PermissionLifecycle.tla",
            "docs/tla/PermissionLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} permission trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn planted_out_of_spec_traces_fail_everystate_conform() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    // 1. Live session outside Listening must fail DictationLifecycle.
    let broken_dictation = vec![
        json!({
            "state": {
                "fsmState": "ModelLoading",
                "activeMode": "none",
                "sessionSlot": 0,
                "pendingTerm": "none",
                "veto": "none",
                "reloadDeferred": false,
                "overwriteBug": false,
                "vetoBypassBug": false
            }
        }),
        json!({
            "state": {
                "fsmState": "Idle",
                "activeMode": "none",
                "sessionSlot": 1,
                "pendingTerm": "none",
                "veto": "none",
                "reloadDeferred": false,
                "overwriteBug": false,
                "vetoBypassBug": false
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/DictationLifecycle.tla",
        "docs/tla/DictationLifecycle.cfg",
        &broken_dictation,
    );
    assert!(
        !out.status.success(),
        "out-of-spec dictation trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 2. Vetoed session jumping to Transcribing must fail DictationLifecycle.
    let broken_veto = vec![
        json!({
            "state": {
                "fsmState": "ModelLoading",
                "activeMode": "none",
                "sessionSlot": 0,
                "pendingTerm": "none",
                "veto": "none",
                "reloadDeferred": false,
                "overwriteBug": false,
                "vetoBypassBug": false
            }
        }),
        json!({"action": "ModelReady", "state": {"fsmState": "Idle"}}),
        json!({"action": "PressTapStart", "params": [1], "state": {"fsmState": "Listening", "activeMode": "Tap"}}),
        json!({"action": "StarterInstall", "params": [1], "state": {"fsmState": "Listening", "sessionSlot": 1}}),
        json!({"action": "PressTapCancel", "state": {"fsmState": "Listening", "veto": "cancel"}}),
        json!({"action": "WatcherFinishSpeech", "params": [1], "state": {"fsmState": "Transcribing", "sessionSlot": 0, "veto": "none"}}),
    ];
    let out = run_everystate_conform(
        "docs/tla/DictationLifecycle.tla",
        "docs/tla/DictationLifecycle.cfg",
        &broken_veto,
    );
    assert!(
        !out.status.success(),
        "veto bypass trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 3. Opening System Settings while consent prompt is live must fail PermissionLifecycle.
    let broken_permission = vec![
        json!({
            "state": {
                "installed": false,
                "activeId": 1,
                "dialogVisible": false,
                "refreshWhenActive": false,
                "appActive": true,
                "promptLive": false,
                "recheckGen": 0,
                "pendingRechecks": [],
                "activationObserved": false,
                "openSettingsWhilePrompt": false
            }
        }),
        json!({
            "action": "Install",
            "state": {
                "installed": true,
                "dialogVisible": true,
                "promptLive": false,
                "openSettingsWhilePrompt": false
            }
        }),
        json!({
            "state": {
                "installed": true,
                "openSettingsWhilePrompt": true
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/PermissionLifecycle.tla",
        "docs/tla/PermissionLifecycle.cfg",
        &broken_permission,
    );
    assert!(
        !out.status.success(),
        "out-of-spec permission trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 4. Recognizer reporting loadedRev != 0 while Booting must fail RecognizerLifecycle.
    let broken_recognizer = vec![
        json!({
            "state": {
                "phase": "Booting",
                "loadedRev": 0,
                "diskRev": 1,
                "saveGen": 0,
                "attemptRev": 0,
                "attemptGen": 0,
                "failedRev": 0,
                "failedGen": 0,
                "reloadDeferred": false,
                "spuriousDeferBug": false
            }
        }),
        json!({
            "state": {
                "phase": "Booting",
                "loadedRev": 1,
                "diskRev": 1,
                "saveGen": 0,
                "attemptRev": 0,
                "attemptGen": 0,
                "failedRev": 0,
                "failedGen": 0,
                "reloadDeferred": false,
                "spuriousDeferBug": false
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/RecognizerLifecycle.tla",
        "docs/tla/RecognizerLifecycle.cfg",
        &broken_recognizer,
    );
    assert!(
        !out.status.success(),
        "out-of-spec recognizer trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 5. Desynced worker remaining Ready must fail WorkerIpcLifecycle.
    let broken_worker = vec![
        json!({
            "state": {
                "phase": "AwaitingReady",
                "childAlive": true,
                "pipesOpen": true,
                "reaped": false,
                "desynced": false,
                "respawns": 0,
                "ioWhileDeadBug": false
            }
        }),
        json!({"action": "ReadyOk", "state": {"phase": "Ready"}}),
        json!({
            "state": {
                "phase": "Ready",
                "desynced": true
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/WorkerIpcLifecycle.tla",
        "docs/tla/WorkerIpcLifecycle.cfg",
        &broken_worker,
    );
    assert!(
        !out.status.success(),
        "desynced Ready worker trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 6. Speculative transcript before confirmed speech must fail StreamerLifecycle.
    let broken_streamer = vec![
        json!({
            "state": {
                "phase": "AwaitingSpeech",
                "sawSpeech": false,
                "hasEarly": false,
                "candidateDegraded": false,
                "decoderStatus": "Active",
                "targetSlot": "Unstarted",
                "committedStaleEarly": false,
                "decodedAfterAbandon": false
            }
        }),
        json!({
            "state": {
                "phase": "SpeculativeReady",
                "sawSpeech": false,
                "hasEarly": true
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/StreamerLifecycle.tla",
        "docs/tla/StreamerLifecycle.cfg",
        &broken_streamer,
    );
    assert!(
        !out.status.success(),
        "pre-speech speculative trace must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 7. Audio capture buffer/tap mismatch after freeze must fail AudioCaptureCutoff.
    let broken_cutoff = vec![
        json!({
            "state": {
                "frozen": false,
                "accepted": 0,
                "cutoff": -1,
                "bufferLen": 0,
                "tapLen": 0,
                "cbInLock": false,
                "cbPendingChunk": 0,
                "streamStopped": false,
                "flushed": false
            }
        }),
        json!({
            "state": {
                "frozen": true,
                "accepted": 1,
                "cutoff": 1,
                "bufferLen": 2,
                "tapLen": 1
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/AudioCaptureCutoff.tla",
        "docs/tla/AudioCaptureCutoff.cfg",
        &broken_cutoff,
    );
    assert!(
        !out.status.success(),
        "post-freeze buffer/tap divergence must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );

    // 8. Disabled tap still holding Chord must fail HotkeySettingsLifecycle.
    let broken_hotkey = vec![
        json!({
            "state": {
                "binding": "Chord",
                "held": "Idle",
                "tapHealth": "Active",
                "recorderPhase": "Idle",
                "liveWindowId": 0,
                "closingWindowIds": [],
                "nextWindowId": 1,
                "popupLocked": false,
                "preservedMode": "Tap",
                "triggeredWhileSuppressed": false,
                "droppedLiveWindow": false
            }
        }),
        json!({
            "state": {
                "tapHealth": "DisabledByUserInput",
                "held": "Chord"
            }
        }),
    ];
    let out = run_everystate_conform(
        "docs/tla/HotkeySettingsLifecycle.tla",
        "docs/tla/HotkeySettingsLifecycle.cfg",
        &broken_hotkey,
    );
    assert!(
        !out.status.success(),
        "disabled tap holding Chord must fail everystate conform; stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn hotkey_settings_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    let chord_flags = core_graphics::event::CGEventFlags::CGEventFlagCommand
        | core_graphics::event::CGEventFlags::CGEventFlagShift;
    let chord_key: u16 = core_graphics::event::KeyCode::SPACE;
    let chord_binding = Binding::Chord {
        required_mods: chord_flags,
        main_key: chord_key,
    };

    let binding_str = |b: Binding| match b {
        Binding::Chord { .. } => "Chord",
        Binding::CapsLockToggle => "CapsLock",
        Binding::Eject => "Eject",
    };
    let held_str = |h: HeldTrigger| match h {
        HeldTrigger::Idle => "Idle",
        HeldTrigger::Chord { .. } => "Chord",
        HeldTrigger::Eject { .. } => "Eject",
    };
    let health_str = |h: TapHealth| match h {
        TapHealth::Active => "Active",
        TapHealth::DisabledByUserInput => "DisabledByUserInput",
    };

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let mut latch = HotkeyLatchFsm::new(chord_binding);
        let mut recorder_phase = "Idle";
        let mut live_window_id: u64 = 0;
        let mut closing_ids: Vec<u64> = Vec::new();
        let mut next_window_id: u64 = 1;
        let mut popup_state = ModePopupState::Editable(TriggerMode::Tap);

        let snapshot = |latch: &HotkeyLatchFsm,
                        recorder_phase: &str,
                        live_window_id: u64,
                        closing_ids: &[u64],
                        next_window_id: u64,
                        popup_state: ModePopupState| {
            let popup_locked = matches!(popup_state, ModePopupState::LockedForCapsLock { .. });
            let preserved = match popup_state {
                ModePopupState::Editable(m) | ModePopupState::LockedForCapsLock { preserved: m } => {
                    match m {
                        TriggerMode::Tap => "Tap",
                        TriggerMode::TapFast => "TapFast",
                        TriggerMode::Hold => "Hold",
                    }
                }
            };
            json!({
                "binding": binding_str(latch.binding()),
                "held": held_str(latch.held()),
                "tapHealth": health_str(latch.tap_health()),
                "recorderPhase": recorder_phase,
                "liveWindowId": live_window_id,
                "closingWindowIds": closing_ids,
                "nextWindowId": next_window_id,
                "popupLocked": popup_locked,
                "preservedMode": preserved,
                "triggeredWhileSuppressed": false,
                "droppedLiveWindow": false
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(
                &latch,
                recorder_phase,
                live_window_id,
                &closing_ids,
                next_window_id,
                popup_state,
            )
        })];

        for _ in 0..32 {
            let mut choices: Vec<&'static str> = Vec::new();
            choices.push("RebindTo");
            if latch.tap_health() == TapHealth::Active
                && matches!(latch.binding(), Binding::Chord { .. })
                && latch.held() == HeldTrigger::Idle
            {
                choices.push("HidKeyDown");
            }
            if matches!(latch.held(), HeldTrigger::Chord { .. }) {
                choices.push("HidKeyUp");
            }
            if matches!(latch.binding(), Binding::Eject) && latch.held() == HeldTrigger::Idle {
                choices.push("EjectKeyDown");
            }
            if matches!(latch.held(), HeldTrigger::Eject { .. }) {
                choices.push("EjectKeyUp");
            }
            if latch.held() != HeldTrigger::Idle {
                choices.push("ClearHeld");
            }
            if latch.tap_health() == TapHealth::Active {
                choices.push("TapDisabledTimeout");
                choices.push("TapDisabledUserInput");
            }
            if live_window_id == 0 && next_window_id <= 2 {
                choices.push("OpenSettings");
            }
            if live_window_id != 0 && recorder_phase != "Recording" {
                choices.push("BeginRecording");
            }
            if live_window_id != 0 && recorder_phase == "Recording" {
                choices.push("CaptureShortcutCapsLock");
                choices.push("CaptureShortcutNonCaps");
            }
            if recorder_phase == "PostCaptureSuppress" {
                choices.push("ExpireSuppression");
            }
            if live_window_id != 0 {
                choices.push("CloseSettings");
            }
            if !closing_ids.is_empty() {
                choices.push("RunDeferredDrop");
            }

            let picked = choices[rng.range(choices.len())];
            let mut params: Option<serde_json::Value> = None;
            match picked {
                "RebindTo" => {
                    let targets: Vec<Binding> = [
                        chord_binding,
                        Binding::CapsLockToggle,
                        Binding::Eject,
                    ]
                    .into_iter()
                    .filter(|&b| binding_str(b) != binding_str(latch.binding()))
                    .collect();
                    let next_b = targets[rng.range(targets.len())];
                    latch.rebind(next_b);
                    params = Some(json!([binding_str(next_b)]));
                }
                "HidKeyDown" => {
                    let suppressed = recorder_phase != "Idle";
                    let action = latch.on_hid_key_down(chord_key, chord_flags, false, suppressed);
                    if suppressed {
                        assert_eq!(action, LatchAction::None);
                    } else {
                        assert!(matches!(
                            action,
                            LatchAction::FirePress(crate::hotkey::PressTrigger {
                                latch_id: Some(_),
                                ..
                            })
                        ));
                    }
                }
                "HidKeyUp" => {
                    assert!(matches!(
                        latch.on_hid_key_up(chord_key),
                        LatchAction::FireRelease { .. }
                    ));
                }
                "EjectKeyDown" => {
                    let suppressed = recorder_phase != "Idle";
                    let action = latch.on_eject_down(false, suppressed);
                    if suppressed {
                        assert_eq!(action, LatchAction::None);
                    } else {
                        assert!(matches!(
                            action,
                            LatchAction::FirePress(crate::hotkey::PressTrigger {
                                latch_id: Some(_),
                                ..
                            })
                        ));
                    }
                }
                "EjectKeyUp" => {
                    assert!(matches!(
                        latch.on_eject_up(),
                        LatchAction::FireRelease { .. }
                    ));
                }
                "ClearHeld" => {
                    latch.clear_held();
                }
                "TapDisabledTimeout" => {
                    let was_chord = matches!(latch.held(), HeldTrigger::Chord { .. });
                    assert_eq!(
                        latch.on_tap_disabled_timeout(),
                        LatchAction::ReenableTap {
                            fire_release: was_chord,
                            release_gen: None,
                        }
                    );
                }
                "TapDisabledUserInput" => {
                    let was_chord = matches!(latch.held(), HeldTrigger::Chord { .. });
                    assert_eq!(
                        latch.on_tap_disabled_user_input(),
                        LatchAction::NotifyTapDisabled {
                            fire_release: was_chord,
                            release_gen: None,
                        }
                    );
                }
                "OpenSettings" => {
                    live_window_id = next_window_id;
                    next_window_id += 1;
                    let is_caps = matches!(latch.binding(), Binding::CapsLockToggle);
                    popup_state = popup_state.on_hotkey_selected(is_caps, TriggerMode::Tap);
                }
                "BeginRecording" => {
                    recorder_phase = "Recording";
                }
                "CaptureShortcutCapsLock" => {
                    recorder_phase = "PostCaptureSuppress";
                    let visible_popup = if matches!(
                        popup_state,
                        ModePopupState::LockedForCapsLock { .. }
                    ) {
                        TriggerMode::Hold
                    } else {
                        TriggerMode::Tap
                    };
                    popup_state = popup_state.on_hotkey_selected(true, visible_popup);
                }
                "CaptureShortcutNonCaps" => {
                    recorder_phase = "PostCaptureSuppress";
                    let visible_popup = if matches!(
                        popup_state,
                        ModePopupState::LockedForCapsLock { .. }
                    ) {
                        TriggerMode::Hold
                    } else {
                        TriggerMode::Tap
                    };
                    popup_state = popup_state.on_hotkey_selected(false, visible_popup);
                }
                "ExpireSuppression" => {
                    recorder_phase = "Idle";
                }
                "CloseSettings" => {
                    closing_ids.push(live_window_id);
                    closing_ids.sort_unstable();
                    live_window_id = 0;
                    if recorder_phase == "Recording" {
                        recorder_phase = "Idle";
                    }
                    popup_state = ModePopupState::Editable(TriggerMode::Tap);
                }
                "RunDeferredDrop" => {
                    let idx = rng.range(closing_ids.len());
                    let id = closing_ids.remove(idx);
                    assert_ne!(id, live_window_id);
                    params = Some(json!([id]));
                }
                _ => unreachable!(),
            }

            let mut entry = json!({
                "action": picked,
                "state": snapshot(
                    &latch,
                    recorder_phase,
                    live_window_id,
                    &closing_ids,
                    next_window_id,
                    popup_state,
                )
            });
            if let Some(p) = params {
                entry["params"] = p;
            }
            trace.push(entry);
        }

        let output = run_everystate_conform(
            "docs/tla/HotkeySettingsLifecycle.tla",
            "docs/tla/HotkeySettingsLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} hotkey/settings trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn all_tla_specs_pass_everystate_and_broken_mutation_fails() {
    if !require_everystate_available() {
        eprintln!("skipping everystate model check: `everystate` binary not on PATH");
        return;
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("everystate")
        .current_dir(manifest_dir)
        .args(["test", "--format", "human", "docs/tla/"])
        .output()
        .expect("run everystate test docs/tla/");
    assert!(
        out.status.success(),
        "everystate test docs/tla/ failed (code={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Negative check ("see it fail"): remove the Dekker parkedCount broadcast
    // from RnntThreadPool and confirm everystate catches the lost-wakeup deadlock.
    let spec_src = std::fs::read_to_string(manifest_dir.join("docs/tla/RnntThreadPool.tla"))
        .expect("read RnntThreadPool.tla");
    let cfg_src = std::fs::read_to_string(manifest_dir.join("docs/tla/RnntThreadPool.cfg"))
        .expect("read RnntThreadPool.cfg");
    let broken_spec = spec_src.replace(
        "IF parkedCount > 0",
        "IF FALSE",
    );
    assert_ne!(broken_spec, spec_src, "mutation must change spec");
    let dir = tempfile::tempdir().expect("tempdir");
    let broken_tla = dir.path().join("RnntThreadPool.tla");
    let broken_cfg = dir.path().join("RnntThreadPool.cfg");
    std::fs::write(&broken_tla, broken_spec).expect("write broken spec");
    std::fs::write(&broken_cfg, cfg_src).expect("write broken cfg");
    let broken_out = Command::new("everystate")
        .args([
            broken_tla.to_str().unwrap(),
            "-config",
            broken_cfg.to_str().unwrap(),
        ])
        .output()
        .expect("run everystate on broken RnntThreadPool");
    assert!(
        !broken_out.status.success(),
        "broken RnntThreadPool without wakeup broadcast MUST fail everystate; stdout={}",
        String::from_utf8_lossy(&broken_out.stdout)
    );
}

#[test]
fn streamer_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    let phase_str = |p: StreamerPhase| match p {
        StreamerPhase::AwaitingSpeech => "AwaitingSpeech",
        StreamerPhase::Speaking => "Speaking",
        StreamerPhase::SpeculativeReady => "SpeculativeReady",
        StreamerPhase::DoneSpeech => "DoneSpeech",
        StreamerPhase::DoneCancelled => "DoneCancelled",
        StreamerPhase::DoneSecure => "DoneSecure",
        StreamerPhase::DoneNoSpeech => "DoneNoSpeech",
    };
    let dec_str = |d: &DecoderStatus| match d {
        DecoderStatus::Active => "Active",
        DecoderStatus::AbandonedOnSeam => "AbandonedOnSeam",
        DecoderStatus::Cancelled => "Cancelled",
        DecoderStatus::Errored(_) => "Errored",
    };
    let slot_str = |s: TargetSlotPhase| match s {
        TargetSlotPhase::Unstarted => "Unstarted",
        TargetSlotPhase::Capturing => "Capturing",
        TargetSlotPhase::Ready => "Ready",
    };

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0xd6e8_feb8_6659_fd93));
        let mut model = StreamerPipelineModel::new();

        let snapshot = |m: &StreamerPipelineModel| {
            json!({
                "phase": phase_str(m.phase),
                "sawSpeech": m.saw_speech,
                "hasEarly": m.has_early,
                "candidateDegraded": m.candidate_degraded,
                "decoderStatus": dec_str(&m.decoder_status),
                "targetSlot": slot_str(m.target_slot),
                "committedStaleEarly": m.committed_stale_early,
                "decodedAfterAbandon": m.decoded_after_abandon
            })
        };

        let mut trace = vec![json!({ "state": snapshot(&model) })];

        for _ in 0..24 {
            let mut choices: Vec<&'static str> = Vec::new();
            let active = matches!(
                model.phase,
                StreamerPhase::AwaitingSpeech
                    | StreamerPhase::Speaking
                    | StreamerPhase::SpeculativeReady
            );
            if !active {
                break;
            }
            choices.push("ConfirmSpeech");
            if model.phase == StreamerPhase::Speaking
                && model.saw_speech
                && !model.candidate_degraded
            {
                choices.push("SpeculativeDecodeOk");
            }
            if model.phase == StreamerPhase::SpeculativeReady {
                choices.push("PositiveFrameInvalidates");
            }
            if !model.candidate_degraded {
                choices.push("DegradeCandidateVad");
            }
            if model.decoder_status == DecoderStatus::Active {
                choices.push("HoldSeamDisputed");
                choices.push("HoldWindowErr");
            }
            if model.phase == StreamerPhase::AwaitingSpeech && !model.saw_speech {
                choices.push("NoSpeechTimeout");
            }
            if matches!(
                model.phase,
                StreamerPhase::Speaking | StreamerPhase::SpeculativeReady
            ) && model.saw_speech
            {
                choices.push("CommitVadEndpoint");
            }
            choices.push("SignalCancel");
            choices.push("SecureInterrupt");
            choices.push("TriggerFinalize");

            let action = choices[rng.range(choices.len())];
            match action {
                "ConfirmSpeech" => model.confirm_speech(),
                "SpeculativeDecodeOk" => model.speculative_decode_ok(),
                "PositiveFrameInvalidates" => model.positive_frame_invalidates(),
                "DegradeCandidateVad" => model.degrade_candidate_vad(),
                "HoldSeamDisputed" => model.hold_seam_disputed(),
                "HoldWindowErr" => model.hold_window_err(),
                "NoSpeechTimeout" => model.no_speech_timeout(),
                "CommitVadEndpoint" => model.commit_vad_endpoint(),
                "SignalCancel" => model.signal_cancel(),
                "SecureInterrupt" => model.secure_interrupt(),
                "TriggerFinalize" => model.trigger_finalize(),
                _ => unreachable!(),
            }
            trace.push(json!({
                "action": action,
                "state": snapshot(&model)
            }));
        }

        let output = run_everystate_conform(
            "docs/tla/StreamerLifecycle.tla",
            "docs/tla/StreamerLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} streamer trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn audio_cutoff_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0xa076_1d64_78bd_642f));
        let handle = CaptureCutoffHandle::new();
        let mut accepted: usize = 0;
        let mut buffer_len: usize = 0;
        let mut tap_len: usize = 0;
        let mut cb_in_lock = false;
        let mut cb_pending: usize = 0;
        let mut stream_stopped = false;
        let mut flushed = false;

        let snapshot = |handle: &CaptureCutoffHandle,
                        accepted: usize,
                        buffer_len: usize,
                        tap_len: usize,
                        cb_in_lock: bool,
                        cb_pending: usize,
                        stream_stopped: bool,
                        flushed: bool| {
            let cutoff_val: i64 = handle.cutoff().map_or(-1, |c| c as i64);
            json!({
                "frozen": handle.is_frozen(),
                "accepted": accepted,
                "cutoff": cutoff_val,
                "bufferLen": buffer_len,
                "tapLen": tap_len,
                "cbInLock": cb_in_lock,
                "cbPendingChunk": cb_pending,
                "streamStopped": stream_stopped,
                "flushed": flushed
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(
                &handle,
                accepted,
                buffer_len,
                tap_len,
                cb_in_lock,
                cb_pending,
                stream_stopped,
                flushed,
            )
        })];

        for _ in 0..20 {
            if stream_stopped {
                break;
            }
            let mut choices: Vec<&'static str> = Vec::new();
            if !cb_in_lock && accepted < 4 {
                choices.push("CallbackTryAccept");
            }
            if cb_in_lock {
                choices.push("CallbackCommitChunk");
            }
            choices.push("FreezeNow");
            if !cb_in_lock {
                choices.push("StopCapture");
            }
            let action = choices[rng.range(choices.len())];
            match action {
                "CallbackTryAccept" => {
                    if handle.try_accept(1) {
                        accepted += 1;
                        cb_in_lock = true;
                        cb_pending = 1;
                    }
                }
                "CallbackCommitChunk" => {
                    buffer_len += cb_pending;
                    tap_len += cb_pending;
                    cb_in_lock = false;
                    cb_pending = 0;
                }
                "FreezeNow" => {
                    let limit = handle.freeze_now();
                    assert_eq!(limit, accepted);
                }
                "StopCapture" => {
                    stream_stopped = true;
                    if let Some(limit) = handle.cutoff() {
                        buffer_len = buffer_len.min(limit);
                        flushed = false;
                    } else {
                        flushed = true;
                    }
                }
                _ => unreachable!(),
            }
            trace.push(json!({
                "action": action,
                "state": snapshot(
                    &handle,
                    accepted,
                    buffer_len,
                    tap_len,
                    cb_in_lock,
                    cb_pending,
                    stream_stopped,
                    flushed,
                )
            }));
        }

        let output = run_everystate_conform(
            "docs/tla/AudioCaptureCutoff.tla",
            "docs/tla/AudioCaptureCutoff.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} audio cutoff trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn worker_ipc_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    let phase_str = |p: WorkerPhase| match p {
        WorkerPhase::AwaitingReady => "AwaitingReady",
        WorkerPhase::Ready => "Ready",
        WorkerPhase::ShuttingDown => "ShuttingDown",
        WorkerPhase::Terminated => "Terminated",
    };

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let mut model = WorkerLifecycleModel::spawn();
        let mut respawns: u64 = 0;

        let snapshot = |m: &WorkerLifecycleModel, respawns: u64| {
            json!({
                "phase": phase_str(m.phase),
                "childAlive": m.child_alive,
                "pipesOpen": m.pipes_open,
                "reaped": m.reaped,
                "desynced": m.desynced,
                "respawns": respawns,
                "ioWhileDeadBug": false
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(&model, respawns)
        })];

        for _ in 0..24 {
            let mut choices: Vec<&'static str> = Vec::new();
            match model.phase {
                WorkerPhase::AwaitingReady => {
                    choices.push("ReadyOk");
                    choices.push("ReadyErr");
                    choices.push("RequestShutdown");
                    choices.push("DropReap");
                }
                WorkerPhase::Ready => {
                    choices.push("VocabOk");
                    choices.push("DecodeOk");
                    choices.push("TransactionProtocolErr");
                    choices.push("TransactionTimeoutOrIoErr");
                    choices.push("RequestShutdown");
                    choices.push("DropReap");
                }
                WorkerPhase::ShuttingDown => {
                    choices.push("DropReap");
                }
                WorkerPhase::Terminated => {
                    if respawns < 2 {
                        choices.push("Respawn");
                    }
                }
            }
            if choices.is_empty() {
                break;
            }
            let action = choices[rng.range(choices.len())];
            match action {
                "ReadyOk" => assert!(model.ready_ok()),
                "ReadyErr" => assert!(model.transaction_failed(false)),
                "VocabOk" | "DecodeOk" => {}
                "TransactionProtocolErr" => assert!(model.transaction_failed(true)),
                "TransactionTimeoutOrIoErr" => assert!(model.transaction_failed(false)),
                "RequestShutdown" => assert!(model.request_shutdown()),
                "DropReap" => model.drop_reap(),
                "Respawn" => {
                    model = WorkerLifecycleModel::spawn();
                    respawns += 1;
                }
                _ => unreachable!(),
            }
            trace.push(json!({
                "action": action,
                "state": snapshot(&model, respawns)
            }));
        }

        let output = run_everystate_conform(
            "docs/tla/WorkerIpcLifecycle.tla",
            "docs/tla/WorkerIpcLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} worker IPC trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn recognizer_randomized_traces_conform_to_tla_spec() {
    if !require_everystate_available() {
        eprintln!("skipping everystate conform check: `everystate` binary not on PATH");
        return;
    }

    let phase_str = |p: RecognizerPhaseName| match p {
        RecognizerPhaseName::Booting => "Booting",
        RecognizerPhaseName::BootFailed => "BootFailed",
        RecognizerPhaseName::Ready => "Ready",
        RecognizerPhaseName::Reloading => "Reloading",
    };

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x94d0_49bb_1331_11eb));
        let fsm: RecognizerFsm<u64, u64> = RecognizerFsm::new();
        let mut disk_rev: u64 = 1;
        let mut attempt_rev: u64 = 0;
        let mut attempt_gen: u64 = 0;
        let mut reload_deferred = false;
        let mut next_asr: u64 = 1;

        let snapshot = |fsm: &RecognizerFsm<u64, u64>,
                        disk_rev: u64,
                        attempt_rev: u64,
                        attempt_gen: u64,
                        reload_deferred: bool| {
            let loaded_rev = fsm.snapshot().map_or(0, |l| l.inputs);
            let (failed_rev, failed_gen) = fsm.failed_attempt().unwrap_or((0, 0));
            json!({
                "phase": phase_str(fsm.phase()),
                "loadedRev": loaded_rev,
                "diskRev": disk_rev,
                "saveGen": fsm.save_generation(),
                "attemptRev": attempt_rev,
                "attemptGen": attempt_gen,
                "failedRev": failed_rev,
                "failedGen": failed_gen,
                "reloadDeferred": reload_deferred,
                "spuriousDeferBug": false
            })
        };

        let mut trace = vec![json!({
            "state": snapshot(&fsm, disk_rev, attempt_rev, attempt_gen, reload_deferred)
        })];

        for _ in 0..30 {
            let mut choices: Vec<&'static str> = Vec::new();
            match fsm.phase() {
                RecognizerPhaseName::Booting => {
                    choices.push("BootOk");
                    choices.push("BootFailed");
                }
                RecognizerPhaseName::BootFailed => {}
                RecognizerPhaseName::Ready => {
                    if matches!(fsm.check_reload(&disk_rev), ReloadCheck::Needed { .. }) {
                        choices.push("BeginReload");
                    }
                    if reload_deferred {
                        choices.push("ClearDeferredAtIdle");
                    }
                }
                RecognizerPhaseName::Reloading => {
                    choices.push("CheckWhileReloading");
                    choices.push("FinishReloadOk");
                    choices.push("FinishReloadErr");
                    choices.push("AbortReloadPanic");
                }
            }
            if disk_rev < 2 {
                choices.push("EditDiskRev");
            }
            if fsm.save_generation() < 2 {
                choices.push("NoteSettingsSaved");
            }
            if choices.is_empty() {
                break;
            }

            let action = choices[rng.range(choices.len())];
            match action {
                "BootOk" => {
                    let asr = next_asr;
                    next_asr += 1;
                    let prev = fsm.finish_boot_ok(
                        LoadedRecognizer {
                            asr,
                            inputs: disk_rev,
                            buckets: Some(vec![8]),
                            terms: vec![format!("rev-{disk_rev}")],
                        },
                        None,
                    );
                    assert!(prev.is_none());
                }
                "BootFailed" => {
                    fsm.finish_boot_failed();
                }
                "EditDiskRev" => {
                    disk_rev += 1;
                }
                "NoteSettingsSaved" => {
                    let _ = fsm.note_settings_saved();
                }
                "BeginReload" => {
                    let ReloadCheck::Needed { current_gen, .. } = fsm.check_reload(&disk_rev)
                    else {
                        unreachable!();
                    };
                    assert!(fsm.begin_reload(disk_rev, current_gen));
                    attempt_rev = disk_rev;
                    attempt_gen = current_gen;
                    reload_deferred = false;
                }
                "CheckWhileReloading" => match fsm.check_reload(&disk_rev) {
                    ReloadCheck::AlreadyReloadingCurrent => {
                        assert!(attempt_rev == disk_rev && attempt_gen == fsm.save_generation());
                    }
                    ReloadCheck::SupersededWhileReloading => {
                        assert!(attempt_rev != disk_rev || attempt_gen != fsm.save_generation());
                        reload_deferred = true;
                    }
                    other => panic!("unexpected ReloadCheck while Reloading: {other:?}"),
                },
                "FinishReloadOk" => {
                    let asr = next_asr;
                    next_asr += 1;
                    let prev = fsm.finish_reload_ok(LoadedRecognizer {
                        asr,
                        inputs: attempt_rev,
                        buckets: Some(vec![8]),
                        terms: vec![format!("rev-{attempt_rev}")],
                    });
                    assert!(prev.is_some());
                    attempt_rev = 0;
                    attempt_gen = 0;
                }
                "FinishReloadErr" => {
                    fsm.finish_reload_err();
                    attempt_rev = 0;
                    attempt_gen = 0;
                }
                "AbortReloadPanic" => {
                    fsm.abort_reload_panic();
                    attempt_rev = 0;
                    attempt_gen = 0;
                }
                "ClearDeferredAtIdle" => {
                    reload_deferred = false;
                }
                _ => unreachable!(),
            }

            trace.push(json!({
                "action": action,
                "state": snapshot(&fsm, disk_rev, attempt_rev, attempt_gen, reload_deferred)
            }));
        }

        let output = run_everystate_conform(
            "docs/tla/RecognizerLifecycle.tla",
            "docs/tla/RecognizerLifecycle.cfg",
            &trace,
        );
        assert!(
            output.status.success(),
            "seed {seed} recognizer trace failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
