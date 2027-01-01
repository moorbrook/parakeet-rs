use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{
    mpsc::{channel, Receiver},
    Arc, Mutex,
};
use std::time::Duration;

use hegel::generators as gs;
use hegel::{Database, Hegel, Settings, TestCase};
use serde_json::json;

use crate::asr::{Asr, AsrBackend, AsrBackendMetadata, Decoded};
use crate::audio::{
    drain_stopped_sinks, forward_samples, forward_samples_with_mid_hook, CaptureCutoffHandle,
    CaptureSinks, Recording,
};
use crate::coreml_worker::{WorkerPhase, WorkerProcess};
use crate::dictation_fsm::{
    ActiveSessionMode, DictationFsm, DictationState, HoldPressOutcome, HoldReleaseOutcome,
    InstallOutcome, ListeningVeto, PressOutcome, SessionFinishVerdict, TapPressOutcome,
    TerminateKind,
};
use crate::hotkey::{Binding, HeldTrigger, HotkeyLatchFsm, LatchAction, PressTrigger, TapHealth};
use crate::performance::{PhaseTimer, PhaseTimerMode};
use crate::permissions::{
    primary_action_for, run_permission_event, DashboardScope, Permission, PermissionAction,
    PermissionEffect, PermissionEvent, PermissionMachine, PermissionState, PermissionStatus,
    PlatformPermissions,
};
use crate::recognizer_fsm::{
    LoadedRecognizer, RecognizerFsm, RecognizerPhaseName, ReloadCheck,
};
use crate::settings::TriggerMode;
use crate::settings_ui::{ModePopupState, RecorderSuppressor};
use crate::streamer::{
    finish_manual_generic, run_vad_core, CaptureStop, DecoderStatus, EndpointStrategy,
    EndpointTargetSlot, HoldWindowing, Outcome, Session, Signal, TestSessionSignal, VadFeed,
    WindowDecoder,
};
use crate::windows::{CutReason, HoldWindowConfig, SeamCut, TokenSpan, WindowPlanner};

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
        // Observe the actual Cancel/Finalize signal delivered to the retired
        // session (via explicit cancel/finalize or `Session::drop` when
        // `finish_session_checked` drops the displaced handle outside lock).
        let _ = Self::drain_signal(&mut rec);
        if !rec.cancelled_or_finalized {
            let sig = Self::expect_signal(&mut rec);
            assert!(
                sig.is_some(),
                "retired session {} must observe a real Cancel or Finalize signal upon finish",
                rec.id
            );
        }
        self.retired_sessions.push(rec);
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
        let displaced = self.active_session.take();
        self.fsm.recover(next);
        assert_eq!(self.fsm.state(), next);
        assert!(!self.fsm.has_live_session());
        if let Some(mut rec) = displaced {
            let _ = Self::drain_signal(&mut rec);
            if !rec.cancelled_or_finalized {
                let sig = Self::expect_signal(&mut rec);
                assert!(
                    matches!(sig, Some(TestSessionSignal::Cancel)),
                    "recover() must drop and Cancel live session {}, got {}",
                    rec.id,
                    Self::signal_name(sig)
                );
            }
            self.retired_sessions.push(rec);
        }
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
    let reset_pos = trace.find("tccutil_reset").unwrap_or_else(|| {
        panic!("expected shrunk counterexample trace containing tccutil_reset; got:\n{trace}")
    });
    assert!(
        trace[reset_pos..].contains("click_grant"),
        "expected shrunk counterexample trace with tccutil_reset strictly followed by click_grant; got:\n{trace}"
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

fn assert_everystate_available() {
    let ok = Command::new("everystate")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    assert!(
        ok,
        "`everystate` binary must be installed on PATH; verification gates must not silently skip"
    );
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

fn assert_conforms(spec: &str, cfg: &str, label: &str, trace: &[serde_json::Value]) {
    let output = run_everystate_conform(spec, cfg, trace);
    assert!(
        output.status.success(),
        "{label} failed everystate conform (code={:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_rejected_conform(spec: &str, cfg: &str, label: &str, trace: &[serde_json::Value]) {
    let output = run_everystate_conform(spec, cfg, trace);
    let code = output.status.code();
    assert!(
        matches!(code, Some(20 | 12 | 13)),
        "{label} must fail everystate conform with rejection/invariant exit code (20/12/13), got code={code:?}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn dictation_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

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
    let snapshot = |fsm: &DictationFsm, active_slot: usize| {
        json!({
            "fsmState": fsm_str(fsm.state()),
            "activeMode": mode_str(fsm.active_mode()),
            "activeGen": fsm.current_pipeline_gen().unwrap_or(0),
            "sessionSlot": active_slot,
            "pendingTerm": term_str(fsm.pending_terminate()),
            "veto": veto_str(fsm.listening_veto()),
            "reloadDeferred": fsm.reload_deferred()
        })
    };

    // Deterministic cross-machine traces covering CapsLock, generation-fenced
    // Shutdown + stale completion/abort, startup Hold release, and DeferReloadIfBusy.
    {
        // 1. CapsLock full lifecycle: start -> install -> CapsLock finish -> speech -> rewrite -> idle.
        let fsm = DictationFsm::new();
        let mut trace = vec![json!({ "state": snapshot(&fsm, 0) })];
        fsm.set_state(DictationState::Idle);
        trace.push(json!({ "action": "ModelReady", "state": snapshot(&fsm, 0) }));
        let PressOutcome::ClaimedListening { session_gen, .. } =
            fsm.on_press_for_mode(ActiveSessionMode::CapsLock)
        else {
            panic!("expected CapsLock claim");
        };
        assert_eq!(session_gen, 1);
        trace.push(json!({
            "action": "PressCapsLockStart",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        let (session, rx) = Session::test_stub();
        assert_eq!(
            fsm.install_session_for(Some(1), session),
            InstallOutcome::Installed(None)
        );
        trace.push(json!({
            "action": "StarterInstall",
            "params": [1],
            "state": snapshot(&fsm, 1)
        }));
        assert!(matches!(
            fsm.finalize_capslock_for(1),
            HoldReleaseOutcome::Finalised
        ));
        assert!(matches!(
            rx.recv_timeout(Duration::from_millis(200)),
            Ok(TestSessionSignal::Finalize)
        ));
        trace.push(json!({
            "action": "PressCapsLockFinish",
            "state": snapshot(&fsm, 1)
        }));
        let (verdict, next_state, _) = fsm
            .finish_session_checked_for(1, DictationState::Transcribing, DictationState::Idle)
            .expect("active gen 1 must finish");
        assert_eq!(verdict, SessionFinishVerdict::Accepted);
        assert_eq!(next_state, DictationState::Transcribing);
        trace.push(json!({
            "action": "WatcherFinishSpeech",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        assert!(fsm.defer_model_reload_if_busy());
        trace.push(json!({
            "action": "DeferReloadIfBusy",
            "state": snapshot(&fsm, 0)
        }));
        assert!(fsm.enter_rewriting_for(1).is_some());
        trace.push(json!({
            "action": "EnterRewriting",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        assert!(fsm.complete_session_for(1, DictationState::Idle).is_some());
        trace.push(json!({
            "action": "FinishPostCapture",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        // DeferReloadIfBusy at Idle MUST NOT claim Idle -> ModelLoading.
        assert!(!fsm.defer_model_reload_if_busy());
        assert_eq!(fsm.state(), DictationState::Idle);
        trace.push(json!({
            "action": "DeferReloadIfBusy",
            "state": snapshot(&fsm, 0)
        }));
        assert_conforms(
            "docs/tla/DictationLifecycle.tla",
            "docs/tla/DictationLifecycle.cfg",
            "deterministic CapsLock + DeferReloadIfBusy trace",
            &trace,
        );
    }

    {
        // 2. Shutdown while Listening -> stale WatcherFinishSpeech(1) ignored -> new session 2 -> stale abort(1) ignored.
        let fsm = DictationFsm::new();
        let mut trace = vec![json!({ "state": snapshot(&fsm, 0) })];
        fsm.set_state(DictationState::Idle);
        trace.push(json!({ "action": "ModelReady", "state": snapshot(&fsm, 0) }));
        assert!(matches!(
            fsm.on_press_for_mode(ActiveSessionMode::Hold),
            PressOutcome::ClaimedListening { session_gen: 1, .. }
        ));
        trace.push(json!({
            "action": "PressHoldStart",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        let (session1, _rx1) = Session::test_stub();
        assert_eq!(
            fsm.install_session_for(Some(1), session1),
            InstallOutcome::Installed(None)
        );
        trace.push(json!({
            "action": "StarterInstall",
            "params": [1],
            "state": snapshot(&fsm, 1)
        }));
        let (displaced, _) = fsm.take_for_shutdown_with_seq(DictationState::Idle);
        displaced.expect("live session").cancel_detached();
        trace.push(json!({ "action": "Shutdown", "state": snapshot(&fsm, 0) }));
        // Stale watcher from session 1 tries to finish -> fenced out by generation!
        assert!(fsm
            .finish_session_checked_for(1, DictationState::Transcribing, DictationState::Idle)
            .is_none());
        trace.push(json!({
            "action": "WatcherFinishSpeech",
            "params": [1],
            "state": snapshot(&fsm, 0)
        }));
        // New session 2 claims Listening cleanly, then startup Hold release drains on install.
        assert!(matches!(
            fsm.on_press_for_mode(ActiveSessionMode::Hold),
            PressOutcome::ClaimedListening { session_gen: 2, .. }
        ));
        trace.push(json!({
            "action": "PressHoldStart",
            "params": [2],
            "state": snapshot(&fsm, 0)
        }));
        assert!(matches!(
            fsm.on_release_active_hold_for(Some(2)),
            HoldReleaseOutcome::QueuedFinalize
        ));
        trace.push(json!({
            "action": "ReleaseActiveHold",
            "state": snapshot(&fsm, 0)
        }));
        let (session2, rx2) = Session::test_stub();
        assert_eq!(
            fsm.install_session_for(Some(2), session2),
            InstallOutcome::Installed(Some(TerminateKind::Finalize))
        );
        assert!(matches!(
            rx2.recv_timeout(Duration::from_millis(200)),
            Ok(TestSessionSignal::Finalize)
        ));
        trace.push(json!({
            "action": "StarterInstall",
            "params": [2],
            "state": snapshot(&fsm, 2)
        }));
        assert_conforms(
            "docs/tla/DictationLifecycle.tla",
            "docs/tla/DictationLifecycle.cfg",
            "deterministic Shutdown + generation fencing + startup release trace",
            &trace,
        );
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let fsm = DictationFsm::new();
        let mut starter_running = [false; 3];
        let mut watcher_running = [false; 3];
        let mut used = [false; 3];
        let mut active_slot: usize = 0;
        let mut pending_sessions: [Option<(Session, Receiver<TestSessionSignal>)>; 3] =
            [None, None, None];
        let mut live_receivers: [Option<Receiver<TestSessionSignal>>; 3] = [None, None, None];

        let mut trace = vec![json!({
            "state": snapshot(&fsm, active_slot)
        })];

        for _step in 0..36 {
            let mut choices: Vec<&'static str> = Vec::new();
            match fsm.state() {
                DictationState::ModelLoading => {
                    choices.push("ModelReady");
                    choices.push("ClaimReloadOrDefer");
                    choices.push("DeferReloadIfBusy");
                }
                DictationState::Idle => {
                    if !used[1] || !used[2] {
                        choices.push("PressTapStart");
                        choices.push("PressHoldStart");
                        choices.push("PressCapsLockStart");
                    }
                    choices.push("ClaimReloadOrDefer");
                    choices.push("DeferReloadIfBusy");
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
                    if fsm.active_mode() == Some(ActiveSessionMode::CapsLock)
                        && fsm.listening_veto() == ListeningVeto::None
                    {
                        choices.push("PressCapsLockFinish");
                    }
                    if fsm.listening_veto() == ListeningVeto::None {
                        choices.push("MenuStopFinalize");
                    }
                    choices.push("SecureInterruptListening");
                    choices.push("Shutdown");
                    choices.push("ClaimReloadOrDefer");
                    choices.push("DeferReloadIfBusy");
                }
                DictationState::Transcribing => {
                    choices.push("EnterRewriting");
                    choices.push("FinishPostCapture");
                    choices.push("Shutdown");
                    choices.push("ClaimReloadOrDefer");
                    choices.push("DeferReloadIfBusy");
                }
                DictationState::Rewriting => {
                    choices.push("FinishPostCapture");
                    choices.push("Shutdown");
                    choices.push("ClaimReloadOrDefer");
                    choices.push("DeferReloadIfBusy");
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
                "PressTapStart" | "PressHoldStart" | "PressCapsLockStart" => {
                    let mode = match action {
                        "PressTapStart" => ActiveSessionMode::Tap,
                        "PressHoldStart" => ActiveSessionMode::Hold,
                        _ => ActiveSessionMode::CapsLock,
                    };
                    let PressOutcome::ClaimedListening { session_gen, .. } =
                        fsm.on_press_for_mode(mode)
                    else {
                        panic!("expected ClaimedListening from Idle");
                    };
                    let k = session_gen as usize;
                    assert!((1..=2).contains(&k) && !used[k]);
                    used[k] = true;
                    starter_running[k] = true;
                    pending_sessions[k] = Some(Session::test_stub());
                    trace.push(json!({
                        "action": action,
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
                "PressCapsLockFinish" => {
                    let g = fsm.current_pipeline_gen().expect("Listening has active gen");
                    let _ = fsm.finalize_capslock_for(g);
                    trace.push(json!({
                        "action": "PressCapsLockFinish",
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
                    let k = if starter_running[1] { 1 } else { 2 };
                    let (session, rx) = pending_sessions[k].take().unwrap();
                    starter_running[k] = false;
                    if let InstallOutcome::Installed(_) = fsm.install_session_for(Some(k as u64), session) {
                        active_slot = k;
                        watcher_running[k] = true;
                        live_receivers[k] = Some(rx);
                    }
                    trace.push(json!({
                        "action": "StarterInstall",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "StarterAbortOrPanic" => {
                    let k = if starter_running[1] { 1 } else { 2 };
                    let _ = pending_sessions[k].take();
                    starter_running[k] = false;
                    if fsm.abort_starter_for(k as u64, DictationState::Idle).is_some() {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "StarterAbortOrPanic",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherFinishSpeech" => {
                    let k = if watcher_running[1] { 1 } else { 2 };
                    let _ = live_receivers[k].take();
                    watcher_running[k] = false;
                    if fsm
                        .finish_session_checked_for(
                            k as u64,
                            DictationState::Transcribing,
                            DictationState::Idle,
                        )
                        .is_some()
                        && active_slot == k
                    {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "WatcherFinishSpeech",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherFinishNoSpeech" => {
                    let k = if watcher_running[1] { 1 } else { 2 };
                    let _ = live_receivers[k].take();
                    watcher_running[k] = false;
                    if fsm
                        .finish_session_checked_for(
                            k as u64,
                            DictationState::Idle,
                            DictationState::Idle,
                        )
                        .is_some()
                        && active_slot == k
                    {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "WatcherFinishNoSpeech",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "WatcherPanic" => {
                    let k = if watcher_running[1] { 1 } else { 2 };
                    let _ = live_receivers[k].take();
                    watcher_running[k] = false;
                    // Call production generation-fenced recovery directly (no test-side guard!).
                    if fsm
                        .recover_for_with_seq(k as u64, DictationState::Idle)
                        .is_some()
                        && active_slot == k
                    {
                        active_slot = 0;
                    }
                    trace.push(json!({
                        "action": "WatcherPanic",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "EnterRewriting" => {
                    let k = fsm.current_pipeline_gen().expect("Transcribing has gen") as usize;
                    assert!(fsm.enter_rewriting_for(k as u64).is_some());
                    trace.push(json!({
                        "action": "EnterRewriting",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "FinishPostCapture" => {
                    let k = fsm.current_pipeline_gen().expect("PostCapture has gen") as usize;
                    assert!(fsm.complete_session_for(k as u64, DictationState::Idle).is_some());
                    trace.push(json!({
                        "action": "FinishPostCapture",
                        "params": [k],
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "Shutdown" => {
                    let (displaced, _) = fsm.take_for_shutdown_with_seq(DictationState::Idle);
                    if let Some(s) = displaced {
                        s.cancel_detached();
                    }
                    active_slot = 0;
                    trace.push(json!({
                        "action": "Shutdown",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "ClaimReloadOrDefer" => {
                    let _ = fsm.claim_model_reload_or_defer_with_seq();
                    trace.push(json!({
                        "action": "ClaimReloadOrDefer",
                        "state": snapshot(&fsm, active_slot)
                    }));
                }
                "DeferReloadIfBusy" => {
                    let _ = fsm.defer_model_reload_if_busy();
                    trace.push(json!({
                        "action": "DeferReloadIfBusy",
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

        assert_conforms(
            "docs/tla/DictationLifecycle.tla",
            "docs/tla/DictationLifecycle.cfg",
            &format!("seed {seed} dictation trace"),
            &trace,
        );
    }
}

#[test]
fn permission_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    let snapshot = |installed: bool,
                    machine: &PermissionMachine,
                    platform: &FakePlatformPermissions,
                    pending_rechecks: &[u64],
                    just_reset: bool| {
        let g1 = platform
            .tcc_by_identity
            .get(&1)
            .is_some_and(|s| s.input_monitoring.is_granted());
        let g2 = platform
            .tcc_by_identity
            .get(&2)
            .is_some_and(|s| s.input_monitoring.is_granted());
        let s1 = platform
            .suppressed_input_prompt_by_identity
            .get(&1)
            .copied()
            .unwrap_or(false);
        let s2 = platform
            .suppressed_input_prompt_by_identity
            .get(&2)
            .copied()
            .unwrap_or(false);
        json!({
            "installed": installed,
            "activeId": platform.current_identity,
            "tccGranted": { "1": g1, "2": g2 },
            "tccSuppressed": { "1": s1, "2": s2 },
            "dialogVisible": machine.dialog_visible(),
            "refreshWhenActive": machine.refresh_when_active(),
            "appActive": platform.app_active,
            "promptLive": platform.consent_prompt_showing.is_some(),
            "recheckGen": machine.input_request_generation(),
            "pendingRechecks": pending_rechecks,
            "activationObserved": machine.input_request_activation_observed(),
            "refreshCompleted": machine.input_request_refresh_completed(),
            "justReset": just_reset,
            "openSettingsWhilePrompt": platform.settings_opened_while_prompt_showing
        })
    };

    // Deterministic trace for Finding W: delayed recheck after activation refresh
    // + dismiss MUST NOT reopen the dismissed dashboard.
    {
        let mut machine = PermissionMachine::new();
        let mut platform = FakePlatformPermissions::new();
        let mut pending = Vec::new();
        let mut trace = vec![json!({ "state": snapshot(false, &machine, &platform, &pending, false) })];

        let st = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::Install { state: st, preview_scope: None });
        trace.push(json!({ "action": "Install", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        for ef in run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: s.input_monitoring,
            scope: DashboardScope::All,
        }) {
            if let PermissionEffect::ScheduleInputRecheck { generation, .. } = ef {
                pending.push(generation);
            }
        }
        trace.push(json!({ "action": "ClickGrantPromptAppears", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.consent_prompt_showing = None;
        platform.set_permission_status(Permission::InputMonitoring, PermissionStatus::Granted);
        platform.suppressed_input_prompt_by_identity.insert(1, false);
        trace.push(json!({ "action": "PromptRespondGrant", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.app_active = true;
        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::AppDidBecomeActive { state: s });
        assert!(machine.dialog_visible() && machine.input_request_refresh_completed());
        trace.push(json!({ "action": "AppReactivate", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        assert!(!machine.dialog_visible());
        trace.push(json!({ "action": "DismissDashboard", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let gen = pending.remove(0);
        let effects = run_permission_event(&mut machine, &mut platform, PermissionEvent::InputMonitoringRecheckFired {
            permission: Permission::InputMonitoring,
            scope: DashboardScope::All,
            generation: gen,
            granted: true,
            app_active: true,
        });
        assert!(effects.is_empty() && !machine.dialog_visible());
        trace.push(json!({ "action": "RecheckFireCurrent", "state": snapshot(true, &machine, &platform, &pending, false) }));

        assert_conforms(
            "docs/tla/PermissionLifecycle.tla",
            "docs/tla/PermissionLifecycle.cfg",
            "deterministic Finding W consumed-refresh trace",
            &trace,
        );
    }

    // Deterministic trace for Finding W residual: activation while STILL NotGranted
    // presents the ungranted dashboard WITHOUT marking refreshCompleted, so a
    // subsequent granted recheck STILL refreshes the dashboard.
    {
        let mut machine = PermissionMachine::new();
        let mut platform = FakePlatformPermissions::new();
        let mut pending = Vec::new();
        let mut trace = vec![json!({ "state": snapshot(false, &machine, &platform, &pending, false) })];

        let st = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::Install { state: st, preview_scope: None });
        trace.push(json!({ "action": "Install", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        for ef in run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: s.input_monitoring,
            scope: DashboardScope::All,
        }) {
            if let PermissionEffect::ScheduleInputRecheck { generation, .. } = ef {
                pending.push(generation);
            }
        }
        trace.push(json!({ "action": "ClickGrantPromptAppears", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.consent_prompt_showing = None;
        platform.suppressed_input_prompt_by_identity.insert(1, true);
        trace.push(json!({ "action": "PromptRespondDeny", "state": snapshot(true, &machine, &platform, &pending, false) }));

        // App reactivates while still NotGranted -> shows ungranted dashboard, refreshCompleted stays false!
        platform.app_active = true;
        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::AppDidBecomeActive { state: s });
        assert!(machine.dialog_visible() && !machine.input_request_refresh_completed());
        trace.push(json!({ "action": "AppReactivate", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        trace.push(json!({ "action": "DismissDashboard", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.app_active = false;
        trace.push(json!({ "action": "AppDeactivate", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.set_permission_status(Permission::InputMonitoring, PermissionStatus::Granted);
        platform.suppressed_input_prompt_by_identity.insert(1, false);
        trace.push(json!({ "action": "UserGrantInSettings", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let gen = pending.remove(0);
        let effects = run_permission_event(&mut machine, &mut platform, PermissionEvent::InputMonitoringRecheckFired {
            permission: Permission::InputMonitoring,
            scope: DashboardScope::All,
            generation: gen,
            granted: true,
            app_active: false,
        });
        assert_eq!(effects, vec![PermissionEffect::ScheduleDashboard(DashboardScope::All)]);
        assert!(machine.dialog_visible() && machine.input_request_refresh_completed());
        trace.push(json!({ "action": "RecheckFireCurrent", "state": snapshot(true, &machine, &platform, &pending, false) }));

        assert_conforms(
            "docs/tla/PermissionLifecycle.tla",
            "docs/tla/PermissionLifecycle.cfg",
            "deterministic Finding W ungranted activation then late granted recheck trace",
            &trace,
        );
    }

    // Deterministic trace for delayed Settings fallback failure + TccReset clearing suppression.
    {
        let mut machine = PermissionMachine::new();
        let mut platform = FakePlatformPermissions::new();
        let mut pending = Vec::new();
        let mut trace = vec![json!({ "state": snapshot(false, &machine, &platform, &pending, false) })];

        let st = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::Install { state: st, preview_scope: None });
        trace.push(json!({ "action": "Install", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        for ef in run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: s.input_monitoring,
            scope: DashboardScope::All,
        }) {
            if let PermissionEffect::ScheduleInputRecheck { generation, .. } = ef {
                pending.push(generation);
            }
        }
        trace.push(json!({ "action": "ClickGrantPromptAppears", "state": snapshot(true, &machine, &platform, &pending, false) }));

        // Deny prompt -> OS suppresses future prompts for identity 1.
        platform.consent_prompt_showing = None;
        platform.suppressed_input_prompt_by_identity.insert(1, true);
        trace.push(json!({ "action": "PromptRespondDeny", "state": snapshot(true, &machine, &platform, &pending, false) }));

        platform.app_active = true;
        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::AppDidBecomeActive { state: s });
        trace.push(json!({ "action": "AppReactivate", "state": snapshot(true, &machine, &platform, &pending, false) }));

        // Second click while suppressed -> prompt does not appear, delayed recheck opens Settings -> fails -> restores dashboard!
        let s = platform.current_state();
        run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardDismissed { state: s });
        for ef in run_permission_event(&mut machine, &mut platform, PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: s.input_monitoring,
            scope: DashboardScope::All,
        }) {
            if let PermissionEffect::ScheduleInputRecheck { generation, .. } = ef {
                pending.push(generation);
            }
        }
        trace.push(json!({ "action": "ClickGrantPromptSuppressed", "state": snapshot(true, &machine, &platform, &pending, false) }));

        let cur = machine.input_request_generation();
        pending.retain(|&g| g != cur);
        platform.open_settings_succeeds = false;
        run_permission_event(&mut machine, &mut platform, PermissionEvent::InputMonitoringRecheckFired {
            permission: Permission::InputMonitoring,
            scope: DashboardScope::All,
            generation: cur,
            granted: false,
            app_active: true,
        });
        platform.open_settings_succeeds = true;
        assert!(machine.dialog_visible() && !machine.refresh_when_active());
        trace.push(json!({ "action": "RecheckFireCurrentOpenSettingsFailed", "state": snapshot(true, &machine, &platform, &pending, false) }));

        // TccReset clears tccSuppressed[1].
        platform.set_permission_status(Permission::InputMonitoring, PermissionStatus::NotGranted);
        platform.suppressed_input_prompt_by_identity.insert(1, false);
        trace.push(json!({ "action": "TccReset", "state": snapshot(true, &machine, &platform, &pending, true) }));

        assert_conforms(
            "docs/tla/PermissionLifecycle.tla",
            "docs/tla/PermissionLifecycle.cfg",
            "deterministic delayed OpenSettingsFailed + TccReset trace",
            &trace,
        );
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x517c_c1b7_2722_0a95));
        let mut machine = PermissionMachine::new();
        let mut platform = FakePlatformPermissions::new();
        let mut installed = false;
        let mut pending_rechecks: Vec<u64> = Vec::new();

        let mut trace = vec![json!({
            "state": snapshot(installed, &machine, &platform, &pending_rechecks, false)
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
            "state": snapshot(installed, &machine, &platform, &pending_rechecks, false)
        }));

        for _ in 0..24 {
            let mut choices: Vec<&'static str> = Vec::new();
            let prompt_live = platform.consent_prompt_showing.is_some();
            let cur_gen = machine.input_request_generation();
            let granted_now = platform.current_state().input_monitoring.is_granted();
            if !machine.dialog_visible() && !prompt_live && platform.app_active {
                choices.push("ShowDashboard");
            }
            if machine.dialog_visible() {
                choices.push("DismissDashboard");
            }
            if machine.dialog_visible() && !prompt_live && !granted_now && cur_gen < 2 {
                choices.push("ClickGrant");
            }
            if machine.dialog_visible() && !prompt_live && granted_now {
                choices.push("ClickOpenSettings");
                choices.push("ClickOpenSettingsFailed");
            }
            if prompt_live {
                choices.push("PromptRespondGrant");
                choices.push("PromptRespondDeny");
            }
            if !platform.app_active && !prompt_live && !granted_now {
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
                if !granted_now && platform.app_active && !machine.input_request_activation_observed() {
                    choices.push("RecheckFireCurrentOpenSettingsFailed");
                }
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
            let mut just_reset = false;
            let (tla_action, params): (&'static str, Option<serde_json::Value>) = match picked {
                "ShowDashboard" => {
                    run_permission_event(&mut machine, &mut platform, PermissionEvent::ShowDashboard);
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
                    platform.open_settings_succeeds = true;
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
                "RecheckFireCurrentOpenSettingsFailed" => {
                    let gen = cur_gen;
                    pending_rechecks.retain(|&g| g != gen);
                    platform.open_settings_succeeds = false;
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
                    platform.open_settings_succeeds = true;
                    ("RecheckFireCurrentOpenSettingsFailed", None)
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
                    just_reset = true;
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
                "state": snapshot(installed, &machine, &platform, &pending_rechecks, just_reset)
            });
            if let Some(p) = params {
                entry["params"] = p;
            }
            trace.push(entry);
        }

        assert_conforms(
            "docs/tla/PermissionLifecycle.tla",
            "docs/tla/PermissionLifecycle.cfg",
            &format!("seed {seed} permission trace"),
            &trace,
        );
    }
}

#[test]
fn planted_out_of_spec_traces_fail_everystate_conform() {
    assert_everystate_available();

    // 1. Live session outside Listening must fail DictationLifecycle.
    assert_rejected_conform(
        "docs/tla/DictationLifecycle.tla",
        "docs/tla/DictationLifecycle.cfg",
        "live session outside Listening",
        &[
            json!({"state": {"fsmState": "ModelLoading", "activeMode": "none", "activeGen": 0, "sessionSlot": 0}}),
            json!({"state": {"fsmState": "Idle", "activeMode": "none", "activeGen": 0, "sessionSlot": 1}}),
        ],
    );

    // 2. Vetoed session jumping to Transcribing must fail DictationLifecycle.
    assert_rejected_conform(
        "docs/tla/DictationLifecycle.tla",
        "docs/tla/DictationLifecycle.cfg",
        "veto bypass into Transcribing",
        &[
            json!({"state": {"fsmState": "ModelLoading", "activeMode": "none", "activeGen": 0, "sessionSlot": 0}}),
            json!({"action": "ModelReady", "state": {"fsmState": "Idle"}}),
            json!({"action": "PressTapStart", "params": [1], "state": {"fsmState": "Listening", "activeMode": "Tap", "activeGen": 1}}),
            json!({"action": "StarterInstall", "params": [1], "state": {"fsmState": "Listening", "sessionSlot": 1}}),
            json!({"action": "PressTapCancel", "state": {"fsmState": "Listening", "veto": "cancel"}}),
            json!({"action": "WatcherFinishSpeech", "params": [1], "state": {"fsmState": "Transcribing", "sessionSlot": 0, "veto": "none"}}),
        ],
    );

    // 3. Opening System Settings while consent prompt is live must fail PermissionLifecycle.
    assert_rejected_conform(
        "docs/tla/PermissionLifecycle.tla",
        "docs/tla/PermissionLifecycle.cfg",
        "openSettingsWhilePrompt violation",
        &[
            json!({"state": {"installed": false, "activeId": 1, "openSettingsWhilePrompt": false}}),
            json!({"action": "Install", "state": {"installed": true, "dialogVisible": true}}),
            json!({"state": {"installed": true, "openSettingsWhilePrompt": true}}),
        ],
    );

    // 4. TccReset leaving tccSuppressed=true must fail PermissionLifecycle ResetClearsSuppressedState.
    assert_rejected_conform(
        "docs/tla/PermissionLifecycle.tla",
        "docs/tla/PermissionLifecycle.cfg",
        "TccReset preserving tccSuppressed",
        &[
            json!({"state": {"installed": false, "activeId": 1, "tccGranted": {"1": false, "2": false}, "tccSuppressed": {"1": false, "2": false}}}),
            json!({"action": "Install", "state": {"installed": true}}),
            json!({"action": "TccReset", "state": {"justReset": true, "tccSuppressed": {"1": true, "2": false}}}),
        ],
    );

    // 5. Recognizer Ready with orphaned dictationPhase=ModelLoading (Finding D, reloadTicket=none)
    // must fail RecognizerLifecycle even though legitimate split two-lock reloadTicket transitions pass.
    assert_rejected_conform(
        "docs/tla/RecognizerLifecycle.tla",
        "docs/tla/RecognizerLifecycle.cfg",
        "orphaned ModelLoading when Ready (Finding D)",
        &[
            json!({"state": {"phase": "Booting", "loadedRev": 99, "dictationPhase": "ModelLoading", "reloadTicket": "none"}}),
            json!({"action": "BootOk", "state": {"phase": "Ready", "loadedRev": 1, "dictationPhase": "ModelLoading", "reloadTicket": "finishing"}}),
            json!({"action": "CompleteReloadToIdle", "state": {"phase": "Ready", "loadedRev": 1, "dictationPhase": "Idle", "reloadTicket": "none"}}),
            json!({"state": {"phase": "Ready", "loadedRev": 1, "dictationPhase": "ModelLoading", "reloadTicket": "none"}}),
        ],
    );

    // 6. Desynced worker remaining Ready must fail WorkerIpcLifecycle.
    assert_rejected_conform(
        "docs/tla/WorkerIpcLifecycle.tla",
        "docs/tla/WorkerIpcLifecycle.cfg",
        "desynced worker staying Ready",
        &[
            json!({"state": {"phase": "AwaitingReady", "childAlive": true, "pipesOpen": true, "reaped": false, "desynced": false}}),
            json!({"action": "ReadyOk", "state": {"phase": "Ready"}}),
            json!({"state": {"phase": "Ready", "desynced": true}}),
        ],
    );

    // 7. Speculative transcript before confirmed speech must fail StreamerLifecycle.
    assert_rejected_conform(
        "docs/tla/StreamerLifecycle.tla",
        "docs/tla/StreamerLifecycle.cfg",
        "pre-speech speculative transcript",
        &[
            json!({"state": {"phase": "AwaitingSpeech", "sawSpeech": false, "hasEarly": false}}),
            json!({"state": {"phase": "SpeculativeReady", "sawSpeech": false, "hasEarly": true}}),
        ],
    );

    // 8. Post-release audio mutating resampler after freeze must fail AudioCaptureCutoff.
    assert_rejected_conform(
        "docs/tla/AudioCaptureCutoff.tla",
        "docs/tla/AudioCaptureCutoff.cfg",
        "post-release resampler mutation",
        &[
            json!({"state": {"frozen": false, "cbInFlight": false, "accepted": 0, "cutoff": -1, "postReleaseMutatedResampler": false}}),
            json!({"action": "FreezeNow", "state": {"frozen": true, "cutoff": 0}}),
            json!({"state": {"frozen": true, "postReleaseMutatedResampler": true}}),
        ],
    );

    // 9. Disabled tap still holding Chord must fail HotkeySettingsLifecycle.
    assert_rejected_conform(
        "docs/tla/HotkeySettingsLifecycle.tla",
        "docs/tla/HotkeySettingsLifecycle.cfg",
        "disabled tap holding Chord",
        &[
            json!({"state": {"binding": "Chord", "held": "Idle", "tapHealth": "Active"}}),
            json!({"state": {"tapHealth": "DisabledByUserInput", "held": "Chord"}}),
        ],
    );
}

#[test]
fn hotkey_settings_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    let chord_flags = core_graphics::event::CGEventFlags::CGEventFlagCommand
        | core_graphics::event::CGEventFlags::CGEventFlagShift;
    let chord_key: u16 = core_graphics::event::KeyCode::SPACE;
    let capslock_key: u16 = 0x39;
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
    let mode_str = |m: TriggerMode| match m {
        TriggerMode::Tap => "Tap",
        TriggerMode::TapFast => "TapFast",
        TriggerMode::Hold => "Hold",
    };
    let tick_to_ts = |tick: u64| 100.0 + tick as f64;

    let snapshot = |latch: &HotkeyLatchFsm,
                    suppressor: &RecorderSuppressor,
                    recording_start_tick: u64,
                    captured_edges: &BTreeSet<(&'static str, u64)>,
                    interval_ticks: &BTreeSet<u64>,
                    live_window_id: u64,
                    closing_ids: &[u64],
                    next_window_id: u64,
                    popup_state: ModePopupState| {
        let popup_locked = matches!(popup_state, ModePopupState::LockedForCapsLock { .. });
        let preserved = match popup_state {
            ModePopupState::Editable(m) | ModePopupState::LockedForCapsLock { preserved: m } => {
                mode_str(m)
            }
        };
        let cap_vec: Vec<serde_json::Value> = captured_edges
            .iter()
            .map(|&(k, ts)| json!([k, ts]))
            .collect();
        let int_vec: Vec<u64> = interval_ticks.iter().copied().collect();
        json!({
            "binding": binding_str(latch.binding()),
            "held": held_str(latch.held()),
            "boundSessionGen": latch.bound_session_gen().unwrap_or(0),
            "activeCapsGen": latch.active_capslock_gen().unwrap_or(0),
            "tapHealth": health_str(latch.tap_health()),
            "recorderArmed": suppressor.is_recording(),
            "recordingStartTs": recording_start_tick,
            "capturedEdges": cap_vec,
            "intervalTicks": int_vec,
            "liveWindowId": live_window_id,
            "closingWindowIds": closing_ids,
            "nextWindowId": next_window_id,
            "popupLocked": popup_locked,
            "preservedMode": preserved
        })
    };

    // Deterministic trace 1: nonzero preceding capture interval `[1, 3)` suppresses
    // mismatched key at tick 2, key-identity mismatch at tick 3 is NOT suppressed,
    // TapDisabledUserInput -> ReinstallTap restores detection, and stale cleanup
    // preserves session 2's held latch.
    {
        let mut latch = HotkeyLatchFsm::new(chord_binding);
        let mut suppressor = RecorderSuppressor::new();
        let mut captured_edges: BTreeSet<(&'static str, u64)> = BTreeSet::new();
        let mut interval_ticks: BTreeSet<u64> = BTreeSet::new();
        let mut recording_start_tick = 0_u64;
        let mut live_window_id = 0_u64;
        let closing_ids: Vec<u64> = Vec::new();
        let mut next_window_id = 1_u64;
        let mut popup_state = ModePopupState::Editable(TriggerMode::Tap);

        let mut trace = vec![json!({
            "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state)
        })];

        live_window_id = next_window_id;
        next_window_id += 1;
        trace.push(json!({ "action": "OpenSettings", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        popup_state = ModePopupState::Editable(TriggerMode::Hold);
        latch.rebind_with_mode(chord_binding, TriggerMode::Hold);
        trace.push(json!({ "action": "SelectMode", "params": ["Hold"], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // Begin recording at tick 1 and capture CapsLock at tick 3 -> preserves `[1, 3)` = {1, 2}
        // in intervalTicks and records ("CapsLock", 3) in capturedEdges.
        suppressor.arm(tick_to_ts(1));
        recording_start_tick = 1;
        trace.push(json!({ "action": "BeginRecordingAt", "params": [1], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        suppressor.record_capture(Some(capslock_key), false, tick_to_ts(3));
        recording_start_tick = 0;
        captured_edges.insert(("CapsLock", 3));
        interval_ticks.insert(1);
        interval_ticks.insert(2);
        popup_state = popup_state.on_hotkey_selected(true, TriggerMode::Hold);
        trace.push(json!({ "action": "CaptureShortcutAt", "params": ["CapsLock", 3], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // Delayed Chord key at tick 2 (inside preceding interval `[1, 3)`) IS suppressed!
        let sup2 = suppressor.should_suppress_hid(chord_key, tick_to_ts(2));
        assert!(sup2, "delayed key during preceding capture interval [1, 3) must be suppressed");
        assert_eq!(latch.on_hid_key_down(chord_key, chord_flags, false, sup2), LatchAction::None);
        trace.push(json!({ "action": "HidKeyDownAt", "params": [2], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // Mismatched Chord key at tick 3 is NOT suppressed by ("CapsLock", 3)!
        let sup3_chord = suppressor.should_suppress_hid(chord_key, tick_to_ts(3));
        assert!(!sup3_chord, "captured CapsLock at tick 3 must NOT suppress mismatched Chord key at tick 3");
        let LatchAction::FirePress(PressTrigger { latch_id: Some(lid1), .. }) =
            latch.on_hid_key_down(chord_key, chord_flags, false, sup3_chord)
        else {
            panic!("expected FirePress for mismatched Chord at tick 3");
        };
        trace.push(json!({ "action": "HidKeyDownAt", "params": [3], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        latch.bind_latch_to_session(lid1, 1);
        trace.push(json!({ "action": "BindLatchToSession", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));
        assert_eq!(latch.on_hid_key_up(chord_key), LatchAction::FireRelease { session_gen: Some(1) });
        trace.push(json!({ "action": "HidKeyUp", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // TapDisabledUserInput -> ReinstallTap restores Active health (Finding N)!
        let _ = latch.on_tap_disabled_user_input();
        trace.push(json!({ "action": "TapDisabledUserInput", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));
        latch.mark_tap_active();
        trace.push(json!({ "action": "ReinstallTap", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // Delayed duplicate of captured ("CapsLock", 3) IS suppressed and consumed!
        let sup3_caps = suppressor.should_suppress_hid(capslock_key, tick_to_ts(3));
        assert!(sup3_caps, "captured CapsLock at tick 3 must be suppressed");
        assert_eq!(latch.on_hid_capslock(sup3_caps), LatchAction::None);
        captured_edges.remove(&("CapsLock", 3));
        trace.push(json!({ "action": "HidCapsLockDownAt", "params": [3], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        // Fresh press -> bind to session 2 -> stale clear_held_for_session(1) MUST preserve session 2!
        let sup3b = suppressor.should_suppress_hid(chord_key, tick_to_ts(3));
        assert!(!sup3b);
        let LatchAction::FirePress(PressTrigger { latch_id: Some(lid2), .. }) =
            latch.on_hid_key_down(chord_key, chord_flags, false, sup3b)
        else {
            panic!("expected second FirePress after ReinstallTap");
        };
        trace.push(json!({ "action": "HidKeyDownAt", "params": [3], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));
        latch.bind_latch_to_session(lid2, 2);
        trace.push(json!({ "action": "BindLatchToSession", "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));
        assert!(!latch.clear_held_for_session(1));
        assert_eq!(latch.bound_session_gen(), Some(2));
        trace.push(json!({ "action": "ClearHeldForSession", "params": [1], "state": snapshot(&latch, &suppressor, recording_start_tick, &captured_edges, &interval_ticks, live_window_id, &closing_ids, next_window_id, popup_state) }));

        assert_conforms(
            "docs/tla/HotkeySettingsLifecycle.tla",
            "docs/tla/HotkeySettingsLifecycle.cfg",
            "deterministic key-aware suppressor + nonzero interval + ReinstallTap trace",
            &trace,
        );
    }

    // Deterministic trace 2: CapsLock session starts -> rebinds to Chord -> CapsLock completes active session.
    {
        let mut latch = HotkeyLatchFsm::new(chord_binding);
        let mut suppressor = RecorderSuppressor::new();
        let captured_edges: BTreeSet<(&'static str, u64)> = BTreeSet::new();
        let interval_ticks: BTreeSet<u64> = BTreeSet::new();
        let closing_ids: Vec<u64> = Vec::new();
        let popup_state = ModePopupState::Editable(TriggerMode::Tap);

        let mut trace = vec![json!({
            "state": snapshot(&latch, &suppressor, 0, &captured_edges, &interval_ticks, 0, &closing_ids, 1, popup_state)
        })];
        latch.rebind_with_mode(Binding::CapsLockToggle, TriggerMode::Hold);
        trace.push(json!({ "action": "RebindTo", "params": ["CapsLock"], "state": snapshot(&latch, &suppressor, 0, &captured_edges, &interval_ticks, 0, &closing_ids, 1, popup_state) }));
        let sup1 = suppressor.should_suppress_hid(capslock_key, tick_to_ts(1));
        assert!(!sup1);
        assert!(matches!(
            latch.on_hid_capslock(sup1),
            LatchAction::FirePress(PressTrigger { mode: ActiveSessionMode::CapsLock, capslock_completion_gen: None, .. })
        ));
        latch.bind_capslock_session(1);
        trace.push(json!({ "action": "HidCapsLockDownAt", "params": [1], "state": snapshot(&latch, &suppressor, 0, &captured_edges, &interval_ticks, 0, &closing_ids, 1, popup_state) }));
        latch.rebind_with_mode(chord_binding, TriggerMode::Tap);
        trace.push(json!({ "action": "RebindTo", "params": ["Chord"], "state": snapshot(&latch, &suppressor, 0, &captured_edges, &interval_ticks, 0, &closing_ids, 1, popup_state) }));
        let sup2 = suppressor.should_suppress_hid(capslock_key, tick_to_ts(2));
        assert!(matches!(
            latch.on_hid_capslock(sup2),
            LatchAction::FirePress(PressTrigger { capslock_completion_gen: Some(1), .. })
        ));
        assert!(latch.clear_held_for_session(1));
        trace.push(json!({ "action": "HidCapsLockDownAt", "params": [2], "state": snapshot(&latch, &suppressor, 0, &captured_edges, &interval_ticks, 0, &closing_ids, 1, popup_state) }));

        assert_conforms(
            "docs/tla/HotkeySettingsLifecycle.tla",
            "docs/tla/HotkeySettingsLifecycle.cfg",
            "deterministic CapsLock completion across mid-session rebind trace",
            &trace,
        );
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let mut latch = HotkeyLatchFsm::new(chord_binding);
        let mut suppressor = RecorderSuppressor::new();
        let mut recording_start_tick: u64 = 0;
        let mut captured_edges: BTreeSet<(&'static str, u64)> = BTreeSet::new();
        let mut interval_ticks: BTreeSet<u64> = BTreeSet::new();
        let mut live_window_id: u64 = 0;
        let mut closing_ids: Vec<u64> = Vec::new();
        let mut next_window_id: u64 = 1;
        let mut next_gen: u64 = 1;
        let mut last_unclaimed_latch: Option<u64> = None;
        let mut popup_state = ModePopupState::Editable(TriggerMode::Tap);

        let mut trace = vec![json!({
            "state": snapshot(
                &latch,
                &suppressor,
                recording_start_tick,
                &captured_edges,
                &interval_ticks,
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
                choices.push("HidKeyDownAt");
            }
            if matches!(latch.held(), HeldTrigger::Chord { .. }) {
                choices.push("HidKeyUp");
            }
            if latch.tap_health() == TapHealth::Active
                && latch.held() == HeldTrigger::Idle
                && (latch.active_capslock_gen().is_some()
                    || (matches!(latch.binding(), Binding::CapsLockToggle) && next_gen <= 2))
            {
                choices.push("HidCapsLockDownAt");
            }
            if matches!(latch.binding(), Binding::Eject) && latch.held() == HeldTrigger::Idle {
                choices.push("EjectKeyDownAt");
            }
            if matches!(latch.held(), HeldTrigger::Eject { .. }) {
                choices.push("EjectKeyUp");
            }
            if latch.held() != HeldTrigger::Idle
                && latch.bound_session_gen().is_none()
                && last_unclaimed_latch.is_some()
            {
                if next_gen <= 2 {
                    choices.push("BindLatchToSession");
                }
                choices.push("ReleaseUnclaimedLatch");
            }
            choices.push("ClearHeldForSession");
            if latch.tap_health() == TapHealth::Active {
                choices.push("TapDisabledTimeout");
                choices.push("TapDisabledUserInput");
            } else {
                choices.push("ReinstallTap");
            }
            if live_window_id == 0 && next_window_id <= 2 {
                choices.push("OpenSettings");
            }
            if live_window_id != 0 && !matches!(popup_state, ModePopupState::LockedForCapsLock { .. }) {
                choices.push("SelectMode");
            }
            if live_window_id != 0 && !suppressor.is_recording() {
                choices.push("BeginRecordingAt");
            }
            if live_window_id != 0 && suppressor.is_recording() {
                if captured_edges.len() < 2 {
                    choices.push("CaptureShortcutAt");
                }
                choices.push("DisarmRecorderIdleAt");
            }
            if live_window_id != 0 {
                choices.push("CloseSettingsAt");
            }
            if !closing_ids.is_empty() {
                choices.push("RunDeferredDrop");
            }

            let picked = choices[rng.range(choices.len())];
            let mut params: Option<serde_json::Value> = None;
            let current_mode = match popup_state {
                ModePopupState::Editable(m) | ModePopupState::LockedForCapsLock { preserved: m } => m,
            };

            match picked {
                "RebindTo" => {
                    let targets: Vec<Binding> =
                        [chord_binding, Binding::CapsLockToggle, Binding::Eject]
                            .into_iter()
                            .filter(|&b| binding_str(b) != binding_str(latch.binding()))
                            .collect();
                    let next_b = targets[rng.range(targets.len())];
                    let eff_mode = if matches!(next_b, Binding::CapsLockToggle) {
                        TriggerMode::Hold
                    } else {
                        current_mode
                    };
                    latch.rebind_with_mode(next_b, eff_mode);
                    params = Some(json!([binding_str(next_b)]));
                }
                "ReinstallTap" => {
                    latch.mark_tap_active();
                }
                "HidKeyDownAt" => {
                    // Unrestricted tick choice — directly exercises mismatched capture keys!
                    let tick = (rng.range(3) + 1) as u64;
                    let was_captured = captured_edges.contains(&("Chord", tick));
                    let sup = suppressor.should_suppress_hid(chord_key, tick_to_ts(tick));
                    let action = latch.on_hid_key_down(chord_key, chord_flags, false, sup);
                    if sup {
                        assert_eq!(action, LatchAction::None);
                        if was_captured {
                            captured_edges.remove(&("Chord", tick));
                        }
                    } else if let LatchAction::FirePress(PressTrigger { latch_id, .. }) = action {
                        last_unclaimed_latch = latch_id;
                    } else {
                        panic!("expected FirePress when unsuppressed");
                    }
                    params = Some(json!([tick]));
                }
                "HidKeyUp" => {
                    assert!(matches!(
                        latch.on_hid_key_up(chord_key),
                        LatchAction::FireRelease { .. }
                    ));
                    last_unclaimed_latch = None;
                }
                "HidCapsLockDownAt" => {
                    let tick = (rng.range(3) + 1) as u64;
                    let was_captured = captured_edges.contains(&("CapsLock", tick));
                    let sup = suppressor.should_suppress_hid(capslock_key, tick_to_ts(tick));
                    let action = latch.on_hid_capslock(sup);
                    if sup {
                        assert_eq!(action, LatchAction::None);
                        if was_captured {
                            captured_edges.remove(&("CapsLock", tick));
                        }
                    } else if let LatchAction::FirePress(PressTrigger {
                        capslock_completion_gen: Some(g),
                        ..
                    }) = action
                    {
                        assert!(latch.clear_held_for_session(g));
                    } else if let LatchAction::FirePress(PressTrigger {
                        capslock_completion_gen: None,
                        ..
                    }) = action
                    {
                        let g = next_gen;
                        next_gen += 1;
                        latch.bind_capslock_session(g);
                    } else {
                        panic!("expected CapsLock FirePress when unsuppressed");
                    }
                    params = Some(json!([tick]));
                }
                "EjectKeyDownAt" => {
                    let tick = (rng.range(3) + 1) as u64;
                    let was_captured = captured_edges.contains(&("Eject", tick));
                    let sup = suppressor.should_suppress_eject(tick_to_ts(tick));
                    let action = latch.on_eject_down(false, sup);
                    if sup {
                        assert_eq!(action, LatchAction::None);
                        if was_captured {
                            captured_edges.remove(&("Eject", tick));
                        }
                    } else if let LatchAction::FirePress(PressTrigger { latch_id, .. }) = action {
                        last_unclaimed_latch = latch_id;
                    } else {
                        panic!("expected Eject FirePress when unsuppressed");
                    }
                    params = Some(json!([tick]));
                }
                "EjectKeyUp" => {
                    assert!(matches!(
                        latch.on_eject_up(),
                        LatchAction::FireRelease { .. }
                    ));
                    last_unclaimed_latch = None;
                }
                "BindLatchToSession" => {
                    let lid = last_unclaimed_latch.take().unwrap();
                    let g = next_gen;
                    next_gen += 1;
                    latch.bind_latch_to_session(lid, g);
                }
                "ReleaseUnclaimedLatch" => {
                    let lid = last_unclaimed_latch.take().unwrap();
                    latch.release_unclaimed_latch(lid);
                }
                "ClearHeldForSession" => {
                    let g = (rng.range(2) + 1) as u64;
                    let _ = latch.clear_held_for_session(g);
                    if latch.held() == HeldTrigger::Idle {
                        last_unclaimed_latch = None;
                    }
                    params = Some(json!([g]));
                }
                "TapDisabledTimeout" => {
                    let _ = latch.on_tap_disabled_timeout();
                    if latch.held() == HeldTrigger::Idle {
                        last_unclaimed_latch = None;
                    }
                }
                "TapDisabledUserInput" => {
                    let _ = latch.on_tap_disabled_user_input();
                    if latch.held() == HeldTrigger::Idle {
                        last_unclaimed_latch = None;
                    }
                }
                "OpenSettings" => {
                    live_window_id = next_window_id;
                    next_window_id += 1;
                    let is_caps = matches!(latch.binding(), Binding::CapsLockToggle);
                    popup_state = popup_state.on_hotkey_selected(is_caps, current_mode);
                }
                "SelectMode" => {
                    let others: Vec<TriggerMode> =
                        [TriggerMode::Tap, TriggerMode::TapFast, TriggerMode::Hold]
                            .into_iter()
                            .filter(|&m| m != current_mode)
                            .collect();
                    let next_m = others[rng.range(others.len())];
                    popup_state = ModePopupState::Editable(next_m);
                    params = Some(json!([mode_str(next_m)]));
                }
                "BeginRecordingAt" => {
                    let tick = (rng.range(3) + 1) as u64;
                    suppressor.arm(tick_to_ts(tick));
                    recording_start_tick = tick;
                    params = Some(json!([tick]));
                }
                "CaptureShortcutAt" => {
                    let kinds = ["Chord", "CapsLock", "Eject"];
                    let kind = kinds[rng.range(kinds.len())];
                    let tick = recording_start_tick
                        + (rng.range((4 - recording_start_tick) as usize) as u64);
                    match kind {
                        "Chord" => suppressor.record_capture(Some(chord_key), false, tick_to_ts(tick)),
                        "CapsLock" => {
                            suppressor.record_capture(Some(capslock_key), false, tick_to_ts(tick));
                        }
                        "Eject" => suppressor.record_capture(None, true, tick_to_ts(tick)),
                        _ => unreachable!(),
                    }
                    for t in recording_start_tick..tick {
                        interval_ticks.insert(t);
                    }
                    recording_start_tick = 0;
                    captured_edges.insert((kind, tick));
                    let visible = if matches!(popup_state, ModePopupState::LockedForCapsLock { .. }) {
                        TriggerMode::Hold
                    } else {
                        current_mode
                    };
                    popup_state = popup_state.on_hotkey_selected(kind == "CapsLock", visible);
                    params = Some(json!([kind, tick]));
                }
                "DisarmRecorderIdleAt" => {
                    // Nonzero `[recording_start_tick, end_tick]` interval!
                    let end_tick = recording_start_tick
                        + (rng.range((4 - recording_start_tick) as usize) as u64);
                    suppressor.disarm_idle(tick_to_ts(end_tick));
                    for t in recording_start_tick..=end_tick {
                        interval_ticks.insert(t);
                    }
                    recording_start_tick = 0;
                    params = Some(json!([end_tick]));
                }
                "CloseSettingsAt" => {
                    closing_ids.push(live_window_id);
                    closing_ids.sort_unstable();
                    live_window_id = 0;
                    let end_tick = if suppressor.is_recording() {
                        let end = recording_start_tick
                            + (rng.range((4 - recording_start_tick) as usize) as u64);
                        suppressor.disarm_idle(tick_to_ts(end));
                        for t in recording_start_tick..=end {
                            interval_ticks.insert(t);
                        }
                        recording_start_tick = 0;
                        end
                    } else {
                        1
                    };
                    popup_state = ModePopupState::Editable(current_mode);
                    params = Some(json!([end_tick]));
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
                    &suppressor,
                    recording_start_tick,
                    &captured_edges,
                    &interval_ticks,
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

        assert_conforms(
            "docs/tla/HotkeySettingsLifecycle.tla",
            "docs/tla/HotkeySettingsLifecycle.cfg",
            &format!("seed {seed} hotkey/settings trace"),
            &trace,
        );
    }
}

#[test]
fn all_tla_specs_pass_everystate_and_broken_mutation_fails() {
    assert_everystate_available();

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

    let spec_src = std::fs::read_to_string(manifest_dir.join("docs/tla/RnntThreadPool.tla"))
        .expect("read RnntThreadPool.tla");
    let cfg_src = std::fs::read_to_string(manifest_dir.join("docs/tla/RnntThreadPool.cfg"))
        .expect("read RnntThreadPool.cfg");

    // Independent Mutation 1: break ONLY the dispatcher Dekker broadcast check
    // (leaving session pre-wake intact) and verify everystate catches the
    // liveness/deadlock violation specifically (exit code 12/13, never a syntax error).
    {
        let target = "IF parkedCount > 0 \\* DISPATCH_BROADCAST_CHECK";
        assert!(
            spec_src.contains(target),
            "RnntThreadPool.tla must mark DISPATCH_BROADCAST_CHECK"
        );
        let broken_spec = spec_src.replacen(target, "IF FALSE", 1);
        assert_ne!(broken_spec, spec_src);
        let dir = tempfile::tempdir().expect("tempdir");
        let tla = dir.path().join("RnntThreadPool.tla");
        let cfg = dir.path().join("RnntThreadPool.cfg");
        std::fs::write(&tla, broken_spec).unwrap();
        std::fs::write(&cfg, &cfg_src).unwrap();
        let broken_out = Command::new("everystate")
            .args([tla.to_str().unwrap(), "-config", cfg.to_str().unwrap()])
            .output()
            .expect("run everystate on dispatcher-mutated RnntThreadPool");
        let code = broken_out.status.code();
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&broken_out.stdout),
            String::from_utf8_lossy(&broken_out.stderr)
        );
        assert!(
            matches!(code, Some(11..=13)),
            "breaking DISPATCH_BROADCAST_CHECK alone must fail with deadlock/invariant/liveness exit code 11/12/13, got {code:?}:\n{combined}"
        );
        assert!(
            combined.contains("EveryDispatchCompletes")
                || combined.to_ascii_lowercase().contains("deadlock")
                || combined.to_ascii_lowercase().contains("temporal"),
            "expected liveness/deadlock counterexample, got:\n{combined}"
        );
    }

    // Independent Mutation 2: verify the session pre-wake Dekker handshake
    // independently — add PreWakeWakesParked liveness property, confirm the
    // UNMUTATED spec passes it, and confirm breaking ONLY PREWAKE_BROADCAST_CHECK
    // fails it with exit code 12/13.
    {
        let target = "IF parkedCount > 0 \\* PREWAKE_BROADCAST_CHECK";
        assert!(
            spec_src.contains(target),
            "RnntThreadPool.tla must mark PREWAKE_BROADCAST_CHECK"
        );
        let prewake_prop = "\nPreWakeWakesParked == [](wakeEpoch > 0 => <>(\\A w \\in Workers : wSeenWake[w] >= wakeEpoch \\/ generation > 0))\n";
        let with_prop_spec = spec_src.replacen("====", &format!("{prewake_prop}===="), 1);
        let with_prop_cfg = format!("{cfg_src}PROPERTY PreWakeWakesParked\n");

        let dir = tempfile::tempdir().expect("tempdir");
        let ok_tla = dir.path().join("RnntThreadPool.tla");
        let ok_cfg = dir.path().join("RnntThreadPool.cfg");
        std::fs::write(&ok_tla, &with_prop_spec).unwrap();
        std::fs::write(&ok_cfg, &with_prop_cfg).unwrap();
        let ok_out = Command::new("everystate")
            .args([ok_tla.to_str().unwrap(), "-config", ok_cfg.to_str().unwrap()])
            .output()
            .expect("run everystate on unmutated pre-wake property");
        assert!(
            ok_out.status.success(),
            "unmutated RnntThreadPool must satisfy PreWakeWakesParked:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&ok_out.stdout),
            String::from_utf8_lossy(&ok_out.stderr)
        );

        let broken_prewake = with_prop_spec.replacen(target, "IF FALSE", 1);
        assert_ne!(broken_prewake, with_prop_spec);
        std::fs::write(&ok_tla, broken_prewake).unwrap();
        let broken_out = Command::new("everystate")
            .args([ok_tla.to_str().unwrap(), "-config", ok_cfg.to_str().unwrap()])
            .output()
            .expect("run everystate on pre-wake-mutated RnntThreadPool");
        let code = broken_out.status.code();
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&broken_out.stdout),
            String::from_utf8_lossy(&broken_out.stderr)
        );
        assert!(
            matches!(code, Some(11..=13)),
            "breaking PREWAKE_BROADCAST_CHECK alone must fail PreWakeWakesParked with exit code 11/12/13, got {code:?}:\n{combined}"
        );
        assert!(
            combined.contains("PreWakeWakesParked")
                || combined.to_ascii_lowercase().contains("temporal")
                || combined.to_ascii_lowercase().contains("deadlock"),
            "expected PreWakeWakesParked counterexample, got:\n{combined}"
        );
    }
}

#[test]
fn streamer_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    struct SharedObs {
        phase: String,
        saw_speech: bool,
        has_early: bool,
        candidate_degraded: bool,
        decoder_status: String,
        target_slot_phase: String,
        speech_target_outcome: String,
        committed_with_early: bool,
        trace: Vec<serde_json::Value>,
    }

    impl SharedObs {
        fn new() -> Self {
            let mut s = Self {
                phase: "AwaitingSpeech".into(),
                saw_speech: false,
                has_early: false,
                candidate_degraded: false,
                decoder_status: "Active".into(),
                target_slot_phase: "Unstarted".into(),
                speech_target_outcome: "None".into(),
                committed_with_early: false,
                trace: Vec::new(),
            };
            let snap = s.snapshot();
            s.trace.push(json!({ "state": snap }));
            s
        }

        fn snapshot(&self) -> serde_json::Value {
            json!({
                "phase": self.phase,
                "sawSpeech": self.saw_speech,
                "hasEarly": self.has_early,
                "candidateDegraded": self.candidate_degraded,
                "decoderStatus": self.decoder_status,
                "targetSlot": self.target_slot_phase,
                "speechTargetOutcome": self.speech_target_outcome,
                "committedWithEarly": self.committed_with_early
            })
        }

        fn push(&mut self, action: &str) {
            let snap = self.snapshot();
            self.trace.push(json!({ "action": action, "state": snap }));
        }
    }

    struct ObservedMemCapture {
        samples: Vec<f32>,
        frozen: Arc<AtomicBool>,
    }

    impl CaptureStop for ObservedMemCapture {
        fn freeze_capture(&self) {
            self.frozen.store(true, Ordering::Release);
        }
        fn stop_capture(self) -> anyhow::Result<Recording> {
            Ok(Recording {
                samples: self.samples,
                sample_rate: 16_000,
            })
        }
    }

    struct ObservedVad {
        steps: VecDeque<anyhow::Result<(bool, bool)>>,
        detected: bool,
        positive: bool,
        is_confirming: bool,
        obs: Arc<Mutex<SharedObs>>,
    }

    impl VadFeed for ObservedVad {
        fn accept_waveform(&mut self, _samples: &[f32]) -> anyhow::Result<()> {
            let next = self.steps.pop_front().unwrap_or(Ok((false, false)));
            match next {
                Ok((det, pos)) => {
                    self.detected = det;
                    self.positive = pos;
                    let mut obs = self.obs.lock().unwrap();
                    if self.is_confirming && det && !obs.saw_speech {
                        obs.saw_speech = true;
                        obs.has_early = false;
                        obs.phase = "Speaking".into();
                        obs.push("ConfirmSpeech");
                    }
                    Ok(())
                }
                Err(e) => {
                    if !self.is_confirming {
                        let mut obs = self.obs.lock().unwrap();
                        obs.candidate_degraded = true;
                        obs.has_early = false;
                        if obs.phase == "SpeculativeReady" {
                            obs.phase = "Speaking".into();
                        }
                        obs.push("DegradeCandidateVad");
                    }
                    Err(e)
                }
            }
        }
        fn detected(&self) -> bool {
            self.detected
        }
        fn last_frame_positive(&self) -> bool {
            self.positive
        }
    }

    type WindowReply = anyhow::Result<(Decoded, Vec<TokenSpan>)>;

    struct ScriptedBackend {
        meta: AsrBackendMetadata,
        speculative_obs: Option<Arc<Mutex<SharedObs>>>,
        window_replies: Mutex<VecDeque<WindowReply>>,
        calls: Arc<AtomicUsize>,
    }

    impl AsrBackend for ScriptedBackend {
        fn metadata(&self) -> &AsrBackendMetadata {
            &self.meta
        }
        fn transcribe(&self, _samples: &[f32], _sr: u32) -> anyhow::Result<Decoded> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if let Some(obs) = &self.speculative_obs {
                let mut g = obs.lock().unwrap();
                g.has_early = true;
                g.phase = "SpeculativeReady".into();
                g.push("SpeculativeDecodeOk");
            }
            Ok(Decoded {
                text: "speculative ok".into(),
                audio_seconds: 0.2,
                decode_seconds: 0.01,
            })
        }
        fn reports_token_spans(&self) -> bool {
            true
        }
        fn transcribe_with_token_spans(
            &self,
            _samples: &[f32],
            _sr: u32,
        ) -> anyhow::Result<(Decoded, Vec<TokenSpan>)> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.window_replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| {
                    Ok((
                        Decoded {
                            text: "ok".into(),
                            audio_seconds: 1.0,
                            decode_seconds: 0.01,
                        },
                        vec![],
                    ))
                })
        }
    }

    let make_meta = || AsrBackendMetadata {
        backend: "test-streamer".into(),
        model: "test".into(),
        quantization: "int8".into(),
        execution_provider: "test".into(),
    };

    // Track real coverage across every critical transition in StreamerLifecycle.
    let mut speculative_ok_count = 0usize;
    let mut positive_invalidates_count = 0usize;
    let mut degrade_count = 0usize;
    let mut slot_timeout_count = 0usize;
    let mut empty_finalize_count = 0usize;
    let mut hold_disputed_count = 0usize;
    let mut hold_err_count = 0usize;
    let mut cancel_count = 0usize;
    let mut secure_count = 0usize;

    #[derive(Clone, Copy)]
    enum Scenario {
        SpeculativeCommitDirect,
        SpeculativeInvalidatedByPositiveFrame,
        CandidateDegradedBeforeSpeculative,
        CandidateDegradedAfterSpeculative,
        FinalizeSlotReady,
        FinalizeSlotTimedOut,
        FinalizeEmptyCapture,
        CancelDuringListeningAndHoldDecoder,
        SecureInterruptOnFinalize,
        HoldDecoderDisputedSeam,
        HoldDecoderWindowError,
    }

    let all_scenarios = [
        Scenario::SpeculativeCommitDirect,
        Scenario::SpeculativeInvalidatedByPositiveFrame,
        Scenario::CandidateDegradedBeforeSpeculative,
        Scenario::CandidateDegradedAfterSpeculative,
        Scenario::FinalizeSlotReady,
        Scenario::FinalizeSlotTimedOut,
        Scenario::FinalizeEmptyCapture,
        Scenario::CancelDuringListeningAndHoldDecoder,
        Scenario::SecureInterruptOnFinalize,
        Scenario::HoldDecoderDisputedSeam,
        Scenario::HoldDecoderWindowError,
    ];

    for (idx, scenario) in all_scenarios.iter().copied().enumerate() {
        let obs = Arc::new(Mutex::new(SharedObs::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let slot = EndpointTargetSlot::with_wait_timeout(Duration::from_millis(15));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let frozen = Arc::new(AtomicBool::new(false));
        let (tap_tx, tap_rx) = channel::<Vec<f32>>();
        let (sig_tx, sig_rx) = channel::<Signal>();

        match scenario {
            Scenario::SpeculativeCommitDirect => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: Some(Arc::clone(&obs)),
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                for _ in 0..5 {
                    tap_tx.send(vec![0.1; 512]).unwrap();
                }
                let confirming = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((true, false)),
                        Ok((true, false)),
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let candidate = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((false, false)),
                        Ok((false, false)),
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: false,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 5 * 512],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    Some(candidate),
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s1".into()),
                    || false,
                    || None,
                );
                match out {
                    Outcome::Speech {
                        early_transcript, ..
                    } => {
                        assert_eq!(early_transcript.as_deref(), Some("speculative ok"));
                        assert_eq!(slot.phase_name(), "Ready");
                        let mut g = obs.lock().unwrap();
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = true;
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = "DirectCaptured".into();
                        g.push("CommitVadEndpoint");
                        speculative_ok_count += 1;
                    }
                    _ => panic!("expected Outcome::Speech in scenario #{idx}"),
                }
            }
            Scenario::SpeculativeInvalidatedByPositiveFrame => {
                // Non-masked witness (Finding T): candidate stays false after frame 2 so
                // positive-frame invalidation in run_vad_core is the SOLE path clearing early_transcript!
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: Some(Arc::clone(&obs)),
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                for _ in 0..4 {
                    tap_tx.send(vec![0.1; 512]).unwrap();
                }
                let confirming = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((true, false)),
                        Ok((true, true)), // ONLY positive frame invalidates speculative!
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let candidate = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((false, false)), // triggers SpeculativeDecodeOk
                        Ok((false, false)), // stays false: no SpeechResumed, no candidate_detected==true!
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: false,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 4 * 512],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    Some(candidate),
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s2".into()),
                    || false,
                    || None,
                );
                match out {
                    Outcome::Speech {
                        early_transcript, ..
                    } => {
                        assert_eq!(
                            early_transcript, None,
                            "positive frame after speculative decode MUST invalidate early_transcript"
                        );
                        assert_eq!(calls.load(Ordering::Relaxed), 1);
                        let mut g = obs.lock().unwrap();
                        // Observed from actual production Outcome::Speech (early_transcript == None)!
                        g.has_early = false;
                        g.phase = "Speaking".into();
                        g.push("PositiveFrameInvalidates");
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = false;
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = "DirectCaptured".into();
                        g.push("CommitVadEndpoint");
                        speculative_ok_count += 1;
                        positive_invalidates_count += 1;
                    }
                    _ => panic!("expected Outcome::Speech in scenario #{idx}"),
                }
            }
            Scenario::CandidateDegradedBeforeSpeculative => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: Some(Arc::clone(&obs)),
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                for _ in 0..5 {
                    tap_tx.send(vec![0.1; 512]).unwrap();
                }
                let confirming = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((true, false)),
                        Ok((true, false)),
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let candidate = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Err(anyhow::anyhow!("candidate Core ML VAD failure")),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: false,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 5 * 512],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    Some(candidate),
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s3".into()),
                    || false,
                    || None,
                );
                match out {
                    Outcome::Speech {
                        early_transcript, ..
                    } => {
                        assert_eq!(early_transcript, None);
                        assert_eq!(calls.load(Ordering::Relaxed), 0);
                        let mut g = obs.lock().unwrap();
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = false;
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = "DirectCaptured".into();
                        g.push("CommitVadEndpoint");
                        degrade_count += 1;
                    }
                    _ => panic!("expected Outcome::Speech in scenario #{idx}"),
                }
            }
            Scenario::CandidateDegradedAfterSpeculative => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: Some(Arc::clone(&obs)),
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                for _ in 0..5 {
                    tap_tx.send(vec![0.1; 512]).unwrap();
                }
                let confirming = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((true, false)),
                        Ok((true, false)),
                        Ok((false, false)),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let candidate = ObservedVad {
                    steps: VecDeque::from([
                        Ok((true, true)),
                        Ok((false, false)), // speculative runs here
                        Err(anyhow::anyhow!("candidate degraded after speculative")),
                    ]),
                    detected: false,
                    positive: false,
                    is_confirming: false,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 5 * 512],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    Some(candidate),
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s4".into()),
                    || false,
                    || None,
                );
                match out {
                    Outcome::Speech {
                        early_transcript, ..
                    } => {
                        assert_eq!(early_transcript, None);
                        assert_eq!(calls.load(Ordering::Relaxed), 1);
                        let mut g = obs.lock().unwrap();
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = false;
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = "DirectCaptured".into();
                        g.push("CommitVadEndpoint");
                        degrade_count += 1;
                    }
                    _ => panic!("expected Outcome::Speech in scenario #{idx}"),
                }
            }
            Scenario::FinalizeSlotReady => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                slot.pin_edge_synchronously();
                {
                    let mut g = obs.lock().unwrap();
                    g.target_slot_phase = slot.phase_name().into();
                    g.push("PinEndpointTarget");
                }
                assert!(slot.begin_capturing_for_test());
                {
                    let mut g = obs.lock().unwrap();
                    g.target_slot_phase = slot.phase_name().into();
                    g.push("StartTargetCapture");
                }
                assert!(slot.finish_capturing_for_test(None));
                {
                    let mut g = obs.lock().unwrap();
                    g.target_slot_phase = slot.phase_name().into();
                    g.push("FinishTargetCapture");
                }
                sig_tx.send(Signal::Finalize).unwrap();
                let confirming = ObservedVad {
                    steps: VecDeque::new(),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 1024],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    None::<ObservedVad>,
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s5".into()),
                    || false,
                    || None,
                );
                assert!(matches!(out, Outcome::Speech { .. }));
                let mut g = obs.lock().unwrap();
                g.phase = "DoneSpeech".into();
                g.target_slot_phase = slot.phase_name().into();
                g.speech_target_outcome = "SlotReady".into();
                g.push("TriggerFinalizeSpeech");
            }
            Scenario::FinalizeSlotTimedOut => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                slot.pin_edge_synchronously();
                {
                    let mut g = obs.lock().unwrap();
                    g.target_slot_phase = slot.phase_name().into();
                    g.push("PinEndpointTarget");
                }
                // Enter Capturing and NEVER finish it -> real wait_timeout expires!
                assert!(slot.begin_capturing_for_test());
                {
                    let mut g = obs.lock().unwrap();
                    g.target_slot_phase = slot.phase_name().into();
                    g.push("StartTargetCapture");
                }
                sig_tx.send(Signal::Finalize).unwrap();
                let confirming = ObservedVad {
                    steps: VecDeque::new(),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 1024],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    None::<ObservedVad>,
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s6".into()),
                    || false,
                    || None,
                );
                match out {
                    Outcome::Speech { focus_target, .. } => {
                        assert!(focus_target.is_none(), "timed-out slot must fail closed with None target");
                        assert_eq!(slot.phase_name(), "Capturing");
                        let mut g = obs.lock().unwrap();
                        g.phase = "DoneSpeech".into();
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = "SlotTimedOut".into();
                        g.push("TriggerFinalizeTargetTimedOut");
                        slot_timeout_count += 1;
                    }
                    _ => panic!("expected Outcome::Speech with timed-out None target"),
                }
            }
            Scenario::FinalizeEmptyCapture => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                sig_tx.send(Signal::Finalize).unwrap();
                let confirming = ObservedVad {
                    steps: VecDeque::new(),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: Vec::new(),
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    None::<ObservedVad>,
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s7".into()),
                    || false,
                    || None,
                );
                assert!(
                    matches!(out, Outcome::Cancelled),
                    "Finalize on empty capture must produce Outcome::Cancelled"
                );
                assert_eq!(
                    slot.phase_name(),
                    "Unstarted",
                    "empty Finalize must leave EndpointTargetSlot Unstarted"
                );
                let mut g = obs.lock().unwrap();
                g.phase = "DoneCancelled".into();
                g.target_slot_phase = slot.phase_name().into();
                g.decoder_status = "Cancelled".into();
                g.push("TriggerFinalizeEmpty");
                empty_finalize_count += 1;
            }
            Scenario::CancelDuringListeningAndHoldDecoder => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                let dec_cancel = Arc::new(AtomicBool::new(false));
                let decoder = WindowDecoder::spawn(Arc::clone(&asr), Arc::clone(&dec_cancel)).unwrap();
                dec_cancel.store(true, Ordering::Release);
                decoder.submit(vec![0.1; 1600], 0.0, None, false);
                let summary = decoder.finish();
                assert_eq!(summary.status, DecoderStatus::Cancelled);
                assert_eq!(calls.load(Ordering::Relaxed), 0, "cancelled decoder must skip queued windows");

                sig_tx.send(Signal::Cancel).unwrap();
                let confirming = ObservedVad {
                    steps: VecDeque::new(),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 1024],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    None::<ObservedVad>,
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s8".into()),
                    || false,
                    || None,
                );
                assert!(matches!(out, Outcome::Cancelled));
                let mut g = obs.lock().unwrap();
                g.phase = "DoneCancelled".into();
                g.decoder_status = "Cancelled".into();
                g.push("SignalCancel");
                cancel_count += 1;
            }
            Scenario::SecureInterruptOnFinalize => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::new()),
                    calls: Arc::clone(&calls),
                })));
                sig_tx.send(Signal::Finalize).unwrap();
                let confirming = ObservedVad {
                    steps: VecDeque::new(),
                    detected: false,
                    positive: false,
                    is_confirming: true,
                    obs: Arc::clone(&obs),
                };
                let out = run_vad_core(
                    ObservedMemCapture {
                        samples: vec![0.1; 1024],
                        frozen: Arc::clone(&frozen),
                    },
                    confirming,
                    None::<ObservedVad>,
                    asr,
                    EndpointStrategy::Speculative,
                    90,
                    tap_rx,
                    sig_rx,
                    &slot,
                    &cancel_flag,
                    PhaseTimer::start(PhaseTimerMode::Bench, "s9".into()),
                    || true, // protected input active!
                    || None,
                );
                assert!(matches!(out, Outcome::SecureInterrupted));
                let mut g = obs.lock().unwrap();
                g.phase = "DoneSecure".into();
                g.decoder_status = "Cancelled".into();
                g.push("SecureInterrupt");
                secure_count += 1;
            }
            Scenario::HoldDecoderDisputedSeam => {
                // Window 1 ends with "alpha beta" inside [4.8, 5.5]; Window 2 starts at 4.5s
                // with completely disjoint words "gamma delta" in [4.8, 5.5] -> Disputed seam!
                // Window 3 (submitted as tail by production `finish_manual_generic`) MUST NOT
                // be decoded once status == AbandonedOnSeam, and `early_transcript` MUST be None!
                let w1 = (
                    Decoded {
                        text: "alpha beta".into(),
                        audio_seconds: 6.0,
                        decode_seconds: 0.01,
                    },
                    vec![
                        TokenSpan { text: "\u{2581}alpha".into(), start_s: 4.8, end_s: 5.0 },
                        TokenSpan { text: "\u{2581}beta".into(), start_s: 5.1, end_s: 5.5 },
                    ],
                );
                let w2 = (
                    Decoded {
                        text: "gamma delta zeta".into(),
                        audio_seconds: 3.0,
                        decode_seconds: 0.01,
                    },
                    vec![
                        TokenSpan { text: "\u{2581}gamma".into(), start_s: 0.3, end_s: 0.5 },
                        TokenSpan { text: "\u{2581}delta".into(), start_s: 0.6, end_s: 0.9 },
                        TokenSpan { text: "\u{2581}zeta".into(), start_s: 1.8, end_s: 2.1 },
                    ],
                );
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::from([Ok(w1), Ok(w2)])),
                    calls: Arc::clone(&calls),
                })));
                let decoder = WindowDecoder::spawn(asr, Arc::new(AtomicBool::new(false))).unwrap();
                decoder.submit(
                    vec![0.1; 1600],
                    0.0,
                    Some(SeamCut { reason: CutReason::Forced, left_end_s: 6.0 }),
                    false,
                );
                decoder.submit(
                    vec![0.1; 1600],
                    4.5,
                    Some(SeamCut { reason: CutReason::Forced, left_end_s: 9.0 }),
                    false,
                );
                let cfg = HoldWindowConfig {
                    enabled: true,
                    min_seconds: 6.0,
                    max_seconds: 6.0,
                };
                let planner = WindowPlanner::new(cfg, 512);
                let slot_before = slot.phase_name();
                let out = finish_manual_generic(
                    ObservedMemCapture {
                        samples: vec![0.1; 1600],
                        frozen: Arc::new(AtomicBool::new(false)),
                    },
                    PhaseTimer::start(PhaseTimerMode::Bench, format!("pbt-hold-dispute-{idx}")),
                    Some(HoldWindowing {
                        vad: ObservedVad {
                            steps: VecDeque::new(),
                            is_confirming: false,
                            detected: false,
                            positive: false,
                            obs: Arc::clone(&obs),
                        },
                        planner,
                        decoder,
                    }),
                    &slot,
                    || false,
                    || None,
                );
                assert_eq!(
                    calls.load(Ordering::Relaxed),
                    2,
                    "WindowDecoder must NOT decode tail window 3 after AbandonedOnSeam"
                );
                let mut g = obs.lock().unwrap();
                g.push("HoldWindowDecode");
                g.decoder_status = "AbandonedOnSeam".into();
                g.push("HoldSeamDisputed");
                match out {
                    Outcome::Speech { early_transcript, .. } => {
                        assert_eq!(early_transcript, None);
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = early_transcript.is_some();
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = if slot_before == "Unstarted" {
                            "DirectCaptured".into()
                        } else {
                            "SlotReady".into()
                        };
                    }
                    _ => panic!("expected Outcome::Speech from finish_manual_generic"),
                }
                g.push("TriggerFinalizeSpeech");
                hold_disputed_count += 1;
            }
            Scenario::HoldDecoderWindowError => {
                let asr = Arc::new(Asr::from_backend(Arc::new(ScriptedBackend {
                    meta: make_meta(),
                    speculative_obs: None,
                    window_replies: Mutex::new(VecDeque::from([
                        Err(anyhow::anyhow!("injected window decode failure")),
                    ])),
                    calls: Arc::clone(&calls),
                })));
                let decoder = WindowDecoder::spawn(asr, Arc::new(AtomicBool::new(false))).unwrap();
                decoder.submit(vec![0.1; 1600], 0.0, None, false);
                let cfg = HoldWindowConfig {
                    enabled: true,
                    min_seconds: 6.0,
                    max_seconds: 6.0,
                };
                let planner = WindowPlanner::new(cfg, 512);
                let slot_before = slot.phase_name();
                let out = finish_manual_generic(
                    ObservedMemCapture {
                        samples: vec![0.1; 1600],
                        frozen: Arc::new(AtomicBool::new(false)),
                    },
                    PhaseTimer::start(PhaseTimerMode::Bench, format!("pbt-hold-err-{idx}")),
                    Some(HoldWindowing {
                        vad: ObservedVad {
                            steps: VecDeque::new(),
                            is_confirming: false,
                            detected: false,
                            positive: false,
                            obs: Arc::clone(&obs),
                        },
                        planner,
                        decoder,
                    }),
                    &slot,
                    || false,
                    || None,
                );
                assert_eq!(
                    calls.load(Ordering::Relaxed),
                    1,
                    "WindowDecoder must NOT decode tail window 2 after Errored"
                );
                let mut g = obs.lock().unwrap();
                g.decoder_status = "Errored".into();
                g.push("HoldWindowErr");
                match out {
                    Outcome::Speech { early_transcript, .. } => {
                        assert_eq!(early_transcript, None);
                        g.phase = "DoneSpeech".into();
                        g.committed_with_early = early_transcript.is_some();
                        g.target_slot_phase = slot.phase_name().into();
                        g.speech_target_outcome = if slot_before == "Unstarted" {
                            "DirectCaptured".into()
                        } else {
                            "SlotReady".into()
                        };
                    }
                    _ => panic!("expected Outcome::Speech from finish_manual_generic"),
                }
                g.push("TriggerFinalizeSpeech");
                hold_err_count += 1;
            }
        }

        let trace = obs.lock().unwrap().trace.clone();
        assert_conforms(
            "docs/tla/StreamerLifecycle.tla",
            "docs/tla/StreamerLifecycle.cfg",
            &format!("production streamer scenario #{idx}"),
            &trace,
        );
    }

    assert!(speculative_ok_count >= 2, "must cover SpeculativeDecodeOk");
    assert!(positive_invalidates_count >= 1, "must cover PositiveFrameInvalidates");
    assert!(degrade_count >= 2, "must cover DegradeCandidateVad");
    assert!(slot_timeout_count >= 1, "must cover SlotTimedOut");
    assert!(empty_finalize_count >= 1, "must cover TriggerFinalizeEmpty");
    assert!(hold_disputed_count >= 1, "must cover HoldSeamDisputed");
    assert!(hold_err_count >= 1, "must cover HoldWindowErr");
    assert!(cancel_count >= 1, "must cover SignalCancel");
    assert!(secure_count >= 1, "must cover SecureInterrupt");
}

#[test]
fn audio_cutoff_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    let snapshot = |handle: &CaptureCutoffHandle,
                    cb_in_flight: bool,
                    accepted_chunks: usize,
                    cutoff_chunks: i64,
                    buffer_chunks: usize,
                    tap_chunks: usize,
                    resampler_has_audio: bool,
                    post_release_mutated_resampler: bool,
                    stream_stopped: bool,
                    flushed: bool| {
        json!({
            "frozen": handle.is_frozen(),
            "cbInFlight": cb_in_flight,
            "accepted": accepted_chunks,
            "cutoff": cutoff_chunks,
            "bufferLen": buffer_chunks,
            "tapLen": tap_chunks,
            "resamplerHasAudio": resampler_has_audio,
            "postReleaseMutatedResampler": post_release_mutated_resampler,
            "streamStopped": stream_stopped,
            "flushed": flushed
        })
    };

    // 1. Explicit deterministic mid-callback freeze interleaving on REAL CaptureSinks:
    //    chunk 1 via real forward_samples -> chunk 2 via real forward_samples_with_mid_hook
    //    running freeze_now() right after try_enter_callback() -> both pre-release chunks
    //    finish cleanly -> post-release callback rejected before resampler ->
    //    drain_stopped_sinks recovers exact 320 samples (2 real 160-sample chunks + flush tail)!
    {
        let cutoff = CaptureCutoffHandle::new();
        let (tap_tx, tap_rx) = channel::<Vec<f32>>();
        let sinks = CaptureSinks::new_for_test(48_000, 1, cutoff.clone(), tap_tx);
        let chunk_48k = vec![0.25_f32; 480]; // 10 ms at 48 kHz -> 160 samples at 16 kHz

        let mut trace = vec![json!({
            "state": snapshot(&cutoff, false, 0, -1, 0, 0, false, false, false, false)
        })];

        // Chunk 1 via real forward_samples before freeze:
        forward_samples(&sinks, &chunk_48k);
        let tap1 = tap_rx.try_recv().expect("chunk 1 must reach tap");
        assert!(!tap1.is_empty());
        trace.push(json!({
            "action": "CallbackEnter",
            "state": snapshot(&cutoff, true, 0, -1, 0, 0, true, false, false, false)
        }));
        trace.push(json!({
            "action": "CallbackFinish",
            "state": snapshot(&cutoff, false, 1, -1, 1, 1, true, false, false, false)
        }));

        // Chunk 2 via real forward_samples_with_mid_hook freezing mid-callback:
        let cutoff_for_hook = cutoff.clone();
        let mut mid_enter_snap = None;
        let mut mid_freeze_snap = None;
        forward_samples_with_mid_hook(&sinks, &chunk_48k, || {
            mid_enter_snap = Some(snapshot(&cutoff_for_hook, true, 1, -1, 1, 1, true, false, false, false));
            let _ = cutoff_for_hook.freeze_now();
            assert!(cutoff_for_hook.is_frozen());
            mid_freeze_snap = Some(snapshot(&cutoff_for_hook, true, 1, 1, 1, 1, true, false, false, false));
        });
        let tap2 = tap_rx.try_recv().expect("in-flight pre-release chunk 2 must finish to tap");
        assert!(!tap2.is_empty());
        assert!(cutoff.is_frozen());
        assert_eq!(cutoff.cutoff(), Some(tap1.len() + tap2.len()));
        trace.push(json!({ "action": "CallbackEnter", "state": mid_enter_snap.unwrap() }));
        trace.push(json!({ "action": "FreezeNow", "state": mid_freeze_snap.unwrap() }));
        trace.push(json!({
            "action": "CallbackFinish",
            "state": snapshot(&cutoff, false, 2, 2, 2, 2, true, false, false, false)
        }));

        // Post-release callback MUST be rejected BEFORE mutating resampler or emitting to tap!
        forward_samples(&sinks, &vec![-0.9_f32; 480]);
        let post_leaked_to_tap = tap_rx.try_recv().is_ok();
        assert!(!post_leaked_to_tap, "post-freeze chunk must never reach tap");
        trace.push(json!({
            "action": "CallbackEnter",
            "state": snapshot(&cutoff, false, 2, 2, 2, 2, true, post_leaked_to_tap, false, false)
        }));

        // Drain stopped sinks: real 48k->16k resampler flushes clean pre-release tail
        // for the 2 real resampled chunks = exact 320 samples, zero post-release contamination!
        let drained = drain_stopped_sinks(&sinks);
        assert_eq!(
            drained.len(),
            320,
            "frozen drain must recover exact 320 pre-release samples (tap {} + clean flush tail), never post-release audio",
            tap1.len() + tap2.len()
        );
        assert!(drained.len() > tap1.len() + tap2.len(), "clean pre-release flush tail must be appended");
        let observed_contaminated = drained.iter().any(|&s| s < -0.05);
        assert!(!observed_contaminated);
        trace.push(json!({
            "action": "StopCapture",
            "state": snapshot(&cutoff, false, 2, 2, 3, 2, true, observed_contaminated, true, true)
        }));

        assert_conforms(
            "docs/tla/AudioCaptureCutoff.tla",
            "docs/tla/AudioCaptureCutoff.cfg",
            "deterministic real 2-chunk mid-callback freeze + drain_stopped_sinks trace",
            &trace,
        );
    }

    // 1b. Deterministic 3-sample 48 kHz callback producing 0 tapped samples + 1 flushed sample (Finding T):
    {
        let cutoff = CaptureCutoffHandle::new();
        let (tap_tx, tap_rx) = channel::<Vec<f32>>();
        let sinks = CaptureSinks::new_for_test(48_000, 1, cutoff.clone(), tap_tx);

        let mut trace = vec![json!({
            "state": snapshot(&cutoff, false, 0, -1, 0, 0, false, false, false, false)
        })];
        forward_samples(&sinks, &[0.2, 0.2, 0.2]);
        assert!(
            tap_rx.try_recv().is_err(),
            "3 samples at 48 kHz emit 0 tapped 16 kHz samples before flush"
        );
        trace.push(json!({
            "action": "CallbackEnter",
            "state": snapshot(&cutoff, true, 0, -1, 0, 0, true, false, false, false)
        }));
        trace.push(json!({
            "action": "CallbackFinishEmpty",
            "state": snapshot(&cutoff, false, 0, -1, 0, 0, true, false, false, false)
        }));
        let drained = drain_stopped_sinks(&sinks);
        assert_eq!(drained.len(), 1, "3 samples at 48 kHz must flush 1 sample at 16 kHz");
        let observed_contaminated = drained.iter().any(|&s| s < -0.05);
        trace.push(json!({
            "action": "StopCapture",
            "state": snapshot(&cutoff, false, 0, -1, 1, 0, true, observed_contaminated, true, true)
        }));

        assert_conforms(
            "docs/tla/AudioCaptureCutoff.tla",
            "docs/tla/AudioCaptureCutoff.cfg",
            "deterministic 3-sample 48 kHz zero-tap + 1-flushed trace",
            &trace,
        );
    }

    // 2. 16 seeded traces driving REAL CaptureSinks + forward_samples + freeze_now + drain_stopped_sinks!
    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0xa076_1d64_78bd_642f));
        let cutoff = CaptureCutoffHandle::new();
        let (tap_tx, tap_rx) = channel::<Vec<f32>>();
        let sinks = CaptureSinks::new_for_test(48_000, 1, cutoff.clone(), tap_tx);
        let pre_chunk = vec![0.2_f32; 480];
        let post_chunk = vec![-0.9_f32; 480];

        let mut accepted_chunks: usize = 0;
        let mut cutoff_chunks: i64 = -1;
        let mut tap_samples_total: usize = 0;
        let mut resampler_has_audio = false;
        let mut stream_stopped = false;

        let mut trace = vec![json!({
            "state": snapshot(&cutoff, false, 0, -1, 0, 0, false, false, false, false)
        })];

        for _ in 0..16 {
            if stream_stopped {
                break;
            }
            let mut choices: Vec<&'static str> = Vec::new();
            if accepted_chunks < 4 {
                choices.push("Callback");
            }
            choices.push("FreezeNow");
            choices.push("StopCapture");

            let picked = choices[rng.range(choices.len())];
            match picked {
                "Callback" => {
                    let was_frozen = cutoff.is_frozen();
                    let audio = if was_frozen { &post_chunk } else { &pre_chunk };
                    forward_samples(&sinks, audio);
                    if was_frozen {
                        let post_leaked = tap_rx.try_recv().is_ok();
                        assert!(
                            !post_leaked,
                            "post-freeze forward_samples must not emit to tap"
                        );
                        trace.push(json!({
                            "action": "CallbackEnter",
                            "state": snapshot(
                                &cutoff,
                                false,
                                accepted_chunks,
                                cutoff_chunks,
                                accepted_chunks,
                                accepted_chunks,
                                resampler_has_audio,
                                post_leaked,
                                false,
                                false
                            )
                        }));
                    } else {
                        let emitted = tap_rx.try_recv().expect("unfrozen chunk must reach tap");
                        tap_samples_total += emitted.len();
                        resampler_has_audio = true;
                        trace.push(json!({
                            "action": "CallbackEnter",
                            "state": snapshot(
                                &cutoff,
                                true,
                                accepted_chunks,
                                cutoff_chunks,
                                accepted_chunks,
                                accepted_chunks,
                                true,
                                false,
                                false,
                                false
                            )
                        }));
                        accepted_chunks += 1;
                        trace.push(json!({
                            "action": "CallbackFinish",
                            "state": snapshot(
                                &cutoff,
                                false,
                                accepted_chunks,
                                cutoff_chunks,
                                accepted_chunks,
                                accepted_chunks,
                                true,
                                false,
                                false,
                                false
                            )
                        }));
                    }
                }
                "FreezeNow" => {
                    let was_frozen = cutoff.is_frozen();
                    let limit_samples = cutoff.freeze_now();
                    assert_eq!(limit_samples, tap_samples_total);
                    if !was_frozen {
                        cutoff_chunks = accepted_chunks as i64;
                    }
                    trace.push(json!({
                        "action": "FreezeNow",
                        "state": snapshot(
                            &cutoff,
                            false,
                            accepted_chunks,
                            cutoff_chunks,
                            accepted_chunks,
                            accepted_chunks,
                            resampler_has_audio,
                            false,
                            false,
                            false
                        )
                    }));
                }
                "StopCapture" => {
                    stream_stopped = true;
                    let drained = drain_stopped_sinks(&sinks);
                    // Exact 16 kHz length: accepted_chunks * 160 samples (pre-release only!).
                    assert_eq!(
                        drained.len(),
                        accepted_chunks * 160,
                        "seed {seed}: drained len must equal exact accepted_chunks*160 ({}), got {}",
                        accepted_chunks * 160,
                        drained.len()
                    );
                    let observed_contaminated = drained.iter().any(|&s| s < -0.05);
                    assert!(
                        !observed_contaminated,
                        "seed {seed}: post-freeze -0.9 audio must never contaminate drained buffer"
                    );
                    let tail_chunks = usize::from(drained.len() > tap_samples_total);
                    assert_eq!(tail_chunks, usize::from(resampler_has_audio));
                    trace.push(json!({
                        "action": "StopCapture",
                        "state": snapshot(
                            &cutoff,
                            false,
                            accepted_chunks,
                            cutoff_chunks,
                            accepted_chunks + tail_chunks,
                            accepted_chunks,
                            resampler_has_audio,
                            observed_contaminated,
                            true,
                            true
                        )
                    }));
                }
                _ => unreachable!(),
            }
        }

        assert_conforms(
            "docs/tla/AudioCaptureCutoff.tla",
            "docs/tla/AudioCaptureCutoff.cfg",
            &format!("seed {seed} real audio cutoff trace"),
            &trace,
        );
    }
}

#[test]
fn worker_ipc_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    let phase_str = |p: WorkerPhase| match p {
        WorkerPhase::AwaitingReady => "AwaitingReady",
        WorkerPhase::Ready => "Ready",
        WorkerPhase::ShuttingDown => "ShuttingDown",
        WorkerPhase::Terminated => "Terminated",
    };

    // Non-destructive OS kernel child probe using POSIX `waitid(..., WNOWAIT)`:
    // returns `(child_alive, reaped)` directly from the kernel without reaping
    // the child process or deriving liveness from `WorkerPhase` (Finding T).
    let probe_child_os = |pid: u32| -> (bool, bool) {
        // SAFETY: `libc::siginfo_t` is a plain C struct valid when zero-initialized
        // before passing as an out-parameter to `waitid`.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is valid writable storage and `WNOWAIT` inspects child
        // status without reaping or altering ownership.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ECHILD) {
            (false, true)
        } else if rc == 0 && info.si_pid == 0 {
            (true, false)
        } else {
            (false, false)
        }
    };

    let is_reaped_os = |pid: u32| -> bool { probe_child_os(pid).1 };

    let spawn_perl = |script: &str| -> WorkerProcess {
        let mut child = Command::new("/usr/bin/perl")
            .args(["-e", &format!("$|=1; alarm 5; {script}")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn fake perl worker");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        WorkerProcess::new(child, stdin, stdout).expect("construct WorkerProcess")
    };

    // Real perl worker script supporting ready, PRKV vocabulary, PRKT decode
    // (selecting normal ok vs missing-text protocol error vs stall via audio[0]).
    const INTERACTIVE_WORKER: &str = r#"
        sub exact {
            my ($n) = @_;
            my $out = '';
            while (length($out) < $n) {
                my $r = read(STDIN, my $p, $n - length($out));
                return undef unless $r;
                $out .= $p;
            }
            return $out;
        }
        sub frame { my $s = shift; print pack('V', length($s)), $s; }
        frame('{"kind":"ready","ok":true,"load_seconds":0.01}');
        while (defined(my $hdr = exact(16))) {
            my ($magic, $ver, $a, $b) = unpack('a4VVV', $hdr);
            if ($magic eq 'PRKV') {
                defined(exact($a)) or last;
                frame('{"kind":"vocabulary","ok":true,"vocabulary_accepted":1}');
            } elsif ($magic eq 'PRKT') {
                my $pcm = exact($b * 4);
                defined($pcm) or last;
                my $first = unpack('f<', substr($pcm, 0, 4));
                if ($first > 0.5) {
                    frame('{"kind":"result","ok":true,"decode_seconds":0.01}');
                } elsif ($first < -0.5) {
                    sleep 10;
                } else {
                    frame('{"kind":"result","ok":true,"text":"hello","decode_seconds":0.01}');
                }
            } else {
                last;
            }
        }
    "#;

    let observe_process = |proc_opt: &Option<WorkerProcess>,
                           last_pid: u32,
                           desynced: bool,
                           respawns: u64,
                           last_io_phase: &str| {
        match proc_opt {
            Some(p) => {
                let phase = p.phase();
                let open = p.has_open_pipes();
                let (alive, reaped) = probe_child_os(p.last_pid());
                if phase == WorkerPhase::Terminated {
                    assert!(
                        reaped,
                        "Terminated WorkerProcess pid {} must be reaped in OS",
                        p.last_pid()
                    );
                }
                json!({
                    "phase": phase_str(phase),
                    "childAlive": alive,
                    "pipesOpen": open,
                    "reaped": reaped,
                    "desynced": desynced,
                    "respawns": respawns,
                    "lastIoPhase": last_io_phase
                })
            }
            None => {
                let (alive, reaped) = probe_child_os(last_pid);
                assert!(
                    reaped && !alive,
                    "dropped WorkerProcess pid {last_pid} must be reaped in OS"
                );
                json!({
                    "phase": "Terminated",
                    "childAlive": alive,
                    "pipesOpen": false,
                    "reaped": reaped,
                    "desynced": desynced,
                    "respawns": respawns,
                    "lastIoPhase": last_io_phase
                })
            }
        }
    };

    // 1. Deterministic PipeSetupErr trace: injected fcntl failure AFTER WorkerProcess
    //    construction MUST kill and reap the real OS child immediately via Drop.
    {
        let mut child = Command::new("/usr/bin/perl")
            .args(["-e", "$|=1; sleep 10;"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn child for PipeSetupErr");
        let pid = child.id();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut trace = vec![json!({
            "state": {
                "phase": "AwaitingReady",
                "childAlive": true,
                "pipesOpen": true,
                "reaped": false,
                "desynced": false,
                "respawns": 0,
                "lastIoPhase": "none"
            }
        })];
        let err = WorkerProcess::new_with_nonblocking_fn(child, stdin, stdout, |_| {
            Err(std::io::Error::other("injected fcntl O_NONBLOCK failure"))
        })
        .err()
        .expect("pipe setup must fail");
        assert!(err.to_string().contains("injected fcntl"));
        assert!(
            is_reaped_os(pid),
            "PipeSetupErr must kill and reap child pid {pid} immediately via WorkerProcess::drop"
        );
        trace.push(json!({
            "action": "PipeSetupErr",
            "state": {
                "phase": "Terminated",
                "childAlive": false,
                "pipesOpen": false,
                "reaped": true,
                "desynced": false,
                "respawns": 0,
                "lastIoPhase": "none"
            }
        }));
        assert_conforms(
            "docs/tla/WorkerIpcLifecycle.tla",
            "docs/tla/WorkerIpcLifecycle.cfg",
            "deterministic real PipeSetupErr reap trace",
            &trace,
        );
    }

    // 2. Deterministic full real-process lifecycle covering ReadyOk -> VocabOk -> DecodeOk ->
    //    TransactionProtocolErr (missing text inside decode_transaction!) -> Respawn ->
    //    ReadyOk -> TransactionTimeoutOrIoErr (cancelled via cancel_flag!) -> Respawn ->
    //    ReadyOk -> RequestShutdown -> DropReap!
    {
        let mut proc_opt = Some(spawn_perl(INTERACTIVE_WORKER));
        let mut last_pid = proc_opt.as_ref().unwrap().last_pid();
        let mut desynced = false;
        let mut respawns = 0_u64;
        let mut last_io = "none";

        let mut trace = vec![json!({
            "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io)
        })];

        // ReadyOk
        proc_opt
            .as_mut()
            .unwrap()
            .transaction(Duration::from_secs(2), WorkerProcess::read_ready)
            .expect("ready ok");
        last_io = "AwaitingReady";
        trace.push(json!({ "action": "ReadyOk", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        // VocabOk
        proc_opt
            .as_mut()
            .unwrap()
            .transaction(Duration::from_secs(2), |p, dl| {
                p.set_vocabulary(&["Parakeet".into()], 2.0, dl)
            })
            .expect("vocab ok");
        last_io = "Ready";
        trace.push(json!({ "action": "VocabOk", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        // DecodeOk (sample 0.0 -> valid text + decode_seconds)
        let (text, _, _, _) = proc_opt
            .as_mut()
            .unwrap()
            .decode_transaction(&[0.0, 0.1], 16_000, 2, Duration::from_secs(2), None)
            .expect("decode ok");
        assert_eq!(text, "hello");
        trace.push(json!({ "action": "DecodeOk", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        // TransactionProtocolErr (sample 1.0 -> omits mandatory `text`, MUST terminate & reap inside transaction!)
        let proto_err = proc_opt
            .as_mut()
            .unwrap()
            .decode_transaction(&[1.0, 0.0], 16_000, 2, Duration::from_secs(2), None)
            .unwrap_err();
        assert!(proto_err.to_string().contains("omitted text"));
        desynced = true;
        trace.push(json!({ "action": "TransactionProtocolErr", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        // Respawn #1 -> ReadyOk -> TransactionTimeoutOrIoErr via cooperative cancel_flag
        proc_opt = Some(spawn_perl(INTERACTIVE_WORKER));
        last_pid = proc_opt.as_ref().unwrap().last_pid();
        desynced = false;
        respawns += 1;
        trace.push(json!({ "action": "Respawn", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        proc_opt
            .as_mut()
            .unwrap()
            .transaction(Duration::from_secs(2), WorkerProcess::read_ready)
            .expect("ready ok 2");
        last_io = "AwaitingReady";
        trace.push(json!({ "action": "ReadyOk", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            cancel_bg.store(true, Ordering::Release);
        });
        let cancel_err = proc_opt
            .as_mut()
            .unwrap()
            .decode_transaction(&[-1.0, 0.0], 16_000, 2, Duration::from_secs(10), Some(&cancel))
            .unwrap_err();
        killer.join().unwrap();
        assert!(
            format!("{cancel_err:#}").contains("cancelled"),
            "expected cancellation error in chain, got: {cancel_err:#}"
        );
        last_io = "Ready";
        trace.push(json!({ "action": "TransactionTimeoutOrIoErr", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        // Respawn #2 -> ReadyOk -> RequestShutdown -> DropReap
        proc_opt = Some(spawn_perl(INTERACTIVE_WORKER));
        last_pid = proc_opt.as_ref().unwrap().last_pid();
        desynced = false;
        respawns += 1;
        trace.push(json!({ "action": "Respawn", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        proc_opt
            .as_mut()
            .unwrap()
            .transaction(Duration::from_secs(2), WorkerProcess::read_ready)
            .expect("ready ok 3");
        last_io = "AwaitingReady";
        trace.push(json!({ "action": "ReadyOk", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        proc_opt.as_mut().unwrap().request_shutdown();
        trace.push(json!({ "action": "RequestShutdown", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        drop(proc_opt.take());
        trace.push(json!({ "action": "DropReap", "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io) }));

        assert_conforms(
            "docs/tla/WorkerIpcLifecycle.tla",
            "docs/tla/WorkerIpcLifecycle.cfg",
            "deterministic real WorkerProcess full lifecycle trace",
            &trace,
        );
    }

    // 3. 8 seeded randomized traces driving REAL WorkerProcess child processes!
    for seed in 1_u64..=8 {
        let mut rng = Rng64(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let start_bad_ready = rng.range(4) == 0;
        let script_for = |bad_ready: bool| {
            if bad_ready {
                r#"my $s='{"kind":"ready","ok":false,"error":"bad"}'; print pack('V',length($s)),$s;"#
            } else {
                INTERACTIVE_WORKER
            }
        };
        let mut proc_opt = Some(spawn_perl(script_for(start_bad_ready)));
        let mut bad_ready = start_bad_ready;
        let mut last_pid = proc_opt.as_ref().unwrap().last_pid();
        let mut desynced = false;
        let mut respawns: u64 = 0;
        let mut last_io = "none";

        let mut trace = vec![json!({
            "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io)
        })];

        for _ in 0..10 {
            let phase = proc_opt
                .as_ref()
                .map_or(WorkerPhase::Terminated, WorkerProcess::phase);
            let mut choices: Vec<&'static str> = Vec::new();
            match phase {
                WorkerPhase::AwaitingReady => {
                    if bad_ready {
                        choices.push("ReadyErr");
                    } else {
                        choices.push("ReadyOk");
                    }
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
                "ReadyOk" => {
                    proc_opt
                        .as_mut()
                        .unwrap()
                        .transaction(Duration::from_secs(2), WorkerProcess::read_ready)
                        .expect("ready ok");
                    last_io = "AwaitingReady";
                }
                "ReadyErr" => {
                    assert!(proc_opt
                        .as_mut()
                        .unwrap()
                        .transaction(Duration::from_secs(2), WorkerProcess::read_ready)
                        .is_err());
                    last_io = "AwaitingReady";
                }
                "VocabOk" => {
                    proc_opt
                        .as_mut()
                        .unwrap()
                        .transaction(Duration::from_secs(2), |p, dl| {
                            p.set_vocabulary(&["Parakeet".into()], 2.0, dl)
                        })
                        .expect("vocab ok");
                    last_io = "Ready";
                }
                "DecodeOk" => {
                    let (t, _, _, _) = proc_opt
                        .as_mut()
                        .unwrap()
                        .decode_transaction(&[0.0, 0.2], 16_000, 2, Duration::from_secs(2), None)
                        .expect("decode ok");
                    assert_eq!(t, "hello");
                    last_io = "Ready";
                }
                "TransactionProtocolErr" => {
                    assert!(proc_opt
                        .as_mut()
                        .unwrap()
                        .decode_transaction(&[1.0, 0.0], 16_000, 2, Duration::from_secs(2), None)
                        .is_err());
                    desynced = true;
                    last_io = "Ready";
                }
                "TransactionTimeoutOrIoErr" => {
                    assert!(proc_opt
                        .as_mut()
                        .unwrap()
                        .decode_transaction(
                            &[-1.0, 0.0],
                            16_000,
                            2,
                            Duration::from_millis(60),
                            None
                        )
                        .is_err());
                    last_io = "Ready";
                }
                "RequestShutdown" => {
                    proc_opt.as_mut().unwrap().request_shutdown();
                }
                "DropReap" => {
                    drop(proc_opt.take());
                }
                "Respawn" => {
                    bad_ready = rng.range(4) == 0;
                    proc_opt = Some(spawn_perl(script_for(bad_ready)));
                    last_pid = proc_opt.as_ref().unwrap().last_pid();
                    desynced = false;
                    respawns += 1;
                }
                _ => unreachable!(),
            }
            trace.push(json!({
                "action": action,
                "state": observe_process(&proc_opt, last_pid, desynced, respawns, last_io)
            }));
        }

        assert_conforms(
            "docs/tla/WorkerIpcLifecycle.tla",
            "docs/tla/WorkerIpcLifecycle.cfg",
            &format!("seed {seed} real WorkerProcess trace"),
            &trace,
        );
    }
}

#[test]
fn recognizer_randomized_traces_conform_to_tla_spec() {
    assert_everystate_available();

    let phase_str = |p: RecognizerPhaseName| match p {
        RecognizerPhaseName::Booting => "Booting",
        RecognizerPhaseName::BootFailed => "BootFailed",
        RecognizerPhaseName::Ready => "Ready",
        RecognizerPhaseName::Reloading => "Reloading",
    };
    let dict_phase_str = |s: DictationState| match s {
        DictationState::ModelLoading => "ModelLoading",
        DictationState::Idle => "Idle",
        DictationState::Listening | DictationState::Transcribing | DictationState::Rewriting => {
            "Busy"
        }
    };
    let snapshot = |fsm: &RecognizerFsm<u64, u64>,
                    dict: &DictationFsm,
                    disk_rev: u64,
                    attempt_rev: u64,
                    attempt_gen: u64,
                    reload_ticket: &str| {
        let loaded_rev = fsm.snapshot().map_or(99, |l| l.inputs);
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
            "dictationPhase": dict_phase_str(dict.state()),
            "reloadDeferred": dict.reload_deferred(),
            "reloadTicket": reload_ticket
        })
    };

    // Deterministic cross-machine trace covering split two-lock intermediate
    // `(Ready, ModelLoading)` states + BootOkUnbiasedFallback + Finding D.
    {
        let rec: RecognizerFsm<u64, u64> = RecognizerFsm::new();
        let dict = DictationFsm::new();
        let mut disk_rev = 1_u64;
        let mut trace = vec![json!({ "state": snapshot(&rec, &dict, disk_rev, 0, 0, "none") })];

        // Step 1 of boot completion: Recognizer becomes Ready while DictationFsm is still ModelLoading.
        assert!(rec
            .finish_boot_ok(
                LoadedRecognizer {
                    asr: 1,
                    inputs: 0,
                    buckets: Some(vec![8]),
                    terms: vec![],
                },
                Some((1, 0)),
            )
            .is_none());
        trace.push(json!({
            "action": "BootOkUnbiasedFallback",
            "state": snapshot(&rec, &dict, disk_rev, 0, 0, "finishing")
        }));
        // Step 2: DictationFsm transitions ModelLoading -> Idle.
        dict.set_state(DictationState::Idle);
        trace.push(json!({
            "action": "CompleteReloadToIdle",
            "state": snapshot(&rec, &dict, disk_rev, 0, 0, "none")
        }));
        assert_eq!(rec.check_reload(&disk_rev), ReloadCheck::CooldownBlocked);

        // User edits vocabulary -> rev 2 -> split ClaimReloadStart -> EnterReloading!
        disk_rev = 2;
        trace.push(json!({ "action": "EditDiskRev", "state": snapshot(&rec, &dict, disk_rev, 0, 0, "none") }));

        let ReloadCheck::Needed { current_gen, .. } = rec.check_reload(&disk_rev) else {
            panic!("expected reload needed after edit");
        };
        assert!(dict.claim_model_reload_or_defer());
        trace.push(json!({ "action": "ClaimReloadStart", "state": snapshot(&rec, &dict, disk_rev, 0, 0, "starting") }));
        assert!(rec.begin_reload(disk_rev, current_gen).is_some());
        trace.push(json!({ "action": "EnterReloading", "state": snapshot(&rec, &dict, disk_rev, 2, 0, "none") }));

        // Save during active reload -> SupersededWhileReloading -> defer_model_reload_if_busy!
        let _ = rec.note_settings_saved();
        trace.push(json!({ "action": "NoteSettingsSaved", "state": snapshot(&rec, &dict, disk_rev, 2, 0, "none") }));
        assert_eq!(
            rec.check_reload(&disk_rev),
            ReloadCheck::SupersededWhileReloading
        );
        assert!(dict.defer_model_reload_if_busy());
        trace.push(json!({ "action": "CheckWhileReloading", "state": snapshot(&rec, &dict, disk_rev, 2, 0, "none") }));

        // Reload completes in two steps: Recognizer Ready first (while ModelLoading), then Dictation Idle.
        assert!(rec
            .finish_reload_ok(LoadedRecognizer {
                asr: 2,
                inputs: 2,
                buckets: Some(vec![8]),
                terms: vec!["v2".into()],
            })
            .is_some());
        trace.push(json!({ "action": "FinishReloadOk", "state": snapshot(&rec, &dict, disk_rev, 0, 0, "finishing") }));
        dict.set_state(DictationState::Idle);
        trace.push(json!({ "action": "CompleteReloadToIdle", "state": snapshot(&rec, &dict, disk_rev, 0, 0, "none") }));

        assert!(dict.take_deferred_reload());
        trace.push(json!({ "action": "ClearDeferredAtIdle", "state": snapshot(&rec, &dict, disk_rev, 0, 0, "none") }));

        assert_conforms(
            "docs/tla/RecognizerLifecycle.tla",
            "docs/tla/RecognizerLifecycle.cfg",
            "deterministic split two-lock BootOkUnbiasedFallback + Finding D trace",
            &trace,
        );
    }

    for seed in 1_u64..=16 {
        let mut rng = Rng64(seed.wrapping_mul(0x94d0_49bb_1331_11eb));
        let fsm: RecognizerFsm<u64, u64> = RecognizerFsm::new();
        let dict = DictationFsm::new();
        let mut disk_rev: u64 = 1;
        let mut attempt_rev: u64 = 0;
        let mut attempt_gen: u64 = 0;
        let mut planned_gen: u64 = 0;
        let mut active_reload_id: u64 = 0;
        let mut next_asr: u64 = 1;
        let mut reload_ticket: &'static str = "none";

        let mut trace = vec![json!({
            "state": snapshot(&fsm, &dict, disk_rev, attempt_rev, attempt_gen, reload_ticket)
        })];

        for _ in 0..36 {
            let mut choices: Vec<&'static str> = Vec::new();
            match fsm.phase() {
                RecognizerPhaseName::Booting => {
                    choices.push("BootOk");
                    choices.push("BootOkUnbiasedFallback");
                    choices.push("BootFailed");
                }
                RecognizerPhaseName::BootFailed => {}
                RecognizerPhaseName::Ready => match reload_ticket {
                    "starting" => {
                        choices.push("EnterReloading");
                    }
                    "finishing" => {
                        choices.push("CompleteReloadToIdle");
                    }
                    _ => {
                        if dict.state() == DictationState::Idle {
                            choices.push("DictationStartBusy");
                            if matches!(fsm.check_reload(&disk_rev), ReloadCheck::Needed { .. }) {
                                choices.push("ClaimReloadStart");
                            }
                            if dict.reload_deferred() {
                                choices.push("ClearDeferredAtIdle");
                            }
                        } else if dict.state() == DictationState::Listening {
                            choices.push("DictationFinishBusy");
                            if matches!(fsm.check_reload(&disk_rev), ReloadCheck::Needed { .. }) {
                                choices.push("DeferReloadWhileDictationBusy");
                            }
                        }
                    }
                },
                RecognizerPhaseName::Reloading => {
                    choices.push("CheckWhileReloading");
                    choices.push("FinishReloadOk");
                    choices.push("FinishReloadErr");
                    choices.push("AbortReloadPanic");
                }
            }
            if disk_rev < 2 && reload_ticket != "starting" {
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
                    assert!(fsm
                        .finish_boot_ok(
                            LoadedRecognizer {
                                asr,
                                inputs: disk_rev,
                                buckets: Some(vec![8]),
                                terms: vec![format!("rev-{disk_rev}")],
                            },
                            None,
                        )
                        .is_none());
                    reload_ticket = "finishing";
                }
                "BootOkUnbiasedFallback" => {
                    let asr = next_asr;
                    next_asr += 1;
                    let gen = fsm.save_generation();
                    assert!(fsm
                        .finish_boot_ok(
                            LoadedRecognizer {
                                asr,
                                inputs: 0,
                                buckets: Some(vec![8]),
                                terms: vec![],
                            },
                            Some((disk_rev, gen)),
                        )
                        .is_none());
                    reload_ticket = "finishing";
                }
                "BootFailed" => {
                    fsm.finish_boot_failed();
                }
                "DictationStartBusy" => {
                    assert!(matches!(
                        dict.on_press_tap(),
                        TapPressOutcome::ClaimedListening
                    ));
                }
                "DictationFinishBusy" => {
                    let _ = dict.finish_session_checked(DictationState::Idle, DictationState::Idle);
                }
                "EditDiskRev" => {
                    disk_rev += 1;
                }
                "NoteSettingsSaved" => {
                    let _ = fsm.note_settings_saved();
                }
                "ClaimReloadStart" => {
                    let ReloadCheck::Needed { current_gen, .. } = fsm.check_reload(&disk_rev)
                    else {
                        panic!("expected Needed");
                    };
                    planned_gen = current_gen;
                    assert!(dict.claim_model_reload_or_defer());
                    reload_ticket = "starting";
                }
                "EnterReloading" => {
                    let reload_id = fsm
                        .begin_reload(disk_rev, planned_gen)
                        .expect("begin_reload must succeed");
                    active_reload_id = reload_id;
                    attempt_rev = disk_rev;
                    attempt_gen = planned_gen;
                    reload_ticket = "none";
                }
                "DeferReloadWhileDictationBusy" => {
                    assert!(matches!(fsm.check_reload(&disk_rev), ReloadCheck::Needed { .. }));
                    assert!(dict.defer_model_reload_if_busy());
                }
                "CheckWhileReloading" => match fsm.check_reload(&disk_rev) {
                    ReloadCheck::AlreadyReloadingCurrent => {
                        assert!(attempt_rev == disk_rev && attempt_gen == fsm.save_generation());
                    }
                    ReloadCheck::SupersededWhileReloading => {
                        assert!(attempt_rev != disk_rev || attempt_gen != fsm.save_generation());
                        let _ = dict.defer_model_reload_if_busy();
                    }
                    other => panic!("unexpected ReloadCheck while Reloading: {other:?}"),
                },
                "FinishReloadOk" => {
                    let asr = next_asr;
                    next_asr += 1;
                    assert!(fsm
                        .finish_reload_ok(LoadedRecognizer {
                            asr,
                            inputs: attempt_rev,
                            buckets: Some(vec![8]),
                            terms: vec![format!("rev-{attempt_rev}")],
                        })
                        .is_some());
                    attempt_rev = 0;
                    attempt_gen = 0;
                    reload_ticket = "finishing";
                }
                "FinishReloadErr" => {
                    fsm.finish_reload_err();
                    attempt_rev = 0;
                    attempt_gen = 0;
                    reload_ticket = "finishing";
                }
                "AbortReloadPanic" => {
                    assert!(fsm.abort_reload_panic_for(active_reload_id));
                    active_reload_id = 0;
                    attempt_rev = 0;
                    attempt_gen = 0;
                    reload_ticket = "finishing";
                }
                "CompleteReloadToIdle" => {
                    dict.set_state(DictationState::Idle);
                    reload_ticket = "none";
                }
                "ClearDeferredAtIdle" => {
                    assert!(dict.take_deferred_reload());
                }
                _ => unreachable!(),
            }

            trace.push(json!({
                "action": action,
                "state": snapshot(&fsm, &dict, disk_rev, attempt_rev, attempt_gen, reload_ticket)
            }));
        }

        assert_conforms(
            "docs/tla/RecognizerLifecycle.tla",
            "docs/tla/RecognizerLifecycle.cfg",
            &format!("seed {seed} recognizer + dictation cross-machine trace"),
            &trace,
        );
    }
}
