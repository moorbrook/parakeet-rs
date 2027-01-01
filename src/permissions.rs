//! Native macOS TCC permission state, onboarding, and recovery.
//!
//! This follows ZoomItForMac's useful permission architecture: querying state
//! is separate from requesting it, the app stays alive while permissions are
//! missing, a menu command always exposes current status, and returning from
//! System Settings refreshes the dialog. Unlike the old startup preflight, no
//! permission is requested merely because the process launched.
//!
//! Parakeet needs three TCC services:
//!
//! - **Input Monitoring** for the global `CGEventTap`. It is the only grant
//!   needed at launch, because without it the configured global hotkey cannot
//!   work. The menu remains usable without it.
//! - **Microphone** when the user first asks to dictate.
//! - **Accessibility** when dictation needs to deliver text with
//!   `CGEventPost`. We ask before recording so a completed transcript is not
//!   surprised by a delivery prompt.
//!
//! AVFoundation exposes microphone's full four-state authorization model.
//! CoreGraphics and Accessibility expose only granted/not-granted preflights,
//! so their UI truthfully says "Not granted" rather than inventing a denied vs
//! not-determined distinction macOS does not publish.

use std::cell::RefCell;

use block2::RcBlock;
use objc2::class;
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::Bool;
use objc2::MainThreadOnly;
use objc2_app_kit::{NSAlert, NSAlertStyle, NSApplication, NSView, NSWorkspace};
use objc2_foundation::{
    MainThreadMarker, NSDictionary, NSNumber, NSPoint, NSRect, NSSize, NSString, NSURL,
};

unsafe extern "C" {
    /// `<CoreGraphics/CGEventSource.h>`.
    fn CGPreflightListenEventAccess() -> bool;
    /// Requests/registers Input Monitoring. The user's decision is external to
    /// this call and an event tap created before the grant needs a relaunch.
    fn CGRequestListenEventAccess() -> bool;
    /// `<ApplicationServices/HIServices/AXUIElement.h>`.
    fn AXIsProcessTrustedWithOptions(options: *const NSDictionary<NSString, NSNumber>) -> bool;
    static kAXTrustedCheckOptionPrompt: *const NSString;
}

const GENERIC_PRIVACY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Permission {
    InputMonitoring,
    Microphone,
    Accessibility,
}

impl Permission {
    pub const ALL: [Self; 3] = [Self::InputMonitoring, Self::Microphone, Self::Accessibility];

    pub fn label(self) -> &'static str {
        match self {
            Self::InputMonitoring => "Input Monitoring",
            Self::Microphone => "Microphone",
            Self::Accessibility => "Accessibility",
        }
    }

    pub fn purpose(self) -> &'static str {
        match self {
            Self::InputMonitoring => "detect the global dictation hotkey",
            Self::Microphone => "record speech while a dictation is active",
            Self::Accessibility => "type the finished transcript into the focused app",
        }
    }

    pub fn settings_url(self) -> &'static str {
        match self {
            Self::InputMonitoring => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
            }
            Self::Microphone => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            Self::Accessibility => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionStatus {
    Granted,
    NotDetermined,
    Denied,
    Restricted,
    /// The underlying API exposes only a Boolean preflight.
    NotGranted,
}

impl PermissionStatus {
    pub fn is_granted(self) -> bool {
        self == Self::Granted
    }

    fn description(self) -> &'static str {
        match self {
            Self::Granted => "Granted",
            Self::NotDetermined => "Not requested",
            Self::Denied => "Denied — open System Settings to recover",
            Self::Restricted => "Restricted — managed by macOS or device policy",
            Self::NotGranted => "Not granted — request it or open System Settings",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermissionState {
    pub input_monitoring: PermissionStatus,
    pub microphone: PermissionStatus,
    pub accessibility: PermissionStatus,
}

impl PermissionState {
    pub fn status(self, permission: Permission) -> PermissionStatus {
        match permission {
            Permission::InputMonitoring => self.input_monitoring,
            Permission::Microphone => self.microphone,
            Permission::Accessibility => self.accessibility,
        }
    }
}

/// State-query seam matching ZoomItForMac's `PermissionService`. UI policy and
/// tests consume a snapshot rather than reaching into TCC calls themselves.
pub trait PermissionService {
    fn current_state(&self) -> PermissionState;
}

pub struct SystemPermissionService;

impl PermissionService for SystemPermissionService {
    fn current_state(&self) -> PermissionState {
        PermissionState {
            input_monitoring: if input_monitoring_granted() {
                PermissionStatus::Granted
            } else {
                PermissionStatus::NotGranted
            },
            microphone: microphone_status(),
            accessibility: if accessibility_granted() {
                PermissionStatus::Granted
            } else {
                PermissionStatus::NotGranted
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionAction {
    Request,
    OpenSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DashboardScope {
    Startup,
    Dictation,
    #[default]
    All,
}

fn visible_permissions(scope: DashboardScope, state: PermissionState) -> Vec<Permission> {
    match scope {
        DashboardScope::Startup => vec![Permission::InputMonitoring],
        DashboardScope::Dictation => [Permission::Microphone, Permission::Accessibility]
            .into_iter()
            .filter(|permission| !state.status(*permission).is_granted())
            .collect(),
        DashboardScope::All => Permission::ALL.to_vec(),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct DashboardModel {
    pub detail: String,
    pub permissions: Vec<Permission>,
}

fn dashboard_model(
    scope: DashboardScope,
    state: PermissionState,
    input_needs_relaunch: bool,
) -> DashboardModel {
    let permissions = visible_permissions(scope, state);
    let mut detail = String::new();
    for permission in &permissions {
        let status = state.status(*permission);
        detail.push_str(&format!(
            "{}: {}\n  Used to {}.\n",
            permission.label(),
            status.description(),
            permission.purpose(),
        ));
    }
    match scope {
        DashboardScope::Startup => detail.push_str(
            "\nThe global hotkey is the only capability needed now. Microphone and Accessibility are requested only when you start dictation. Until then, Parakeet remains available from the menu bar.",
        ),
        DashboardScope::Dictation => detail.push_str(
            "\nThese permissions are needed for the dictation you just requested. Parakeet will not begin recording until they are granted.",
        ),
        DashboardScope::All => detail.push_str(
            "\nParakeet requests a permission only after you choose its Grant button or use the feature that needs it.",
        ),
    }
    if input_needs_relaunch {
        detail.push_str(
            "\n\nInput Monitoring was granted after this process created its event tap. Quit and reopen Parakeet once to activate the global hotkey. The menu remains usable now.",
        );
    }
    DashboardModel {
        detail,
        permissions,
    }
}

fn primary_action(permission: Permission, status: PermissionStatus) -> PermissionAction {
    match (permission, status) {
        (Permission::Microphone, PermissionStatus::NotDetermined)
        | (Permission::InputMonitoring | Permission::Accessibility, PermissionStatus::NotGranted) => {
            PermissionAction::Request
        }
        _ => PermissionAction::OpenSettings,
    }
}

fn button_title(permission: Permission, status: PermissionStatus) -> String {
    let verb = match primary_action(permission, status) {
        PermissionAction::Request => "Grant",
        PermissionAction::OpenSettings => "Open",
    };
    let suffix = if matches!(
        primary_action(permission, status),
        PermissionAction::OpenSettings
    ) {
        " Settings…"
    } else {
        "…"
    };
    format!("{verb} {}{suffix}", permission.label())
}

fn startup_needs_onboarding(state: PermissionState) -> bool {
    !state.input_monitoring.is_granted()
}

fn with_registration_input(
    mut state: PermissionState,
    input_monitoring_granted_at_registration: bool,
) -> PermissionState {
    state.input_monitoring = if input_monitoring_granted_at_registration {
        PermissionStatus::Granted
    } else {
        PermissionStatus::NotGranted
    };
    state
}

fn dictation_ready(state: PermissionState) -> bool {
    state.microphone.is_granted() && state.accessibility.is_granted()
}

fn revoked_permissions(before: PermissionState, after: PermissionState) -> Vec<Permission> {
    Permission::ALL
        .into_iter()
        .filter(|permission| {
            before.status(*permission).is_granted() && !after.status(*permission).is_granted()
        })
        .collect()
}

pub fn primary_action_for(permission: Permission, status: PermissionStatus) -> PermissionAction {
    primary_action(permission, status)
}

/// System boundary for querying permission state, requesting TCC grants, and
/// opening Privacy & Security panes. Keeping OS side-effects behind this trait
/// lets stateful property tests drive [`PermissionMachine`] with no macOS calls.
pub trait PlatformPermissions {
    fn current_state(&self) -> PermissionState;
    fn request_input_monitoring(&mut self) -> bool;
    fn request_microphone(&mut self, scope: DashboardScope);
    fn request_accessibility(&mut self) -> bool;
    fn open_settings(&mut self, permission: Permission) -> bool;
    fn is_app_active(&self) -> bool;
}

pub struct SystemPlatformPermissions {
    app_active: bool,
}

impl SystemPlatformPermissions {
    pub fn new(app_active: bool) -> Self {
        Self { app_active }
    }
}

impl PlatformPermissions for SystemPlatformPermissions {
    fn current_state(&self) -> PermissionState {
        SystemPermissionService.current_state()
    }

    fn request_input_monitoring(&mut self) -> bool {
        request_input_monitoring()
    }

    fn request_microphone(&mut self, scope: DashboardScope) {
        request_microphone_async(scope);
    }

    fn request_accessibility(&mut self) -> bool {
        request_accessibility()
    }

    fn open_settings(&mut self, permission: Permission) -> bool {
        open_settings(permission)
    }

    fn is_app_active(&self) -> bool {
        self.app_active
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionEvent {
    Install {
        state: PermissionState,
        preview_scope: Option<DashboardScope>,
    },
    AppDidBecomeActive {
        state: PermissionState,
    },
    EnsureDictationReady {
        state: PermissionState,
    },
    ShowDashboard,
    DashboardOpened,
    DashboardDismissed {
        state: PermissionState,
    },
    DashboardActionClicked {
        permission: Permission,
        status: PermissionStatus,
        scope: DashboardScope,
    },
    OpenSettingsFailed {
        scope: DashboardScope,
    },
    AccessibilityRequestReturned {
        granted: bool,
        scope: DashboardScope,
    },
    InputMonitoringRequestReturned {
        permission: Permission,
        granted: bool,
        scope: DashboardScope,
    },
    InputMonitoringRecheckFired {
        permission: Permission,
        scope: DashboardScope,
        generation: u64,
        granted: bool,
        app_active: bool,
    },
    MicrophoneRequestCompleted {
        scope: DashboardScope,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionEffect {
    PresentDashboard(DashboardScope),
    ScheduleDashboard(DashboardScope),
    OpenSettings {
        permission: Permission,
        fallback_scope: DashboardScope,
    },
    RequestMicrophone(DashboardScope),
    RequestAccessibility {
        scope: DashboardScope,
    },
    RequestInputMonitoring {
        permission: Permission,
        scope: DashboardScope,
    },
    ScheduleInputRecheck {
        permission: Permission,
        scope: DashboardScope,
        generation: u64,
    },
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct PermissionMachine {
    last_state: Option<PermissionState>,
    refresh_when_active: bool,
    dialog_visible: bool,
    input_missing_at_install: bool,
    return_scope: DashboardScope,
    /// Monotonic id of the most recent Input Monitoring re-check request;
    /// a delayed re-check whose captured id no longer matches was
    /// superseded by a later Grant click and must do nothing.
    input_request_generation: u64,
    /// An activation transition was observed since the most recent Input
    /// Monitoring request was scheduled. The consent alert dismiss path
    /// re-activates the app, so this proves a prompt appeared (or the user
    /// left and returned) even when the app is active again by re-check
    /// time — the fallback must not fire then.
    input_request_activation_observed: bool,
    /// Set once an activation refresh (or recheck) for the active Input
    /// Monitoring request generation has already handled the grant, so a
    /// delayed recheck timer cannot reopen a dashboard the user already
    /// dismissed.
    input_request_refresh_completed: bool,
}

impl PermissionMachine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn last_state(&self) -> Option<PermissionState> {
        self.last_state
    }

    pub fn refresh_when_active(&self) -> bool {
        self.refresh_when_active
    }

    pub fn dialog_visible(&self) -> bool {
        self.dialog_visible
    }

    pub fn input_missing_at_install(&self) -> bool {
        self.input_missing_at_install
    }

    pub fn return_scope(&self) -> DashboardScope {
        self.return_scope
    }

    pub fn input_request_generation(&self) -> u64 {
        self.input_request_generation
    }

    pub fn input_request_activation_observed(&self) -> bool {
        self.input_request_activation_observed
    }

    pub fn input_request_refresh_completed(&self) -> bool {
        self.input_request_refresh_completed
    }

    pub fn primary_action(
        &self,
        permission: Permission,
        status: PermissionStatus,
    ) -> PermissionAction {
        primary_action(permission, status)
    }

    pub fn dashboard_model(&self, scope: DashboardScope, state: PermissionState) -> DashboardModel {
        let input_needs_relaunch =
            self.input_missing_at_install && state.input_monitoring.is_granted();
        dashboard_model(scope, state, input_needs_relaunch)
    }

    pub fn try_begin_present(&mut self) -> bool {
        if self.dialog_visible {
            false
        } else {
            self.dialog_visible = true;
            true
        }
    }

    fn arm_refresh_when_active(&mut self, scope: DashboardScope) {
        self.refresh_when_active = true;
        self.return_scope = scope;
    }

    pub fn step(&mut self, event: PermissionEvent) -> Vec<PermissionEffect> {
        match event {
            PermissionEvent::Install {
                state,
                preview_scope,
            } => {
                self.last_state = Some(state);
                self.input_missing_at_install = !state.input_monitoring.is_granted();
                if let Some(scope) = preview_scope {
                    vec![PermissionEffect::PresentDashboard(scope)]
                } else if startup_needs_onboarding(state) {
                    vec![PermissionEffect::PresentDashboard(DashboardScope::Startup)]
                } else {
                    Vec::new()
                }
            }
            PermissionEvent::AppDidBecomeActive { state } => {
                let revoked = self
                    .last_state
                    .is_some_and(|previous| !revoked_permissions(previous, state).is_empty());
                let should_present = (self.refresh_when_active || revoked) && !self.dialog_visible;
                let scope = if revoked {
                    DashboardScope::All
                } else {
                    self.return_scope
                };
                self.refresh_when_active = false;
                self.last_state = Some(state);
                // A pending Input Monitoring re-check treats any activation as the
                // consent alert having appeared and been handled; see
                // `perform_input_monitoring_recheck`. Consume the grant refresh
                // ONLY after actually observing Input Monitoring granted so an
                // activation that refreshed an ungranted dashboard never suppresses
                // a subsequent granted recheck (Finding W).
                self.input_request_activation_observed = true;
                if state.input_monitoring.is_granted() {
                    self.input_request_refresh_completed = true;
                }
                if should_present {
                    vec![PermissionEffect::PresentDashboard(scope)]
                } else {
                    Vec::new()
                }
            }
            PermissionEvent::EnsureDictationReady { state } => {
                if !dictation_ready(state) {
                    vec![PermissionEffect::ScheduleDashboard(
                        DashboardScope::Dictation,
                    )]
                } else {
                    Vec::new()
                }
            }
            PermissionEvent::ShowDashboard => {
                vec![PermissionEffect::PresentDashboard(DashboardScope::All)]
            }
            PermissionEvent::DashboardOpened => {
                self.dialog_visible = true;
                Vec::new()
            }
            PermissionEvent::DashboardDismissed { state } => {
                self.dialog_visible = false;
                self.last_state = Some(state);
                Vec::new()
            }
            PermissionEvent::DashboardActionClicked {
                permission,
                status,
                scope,
            } => match self.primary_action(permission, status) {
                PermissionAction::OpenSettings => {
                    self.arm_refresh_when_active(scope);
                    vec![PermissionEffect::OpenSettings {
                        permission,
                        fallback_scope: scope,
                    }]
                }
                PermissionAction::Request => match permission {
                    Permission::Microphone => vec![PermissionEffect::RequestMicrophone(scope)],
                    Permission::Accessibility => {
                        self.arm_refresh_when_active(scope);
                        vec![PermissionEffect::RequestAccessibility { scope }]
                    }
                    Permission::InputMonitoring => {
                        self.arm_refresh_when_active(scope);
                        vec![PermissionEffect::RequestInputMonitoring { permission, scope }]
                    }
                },
            },
            PermissionEvent::OpenSettingsFailed { scope } => {
                self.refresh_when_active = false;
                vec![PermissionEffect::ScheduleDashboard(scope)]
            }
            PermissionEvent::AccessibilityRequestReturned { granted, scope } => {
                if granted {
                    vec![PermissionEffect::ScheduleDashboard(scope)]
                } else {
                    Vec::new()
                }
            }
            PermissionEvent::InputMonitoringRequestReturned {
                permission,
                granted,
                scope,
            } => {
                if granted {
                    // Advance generation so any earlier pending recheck timer is
                    // superseded, and clear `refresh_when_active` since we are
                    // already scheduling the granted refresh now (Finding W).
                    self.input_request_generation += 1;
                    self.input_request_refresh_completed = true;
                    self.refresh_when_active = false;
                    vec![PermissionEffect::ScheduleDashboard(scope)]
                } else {
                    self.input_request_generation += 1;
                    self.input_request_activation_observed = false;
                    self.input_request_refresh_completed = false;
                    vec![PermissionEffect::ScheduleInputRecheck {
                        permission,
                        scope,
                        generation: self.input_request_generation,
                    }]
                }
            }
            PermissionEvent::InputMonitoringRecheckFired {
                permission,
                scope,
                generation,
                granted,
                app_active,
            } => {
                if self.input_request_generation != generation {
                    return Vec::new();
                }
                match input_monitoring_recheck_outcome(
                    granted,
                    app_active,
                    self.input_request_activation_observed,
                ) {
                    InputMonitoringRecheckOutcome::Granted => {
                        // Consume `refresh_when_active` when the timer-first
                        // refresh completes so dismissing the refreshed
                        // dashboard and later reactivating never reopens it
                        // (Finding W).
                        self.refresh_when_active = false;
                        if self.input_request_refresh_completed {
                            Vec::new()
                        } else {
                            self.input_request_refresh_completed = true;
                            vec![PermissionEffect::ScheduleDashboard(scope)]
                        }
                    }
                    InputMonitoringRecheckOutcome::PromptLive => Vec::new(),
                    InputMonitoringRecheckOutcome::NeedsSettingsFallback => {
                        vec![PermissionEffect::OpenSettings {
                            permission,
                            fallback_scope: scope,
                        }]
                    }
                }
            }
            PermissionEvent::MicrophoneRequestCompleted { scope } => {
                vec![PermissionEffect::ScheduleDashboard(scope)]
            }
        }
    }
}

/// Drive [`PermissionMachine`] with a [`PlatformPermissions`] boundary and
/// return every emitted [`PermissionEffect`] (including recursive synchronous
/// follow-ups such as request results and Settings open failures).
pub fn run_permission_event(
    machine: &mut PermissionMachine,
    platform: &mut impl PlatformPermissions,
    event: PermissionEvent,
) -> Vec<PermissionEffect> {
    let mut recorded = Vec::new();
    let effects = machine.step(event);
    for effect in effects {
        recorded.push(effect);
        match effect {
            PermissionEffect::PresentDashboard(_) | PermissionEffect::ScheduleDashboard(_) => {
                let _ = machine.try_begin_present();
            }
            PermissionEffect::OpenSettings {
                permission,
                fallback_scope,
            } => {
                if !platform.open_settings(permission) {
                    recorded.extend(run_permission_event(
                        machine,
                        platform,
                        PermissionEvent::OpenSettingsFailed {
                            scope: fallback_scope,
                        },
                    ));
                }
            }
            PermissionEffect::RequestMicrophone(scope) => {
                platform.request_microphone(scope);
            }
            PermissionEffect::RequestAccessibility { scope } => {
                let granted = platform.request_accessibility();
                recorded.extend(run_permission_event(
                    machine,
                    platform,
                    PermissionEvent::AccessibilityRequestReturned { granted, scope },
                ));
            }
            PermissionEffect::RequestInputMonitoring { permission, scope } => {
                let granted = platform.request_input_monitoring();
                recorded.extend(run_permission_event(
                    machine,
                    platform,
                    PermissionEvent::InputMonitoringRequestReturned {
                        permission,
                        granted,
                        scope,
                    },
                ));
            }
            PermissionEffect::ScheduleInputRecheck { .. } => {}
        }
    }
    recorded
}

thread_local! {
    static UI_STATE: RefCell<PermissionMachine> = RefCell::new(PermissionMachine::new());
}

/// Install permission-state observation after the app's menu and runtime are
/// alive. `input_monitoring_granted_at_registration` is the single preflight
/// captured before the detector threads start; querying again while the event
/// tap is being created can transiently disagree on macOS. First launch
/// presents an explanation only when that authoritative registration-time
/// grant is missing.
pub fn install(mtm: MainThreadMarker, input_monitoring_granted_at_registration: bool) {
    let state = with_registration_input(
        SystemPermissionService.current_state(),
        input_monitoring_granted_at_registration,
    );
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut().step(PermissionEvent::Install {
            state,
            preview_scope: permission_preview_scope(),
        })
    });
    for effect in effects {
        if let PermissionEffect::PresentDashboard(scope) = effect {
            present_dashboard(mtm, scope);
        }
    }
}

fn permission_preview_scope() -> Option<DashboardScope> {
    let value = std::env::var("PARAKEET_PERMISSIONS_PREVIEW").ok()?;
    match value.as_str() {
        "startup" => Some(DashboardScope::Startup),
        "dictation" => Some(DashboardScope::Dictation),
        "all" => Some(DashboardScope::All),
        _ => {
            log::warn!(
                "ignoring unknown PARAKEET_PERMISSIONS_PREVIEW={value:?}; expected startup, dictation, or all"
            );
            None
        }
    }
}

/// Called from `applicationDidBecomeActive:`. It re-presents once after a
/// System Settings trip and also catches later revocation without forcing an
/// unexplained restart.
pub fn application_did_become_active(mtm: MainThreadMarker) {
    let current = SystemPermissionService.current_state();
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut()
            .step(PermissionEvent::AppDidBecomeActive { state: current })
    });
    for effect in effects {
        if let PermissionEffect::PresentDashboard(scope) = effect {
            present_dashboard(mtm, scope);
        }
    }
}

/// Gate only the start edge of dictation. Stop/cancel edges must remain usable
/// if a grant is revoked while recording. The menu can start dictation without
/// Input Monitoring; microphone and delivery still need to be ready.
pub fn ensure_dictation_ready() -> bool {
    let state = SystemPermissionService.current_state();
    let ready = dictation_ready(state);
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut()
            .step(PermissionEvent::EnsureDictationReady { state })
    });
    for effect in effects {
        if let PermissionEffect::ScheduleDashboard(scope) = effect {
            schedule_dashboard(scope);
        }
    }
    ready
}

/// Explicit menu action, equivalent to ZoomIt's "Check Permissions" command.
pub fn show_dashboard(mtm: MainThreadMarker) {
    let effects = UI_STATE.with(|slot| slot.borrow_mut().step(PermissionEvent::ShowDashboard));
    for effect in effects {
        if let PermissionEffect::PresentDashboard(scope) = effect {
            present_dashboard(mtm, scope);
        }
    }
}

fn schedule_dashboard(scope: DashboardScope) {
    crate::objc_util::dispatch_to_main(move || {
        let Some(mtm) = MainThreadMarker::new() else {
            log::error!("permission dashboard dispatched off the main thread");
            return;
        };
        present_dashboard(mtm, scope);
    });
}

fn present_dashboard(mtm: MainThreadMarker, scope: DashboardScope) {
    let should_show = UI_STATE.with(|slot| slot.borrow_mut().try_begin_present());
    if !should_show {
        return;
    }

    let state = SystemPermissionService.current_state();
    let model = UI_STATE.with(|slot| slot.borrow().dashboard_model(scope, state));

    let alert = NSAlert::new(mtm);
    alert.setMessageText(&NSString::from_str("Parakeet Permissions"));
    alert.setInformativeText(&NSString::from_str(&model.detail));
    alert.setAlertStyle(NSAlertStyle::Informational);
    let _ = alert.addButtonWithTitle(&NSString::from_str("Done"));
    for permission in &model.permissions {
        let permission = *permission;
        let title = button_title(permission, state.status(permission));
        let _ = alert.addButtonWithTitle(&NSString::from_str(&title));
    }
    // NSAlert may otherwise collapse to roughly 260 points and wrap every
    // sentence into a tall, hard-to-scan column. A transparent standard
    // accessory view gives AppKit a stable native minimum width without
    // replacing the alert's layout or controls.
    let spacer = NSView::initWithFrame(
        NSView::alloc(mtm),
        NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(480.0, 1.0)),
    );
    alert.setAccessoryView(Some(&spacer));
    let ns_app = NSApplication::sharedApplication(mtm);
    ns_app.activate();
    let response = alert.runModal();
    let dismissed_state = SystemPermissionService.current_state();

    UI_STATE.with(|slot| {
        let _ = slot
            .borrow_mut()
            .step(PermissionEvent::DashboardDismissed {
                state: dismissed_state,
            });
    });

    let index = response - 1000;
    if index <= 0 {
        return;
    }
    let permission_index = usize::try_from(index - 1).ok();
    let Some(permission) = permission_index.and_then(|index| model.permissions.get(index).copied())
    else {
        return;
    };
    perform_action(permission, dismissed_state.status(permission), scope);
}

fn perform_action(permission: Permission, status: PermissionStatus, scope: DashboardScope) {
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut()
            .step(PermissionEvent::DashboardActionClicked {
                permission,
                status,
                scope,
            })
    });
    for effect in effects {
        match effect {
            PermissionEffect::OpenSettings {
                permission,
                fallback_scope,
            } => {
                if !open_settings(permission) {
                    log::error!(
                        "failed to open {} or generic Privacy & Security settings",
                        permission.label()
                    );
                    let fallback = UI_STATE.with(|slot| {
                        slot.borrow_mut().step(PermissionEvent::OpenSettingsFailed {
                            scope: fallback_scope,
                        })
                    });
                    for item in fallback {
                        if let PermissionEffect::ScheduleDashboard(target) = item {
                            schedule_dashboard(target);
                        }
                    }
                }
            }
            PermissionEffect::RequestMicrophone(target_scope) => {
                request_microphone_async(target_scope);
            }
            PermissionEffect::RequestAccessibility {
                scope: target_scope,
            } => {
                let granted = request_accessibility();
                let follow = UI_STATE.with(|slot| {
                    slot.borrow_mut()
                        .step(PermissionEvent::AccessibilityRequestReturned {
                            granted,
                            scope: target_scope,
                        })
                });
                for item in follow {
                    if let PermissionEffect::ScheduleDashboard(target) = item {
                        schedule_dashboard(target);
                    }
                }
            }
            PermissionEffect::RequestInputMonitoring {
                permission,
                scope: target_scope,
            } => {
                handle_input_monitoring_request(
                    permission,
                    request_input_monitoring(),
                    target_scope,
                );
            }
            PermissionEffect::PresentDashboard(_)
            | PermissionEffect::ScheduleDashboard(_)
            | PermissionEffect::ScheduleInputRecheck { .. } => {}
        }
    }
}

fn microphone_status() -> PermissionStatus {
    // `[AVCaptureDevice authorizationStatusForMediaType:@"soun"]`:
    // 0 = not determined, 1 = restricted, 2 = denied, 3 = authorized.
    // SAFETY: `AVCaptureDevice` and `authorizationStatusForMediaType:` are
    // available on every supported macOS version; the selector takes an
    // NSString and returns the documented integer AVAuthorizationStatus.
    let raw: i32 = unsafe {
        let cls = class!(AVCaptureDevice);
        let media_type = NSString::from_str("soun");
        msg_send![cls, authorizationStatusForMediaType: &*media_type]
    };
    match raw {
        0 => PermissionStatus::NotDetermined,
        1 => PermissionStatus::Restricted,
        2 => PermissionStatus::Denied,
        3 => PermissionStatus::Granted,
        other => {
            log::warn!("unknown AVAuthorizationStatus {other}; treating microphone as denied");
            PermissionStatus::Denied
        }
    }
}

fn request_microphone_async(scope: DashboardScope) {
    // SAFETY: the class selector and argument encodings match AVFoundation.
    // The Objective-C API copies the heap-backed RcBlock for the asynchronous
    // callback, and the closure captures only the Copy dashboard scope.
    unsafe {
        let cls = class!(AVCaptureDevice);
        let media_type = NSString::from_str("soun");
        let block = RcBlock::new(move |_granted: Bool| {
            let effects = UI_STATE.with(|slot| {
                slot.borrow_mut()
                    .step(PermissionEvent::MicrophoneRequestCompleted { scope })
            });
            for effect in effects {
                if let PermissionEffect::ScheduleDashboard(target) = effect {
                    schedule_dashboard(target);
                }
            }
        });
        let _: () = msg_send![
            cls,
            requestAccessForMediaType: &*media_type,
            completionHandler: &*block,
        ];
    }
}

fn accessibility_granted() -> bool {
    let null: *const NSDictionary<NSString, NSNumber> = std::ptr::null();
    // SAFETY: AXIsProcessTrustedWithOptions explicitly accepts null to query
    // trust without showing the system prompt.
    unsafe { AXIsProcessTrustedWithOptions(null) }
}

fn request_accessibility() -> bool {
    // SAFETY: both dictionary entries are retained for the duration of the C
    // call and match the documented NSString-to-CFBoolean options contract.
    unsafe {
        let key = ax_trusted_check_option_prompt_key();
        let value = NSNumber::new_bool(true);
        let options: Retained<NSDictionary<NSString, NSNumber>> =
            NSDictionary::from_slices(&[&*key], &[&*value]);
        AXIsProcessTrustedWithOptions(&*options)
    }
}

fn ax_trusted_check_option_prompt_key() -> Retained<NSString> {
    // SAFETY: this is the public ApplicationServices constant. `retain`
    // accepts a nullable pointer, and the fallback handles a missing symbol.
    let from_symbol = unsafe { Retained::retain(kAXTrustedCheckOptionPrompt.cast_mut()) };
    from_symbol.unwrap_or_else(|| NSString::from_str("AXTrustedCheckOptionPrompt"))
}

pub(crate) fn input_monitoring_granted() -> bool {
    // SAFETY: this public CoreGraphics preflight has no pointer arguments or
    // caller preconditions and only reads process-level TCC state.
    unsafe { CGPreflightListenEventAccess() }
}

fn request_input_monitoring() -> bool {
    // SAFETY: this public CoreGraphics request has no pointer arguments. It is
    // invoked from the main-thread permission dashboard action.
    unsafe { CGRequestListenEventAccess() }
}

/// How long to wait before re-checking whether the system consent alert
/// appeared. The alert takes focus away from this app, so "app still active
/// + still not granted" after this window means no prompt is coming.
const INPUT_MONITORING_RECHECK_DELAY: std::time::Duration = std::time::Duration::from_millis(1500);

/// What the Grant path must do after `CGRequestListenEventAccess` answers.
/// The call returns the *current* access state, not whether it prompted: on
/// a first request macOS shows the consent alert and the call still returns
/// false while the user has not answered, so the immediate return alone
/// cannot tell a live prompt from a suppressed one. The answer comes from a
/// delayed re-check: a consent alert (or a trip to System Settings) takes
/// focus away from this app, while a suppressed request — denied, or the
/// stored decision went stale because the app was rebuilt under a different
/// signature — leaves the app active and the grant missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMonitoringRecheckOutcome {
    /// The grant landed during the window; refresh the dashboard so the
    /// granted state (and any relaunch notice) shows.
    Granted,
    /// The app lost focus — or re-activated — during the window: the consent
    /// alert appeared (and may already have been answered), or the user
    /// switched away. Do nothing; the armed activation refresh handles it.
    PromptLive,
    /// Still not granted and the app never lost focus: no prompt appeared —
    /// denied, or the stored decision went stale because the app was
    /// rebuilt under a different signature. Open the Input Monitoring pane
    /// so the click is never a silent no-op.
    NeedsSettingsFallback,
}

fn input_monitoring_recheck_outcome(
    granted_at_recheck: bool,
    app_active: bool,
    activation_observed: bool,
) -> InputMonitoringRecheckOutcome {
    if granted_at_recheck {
        InputMonitoringRecheckOutcome::Granted
    } else if !app_active || activation_observed {
        InputMonitoringRecheckOutcome::PromptLive
    } else {
        InputMonitoringRecheckOutcome::NeedsSettingsFallback
    }
}

fn input_monitoring_fallback_warning() -> &'static str {
    "no Input Monitoring consent prompt appeared and the grant is still not \
     in place (denied, or the stored decision went stale after a rebuild); \
     opening Privacy & Security > Input Monitoring"
}

fn handle_input_monitoring_request(
    permission: Permission,
    granted_now: bool,
    scope: DashboardScope,
) {
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut()
            .step(PermissionEvent::InputMonitoringRequestReturned {
                permission,
                granted: granted_now,
                scope,
            })
    });
    for effect in effects {
        match effect {
            PermissionEffect::ScheduleDashboard(target_scope) => {
                log::info!("Input Monitoring granted; refreshing the dashboard");
                schedule_dashboard(target_scope);
            }
            PermissionEffect::ScheduleInputRecheck {
                permission,
                scope: target_scope,
                generation,
            } => {
                log::info!(
                    "Input Monitoring request returned not-granted; re-checking in \
                     {INPUT_MONITORING_RECHECK_DELAY:?} whether the consent prompt took focus"
                );
                crate::objc_util::dispatch_to_main_after(
                    INPUT_MONITORING_RECHECK_DELAY,
                    move || {
                        let Some(mtm) = MainThreadMarker::new() else {
                            log::error!("Input Monitoring re-check dispatched off the main thread");
                            return;
                        };
                        perform_input_monitoring_recheck(permission, target_scope, generation, mtm);
                    },
                );
            }
            PermissionEffect::PresentDashboard(_)
            | PermissionEffect::OpenSettings { .. }
            | PermissionEffect::RequestMicrophone(_)
            | PermissionEffect::RequestAccessibility { .. }
            | PermissionEffect::RequestInputMonitoring { .. } => {}
        }
    }
}

fn perform_input_monitoring_recheck(
    permission: Permission,
    scope: DashboardScope,
    generation: u64,
    mtm: MainThreadMarker,
) {
    let superseded = UI_STATE.with(|slot| slot.borrow().input_request_generation != generation);
    if superseded {
        log::info!(
            "Input Monitoring re-check superseded by a later request; doing \
             nothing"
        );
        return;
    }
    let granted = input_monitoring_granted();
    let app_active = NSApplication::sharedApplication(mtm).isActive();
    let effects = UI_STATE.with(|slot| {
        slot.borrow_mut()
            .step(PermissionEvent::InputMonitoringRecheckFired {
                permission,
                scope,
                generation,
                granted,
                app_active,
            })
    });
    if effects.is_empty() {
        log::info!(
            "Input Monitoring consent prompt was live (app inactive or an \
             activation was observed during the window); the armed \
             activation refresh handles the decision"
        );
        return;
    }
    for effect in effects {
        match effect {
            PermissionEffect::ScheduleDashboard(target_scope) => {
                log::info!(
                    "Input Monitoring granted during the re-check window; \
                     refreshing the dashboard"
                );
                schedule_dashboard(target_scope);
            }
            PermissionEffect::OpenSettings {
                permission,
                fallback_scope,
            } => {
                log::warn!("{}", input_monitoring_fallback_warning());
                // Mirror the OpenSettings branch: refresh only when the deep link
                // fails, so the modal never covers the pane the user needs — the
                // armed activation refresh covers the successful-open path.
                if !open_settings(permission) {
                    log::error!(
                        "failed to open {} or generic Privacy & Security settings",
                        permission.label()
                    );
                    let fallback = UI_STATE.with(|slot| {
                        slot.borrow_mut().step(PermissionEvent::OpenSettingsFailed {
                            scope: fallback_scope,
                        })
                    });
                    for item in fallback {
                        if let PermissionEffect::ScheduleDashboard(target) = item {
                            schedule_dashboard(target);
                        }
                    }
                }
            }
            PermissionEffect::PresentDashboard(_)
            | PermissionEffect::RequestMicrophone(_)
            | PermissionEffect::RequestAccessibility { .. }
            | PermissionEffect::RequestInputMonitoring { .. }
            | PermissionEffect::ScheduleInputRecheck { .. } => {}
        }
    }
}

fn open_settings(permission: Permission) -> bool {
    open_url(permission.settings_url()) || open_url(GENERIC_PRIVACY_SETTINGS_URL)
}

fn open_url(value: &str) -> bool {
    let value = NSString::from_str(value);
    let Some(url) = NSURL::URLWithString(&value) else {
        return false;
    };
    NSWorkspace::sharedWorkspace().openURL(&url)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(
        input_monitoring: PermissionStatus,
        microphone: PermissionStatus,
        accessibility: PermissionStatus,
    ) -> PermissionState {
        PermissionState {
            input_monitoring,
            microphone,
            accessibility,
        }
    }

    #[test]
    fn registration_preflight_wins_over_a_racing_live_input_query() {
        let racing_missing = state(
            PermissionStatus::NotGranted,
            PermissionStatus::Granted,
            PermissionStatus::Granted,
        );
        assert_eq!(
            with_registration_input(racing_missing, true).input_monitoring,
            PermissionStatus::Granted
        );

        let racing_granted = state(
            PermissionStatus::Granted,
            PermissionStatus::Granted,
            PermissionStatus::Granted,
        );
        assert_eq!(
            with_registration_input(racing_granted, false).input_monitoring,
            PermissionStatus::NotGranted
        );
    }

    #[test]
    fn dashboard_scope_never_front_loads_future_permission_requests() {
        let all_missing = state(
            PermissionStatus::NotGranted,
            PermissionStatus::NotDetermined,
            PermissionStatus::NotGranted,
        );
        assert_eq!(
            visible_permissions(DashboardScope::Startup, all_missing),
            vec![Permission::InputMonitoring]
        );
        assert_eq!(
            visible_permissions(DashboardScope::Dictation, all_missing),
            vec![Permission::Microphone, Permission::Accessibility]
        );

        let microphone_granted = state(
            PermissionStatus::NotGranted,
            PermissionStatus::Granted,
            PermissionStatus::NotGranted,
        );
        assert_eq!(
            visible_permissions(DashboardScope::Dictation, microphone_granted),
            vec![Permission::Accessibility]
        );
        assert_eq!(
            visible_permissions(DashboardScope::All, microphone_granted),
            Permission::ALL
        );
    }

    #[test]
    fn contextual_dashboard_copy_matches_the_actions_it_offers() {
        let all_missing = state(
            PermissionStatus::NotGranted,
            PermissionStatus::NotDetermined,
            PermissionStatus::NotGranted,
        );
        let startup = dashboard_model(DashboardScope::Startup, all_missing, false);
        assert_eq!(startup.permissions, vec![Permission::InputMonitoring]);
        assert!(startup
            .detail
            .contains("global hotkey is the only capability needed now"));
        assert!(startup
            .detail
            .contains("requested only when you start dictation"));

        let dictation = dashboard_model(DashboardScope::Dictation, all_missing, false);
        assert_eq!(
            dictation.permissions,
            vec![Permission::Microphone, Permission::Accessibility]
        );
        assert!(dictation.detail.contains("dictation you just requested"));
        assert!(!dictation.detail.contains("Input Monitoring:"));

        let after_input_grant = dashboard_model(DashboardScope::Startup, all_missing, true);
        assert!(after_input_grant
            .detail
            .contains("Quit and reopen Parakeet once"));
        assert!(after_input_grant.detail.contains("menu remains usable now"));
    }

    #[test]
    fn each_permission_has_a_specific_settings_link_and_generic_fallback_exists() {
        for permission in Permission::ALL {
            assert!(permission
                .settings_url()
                .starts_with("x-apple.systempreferences:"));
            assert!(permission.settings_url().contains("Privacy_"));
        }
        assert_eq!(
            GENERIC_PRIVACY_SETTINGS_URL,
            "x-apple.systempreferences:com.apple.preference.security"
        );
    }

    #[test]
    fn input_monitoring_fallback_warning_names_the_pane_and_the_recovery_route() {
        let warning = input_monitoring_fallback_warning();
        assert!(warning.contains("Input Monitoring"));
        assert!(warning.contains("Privacy & Security"));
        assert!(warning.contains("still not"));
        assert!(warning.contains("no Input Monitoring consent prompt"));
    }

    #[test]
    fn ungranted_activation_does_not_suppress_subsequent_granted_recheck() {
        let mut machine = PermissionMachine::new();
        let ungranted = state(
            PermissionStatus::NotGranted,
            PermissionStatus::Granted,
            PermissionStatus::Granted,
        );
        let _ = machine.step(PermissionEvent::Install {
            state: ungranted,
            preview_scope: None,
        });
        let _ = machine.step(PermissionEvent::DashboardOpened);
        let _ = machine.step(PermissionEvent::DashboardDismissed { state: ungranted });
        let _ = machine.step(PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: PermissionStatus::NotGranted,
            scope: DashboardScope::Startup,
        });
        let effects = machine.step(PermissionEvent::InputMonitoringRequestReturned {
            permission: Permission::InputMonitoring,
            granted: false,
            scope: DashboardScope::Startup,
        });
        let generation = match effects.as_slice() {
            [PermissionEffect::ScheduleInputRecheck { generation, .. }] => *generation,
            other => panic!("expected ScheduleInputRecheck, got {other:?}"),
        };

        // App reactivates while Input Monitoring is STILL NotGranted (presents
        // ungranted dashboard), then user dismisses it.
        let active_effects = machine.step(PermissionEvent::AppDidBecomeActive { state: ungranted });
        assert_eq!(
            active_effects,
            vec![PermissionEffect::PresentDashboard(DashboardScope::Startup)]
        );
        assert!(
            !machine.input_request_refresh_completed(),
            "refresh_completed must stay false until the grant is actually observed"
        );
        let _ = machine.step(PermissionEvent::DashboardOpened);
        let _ = machine.step(PermissionEvent::DashboardDismissed { state: ungranted });

        // Delayed recheck fires AFTER the user grants Input Monitoring -> MUST refresh!
        let recheck_effects = machine.step(PermissionEvent::InputMonitoringRecheckFired {
            permission: Permission::InputMonitoring,
            scope: DashboardScope::Startup,
            generation,
            granted: true,
            app_active: true,
        });
        assert_eq!(
            recheck_effects,
            vec![PermissionEffect::ScheduleDashboard(DashboardScope::Startup)]
        );
        assert!(machine.input_request_refresh_completed());
    }

    #[test]
    fn timer_first_grant_clears_refresh_when_active_and_immediate_grant_supersedes_timer() {
        let mut machine = PermissionMachine::new();
        let ungranted = state(
            PermissionStatus::NotGranted,
            PermissionStatus::Granted,
            PermissionStatus::Granted,
        );
        let granted = state(
            PermissionStatus::Granted,
            PermissionStatus::Granted,
            PermissionStatus::Granted,
        );

        let _ = machine.step(PermissionEvent::Install {
            state: ungranted,
            preview_scope: None,
        });
        let _ = machine.step(PermissionEvent::DashboardOpened);
        let _ = machine.step(PermissionEvent::DashboardDismissed { state: ungranted });
        let _ = machine.step(PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: PermissionStatus::NotGranted,
            scope: DashboardScope::Startup,
        });
        let effects = machine.step(PermissionEvent::InputMonitoringRequestReturned {
            permission: Permission::InputMonitoring,
            granted: false,
            scope: DashboardScope::Startup,
        });
        let gen1 = match effects.as_slice() {
            [PermissionEffect::ScheduleInputRecheck { generation, .. }] => *generation,
            other => panic!("expected ScheduleInputRecheck, got {other:?}"),
        };

        // Timer-first grant fires before activation, schedules refresh, and clears refresh_when_active.
        let timer_effects = machine.step(PermissionEvent::InputMonitoringRecheckFired {
            permission: Permission::InputMonitoring,
            scope: DashboardScope::Startup,
            generation: gen1,
            granted: true,
            app_active: false,
        });
        assert_eq!(
            timer_effects,
            vec![PermissionEffect::ScheduleDashboard(DashboardScope::Startup)]
        );
        assert!(!machine.refresh_when_active());
        let _ = machine.step(PermissionEvent::DashboardOpened);
        let _ = machine.step(PermissionEvent::DashboardDismissed { state: granted });

        // Later activation after dismissal MUST NOT reopen the dashboard.
        assert!(machine
            .step(PermissionEvent::AppDidBecomeActive { state: granted })
            .is_empty());

        // Scenario 2: pending timer from request 1 is superseded by an immediate grant on request 2.
        let mut m2 = PermissionMachine::new();
        let _ = m2.step(PermissionEvent::Install {
            state: ungranted,
            preview_scope: None,
        });
        let _ = m2.step(PermissionEvent::DashboardOpened);
        let _ = m2.step(PermissionEvent::DashboardDismissed { state: ungranted });
        let _ = m2.step(PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: PermissionStatus::NotGranted,
            scope: DashboardScope::Startup,
        });
        let eff1 = m2.step(PermissionEvent::InputMonitoringRequestReturned {
            permission: Permission::InputMonitoring,
            granted: false,
            scope: DashboardScope::Startup,
        });
        let stale_gen = match eff1.as_slice() {
            [PermissionEffect::ScheduleInputRecheck { generation, .. }] => *generation,
            other => panic!("expected ScheduleInputRecheck, got {other:?}"),
        };
        let _ = m2.step(PermissionEvent::DashboardActionClicked {
            permission: Permission::InputMonitoring,
            status: PermissionStatus::NotGranted,
            scope: DashboardScope::Startup,
        });
        let imm = m2.step(PermissionEvent::InputMonitoringRequestReturned {
            permission: Permission::InputMonitoring,
            granted: true,
            scope: DashboardScope::Startup,
        });
        assert_eq!(
            imm,
            vec![PermissionEffect::ScheduleDashboard(DashboardScope::Startup)]
        );
        assert!(!m2.refresh_when_active());
        assert_ne!(m2.input_request_generation(), stale_gen);
        // Earlier timer firing later must be ignored as stale!
        assert!(m2
            .step(PermissionEvent::InputMonitoringRecheckFired {
                permission: Permission::InputMonitoring,
                scope: DashboardScope::Startup,
                generation: stale_gen,
                granted: false,
                app_active: true,
            })
            .is_empty());
    }
}
