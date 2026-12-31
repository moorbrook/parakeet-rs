//! `NSApplicationDelegate` for Parakeet Dictation.
//!
//! Owns the application lifecycle hooks (`applicationDidFinishLaunching:`,
//! `applicationDidBecomeActive:`,
//! `applicationShouldHandleReopen:hasVisibleWindows:`,
//! `applicationWillTerminate:`). All AppKit installation that used to
//! live inline in `main.rs` now happens in `didFinishLaunching` so the
//! NSApplication has its run loop spun up before we register status
//! items, HUD panels, and global hotkeys.
//!
//! State (App, Settings, Hotkey handle) is reached via the
//! `crate::app::AppHandle` singleton, set in `main.rs` before the
//! delegate is installed. Keeping ivars empty avoids a retain-cycle
//! foot-gun between the delegate and the `Arc<App>` it would otherwise
//! reference.

use std::sync::Arc;

use anyhow::Context;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, sel, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationDelegate, NSEventModifierFlags, NSMenu, NSMenuItem,
};
use objc2_foundation::{MainThreadMarker, NSNotification, NSObject, NSObjectProtocol, NSString};

use crate::app::AppHandle;
use crate::{hotkey, hud, menubar, permissions};

define_class!(
    /// Lives for the life of the process. AppKit holds the only strong
    /// reference (via `setDelegate:`); we keep our `Retained<AppDelegate>`
    /// alive in `main` via `mem::forget` for the same reason the tokio
    /// runtime is kept alive — dropping it would deallocate the delegate
    /// mid-event-loop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "ParakeetAppDelegate"]
    #[ivars = ()]
    pub struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    unsafe impl NSApplicationDelegate for AppDelegate {
        /// Fires once, after the NSApplication run loop starts. This is
        /// the canonical place to install status items, HUD panels, and
        /// the global hotkey — before this, calling `[NSStatusBar
        /// systemStatusBar]` works but the resulting items don't render
        /// until the run loop is spinning.
        #[unsafe(method(applicationDidFinishLaunching:))]
        fn application_did_finish_launching(&self, _notification: &NSNotification) {
            crate::objc_util::selector_guard("applicationDidFinishLaunching:", || {
                let Some(mtm) = MainThreadMarker::new() else {
                    log::error!("delegate fired off main thread (impossible)");
                    return;
                };
                if let Err(e) = install_runtime_state(mtm) {
                    log::error!("applicationDidFinishLaunching install failed: {e:#}");
                }
            });
        }

        /// Re-check permission state when Parakeet becomes active again.
        /// This is the same one-shot return-from-System-Settings pattern used
        /// by ZoomItForMac: the dashboard refreshes without polling or an
        /// unexplained restart loop, and revocations are surfaced explicitly.
        #[unsafe(method(applicationDidBecomeActive:))]
        fn application_did_become_active(&self, _notification: &NSNotification) {
            crate::objc_util::selector_guard("applicationDidBecomeActive:", || {
                let Some(mtm) = MainThreadMarker::new() else {
                    return;
                };
                permissions::application_did_become_active(mtm);
            });
        }

        /// Dock-icon click or `open -a Parakeet.app` while the app is
        /// already running. Without an explicit hook, AppKit's default
        /// is to do nothing for an LSUIElement (no Dock icon, no
        /// windows) — which means the user has no way to surface the
        /// Settings window. We open it.
        ///
        /// `has_visible_windows: false` is the case that matters; with
        /// any visible window the user can already reach Settings via
        /// the menu bar.
        #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
        fn application_should_handle_reopen(
            &self,
            _sender: &NSApplication,
            has_visible_windows: bool,
        ) -> bool {
            crate::objc_util::selector_guard("applicationShouldHandleReopen:", || {
                if has_visible_windows {
                    return;
                }
                let Some(mtm) = MainThreadMarker::new() else {
                    return;
                };
                crate::settings_ui::open(mtm);
            });
            // Returning false tells AppKit "I handled it, don't do the
            // default behaviour". Default for an LSUIElement is no-op
            // anyway; explicit is clearer.
            false
        }

        /// Display reconfiguration: monitor un/replug, resolution
        /// change, side-of-mountain wakeup, etc. Re-position the HUD
        /// in case its old coordinates are now off-screen (e.g. the
        /// external monitor it was anchored to is gone).
        #[unsafe(method(applicationDidChangeScreenParameters:))]
        fn application_did_change_screen_parameters(&self, _notification: &NSNotification) {
            crate::objc_util::selector_guard("applicationDidChangeScreenParameters:", || {
                let Some(mtm) = MainThreadMarker::new() else {
                    return;
                };
                crate::hud::reposition_on_screen(mtm);
            });
        }

        /// Fires when the user invokes `quit:` from our menu, the
        /// hotkey rebind triggers a relaunch, or the OS asks us to
        /// shut down. Drop any active dictation session cleanly so
        /// the audio thread tears down instead of being abruptly
        /// killed mid-buffer.
        #[unsafe(method(applicationWillTerminate:))]
        fn application_will_terminate(&self, _notification: &NSNotification) {
            crate::objc_util::selector_guard("applicationWillTerminate:", || {
                // Mark terminating FIRST so any off-main protection query fails
                // closed immediately without waiting on the main queue.
                crate::ax_paste::mark_app_terminating();
                if let Some(app) = AppHandle::get() {
                    // Extract any live session under lock, then cancel detached
                    // without joining on the main thread (eliminating any
                    // shutdown deadlock cycle with capture watchers).
                    if let Some(session) =
                        app.fsm.take_for_shutdown(crate::app::DictationState::Idle)
                    {
                        session.cancel_detached();
                    }
                }
                log::info!("Parakeet Dictation terminating");
            });
        }
    }
);

impl AppDelegate {
    pub fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(());
        // SAFETY: `this` is a freshly allocated AppDelegate whose Rust ivars
        // were initialized exactly once; NSObject's `init` is its designated
        // superclass initializer and returns ownership at +1.
        unsafe { msg_send![super(this), init] }
    }
}

/// Install a standard `NSApplication` main menu (App + Edit) so standard
/// macOS text-editing shortcuts (`⌘Z`, `⇧⌘Z`, `⌘X`, `⌘C`, `⌘V`, `⌘A`) work
/// inside `NSTextField`s in Settings.
fn install_main_menu(mtm: MainThreadMarker) {
    let main_menu = NSMenu::new(mtm);

    // Application menu (required as item 0 on macOS).
    let app_item = NSMenuItem::new(mtm);
    let app_submenu = NSMenu::new(mtm);
    let quit_item = make_standard_menu_item(
        mtm,
        "Quit Parakeet",
        sel!(terminate:),
        "q",
        NSEventModifierFlags::Command,
    );
    app_submenu.addItem(&quit_item);
    app_item.setSubmenu(Some(&app_submenu));
    main_menu.addItem(&app_item);

    // Edit menu: nil target sends actions through AppKit's responder chain to
    // the active field editor in Settings.
    let edit_item = NSMenuItem::new(mtm);
    let edit_title = NSString::from_str("Edit");
    // SAFETY: `NSMenu::initWithTitle:` is a designated initializer on the main thread.
    let edit_submenu: Retained<NSMenu> =
        unsafe { msg_send![NSMenu::alloc(mtm), initWithTitle: &*edit_title] };
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Undo",
        sel!(undo:),
        "z",
        NSEventModifierFlags::Command,
    ));
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Redo",
        sel!(redo:),
        "z",
        NSEventModifierFlags::Command | NSEventModifierFlags::Shift,
    ));
    edit_submenu.addItem(&NSMenuItem::separatorItem(mtm));
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Cut",
        sel!(cut:),
        "x",
        NSEventModifierFlags::Command,
    ));
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Copy",
        sel!(copy:),
        "c",
        NSEventModifierFlags::Command,
    ));
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Paste",
        sel!(paste:),
        "v",
        NSEventModifierFlags::Command,
    ));
    edit_submenu.addItem(&make_standard_menu_item(
        mtm,
        "Select All",
        sel!(selectAll:),
        "a",
        NSEventModifierFlags::Command,
    ));
    edit_item.setSubmenu(Some(&edit_submenu));
    main_menu.addItem(&edit_item);

    NSApplication::sharedApplication(mtm).setMainMenu(Some(&main_menu));
}

fn make_standard_menu_item(
    mtm: MainThreadMarker,
    title: &str,
    action: objc2::runtime::Sel,
    key_equivalent: &str,
    modifiers: NSEventModifierFlags,
) -> Retained<NSMenuItem> {
    let title_ns = NSString::from_str(title);
    let key_ns = NSString::from_str(key_equivalent);
    // SAFETY: designated initializer with valid NSStrings and standard AppKit responder selector.
    let item = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            &title_ns,
            Some(action),
            &key_ns,
        )
    };
    item.setKeyEquivalentModifierMask(modifiers);
    item
}

/// Body of `applicationDidFinishLaunching:` — pulled out so the
/// selector body stays small and the error-handling path is testable.
/// Order matches the previous inline-in-main.rs setup.
fn install_runtime_state(mtm: MainThreadMarker) -> anyhow::Result<()> {
    let app = AppHandle::get().context("AppHandle not initialised before delegate fired")?;

    crate::ax_paste::mark_main_loop_running();
    install_main_menu(mtm);
    menubar::install(mtm).context("install menu bar")?;
    hud::install(mtm);
    // Debug hook: `PARAKEET_HUD_PREVIEW=1` shows the Listening HUD at
    // launch without starting a dictation session — lets the HUD's
    // chrome be screenshotted / design-reviewed without speaking into
    // the mic. No audio tap runs, so the bars sit at minimum height.
    if std::env::var_os("PARAKEET_HUD_PREVIEW").is_some() {
        hud::show_state(crate::app::DictationState::Listening);
    }

    // Validate the saved hotkey separately from detector installation so an
    // invalid persisted token updates the cached runtime binding (fixing menu
    // glyphs and subsequent Saves), while a detector failure still allows
    // model loading and menu-bar dictation.
    let mut effective_hotkey = app.settings.load().hotkey;
    if let Err(err) = hotkey::parse(&effective_hotkey) {
        let fallback = crate::settings::Settings::default().hotkey;
        log::warn!(
            "saved hotkey {effective_hotkey:?} is invalid ({err:#}); falling back to {fallback:?}"
        );
        app.settings.override_cached_hotkey(&fallback);
        menubar::set_notice("Saved hotkey invalid — using default shortcut");
        effective_hotkey = fallback;
    }

    let app_for_press = Arc::clone(&app);
    let app_for_release = Arc::clone(&app);
    let on_press: hotkey::PressFn = Arc::new(move |latch_id| {
        if app_for_press.fsm.state() != crate::app::DictationState::Idle
            || permissions::ensure_dictation_ready()
        {
            app_for_press.on_hotkey_press_with_latch(latch_id);
        } else if let Some(id) = latch_id {
            if let Some(handle) = app_for_press.hotkey.lock().as_ref() {
                handle.release_unclaimed_latch(id);
            }
        }
    });
    let on_release: hotkey::ReleaseFn =
        Arc::new(move |session_gen| app_for_release.on_hotkey_release_for(session_gen));
    let input_monitoring_granted = match hotkey::register(&effective_hotkey, on_press, on_release, mtm)
    {
        Ok(handle) => {
            let granted = handle.input_monitoring_granted_at_registration();
            *app.hotkey.lock() = Some(handle);
            granted
        }
        Err(err) => {
            log::error!("global hotkey detector failed ({err:#}); menu-bar dictation remains active");
            menubar::set_notice("Global shortcut unavailable — use menu bar to dictate");
            permissions::input_monitoring_granted()
        }
    };

    // Tokio runtime drives the model download + spawn_blocking ASR
    // load. Forgotten on purpose — see `main.rs` for the lifetime
    // explanation.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("parakeet-tokio")
        .build()
        .context("build tokio runtime")?;
    {
        let app = Arc::clone(&app);
        runtime.spawn(async move {
            app.spawn_model_setup().await;
        });
    }
    std::mem::forget(runtime);

    // Initial menu paint reflecting "model loading" state.
    app.refresh_menu();
    permissions::install(mtm, input_monitoring_granted);

    log::info!("Parakeet Dictation runtime installed");
    Ok(())
}

/// Build, retain, and install the delegate on `ns_app`. Caller must
/// `mem::forget` the returned `Retained` (or otherwise keep it alive)
/// so the delegate isn't released the moment `main` returns from setup.
pub fn install(ns_app: &NSApplication, mtm: MainThreadMarker) -> Retained<AppDelegate> {
    let delegate = AppDelegate::new(mtm);
    let proto = ProtocolObject::from_ref(&*delegate);
    ns_app.setDelegate(Some(proto));
    delegate
}
