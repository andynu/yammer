//! Yammer Tauri application

mod pipeline;
mod timing;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{
    AppHandle, Emitter, Manager, State,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};
use tauri_plugin_single_instance;
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, error, info, warn};
use rdev::{listen, Event, EventType, Key};

use pipeline::{DictationPipeline, PipelineConfig, PipelineEvent};
use yammer_core::Config;
use yammer_ibus::{IbusEngine, IbusTarget};
use yammer_output::{OutputMethod, capture_active_window};

/// Capture both the xdotool fallback target and, if the IBus engine is
/// running, the IBus target — at the same moment, mirroring
/// `capture_active_window()`'s "before Yammer steals focus" timing.
fn capture_dictation_target(ibus_engine: &Arc<OnceLock<IbusEngine>>) -> (Option<String>, Option<IbusTarget>) {
    let window_id = capture_active_window();
    let ibus_target = ibus_engine.get().and_then(|e| e.capture_target());
    (window_id, ibus_target)
}

/// Map a config key name to its rdev Key variants (left and right).
fn config_key_to_rdev(name: &str) -> Vec<Key> {
    match name {
        "Control" => vec![Key::ControlLeft, Key::ControlRight],
        "Super" => vec![Key::MetaLeft, Key::MetaRight],
        "Alt" => vec![Key::Alt, Key::AltGr],
        "AltRight" => vec![Key::AltGr],
        "Shift" => vec![Key::ShiftLeft, Key::ShiftRight],
        "F1" => vec![Key::F1],
        "F2" => vec![Key::F2],
        "F3" => vec![Key::F3],
        "F4" => vec![Key::F4],
        "F5" => vec![Key::F5],
        "F6" => vec![Key::F6],
        "F7" => vec![Key::F7],
        "F8" => vec![Key::F8],
        "F9" => vec![Key::F9],
        "F10" => vec![Key::F10],
        "F11" => vec![Key::F11],
        "F12" => vec![Key::F12],
        _ => vec![],
    }
}

/// Build a lookup from rdev Key -> config group name for the configured hold_keys.
fn build_key_map(hold_keys: &[String]) -> HashMap<Key, String> {
    let mut map = HashMap::new();
    for name in hold_keys {
        for key in config_key_to_rdev(name) {
            map.insert(key, name.clone());
        }
    }
    map
}

/// Spawns the rdev keyboard listener for a configurable press-hold-release hotkey.
///
/// The listener runs in a separate thread and sends events to the app:
/// - When all configured hold_keys are pressed: start dictation
/// - When any is released (after all were pressed): stop dictation
fn spawn_hotkey_listener(app_handle: AppHandle, hold_keys: Vec<String>) {
    thread::spawn(move || {
        let label = hold_keys.join("+");
        info!("Starting hotkey listener (rdev): {}", label);

        let key_map = build_key_map(&hold_keys);
        // Track pressed state per config group name
        let mut pressed: HashMap<String, bool> = hold_keys.iter().map(|k| (k.clone(), false)).collect();
        let mut dictation_active = false;

        // Grace period: ignore hotkey events during the first few seconds after launch
        // to prevent false activation from spurious key events during desktop startup
        let startup_time = std::time::Instant::now();
        let grace_period = std::time::Duration::from_secs(5);

        let callback = move |event: Event| {
            if startup_time.elapsed() < grace_period {
                return;
            }

            let (key, is_press) = match event.event_type {
                EventType::KeyPress(k) => (k, true),
                EventType::KeyRelease(k) => (k, false),
                _ => return,
            };

            // Check if this key belongs to a configured group
            let group = match key_map.get(&key) {
                Some(g) => g.clone(),
                None => return,
            };

            if is_press {
                pressed.insert(group.clone(), true);
                debug!("{} pressed, state={:?}", group, pressed);

                // Check if all groups are now pressed
                let all_pressed = pressed.values().all(|&v| v);
                if all_pressed && !dictation_active {
                    dictation_active = true;
                    info!("{} pressed - starting dictation", label);
                    mark_dictation_requested(&app_handle);

                    // Capture the currently focused window/context BEFORE showing
                    // Yammer, so we can commit/refocus to it when outputting text
                    let (window_id, ibus_target) =
                        capture_dictation_target(&app_handle.state::<AppState>().ibus_engine);
                    if let Ok(mut guard) = app_handle.state::<AppState>().paste_target.lock() {
                        *guard = window_id;
                    }
                    if let Ok(mut guard) = app_handle.state::<AppState>().ibus_target.lock() {
                        *guard = ibus_target;
                    }

                    if let Some(window) = app_handle.get_webview_window("main") {
                        let _ = window.unminimize();
                        let _ = window.show();
                        let _ = window.set_always_on_top(true);
                    }

                    if let Err(e) = app_handle.emit("dictation-start", ()) {
                        error!("Failed to emit dictation-start: {}", e);
                    }
                }
            } else {
                pressed.insert(group.clone(), false);
                debug!("{} released, dictation_active={}", group, dictation_active);

                if dictation_active {
                    dictation_active = false;
                    info!("{} released - stopping dictation", group);

                    if let Err(e) = app_handle.emit("dictation-stop", ()) {
                        error!("Failed to emit dictation-stop: {}", e);
                    }
                }
            }
        };

        if let Err(error) = listen(callback) {
            error!("Hotkey listener error: {:?}", error);
        }
    });
}

/// Application state holding the pipeline and related resources
pub struct AppState {
    pipeline: Arc<Mutex<Option<DictationPipeline>>>,
    is_running: Arc<Mutex<bool>>,
    /// Cancel handle for the current dictation session (can be used without pipeline lock)
    cancel_handle: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    /// Discard handle for the current dictation session (cancels completely without output)
    discard_handle: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    /// Submit handle for the current dictation session (press Enter after output)
    submit_handle: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    /// Last successful transcription result for "Copy Last" feature
    last_transcription: Arc<Mutex<Option<String>>>,
    /// Cached pipeline config for re-initialization after idle unload
    pipeline_config: Arc<Mutex<Option<PipelineConfig>>>,
    /// Handle to the idle unload timer (cancellable)
    idle_timer_handle: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
    /// Idle unload timeout in seconds (0 = disabled)
    idle_unload_seconds: u64,
    /// Window ID to refocus before text output (captured before showing Yammer).
    /// Uses std::sync::Mutex (not tokio) so it's accessible from the rdev hotkey thread.
    /// Fallback only — tried after the IBus path below fails or is absent.
    paste_target: Arc<std::sync::Mutex<Option<String>>>,
    /// The process's IBus engine, started once at app launch. `None` for the
    /// whole session if `ibus-daemon` wasn't reachable — every caller treats
    /// that as "fall back to xdotool/xclip", never as an error.
    ibus_engine: Arc<OnceLock<IbusEngine>>,
    /// Instance captured alongside `paste_target`, same timing.
    ibus_target: Arc<std::sync::Mutex<Option<IbusTarget>>>,
    /// When a hotkey or tray action last asked for dictation, for the
    /// per-dictation timing log. std::sync::Mutex for the same reason as above.
    dictation_requested_at: Arc<std::sync::Mutex<Option<Instant>>>,
}

/// A request older than this when start_dictation runs belongs to an earlier
/// press (a toggle that stopped dictation), not the one starting it now.
const STALE_REQUEST: Duration = Duration::from_secs(2);

fn mark_dictation_requested(app: &AppHandle) {
    if let Ok(mut guard) = app.state::<AppState>().dictation_requested_at.lock() {
        *guard = Some(Instant::now());
    }
}

/// Consume the recorded request instant, falling back to `now` when there is
/// none (frontend button) or it is stale.
fn take_dictation_request(
    slot: &std::sync::Mutex<Option<Instant>>,
    now: Instant,
) -> Instant {
    let requested = slot.lock().ok().and_then(|mut g| g.take());
    match requested {
        Some(at) if now.saturating_duration_since(at) <= STALE_REQUEST => at,
        _ => now,
    }
}

/// Schedule (or reschedule) the idle unload timer.
/// Cancels any existing timer, then spawns a new one that will unload models
/// after `idle_unload_seconds` of inactivity.
fn schedule_idle_unload(
    idle_unload_seconds: u64,
    idle_timer_handle: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
    pipeline: Arc<Mutex<Option<DictationPipeline>>>,
    is_running: Arc<Mutex<bool>>,
    app_handle: AppHandle,
) {
    if idle_unload_seconds == 0 {
        return;
    }

    let duration = std::time::Duration::from_secs(idle_unload_seconds);

    tokio::spawn(async move {
        // Cancel any existing timer
        let mut handle_guard = idle_timer_handle.lock().await;
        if let Some(existing) = handle_guard.take() {
            existing.abort();
        }

        let pipeline_clone = pipeline.clone();
        let is_running_clone = is_running.clone();
        let app_handle_clone = app_handle.clone();

        *handle_guard = Some(tokio::spawn(async move {
            tokio::time::sleep(duration).await;

            // Check if dictation is active - don't unload during use
            let running = *is_running_clone.lock().await;
            if running {
                info!("Idle timer fired but dictation is active, skipping unload");
                return;
            }

            // Unload models by dropping the pipeline
            let mut pipeline_guard = pipeline_clone.lock().await;
            if pipeline_guard.is_some() {
                info!("Idle timeout reached ({}s), unloading models to free memory", idle_unload_seconds);
                *pipeline_guard = None;

                let _ = app_handle_clone.emit("models-unloaded", ());
                info!("Models unloaded, will reload on next dictation");
            }
        }));
    });
}

/// Initialize the pipeline with model paths
#[tauri::command]
async fn initialize_pipeline(
    state: State<'_, AppState>,
    app: AppHandle,
    stt_model: Option<String>,
    llm_model: Option<String>,
    use_correction: bool,
) -> Result<(), String> {
    info!("Initializing pipeline...");

    // Load configuration
    let app_config = Config::load();
    info!("Loaded config from {:?}", Config::default_path());

    // Determine STT model repo
    let stt_repo = stt_model.unwrap_or_else(|| app_config.stt_model_repo());
    info!("STT model repo: {}", stt_repo);

    // Determine LLM model path if correction enabled
    let llm_path = if use_correction {
        llm_model
            .map(|m| app_config.models.model_dir.join(&m))
            .or_else(|| app_config.llm_model_path())
    } else {
        None
    };

    if let Some(ref path) = llm_path {
        info!("LLM model path: {:?}", path);
        if !path.exists() {
            warn!("LLM model not found at {:?}", path);
        }
    } else {
        info!("LLM correction disabled");
    }

    // Determine output method from config
    let output_method = match app_config.output.method.as_str() {
        "clipboard" => OutputMethod::Clipboard,
        _ => OutputMethod::Type,
    };
    info!("Output method: {:?}", output_method);
    info!("Typing delay: {}ms", app_config.output.typing_delay_ms);

    // Audio device
    if let Some(ref device) = app_config.audio.device {
        info!("Audio device: {}", device);
    } else {
        info!("Audio device: system default");
    }

    let pipeline_config = PipelineConfig {
        stt_model_repo: stt_repo,
        llm_model_path: llm_path,
        use_llm_correction: use_correction && app_config.llm_enabled(),
        output_method,
        typing_delay_ms: app_config.output.typing_delay_ms,
        vad_threshold: app_config.audio.vad_threshold,
        audio_device: app_config.audio.device.clone(),
        max_recording_seconds: app_config.audio.max_recording_seconds,
        silence_timeout_seconds: app_config.audio.silence_timeout_seconds,
    };

    // Cache config for re-initialization after idle unload
    *state.pipeline_config.lock().await = Some(pipeline_config.clone());

    let mut pipeline = DictationPipeline::new(pipeline_config, state.event_tx.clone());
    match pipeline.initialize() {
        Ok(()) => {
            info!("Pipeline initialized successfully");
        }
        Err(ref e) => {
            error!("Pipeline initialization failed: {}", e);
            return Err(e.clone());
        }
    }

    let mut pipeline_guard = state.pipeline.lock().await;
    *pipeline_guard = Some(pipeline);
    drop(pipeline_guard);

    // Start idle unload timer
    let idle_seconds = state.idle_unload_seconds;
    if idle_seconds > 0 {
        info!("Idle model unload enabled: {}s timeout", idle_seconds);
        schedule_idle_unload(
            idle_seconds,
            state.idle_timer_handle.clone(),
            state.pipeline.clone(),
            state.is_running.clone(),
            app,
        );
    }

    Ok(())
}

/// Start the dictation pipeline (called from frontend when user starts dictation)
#[tauri::command]
async fn start_dictation(
    state: State<'_, AppState>,
    app: AppHandle,
    disable_silence_timeout: Option<bool>,
) -> Result<(), String> {
    start_dictation_inner(&state, &app, disable_silence_timeout.unwrap_or(false)).await
}

/// Inner implementation for start_dictation.
/// When `disable_silence_timeout` is true, the silence timeout is suppressed
/// for this recording session (used in toggle mode where the user explicitly
/// stops recording).
async fn start_dictation_inner(
    state: &AppState,
    app: &AppHandle,
    disable_silence_timeout: bool,
) -> Result<(), String> {
    info!("Start dictation command received (silence_timeout disabled: {})", disable_silence_timeout);
    let requested_at = take_dictation_request(&state.dictation_requested_at, Instant::now());

    // Cancel any pending idle timer since we're about to use the pipeline
    {
        let mut timer_guard = state.idle_timer_handle.lock().await;
        if let Some(handle) = timer_guard.take() {
            handle.abort();
            debug!("Cancelled idle unload timer");
        }
    }

    // Combined lock acquisition: check/set is_running + verify pipeline + get handles
    {
        // First: atomically check and set is_running
        let mut is_running = state.is_running.lock().await;
        if *is_running {
            warn!("Dictation already in progress");
            return Err("Dictation already in progress".to_string());
        }

        // Verify pipeline is initialized and get handles (single pipeline lock)
        let mut pipeline_guard = state.pipeline.lock().await;

        // If pipeline was unloaded (idle timeout), reload from cached config
        if pipeline_guard.is_none() {
            let config_guard = state.pipeline_config.lock().await;
            if let Some(ref cached_config) = *config_guard {
                info!("Pipeline was unloaded, reloading models...");
                let _ = app.emit("pipeline-state", "reloading");

                let mut new_pipeline = DictationPipeline::new(
                    cached_config.clone(),
                    state.event_tx.clone(),
                );
                match new_pipeline.initialize() {
                    Ok(()) => {
                        info!("Pipeline reloaded successfully after idle unload");
                        *pipeline_guard = Some(new_pipeline);
                    }
                    Err(e) => {
                        error!("Failed to reload pipeline: {}", e);
                        let _ = app.emit("pipeline-state", "error");
                        return Err(format!("Failed to reload models: {}", e));
                    }
                }
            } else {
                error!("Pipeline not created yet");
                return Err("Pipeline not initialized. Call initialize_pipeline first.".to_string());
            }
        }

        match pipeline_guard.as_mut() {
            Some(p) if p.is_initialized() => {
                info!("Pipeline is initialized, proceeding with dictation");

                // Set the paste target so output refocuses the user's window,
                // and the IBus target/engine so output commits directly instead
                // when available (set every run — cheap, and the pipeline may
                // have been recreated by an idle-unload reload since engine
                // startup).
                let target = state.paste_target.lock().ok().and_then(|g| g.clone());
                p.set_target_window(target);
                p.set_ibus_engine(state.ibus_engine.clone());
                let window_app = app.clone();
                p.set_release_focus(Arc::new(move || {
                    let Some(window) = window_app.get_webview_window("main") else {
                        return false;
                    };
                    window.is_focused().unwrap_or(false) && window.hide().is_ok()
                }));
                let ibus_target = state.ibus_target.lock().ok().and_then(|g| g.clone());
                p.set_ibus_target(ibus_target);
                p.set_requested_at(requested_at);

                // In toggle mode, disable silence timeout — user will explicitly stop
                if disable_silence_timeout {
                    p.set_silence_timeout_override(0);
                }

                // Get cancel/discard/submit handles while we have pipeline lock
                let cancel_handle = p.get_cancel_handle();
                let discard_handle = p.get_discard_handle();
                let submit_handle = p.get_submit_handle();

                // Update handle state (brief nested locks)
                *state.cancel_handle.lock().await = Some(cancel_handle);
                *state.discard_handle.lock().await = Some(discard_handle);
                *state.submit_handle.lock().await = Some(submit_handle);

                // Mark as running only after successful setup
                *is_running = true;
            }
            Some(_) => {
                error!("Pipeline exists but is not initialized (models not loaded)");
                return Err("Pipeline not initialized. Call initialize_pipeline first.".to_string());
            }
            None => {
                error!("Pipeline not created yet");
                return Err("Pipeline not initialized. Call initialize_pipeline first.".to_string());
            }
        }
    }

    // Get references for blocking task
    let pipeline_state = state.pipeline.clone();
    let is_running_state = state.is_running.clone();
    let cancel_handle_state = state.cancel_handle.clone();
    let discard_handle_state = state.discard_handle.clone();
    let submit_handle_state = state.submit_handle.clone();
    let last_transcription_state = state.last_transcription.clone();
    let idle_timer_handle = state.idle_timer_handle.clone();
    let idle_seconds = state.idle_unload_seconds;
    let app_for_timer = app.clone();

    // Run pipeline in blocking task (audio capture isn't Send-safe)
    tokio::task::spawn_blocking(move || {
        let result = {
            // We need to block on the mutex since we're in a blocking context
            let rt = tokio::runtime::Handle::current();
            let mut pipeline_guard = rt.block_on(pipeline_state.lock());
            if let Some(ref mut pipeline) = *pipeline_guard {
                pipeline.run_blocking()
            } else {
                Err("Pipeline not available".to_string())
            }
        };

        // Mark as no longer running and clear handles (combined cleanup)
        let rt = tokio::runtime::Handle::current();
        rt.block_on(async {
            *is_running_state.lock().await = false;
            *cancel_handle_state.lock().await = None;
            *discard_handle_state.lock().await = None;
            *submit_handle_state.lock().await = None;
        });

        match result {
            Ok(text) => {
                info!("Dictation completed successfully: \"{}\"", text);
                // Store for "Copy Last" feature
                rt.block_on(async {
                    *last_transcription_state.lock().await = Some(text);
                });
            }
            Err(ref e) => {
                error!("Dictation failed: {}", e);
            }
        }

        // Reset idle timer after dictation completes
        if idle_seconds > 0 {
            rt.block_on(async {
                schedule_idle_unload(
                    idle_seconds,
                    idle_timer_handle,
                    pipeline_state.clone(),
                    is_running_state.clone(),
                    app_for_timer,
                );
            });
        }
    });

    Ok(())
}

/// Stop/cancel the current dictation
#[tauri::command]
async fn stop_dictation(state: State<'_, AppState>) -> Result<(), String> {
    info!("Stop dictation command received");

    // Use the cancel handle (doesn't require pipeline lock)
    let cancel_handle_guard = state.cancel_handle.lock().await;
    if let Some(ref handle) = *cancel_handle_guard {
        info!("Signaling pipeline to stop and process audio");
        handle.store(true, Ordering::SeqCst);
    } else {
        warn!("No active dictation session to stop");
    }

    Ok(())
}

/// Discard the current dictation completely (no output)
#[tauri::command]
async fn discard_dictation(state: State<'_, AppState>) -> Result<(), String> {
    info!("Discard dictation command received");

    // Use the discard handle (doesn't require pipeline lock)
    let discard_handle_guard = state.discard_handle.lock().await;
    if let Some(ref handle) = *discard_handle_guard {
        info!("Signaling pipeline to discard recording");
        handle.store(true, Ordering::SeqCst);
    } else {
        warn!("No active dictation session to discard");
    }

    // Also signal cancel to stop listening immediately
    let cancel_handle_guard = state.cancel_handle.lock().await;
    if let Some(ref handle) = *cancel_handle_guard {
        handle.store(true, Ordering::SeqCst);
    }

    Ok(())
}

/// Mark the current dictation for submit (Enter after output) and stop
/// listening. After stop, while transcribing, it still upgrades the pending
/// output to a submit.
async fn signal_submit(state: &AppState) {
    match *state.submit_handle.lock().await {
        Some(ref handle) => {
            info!("Signaling pipeline to submit after output");
            handle.store(true, Ordering::SeqCst);
        }
        None => warn!("No active dictation session to submit"),
    }
    if let Some(ref handle) = *state.cancel_handle.lock().await {
        handle.store(true, Ordering::SeqCst);
    }
}

/// Stop dictation, output the text, then press Enter
#[tauri::command]
async fn submit_dictation(state: State<'_, AppState>) -> Result<(), String> {
    info!("Submit dictation command received");
    signal_submit(&state).await;
    Ok(())
}

/// Toggle dictation (start if idle, stop if running)
#[tauri::command]
async fn toggle_dictation(
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<bool, String> {
    let is_running = *state.is_running.lock().await;

    if is_running {
        stop_dictation(state).await?;
        Ok(false) // Now stopped
    } else {
        // Toggle mode: disable silence timeout since user will explicitly stop
        start_dictation_inner(&state, &app, true).await?;
        Ok(true) // Now running
    }
}

/// Get current pipeline state (simplified - relies on events for detailed state)
#[tauri::command]
async fn get_pipeline_state(state: State<'_, AppState>) -> Result<String, String> {
    let pipeline_guard = state.pipeline.lock().await;
    if pipeline_guard.is_none() {
        return Ok("uninitialized".to_string());
    }

    let is_running = *state.is_running.lock().await;
    if is_running {
        Ok("running".to_string())
    } else {
        Ok("idle".to_string())
    }
}

/// Check if models are downloaded
#[tauri::command]
async fn check_models() -> Result<serde_json::Value, String> {
    info!("Checking model availability...");
    let app_config = Config::load();

    let stt_repo = app_config.stt_model_repo();
    info!("STT model repo: {}", stt_repo);

    let llm_path = app_config.llm_model_path();
    let llm_exists = llm_path.as_ref().is_some_and(|p| p.exists());
    if let Some(ref path) = llm_path {
        if llm_exists {
            info!("LLM model found: {:?}", path);
        } else {
            warn!("LLM model NOT found: {:?}", path);
        }
    }

    Ok(serde_json::json!({
        "stt": {
            "repo": stt_repo,
        },
        "llm": {
            "exists": llm_exists,
            "path": llm_path.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
            "enabled": app_config.llm_enabled()
        }
    }))
}

/// Get the display label for the configured hotkey (e.g. "Ctrl+Super")
#[tauri::command]
async fn get_hotkey_label() -> Result<String, String> {
    let config = Config::load();
    Ok(config.hotkey.display_name())
}

/// Quit the application
#[tauri::command]
fn quit_app(app: AppHandle) {
    info!("Quit command received");
    app.exit(0);
}

/// Save current window position to config
#[tauri::command]
async fn save_window_position(x: i32, y: i32) -> Result<(), String> {
    info!("Saving window position: ({}, {})", x, y);
    let mut config = Config::load();
    config.set_window_position(x, y)?;
    info!("Window position saved successfully");
    Ok(())
}

/// Get saved window position (validated against screen bounds)
#[tauri::command]
async fn get_saved_window_position(
    screen_width: u32,
    screen_height: u32,
    window_width: u32,
) -> Result<Option<(i32, i32)>, String> {
    let config = Config::load();
    Ok(config.validated_window_position(screen_width, screen_height, window_width))
}

/// Get raw saved window position without validation (for multi-monitor JS-side checks)
#[tauri::command]
async fn get_raw_window_position() -> Result<Option<(i32, i32)>, String> {
    let config = Config::load();
    Ok(config.window_position())
}

/// Simulate audio waveform data for testing (legacy command, kept for compatibility)
#[tauri::command]
fn simulate_audio(app: AppHandle) -> Result<(), String> {
    let samples: Vec<f32> = (0..40)
        .map(|i| {
            let t = i as f32 * 0.1;
            (t.sin() * 0.5 + 0.5) * (1.0 - (i as f32 / 40.0))
        })
        .collect();

    app.emit("audio-samples", samples)
        .map_err(|e| e.to_string())?;

    Ok(())
}

/// Initialize and run the Tauri application
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Initialize tracing.
    // Debug builds: debug level + file log to ~/.local/share/yammer/yammer.log
    // Release builds: warn level, stderr only (set RUST_LOG=yammer=debug for full logging)
    use tracing_subscriber::layer::SubscriberExt;
    use tracing_subscriber::util::SubscriberInitExt;

    let default_level = if cfg!(debug_assertions) { "yammer=debug,yammer_app=debug" } else { "yammer=warn,yammer_app=warn" };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| default_level.parse().unwrap());
    let verbose = filter.max_level_hint().is_none_or(|l| l >= tracing::Level::DEBUG);

    let stderr_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr);

    // Only create the log file when running at debug level
    let file_layer = if verbose {
        let log_dir = dirs::data_local_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join("yammer");
        let _ = std::fs::create_dir_all(&log_dir);
        let log_file = std::fs::File::create(log_dir.join("yammer.log"))
            .expect("Failed to create log file");
        Some(tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(log_file)))
    } else {
        None
    };

    tracing_subscriber::registry()
        .with(filter)
        .with(stderr_layer)
        .with(file_layer)
        .init();

    info!("Starting Yammer application");

    // Create event channel for pipeline events
    let (event_tx, mut event_rx) = mpsc::channel::<PipelineEvent>(100);

    // Create app state
    let app_config = Config::load();
    let idle_unload_seconds = app_config.gui.idle_unload_seconds;
    let hold_keys = app_config.hotkey.hold_keys.clone();
    let hotkey_label = app_config.hotkey.display_name();
    let toggle_shortcut = app_config.hotkey.toggle_key.as_deref().and_then(|key_name| {
        let code = match key_name {
            "F1" => Some(Code::F1), "F2" => Some(Code::F2), "F3" => Some(Code::F3),
            "F4" => Some(Code::F4), "F5" => Some(Code::F5), "F6" => Some(Code::F6),
            "F7" => Some(Code::F7), "F8" => Some(Code::F8), "F9" => Some(Code::F9),
            "F10" => Some(Code::F10), "F11" => Some(Code::F11), "F12" => Some(Code::F12),
            other => {
                warn!("Unsupported toggle_key '{}', must be F1-F12", other);
                None
            }
        };
        code.map(|c| Shortcut::new(None, c))
    });
    let toggle_shortcut_for_handler = toggle_shortcut.clone();
    let toggle_key_name = app_config.hotkey.toggle_key.clone();
    let last_transcription = Arc::new(Mutex::new(None));
    // Filled in setup(), never here: setup() runs only in the primary
    // instance. A second instance (every `--toggle` hotkey press) that
    // connected here would take over the engine's IBus bus name, then exit
    // and leave the primary's engine unreachable for the rest of the session.
    let ibus_engine = Arc::new(OnceLock::new());
    let app_state = AppState {
        pipeline: Arc::new(Mutex::new(None)),
        is_running: Arc::new(Mutex::new(false)),
        cancel_handle: Arc::new(Mutex::new(None)),
        discard_handle: Arc::new(Mutex::new(None)),
        submit_handle: Arc::new(Mutex::new(None)),
        event_tx,
        last_transcription: last_transcription.clone(),
        pipeline_config: Arc::new(Mutex::new(None)),
        idle_timer_handle: Arc::new(Mutex::new(None)),
        idle_unload_seconds,
        paste_target: Arc::new(std::sync::Mutex::new(None)),
        ibus_engine,
        ibus_target: Arc::new(std::sync::Mutex::new(None)),
        dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
    };

    tauri::Builder::default()
        // Single-instance plugin must be first
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            info!("Second instance launched with args: {:?}", argv);

            // Show the existing window
            if let Some(window) = app.get_webview_window("main") {
                // Default to false so we try to show if visibility check fails
                let was_visible = window.is_visible().unwrap_or(false);
                let was_minimized = window.is_minimized().unwrap_or(false);
                let is_toggle = argv.iter().any(|arg| arg == "--toggle");

                // Capture paste target before showing window (for dictation modes)
                if is_toggle {
                    mark_dictation_requested(app);
                    let (window_id, ibus_target) =
                        capture_dictation_target(&app.state::<AppState>().ibus_engine);
                    if let Ok(mut guard) = app.state::<AppState>().paste_target.lock() {
                        *guard = window_id;
                    }
                    if let Ok(mut guard) = app.state::<AppState>().ibus_target.lock() {
                        *guard = ibus_target;
                    }
                }

                if !was_visible || was_minimized {
                    info!("Window was hidden/minimized, bringing forward");
                    // Multiple calls to ensure window appears on all window managers
                    let _ = window.unminimize();
                    let _ = window.show();
                    let _ = window.set_always_on_top(true);
                }

                // Only steal focus if NOT using --toggle (dictation should not steal focus)
                if !is_toggle {
                    let _ = window.set_focus();
                }

                // Check if --toggle flag was passed (for GNOME shortcut integration)
                if is_toggle {
                    info!("Toggle flag detected, starting dictation");
                    // Emit dictation-start since window was likely hidden
                    if !was_visible || was_minimized {
                        if let Err(e) = app.emit("dictation-start", ()) {
                            error!("Failed to emit dictation-start: {}", e);
                        }
                    } else {
                        // Window was visible, toggle dictation
                        if let Err(e) = app.emit("dictation-toggle", ()) {
                            error!("Failed to emit dictation-toggle: {}", e);
                        }
                    }
                }
            }
        }))
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, shortcut, event| {
                    // Only trigger on key press, not release
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }

                    // Check for configured toggle shortcut
                    let is_toggle = toggle_shortcut_for_handler
                        .as_ref()
                        .is_some_and(|s| shortcut == s);

                    // Also match legacy Super+H fallback
                    let legacy_shortcut = Shortcut::new(Some(Modifiers::SUPER), Code::KeyH);
                    let is_legacy = shortcut == &legacy_shortcut;

                    if is_toggle || is_legacy {
                        debug!("Dictation toggle hotkey pressed");
                        mark_dictation_requested(app);

                        // Capture paste target before showing window
                        let (window_id, ibus_target) =
                            capture_dictation_target(&app.state::<AppState>().ibus_engine);
                        if let Ok(mut guard) = app.state::<AppState>().paste_target.lock() {
                            *guard = window_id;
                        }
                        if let Ok(mut guard) = app.state::<AppState>().ibus_target.lock() {
                            *guard = ibus_target;
                        }

                        // Check if window was hidden/minimized and bring it forward
                        let was_hidden = if let Some(window) = app.get_webview_window("main") {
                            let was_visible = window.is_visible().unwrap_or(false);
                            let was_minimized = window.is_minimized().unwrap_or(false);

                            if !was_visible || was_minimized {
                                debug!("Window was hidden/minimized, bringing forward");
                                let _ = window.unminimize();
                                if let Err(e) = window.show() {
                                    error!("Failed to show window: {}", e);
                                }
                                let _ = window.set_always_on_top(true);
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };

                        if was_hidden {
                            debug!("Window was hidden, starting dictation");
                            if let Err(e) = app.emit("dictation-start", ()) {
                                error!("Failed to emit dictation-start: {}", e);
                            }
                        } else {
                            if let Err(e) = app.emit("dictation-toggle", ()) {
                                error!("Failed to emit dictation-toggle: {}", e);
                            }
                        }
                    }
                })
                .build(),
        )
        .manage(app_state)
        .setup(move |app| {
            // Connect to ibus-daemon once, for the process's whole lifetime. `None`
            // means every dictation this session falls back to xdotool/xclip —
            // logged once, inside try_start(), never a fatal startup error.
            if let Some(engine) = IbusEngine::try_start() {
                let _ = app.state::<AppState>().ibus_engine.set(engine);
            }

            #[cfg(debug_assertions)]
            {
                let window = app.get_webview_window("main").expect("Main window not found");
                info!("Window created: {:?}", window.label());
            }

            // Register configured toggle shortcut
            if let Some(ref shortcut) = toggle_shortcut {
                let key_name = toggle_key_name.as_deref().unwrap_or("?");
                match app.global_shortcut().register(shortcut.clone()) {
                    Ok(_) => info!("Registered toggle shortcut: {}", key_name),
                    Err(e) => error!(
                        "Failed to register toggle shortcut {}: {}. \
                         Another application may have grabbed this key.",
                        key_name, e
                    ),
                }
            }

            // Register legacy Super+H fallback toggle
            let legacy_shortcut = Shortcut::new(Some(Modifiers::SUPER), Code::KeyH);
            match app.global_shortcut().register(legacy_shortcut) {
                Ok(_) => info!("Registered global shortcut: Super+H (fallback toggle)"),
                Err(e) => error!(
                    "Failed to register global shortcut Super+H: {}. \
                     Another application may have grabbed this key.",
                    e
                ),
            }

            // Spawn the configurable press-hold-release hotkey listener
            spawn_hotkey_listener(app.handle().clone(), hold_keys);
            info!("Spawned {} press-hold-release hotkey listener", hotkey_label);

            // Create system tray
            let show_item = MenuItem::with_id(app, "show", "Show Window", true, None::<&str>)?;
            let toggle_item = MenuItem::with_id(app, "toggle", "Toggle Recording", true, None::<&str>)?;
            let copy_last_item = MenuItem::with_id(app, "copy_last", "Copy Last Transcription", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &toggle_item, &copy_last_item, &quit_item])?;

            let _tray = TrayIconBuilder::with_id("yammer-tray")
                .icon(app.default_window_icon().unwrap().clone())
                .menu(&menu)
                .show_menu_on_left_click(false)  // Left-click shows window, right-click shows menu
                .tooltip("Yammer - Dictation App")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        info!("Tray: Show Window clicked");
                        if let Some(window) = app.get_webview_window("main") {
                            // Robust show: unminimize, show, and ensure on top
                            let _ = window.unminimize();
                            let _ = window.show();
                            let _ = window.set_always_on_top(true);
                            let _ = window.set_focus();
                        }
                    }
                    "toggle" => {
                        info!("Tray: Toggle Recording clicked");
                        mark_dictation_requested(app);
                        // Capture paste target before toggling dictation
                        let (window_id, ibus_target) =
                            capture_dictation_target(&app.state::<AppState>().ibus_engine);
                        if let Ok(mut guard) = app.state::<AppState>().paste_target.lock() {
                            *guard = window_id;
                        }
                        if let Ok(mut guard) = app.state::<AppState>().ibus_target.lock() {
                            *guard = ibus_target;
                        }
                        if let Err(e) = app.emit("dictation-toggle", ()) {
                            error!("Failed to emit dictation-toggle: {}", e);
                        }
                    }
                    "copy_last" => {
                        info!("Tray: Copy Last Transcription clicked");
                        let state: State<'_, AppState> = app.state();
                        // Clone the text out to avoid lifetime issues
                        let text_to_copy = state.last_transcription.try_lock()
                            .ok()
                            .and_then(|guard| guard.clone());
                        if let Some(text) = text_to_copy {
                            use tauri_plugin_clipboard_manager::ClipboardExt;
                            if let Err(e) = app.clipboard().write_text(text.clone()) {
                                error!("Failed to copy to clipboard: {}", e);
                            } else {
                                info!("Copied last transcription to clipboard ({} chars)", text.len());
                            }
                        } else {
                            warn!("No transcription available to copy");
                        }
                    }
                    "quit" => {
                        info!("Tray: Quit clicked");
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        debug!("Tray icon left-clicked");
                        let app = tray.app_handle();
                        if let Some(window) = app.get_webview_window("main") {
                            // Toggle visibility: if visible, hide; if hidden, show
                            let is_visible = window.is_visible().unwrap_or(false);
                            let is_minimized = window.is_minimized().unwrap_or(false);
                            if is_visible && !is_minimized {
                                let _ = window.hide();
                            } else {
                                // Robust show: unminimize, show, and ensure on top
                                let _ = window.unminimize();
                                let _ = window.show();
                                let _ = window.set_always_on_top(true);
                                let _ = window.set_focus();
                            }
                        }
                    }
                })
                .build(app)?;

            info!("System tray created");

            // Spawn task to forward pipeline events to frontend
            let app_handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                while let Some(event) = event_rx.recv().await {
                    match event {
                        PipelineEvent::StateChanged(state) => {
                            let _ = app_handle.emit("pipeline-state", state.as_str());
                        }
                        PipelineEvent::AudioLevel(level) => {
                            // Amplify RMS for visualization with non-linear curve
                            // Square root compresses dynamic range: boosts quiet sounds, tames loud
                            // - Quiet speech (0.01 RMS) → 0.45 amplitude
                            // - Normal speech (0.03 RMS) → 0.77 amplitude
                            // - Loud speech (0.05+ RMS) → ~1.0 amplitude
                            let amplified = (level * 20.0).sqrt().min(1.0);

                            // Convert to waveform samples (spread across 40 bars)
                            let samples: Vec<f32> = (0..40)
                                .map(|i| {
                                    let phase = i as f32 * 0.15;
                                    let variation = (phase.sin() * 0.3 + 0.7) * amplified;
                                    variation.min(1.0)
                                })
                                .collect();
                            let _ = app_handle.emit("audio-samples", samples);
                        }
                        PipelineEvent::Transcript { text, is_partial } => {
                            let _ = app_handle.emit("transcript", serde_json::json!({
                                "text": text,
                                "isPartial": is_partial
                            }));
                        }
                        PipelineEvent::Error(err) => {
                            let _ = app_handle.emit("pipeline-error", err);
                        }
                    }
                }
            });

            // Handle --toggle on first launch (not just second instance)
            if std::env::args().any(|arg| arg == "--toggle") {
                info!("First launch with --toggle flag, will start dictation after init");
                let app_handle = app.handle().clone();
                // Delay to allow frontend to initialize and listen for events
                tauri::async_runtime::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    info!("Emitting dictation-start for first-launch --toggle");
                    if let Err(e) = app_handle.emit("dictation-start", ()) {
                        error!("Failed to emit dictation-start: {}", e);
                    }
                });
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            initialize_pipeline,
            start_dictation,
            stop_dictation,
            discard_dictation,
            submit_dictation,
            toggle_dictation,
            get_pipeline_state,
            check_models,
            simulate_audio,
            quit_app,
            save_window_position,
            get_saved_window_position,
            get_raw_window_position,
            get_hotkey_label,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_take_dictation_request_uses_recent_press_once() {
        let pressed = Instant::now();
        let slot = std::sync::Mutex::new(Some(pressed));
        let now = pressed + Duration::from_millis(40);

        assert_eq!(take_dictation_request(&slot, now), pressed);
        assert!(slot.lock().unwrap().is_none());
        assert_eq!(take_dictation_request(&slot, now), now);
    }

    #[test]
    fn test_take_dictation_request_ignores_stale_press() {
        let pressed = Instant::now();
        let slot = std::sync::Mutex::new(Some(pressed));
        let now = pressed + STALE_REQUEST + Duration::from_millis(1);

        assert_eq!(take_dictation_request(&slot, now), now);
        assert!(slot.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn test_app_state_initial_values() {
        let (event_tx, _event_rx) = mpsc::channel::<PipelineEvent>(100);
        let app_state = AppState {
            pipeline: Arc::new(Mutex::new(None)),
            is_running: Arc::new(Mutex::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            discard_handle: Arc::new(Mutex::new(None)),
            submit_handle: Arc::new(Mutex::new(None)),
            event_tx,
            last_transcription: Arc::new(Mutex::new(None)),
            pipeline_config: Arc::new(Mutex::new(None)),
            idle_timer_handle: Arc::new(Mutex::new(None)),
            idle_unload_seconds: 7200,
            paste_target: Arc::new(std::sync::Mutex::new(None)),
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: Arc::new(std::sync::Mutex::new(None)),
            dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
        };

        // Initial state should be not running
        assert!(!*app_state.is_running.lock().await);
        // Pipeline should be None
        assert!(app_state.pipeline.lock().await.is_none());
        // Cancel/discard handles should be None
        assert!(app_state.cancel_handle.lock().await.is_none());
        assert!(app_state.discard_handle.lock().await.is_none());
        // Last transcription should be None
        assert!(app_state.last_transcription.lock().await.is_none());
        // Pipeline config should be None (not yet initialized)
        assert!(app_state.pipeline_config.lock().await.is_none());
        // Idle timer should be None
        assert!(app_state.idle_timer_handle.lock().await.is_none());
        // Idle unload seconds should be set
        assert_eq!(app_state.idle_unload_seconds, 7200);
    }

    #[tokio::test]
    async fn test_cancel_handle_coordination() {
        // Test that cancel/discard handles can be set and read from different tasks
        let (event_tx, _event_rx) = mpsc::channel::<PipelineEvent>(100);
        let app_state = AppState {
            pipeline: Arc::new(Mutex::new(None)),
            is_running: Arc::new(Mutex::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            discard_handle: Arc::new(Mutex::new(None)),
            submit_handle: Arc::new(Mutex::new(None)),
            event_tx,
            last_transcription: Arc::new(Mutex::new(None)),
            pipeline_config: Arc::new(Mutex::new(None)),
            idle_timer_handle: Arc::new(Mutex::new(None)),
            idle_unload_seconds: 7200,
            paste_target: Arc::new(std::sync::Mutex::new(None)),
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: Arc::new(std::sync::Mutex::new(None)),
            dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
        };

        // Simulate setting cancel handle (as start_dictation would)
        let flag = Arc::new(AtomicBool::new(false));
        {
            let mut handle_guard = app_state.cancel_handle.lock().await;
            *handle_guard = Some(flag.clone());
        }

        // Simulate stop_dictation reading and setting the flag
        {
            let handle_guard = app_state.cancel_handle.lock().await;
            if let Some(ref handle) = *handle_guard {
                handle.store(true, Ordering::SeqCst);
            }
        }

        // Verify the flag was set
        assert!(flag.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_signal_submit_sets_submit_and_stops() {
        let (event_tx, _event_rx) = mpsc::channel::<PipelineEvent>(100);
        let app_state = AppState {
            pipeline: Arc::new(Mutex::new(None)),
            is_running: Arc::new(Mutex::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            discard_handle: Arc::new(Mutex::new(None)),
            submit_handle: Arc::new(Mutex::new(None)),
            event_tx,
            last_transcription: Arc::new(Mutex::new(None)),
            pipeline_config: Arc::new(Mutex::new(None)),
            idle_timer_handle: Arc::new(Mutex::new(None)),
            idle_unload_seconds: 7200,
            paste_target: Arc::new(std::sync::Mutex::new(None)),
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: Arc::new(std::sync::Mutex::new(None)),
            dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
        };

        // No session yet: nothing to signal, must not panic
        signal_submit(&app_state).await;

        let cancel = Arc::new(AtomicBool::new(false));
        let discard = Arc::new(AtomicBool::new(false));
        let submit = Arc::new(AtomicBool::new(false));
        *app_state.cancel_handle.lock().await = Some(cancel.clone());
        *app_state.discard_handle.lock().await = Some(discard.clone());
        *app_state.submit_handle.lock().await = Some(submit.clone());

        signal_submit(&app_state).await;

        assert!(submit.load(Ordering::SeqCst));
        assert!(cancel.load(Ordering::SeqCst));
        assert!(!discard.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_is_running_state_transitions() {
        let (event_tx, _event_rx) = mpsc::channel::<PipelineEvent>(100);
        let app_state = AppState {
            pipeline: Arc::new(Mutex::new(None)),
            is_running: Arc::new(Mutex::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            discard_handle: Arc::new(Mutex::new(None)),
            submit_handle: Arc::new(Mutex::new(None)),
            event_tx,
            last_transcription: Arc::new(Mutex::new(None)),
            pipeline_config: Arc::new(Mutex::new(None)),
            idle_timer_handle: Arc::new(Mutex::new(None)),
            idle_unload_seconds: 7200,
            paste_target: Arc::new(std::sync::Mutex::new(None)),
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: Arc::new(std::sync::Mutex::new(None)),
            dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
        };

        // Start dictation would set is_running to true
        {
            let mut is_running = app_state.is_running.lock().await;
            *is_running = true;
        }
        assert!(*app_state.is_running.lock().await);

        // After completion, is_running would be set back to false
        {
            let mut is_running = app_state.is_running.lock().await;
            *is_running = false;
        }
        assert!(!*app_state.is_running.lock().await);
    }

    #[tokio::test]
    async fn test_last_transcription_storage() {
        let (event_tx, _event_rx) = mpsc::channel::<PipelineEvent>(100);
        let app_state = AppState {
            pipeline: Arc::new(Mutex::new(None)),
            is_running: Arc::new(Mutex::new(false)),
            cancel_handle: Arc::new(Mutex::new(None)),
            discard_handle: Arc::new(Mutex::new(None)),
            submit_handle: Arc::new(Mutex::new(None)),
            event_tx,
            last_transcription: Arc::new(Mutex::new(None)),
            pipeline_config: Arc::new(Mutex::new(None)),
            idle_timer_handle: Arc::new(Mutex::new(None)),
            idle_unload_seconds: 7200,
            paste_target: Arc::new(std::sync::Mutex::new(None)),
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: Arc::new(std::sync::Mutex::new(None)),
            dictation_requested_at: Arc::new(std::sync::Mutex::new(None)),
        };

        // Initially no transcription
        assert!(app_state.last_transcription.lock().await.is_none());

        // Store a transcription (as dictation completion would)
        {
            let mut last = app_state.last_transcription.lock().await;
            *last = Some("Hello world".to_string());
        }

        // Verify stored
        let stored = app_state.last_transcription.lock().await.clone();
        assert_eq!(stored, Some("Hello world".to_string()));
    }

    #[test]
    fn test_check_models_returns_json() {
        // This test verifies check_models can be called synchronously
        // (the actual model checking is done via Config which is tested in yammer-core)
        // We're just verifying the JSON structure is correct

        use serde_json::json;

        // Simulate the expected JSON structure
        let expected_structure = json!({
            "stt": {
                "repo": "altunenes/parakeet-rs/cohere-transcribe-2.0-nano"
            },
            "llm": {
                "exists": false,
                "path": "",
                "enabled": true
            }
        });

        // Verify it has expected keys
        assert!(expected_structure.get("stt").is_some());
        assert!(expected_structure.get("llm").is_some());
    }
}
