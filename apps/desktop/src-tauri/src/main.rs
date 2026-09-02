//! ForgeLoop, the desktop application. A native window over the fleet CLI.
//!
//! This file assembles the app and does nothing else: build the shared state, register the
//! commands, run. Every behaviour it wires together lives in the library crate, which is where it
//! can be unit-tested without building a webview — `cargo test` on this crate exercises the bridge,
//! the interpreter search, the session supervisor and the chat manager with no window at all.
//!
//! **`windows_subsystem = "windows"` in release only.** A release build with a console subsystem
//! opens a black window behind the app and keeps it there for the whole session — the very thing
//! `CREATE_NO_WINDOW` exists to prevent on the child side. In debug the console is kept, because
//! `eprintln!` during development is worth more than a tidy taskbar.
//!
//! # Why this file calls `build()` and `run()` separately
//!
//! Because **`Drop` never runs in a Tauri application, and `ModelSupervisor::shutdown_blocking`
//! was reachable only through `Drop`.**
//!
//! `Builder::run(context)` is `self.build(context)?.run(|_, _| {})`, and `App::run` hands the
//! thread to `tao::EventLoop::run`, whose signature is `-> !`: it does not return, it calls
//! `std::process::exit` from inside the platform event loop. So `main`'s locals are never dropped,
//! the `App` is never dropped, and neither is anything in `app.manage(...)`. `impl Drop for
//! ModelSupervisor` and the doc comment on `shutdown_blocking` calling itself "the window-close
//! and `Drop` path" described a call that the application never made — the exact shape of failure
//! this repository keeps finding after an integration pass: a mechanism written, tested, and wired
//! to nothing.
//!
//! On Windows the consequence was invisible, because the job object in `session::guard` covers for
//! it: `KILL_ON_JOB_CLOSE` fires when the operating system closes the process's handles, so the
//! `fleet serve` child and the `llama-server` under it die whether the app quit cleanly, panicked
//! or was force-killed. **Measured**, by force-killing the app (`taskkill /F`, no `/T`) while it
//! held a guarded tree: parent, child and both grandchildren gone. Off Windows there is no such
//! backstop — `guard::stop` sends SIGINT to the process group and something has to call it — so an
//! ordinary quit on macOS or Linux would have left a model server holding the GPU with no window
//! left to stop it from.
//!
//! `RunEvent::ExitRequested` is the last point at which the `AppHandle` is alive and the managed
//! state still exists, so that is where the teardown goes. It must not `await` (the event loop
//! thread has no reactor to block on), which is what `shutdown_blocking` was shaped for: drop the
//! job / signal the group, and start a kill on the child. The minted key is not revoked here —
//! that needs a Python subprocess, measured at tens of seconds, and holding a window open that
//! long on close would be a worse bug than the one being fixed. `session::sweep_abandoned_keys`
//! collects it on the next start, which is the case it exists for.

#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;

use tauri::Manager as _;

use forgeloop_desktop::chat::ChatManager;
use forgeloop_desktop::commands;
use forgeloop_desktop::events::tauri_glue::WindowSink;
use forgeloop_desktop::events::{Emitter, EventSink};
use forgeloop_desktop::session::ModelSupervisor;
use forgeloop_desktop::{chat, session};

fn main() {
    // `build` is where a webview failure surfaces — on Windows that means the WebView2 runtime is
    // missing — and it is the one place this program genuinely cannot report anything through its
    // own UI, because there is no UI. So it prints and exits non-zero rather than panicking with a
    // backtrace nobody will read. `run` below never returns; see the module docs.
    let app = match tauri::Builder::default()
        .setup(|app| {
            // ONE emitter for the whole process, and that is a correctness requirement rather than
            // tidiness: it owns the sequence counter, and a UI that has to interleave "the server
            // died" with "here is the next token" cannot order two independent counters. See
            // `events::Emitter`.
            //
            // Built here and nowhere else because this is the first point at which an `AppHandle`
            // exists — the sink is a window, and there is no window before `setup`.
            let sink: Arc<dyn EventSink> = Arc::new(WindowSink(app.handle().clone()));
            let emitter = Arc::new(Emitter::new(sink));

            // The chat manager is constructed first and handed to the supervisor, not the other way
            // round: the supervisor is what learns the endpoint when a model comes up, and it is
            // what tells chat where to send. Both are `Arc`s in managed state so a `State<'_, ...>`
            // parameter on a command resolves to the same instance every call — a second supervisor
            // would be a second opinion about which server is running.
            let chat = Arc::new(ChatManager::new(emitter.clone())?);
            let supervisor = Arc::new(ModelSupervisor::new(emitter, chat.clone())?);
            app.manage(chat);
            app.manage(supervisor);
            Ok(())
        })
        // The complete IPC surface: nothing a screen calls exists outside this list. Tauri v2 does
        // not gate an application's own commands behind the ACL (`capabilities/main.json` covers
        // the platform capabilities the webview is handed instead), so THIS is the gate.
        //
        // Every name here is spelled to match the frozen `COMMANDS` map in `src/lib/ipc.js`
        // character for character — the five `session::`/`chat::` ones included, which the
        // frontend moved onto after each was `serve_*`/`chat_*` on its side first. A name should be
        // spelled the way its owner spells it, and the owner of a long-running process is the
        // module that holds it, not the caller.
        //
        // That agreement has no compiler behind it, so `tests/test_desktop_shell.py`'s
        // `test_the_ipc_names_agree_with_the_commands_rust_registers` reads both lists out of
        // these two files and asserts they are equal. It exists because the by-eye version did not
        // work: this comment claimed a `serve_start`/`chat_send` disagreement for a whole batch
        // after the frontend had already resolved it.
        .invoke_handler(tauri::generate_handler![
            commands::versions,
            commands::recheck_interpreter,
            commands::scan_machine,
            commands::recommend_models,
            commands::search_models,
            commands::inspect_model,
            commands::plan_model,
            commands::connect_info,
            commands::cache_status,
            commands::keys_list,
            commands::key_new,
            commands::key_revoke,
            session::tauri_glue::start_model,
            session::tauri_glue::stop_model,
            session::tauri_glue::session_status,
            chat::tauri_glue::send_chat,
            chat::tauri_glue::cancel_chat,
        ])
        .build(tauri::generate_context!())
    {
        Ok(app) => app,
        Err(error) => {
            eprintln!("ForgeLoop could not open its window: {error}");
            eprintln!(
                "On Windows this is almost always a missing WebView2 runtime. It ships with \
                 Windows 11 and with every recent Edge; the standalone installer is at \
                 https://developer.microsoft.com/microsoft-edge/webview2/"
            );
            std::process::exit(1);
        }
    };

    // THE TEARDOWN. Read the module docs before changing this: nothing else in the application
    // runs when it closes, because the event loop exits the process rather than returning.
    //
    // `ExitRequested` fires once the last window has gone and before the process ends, with the
    // handle and the managed state both still alive. `Exit` is handled as well and the call is
    // idempotent (`ModelSupervisor::shutdown_blocking` is written to be, like `Session.stop()` on
    // the Python side) — two chances at the one thing that must not be missed, at the cost of a
    // no-op.
    //
    // `try_state` and not `state`: `state` panics when nothing was managed, and a panic *here* is
    // a panic inside the platform event loop's `extern "C"` frame, which aborts rather than
    // unwinding. The setup closure cannot have failed if we got this far, but the failure mode of
    // being wrong about that is losing the crash report, so it is asked as a question.
    app.run(|handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            if let Some(supervisor) = handle.try_state::<Arc<ModelSupervisor>>() {
                supervisor.shutdown_blocking();
            }
        }
    });
}
