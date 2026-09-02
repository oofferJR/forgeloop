//! The IPC surface: every `invoke()` name the screens are allowed to call.
//!
//! Each one is a two-line function. That is the design, not laziness — the whole value of this
//! layer is that it adds nothing. A command takes the arguments a screen collected, hands them to
//! the matching wrapper in [`crate::cli`], and returns the CLI's own document. No filtering, no
//! reshaping, no defaults invented here: a default invented in Rust is a default that disagrees
//! with `forgeloop fleet <command>` run in a terminal, and a GUI that disagrees with the CLI it is
//! a view of is worse than no GUI.
//!
//! **Why every command is `async` and does its work on a blocking thread.** A `#[tauri::command]`
//! runs on the webview's IPC path; a synchronous one blocks it, and blocking it means the window
//! stops painting. `forgeloop fleet search` can legitimately take twenty seconds on a slow link.
//! [`blocking`] moves the subprocess onto the blocking pool so the window keeps drawing and the
//! promise on the JavaScript side simply resolves later.
//!
//! **These are application commands, so Tauri's ACL does not gate them** (see
//! `capabilities/main.json`, which explains what the ACL *is* used for here). The gate that matters
//! is this list plus `generate_handler!` in `main.rs`, which registers these twelve alongside the
//! five `session`/`chat` commands and nothing else. Adding another is a deliberate act with a name.
//!
//! **The names are the frontend's, not this file's.** `src/lib/ipc.js` publishes a frozen
//! `COMMANDS` map, and every `#[tauri::command]` below is spelled to match it exactly. An IPC name
//! is a string in two languages with no compiler between them, so there is no way to make one side
//! authoritative by construction — only a way to make the disagreement obvious, which is why they
//! are listed together in `apps/desktop/README.md` and why the Rust function name matches the JS
//! constant character for character rather than being translated.
//!
//! Four names in that map have no command here — `cache_remove`, `reveal_path`, `open_external`
//! and `clipboard_write`. None of them is a bridge call: three are operating-system actions and the
//! fourth would need a `--remove` flag the fleet CLI does not have. The frontend's `invoke()`
//! wrapper turns a missing command into a reported error rather than a silent failure, and the
//! README says what each one would cost to add.

use serde::Serialize;
use serde_json::Value;

use crate::cli::{self, CliError, MintedKey};
use crate::python::{Interpreter, PythonError};

/// Move one bridge call onto the blocking pool.
///
/// A join failure means the pool itself gave up — the task panicked or the runtime is shutting
/// down. Reported as a spawn failure because that is what the user is looking at: no result, and
/// nothing they did caused it.
async fn blocking<T, F>(work: F) -> Result<T, CliError>
where
    F: FnOnce() -> Result<T, CliError> + Send + 'static,
    T: Send + 'static,
{
    match tauri::async_runtime::spawn_blocking(work).await {
        Ok(result) => result,
        // Built by hand, outside `cli.rs` — which is exactly why `Masked` is a type rather than a
        // rule about calling `redact_keys`. Nothing here can carry a credential today; the point is
        // that it could not even if it did.
        Err(error) => Err(CliError::Spawn {
            command: "(internal)".into(),
            message: format!("the background task did not finish: {error}").into(),
        }),
    }
}

// =================================================================================================
// versions — the two commands that are about this app rather than about the fleet
// =================================================================================================

/// What the first screen needs to decide whether to show the app or the setup instructions, and
/// what the About box needs to say what it is running on.
///
/// Deliberately not a boolean. When there is no interpreter the UI has to render
/// [`PythonError::attempts`] and [`PythonError::remedies`] into real instructions, which is the
/// entire reason those are structured; and when there IS one, the About box should be able to say
/// which Python produced the numbers on screen.
///
/// **What is not here, and why.** The Python package's own version string. No `--json` document
/// from `forgeloop fleet` carries one, and reading it would mean a second kind of subprocess —
/// `python -c "import forgeloop; print(forgeloop.__version__)"` — which is precisely the parallel
/// path this bridge exists to not have. The right fix, if the About box comes to need it, is a
/// `version` field in a fleet document, and it belongs to whoever owns `forgeloop/fleet/cli.py`.
/// The llama.cpp runtime's version IS available: it is `runtime.version` in `scan_machine`'s
/// document, which the advanced screen already has.
#[derive(Debug, Clone, Serialize)]
pub struct Health {
    /// The resolved interpreter, or `null` when discovery failed.
    pub interpreter: Option<Interpreter>,
    /// The structured reason discovery failed, or `null` when it did not.
    pub problem: Option<PythonError>,
    /// This application's version, from Cargo. Kept equal to the Python package's by hand; the
    /// About box shows both, so a mismatch is visible rather than assumed away.
    pub app_version: &'static str,
    /// Did a real CLI call succeed? Discovery only proves an interpreter exists and can *find* the
    /// `forgeloop` package — a checkout whose dependencies were never installed passes that and
    /// fails here, which is exactly the case worth catching before a screen asks for a plan.
    pub cli_ok: bool,
    /// Why the probing call failed, when it did.
    pub cli_error: Option<CliError>,
    /// The fleet's cache root, as the CLI reports it. Shown so a user can see the GUI and the
    /// terminal are looking at the same `~/.forgeloop`.
    pub cache_root: Option<String>,
}

/// Resolve the interpreter (cached) and prove the CLI answers.
///
/// `fleet cache` is the probe because it is the cheapest command that exercises the whole path —
/// argument parsing, `Deps`, the cache root, the JSON writer — while touching no network, no GPU
/// and no model.
#[tauri::command]
pub async fn versions() -> Health {
    blocking_health(false).await
}

/// Throw away the cached interpreter and search again, then report. For the "I have installed
/// Python now, try again" button on the setup screen — without it the user has to restart the app
/// to benefit from the instructions the app just gave them.
#[tauri::command]
pub async fn recheck_interpreter() -> Health {
    blocking_health(true).await
}

async fn blocking_health(force: bool) -> Health {
    tauri::async_runtime::spawn_blocking(move || {
        let resolved = if force {
            cli::rediscover()
        } else {
            cli::interpreter()
        };
        let (interpreter, problem) = match resolved.as_ref() {
            Ok(found) => (Some(found.clone()), None),
            Err(cause) => (None, Some(cause.clone())),
        };
        let (cli_ok, cli_error, cache_root) = if interpreter.is_some() {
            match cli::cache() {
                Ok(document) => (
                    true,
                    None,
                    document
                        .get("root")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                ),
                Err(error) => (false, Some(error), None),
            }
        } else {
            (false, None, None)
        };
        Health {
            interpreter,
            problem,
            app_version: env!("CARGO_PKG_VERSION"),
            cli_ok,
            cli_error,
            cache_root,
        }
    })
    .await
    .unwrap_or_else(|error| Health {
        interpreter: None,
        problem: None,
        app_version: env!("CARGO_PKG_VERSION"),
        cli_ok: false,
        cli_error: Some(CliError::Spawn {
            command: "(internal)".into(),
            message: format!("the background task did not finish: {error}").into(),
        }),
        cache_root: None,
    })
}

// =================================================================================================
// The fleet commands
// =================================================================================================

/// `fleet scan` — this machine. `bench` costs about a second and turns the memory-bandwidth fields
/// from `null` into a measurement; without it they stay `null`, and the screen must render the
/// absence rather than substituting a spec-sheet figure.
#[tauri::command]
pub async fn scan_machine(bench: bool) -> Result<Value, CliError> {
    blocking(move || cli::scan(bench)).await
}

/// `fleet recommend` — models this machine can run, for the work named.
#[tauri::command]
pub async fn recommend_models(
    use_case: Option<String>,
    top: Option<u32>,
    make_it_run: Option<bool>,
) -> Result<Value, CliError> {
    blocking(move || {
        cli::recommend(
            use_case.as_deref(),
            top.unwrap_or(3),
            make_it_run.unwrap_or(false),
        )
    })
    .await
}

/// `fleet search` — the model hub.
#[tauri::command]
pub async fn search_models(query: String, limit: Option<u32>) -> Result<Value, CliError> {
    blocking(move || cli::search(&query, limit.unwrap_or(20))).await
}

/// `fleet model` — one model's versions and which of them fit here.
#[tauri::command]
pub async fn inspect_model(reference: String) -> Result<Value, CliError> {
    blocking(move || cli::model(&reference)).await
}

/// `fleet plan` — the decision, before anything is downloaded or started.
#[tauri::command]
pub async fn plan_model(
    reference: String,
    version: Option<String>,
    context: Option<u32>,
) -> Result<Value, CliError> {
    blocking(move || cli::plan(&reference, version.as_deref(), context)).await
}

/// `fleet connect` — setup for whatever the user wants to point at a running model.
#[tauri::command]
pub async fn connect_info(tool: Option<String>) -> Result<Value, CliError> {
    blocking(move || cli::connect(tool.as_deref())).await
}

/// `fleet cache` — what is on this disk.
#[tauri::command]
pub async fn cache_status() -> Result<Value, CliError> {
    blocking(cli::cache).await
}

/// `fleet key list` — metadata for every issued key. Never a key.
#[tauri::command]
pub async fn keys_list() -> Result<Value, CliError> {
    blocking(cli::key_list).await
}

/// `fleet key new` — mint one. The returned [`MintedKey`] carries the plaintext, which is readable
/// exactly once: the keystore holds a SHA-256 digest and no command can print it again. The screen
/// showing it has to say so.
#[tauri::command]
pub async fn key_new(
    name: Option<String>,
    expires_days: Option<f64>,
) -> Result<MintedKey, CliError> {
    blocking(move || cli::key_new(name.as_deref(), expires_days)).await
}

/// `fleet key revoke` — takes the short public id from `key list`, never a key.
#[tauri::command]
pub async fn key_revoke(key_id: String) -> Result<Value, CliError> {
    blocking(move || cli::key_revoke(&key_id)).await
}
