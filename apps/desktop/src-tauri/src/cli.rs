//! The bridge. **The only place in this application that invokes the ForgeLoop CLI.**
//!
//! The desktop app is a VIEW. Every number it shows, every verdict, every model id comes out of
//! `python -m forgeloop.cli fleet <command> --json`, and nothing in this crate re-derives any of
//! it. That is not a stylistic preference: memory arithmetic, placement, ranking and key handling
//! live in `forgeloop/fleet/`, they are tested there, and this repository has already been bitten
//! four times by a duplicate of some rule drifting away from its owner. A second copy in a second
//! *language* would be the worst version of that mistake, because the drift would be invisible from
//! the Python side. If a screen needs something the CLI cannot say, the fix is a new `--json` field
//! in `forgeloop/fleet/cli.py`, not a calculation here.
//!
//! # The contract, and where it is pinned
//!
//! The keys this module and the screens above it read are listed in ONE place:
//! **`GUI_JSON_KEYS` in `tests/test_desktop_contract.py`**. That test drives `fleet_cli.main` with
//! injected fakes — no network, no GPU — and asserts each documented key is present in the
//! `--json` document. A CLI change that would break this app therefore fails a fast Python test
//! with a message naming the key, instead of silently breaking a desktop application that nothing
//! in CI ever runs. When a screen starts reading a new field, add it to `GUI_JSON_KEYS` first.
//!
//! # Six things this module is careful about
//!
//! * **stdout is the document; stderr is the chatter.** `forgeloop.fleet.cli.Out` splits them on
//!   purpose (see its docstring: in `--json` mode even the human-readable result goes to stderr so
//!   it cannot corrupt the document). So: capture both, parse only stdout, and attach stderr to
//!   every error — because stderr is where the CLI writes the *reason* it failed, and an error
//!   without it is an error the user cannot act on.
//! * **Three failures, not one.** "It timed out", "it exited non-zero" and "its output was not
//!   JSON" need different screens. A timeout is a machine that is busy; a non-zero exit is usually
//!   a refusal the CLI has already explained in words; non-JSON output means something printed to
//!   stdout that had no business being there, and the fix is to look at what. [`CliError`] keeps
//!   them apart and serialises as a tagged object the UI matches on.
//! * **No console flash.** `CREATE_NO_WINDOW` on Windows. A black window blinking behind the GUI
//!   every time a screen refreshes is the classic tell of a program that is really a shell script,
//!   and it is one flag.
//! * **A scrubbed environment, and never a key on a command line.** See [`child_env`] and
//!   [`reject_credentials`]. A command line is readable by every process on the machine — the CLI
//!   itself refuses a plaintext key argument for that reason, and this side refuses to construct
//!   one in the first place.
//! * **Every failure is masked by its TYPE; the success path is not masked at all.**
//!   `fleet key new --json` is the one command in ForgeLoop whose output carries a plaintext
//!   credential, and [`CliError::NotJson`] exists to quote raw stdout back at the window. So every
//!   free-text field a `CliError` carries — `stderr`, `stdout_head`, the refusal reason, and the
//!   rendered command line itself — is [`Masked`], which applies
//!   [`crate::redact::redact_keys`] on conversion. A type and not a rule, because a rule only
//!   covers the call sites that exist today. The parsed *success* document is deliberately
//!   untouched: reading the key out of it is the whole point of `key_new`.
//! * **No child outlives the app.** Every subprocess started here goes into one process-wide job
//!   object with `KILL_ON_JOB_CLOSE` — see [`adopt_into_bridge_job`], which carries the measurement
//!   that showed a force-quit leaving `fleet scan` and `fleet recommend` running behind it. That is
//!   the *small* half of the teardown story; the half that matters is `session::guard`, which is
//!   what keeps `llama-server` from holding the GPU.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;

use crate::python::{self, Interpreter, PythonError};
use crate::redact::{redact_keys, redact_value};

// =================================================================================================
// Timeouts
//
// One per command family rather than one global number, because the honest range is wide: reading
// a keystore is milliseconds and resolving a model over the Hub can legitimately take a minute on
// a slow link. A single timeout would have to be the largest of these, which would leave a hung
// keystore read looking like a working app for two minutes.
//
// **Every one of these includes a Python interpreter start, and that is the dominant term.** Not
// the keystore read, not the directory walk — the `import forgeloop` that has to happen before any
// of them run. Measured on the development machine, warm, with `--json` and output discarded:
//
//     forgeloop fleet key show <unknown>   14.3 s
//     forgeloop fleet key list             30.6 s
//
// Those are the two cheapest commands in the whole surface; the work they do is a file read. So
// the floor for any timeout here is set by the interpreter, and a number chosen by thinking about
// what the command does is a number that will fire on a machine that is working correctly. It did:
// a 15 s LOCAL_TIMEOUT failed `key new` during a normal start.
// =================================================================================================

/// Used by [`run_json`]. Sized for the slowest command the GUI calls.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(180);

/// Local only: a keystore read or write, an endpoint record, a directory listing.
///
/// Ninety seconds for work that takes milliseconds, because of the interpreter start described
/// above — roughly three times the slowest measured run, which is the right margin for a machine
/// that is also loading a model at the time. Still the shortest timeout here, so a genuinely hung
/// keystore is still distinguishable from a slow Hub call.
const LOCAL_TIMEOUT: Duration = Duration::from_secs(90);

/// Walks the model cache and stats every file in it.
///
/// [`LOCAL_TIMEOUT`] plus the walk. It was 30 s, chosen by thinking about the directory walk — and
/// that is exactly the mistake the note above describes: 30 s is *under* the 30.6 s measured for
/// `key list`, which does strictly less work, so this would have fired on a healthy machine before
/// the walk had started. It is also the timeout `versions` runs behind on first paint, which makes
/// it the worst one in the file to get wrong.
const CACHE_TIMEOUT: Duration = Duration::from_secs(120);

/// Probes the machine — CPU, memory, GPUs, disks, the llama.cpp install. `--bench` adds about a
/// second of real measurement, and vendor tools (`nvidia-smi`) have their own start-up cost.
const SCAN_TIMEOUT: Duration = Duration::from_secs(120);

/// Reaches the Hub.
const NETWORK_TIMEOUT: Duration = Duration::from_secs(180);

/// How often the wait loop checks whether the child has finished. Nothing here is latency
/// sensitive — the cheapest command is milliseconds of Python startup — so a 20 ms poll costs
/// nothing measurable and keeps the loop free of a second thread that would have to be killed.
const POLL_INTERVAL: Duration = Duration::from_millis(20);

/// How much of a stream is kept in an error. Errors are rendered into a window and serialised
/// across the IPC boundary; a runaway subprocess that printed a megabyte of warnings must not turn
/// into a megabyte of JSON. The **tail** is kept rather than the head, because the last line of a
/// Python traceback is the exception and that is the line worth reading.
const STREAM_CAP: usize = 8 * 1024;

/// Subcommands [`run_json`] refuses to run.
///
/// Every one of them either launches a long-lived process or spends the user's bandwidth, and
/// `run_json` is built for neither: it has a timeout, and on that timeout it kills the *direct*
/// child. Killing `python` after it has started `llama-server` leaves a multi-gigabyte model
/// resident with nothing holding its handle. `serve` belongs to a session type that owns the
/// process for its lifetime; `install`, `optimize`, `bench` and `setup` need consent flows and
/// progress, not a request/response call. Refusing here makes that a compile-time-ish fact rather
/// than a comment somebody will not read.
const REFUSED_COMMANDS: &[&str] = &["serve", "install", "optimize", "bench", "setup"];

// =================================================================================================
// Errors
// =================================================================================================

/// A string that has already had anything key-shaped taken out of it.
///
/// **The point is that it is impossible to construct one that has not.** [`crate::redact`] explains
/// what the masking is for; this type is what makes it a property of the *type* rather than a
/// property of every call site remembering.
///
/// That distinction was measured, not assumed. With the masking applied inside `run_json_with`
/// only, a real minted key handed to a hand-built `CliError::NotJson` came straight back out of
/// `serde_json::to_string` — and `commands.rs` already builds a `CliError::Spawn` by hand, outside
/// that function, so the second construction site was not hypothetical. Every field that can carry
/// free text is this type now, so a variant built anywhere is masked, including one built by a
/// screen-side helper that has never heard of `redact_keys`.
///
/// Masking happens on the way **in** rather than on the way out, so the raw text never lives in the
/// value at all: the `Debug` that `ModelSupervisor::start` writes into an error detail is then safe
/// for free, and there is no accessor that could hand the original back.
#[derive(Clone, Default, PartialEq, Eq, Serialize)]
pub struct Masked(String);

impl Masked {
    /// The masked text. There is deliberately no way to get the original.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for Masked {
    fn from(text: String) -> Self {
        Self(redact_keys(&text))
    }
}

impl From<&str> for Masked {
    fn from(text: &str) -> Self {
        Self(redact_keys(text))
    }
}

impl std::fmt::Display for Masked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Renders the masked text, not `Masked("...")`. A `{:?}` of an error is the thing that ends up in
/// a UI detail, so it should read like the string it stands for.
impl std::fmt::Debug for Masked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

/// So a test can say `assert_eq!(error.stderr, "offline")` without unwrapping.
impl PartialEq<&str> for Masked {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

/// Everything that can go wrong between a click and a parsed document.
///
/// Serialises with an externally visible `kind` so the UI can `switch` on it. Each variant carries
/// what that particular screen needs and nothing else — in particular `stderr` is on every failure
/// that has one, because that is where `forgeloop.fleet.cli` writes its refusals.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CliError {
    /// There is no usable Python. The structured cause, straight from [`crate::python`], so the UI
    /// can render the attempts and the remedies rather than a sentence.
    NoInterpreter {
        #[serde(flatten)]
        cause: Box<PythonError>,
    },

    /// The process could not be started at all — the interpreter was there a moment ago and is not
    /// now, a permission changed, an antivirus intervened.
    Spawn { command: Masked, message: Masked },

    /// It ran and did not finish in time. The partial stderr is included: a command that is stuck
    /// has usually said what it is stuck on.
    TimedOut {
        command: Masked,
        seconds: u64,
        stderr: Masked,
    },

    /// It ran, it finished, it failed. `stderr` is the CLI's own explanation — these are almost
    /// always deliberate refusals ("offline", "no key with id ...", "needs more memory than this
    /// machine has") rather than crashes, and the text is written for a human to read.
    ///
    /// `payload` carries the JSON document when the CLI managed to emit one anyway, which it does
    /// for most refusals (`{"ok": false, "error": ...}`); a screen that understands the command can
    /// render that instead of the raw stderr.
    NonZeroExit {
        command: Masked,
        code: Option<i32>,
        stderr: Masked,
        /// The CLI's refusal document. Masked through [`crate::redact::redact_value`] at every
        /// depth before it gets here — a `Value` has no type to hang the guarantee on, so this is
        /// the one field whose safety is still the constructor's job.
        payload: Option<Value>,
    },

    /// It ran, it exited 0, and stdout was not a JSON document.
    ///
    /// This is the interesting one, because it means something wrote to stdout that should not
    /// have. `stdout_head` is the beginning of what was actually there — the whole point is to see
    /// it — and `parse_error` is serde's position, which usually identifies the intruder exactly.
    NotJson {
        command: Masked,
        parse_error: Masked,
        stdout_head: Masked,
        stderr: Masked,
    },

    /// This bridge declined to run the command. See [`REFUSED_COMMANDS`] and
    /// [`reject_credentials`]: not a failure of the machine, a rule of this module.
    Refused { command: Masked, reason: Masked },
}

impl CliError {
    /// One line for a log or a title bar. The UI renders the structured form; this is for the
    /// places that only have room for a sentence.
    pub fn summary(&self) -> String {
        match self {
            CliError::NoInterpreter { cause } => cause.headline.clone(),
            CliError::Spawn { message, .. } => format!("could not start Python: {message}"),
            CliError::TimedOut { seconds, .. } => {
                format!("the command did not finish within {seconds} seconds")
            }
            CliError::NonZeroExit { code, stderr, .. } => {
                let tail = last_line(stderr.as_str());
                if tail.is_empty() {
                    format!("the command failed (exit {})", code_text(*code))
                } else {
                    tail
                }
            }
            CliError::NotJson { .. } => {
                "the command printed something that was not JSON".to_string()
            }
            CliError::Refused { reason, .. } => reason.as_str().to_string(),
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.summary())
    }
}

impl std::error::Error for CliError {}

// =================================================================================================
// The interpreter, resolved once
// =================================================================================================

/// The discovered interpreter, or the structured reason there is none.
///
/// Cached for the life of the process: discovery runs up to four subprocesses and the answer does
/// not change while the app is open — unless the user goes and installs Python *because* the app
/// told them to, which is exactly why [`rediscover`] exists and why the cache is a `Mutex` rather
/// than a `OnceLock`. Holding the lock across discovery is deliberate: two screens starting at once
/// should wait for one search, not run two.
static INTERPRETER: Mutex<Option<Arc<Result<Interpreter, PythonError>>>> = Mutex::new(None);

/// The cached interpreter, discovering it on first use.
pub fn interpreter() -> Arc<Result<Interpreter, PythonError>> {
    cached(false)
}

/// Throw the cached answer away and search again. For a "try again" button on the setup screen,
/// after the user has followed the remedies.
pub fn rediscover() -> Arc<Result<Interpreter, PythonError>> {
    cached(true)
}

fn cached(force: bool) -> Arc<Result<Interpreter, PythonError>> {
    // `into_inner` on a poisoned lock rather than `unwrap`: a panic in another thread is not a
    // reason to take this window down, and the cached value is a plain result with no invariant a
    // panic could have violated half-way.
    let mut slot = INTERPRETER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if force {
        *slot = None;
    }
    if slot.is_none() {
        *slot = Some(Arc::new(python::discover()));
    }
    slot.clone().expect("just populated")
}

// =================================================================================================
// run_json — the one entry point
// =================================================================================================

/// Run `<python> -m forgeloop.cli fleet <args...> --json` and return the parsed document.
///
/// Uses the cached interpreter and [`DEFAULT_TIMEOUT`]. The thin wrappers below all end up here.
pub fn run_json(args: &[&str]) -> Result<Value, CliError> {
    run_json_timeout(args, DEFAULT_TIMEOUT)
}

/// [`run_json`] with an explicit timeout. Every wrapper names its own, with a reason.
pub fn run_json_timeout(args: &[&str], timeout: Duration) -> Result<Value, CliError> {
    let resolved = interpreter();
    match resolved.as_ref() {
        Ok(interp) => run_json_with(interp, args, timeout),
        Err(cause) => Err(CliError::NoInterpreter {
            cause: Box::new(cause.clone()),
        }),
    }
}

/// [`run_json`] against an interpreter the caller already has.
///
/// Public so the unit tests can drive the whole path — spawn, timeout, exit code, parse — against
/// a stub interpreter, without a ForgeLoop checkout or a resolved global.
pub fn run_json_with(
    interp: &Interpreter,
    args: &[&str],
    timeout: Duration,
) -> Result<Value, CliError> {
    // The rendered command line reaches the window on every `CliError` variant, and one of the
    // things it can carry is the argument [`reject_credentials`] is about to refuse *for being a
    // key* — a guard that reports the violation by quoting the credential is not a guard. The same
    // applies to a `--name` that is a pasted key, the accident
    // `forgeloop.fleet.keys.looks_like_api_key` exists to catch on the Python side. The masking is
    // the `Masked` conversion at each construction below; the checks read `args`, not this string,
    // so it cannot weaken them.
    let pretty = format!("forgeloop fleet {}", args.join(" "));
    reject_refused(args, &pretty)?;
    reject_credentials(args, &pretty)?;

    let Some((program, prefix)) = interp.argv.split_first() else {
        return Err(CliError::Spawn {
            command: pretty.into(),
            message: "the resolved interpreter has no executable".into(),
        });
    };

    let mut command = Command::new(program);
    command
        .args(prefix)
        .arg("-m")
        .arg("forgeloop.cli")
        .arg("fleet")
        .args(args)
        // Appended by the bridge and never by a caller, so there is exactly one shape of command
        // line and exactly one parse path. A wrapper that forgot it would get a rendered table on
        // stdout and a `NotJson` error, which is a confusing way to learn about a missing flag.
        .arg("--json")
        .current_dir(&interp.repo_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command.env_clear();
    for (name, value) in child_env(&interp.repo_root) {
        command.env(name, value);
    }
    hide_console(&mut command);

    let output = match run_to_completion(command, timeout) {
        Ok(output) => output,
        Err(RunFailure::Spawn(message)) => {
            return Err(CliError::Spawn {
                command: pretty.into(),
                message: message.into(),
            })
        }
        Err(RunFailure::TimedOut { stderr }) => {
            return Err(CliError::TimedOut {
                command: pretty.into(),
                seconds: timeout.as_secs(),
                stderr: cap(&stderr).into(),
            })
        }
    };

    // ---------------------------------------------------------------------------------------
    // EVERY FAILURE BELOW IS MASKED; THE SUCCESS PATH IS NOT. See `crate::redact`.
    //
    // `fleet key new --json` is the one command in ForgeLoop whose output carries a plaintext
    // credential, and the failure variants are the ones that quote raw output back at the window:
    // `NotJson` exists precisely to show what was on stdout when it would not parse, and for this
    // one command that text is the key. `CliError` is serialised straight across the IPC boundary
    // and `run.js` renders `detail` into a copy field, so an unmasked one ends up in a screenshot.
    //
    // The success path must NOT be masked: parsing that document is how `key_new` delivers the key
    // to the creation dialog, which is the one place a plaintext key legitimately appears.
    // ---------------------------------------------------------------------------------------
    if !output.status_ok {
        // The CLI writes a `{"ok": false, ...}` document for most refusals even as it exits 1, and
        // that document is far more useful to a screen than the prose. Parsed opportunistically:
        // a failure that produced no document is still a `NonZeroExit`, just without a payload.
        let payload = serde_json::from_str::<Value>(output.stdout.trim())
            .ok()
            .map(redact_value);
        return Err(CliError::NonZeroExit {
            command: pretty.into(),
            code: output.code,
            stderr: cap(&output.stderr).into(),
            payload,
        });
    }

    serde_json::from_str::<Value>(output.stdout.trim()).map_err(|error| CliError::NotJson {
        command: pretty.into(),
        // serde's message is a position ("expected value at line 1 column 1"), never content.
        parse_error: error.to_string().into(),
        stdout_head: head(&output.stdout).into(),
        stderr: cap(&output.stderr).into(),
    })
}

fn reject_refused(args: &[&str], pretty: &str) -> Result<(), CliError> {
    let Some(first) = args.first() else {
        return Err(CliError::Refused {
            command: pretty.into(),
            reason: "no subcommand was given".into(),
        });
    };
    if REFUSED_COMMANDS.contains(first) {
        return Err(CliError::Refused {
            command: pretty.into(),
            reason: format!(
                "`{first}` starts or downloads something and cannot be run as a one-shot call \
                 with a timeout — see REFUSED_COMMANDS in cli.rs"
            )
            .into(),
        });
    }
    Ok(())
}

/// Refuse to put anything that looks like a ForgeLoop API key on a command line.
///
/// The CLI already refuses a plaintext key in `--api-key` and says why: a command line is readable
/// by every process on the machine, so a key that reaches one is a key that has to be treated as
/// disclosed. This is the same rule enforced one layer earlier, where a bug in a screen would
/// otherwise construct the argument. It matches `forgeloop.fleet.keys.BARE_KEY_RE` — the `fl-`
/// prefix and at least 32 token characters — rather than anything cleverer, because a public key
/// **id** is also `fl-`-adjacent and must keep working (`key revoke <id>` takes one).
fn reject_credentials(args: &[&str], pretty: &str) -> Result<(), CliError> {
    for arg in args {
        if looks_like_a_key(arg) {
            return Err(CliError::Refused {
                command: pretty.into(),
                reason: "that argument looks like an API key, and ForgeLoop never puts a key on a \
                         command line — every process on this machine can read one"
                    .into(),
            });
        }
    }
    Ok(())
}

/// `fl-` followed by 32 or more token characters. Mirrors `BARE_KEY_RE` in
/// `forgeloop/fleet/keys.py`; the threshold is what keeps a 12-character public key id from
/// tripping it.
fn looks_like_a_key(arg: &str) -> bool {
    let Some(rest) = arg.strip_prefix("fl-") else {
        return false;
    };
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    token.len() >= 32
}

// =================================================================================================
// The typed wrappers
//
// Deliberately thin, and deliberately returning `serde_json::Value`. Modelling the fleet's schema
// in Rust structs would mean maintaining a second definition of `Plan`, `HardwareProfile`,
// `Recommendation`, `MemoryEstimate` and `Candidate` — hundreds of fields whose owner is Python and
// whose shape changes when the fleet learns something. It would drift, and the drift would show up
// as a missing number on a screen rather than as a failing test.
//
// The one exception is `key_new`, which is typed because its value is a credential and the type
// exists to keep it out of a `Debug` line. See `MintedKey`.
// =================================================================================================

/// `fleet scan` — what this machine is. `bench` runs the ~1 s memory-bandwidth measurement; without
/// it the bandwidth fields come back `null` rather than a spec-sheet guess, and the UI must render
/// that absence rather than filling it in.
pub fn scan(bench: bool) -> Result<Value, CliError> {
    if bench {
        run_json_timeout(&["scan", "--bench"], SCAN_TIMEOUT)
    } else {
        run_json_timeout(&["scan"], SCAN_TIMEOUT)
    }
}

/// `fleet recommend` — which models this machine can run well.
///
/// Everything in the result is an estimate and the document says so per field (`expected.basis`,
/// the `caveats` list). A screen that renders `expected.decode_tps` without the word "estimated"
/// next to it undoes the fleet's work.
pub fn recommend(use_case: Option<&str>, top: u32, make_it_run: bool) -> Result<Value, CliError> {
    let top = top.to_string();
    let mut args: Vec<&str> = vec!["recommend", "--top", &top];
    if let Some(cases) = use_case.filter(|c| !c.trim().is_empty()) {
        args.push("--use-case");
        args.push(cases);
    }
    if make_it_run {
        args.push("--make-it-run");
    }
    run_json_timeout(&args, SCAN_TIMEOUT)
}

/// `fleet search` — Hub hits with a fit verdict per hit.
///
/// Every `fit` in the result carries `basis: "estimated-from-name"`: the size is inferred from the
/// parameter count in the repo's *name*, at one assumed format. It is a guess about a guess and the
/// UI has to label it as one. `fleet model` is the command that reads real file sizes.
pub fn search(query: &str, limit: u32) -> Result<Value, CliError> {
    let limit = limit.to_string();
    run_json_timeout(&["search", query, "--limit", &limit], NETWORK_TIMEOUT)
}

/// `fleet model` — one model's versions, each with the planner's own fit verdict.
pub fn model(reference: &str) -> Result<Value, CliError> {
    run_json_timeout(&["model", reference], NETWORK_TIMEOUT)
}

/// `fleet plan` — exactly how ForgeLoop would run this model here, before anything is downloaded.
///
/// `version` names one of the rows `fleet model` returned. `context` is a token count. Both are
/// optional; omitting them is what the CLI's own defaults are for.
pub fn plan(
    reference: &str,
    version: Option<&str>,
    context: Option<u32>,
) -> Result<Value, CliError> {
    let context = context.map(|c| c.to_string());
    let mut args: Vec<&str> = vec!["plan", reference];
    if let Some(tag) = version.filter(|v| !v.trim().is_empty()) {
        args.push("--version");
        args.push(tag);
    }
    if let Some(tokens) = context.as_deref() {
        args.push("--context");
        args.push(tokens);
    }
    run_json_timeout(&args, NETWORK_TIMEOUT)
}

/// `fleet connect` — the copy-pasteable setup for whatever the user wants to point at the model.
///
/// Cannot and does not return a key: the endpoint record holds none and the keystore holds only
/// hashes, so the recipes carry `PASTE_YOUR_KEY_HERE`. A UI that silently filled that in would be
/// inventing a credential.
///
/// A recorded endpoint that no longer answers is still `ok: true` with `reachable: false`. That is
/// the CLI's decision and the right one — the recipes are correct either way — so the screen shows
/// the recipes and a "nothing is answering there" note, not an error.
pub fn connect(tool: Option<&str>) -> Result<Value, CliError> {
    match tool.filter(|t| !t.trim().is_empty()) {
        Some(name) => run_json_timeout(&["connect", "--tool", name], LOCAL_TIMEOUT),
        None => run_json_timeout(&["connect"], LOCAL_TIMEOUT),
    }
}

/// `fleet cache` — what the fleet has stored on this disk.
pub fn cache() -> Result<Value, CliError> {
    run_json_timeout(&["cache"], CACHE_TIMEOUT)
}

/// `fleet key list` — every issued key, as metadata.
///
/// Metadata only, in `--json` as well as on screen. The keys are stored as SHA-256 digests, so
/// there is no path from this document back to a usable key — which is arithmetic, not policy, and
/// the UI should say so where a user might go looking.
pub fn key_list() -> Result<Value, CliError> {
    run_json_timeout(&["key", "list"], LOCAL_TIMEOUT)
}

/// `fleet key revoke <id>` — takes the short public id, never a key. Effective on the next request.
pub fn key_revoke(key_id: &str) -> Result<Value, CliError> {
    run_json_timeout(&["key", "revoke", key_id], LOCAL_TIMEOUT)
}

/// A key that was just minted. **The only typed struct in this module, and the only place a
/// plaintext key exists in this process.**
///
/// Typed for one reason: `Debug`. A `serde_json::Value` holding this document renders the key in
/// full into any `{:?}`, which is how a credential ends up in a log line, a panic message and a
/// test diff. `forgeloop.fleet.cli.Endpoint` overrides `__repr__` for exactly this and says so;
/// this is the same discipline on this side of the boundary.
///
/// Fields are the ones the UI reads. `key` is present because `key new` is the only command that
/// can ever produce one — the keystore holds a hash — so a caller asking for machine-readable
/// output has nowhere else to get the thing they just created.
#[derive(Clone, Serialize)]
pub struct MintedKey {
    pub key_id: String,
    pub name: String,
    /// The plaintext, readable exactly once. Never persisted by this app, never logged.
    pub key: String,
    pub created_at: String,
    /// `null` when the key does not expire.
    pub expires_at: Option<String>,
    /// The CLI's own sentence about the once-ness. Rendered verbatim so the warning the user sees
    /// is the warning the CLI wrote.
    pub warning: String,
}

impl std::fmt::Debug for MintedKey {
    /// Never renders [`MintedKey::key`]. A derived `Debug` is precisely the leak.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MintedKey")
            .field("key_id", &self.key_id)
            .field("name", &self.name)
            .field("key", &"<redacted>")
            .field("created_at", &self.created_at)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// `fleet key new` — mint a key and hand back the plaintext, once.
///
/// `expires_days` is a number of days; `None` mints a key that does not expire. Deserialises only
/// the fields listed on [`MintedKey`], which is the whole point of the type — everything else in
/// the document is the CLI's business.
pub fn key_new(name: Option<&str>, expires_days: Option<f64>) -> Result<MintedKey, CliError> {
    let expires = expires_days.map(|d| d.to_string());
    let mut args: Vec<&str> = vec!["key", "new"];
    if let Some(label) = name.filter(|n| !n.trim().is_empty()) {
        args.push("--name");
        args.push(label);
    }
    if let Some(days) = expires.as_deref() {
        args.push("--expires");
        args.push(days);
    }
    let document = run_json_timeout(&args, LOCAL_TIMEOUT)?;
    // `--name` is where a user pastes the key they were just shown, the accident
    // `looks_like_api_key` exists to catch upstream. `Masked` takes it out on conversion.
    let pretty = format!("forgeloop fleet {}", args.join(" "));

    let field = |name: &str| -> String {
        document
            .get(name)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let key = field("key");
    if key.is_empty() {
        // Exited 0 and produced no key. Reported as NotJson-adjacent rather than silently handing
        // the UI an empty credential to display.
        return Err(CliError::NotJson {
            command: pretty.into(),
            parse_error: "the document has no `key` field".into(),
            stdout_head: "(the key was withheld or the document changed shape)".into(),
            stderr: Masked::default(),
        });
    }
    Ok(MintedKey {
        key_id: field("key_id"),
        name: field("name"),
        key,
        created_at: field("created_at"),
        expires_at: document
            .get("expires_at")
            .and_then(Value::as_str)
            .map(str::to_string),
        warning: field("warning"),
    })
}

// =================================================================================================
// Process plumbing
// =================================================================================================

/// A finished subprocess.
pub(crate) struct Finished {
    pub stdout: String,
    pub stderr: String,
    pub status_ok: bool,
    pub code: Option<i32>,
}

impl Finished {
    pub(crate) fn code_text(&self) -> String {
        code_text(self.code)
    }
}

/// Why a subprocess produced no result at all.
pub(crate) enum RunFailure {
    /// It never started. Carries the operating system's own message.
    Spawn(String),
    /// It started and outstayed the timeout. Carries whatever it had written to stderr by then.
    TimedOut { stderr: String },
}

/// Spawn, drain both pipes, wait with a deadline, kill on overrun.
///
/// The pipes are drained on their own threads and that is not optional: a pipe buffer is ~64 KB on
/// Windows, and a child that fills stderr while the parent is not reading blocks forever — so a
/// wait-then-read implementation deadlocks on exactly the verbose failures whose output matters
/// most. Reading first and waiting second has the mirror-image problem with a timeout, hence the
/// threads.
///
/// The wait is a poll rather than a second thread holding the `Child`, because on timeout something
/// has to be able to call `kill`, and a thread parked in `wait()` owns the handle it would need.
/// Polling at [`POLL_INTERVAL`] costs one syscall every 20 ms against commands that take hundreds of
/// milliseconds at their fastest.
///
/// **The honest limit.** `kill` ends the direct child. A Python that had started a grandchild would
/// leave it running — which is why [`REFUSED_COMMANDS`] exists: no command this bridge will run
/// starts anything.
pub(crate) fn run_to_completion(
    mut command: Command,
    timeout: Duration,
) -> Result<Finished, RunFailure> {
    let mut child: Child = command
        .spawn()
        .map_err(|error| RunFailure::Spawn(error.to_string()))?;

    // Immediately, so a force-quit between here and the wait below does not leave it behind. See
    // `adopt_into_bridge_job` for the measurement that made this worth adding, and for why a
    // failure here is not a reason to abandon the call.
    adopt_into_bridge_job(&child);

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = std::thread::spawn(move || drain(stdout_pipe));
    let stderr_reader = std::thread::spawn(move || drain(stderr_pipe));

    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(error) => {
                // `try_wait` failing means the handle is unusable; there is nothing to wait for and
                // nothing to kill. Reported as a spawn failure because that is what it is from the
                // caller's point of view: no result, and the process is not ours any more.
                let _ = child.kill();
                return Err(RunFailure::Spawn(error.to_string()));
            }
        }
    };

    // Joined after the child is gone in both paths, so the pipes are closed and these return.
    // A panicked reader thread yields an empty stream rather than propagating: losing the text of
    // an error is bad, losing the error is worse.
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();

    match status {
        Some(status) => Ok(Finished {
            stdout,
            stderr,
            status_ok: status.success(),
            code: status.code(),
        }),
        None => Err(RunFailure::TimedOut { stderr }),
    }
}

fn drain<R: Read>(pipe: Option<R>) -> String {
    let Some(mut pipe) = pipe else {
        return String::new();
    };
    let mut buffer = Vec::new();
    // A read error mid-stream keeps what arrived. `from_utf8_lossy` and not `from_utf8`: the CLI
    // asks for UTF-8 (see the environment below) but a subprocess crashing inside a C library can
    // emit anything, and a decode error must not become the error the user sees.
    let _ = pipe.read_to_end(&mut buffer);
    String::from_utf8_lossy(&buffer).into_owned()
}

/// One job object for every CLI subprocess this bridge starts, so none of them outlives the app.
///
/// # Why this exists, given that these children are harmless
///
/// `session::guard` covers the one that matters — the `fleet serve` child and the `llama-server`
/// under it, which holds gigabytes of VRAM. These are the *other* children: `fleet scan`,
/// `fleet recommend`, `fleet search`, one per screen refresh. They hold no GPU, they cannot start a
/// grandchild ([`REFUSED_COMMANDS`] is what makes that true), and they exit on their own.
///
/// **Measured anyway, because "harmless" is a claim and this one was checked.** The release build
/// was started, given six seconds to reach its first paint, and force-killed with `taskkill /F`
/// (no `/T`, so nothing kills the tree for us). Two `python.exe` children — `fleet scan` and
/// `fleet recommend` — were still running afterwards, and were still running when looked at again;
/// they exited on their own within about a minute. So the old behaviour was: close the window and
/// two Python interpreters keep working, one of them running a memory-bandwidth benchmark and
/// shelling out to `nvidia-smi`, for up to [`SCAN_TIMEOUT`].
///
/// A minute of stray CPU is not the failure that matters. But the whole promise of this app's
/// teardown is *close the window and nothing is left behind*, and a promise with a footnote is how
/// the footnote grows. The mechanism was already here, already proven, and costs one call per
/// spawn.
///
/// # Why this one is best-effort and `session::guard`'s is not
///
/// [`guard::TreeGuard::adopt`] aborts the start when it fails, because running `fleet serve`
/// unguarded risks an orphaned model server. Here a failure returns the app to exactly the
/// behaviour described above: a bounded, self-terminating process. Refusing to run `fleet scan`
/// because a job object could not be created would turn a cosmetic problem into a dead Home screen.
///
/// [`guard::TreeGuard::adopt`]: crate::session::guard::TreeGuard::adopt
#[cfg(windows)]
fn adopt_into_bridge_job(child: &Child) {
    use std::os::windows::io::AsRawHandle as _;
    use std::sync::OnceLock;
    use win32job::{ExtendedLimitInfo, Job};

    /// Created once and never dropped before the process ends, which is the point:
    /// `KILL_ON_JOB_CLOSE` fires when the operating system closes the handle, and the operating
    /// system does that however the process dies. Nothing has to run for it to work.
    static JOB: OnceLock<Option<Job>> = OnceLock::new();

    let job = JOB.get_or_init(|| {
        let mut info = ExtendedLimitInfo::new();
        info.limit_kill_on_job_close();
        Job::create_with_limit_info(&info).ok()
    });
    if let Some(job) = job {
        // A pointer-to-integer cast, not a dereference; `win32job` does the Win32 call behind its
        // own safe API, which is what lets this crate keep `#![forbid(unsafe_code)]`.
        let _ = job.assign_process(child.as_raw_handle() as isize);
    }
}

/// No-op off Windows. The POSIX equivalent would be a process group plus a signal on exit, and
/// there is nothing to signal from: see the note in `main.rs` about `Drop` never running.
#[cfg(not(windows))]
fn adopt_into_bridge_job(_child: &Child) {}

/// `CREATE_NO_WINDOW`, so no console flashes behind the window.
///
/// Windows gives a GUI process's console-subsystem child a fresh console window unless told
/// otherwise, and the app calls the CLI on nearly every interaction. Without this flag the user
/// gets a black rectangle blinking on their screen several times a minute. `creation_flags` is safe
/// std API, so this costs the crate nothing against `#![forbid(unsafe_code)]`.
///
/// **It also covers the grandchild, and that was checked rather than assumed.** `llama-server` is
/// a console application spawned by Python, and `_default_spawn` in
/// `forgeloop/fleet/runtimes/llamacpp.py` passes `CREATE_NEW_PROCESS_GROUP` and *not*
/// `CREATE_NO_WINDOW` — so on the face of it a model start could put a console window on screen for
/// the whole session, which the flag here would do nothing about. Measured: a console child spawned
/// exactly that way from a parent created with `CREATE_NO_WINDOW` reports `MainWindowHandle = 0`.
/// A parent with no console does not hand one to its children, so the flag is inherited in effect
/// even though it is not inherited as a flag.
#[cfg(windows)]
pub(crate) fn hide_console(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

/// No-op off Windows: there is no console to flash.
#[cfg(not(windows))]
pub(crate) fn hide_console(_command: &mut Command) {}

/// The environment the CLI child gets. **An allowlist, applied after `env_clear`.**
///
/// A subprocess inherits everything by default, and "everything" on a developer's machine includes
/// every API key they have ever exported. This app spawns a process that writes logs and prints
/// diagnostics; a leaked credential in that output is a credential to rotate. So the child gets:
///
/// * a fixed list of names the operating system and Python need to function at all — omit
///   `SystemRoot` on Windows and `python.exe` fails to initialise the socket layer;
/// * anything named `FORGELOOP_*` or `HF_*` whose name does not look like a secret, so a user who
///   set `FORGELOOP_HOME` or `FORGELOOP_OFFLINE` gets the behaviour they asked for and the GUI sees
///   the same cache the terminal does;
/// * `PYTHONPATH` pointed at the checkout and UTF-8 forced, which is what `ForgeLoop.cmd` does and
///   for the same two reasons: a checkout that was never `pip install -e`-ed still runs, and a
///   console code page cannot mangle the document.
///
/// **The cost, stated.** `HF_TOKEN` is dropped by the secret rule, so a gated repository looks
/// gated to the GUI even for a user who can access it. That is a real limitation and the fix is to
/// use the CLI for that model; the alternative — passing credentials through to a child on the
/// grounds that they are the user's own — is how the general case gets lost.
pub(crate) fn child_env(root: &Path) -> Vec<(String, String)> {
    /// Names passed through verbatim. Nothing here is ForgeLoop's; it is the floor a process needs.
    #[cfg(windows)]
    const KEEP: &[&str] = &[
        "SystemRoot",
        "SystemDrive",
        "windir",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "USERNAME",
        "CUDA_PATH",
    ];
    #[cfg(not(windows))]
    const KEEP: &[&str] = &[
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "USER",
        "SHELL",
        "TERM",
        "LD_LIBRARY_PATH",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
    ];

    let mut env: Vec<(String, String)> = Vec::new();
    for (raw_name, raw_value) in std::env::vars_os() {
        let name = raw_name.to_string_lossy().into_owned();
        let keep_exact = KEEP
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(&name));
        let upper = name.to_uppercase();
        let keep_prefix = (upper.starts_with("FORGELOOP_") || upper.starts_with("HF_"))
            && !python::is_secretish(&raw_name);
        if keep_exact || keep_prefix {
            env.push((name, raw_value.to_string_lossy().into_owned()));
        }
    }

    // Set after the loop so they win over anything inherited. PYTHONPATH is replaced rather than
    // prepended: the allowlist above does not carry one through, so there is nothing to preserve
    // and a single deterministic value is easier to reason about in a bug report.
    env.retain(|(name, _)| !name.eq_ignore_ascii_case("PYTHONPATH"));
    env.push(("PYTHONPATH".to_string(), root.display().to_string()));
    env.push(("PYTHONIOENCODING".to_string(), "utf-8".to_string()));
    env.push(("PYTHONUTF8".to_string(), "1".to_string()));
    env
}

fn code_text(code: Option<i32>) -> String {
    code.map(|c| c.to_string())
        .unwrap_or_else(|| "unknown (killed by a signal)".to_string())
}

/// The last non-blank line of a stream. For a Python traceback that is the exception, which is the
/// one line worth putting in a title.
pub(crate) fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default()
        .to_string()
}

/// The tail of a stream, capped. See [`STREAM_CAP`] for why the tail.
fn cap(text: &str) -> String {
    if text.len() <= STREAM_CAP {
        return text.to_string();
    }
    // Cut on a character boundary at or after the target, so a multi-byte character is never split.
    let start = text.len() - STREAM_CAP;
    let start = (start..text.len())
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(text.len());
    format!("[earlier output trimmed]\n{}", &text[start..])
}

/// The head of a stream, capped. Used where the beginning is what identifies the problem — a stray
/// banner or a progress bar that reached stdout.
fn head(text: &str) -> String {
    if text.len() <= STREAM_CAP {
        return text.to_string();
    }
    let end = (0..=STREAM_CAP)
        .rev()
        .find(|i| text.is_char_boundary(*i))
        .unwrap_or(0);
    format!("{}\n[rest trimmed]", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::python::InterpreterKind;
    use std::path::PathBuf;

    /// An `Interpreter` pointing at a real Python-ish program, for the end-to-end plumbing tests.
    ///
    /// These use the host's own `py -3` / `python` on purpose: the thing under test is spawning,
    /// draining, timing out and parsing, and none of that can be exercised against a fake. When
    /// there is no Python at all the tests skip rather than fail — this crate must stay buildable
    /// on a machine that has not got one, which is the whole reason `python.rs` exists.
    fn host_python() -> Option<Interpreter> {
        for argv in [
            vec!["py".to_string(), "-3".to_string()],
            vec!["python".to_string()],
            vec!["python3".to_string()],
        ] {
            let mut command = Command::new(&argv[0]);
            command
                .args(&argv[1..])
                .arg("-c")
                .arg("print(1)")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            hide_console(&mut command);
            if let Ok(finished) = run_to_completion(command, Duration::from_secs(20)) {
                if finished.status_ok {
                    return Some(Interpreter {
                        argv,
                        kind: InterpreterKind::Path,
                        detail: "test".to_string(),
                        version: (3, 10),
                        sees_forgeloop: false,
                        repo_root: std::env::temp_dir(),
                    });
                }
            }
        }
        None
    }

    /// An [`Interpreter`] whose `repo_root` holds a **fake `forgeloop.cli`** that runs `body`.
    ///
    /// `run_json_with` always builds `<python> -m forgeloop.cli fleet <args> --json` with
    /// `PYTHONPATH` and the working directory pointed at `repo_root`, so a temp checkout containing
    /// `forgeloop/cli.py` is the only way to drive the whole path — argument construction, both
    /// pipes, the exit code, the parse — against output this test chooses. Without it the parse
    /// branches can only be tested by hand-constructing the error they were supposed to produce,
    /// which is a test of the assertion rather than of the code.
    ///
    /// Named after the test so two of them cannot collide, and left behind on failure so the
    /// generated `cli.py` can be read.
    fn fake_cli(name: &str, body: &str) -> Option<Interpreter> {
        let interp = host_python()?;
        let root = std::env::temp_dir().join(format!("forgeloop-desktop-{name}"));
        let package = root.join("forgeloop");
        std::fs::create_dir_all(&package).expect("a writable temp dir");
        std::fs::write(package.join("__init__.py"), b"").expect("write __init__");
        std::fs::write(package.join("cli.py"), body.as_bytes()).expect("write cli");
        Some(Interpreter {
            repo_root: root,
            ..interp
        })
    }

    /// Run an arbitrary Python program through the same plumbing `run_json_with` uses.
    fn run_source(
        interp: &Interpreter,
        source: &str,
        timeout: Duration,
    ) -> Result<Finished, RunFailure> {
        let mut command = Command::new(&interp.argv[0]);
        command
            .args(&interp.argv[1..])
            .arg("-c")
            .arg(source)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        hide_console(&mut command);
        run_to_completion(command, timeout)
    }

    #[test]
    fn a_missing_program_is_a_spawn_failure_and_not_a_panic() {
        let mut command = Command::new("forgeloop-definitely-not-a-program");
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
        hide_console(&mut command);
        match run_to_completion(command, Duration::from_secs(5)) {
            Err(RunFailure::Spawn(message)) => assert!(!message.is_empty()),
            _ => panic!("a missing program must not start"),
        }
    }

    #[test]
    fn a_slow_child_is_killed_and_reported_as_a_timeout() {
        let Some(interp) = host_python() else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        let started = Instant::now();
        let outcome = run_source(
            &interp,
            "import time; time.sleep(30)",
            Duration::from_millis(600),
        );
        assert!(
            matches!(outcome, Err(RunFailure::TimedOut { .. })),
            "expected a timeout"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the timeout must actually cut the wait short"
        );
    }

    #[test]
    fn stdout_and_stderr_are_captured_separately() {
        // The property the whole bridge rests on: the document is on stdout and the chatter is on
        // stderr, and mixing them would make every result unparseable.
        let Some(interp) = host_python() else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        let finished = run_source(
            &interp,
            "import sys;sys.stderr.write('chatter\\n');print('{\"ok\": true}')",
            Duration::from_secs(30),
        )
        .unwrap_or_else(|_| panic!("the probe should have run"));
        assert!(finished.status_ok);
        assert!(
            finished.stdout.contains("\"ok\""),
            "stdout: {:?}",
            finished.stdout
        );
        assert!(
            finished.stderr.contains("chatter"),
            "stderr: {:?}",
            finished.stderr
        );
        assert!(
            !finished.stdout.contains("chatter"),
            "the streams must not be merged"
        );
    }

    #[test]
    fn a_child_that_floods_stderr_still_finishes() {
        // Without the draining threads this deadlocks: the child blocks on a full pipe and the
        // parent blocks waiting for a child that will never exit. Half a megabyte is comfortably
        // past every pipe buffer size in play.
        let Some(interp) = host_python() else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        let finished = run_source(
            &interp,
            "import sys;sys.stderr.write('x'*500000);print('done')",
            Duration::from_secs(60),
        )
        .unwrap_or_else(|_| panic!("a noisy child must not hang"));
        assert!(finished.status_ok);
        assert_eq!(finished.stderr.len(), 500_000);
    }

    #[test]
    fn a_non_zero_exit_keeps_the_reason_the_cli_wrote_on_stderr() {
        let Some(interp) = host_python() else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        let finished = run_source(
            &interp,
            "import sys;sys.stderr.write('error: offline\\n');sys.exit(1)",
            Duration::from_secs(30),
        )
        .unwrap_or_else(|_| panic!("it should have run"));
        assert!(!finished.status_ok);
        assert_eq!(finished.code, Some(1));
        assert_eq!(last_line(&finished.stderr), "error: offline");
    }

    #[test]
    fn refused_commands_never_reach_a_subprocess() {
        for command in REFUSED_COMMANDS {
            let error = reject_refused(&[command], "test").expect_err("must be refused");
            assert!(
                matches!(error, CliError::Refused { .. }),
                "{command} was allowed"
            );
        }
        reject_refused(&["scan"], "test").expect("scan is fine");
    }

    #[test]
    fn a_plaintext_key_argument_is_refused_and_a_public_id_is_not() {
        // 44 characters after the prefix - what `keys.generate` actually mints.
        let key = format!("fl-{}", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8");
        let error = reject_credentials(&["key", "revoke", &key], "test").expect_err("must refuse");
        assert!(matches!(error, CliError::Refused { .. }));
        // A public key id is 12 characters and has to keep working: `key revoke` takes one.
        reject_credentials(&["key", "revoke", "fl-abc123def456"], "test")
            .expect("a public id is not a key");
        reject_credentials(&["search", "qwen3 coder"], "test")
            .expect("ordinary arguments are fine");
    }

    /// A checkout whose path has a space and a non-ASCII character in it still works.
    ///
    /// Three separate things have to be right at once and each has been a real bug in some
    /// program: the path is passed as an argument vector rather than through a shell (so a space
    /// cannot split it), `PYTHONPATH` is set to the same string (so a space cannot split *that*
    /// either — it is one value, not a list), and `PYTHONUTF8`/`PYTHONIOENCODING` are forced (so
    /// the interpreter can import from a directory the console code page cannot spell). `Program
    /// Files` supplies the space on every Windows machine and a user name supplies the accent on a
    /// great many; a checkout under `C:\Users\José\Mes Modèles\forgeloop` is not an exotic case.
    ///
    /// Driven through `run_json_with` rather than asserted about `child_env`, because the failure
    /// is a subprocess that cannot import its own package, and only running one shows that.
    #[test]
    fn a_checkout_path_with_a_space_and_an_accent_still_runs() {
        let body = "print('{\"ok\": true, \"where\": \"here\"}')\n";
        let Some(interp) = fake_cli("Mes Modèles — probe", body) else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        assert!(
            interp.repo_root.display().to_string().contains(' '),
            "the point of this test is the space"
        );
        let value = run_json_with(&interp, &["cache"], Duration::from_secs(60))
            .expect("a path with a space and an accent is not a reason to fail");
        assert_eq!(value["ok"], true);
    }

    /// A `CliError` built by hand, far from `run_json_with`, still cannot carry a key.
    ///
    /// This is the difference between the fix that was made and the fix that looked sufficient.
    /// Masking inside `run_json_with` covers every construction site that exists *today*; typing
    /// the fields as [`Masked`] covers the one somebody adds next. `commands.rs` already builds a
    /// `Spawn` outside this module, so the second site was not hypothetical.
    #[test]
    fn a_hand_built_error_is_masked_by_its_type_not_by_its_call_site() {
        const KEY: &str = "fl-Zx8Qw2LmP0aTvB7nRcYuKj1EdHsGiF4oWqA6XyNzM3U";
        let error = CliError::NotJson {
            command: format!("forgeloop fleet key new --name {KEY}").into(),
            parse_error: "trailing characters".into(),
            stdout_head: format!("{{\"key\": \"{KEY}\"}}").into(),
            stderr: format!("note: {KEY}").into(),
        };
        let json = serde_json::to_string(&error).expect("serialises");
        assert!(
            !json.contains(KEY),
            "serialised form leaked the key: {json}"
        );
        assert!(
            !format!("{error:?}").contains(KEY),
            "the Debug form leaked the key, which is what `start` writes into a UI detail"
        );
        assert!(
            !error.summary().contains(KEY),
            "the one-line summary leaked the key"
        );
        assert!(json.contains(crate::redact::KEY_REDACTION));

        // And text with nothing key-shaped in it comes through untouched — masking that ate
        // ordinary diagnostics would be its own defect. `Masked`'s `PartialEq<&str>` is what lets
        // this read as an ordinary comparison.
        let CliError::NotJson { parse_error, .. } = &error else {
            panic!("built as NotJson");
        };
        assert_eq!(parse_error, &"trailing characters");
    }

    /// The guard against a key on a command line must not report the violation by quoting the key.
    ///
    /// `CliError::Refused` carries the rendered command line, and `ipc.js`'s `refused` handler puts
    /// that string in `detail`, which `errorNotice` renders into a **copy field**. So the one error
    /// whose whole subject is "this argument is a credential" was the one that published it. The
    /// fix is upstream of the check: `pretty` is masked as it is built, and the check still reads
    /// the raw `args`, so refusing is unaffected.
    #[test]
    fn refusing_a_key_argument_does_not_echo_the_key_back() {
        let key = format!("fl-{}", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8");
        let args = ["key", "revoke", key.as_str()];
        let pretty = redact_keys(&format!("forgeloop fleet {}", args.join(" ")));
        let error = reject_credentials(&args, &pretty).expect_err("must refuse");

        let rendered = serde_json::to_string(&error).expect("serialises");
        assert!(
            !rendered.contains(&key),
            "the refusal quoted the key: {rendered}"
        );
        assert!(
            rendered.contains(crate::redact::KEY_REDACTION),
            "and it still shows where the offending argument was: {rendered}"
        );
    }

    /// The leak the frontend's `mintErrorNotice` named and could only half-close.
    ///
    /// `key new --json` is the one document in ForgeLoop carrying a plaintext key, and `NotJson`
    /// exists to quote raw stdout back at the window. This drives the real path — a stub
    /// interpreter that prints a `key new` document with one stray line before it, which is what a
    /// library writing a warning to stdout produces — and asserts the key does not survive into the
    /// error. The success path is asserted in the same breath, because masking it would break the
    /// creation dialog, which is the one place a key is *supposed* to appear.
    #[test]
    fn a_key_new_document_that_will_not_parse_is_masked_before_it_reaches_the_window() {
        const KEY: &str = "fl-Zx8Qw2LmP0aTvB7nRcYuKj1EdHsGiF4oWqA6XyNzM3U";
        let document = format!(
            r#"{{"command":"key","ok":true,"action":"new","key":"{KEY}","key_id":"e4b5"}}"#
        );

        // Stray output first, then the document: exactly the shape a library writing a warning to
        // stdout produces, and exactly the shape that makes the parse fail.
        let dirty =
            format!("print('DeprecationWarning: something is deprecated')\nprint({document:?})\n");
        let Some(interp) = fake_cli("mint-dirty", &dirty) else {
            eprintln!("skipped: no Python on this machine");
            return;
        };
        let error = run_json_with(&interp, &["key", "new"], Duration::from_secs(60))
            .expect_err("stray stdout means the document does not parse");

        let rendered = serde_json::to_string(&error).expect("serialises");
        assert!(
            !rendered.contains(KEY),
            "the key reached the error the window renders: {rendered}"
        );
        assert!(
            rendered.contains("DeprecationWarning"),
            "the diagnostic value of stdout_head is kept: {rendered}"
        );

        // And the success path is untouched: this is how the creation dialog gets the key at all.
        let clean = fake_cli("mint-clean", &format!("print({document:?})\n")).expect("python");
        let value = run_json_with(&clean, &["key", "new"], Duration::from_secs(60))
            .expect("a clean document parses");
        assert_eq!(value["key"], KEY, "masking must not reach the success path");
    }

    #[test]
    fn the_child_environment_is_an_allowlist_and_forces_utf8() {
        let root = PathBuf::from("C:/checkout");
        let env = child_env(&root);
        let names: Vec<&str> = env.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.iter().any(|n| n.eq_ignore_ascii_case("PYTHONPATH")));
        assert!(names.contains(&"PYTHONIOENCODING"));
        assert!(names.contains(&"PYTHONUTF8"));
        assert!(
            !names
                .iter()
                .any(|n| python::is_secretish(std::ffi::OsStr::new(n))),
            "a secret-looking name reached the child: {names:?}"
        );
        let pythonpath = env
            .iter()
            .rev()
            .find(|(n, _)| n.eq_ignore_ascii_case("PYTHONPATH"))
            .map(|(_, v)| v.clone())
            .expect("PYTHONPATH is set");
        assert_eq!(pythonpath, root.display().to_string());
    }

    #[test]
    fn a_minted_key_never_appears_in_a_debug_line() {
        let minted = MintedKey {
            key_id: "abc123def456".to_string(),
            name: "laptop".to_string(),
            key: "fl-SUPERSECRETVALUE".to_string(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            expires_at: None,
            warning: "once".to_string(),
        };
        let rendered = format!("{minted:?}");
        assert!(
            !rendered.contains("SUPERSECRET"),
            "Debug leaked the key: {rendered}"
        );
        assert!(rendered.contains("<redacted>"));
        // ...and it is still in the serialised form, which is where the UI reads it from.
        let json = serde_json::to_string(&minted).expect("serialises");
        assert!(json.contains("fl-SUPERSECRETVALUE"));
    }

    #[test]
    fn errors_serialise_with_a_kind_the_ui_can_switch_on() {
        let error = CliError::TimedOut {
            command: "forgeloop fleet scan".into(),
            seconds: 120,
            stderr: "measuring...".into(),
        };
        let json = serde_json::to_value(&error).expect("serialises");
        assert_eq!(json["kind"], "timed_out");
        assert_eq!(json["seconds"], 120);
        assert!(error.summary().contains("120"));
    }

    #[test]
    fn a_capped_stream_keeps_the_tail_and_a_capped_head_keeps_the_front() {
        let long = format!("{}LAST LINE", "a".repeat(STREAM_CAP * 2));
        assert!(cap(&long).ends_with("LAST LINE"));
        assert!(cap(&long).starts_with("[earlier output trimmed]"));
        assert!(head(&long).starts_with("aaa"));
        assert!(head(&long).ends_with("[rest trimmed]"));
        // Multi-byte characters must not be split down the middle.
        let unicode = "é".repeat(STREAM_CAP);
        let _ = cap(&unicode);
        let _ = head(&unicode);
    }

    #[test]
    fn the_whole_bridge_works_against_this_checkout() {
        // The one test that exercises everything at once: find the checkout from this test
        // binary's own location, find an interpreter, run a real `forgeloop fleet cache --json`,
        // and parse it. Every other test here isolates one link in that chain, and a chain of
        // passing links is not a working chain -- the failures this catches are the ones between
        // the pieces, like a `PYTHONPATH` that is right in `child_env`'s test and wrong in the
        // command that uses it.
        //
        // `fleet cache` and not something more interesting: it touches no network, no GPU and no
        // model, so it is the cheapest command that still goes through argument parsing, `Deps`,
        // the cache root and the JSON writer.
        //
        // Skips rather than fails when there is no interpreter. That is not the test being lenient
        // -- it is the property `python.rs` exists to provide, asserted here: this crate must build
        // and test on a machine with no ForgeLoop environment on it.
        let resolved = interpreter();
        let Ok(interp) = resolved.as_ref() else {
            eprintln!("skipped: no interpreter on this machine (which is a supported state)");
            return;
        };
        assert!(interp
            .repo_root
            .join("forgeloop")
            .join("fleet")
            .join("cli.py")
            .is_file());

        match run_json_with(interp, &["cache"], Duration::from_secs(60)) {
            Ok(document) => {
                assert_eq!(document["command"], "cache");
                assert!(
                    document["root"].is_string(),
                    "the document has no cache root: {document}"
                );
            }
            Err(error) => panic!("the bridge could not reach the CLI: {error} ({error:?})"),
        }
    }
}
