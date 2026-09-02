//! The managed model server: one `forgeloop fleet serve` child, supervised.
//!
//! `serve` is not like the other fleet commands. Every one of those answers a question and exits,
//! which is why `cli.rs` can run them to completion and parse a document — and why it *refuses*
//! this one. `serve` plans, downloads, installs a runtime if it has to, loads several gigabytes of
//! weights, opens a port, and then blocks forever holding it. It has to be a long-lived child with
//! its output streamed, not a call that returns.
//!
//! Nothing here re-implements any of that. This module starts the CLI, reads what it says, watches
//! the port it opens, and kills it when it must. Placement, memory arithmetic, the recovery ladder,
//! key policy and the gateway all stay in Python where they are tested.
//!
//! # What `serve --json` actually does, and how this module is shaped around it
//!
//! Read `_cmd_serve` in `forgeloop/fleet/cli.py` alongside this. The two facts that matter:
//!
//! * **stdout carries exactly one JSON document, and only once the server is up.** In `--json`
//!   mode the `Out` class sends every human-readable line to *stderr* so it cannot corrupt the
//!   document, and `json_obj` writes the one document to stdout — after the launch, after the
//!   optional benchmark. So stdout is a single event ("here is your endpoint"), and stderr is the
//!   narration.
//! * **Both streams are line-flushed.** `Out._write` flushes every line explicitly, with a comment
//!   explaining that `serve` prints and then blocks, so a block-buffered pipe would deliver
//!   nothing for hours. That is what makes reading progress line-by-line work at all.
//!
//! # The starting state is real, and it is long
//!
//! Between the spawn and the endpoint there is a plan, possibly a multi-gigabyte download, and
//! then a model load that on this machine takes **over two minutes** for a 17 GiB model. A UI that
//! shows a spinner for that is a UI people force-quit. So `Starting` is a first-class state with
//! the CLI's own words in it: every line the child prints becomes a [`UiEvent::Log`], and a
//! heartbeat [`UiEvent::Progress`] carries the elapsed time and the last line so the window is
//! never silent.
//!
//! What this module deliberately does **not** do is read meaning out of those lines. The phase
//! ([`StartPhase`]) is decided by things with a shape — a process exists, a socket refuses, a
//! socket answers 503, a socket answers 200, a document arrived — never by matching English. The
//! CLI's prose belongs to the CLI, and a Rust `if line.contains("downloading")` would be a copy of
//! its wording that silently rots the first time somebody improves a sentence.
//!
//! **Honest limit.** During the model load itself, `fleet serve` prints nothing: it is blocked
//! inside `LlamaCppAdapter.launch`, which polls `/health` while llama-server writes its loader
//! output to a *log file* (never a pipe — `_default_spawn` explains that a pipe nobody drains
//! deadlocks a loader printing a progress bar per tensor). With a gateway in front, that port does
//! not open until the model is loaded, so the health probe sees connection-refused for the whole
//! load and [`StartPhase::Loading`] is only reachable on the no-gateway path. For those two
//! minutes the honest signals are the elapsed clock and the last line printed, and that is exactly
//! what the heartbeat carries. The real fix is a progress stream from the CLI — a `--json` line
//! protocol, or the runtime's `log_path` in the serve document so this side could tail it — and it
//! belongs in Python, not here.
//!
//! # Teardown, which matters more than the happy path
//!
//! An orphaned `llama-server` holds several gigabytes of VRAM until the machine is rebooted, and
//! the user has no way to connect a full GPU to an app they closed an hour ago. Getting this wrong
//! is worse than failing to start. See [`guard`] for the mechanism and for the measurements that
//! chose it.

use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

use crate::chat::{ChatEndpoint, ChatManager};
use crate::cli::{self, MintedKey};
use crate::events::{
    Emitter, ErrorCode, ErrorPayload, HealthReading, LogStream, ServeEndpoint, SessionSnapshot,
    SessionState, StartPhase, UiEvent, LOG_TAIL_LINES,
};

/// The name this app gives the keys it mints, so it can recognise its own leftovers.
///
/// A key minted for a session that ended in a crash is never revoked by that session — there was
/// nobody left to revoke it. [`ModelSupervisor::start`] sweeps active keys with this exact name
/// before minting a new one, which keeps a machine from accumulating one dead-but-active
/// credential per crash. It only ever touches keys with this name, and a live app holds exactly
/// one session, so anything else wearing it is by construction a leftover.
pub const DESKTOP_KEY_NAME: &str = "ForgeLoop desktop";

/// How long a start may take before it is called a failure.
///
/// Generous, because this covers the plan, a possible multi-gigabyte download, a possible runtime
/// install and the model load — a cold first run of a large model legitimately spends most of an
/// hour here. The deadline is a backstop against a wedged child, not the primary failure detector:
/// that is the child *exiting*, which is noticed within a poll interval.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// How often to probe `/health` and to emit a heartbeat.
///
/// One second. Fast enough that the endpoint is declared ready promptly and that the elapsed
/// counter in the window ticks like a clock; slow enough that a two-minute load costs about 120
/// probes against a loopback port, which is nothing.
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// How long a single health probe may take before it counts as "not answering".
///
/// Short: this is a loopback socket. A probe that takes more than this is not a slow server, it is
/// a server that is not going to answer, and the next tick will ask again anyway.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);

/// How long to wait for the child to die after a stop before reporting it anyway.
const STOP_GRACE: Duration = Duration::from_secs(10);

/// How long to let the output pumps finish after the child has exited, before deciding why.
///
/// The exit and the last bytes are two events on two tasks and the exit usually arrives first —
/// `fleet serve` writes its refusal document and exits in the same breath. Without this pause the
/// supervisor reads an empty buffer and reports "it stopped" for every failure the CLI had already
/// explained in a sentence. Measured need is milliseconds; a quarter of a second is imperceptible
/// against a start that has already taken a minute, and it is only ever paid on the failure path.
const DRAIN_GRACE: Duration = Duration::from_millis(250);

/// How often to check that a session that is already `Ready` still has a live child.
///
/// Slower than [`POLL_INTERVAL`] because nothing is waiting on the answer: this only has to notice
/// a death before the user's next message does, and `try_wait` on a handle we already hold costs
/// nothing either way.
const LIVENESS_INTERVAL: Duration = Duration::from_secs(2);

// =================================================================================================
// Options
// =================================================================================================

/// What to start, and how.
///
/// Every field maps to a `fleet serve` flag and nothing here invents behaviour. In particular
/// there is no "context size" arithmetic and no port picking: `--context` and `--port` are passed
/// through, and when they are not set the planner chooses, which is its job.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StartOptions {
    /// A hub repo, a `repo:FORMAT`, a URL, or a local path — whatever `fleet serve` takes.
    pub reference: String,

    /// `--context N`. `None` leaves it to the planner.
    #[serde(default)]
    pub context: Option<u32>,

    /// `--port N`, the port a client connects to.
    ///
    /// Worth setting even though the planner picks a good one: with a port known before the launch,
    /// the health probe can run from the first second instead of waiting for the endpoint document,
    /// which is what makes [`StartPhase::Loading`] observable at all. (With a gateway in front it
    /// still is not — see the module docs.)
    #[serde(default)]
    pub port: Option<u16>,

    /// Run the short benchmark after the launch (the CLI's default; `false` passes `--no-bench`).
    ///
    /// On by default because a measured decode rate is the only speed number this app is allowed
    /// to show — `serve --json`'s `measured` block — and skipping it means the UI must show no
    /// speed at all rather than a prediction dressed as a reading. A successful measurement costs
    /// about half a minute: the endpoint document, and therefore [`SessionState::Ready`], arrives
    /// that much later than the port opens.
    ///
    /// **With [`StartOptions::auth`] also on — which is the GUI's default — it does not currently
    /// succeed**, and the cost is therefore one refused request rather than half a minute.
    /// `serve --api-key <id>` locks llama-server with `--api-key-file` and `bench.run_benchmark`
    /// constructs its client without the `api_key` its own signature accepts, so the decode phase
    /// takes an HTTP 401 and the whole `measured` block comes back `ok: false`. The screens gate on
    /// that and say "not measured for this run". The fix is in `forgeloop/fleet/bench.py`, not
    /// here, and this flag stays on so the app benefits from it the day it lands.
    #[serde(default = "yes")]
    pub bench: bool,

    /// Put an authenticated gateway in front (`--api-key <id>` with a freshly minted key).
    ///
    /// On by default, and it is the reason chat can keep its credential out of the webview. Turning
    /// it off passes `--no-auth`, which serves the OpenAI *and* Anthropic shapes with no key to
    /// every process on this machine — the CLI's own description, and it is opt-in there for the
    /// same reason it is opt-in here.
    #[serde(default = "yes")]
    pub auth: bool,

    /// Answer the CLI's download question with yes (`--yes`).
    ///
    /// **This moves a consent gate, and the GUI owns the other end of it.** `fleet serve` shows
    /// the plan and the download size and asks before it touches the network or the GPU; a child
    /// with no terminal cannot be asked, so this app must have shown the same plan (from
    /// `fleet plan --json`) and got an answer before calling `start`. Setting this to `false`
    /// makes the CLI decline immediately, because its prompt reads EOF from a null stdin.
    #[serde(default = "yes")]
    pub assume_yes: bool,

    /// Seconds before a start that has produced no endpoint is called a failure.
    #[serde(default)]
    pub timeout_s: Option<u64>,

    /// Stop an existing managed session instead of refusing.
    ///
    /// The rule is one managed session at a time, and there are exactly two defensible answers to
    /// "start a second": replace, or refuse. Both are here, the caller picks, and neither silently
    /// leaves two model servers holding VRAM.
    #[serde(default)]
    pub replace_existing: bool,
}

fn yes() -> bool {
    true
}

impl StartOptions {
    /// The `fleet serve` arguments, in order. Pure, so the test can read the command line without
    /// starting anything.
    ///
    /// `--json` and `--yes` are appended here rather than by a caller so there is exactly one shape
    /// of command line. `key_id` is a *public id*, never a key: `_select_keys` in the CLI refuses a
    /// plaintext loudly, and it is right to — a command line is readable by every other process on
    /// the machine.
    pub fn argv(&self, key_id: Option<&str>) -> Vec<String> {
        let mut args: Vec<String> = vec!["serve".into(), self.reference.clone(), "--json".into()];
        if self.assume_yes {
            args.push("--yes".into());
        }
        if !self.bench {
            args.push("--no-bench".into());
        }
        if let Some(context) = self.context {
            args.push("--context".into());
            args.push(context.to_string());
        }
        if let Some(port) = self.port {
            args.push("--port".into());
            args.push(port.to_string());
        }
        match (self.auth, key_id) {
            (true, Some(id)) => {
                args.push("--api-key".into());
                args.push(id.to_string());
            }
            (true, None) => {
                // A bare `--api-key` means "every key I have issued". Reachable only if minting
                // failed; the CLI then refuses under --json rather than minting, which is its rule
                // and a good one.
                args.push("--api-key".into());
            }
            (false, _) => args.push("--no-auth".into()),
        }
        args
    }
}

// =================================================================================================
// The health poll, as a state machine
// =================================================================================================

/// What one `GET {base}/health` saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Probe {
    /// Nothing is listening on that port yet, or the connection failed.
    Refused,
    /// Something answered. `body` is kept because llama.cpp puts its own account of itself there
    /// while loading, and the server's words are better than ours.
    Answered { status: u16, body: String },
}

/// What the supervisor should do next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PollVerdict {
    /// Not ready. The phase is what the UI should show.
    Waiting(StartPhase),
    /// `/health` returned 200.
    Answering,
    /// The child exited before anything answered.
    ChildGone,
    /// The deadline passed.
    TimedOut,
}

/// Decides, from probes and liveness, whether a start is progressing, finished or lost.
///
/// Split out as a pure state machine with no sockets and no clock of its own so the interesting
/// part is testable exhaustively: the real loop supplies an elapsed time and a [`Probe`], a test
/// supplies a scripted sequence of them, and both drive identical logic. Everything this type
/// knows is in its arguments.
///
/// **Phases only move forward.** A transient refusal after the port has started answering must not
/// walk the UI backwards from "loading" to "starting"; the user reads that as the app losing
/// progress it had already made. The high-water mark is kept here rather than in the renderer so
/// there is one definition of it.
#[derive(Debug)]
pub struct HealthPoll {
    timeout: Duration,
    phase: StartPhase,
    last: Option<HealthReading>,
}

impl HealthPoll {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            phase: StartPhase::Preparing,
            last: None,
        }
    }

    /// The furthest phase reached so far.
    pub fn phase(&self) -> StartPhase {
        self.phase
    }

    /// The most recent probe, as an event payload.
    pub fn last(&self) -> Option<&HealthReading> {
        self.last.as_ref()
    }

    /// Fold one observation in.
    ///
    /// `probe` is `None` when there was nothing to probe — the endpoint's port is not known yet,
    /// which is the normal state until either `--port` was passed or the endpoint document has
    /// arrived.
    pub fn observe(
        &mut self,
        elapsed: Duration,
        child_alive: bool,
        probe: Option<Probe>,
    ) -> PollVerdict {
        if let Some(probe) = &probe {
            let (status, detail) = match probe {
                Probe::Refused => (None, String::new()),
                Probe::Answered { status, body } => (Some(*status), health_detail(body)),
            };
            self.last = Some(HealthReading {
                status,
                detail,
                at_elapsed_s: elapsed.as_secs_f64(),
            });
        }

        match probe {
            // 200 is the only answer that means ready. The gateway answers it as soon as it is
            // listening and deliberately does not ask the upstream (see the gateway module docs),
            // and llama-server answers it only once the weights are in — so on both paths a 200
            // here means the address the client will be given is answering.
            Some(Probe::Answered { status: 200, .. }) => {
                self.advance(StartPhase::EndpointUp);
                return PollVerdict::Answering;
            }
            // llama.cpp's own "still loading the model" answer. The one status that tells us the
            // long phase has actually begun rather than merely not finished.
            Some(Probe::Answered { status: 503, .. }) => self.advance(StartPhase::Loading),
            // Anything else answering is a surprise, not readiness. Stay put and ask again.
            Some(Probe::Answered { .. }) | Some(Probe::Refused) | None => {}
        }

        // Liveness is checked after the probe, not before, so a server that became ready in the
        // same instant its parent exited is still reported ready. That ordering matters for a
        // `serve` that was killed from another terminal between the probe and the poll.
        if !child_alive {
            return PollVerdict::ChildGone;
        }
        if elapsed >= self.timeout {
            return PollVerdict::TimedOut;
        }
        PollVerdict::Waiting(self.phase)
    }

    fn advance(&mut self, phase: StartPhase) {
        let rank = |p: StartPhase| match p {
            StartPhase::Preparing => 0,
            StartPhase::Loading => 1,
            StartPhase::EndpointUp => 2,
        };
        if rank(phase) > rank(self.phase) {
            self.phase = phase;
        }
    }
}

/// The server's own explanation from a health body, if it offered one.
///
/// llama.cpp answers a loading `/health` with a JSON error envelope; the gateway answers 200 with
/// an empty body. Anything unrecognised is passed through as a short excerpt rather than dropped,
/// because an unexpected body is exactly when a human wants to see the raw thing.
fn health_detail(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        for path in [&["error", "message"][..], &["status"][..], &["message"][..]] {
            let mut cursor = &value;
            let mut ok = true;
            for key in path {
                match cursor.get(*key) {
                    Some(next) => cursor = next,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if let Some(text) = cursor.as_str() {
                    if !text.is_empty() {
                        return text.to_string();
                    }
                }
            }
        }
    }
    trimmed.chars().take(200).collect()
}

/// Turn an OpenAI base (`http://host:port/v1`) into the root that carries `/health`.
///
/// The `/v1` suffix is the OpenAI SDK's convention and the gateway follows it
/// (`openai_base_url = f"{base_url}/v1"`); `/health` hangs off the root, on the gateway and on
/// llama-server alike. Doing this by trimming rather than by parsing keeps a hostname with a path
/// prefix working if one ever appears.
pub fn health_url(openai_base_url: &str) -> String {
    let root = openai_base_url.trim_end_matches('/');
    let root = root.strip_suffix("/v1").unwrap_or(root);
    format!("{}/health", root.trim_end_matches('/'))
}

// =================================================================================================
// Teardown
// =================================================================================================

/// Killing the whole process tree, reliably, including when this app is not around to ask.
///
/// **The problem, stated precisely.** `fleet serve` is a Python process. It spawns `llama-server`
/// as a grandchild, in its *own* process group (`_default_spawn` in
/// `forgeloop/fleet/runtimes/llamacpp.py`), and cleans it up in a `finally: session.stop()`. So
/// the polite shutdown is "make Python raise `KeyboardInterrupt`, let its `finally` run". Killing
/// the Python process without that leaves `llama-server` running, holding gigabytes of VRAM, with
/// no window left to explain why the GPU is full.
///
/// **On Windows the polite path does not exist, and this was measured rather than assumed.**
///
/// * `GenerateConsoleCtrlEvent(CTRL_C_EVENT, pid)` against a child created with
///   `CREATE_NEW_PROCESS_GROUP` returns success and the child never receives it — the documented
///   behaviour, confirmed here: the child was still alive after six seconds.
/// * `GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid)` does reach it, and kills it with
///   `STATUS_CONTROL_C_EXIT` (0xC000013A) **without running `finally`** — confirmed here: the
///   child printed neither its `except KeyboardInterrupt` line nor its `finally` line.
///
/// So on Windows there is no signal that gets `session.stop()` to run, and a job object is not a
/// backstop for a polite path — it is the only path.
///
/// **What a job object gives.** A job with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` kills every
/// process in it when the last handle to the job closes. This app holds that handle, so the tree
/// dies when the app exits cleanly, when it panics, and when it is force-quit from Task Manager —
/// the OS closes handles either way, and no code of ours has to run. Also measured, because the
/// grandchild is the case that matters: a `CREATE_NEW_PROCESS_GROUP` grandchild spawned *after*
/// the child was assigned **is** in the job and **is** killed with it. (`CREATE_NEW_PROCESS_GROUP`
/// does not break a process out of a job; only `CREATE_BREAKAWAY_FROM_JOB` can, and only if the
/// job permits it, which this one does not.)
///
/// **The one race, named honestly.** A process joins the job when it is created by a member, so
/// the child must be assigned before it spawns `llama-server`. Assignment happens in the statement
/// after the spawn, and `fleet serve` plans, prompts and downloads first — seconds at the very
/// least, usually much longer. It is not zero, and if assignment fails the start is aborted rather
/// than run unguarded: a session that cannot be cleaned up is worse than a session that did not
/// start.
///
/// **Unix is different and is untested.** There the polite path does work: SIGINT to the child's
/// process group becomes a `KeyboardInterrupt`, `_default_wait` returns, and the `finally` runs.
/// That is what [`TreeGuard::stop`] does off Windows. There is no `KILL_ON_JOB_CLOSE` equivalent,
/// so an app that is `SIGKILL`ed on Unix can still orphan `llama-server`; closing that hole wants
/// a `PR_SET_PDEATHSIG` or a cgroup and is not written here. This machine is Windows and the Unix
/// branch is compile-checked and nothing more.
pub mod guard {
    /// Owns whatever keeps a process tree accountable. Dropping it kills the tree on Windows.
    #[derive(Debug, Default)]
    pub struct TreeGuard {
        #[cfg(windows)]
        job: Option<win32job::Job>,
        #[cfg(not(windows))]
        pgid: Option<u32>,
    }

    /// Configure a command so its children can be taken down as a unit.
    pub fn prepare(command: &mut tokio::process::Command) {
        #[cfg(unix)]
        {
            // Its own group, so one signal reaches the tree and so a Ctrl-C in a terminal that
            // launched this app does not race us to the child. `process_group` is tokio's own
            // inherent method here, not the `std::os::unix::process::CommandExt` one.
            command.process_group(0);
        }
        #[cfg(not(unix))]
        {
            let _ = command;
        }
    }

    impl TreeGuard {
        /// Take responsibility for a freshly spawned child and everything it will spawn.
        ///
        /// Called immediately after the spawn. An `Err` must abort the start — see the module
        /// docs on why running unguarded is the worse outcome.
        #[cfg(windows)]
        pub fn adopt(child: &tokio::process::Child) -> Result<Self, String> {
            use win32job::{ExtendedLimitInfo, Job};

            let mut info = ExtendedLimitInfo::new();
            info.limit_kill_on_job_close();
            let job = Job::create_with_limit_info(&info)
                .map_err(|err| format!("could not create a Windows job object: {err}"))?;
            let handle = child
                .raw_handle()
                .ok_or_else(|| "the child exited before it could be guarded".to_string())?;
            // A pointer-to-integer cast, not a dereference; `win32job` takes the handle by value
            // and does the Win32 call behind its own safe API, which is why this crate can keep
            // `#![forbid(unsafe_code)]`.
            job.assign_process(handle as isize)
                .map_err(|err| format!("could not put the model server in a job object: {err}"))?;
            Ok(Self { job: Some(job) })
        }

        #[cfg(not(windows))]
        pub fn adopt(child: &tokio::process::Child) -> Result<Self, String> {
            let pgid = child
                .id()
                .ok_or_else(|| "the child exited before it could be guarded".to_string())?;
            Ok(Self { pgid: Some(pgid) })
        }

        /// Ask the tree to stop, as politely as this platform allows.
        ///
        /// Windows: there is no polite option (see the module docs), so this drops the job, which
        /// terminates every process in it at once. Unix: SIGINT to the group, which `fleet serve`
        /// turns into an orderly `session.stop()`.
        ///
        /// Returns whether anything was still being guarded.
        pub fn stop(&mut self) -> bool {
            #[cfg(windows)]
            {
                // Dropping the last handle is what fires KILL_ON_JOB_CLOSE. There is no separate
                // "terminate" call to make, and doing it this way means the stop path and the
                // crash path are the same mechanism rather than two that could diverge.
                self.job.take().is_some()
            }
            #[cfg(not(windows))]
            {
                let Some(pgid) = self.pgid.take() else {
                    return false;
                };
                use nix::sys::signal::{killpg, Signal};
                use nix::unistd::Pid;
                let _ = killpg(Pid::from_raw(pgid as i32), Signal::SIGINT);
                true
            }
        }

        /// Is a tree still being guarded?
        pub fn is_armed(&self) -> bool {
            #[cfg(windows)]
            {
                self.job.is_some()
            }
            #[cfg(not(windows))]
            {
                self.pgid.is_some()
            }
        }
    }
}

use guard::TreeGuard;

// =================================================================================================
// Supervisor state
// =================================================================================================

/// Everything known about the one managed session.
struct Managed {
    run: u64,
    started: Instant,
    state: SessionState,
    phase: Option<StartPhase>,
    last_line: String,
    log_tail: VecDeque<String>,
    endpoint: Option<ServeEndpoint>,
    child_pid: Option<u32>,
    health: Option<HealthReading>,
    error: Option<ErrorPayload>,
    /// The plaintext this session's endpoint accepts. **Never serialised, never in an event, never
    /// in a `Debug`** — it lives here and is copied into the chat client, which is the only other
    /// place in the process that holds it. `MintedKey`'s own `Debug` redacts it.
    key: Option<MintedKey>,
    /// Accumulated stdout, waiting to become the one JSON document.
    doc: String,
    guard: TreeGuard,
    /// Set once a stop has been requested, so the child exiting is reported as a stop and not as a
    /// death.
    stopping: bool,
}

impl Managed {
    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            run: self.run,
            state: self.state,
            phase: self.phase,
            elapsed_s: self.started.elapsed().as_secs_f64(),
            last_line: self.last_line.clone(),
            endpoint: self.endpoint.clone(),
            child_pid: self.child_pid,
            health: self.health.clone(),
            log_tail: self.log_tail.iter().cloned().collect(),
            error: self.error.clone(),
        }
    }

    fn record(&mut self, line: &str) {
        if !line.trim().is_empty() {
            self.last_line = line.to_string();
        }
        self.log_tail.push_back(line.to_string());
        while self.log_tail.len() > LOG_TAIL_LINES {
            self.log_tail.pop_front();
        }
    }
}

/// The snapshot reported when nothing has ever been started.
fn idle_snapshot(run: u64) -> SessionSnapshot {
    SessionSnapshot {
        run,
        state: SessionState::Idle,
        phase: None,
        elapsed_s: 0.0,
        last_line: String::new(),
        endpoint: None,
        child_pid: None,
        health: None,
        log_tail: Vec::new(),
        error: None,
    }
}

/// One managed `fleet serve`, and the rules about there being only one.
pub struct ModelSupervisor {
    emitter: Arc<Emitter>,
    chat: Arc<ChatManager>,
    http: reqwest::Client,
    /// `None` until the first start. Held across `await` points only by value-copies; the lock is
    /// a `std::sync::Mutex` because every critical section here is a few field assignments and a
    /// clone, and an async mutex for that would buy nothing but a way to deadlock.
    managed: Arc<Mutex<Option<Managed>>>,
    /// The live child. Separate from [`Managed`] because killing it needs `&mut`, and because the
    /// reader tasks need to outlive a `stop` that has taken the state lock.
    child: Arc<Mutex<Option<Child>>>,
    runs: AtomicU64,
}

impl ModelSupervisor {
    pub fn new(emitter: Arc<Emitter>, chat: Arc<ChatManager>) -> Result<Self, reqwest::Error> {
        Ok(Self {
            emitter,
            chat,
            http: reqwest::Client::builder()
                .connect_timeout(HEALTH_TIMEOUT)
                .timeout(HEALTH_TIMEOUT)
                .build()?,
            managed: Arc::new(Mutex::new(None)),
            child: Arc::new(Mutex::new(None)),
            runs: AtomicU64::new(0),
        })
    }

    /// The current reading. Cheap, and safe to poll from the UI on a timer.
    pub fn status(&self) -> SessionSnapshot {
        match self.managed.lock().expect("session lock poisoned").as_ref() {
            Some(managed) => managed.snapshot(),
            None => idle_snapshot(self.runs.load(Ordering::Relaxed)),
        }
    }

    /// Is there a session that is running or trying to?
    fn occupied(&self) -> bool {
        matches!(
            self.managed
                .lock()
                .expect("session lock poisoned")
                .as_ref()
                .map(|m| m.state),
            Some(SessionState::Starting) | Some(SessionState::Ready) | Some(SessionState::Stopping)
        )
    }

    /// Start a model. Returns as soon as the child is spawned and guarded; readiness arrives as
    /// events.
    ///
    /// Returning early is the point: a start legitimately takes minutes, and a command that only
    /// answered at the end would give the window nothing to render for the whole of it.
    pub async fn start(&self, options: StartOptions) -> Result<SessionSnapshot, ErrorPayload> {
        // Rule one: exactly one managed session. Enforced here, before anything is minted or
        // spawned, so the failure costs nothing.
        if self.occupied() {
            if !options.replace_existing {
                return Err(ErrorPayload::new(
                    ErrorCode::AlreadyRunning,
                    "a model is already running — stop it before starting another",
                ));
            }
            self.stop().await?;
        }

        let interpreter = cli::interpreter();
        let interpreter = match interpreter.as_ref() {
            Ok(found) => found.clone(),
            Err(cause) => {
                return Err(ErrorPayload::new(
                    ErrorCode::LauncherMissing,
                    cause.headline.clone(),
                ))
            }
        };

        // Mint the credential the gateway will check. A CLI call, because key policy lives in
        // `forgeloop/fleet/keys.py` and this app only ever asks for a key by name.
        //
        // This one is unavoidably on the critical path — the key's public id goes on the command
        // line, so it has to exist before the child is spawned — and it costs a Python interpreter
        // start, measured at tens of seconds on this machine (see `cli::LOCAL_TIMEOUT`). The
        // *sweep* of abandoned keys used to be here too and is not any more: it is another one to
        // three interpreter starts, it is housekeeping, and it now runs after the spawn, alongside
        // a model load that is going to take minutes anyway.
        let key = if options.auth {
            tokio::task::spawn_blocking(|| cli::key_new(Some(DESKTOP_KEY_NAME), None))
                .await
                .map_err(|err| ErrorPayload::new(ErrorCode::Internal, err.to_string()))?
                .map_err(|err| {
                    ErrorPayload::new(ErrorCode::CliFailed, err.summary())
                        .with_detail(vec![format!("{err:?}")])
                })
                .map(Some)?
        } else {
            None
        };

        let args = options.argv(key.as_ref().map(|k| k.key_id.as_str()));
        // Kept behind so the housekeeping sweep below can tell this session's key — which wears the
        // same name — from a leftover. Revoking our own credential moments after minting it would
        // produce a model server nothing could talk to, which is a very confusing failure.
        let minted_id = key.as_ref().map(|k| k.key_id.clone());
        let run = self.runs.fetch_add(1, Ordering::Relaxed) + 1;

        let Some((program, prefix)) = interpreter.argv.split_first() else {
            return Err(ErrorPayload::new(
                ErrorCode::LauncherMissing,
                "the resolved interpreter has no executable",
            ));
        };
        let mut command = Command::new(program);
        command
            .args(prefix)
            .arg("-m")
            .arg("forgeloop.cli")
            .arg("fleet")
            .args(&args)
            .current_dir(&interpreter.repo_root);
        command.env_clear();
        for (name, value) in cli::child_env(&interpreter.repo_root) {
            command.env(name, value);
        }
        cli::hide_console(command.as_std_mut());

        self.supervise(command, options, key, minted_id, run).await
    }

    /// Spawn a prepared command and supervise it as the managed session.
    ///
    /// Split out of [`ModelSupervisor::start`] as an **injection seam**, the same idea as the
    /// `spawn`/`sleep`/`clock` parameters on `LlamaCppAdapter.launch` and for the same reason: the
    /// interesting half of a launch is what happens after the process exists, and a test that has
    /// to resolve a Python interpreter and load a model to reach it is a test nobody runs. With a
    /// command that prints a canned document and exits, every branch of the watcher — a refusal, a
    /// success, a death — is reachable in milliseconds.
    ///
    /// It exists because of a real bug. `spawn_watcher` called `finish_failed` while holding the
    /// `managed` guard, and `std::sync::Mutex` is not reentrant, so a `serve` that refused
    /// deadlocked the supervisor for good: the watcher never released the lock, `session_status`
    /// blocked forever, and the window froze with nothing on screen to say why. Only the failure
    /// path reached it, so every happy-path test passed. This seam is what lets that be a
    /// `cargo test` assertion instead of a live test somebody has to remember to run.
    async fn supervise(
        &self,
        mut command: Command,
        options: StartOptions,
        key: Option<MintedKey>,
        minted_id: Option<String>,
        run: u64,
    ) -> Result<SessionSnapshot, ErrorPayload> {
        command
            // Null, not inherited: the CLI asks its questions with `input()`, and a child with no
            // terminal must read EOF and decline rather than block forever on a prompt nobody can
            // see. `--yes` is what makes that not happen; this is what makes it not hang if it did.
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Killing on drop as well as explicitly. Belt and braces around the job object: if a
            // panic unwinds past the supervisor, the child still goes.
            .kill_on_drop(true);
        guard::prepare(&mut command);

        let mut child = command.spawn().map_err(|err| {
            ErrorPayload::new(
                ErrorCode::LauncherMissing,
                format!("could not start the ForgeLoop CLI: {err}"),
            )
        })?;

        // Immediately, and before `fleet serve` can get anywhere near launching llama-server. A
        // failure here aborts the start rather than continuing unguarded.
        let tree = match TreeGuard::adopt(&child) {
            Ok(tree) => tree,
            Err(message) => {
                let _ = child.start_kill();
                return Err(ErrorPayload::new(ErrorCode::Internal, message));
            }
        };

        let child_pid = child.id();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        *self.managed.lock().expect("session lock poisoned") = Some(Managed {
            run,
            started: Instant::now(),
            state: SessionState::Starting,
            phase: Some(StartPhase::Preparing),
            last_line: String::new(),
            log_tail: VecDeque::new(),
            endpoint: None,
            child_pid,
            health: None,
            error: None,
            key,
            doc: String::new(),
            guard: tree,
            stopping: false,
        });
        *self.child.lock().expect("child lock poisoned") = Some(child);

        if let Some(stdout) = stdout {
            self.pump(run, LogStream::Stdout, stdout);
        }
        if let Some(stderr) = stderr {
            self.pump(run, LogStream::Stderr, stderr);
        }
        self.spawn_watcher(run, options);

        // Housekeeping, off the critical path and unwatched. It runs while the model loads, it
        // cannot fail the start, and nothing waits for it.
        if let Some(minted_id) = minted_id {
            tokio::task::spawn_blocking(move || sweep_abandoned_keys(&minted_id));
        }

        let snapshot = self.status();
        self.emit_status(run, &snapshot);
        Ok(snapshot)
    }

    /// Read one of the child's streams, line by line, forever.
    ///
    /// Both streams have to be drained even if nothing cared about the content: a pipe nobody
    /// reads fills its OS buffer and blocks the writer, and the writer here is the process loading
    /// the model. `llamacpp.py` makes the same point about why *it* never uses a pipe.
    ///
    /// **Only stderr becomes a [`UiEvent::Log`].** stdout in `--json` mode is the *payload* — one
    /// `json.dumps(..., indent=2)` document and nothing else — and a payload is not narration.
    /// Pushing it on the log channel put the whole endpoint document, pretty-printed, into the Run
    /// screen's Output pane: measured on this machine, a `Qwen3-4B` start emitted 151 log lines of
    /// which 84 were the document, arriving in a burst at the exact moment the user is watching
    /// for "ready" and ending on four lines that read `}`, `]`, `}`, `}`.
    ///
    /// It was also *inconsistent*, which is the worse half. [`Managed::record`] is called for
    /// stderr only, so `log_tail` — what `run.js` seeds the pane from on mount — never held those
    /// lines. The same session therefore rendered differently depending on whether you were
    /// watching while it started or arrived afterwards, and neither view was labelled.
    ///
    /// The diagnostic that emitting stdout *did* buy — seeing something that had no business on
    /// stdout, which is why a document fails to parse — is not lost: [`stdout_head`] puts the
    /// unparsed buffer into the failure detail, where it is labelled and next to the error instead
    /// of interleaved through a hundred lines of narration.
    fn pump<R>(&self, run: u64, stream: LogStream, source: R)
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        let emitter = self.emitter.clone();
        let managed = self.managed.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(source).lines();
            // `next_line` decodes lossily, which is what we want: a console code page can put a
            // byte in this stream that is not valid UTF-8, and losing one character of narration
            // is better than ending the log pump.
            while let Ok(Some(line)) = lines.next_line().await {
                {
                    let mut slot = managed.lock().expect("session lock poisoned");
                    let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
                        break;
                    };
                    match stream {
                        // stdout in `--json` mode carries exactly one document and nothing else,
                        // so it is accumulated rather than treated as narration.
                        LogStream::Stdout => {
                            current.doc.push_str(&line);
                            current.doc.push('\n');
                            continue;
                        }
                        LogStream::Stderr => current.record(&line),
                    }
                }
                emitter.emit(|seq| UiEvent::Log {
                    seq,
                    run,
                    stream,
                    line: line.clone(),
                });
            }
        });
    }

    /// The readiness loop: probe, heartbeat, watch for the document, watch for the child.
    fn spawn_watcher(&self, run: u64, options: StartOptions) {
        let emitter = self.emitter.clone();
        let managed = self.managed.clone();
        let child = self.child.clone();
        let chat = self.chat.clone();
        let http = self.http.clone();
        let timeout = options
            .timeout_s
            .map(Duration::from_secs)
            .unwrap_or(DEFAULT_START_TIMEOUT);
        // Known before the launch only when the caller fixed the port. Otherwise the address is
        // whatever the planner chose and is not knowable until the document arrives.
        let early_url = options
            .port
            .map(|port| format!("http://127.0.0.1:{port}/health"));

        tokio::spawn(async move {
            let mut poll = HealthPoll::new(timeout);
            let started = Instant::now();
            let mut ticker = tokio::time::interval(POLL_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

            loop {
                ticker.tick().await;

                // Has the endpoint document landed? It is the moment `serve` says it is up, and it
                // carries the URL, the model id and the measurement.
                //
                // **Nothing that locks `managed` may be called from inside this block.** The guard
                // is live until the closing brace and `std::sync::Mutex` is not reentrant, so a
                // helper that takes the lock again — every one of `finish_failed`, `become_ready`,
                // `log_tail`, `document_error` does — deadlocks the supervisor permanently: the
                // watcher task never releases the lock, so `session_status` blocks forever and the
                // window freezes with no error and no way back. `finish_failed` *was* called here,
                // on the refusal branch, which is why only a start that fails could trigger it and
                // why the happy path looked perfectly healthy. So the block decides, hands the
                // decision out, and the guard is dropped before anything acts on it.
                let (endpoint, url, stopping, refusal) = {
                    let mut slot = managed.lock().expect("session lock poisoned");
                    // Not ours any more — replaced by a later start, or cleared. The `run` guard is
                    // on every one of these blocks for that reason.
                    let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
                        return;
                    };
                    let mut refusal = None;
                    if current.endpoint.is_none() {
                        if let Some(document) = take_document(&mut current.doc) {
                            match parse_serve_document(&document) {
                                Ok(endpoint) => current.endpoint = Some(endpoint),
                                Err(failure) => refusal = Some(failure),
                            }
                        }
                    }
                    let url = current
                        .endpoint
                        .as_ref()
                        .map(|e| health_url(&e.openai_base_url))
                        .or_else(|| early_url.clone());
                    (current.endpoint.clone(), url, current.stopping, refusal)
                };
                if let Some(failure) = refusal {
                    // The CLI wrote a `{"ok": false, "error": ...}` document and is on its way out.
                    // Its sentence is the failure; there is nothing to wait for.
                    let tail = log_tail(&managed, run);
                    finish_failed(&managed, &emitter, &chat, run, failure.with_detail(tail));
                    kill_now(&child, &managed, run);
                    return;
                }
                if stopping {
                    return;
                }

                let probe = match &url {
                    Some(url) => Some(probe_health(&http, url).await),
                    None => None,
                };
                let alive = child_alive(&child, run, &managed);
                let elapsed = started.elapsed();
                let verdict = poll.observe(elapsed, alive, probe);

                {
                    let mut slot = managed.lock().expect("session lock poisoned");
                    let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
                        return;
                    };
                    current.health = poll.last().cloned();
                }

                match verdict {
                    PollVerdict::Answering if endpoint.is_some() => {
                        // Both halves are in: the socket answers and the CLI has told us what it
                        // is. Either alone is not readiness — a listening port whose model id and
                        // key we do not know yet is not something chat can use.
                        let endpoint = endpoint.expect("checked");
                        become_ready(&managed, &emitter, &chat, run, endpoint);
                        // Ready is not the end of the supervisor's job. A model server can die
                        // afterwards — it is killed from another terminal, it runs out of VRAM
                        // when something else claims the GPU, the machine sleeps — and a window
                        // still showing "Ready" over a dead endpoint is worse than one showing an
                        // error, because the user's next message fails with a transport error
                        // whose cause is invisible.
                        watch_until_it_dies(&managed, &emitter, &chat, &child, run).await;
                        return;
                    }
                    // Answering without a document yet: the port is open and `serve` is still
                    // working — with `bench: true` that is the measurement, which is half a minute.
                    PollVerdict::Answering | PollVerdict::Waiting(_) => {
                        let phase = poll.phase();
                        let snapshot = {
                            let mut slot = managed.lock().expect("session lock poisoned");
                            let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
                                return;
                            };
                            current.phase = Some(phase);
                            current.snapshot()
                        };
                        emitter.emit(|seq| UiEvent::Progress {
                            seq,
                            run,
                            phase,
                            elapsed_s: snapshot.elapsed_s,
                            last_line: snapshot.last_line.clone(),
                        });
                    }
                    PollVerdict::ChildGone => {
                        // Give the pumps a moment to finish draining. The child exiting and its
                        // last bytes arriving are two different events on two different tasks, and
                        // the exit usually wins: `serve` writes a refusal document and exits in the
                        // same breath, so deciding immediately means reporting "it stopped" when
                        // the reason was sitting unread in a pipe. This is the difference between
                        // "ForgeLoop stopped before the model was ready" and "this model needs more
                        // memory than this machine has".
                        tokio::time::sleep(DRAIN_GRACE).await;
                        let mut tail = log_tail(&managed, run);
                        tail.extend(stdout_head(&managed, run));
                        let (code, message) = death_reason(&managed, run);
                        finish_failed(
                            &managed,
                            &emitter,
                            &chat,
                            run,
                            ErrorPayload::new(code, message).with_detail(tail),
                        );
                        return;
                    }
                    PollVerdict::TimedOut => {
                        let mut tail = log_tail(&managed, run);
                        tail.extend(stdout_head(&managed, run));
                        finish_failed(
                            &managed,
                            &emitter,
                            &chat,
                            run,
                            ErrorPayload::new(
                                ErrorCode::StartTimeout,
                                format!(
                                    "the model did not become ready within {} seconds",
                                    timeout.as_secs()
                                ),
                            )
                            .with_detail(tail),
                        );
                        kill_now(&child, &managed, run);
                        return;
                    }
                }
            }
        });
    }

    /// Stop the managed session and take its whole tree down.
    ///
    /// Idempotent, like `Session.stop()` on the Python side and for the same reason: this runs from
    /// a button, from a window-close handler and from `Drop`, and any of them may be second.
    pub async fn stop(&self) -> Result<SessionSnapshot, ErrorPayload> {
        let run = {
            let mut slot = self.managed.lock().expect("session lock poisoned");
            let Some(current) = slot.as_mut() else {
                return Ok(idle_snapshot(self.runs.load(Ordering::Relaxed)));
            };
            if matches!(current.state, SessionState::Stopped | SessionState::Failed) {
                return Ok(current.snapshot());
            }
            current.stopping = true;
            current.state = SessionState::Stopping;
            current.phase = None;
            current.run
        };
        let snapshot = self.status();
        self.emit_status(run, &snapshot);

        // Chat first. A stream still reading from an endpoint that is about to stop existing would
        // report a transport error the user did not cause.
        self.chat.cancel_all();
        self.chat.set_endpoint(None);

        // The job object (or the group signal). This is what actually reaches llama-server.
        {
            let mut slot = self.managed.lock().expect("session lock poisoned");
            if let Some(current) = slot.as_mut() {
                current.guard.stop();
            }
        }

        // Then the child itself, and wait for it. On Windows the job has already terminated it and
        // this only reaps; on Unix the SIGINT above is doing the orderly work and this is the
        // deadline on it.
        let child = self.child.lock().expect("child lock poisoned").take();
        if let Some(mut child) = child {
            let waited = tokio::time::timeout(STOP_GRACE, child.wait()).await;
            if waited.is_err() {
                // It did not go. There is nothing more polite left to try, and leaving it holding
                // the GPU is not an option.
                let _ = child.start_kill();
                let _ = child.wait().await;
            }
        }

        let key = {
            let mut slot = self.managed.lock().expect("session lock poisoned");
            if let Some(current) = slot.as_mut() {
                current.state = SessionState::Stopped;
                current.phase = None;
                current.child_pid = None;
                current.endpoint = None;
                current.key.take()
            } else {
                None
            }
        };
        // Revoke what this session minted. The keystore keeps the record — `key revoke` marks it
        // rather than deleting it — so the user can still see that the key existed and when it was
        // withdrawn, which is `_key_revoke`'s own reasoning.
        if let Some(key) = key {
            let id = key.key_id.clone();
            drop(key);
            let _ = tokio::task::spawn_blocking(move || cli::key_revoke(&id)).await;
        }

        let snapshot = self.status();
        self.emit_status(run, &snapshot);
        Ok(snapshot)
    }

    /// Take everything down without an async runtime.
    ///
    /// This is the application-exit path, and it is called from **one** place:
    /// `main.rs`'s `app.run(|handle, event| ...)` on `RunEvent::ExitRequested` / `RunEvent::Exit`.
    /// That is not a detail — it is the whole reason the wiring is written out there. `Drop` is
    /// *not* a path: `tao::EventLoop::run` returns `!` and exits the process from inside the
    /// platform loop, so the `App`, the managed state and this supervisor are never dropped in a
    /// real run. [`Drop for ModelSupervisor`] therefore covers the tests and a panic that unwinds
    /// past a supervisor built outside Tauri, and nothing else.
    ///
    /// It cannot `await` — the event-loop thread has no reactor — so it does the two things that
    /// do not need to: drop the job (which on Windows kills the tree outright) and start a kill on
    /// the child. The minted key is not revoked here — that needs a subprocess, measured at tens of
    /// seconds — which is the case [`sweep_abandoned_keys`] exists to clean up on the next start.
    ///
    /// Idempotent, so calling it on both exit events costs a no-op.
    pub fn shutdown_blocking(&self) {
        self.chat.cancel_all();
        self.chat.set_endpoint(None);
        if let Some(current) = self.managed.lock().expect("session lock poisoned").as_mut() {
            current.guard.stop();
            current.state = SessionState::Stopped;
            current.endpoint = None;
        }
        if let Some(mut child) = self.child.lock().expect("child lock poisoned").take() {
            let _ = child.start_kill();
        }
    }

    fn emit_status(&self, run: u64, snapshot: &SessionSnapshot) {
        let snapshot = snapshot.clone();
        self.emitter.emit(move |seq| UiEvent::Status {
            seq,
            run,
            status: Box::new(snapshot),
        });
    }
}

/// A backstop, and explicitly **not** the application's shutdown path — see
/// [`ModelSupervisor::shutdown_blocking`]. Tauri's event loop exits the process rather than
/// returning, so a supervisor in managed state is never dropped. This covers a supervisor built
/// outside Tauri (every test in this file) and a panic that unwinds past one.
impl Drop for ModelSupervisor {
    fn drop(&mut self) {
        self.shutdown_blocking();
    }
}

// -------------------------------------------------------------------------------------------------
// Watcher helpers. Free functions because they run inside the spawned task, which owns clones of
// the shared handles rather than a `&self`.
// -------------------------------------------------------------------------------------------------

fn become_ready(
    managed: &Arc<Mutex<Option<Managed>>>,
    emitter: &Arc<Emitter>,
    chat: &Arc<ChatManager>,
    run: u64,
    endpoint: ServeEndpoint,
) {
    let (snapshot, chat_endpoint) = {
        let mut slot = managed.lock().expect("session lock poisoned");
        let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
            return;
        };
        current.state = SessionState::Ready;
        current.phase = None;
        current.error = None;
        let chat_endpoint = ChatEndpoint {
            openai_base_url: endpoint.openai_base_url.clone(),
            // The plaintext goes from here into the chat client and no further. It was never in
            // the serve document — `_cmd_serve` redacts the endpoint before rendering `--json` —
            // and it is never in a `UiEvent`.
            api_key: current.key.as_ref().map(|k| k.key.clone()),
        };
        (current.snapshot(), chat_endpoint)
    };
    chat.set_endpoint(Some(chat_endpoint));
    emitter.emit(|seq| UiEvent::Status {
        seq,
        run,
        status: Box::new(snapshot),
    });
}

fn finish_failed(
    managed: &Arc<Mutex<Option<Managed>>>,
    emitter: &Arc<Emitter>,
    chat: &Arc<ChatManager>,
    run: u64,
    error: ErrorPayload,
) {
    let snapshot = {
        let mut slot = managed.lock().expect("session lock poisoned");
        let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
            return;
        };
        current.state = SessionState::Failed;
        current.phase = None;
        current.endpoint = None;
        current.error = Some(error.clone());
        current.guard.stop();
        current.snapshot()
    };
    chat.cancel_all();
    chat.set_endpoint(None);
    emitter.emit(|seq| UiEvent::Error {
        seq,
        run: Some(run),
        stream: None,
        error: error.clone(),
    });
    emitter.emit(|seq| UiEvent::Status {
        seq,
        run,
        status: Box::new(snapshot),
    });
}

/// After a session is ready, notice if it stops being alive.
///
/// Watches the one signal that is unambiguous: whether the `fleet serve` child is still a process.
/// A `stop()` from the app sets `stopping` first and this returns quietly, so an ordinary shutdown
/// is not reported as a death.
///
/// **What this does not detect**, stated rather than left to be discovered: a server that is alive
/// and wedged. `/health` would answer that question and this loop deliberately does not ask it,
/// because a single failed probe on a machine that is swapping is not a dead model, and a state
/// machine that flaps between Ready and Failed is worse than one that waits for something certain.
/// A wedged server surfaces as a chat transport error, which names the endpoint it could not read
/// from. If flapping ever proves less costly than the delay, the fix is a consecutive-failure
/// count here, not a single probe.
async fn watch_until_it_dies(
    managed: &Arc<Mutex<Option<Managed>>>,
    emitter: &Arc<Emitter>,
    chat: &Arc<ChatManager>,
    child: &Arc<Mutex<Option<Child>>>,
    run: u64,
) {
    let mut ticker = tokio::time::interval(LIVENESS_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        {
            let slot = managed.lock().expect("session lock poisoned");
            match slot.as_ref().filter(|m| m.run == run) {
                // Replaced, cleared, or on its way out under `stop()`. Not our business either way.
                None => return,
                Some(current) if current.stopping => return,
                Some(current) if current.state != SessionState::Ready => return,
                Some(_) => {}
            }
        }
        if child_alive(child, run, managed) {
            continue;
        }

        let snapshot = {
            let mut slot = managed.lock().expect("session lock poisoned");
            let Some(current) = slot.as_mut().filter(|m| m.run == run) else {
                return;
            };
            current.state = SessionState::Stopped;
            current.phase = None;
            current.endpoint = None;
            current.child_pid = None;
            current.guard.stop();
            current.snapshot()
        };
        chat.cancel_all();
        chat.set_endpoint(None);
        emitter.emit(|seq| UiEvent::Error {
            seq,
            run: Some(run),
            stream: None,
            error: ErrorPayload::new(ErrorCode::ChildDied, "the model server stopped running")
                .with_detail(snapshot.log_tail.clone()),
        });
        emitter.emit(|seq| UiEvent::Status {
            seq,
            run,
            status: Box::new(snapshot),
        });
        return;
    }
}

fn kill_now(child: &Arc<Mutex<Option<Child>>>, managed: &Arc<Mutex<Option<Managed>>>, run: u64) {
    if let Some(current) = managed
        .lock()
        .expect("session lock poisoned")
        .as_mut()
        .filter(|m| m.run == run)
    {
        current.guard.stop();
    }
    if let Some(mut child) = child.lock().expect("child lock poisoned").take() {
        let _ = child.start_kill();
    }
}

fn child_alive(
    child: &Arc<Mutex<Option<Child>>>,
    run: u64,
    managed: &Arc<Mutex<Option<Managed>>>,
) -> bool {
    // A stopping session's child is *supposed* to be going away; reporting it as dead would turn
    // an ordinary stop into a failure event.
    if managed
        .lock()
        .expect("session lock poisoned")
        .as_ref()
        .filter(|m| m.run == run)
        .map(|m| m.stopping)
        .unwrap_or(true)
    {
        return true;
    }
    let mut slot = child.lock().expect("child lock poisoned");
    match slot.as_mut() {
        // `try_wait` is the non-blocking question, the same one `Popen.poll()` answers on the
        // Python side and for the same reason: polling an endpoint on a corpse for five minutes is
        // the worst possible failure mode.
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => false,
    }
}

fn log_tail(managed: &Arc<Mutex<Option<Managed>>>, run: u64) -> Vec<String> {
    managed
        .lock()
        .expect("session lock poisoned")
        .as_ref()
        .filter(|m| m.run == run)
        .map(|m| m.log_tail.iter().cloned().collect())
        .unwrap_or_default()
}

/// What is sitting unparsed on stdout, as detail lines, or nothing when there is nothing to say.
///
/// stdout carries the `--json` document and is not narration, so [`ModelSupervisor::pump`] does not
/// push it at the window. That is right while a start is working and wrong at the moment one fails
/// for a reason nobody can see: if the buffer holds text that is *not* a parseable document, then
/// something wrote to the CLI's machine-readable channel that had no business there, and that text
/// is the whole explanation. So it is attached to the failure, labelled, and capped — a runaway
/// child can print a megabyte, and an error payload is rendered into a window and serialised
/// across the IPC boundary.
///
/// Nothing is added when the buffer parses: a complete document is a refusal the CLI already
/// explained in words, and its sentence is the message. Nor when it is empty, which is the ordinary
/// case — a start that timed out before `serve` had anything to say.
fn stdout_head(managed: &Arc<Mutex<Option<Managed>>>, run: u64) -> Vec<String> {
    /// Lines of stray stdout kept. Enough to identify the intruder; far short of a log file.
    const KEPT: usize = 20;
    /// And a cap per line. Twenty lines is not a bound if one of them is a megabyte — a JSON
    /// document is written by `json.dumps(indent=2)` and wraps, but whatever wrote here instead
    /// made no such promise, and this payload is serialised across the IPC boundary and rendered
    /// into a window. Characters rather than bytes, so a multi-byte character is never split.
    const WIDEST: usize = 300;

    let Some(text) = managed
        .lock()
        .expect("session lock poisoned")
        .as_ref()
        .filter(|m| m.run == run)
        .map(|m| m.doc.clone())
    else {
        return Vec::new();
    };
    let trimmed = text.trim();
    if trimmed.is_empty() || serde_json::from_str::<Value>(trimmed).is_ok() {
        return Vec::new();
    }

    let total = trimmed.lines().count();
    let mut detail =
        vec!["--- stdout, which should have carried one JSON document and did not ---".to_string()];
    detail.extend(trimmed.lines().take(KEPT).map(|line| {
        if line.chars().count() > WIDEST {
            let head: String = line.chars().take(WIDEST).collect();
            format!("{head}…")
        } else {
            line.to_string()
        }
    }));
    if total > KEPT {
        detail.push(format!("... and {} more lines", total - KEPT));
    }
    detail
}

/// Why the child is gone, classified: a refusal it explained, or a death it did not.
///
/// The two are genuinely different and the UI should say so. `_fail_payload` gives every refusal
/// `{"command", "ok": false, "error": ...}` on stdout **even as the command exits non-zero**, so a
/// document that survives here means ForgeLoop decided not to start something and said why in a
/// sentence written for a human. No document means the process went away without explaining
/// itself, which is a different problem with a different remedy.
///
/// Called only after the pumps have been given time to drain — see [`DRAIN_GRACE`]. Before that
/// the buffer is usually still empty and every refusal reads as a crash.
fn death_reason(managed: &Arc<Mutex<Option<Managed>>>, run: u64) -> (ErrorCode, String) {
    let generic = (
        ErrorCode::ChildDied,
        "ForgeLoop stopped before the model was ready".to_string(),
    );
    let Some(text) = managed
        .lock()
        .expect("session lock poisoned")
        .as_ref()
        .filter(|m| m.run == run)
        .map(|m| m.doc.clone())
    else {
        return generic;
    };
    let Ok(value) = serde_json::from_str::<Value>(text.trim()) else {
        return generic;
    };
    match value.get("error").and_then(Value::as_str) {
        Some(message) if !message.is_empty() => (ErrorCode::CliFailed, message.to_string()),
        _ => generic,
    }
}

/// Pull the one complete JSON document out of accumulated stdout, if it is complete.
///
/// `json_obj` writes a single `json.dumps(..., indent=2)` document, so the whole of stdout either
/// is that document or is a prefix of it. Trying a parse is cheaper than tracking brace depth and
/// is right even if the formatting changes; it is attempted only when the text ends in `}`, so the
/// common case costs one character comparison per line.
fn take_document(buffer: &mut String) -> Option<Value> {
    let trimmed = buffer.trim();
    if !trimmed.ends_with('}') {
        return None;
    }
    let value: Value = serde_json::from_str(trimmed).ok()?;
    buffer.clear();
    Some(value)
}

/// Read the fields the GUI needs out of a `serve --json` document.
///
/// A refusal document (`ok: false`) becomes an error carrying the CLI's own sentence — that
/// document is the failure, not a malformed success.
pub fn parse_serve_document(value: &Value) -> Result<ServeEndpoint, ErrorPayload> {
    if !value.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        let message = value
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("ForgeLoop could not start the model")
            .to_string();
        return Err(ErrorPayload::new(ErrorCode::CliFailed, message));
    }
    let text = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let strings = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default()
    };
    let openai_base_url = text("openai_base_url");
    if openai_base_url.is_empty() {
        return Err(ErrorPayload::new(
            ErrorCode::CliFailed,
            "ForgeLoop reported a running model without an endpoint to reach it on",
        ));
    }
    Ok(ServeEndpoint {
        model: text("model"),
        model_id: text("model_id"),
        base_url: text("base_url"),
        openai_base_url,
        anthropic_base_url: text("anthropic_base_url"),
        auth_required: value
            .get("auth_required")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        key_ids: strings("key_ids"),
        pid: value.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32,
        attempts: value.get("attempts").and_then(Value::as_u64).unwrap_or(1) as u32,
        // Passed through untouched, including its own provenance fields. This app must not
        // summarise a measurement into a single number and lose the basis that says it was one.
        measured: value.get("measured").filter(|m| !m.is_null()).cloned(),
        recovery: strings("recovery"),
        notes: strings("notes"),
    })
}

/// One `GET {url}`. Never raises; a failure is [`Probe::Refused`].
async fn probe_health(http: &reqwest::Client, url: &str) -> Probe {
    match http.get(url).send().await {
        Ok(response) => {
            let status = response.status().as_u16();
            let body = response.text().await.unwrap_or_default();
            Probe::Answered { status, body }
        }
        Err(_) => Probe::Refused,
    }
}

/// Revoke keys this app minted and never cleaned up.
///
/// Only keys whose name is exactly [`DESKTOP_KEY_NAME`] and which are still active. A running app
/// holds one session and revokes its key on stop, so anything else wearing this name is a leftover
/// from a crash — an active credential whose plaintext nobody has, which is worse than useless
/// because it looks like a key the user chose to issue.
///
/// Best-effort by design: a machine with an unreadable keystore should still be able to start a
/// model, and a failure here is not the user's problem to solve.
fn sweep_abandoned_keys(keep: &str) {
    let Ok(document) = cli::key_list() else {
        return;
    };
    let Some(keys) = document.get("keys").and_then(Value::as_array) else {
        return;
    };
    for key in keys {
        let Some(id) = key.get("id").and_then(Value::as_str) else {
            continue;
        };
        let named = key.get("name").and_then(Value::as_str) == Some(DESKTOP_KEY_NAME);
        let revoked = key.get("revoked").and_then(Value::as_bool).unwrap_or(false);
        // `keep` is this session's own key, which wears the same name.
        if !named || revoked || id == keep {
            continue;
        }
        let _ = cli::key_revoke(id);
    }
}

// =================================================================================================
// Tauri glue
// =================================================================================================

/// The `#[tauri::command]` surface for the managed server.
#[cfg(feature = "tauri-app")]
pub mod tauri_glue {
    use super::{ModelSupervisor, StartOptions};
    use crate::events::{ErrorPayload, SessionSnapshot};
    use std::sync::Arc;
    use tauri::State;

    /// Start a model. Returns immediately; watch the event channel for progress.
    #[tauri::command]
    pub async fn start_model(
        supervisor: State<'_, Arc<ModelSupervisor>>,
        options: StartOptions,
    ) -> Result<SessionSnapshot, ErrorPayload> {
        supervisor.inner().clone().start(options).await
    }

    /// Stop the managed model and everything it started.
    #[tauri::command]
    pub async fn stop_model(
        supervisor: State<'_, Arc<ModelSupervisor>>,
    ) -> Result<SessionSnapshot, ErrorPayload> {
        supervisor.inner().clone().stop().await
    }

    /// The current reading. Cheap enough to poll on a timer; the event stream is the push half of
    /// the same information and a UI is expected to use both — events for immediacy, this for
    /// truth after a reload.
    #[tauri::command]
    pub fn session_status(supervisor: State<'_, Arc<ModelSupervisor>>) -> SessionSnapshot {
        supervisor.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::RecordingSink;

    fn answered(status: u16) -> Probe {
        Probe::Answered {
            status,
            body: String::new(),
        }
    }

    // ---------------------------------------------------------------------------------------
    // The command line
    // ---------------------------------------------------------------------------------------

    fn options() -> StartOptions {
        StartOptions {
            reference: "Qwen/Qwen3-8B".into(),
            context: None,
            port: None,
            bench: true,
            auth: true,
            assume_yes: true,
            timeout_s: None,
            replace_existing: false,
        }
    }

    #[test]
    fn the_default_command_line_is_json_yes_and_a_key_id() {
        let args = options().argv(Some("e4b51a51ce37"));
        assert_eq!(
            args,
            vec![
                "serve",
                "Qwen/Qwen3-8B",
                "--json",
                "--yes",
                "--api-key",
                "e4b51a51ce37"
            ]
        );
    }

    #[test]
    fn flags_are_passed_through_not_reinvented() {
        let opts = StartOptions {
            context: Some(8192),
            port: Some(51100),
            bench: false,
            ..options()
        };
        let args = opts.argv(Some("abc"));
        assert!(args.contains(&"--no-bench".to_string()));
        assert_eq!(
            args.iter()
                .position(|a| a == "--context")
                .map(|i| &args[i + 1]),
            Some(&"8192".to_string())
        );
        assert_eq!(
            args.iter()
                .position(|a| a == "--port")
                .map(|i| &args[i + 1]),
            Some(&"51100".to_string())
        );
    }

    #[test]
    fn no_auth_serves_without_a_gateway_and_without_a_key() {
        let args = StartOptions {
            auth: false,
            ..options()
        }
        .argv(None);
        assert!(args.contains(&"--no-auth".to_string()));
        assert!(!args.iter().any(|a| a == "--api-key"));
    }

    #[test]
    fn the_command_line_never_carries_a_plaintext_key() {
        // `--api-key` takes a public ID. A command line is readable by every process on the
        // machine, which is why `_select_keys` refuses a plaintext loudly.
        let args = options().argv(Some("e4b51a51ce37"));
        assert!(!args.iter().any(|a| a.starts_with("fl-")), "{args:?}");
    }

    /// The failure path of the mint, which is where the key actually leaked.
    ///
    /// [`ModelSupervisor::start`] mints this session's key with `cli::key_new`, and on failure it
    /// puts `format!("{err:?}")` — the whole `CliError`, derived `Debug` — into the payload the
    /// window renders into a **copy field**. `CliError::NotJson` carries `stdout_head`, and for
    /// `key new` that text is the document, and the document is the key: one library on the
    /// interpreter's path writing a warning to stdout is enough to reach it.
    ///
    /// `connect.js`'s `mintErrorNotice` had already found this and withholds the disclosure for
    /// the *user-initiated* mint. The Run screen never goes through it. So the masking is on
    /// [`ErrorPayload`] itself, and this asserts the composed payload rather than the masker —
    /// `redact::redact_keys` has its own unit tests, and what failed here was the wiring.
    #[test]
    fn a_failed_mint_cannot_put_the_key_in_the_payload_the_window_renders() {
        const KEY: &str = "fl-Zx8Qw2LmP0aTvB7nRcYuKj1EdHsGiF4oWqA6XyNzM3U";
        let err = cli::CliError::NotJson {
            command: "forgeloop fleet key new --name ForgeLoop desktop".into(),
            parse_error: "trailing characters at line 9 column 1".into(),
            stdout_head: format!("{{\n  \"key_id\": \"e4b51a51ce37\",\n  \"key\": \"{KEY}\"\n}}")
                .into(),
            stderr: Default::default(),
        };
        // The type masks on the way in, so the variant itself cannot be holding the key any more —
        // which is the guarantee `Masked` exists to give and the one a call-site fix could not.
        assert!(
            !format!("{err:?}").contains(KEY),
            "a hand-built CliError still carried the key"
        );
        // Exactly what `start` builds.
        let payload = ErrorPayload::new(ErrorCode::CliFailed, err.summary())
            .with_detail(vec![format!("{err:?}")]);

        let rendered = format!("{} {}", payload.message, payload.detail.join(" "));
        assert!(
            !rendered.contains(KEY),
            "the key reached the window: {rendered}"
        );
        assert!(
            rendered.contains(crate::redact::KEY_REDACTION),
            "and the detail must say something was removed rather than silently truncating: \
             {rendered}"
        );
        assert!(
            rendered.contains("e4b51a51ce37"),
            "the public id is not a credential and stays readable: {rendered}"
        );
    }

    // ---------------------------------------------------------------------------------------
    // Health poll state machine, against a scripted responder
    // ---------------------------------------------------------------------------------------

    /// A fake responder: hands back a scripted probe per tick, then repeats the last one.
    struct FakeResponder {
        script: Vec<Option<Probe>>,
        at: usize,
    }

    impl FakeResponder {
        fn new(script: Vec<Option<Probe>>) -> Self {
            Self { script, at: 0 }
        }

        fn next(&mut self) -> Option<Probe> {
            let probe = match self.script.get(self.at) {
                Some(scripted) => scripted.clone(),
                // Past the end, keep answering with the last scripted probe: a real port does not
                // stop having an opinion because the script ran out.
                None => self.script.last().cloned().flatten(),
            };
            self.at += 1;
            probe
        }
    }

    /// Drive the machine for `ticks` seconds, returning every verdict.
    fn drive(
        poll: &mut HealthPoll,
        responder: &mut FakeResponder,
        ticks: u64,
        alive: impl Fn(u64) -> bool,
    ) -> Vec<PollVerdict> {
        (1..=ticks)
            .map(|second| {
                poll.observe(Duration::from_secs(second), alive(second), responder.next())
            })
            .collect()
    }

    #[test]
    fn a_refused_port_then_loading_then_200_walks_the_phases_in_order() {
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder = FakeResponder::new(vec![
            Some(Probe::Refused),
            Some(Probe::Refused),
            Some(Probe::Answered {
                status: 503,
                body: r#"{"error":{"message":"Loading model"}}"#.into(),
            }),
            Some(answered(503)),
            Some(answered(200)),
        ]);
        let first_three = drive(&mut poll, &mut responder, 3, |_| true);
        assert_eq!(
            first_three,
            vec![
                PollVerdict::Waiting(StartPhase::Preparing),
                PollVerdict::Waiting(StartPhase::Preparing),
                PollVerdict::Waiting(StartPhase::Loading),
            ]
        );
        // Read while the 503 is the latest reading: the server's own account of itself is what the
        // UI displays, rather than a sentence this bridge made up about what 503 means.
        assert_eq!(poll.last().expect("probed").detail, "Loading model");

        let rest = (4..=5)
            .map(|second| poll.observe(Duration::from_secs(second), true, responder.next()))
            .collect::<Vec<_>>();
        assert_eq!(
            rest,
            vec![
                PollVerdict::Waiting(StartPhase::Loading),
                PollVerdict::Answering
            ]
        );
    }

    #[test]
    fn phases_never_walk_backwards() {
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder =
            FakeResponder::new(vec![Some(answered(503)), Some(Probe::Refused), None]);
        let verdicts = drive(&mut poll, &mut responder, 3, |_| true);
        assert_eq!(
            verdicts,
            vec![
                PollVerdict::Waiting(StartPhase::Loading),
                // A transient refusal must not tell the user their progress was lost.
                PollVerdict::Waiting(StartPhase::Loading),
                PollVerdict::Waiting(StartPhase::Loading),
            ]
        );
    }

    #[test]
    fn no_port_to_probe_yet_is_not_a_failure() {
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder = FakeResponder::new(vec![None]);
        let verdicts = drive(&mut poll, &mut responder, 3, |_| true);
        assert!(verdicts
            .iter()
            .all(|v| *v == PollVerdict::Waiting(StartPhase::Preparing)));
        assert!(
            poll.last().is_none(),
            "nothing was probed, so nothing is reported"
        );
    }

    #[test]
    fn a_child_that_exits_is_noticed_immediately() {
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder = FakeResponder::new(vec![Some(Probe::Refused)]);
        let verdicts = drive(&mut poll, &mut responder, 3, |second| second < 2);
        assert_eq!(verdicts[0], PollVerdict::Waiting(StartPhase::Preparing));
        assert_eq!(verdicts[1], PollVerdict::ChildGone);
    }

    #[test]
    fn a_server_that_became_ready_as_its_parent_died_is_still_ready() {
        // The probe is folded in before liveness, deliberately. A `serve` killed from another
        // terminal in the same instant the port opened must not be reported as a failure.
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder = FakeResponder::new(vec![Some(answered(200))]);
        let verdicts = drive(&mut poll, &mut responder, 1, |_| false);
        assert_eq!(verdicts, vec![PollVerdict::Answering]);
    }

    /// A command that prints `document` on stdout and exits 0 — a stand-in for `fleet serve --json`.
    ///
    /// Via a temp file and `type`/`cat`, **not** `echo`. A JSON document is nothing but quotes and
    /// braces, and passing one as an argument means running it through Rust's MSVCRT-style argument
    /// quoting and then `cmd.exe`'s entirely different parser, which mangles it — the first version
    /// of this helper did exactly that and the test failed for a reason that had nothing to do with
    /// the code under test. A path has no metacharacters, so nothing can go wrong on the way in.
    fn printing(document: &str) -> (Command, tempish::Temp) {
        let file = tempish::Temp::write(document);
        let command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/c", "type", &file.path]);
            c
        } else {
            let mut c = Command::new("cat");
            c.arg(&file.path);
            c
        };
        // The handle is returned, not dropped: it deletes the file when it goes, and the child has
        // to be able to read it first.
        (command, file)
    }

    /// A temp file that removes itself. Twenty lines, versus a dependency for two tests.
    mod tempish {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(0);

        pub struct Temp {
            pub path: String,
        }

        impl Temp {
            pub fn write(contents: &str) -> Self {
                let unique = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "forgeloop-supervise-{}-{unique}.json",
                    std::process::id()
                ));
                std::fs::write(&path, contents).expect("a writable temp dir");
                Self {
                    path: path.to_string_lossy().into_owned(),
                }
            }
        }

        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }

    fn supervisor_with(sink: Arc<RecordingSink>) -> (Arc<ModelSupervisor>, Arc<ChatManager>) {
        let emitter = Arc::new(Emitter::new(sink));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        let supervisor = Arc::new(ModelSupervisor::new(emitter, chat.clone()).expect("a client"));
        (supervisor, chat)
    }

    /// **Regression test for a supervisor-wide deadlock.**
    ///
    /// `spawn_watcher` used to call `finish_failed` while still holding the `managed` guard.
    /// `std::sync::Mutex` is not reentrant, so a `serve` that refused wedged the watcher task with
    /// the lock held forever: `session_status` blocked, and the window froze showing "Starting"
    /// with no error and no way out. Only the refusal path reached it, so every test that started
    /// a model successfully passed.
    ///
    /// The assertion that matters is not the state — it is that `status()` still *answers*.
    #[tokio::test]
    async fn a_refused_start_reports_the_clis_sentence_and_does_not_wedge_the_supervisor() {
        let sink = RecordingSink::new();
        let (supervisor, chat) = supervisor_with(sink.clone());
        let refusal = r#"{"command":"serve","ok":false,"error":"this model needs more memory than this machine has","reference":"X/Y"}"#;

        let (command, _file) = printing(refusal);
        supervisor
            .supervise(command, options(), None, None, 1)
            .await
            .expect("the spawn succeeds; the refusal is the child's");

        // Poll `status()` exactly as the UI does. Under the bug this call never returned and the
        // test hung instead of failing — hence the timeout around the whole wait.
        let settled = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let snapshot = supervisor.status();
                if snapshot.state == SessionState::Failed {
                    return snapshot;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("status() must keep answering while a start fails");

        let error = settled.error.expect("a failed session carries its error");
        assert_eq!(error.code, ErrorCode::CliFailed);
        // The CLI's own sentence, verbatim — not "exit code 1".
        assert_eq!(
            error.message,
            "this model needs more memory than this machine has"
        );
        assert!(
            sink.events()
                .iter()
                .any(|e| matches!(e, UiEvent::Error { .. })),
            "and it is pushed as an event, not only left in the snapshot"
        );
        assert!(chat.endpoint().is_none(), "nothing to chat with");
        // The lock is genuinely free afterwards, not merely free-looking.
        assert!(
            supervisor.managed.try_lock().is_ok(),
            "the watcher released the session lock"
        );
    }

    /// **The `--json` document is a payload, and a payload is not narration.**
    ///
    /// Measured before this was fixed: a `Qwen/Qwen3-4B-GGUF` start emitted 151 `Log` events, 84 of
    /// them the pretty-printed endpoint document, landing in a burst at the moment the user is
    /// watching for "ready" and ending on four lines reading `}`, `]`, `}`, `}`. Worse, they were
    /// never in `log_tail` — which is what `run.js` seeds the Output pane from on mount — so the
    /// same session looked different depending on whether you watched it start.
    ///
    /// The document here is deliberately multi-line, because the one-line form would pass under the
    /// bug too.
    #[tokio::test]
    async fn the_json_document_never_reaches_the_log_channel() {
        let sink = RecordingSink::new();
        let (supervisor, _chat) = supervisor_with(sink.clone());
        let document = "{\n  \"command\": \"serve\",\n  \"ok\": false,\n  \
                        \"error\": \"nope\"\n}";

        let (command, _file) = printing(document);
        supervisor
            .supervise(command, options(), None, None, 1)
            .await
            .expect("spawned");

        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if supervisor.status().state == SessionState::Failed {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the refusal settles");

        let logged: Vec<String> = sink
            .events()
            .iter()
            .filter_map(|e| match e {
                UiEvent::Log { line, .. } => Some(line.clone()),
                _ => None,
            })
            .collect();
        assert!(
            logged.is_empty(),
            "stdout was painted into the Output pane as narration: {logged:?}"
        );
        // And the CLI's sentence still arrived, so nothing diagnostic was traded away for quiet.
        let error = supervisor.status().error.expect("the refusal");
        assert_eq!(error.message, "nope");
    }

    /// The diagnostic the change above must not lose: text on stdout that is *not* a document.
    ///
    /// Something printed to the CLI's machine-readable channel is exactly why a start hangs with
    /// nothing to show for it, and it is the one case where those bytes are the whole explanation.
    /// They belong in the failure detail — labelled, next to the error — rather than interleaved
    /// through a hundred lines of narration.
    #[tokio::test]
    async fn stray_stdout_is_attached_to_the_failure_rather_than_lost() {
        let sink = RecordingSink::new();
        let (supervisor, _chat) = supervisor_with(sink.clone());
        // Exits 0 with junk on stdout: no document will ever parse out of this.
        let (command, _file) = printing("Defaulting to user installation\nnot json at all\n");
        supervisor
            .supervise(command, options(), None, None, 1)
            .await
            .expect("spawned");

        let settled = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let snapshot = supervisor.status();
                if snapshot.state == SessionState::Failed {
                    return snapshot;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the death settles");

        let detail = settled
            .error
            .expect("a failed session carries its error")
            .detail;
        assert!(
            detail.iter().any(|line| line.contains("not json at all")),
            "the stray stdout is the explanation and must reach the user: {detail:?}"
        );
        assert!(
            detail.iter().any(|line| line.contains("should have carried one JSON document")),
            "and it must be labelled, or it reads as a log line the CLI wrote on purpose: {detail:?}"
        );
    }

    /// The other half: a *parseable* document is a refusal the CLI already put into a sentence, so
    /// dumping it into the detail as well would be the same text twice in two registers.
    #[tokio::test]
    async fn a_complete_document_is_not_also_dumped_into_the_detail() {
        let sink = RecordingSink::new();
        let (supervisor, _chat) = supervisor_with(sink.clone());
        let refusal =
            r#"{"command":"serve","ok":false,"error":"needs more memory than this machine has"}"#;
        let (command, _file) = printing(refusal);
        supervisor
            .supervise(command, options(), None, None, 1)
            .await
            .expect("spawned");

        let settled = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let snapshot = supervisor.status();
                if snapshot.state == SessionState::Failed {
                    return snapshot;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the refusal settles");

        let error = settled.error.expect("carries its error");
        assert_eq!(error.message, "needs more memory than this machine has");
        assert!(
            !error
                .detail
                .iter()
                .any(|line| line.contains("should have carried one JSON document")),
            "a document that parsed is not stray stdout: {:?}",
            error.detail
        );
    }

    #[tokio::test]
    async fn a_child_that_prints_a_valid_endpoint_but_dies_is_a_failure_not_a_ready_session() {
        // `echo` exits immediately, so the document is real but nothing is listening. Readiness
        // needs BOTH the document and a socket that answers; this is the half that must not count.
        let sink = RecordingSink::new();
        let (supervisor, _chat) = supervisor_with(sink.clone());
        let document = r#"{"command":"serve","ok":true,"model":"M","openai_base_url":"http://127.0.0.1:9/v1","pid":1}"#;

        let (command, _file) = printing(document);
        supervisor
            .supervise(command, options(), None, None, 1)
            .await
            .expect("spawned");

        let settled = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let snapshot = supervisor.status();
                if matches!(snapshot.state, SessionState::Failed | SessionState::Ready) {
                    return snapshot;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("status() keeps answering");

        assert_eq!(
            settled.state,
            SessionState::Failed,
            "a document without a listening socket is not a ready session"
        );
        let error = settled.error.expect("carries its error");
        assert_eq!(error.code, ErrorCode::ChildDied);
    }

    #[tokio::test]
    async fn a_server_that_dies_after_it_was_ready_stops_being_ready() {
        // The window must not keep showing "Ready" over a dead endpoint. A real child, really
        // exiting, because the whole point is that `try_wait` sees a genuine process end.
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        chat.set_endpoint(Some(ChatEndpoint {
            openai_base_url: "http://127.0.0.1:1/v1".into(),
            api_key: Some("fl-test".into()),
        }));

        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/c", "exit", "0"]);
            c
        } else {
            let mut c = Command::new("true");
            c.arg("");
            c
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        guard::prepare(&mut command);
        let child = command.spawn().expect("a short-lived child");
        let tree = TreeGuard::adopt(&child).expect("guarded");

        let managed = Arc::new(Mutex::new(Some(Managed {
            run: 1,
            started: Instant::now(),
            state: SessionState::Ready,
            phase: None,
            last_line: "serving".into(),
            log_tail: VecDeque::from(vec!["the last thing it said".to_string()]),
            endpoint: Some(ServeEndpoint {
                openai_base_url: "http://127.0.0.1:1/v1".into(),
                ..ServeEndpoint::default()
            }),
            child_pid: child.id(),
            health: None,
            error: None,
            key: None,
            doc: String::new(),
            guard: tree,
            stopping: false,
        })));
        let child_slot = Arc::new(Mutex::new(Some(child)));

        tokio::time::timeout(
            Duration::from_secs(20),
            watch_until_it_dies(&managed, &emitter, &chat, &child_slot, 1),
        )
        .await
        .expect("the watcher notices the death rather than looping forever");

        let snapshot = managed
            .lock()
            .expect("lock")
            .as_ref()
            .map(Managed::snapshot)
            .expect("still there");
        assert_eq!(snapshot.state, SessionState::Stopped);
        assert!(snapshot.endpoint.is_none(), "the endpoint is gone with it");
        assert!(
            chat.endpoint().is_none(),
            "and chat is no longer pointed at it"
        );

        // The user gets told, with the server's own last words rather than an exit code.
        let error = sink
            .events()
            .into_iter()
            .find_map(|e| match e {
                UiEvent::Error { error, .. } => Some(error),
                _ => None,
            })
            .expect("an error event");
        assert_eq!(error.code, ErrorCode::ChildDied);
        assert_eq!(error.detail, vec!["the last thing it said".to_string()]);
        assert!(
            sink.kinds().contains(&"status"),
            "and the snapshot is pushed so a reloaded screen agrees"
        );
    }

    #[tokio::test]
    async fn an_ordinary_stop_is_not_reported_as_a_death() {
        // `stop()` sets `stopping` before it kills anything. The liveness watcher must return
        // quietly, or every deliberate shutdown would raise an error in the window.
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        let managed = Arc::new(Mutex::new(Some(Managed {
            run: 1,
            started: Instant::now(),
            state: SessionState::Ready,
            phase: None,
            last_line: String::new(),
            log_tail: VecDeque::new(),
            endpoint: None,
            child_pid: None,
            health: None,
            error: None,
            key: None,
            doc: String::new(),
            guard: TreeGuard::default(),
            stopping: true,
        })));
        let child_slot = Arc::new(Mutex::new(None));
        tokio::time::timeout(
            Duration::from_secs(20),
            watch_until_it_dies(&managed, &emitter, &chat, &child_slot, 1),
        )
        .await
        .expect("returns promptly");
        assert!(
            !sink.kinds().contains(&"error"),
            "a stop the app asked for is not a fault: {:?}",
            sink.kinds()
        );
    }

    #[test]
    fn the_deadline_ends_a_start_that_never_answers() {
        let mut poll = HealthPoll::new(Duration::from_secs(3));
        let mut responder = FakeResponder::new(vec![Some(Probe::Refused)]);
        let verdicts = drive(&mut poll, &mut responder, 4, |_| true);
        assert_eq!(verdicts[1], PollVerdict::Waiting(StartPhase::Preparing));
        assert_eq!(verdicts[2], PollVerdict::TimedOut);
    }

    #[test]
    fn an_unexpected_status_is_not_readiness() {
        let mut poll = HealthPoll::new(Duration::from_secs(600));
        let mut responder = FakeResponder::new(vec![Some(answered(404)), Some(answered(500))]);
        let verdicts = drive(&mut poll, &mut responder, 2, |_| true);
        assert!(verdicts
            .iter()
            .all(|v| matches!(v, PollVerdict::Waiting(_))));
    }

    // ---------------------------------------------------------------------------------------
    // URLs and documents
    // ---------------------------------------------------------------------------------------

    #[test]
    fn the_health_url_hangs_off_the_root_not_off_v1() {
        assert_eq!(
            health_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/health"
        );
        assert_eq!(
            health_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/health"
        );
        assert_eq!(
            health_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/health"
        );
    }

    #[test]
    fn health_detail_prefers_the_servers_own_words() {
        assert_eq!(
            health_detail(r#"{"error":{"message":"Loading model"}}"#),
            "Loading model"
        );
        assert_eq!(health_detail(r#"{"status":"ok"}"#), "ok");
        assert_eq!(health_detail(""), "");
        assert_eq!(health_detail("plain text"), "plain text");
    }

    const SERVE_DOCUMENT: &str = r#"{
      "command": "serve",
      "ok": true,
      "model": "Qwen3-8B",
      "base_url": "http://127.0.0.1:51099",
      "openai_base_url": "http://127.0.0.1:51100/v1",
      "anthropic_base_url": "http://127.0.0.1:51100",
      "model_id": "qwen3-8b",
      "auth_required": true,
      "key_ids": ["e4b51a51ce37"],
      "pid": 4242,
      "attempts": 2,
      "measured": {"decode_tps": 41.2, "basis": "timings"},
      "recovery": ["shrank the context"],
      "notes": ["a note"]
    }"#;

    #[test]
    fn the_serve_document_is_read_field_for_field() {
        let value: Value = serde_json::from_str(SERVE_DOCUMENT).expect("test json");
        let endpoint = parse_serve_document(&value).expect("a success document");
        assert_eq!(endpoint.model, "Qwen3-8B");
        assert_eq!(endpoint.model_id, "qwen3-8b");
        assert_eq!(endpoint.openai_base_url, "http://127.0.0.1:51100/v1");
        assert_eq!(endpoint.anthropic_base_url, "http://127.0.0.1:51100");
        assert!(endpoint.auth_required);
        assert_eq!(endpoint.key_ids, vec!["e4b51a51ce37"]);
        assert_eq!(endpoint.pid, 4242);
        assert_eq!(endpoint.attempts, 2);
        assert_eq!(endpoint.recovery, vec!["shrank the context"]);
        // The measurement is passed through whole, with its provenance intact.
        let measured = endpoint.measured.expect("a measurement");
        assert_eq!(measured["decode_tps"], 41.2);
        assert_eq!(measured["basis"], "timings");
    }

    #[test]
    fn a_skipped_measurement_is_none_and_never_a_zero() {
        let value: Value = serde_json::from_str(
            r#"{"ok":true,"openai_base_url":"http://127.0.0.1:1/v1","measured":null}"#,
        )
        .expect("test json");
        let endpoint = parse_serve_document(&value).expect("a success document");
        assert!(
            endpoint.measured.is_none(),
            "unknown is None, never a plausible default"
        );
    }

    #[test]
    fn a_refusal_document_becomes_the_clis_own_sentence() {
        let value: Value = serde_json::from_str(
            r#"{"command":"serve","ok":false,"error":"this model needs more memory than this machine has"}"#,
        )
        .expect("test json");
        let error = parse_serve_document(&value).expect_err("a refusal");
        assert_eq!(error.code, ErrorCode::CliFailed);
        assert_eq!(
            error.message,
            "this model needs more memory than this machine has"
        );
    }

    #[test]
    fn a_success_document_with_no_endpoint_is_refused() {
        let value: Value = serde_json::from_str(r#"{"ok":true}"#).expect("test json");
        assert!(parse_serve_document(&value).is_err());
    }

    #[test]
    fn a_document_is_taken_only_once_it_is_complete() {
        let mut buffer = String::new();
        for line in SERVE_DOCUMENT.lines() {
            buffer.push_str(line);
            buffer.push('\n');
            // Only the final `}` completes it. Intermediate lines that happen to end in `}` are
            // tried and fail to parse, which is the point of parsing rather than counting braces.
            if line.trim() != "}" {
                assert!(
                    take_document(&mut buffer).is_none(),
                    "completed early at {line:?}"
                );
            }
        }
        let document = take_document(&mut buffer).expect("the whole document");
        assert_eq!(document["model"], "Qwen3-8B");
        assert!(
            buffer.is_empty(),
            "the buffer is consumed so it cannot be parsed twice"
        );
    }

    // ---------------------------------------------------------------------------------------
    // Teardown — a real child, really killed
    // ---------------------------------------------------------------------------------------

    /// A child that will not exit on its own. `ping` is on every Windows install and every
    /// mainstream Unix, needs no interpreter, and blocks for as long as we ask.
    fn long_running() -> Command {
        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/c", "ping", "-n", "600", "127.0.0.1"]);
            c
        } else {
            let mut c = Command::new("sleep");
            c.arg("600");
            c
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    #[tokio::test]
    async fn the_guard_kills_a_spawned_child() {
        let mut command = long_running();
        guard::prepare(&mut command);
        let mut child = command.spawn().expect("ping/sleep is available");
        let mut tree = TreeGuard::adopt(&child).expect("the child can be guarded");
        assert!(tree.is_armed());
        assert!(
            child.try_wait().expect("can be polled").is_none(),
            "it is running"
        );

        assert!(tree.stop(), "the guard had something to stop");
        assert!(!tree.is_armed(), "and does not claim to still hold it");

        // On Windows the job kill is what ends it; nothing else was sent. Waiting proves the
        // process is actually gone rather than merely asked to go.
        let exited = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
        assert!(
            exited.is_ok(),
            "the child must not survive its guard being dropped"
        );
    }

    /// `session_status` is a **synchronous** `#[tauri::command]`, so it runs on the webview's main
    /// thread, where there is no Tokio reactor.
    ///
    /// That is legitimate — it only reads mutexes — but it is legitimate by accident unless
    /// something checks it. `send_chat` was synchronous too, and `ChatManager::send`'s
    /// `tokio::spawn` panicked through the platform event loop's `extern "C"` frame and **aborted
    /// the application** on the first chat message anybody sent. The failure mode is not "this
    /// command errors", it is "the window disappears", so the rule is worth pinning for every
    /// synchronous command rather than fixing once where it bit.
    ///
    /// `#[test]`, deliberately, not `#[tokio::test]`: a test inside a runtime cannot see this.
    #[test]
    fn the_synchronous_status_command_needs_no_runtime() {
        let sink = RecordingSink::new();
        let (supervisor, _chat) = supervisor_with(sink);
        let snapshot = supervisor.status();
        assert_eq!(snapshot.state, SessionState::Idle);
        assert!(snapshot.endpoint.is_none());
        // Drop runs `shutdown_blocking`, which is the other thing that must not need a reactor —
        // it is called from the window-close handler on the same thread.
    }

    #[tokio::test]
    async fn stopping_a_supervisor_with_no_session_is_not_an_error() {
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        let supervisor = ModelSupervisor::new(emitter, chat).expect("a client");
        let snapshot = supervisor.stop().await.expect("idempotent");
        assert_eq!(snapshot.state, SessionState::Idle);
        assert_eq!(supervisor.status().state, SessionState::Idle);
    }

    #[tokio::test]
    async fn a_second_start_is_refused_while_one_is_running() {
        // Driven through the state directly: the point under test is the one-at-a-time rule, and
        // making it depend on a real `fleet serve` would make it a test of this machine's Python.
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        let supervisor = ModelSupervisor::new(emitter, chat).expect("a client");
        *supervisor.managed.lock().expect("lock") = Some(Managed {
            run: 1,
            started: Instant::now(),
            state: SessionState::Ready,
            phase: None,
            last_line: String::new(),
            log_tail: VecDeque::new(),
            endpoint: None,
            child_pid: None,
            health: None,
            error: None,
            key: None,
            doc: String::new(),
            guard: TreeGuard::default(),
            stopping: false,
        });
        assert!(supervisor.occupied());
        let refused = supervisor
            .start(options())
            .await
            .expect_err("one at a time");
        assert_eq!(refused.code, ErrorCode::AlreadyRunning);
    }

    #[tokio::test]
    async fn shutdown_blocking_disarms_the_guard_and_clears_the_endpoint() {
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        let chat = Arc::new(ChatManager::new(emitter.clone()).expect("a client"));
        chat.set_endpoint(Some(ChatEndpoint {
            openai_base_url: "http://127.0.0.1:1/v1".into(),
            api_key: Some("fl-test".into()),
        }));
        let supervisor = ModelSupervisor::new(emitter, chat.clone()).expect("a client");

        let mut command = long_running();
        guard::prepare(&mut command);
        let child = command.spawn().expect("ping/sleep is available");
        let tree = TreeGuard::adopt(&child).expect("guarded");
        *supervisor.managed.lock().expect("lock") = Some(Managed {
            run: 1,
            started: Instant::now(),
            state: SessionState::Ready,
            phase: None,
            last_line: String::new(),
            log_tail: VecDeque::new(),
            endpoint: None,
            child_pid: child.id(),
            health: None,
            error: None,
            key: None,
            doc: String::new(),
            guard: tree,
            stopping: false,
        });
        *supervisor.child.lock().expect("lock") = Some(child);

        supervisor.shutdown_blocking();

        assert!(
            supervisor.child.lock().expect("lock").is_none(),
            "the child was released"
        );
        assert!(
            chat.endpoint().is_none(),
            "chat cannot be sent at a model that is gone"
        );
        let armed = supervisor
            .managed
            .lock()
            .expect("lock")
            .as_ref()
            .map(|m| m.guard.is_armed())
            .unwrap_or(false);
        assert!(!armed, "the guard fired");
    }
}
