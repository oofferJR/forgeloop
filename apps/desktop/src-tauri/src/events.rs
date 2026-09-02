//! Everything the backend pushes at the window, as one typed enum.
//!
//! There is exactly one event channel ([`EVENT_CHANNEL`]) and exactly one payload type
//! ([`UiEvent`]). The frontend subscribes once, switches on `kind`, and never has to guess at a
//! shape or discover a field by reading Rust. That is the whole justification for this module
//! existing separately from the two that produce the events: a union defined in one place can be
//! read in one place, and the JS side of a Tauri app has no type checker to catch a variant
//! somebody added to `session.rs` and forgot to handle.
//!
//! **Serialization shape.** Internally tagged on `kind`, fields flattened beside it and
//! camel-cased. A token event arrives in JS as:
//!
//! ```json
//! { "kind": "token", "seq": 412, "stream": "s3", "text": " because" }
//! ```
//!
//! Internally tagged rather than adjacent (`{"kind":..,"data":{..}}`) because the frontend reads
//! these in a hot loop — one per token at 2 tok/s is gentle, but a fast model on a small prompt
//! emits hundreds a second — and one less object hop per token is one less allocation per token.
//!
//! **Why `seq`.** Every event carries a monotonic sequence number from a single counter. Tauri's
//! event channel is ordered per-emitter, but the UI has to be able to say "I missed something"
//! rather than silently rendering a gap, and a counter is the cheapest way to make a dropped event
//! observable instead of invisible. It is not a timestamp and must not be used as one.
//!
//! **Why `run`.** Session events name the run they belong to. Stopping a model and starting
//! another immediately leaves the dying child's last few lines in flight; without a run id they
//! would paint the new session's panel with the old session's death. The supervisor increments the
//! run counter on every start, and the frontend drops any session event whose `run` is not the one
//! it is currently showing. This is not hypothetical — a `fleet serve` child can take a second or
//! two to finish draining its pipes after the endpoint has already gone.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// The single Tauri event name. One channel for every variant of [`UiEvent`].
///
/// Namespaced with a scheme-ish prefix so it cannot collide with Tauri's own built-in events
/// (`tauri://close-requested` and friends), which share the same global namespace.
pub const EVENT_CHANNEL: &str = "forgeloop://event";

// =================================================================================================
// Session vocabulary
// =================================================================================================

/// The coarse state of the managed model server. This is what the main button reads.
///
/// Six states and no more: the UI needs to answer "can I chat?", "should I show a spinner?" and
/// "is the start button a start button or a stop button?", and every additional state is another
/// combination somebody has to render. Detail belongs in [`StartPhase`] and
/// [`SessionSnapshot::last_line`], not in more variants here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SessionState {
    /// No managed server has been started, or the last one was stopped cleanly.
    Idle,
    /// A `fleet serve` child is running but the endpoint is not usable yet. See [`StartPhase`].
    Starting,
    /// The endpoint answers and the connection details are known. Chat may proceed.
    Ready,
    /// A stop was requested and the child has not exited yet.
    Stopping,
    /// The child exited on its own — the server died, or somebody killed it elsewhere.
    Stopped,
    /// The start did not produce a usable endpoint. The error and the log tail say why.
    Failed,
}

/// Where a start has got to. Only meaningful while [`SessionState::Starting`].
///
/// **These are derived from structural evidence, never from parsing the CLI's prose.** The fleet
/// CLI's wording belongs to the fleet CLI; matching on it here would create exactly the kind of
/// duplicated knowledge that drifts from its owner the first time somebody improves a sentence.
/// So each phase below is decided by something with a shape: a process exists, a socket refuses,
/// a socket answers 503, a socket answers 200, a JSON document arrived on stdout. The CLI's own
/// words ride along verbatim in `last_line` and are displayed, not interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StartPhase {
    /// The child is alive and nothing is listening yet. This covers planning, the download, the
    /// runtime install and the first moments of the launch — from the outside they are one state,
    /// and the narration in `last_line` is what tells them apart for a human.
    Preparing,
    /// Something answers on the endpoint port but reports that it is still loading the model
    /// (llama.cpp replies 503 to `GET /health` until the weights are in). This is the long one: a
    /// 17 GiB model is minutes here.
    Loading,
    /// `GET /health` returned 200. The server is up; ForgeLoop has not yet printed the connection
    /// details, which on a `serve` that measures means the benchmark is running.
    EndpointUp,
}

/// One reading of the managed session, as the frontend sees it.
///
/// Every number here either comes from the fleet CLI's own JSON or is something this process
/// measured itself (uptime, the health probe). Nothing is estimated, interpolated or filled in
/// with a plausible default: unknowns are `None` and the UI renders them as unknown. In
/// particular [`SessionSnapshot::measured`] is passed through verbatim from `serve --json`'s
/// `measured` block and is `None` when the measurement was skipped — the UI must then show no
/// speed at all rather than a prediction dressed as a reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionSnapshot {
    /// Which start this describes. See the module docstring.
    pub run: u64,
    pub state: SessionState,
    /// `Some` only while `state == Starting`.
    pub phase: Option<StartPhase>,
    /// Seconds since `start_model` was called, measured here with a monotonic clock.
    pub elapsed_s: f64,
    /// The most recent line the fleet CLI printed, verbatim and uninterpreted. Empty before the
    /// child says anything.
    pub last_line: String,
    /// Connection details, once `serve --json` has printed them. `None` until then — which is why
    /// [`SessionState::Ready`] and `endpoint.is_some()` are the same condition.
    pub endpoint: Option<ServeEndpoint>,
    /// The pid of the `fleet serve` child (not of llama-server, which is its grandchild and whose
    /// pid arrives inside [`ServeEndpoint`]).
    pub child_pid: Option<u32>,
    /// The last thing the health probe saw. `None` before the first probe.
    pub health: Option<HealthReading>,
    /// The tail of the child's output, kept so a failure can show what the server actually said.
    /// Capped at [`LOG_TAIL_LINES`].
    pub log_tail: Vec<String>,
    /// Set when `state == Failed`.
    pub error: Option<ErrorPayload>,
}

/// The subset of `forgeloop fleet serve --json` this app reads.
///
/// **These field names are a contract with the Python CLI**, pinned by
/// `tests/test_desktop_contract.py`. Every one of them is read straight out of the document
/// `_cmd_serve` writes to stdout; not one of them is computed here. If the GUI ever needs a
/// number that is not in this list, the fix is a new key in that document, not arithmetic in Rust
/// — see the batch note about duplicated logic drifting from its owner.
///
/// Note what is deliberately *absent*: an API key. `serve --json` strips the plaintext before it
/// renders (`_cmd_serve` redacts the endpoint first, and refuses to mint under `--json` at all),
/// so there is nothing to read here even if this struct asked for it. The key this app uses comes
/// from `fleet key new --json` and never leaves the Rust process.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServeEndpoint {
    /// Human-facing model name, e.g. `Qwen3-8B`. `serve --json` calls this `model`.
    pub model: String,
    /// The id to put in a chat request body. `serve --json` calls this `model_id`; it is empty
    /// without a gateway, in which case the caller falls back to `model`.
    pub model_id: String,
    /// The model server's own root — `/health`, `/metrics`, llama.cpp's native routes.
    pub base_url: String,
    /// The OpenAI-compatible base, ending in `/v1`. **This is the one to give a client.**
    pub openai_base_url: String,
    /// Root for Anthropic-SDK clients, or empty when there is no gateway (llama-server does not
    /// serve `/v1/messages` at all, and an empty string is the honest answer).
    pub anthropic_base_url: String,
    /// Whether the endpoint demands an API key.
    pub auth_required: bool,
    /// Public key ids that work right now. An id authenticates nothing and is safe to display.
    pub key_ids: Vec<String>,
    /// The model server's pid, as ForgeLoop reports it.
    pub pid: u32,
    /// How many launch attempts the recovery ladder needed. 1 means it worked first time.
    pub attempts: u32,
    /// `serve --json`'s `measured` block, passed through untouched, or `None` when the run skipped
    /// the measurement. This is the *only* speed number this bridge will hand the UI, and it is a
    /// measurement by construction.
    pub measured: Option<serde_json::Value>,
    /// One human-readable block per successful recovery. Meant to be printed.
    pub recovery: Vec<String>,
    /// Free-text notes from the launch.
    pub notes: Vec<String>,
}

/// What one `GET {base}/health` returned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthReading {
    /// The HTTP status, or `None` when nothing was listening.
    pub status: Option<u16>,
    /// The server's own explanation, when it sent one. llama.cpp puts `"loading model"` here
    /// while the weights are going in, and that string is displayed verbatim — it is the server's
    /// account of itself, not ours.
    pub detail: String,
    /// Seconds since the start, at the moment of the probe.
    pub at_elapsed_s: f64,
}

/// How many lines of child output to keep for a failure report.
///
/// Matches `forgeloop.fleet.runtimes.llamacpp.LOG_TAIL_LINES` in spirit: enough to contain the
/// actual complaint (a CUDA OOM, a missing shard, a refused port) plus the lines that led to it,
/// and few enough to paste into an issue.
pub const LOG_TAIL_LINES: usize = 40;

// =================================================================================================
// Errors
// =================================================================================================

/// Why something failed, in a shape the UI can branch on without matching English.
///
/// A structured code beside the message, because "show a Retry button for a timeout but a
/// Settings link for a bad key" is a decision the frontend has to make and it should not make it
/// by searching a sentence for a substring. The message stays human and stays first-class: it is
/// what the user reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ErrorCode {
    /// A managed session is already running and this request would have been the second one.
    AlreadyRunning,
    /// The operation needs a running session and there is none.
    NotRunning,
    /// The `fleet` CLI could not be launched at all — wrong path, missing interpreter.
    LauncherMissing,
    /// The CLI ran and refused, or exited non-zero. `detail` carries its last lines.
    CliFailed,
    /// The child came up but `/health` never answered inside the deadline.
    StartTimeout,
    /// The child exited while we were still waiting for it to become ready.
    ChildDied,
    /// A chat request could not reach the gateway.
    Transport,
    /// The gateway answered with an HTTP error. `detail` carries its `error.message`.
    HttpStatus,
    /// Anything else. Rare by construction; if this shows up often it wants its own code.
    Internal,
    //
    // Two variants that were here and are deliberately not:
    //
    // * `Cancelled` — a cancel is not a fault. It arrives as `Done { reason: Cancelled }`, and
    //   having a second spelling would mean a frontend could handle the wrong one and appear to
    //   work until somebody pressed stop.
    // * `StreamTruncated` — a body that ends without `[DONE]` still delivered its text, so it is
    //   `Done { reason: EndOfStream }` rather than an error. The distinction from a clean `[DONE]`
    //   is kept; calling it a failure would not be true.
    //
    // Both were written before the terminal-event contract in `chat::stream_chat` settled, and
    // both were dead. An enum variant nothing constructs is a case the frontend is invited to
    // handle and can never test.
}

/// A failure, ready to render.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ErrorPayload {
    pub code: ErrorCode,
    /// One sentence for a human. Never a debug-formatted Rust value.
    pub message: String,
    /// Supporting lines — typically the tail of the server's own log. Displayed in a disclosure,
    /// not in the headline. This is the field that makes "a start that fails surfaces the
    /// server's last log lines, not a bare exit code" true.
    #[serde(default)]
    pub detail: Vec<String>,
}

impl ErrorPayload {
    /// **Both constructors mask key-shaped text**, and that is a correctness requirement rather
    /// than caution. `ErrorPayload` is the type every backend failure crosses the IPC boundary in,
    /// and `run.js` renders `detail` into a **copy field** behind a disclosure — a field whose whole
    /// purpose is to be pasted into a bug report.
    ///
    /// The path that made this necessary: `ModelSupervisor::start` mints the session's key with
    /// `cli::key_new`, and on failure wrote `format!("{err:?}")` — the whole `CliError`, derived
    /// `Debug`, `stdout_head` and all — into `detail`. `connect.js`'s `mintErrorNotice` had already
    /// identified that exact leak and withholds the disclosure for the *user-initiated* mint; the
    /// Run screen's start path never goes through it. One caller was protected and the other was
    /// not, which is why the masking belongs on the type rather than at a call site.
    ///
    /// Applied here and in `cli::run_json_with`. Both, deliberately: `CliError` also reaches the
    /// window directly from `commands.rs` without ever becoming an `ErrorPayload`.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: crate::redact::redact_keys(&message.into()),
            detail: Vec::new(),
        }
    }

    pub fn with_detail(mut self, detail: Vec<String>) -> Self {
        self.detail = detail
            .iter()
            .map(|line| crate::redact::redact_keys(line))
            .collect();
        self
    }
}

/// Which channel a log line came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LogStream {
    /// The CLI's machine-readable channel. In `--json` mode this carries exactly one document and
    /// nothing else, so a line here is almost always part of that document.
    Stdout,
    /// Everything a human would have read on the terminal. In `--json` mode `Out.line`,
    /// `Out.note` and `Out.error` all land here — see the `Out` class in `forgeloop/fleet/cli.py`,
    /// which splits the two channels precisely so chatter cannot corrupt the document.
    Stderr,
}

/// Why a chat stream ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DoneReason {
    /// The server sent `data: [DONE]`. The only unambiguously complete ending.
    Done,
    /// The body ended cleanly but without `[DONE]`. Some proxies do this; the text is intact and
    /// the UI should keep it, but it is a different fact from `Done` and is reported as one.
    EndOfStream,
    /// The user pressed stop.
    Cancelled,
}

// =================================================================================================
// The event
// =================================================================================================

/// Everything the backend pushes at the window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum UiEvent {
    /// The managed server moved forward, or is still moving forward.
    ///
    /// Emitted on every phase change **and** on a heartbeat while `Preparing`/`Loading`, because
    /// the honest answer during a two-minute model load is "still going, this long so far, here
    /// is the last thing it said" and a UI that shows a frozen spinner instead is a UI people
    /// force-quit. `last_line` is the CLI's own text, verbatim.
    Progress {
        seq: u64,
        run: u64,
        phase: StartPhase,
        elapsed_s: f64,
        last_line: String,
    },

    /// One line of output from the `fleet serve` child, exactly as it was written.
    ///
    /// Not filtered, not reformatted, not classified. The UI shows these in a console pane; the
    /// point is that when something goes wrong the user can read what the server said rather than
    /// what this bridge thought about what the server said.
    Log {
        seq: u64,
        run: u64,
        stream: LogStream,
        line: String,
    },

    /// The session's state changed. Carries the whole snapshot, not a delta.
    ///
    /// Whole snapshots because a UI that applies deltas has to be correct about every one of them,
    /// and one dropped event leaves it permanently wrong. A snapshot is idempotent: render the
    /// latest and you are right regardless of what you missed.
    ///
    /// Boxed, and not for tidiness: an enum is as large as its largest variant, so an unboxed
    /// snapshot here would make every [`UiEvent::Token`] — one per token, the hot path — carry
    /// that much stack. `Box<T>` serialises exactly as `T`, so the wire format is unchanged and
    /// the frontend cannot tell.
    Status {
        seq: u64,
        run: u64,
        status: Box<SessionSnapshot>,
    },

    /// Visible assistant text — the answer the user is meant to read.
    Token {
        seq: u64,
        /// Which chat stream this belongs to. Several can be in flight in principle; the UI is
        /// expected to render only the one it asked for.
        stream: String,
        /// The fragment, to be appended. Not a whole message, not a whole token necessarily —
        /// whatever the server put in this delta, after the reasoning split.
        text: String,
    },

    /// Chain-of-thought text — what the model is thinking, not what it is answering.
    ///
    /// A separate variant rather than a flag on [`UiEvent::Token`] so the UI can put it somewhere
    /// else: collapsed, greyed, behind a disclosure. Emitting it as ordinary text would mean a
    /// reasoning model appears to answer a question with its own scratch work; emitting nothing
    /// at all would mean thirty seconds of a blank window that looks exactly like a hang.
    Reasoning {
        seq: u64,
        stream: String,
        text: String,
    },

    /// A chat stream finished.
    Done {
        seq: u64,
        stream: String,
        reason: DoneReason,
        /// The server's own `finish_reason` from the last delta that carried one (`"stop"`,
        /// `"length"`, ...), or empty when it never sent one. Passed through, not inferred.
        finish_reason: String,
        /// How much visible text and how much reasoning this stream produced. Character counts,
        /// not token counts — this process does not tokenize and will not pretend to.
        visible_chars: usize,
        reasoning_chars: usize,
    },

    /// Something failed. Scoped to a run, a stream, or neither.
    Error {
        seq: u64,
        /// Set when this concerns the managed session.
        run: Option<u64>,
        /// Set when this concerns one chat stream.
        stream: Option<String>,
        error: ErrorPayload,
    },
}

impl UiEvent {
    /// The variant name, for logging and for tests that do not care about payloads.
    pub fn kind(&self) -> &'static str {
        match self {
            UiEvent::Progress { .. } => "progress",
            UiEvent::Log { .. } => "log",
            UiEvent::Status { .. } => "status",
            UiEvent::Token { .. } => "token",
            UiEvent::Reasoning { .. } => "reasoning",
            UiEvent::Done { .. } => "done",
            UiEvent::Error { .. } => "error",
        }
    }

    /// The sequence number this event was stamped with.
    pub fn seq(&self) -> u64 {
        match self {
            UiEvent::Progress { seq, .. }
            | UiEvent::Log { seq, .. }
            | UiEvent::Status { seq, .. }
            | UiEvent::Token { seq, .. }
            | UiEvent::Reasoning { seq, .. }
            | UiEvent::Done { seq, .. }
            | UiEvent::Error { seq, .. } => *seq,
        }
    }
}

// =================================================================================================
// Delivery
// =================================================================================================

/// Where events go.
///
/// A trait, and the reason is not testability alone: it is what keeps `session.rs` and `chat.rs`
/// free of any Tauri import. The supervisor and the chat relay are ordinary Rust that pushes
/// values at a sink; the window is one implementation of that sink and a `Vec` in a test is
/// another. Nothing in the logic below can accidentally depend on a webview being alive.
///
/// Implementations must be cheap and must not block — `emit` is called from inside the token loop,
/// once per delta.
pub trait EventSink: Send + Sync + 'static {
    fn emit(&self, event: UiEvent);
}

/// Stamps sequence numbers and forwards. Construct one per process and share it.
///
/// The counter lives here rather than in the two producers so there is a single ordering across
/// session events and chat events. A UI that interleaves "the server died" with "here is the next
/// token" needs to know which came first, and two independent counters could not tell it.
pub struct Emitter {
    sink: Arc<dyn EventSink>,
    seq: AtomicU64,
}

impl Emitter {
    pub fn new(sink: Arc<dyn EventSink>) -> Self {
        Self {
            sink,
            seq: AtomicU64::new(0),
        }
    }

    /// Stamp and send. The closure receives the sequence number so no caller has to remember to
    /// ask for one — forgetting would produce an event with `seq: 0` that silently breaks the
    /// frontend's gap detection.
    pub fn emit(&self, make: impl FnOnce(u64) -> UiEvent) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        self.sink.emit(make(seq));
    }
}

impl std::fmt::Debug for Emitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Emitter")
            .field("seq", &self.seq.load(Ordering::Relaxed))
            .finish()
    }
}

/// A sink that keeps everything, for tests and for a debug pane.
///
/// Not `#[cfg(test)]`: both `session.rs` and `chat.rs` test against it, integration tests outside
/// this crate would want it, and it is twenty lines. A `Mutex<Vec<_>>` is the right amount of
/// machinery for something whose contention is one test thread.
#[derive(Default)]
pub struct RecordingSink {
    events: Mutex<Vec<UiEvent>>,
}

impl RecordingSink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Everything emitted so far, in order.
    pub fn events(&self) -> Vec<UiEvent> {
        self.events.lock().expect("recording sink poisoned").clone()
    }

    /// Just the variant names, for assertions about ordering.
    pub fn kinds(&self) -> Vec<&'static str> {
        self.events().iter().map(UiEvent::kind).collect()
    }

    /// Concatenated [`UiEvent::Token`] text for one stream.
    pub fn visible(&self, stream: &str) -> String {
        self.events()
            .iter()
            .filter_map(|e| match e {
                UiEvent::Token {
                    stream: s, text, ..
                } if s == stream => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Concatenated [`UiEvent::Reasoning`] text for one stream.
    pub fn reasoning(&self, stream: &str) -> String {
        self.events()
            .iter()
            .filter_map(|e| match e {
                UiEvent::Reasoning {
                    stream: s, text, ..
                } if s == stream => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: UiEvent) {
        self.events
            .lock()
            .expect("recording sink poisoned")
            .push(event);
    }
}

/// A sink that drops everything. For the paths that have no window yet.
pub struct NullSink;

impl EventSink for NullSink {
    fn emit(&self, _event: UiEvent) {}
}

// =================================================================================================
// Tauri delivery
// =================================================================================================

/// The only place in this crate that names Tauri.
#[cfg(feature = "tauri-app")]
pub mod tauri_glue {
    use super::{EventSink, UiEvent, EVENT_CHANNEL};
    use tauri::{AppHandle, Emitter as _, Runtime};

    /// Wraps an `AppHandle` so it can be an [`EventSink`].
    ///
    /// A newtype rather than a blanket `impl EventSink for AppHandle<R>`, because the orphan rule
    /// permits that but the resulting API would let any `AppHandle` in scope be passed where a
    /// sink is wanted, which reads as an accident rather than a decision.
    pub struct WindowSink<R: Runtime>(pub AppHandle<R>);

    impl<R: Runtime> EventSink for WindowSink<R> {
        fn emit(&self, event: UiEvent) {
            // A failed emit means the window is gone. That is not an error worth propagating —
            // there is nobody left to tell — and it must not abort a token loop that is also
            // responsible for tearing a child process down.
            let _ = self.0.emit(EVENT_CHANNEL, &event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_serialize_internally_tagged_and_camel_cased() {
        let event = UiEvent::Token {
            seq: 7,
            stream: "s1".into(),
            text: " because".into(),
        };
        let json = serde_json::to_value(&event).expect("serializes");
        assert_eq!(json["kind"], "token");
        assert_eq!(json["seq"], 7);
        assert_eq!(json["stream"], "s1");
        assert_eq!(json["text"], " because");
        // The tag must be flat beside the fields, not nested under a `data` key.
        assert!(json.get("data").is_none());
    }

    #[test]
    fn progress_field_names_are_camel_case() {
        let event = UiEvent::Progress {
            seq: 1,
            run: 2,
            phase: StartPhase::Loading,
            elapsed_s: 12.5,
            last_line: "loading".into(),
        };
        let json = serde_json::to_value(&event).expect("serializes");
        assert_eq!(json["kind"], "progress");
        assert_eq!(json["phase"], "loading");
        assert_eq!(json["elapsedS"], 12.5);
        assert_eq!(json["lastLine"], "loading");
    }

    #[test]
    fn every_variant_round_trips() {
        let snapshot = SessionSnapshot {
            run: 1,
            state: SessionState::Ready,
            phase: None,
            elapsed_s: 3.0,
            last_line: String::new(),
            endpoint: Some(ServeEndpoint {
                model: "Qwen3-8B".into(),
                openai_base_url: "http://127.0.0.1:8080/v1".into(),
                ..ServeEndpoint::default()
            }),
            child_pid: Some(42),
            health: Some(HealthReading {
                status: Some(200),
                detail: String::new(),
                at_elapsed_s: 2.0,
            }),
            log_tail: vec!["a".into()],
            error: None,
        };
        let all = vec![
            UiEvent::Progress {
                seq: 0,
                run: 1,
                phase: StartPhase::Preparing,
                elapsed_s: 0.0,
                last_line: String::new(),
            },
            UiEvent::Log {
                seq: 1,
                run: 1,
                stream: LogStream::Stderr,
                line: "x".into(),
            },
            UiEvent::Status {
                seq: 2,
                run: 1,
                status: Box::new(snapshot),
            },
            UiEvent::Token {
                seq: 3,
                stream: "s".into(),
                text: "hi".into(),
            },
            UiEvent::Reasoning {
                seq: 4,
                stream: "s".into(),
                text: "hmm".into(),
            },
            UiEvent::Done {
                seq: 5,
                stream: "s".into(),
                reason: DoneReason::Done,
                finish_reason: "stop".into(),
                visible_chars: 2,
                reasoning_chars: 3,
            },
            UiEvent::Error {
                seq: 6,
                run: Some(1),
                stream: None,
                error: ErrorPayload::new(ErrorCode::ChildDied, "it died")
                    .with_detail(vec!["last line".into()]),
            },
        ];
        for event in all {
            let text = serde_json::to_string(&event).expect("serializes");
            let back: UiEvent = serde_json::from_str(&text).expect("round trips");
            assert_eq!(event, back, "round trip changed {}", event.kind());
        }
    }

    #[test]
    fn emitter_stamps_a_single_monotonic_sequence() {
        let sink = RecordingSink::new();
        let emitter = Emitter::new(sink.clone());
        emitter.emit(|seq| UiEvent::Token {
            seq,
            stream: "s".into(),
            text: "a".into(),
        });
        emitter.emit(|seq| UiEvent::Log {
            seq,
            run: 0,
            stream: LogStream::Stdout,
            line: "b".into(),
        });
        emitter.emit(|seq| UiEvent::Reasoning {
            seq,
            stream: "s".into(),
            text: "c".into(),
        });
        let seqs: Vec<u64> = sink.events().iter().map(UiEvent::seq).collect();
        assert_eq!(seqs, vec![0, 1, 2], "one counter across every producer");
    }
}
