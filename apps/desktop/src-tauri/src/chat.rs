//! Streaming chat against the fleet gateway, driven from Rust.
//!
//! **Why this is not `fetch()` in the webview.** Three reasons, and each one is a thing the
//! frontend structurally cannot do well:
//!
//! 1. **The API key never enters the renderer.** The gateway wants
//!    `Authorization: Bearer <key>` (see `_presented_key` in `forgeloop/fleet/gateway/server.py`).
//!    A key in JS is a key in the devtools network pane, in any injected script, and in whatever a
//!    model talks the page into rendering. Here it lives in one Rust struct that has no serializer
//!    and is never part of an event payload.
//! 2. **No CSP or CORS to negotiate.** A Tauri webview's origin is not `http://127.0.0.1:PORT`, so
//!    every request from JS is cross-origin and every one of them depends on a preflight the
//!    gateway has to be configured to answer. From Rust there is no origin, no preflight and no
//!    connect-src to widen — which also means the page's CSP can stay closed.
//! 3. **One place owns the connection.** Cancellation, the read timeout, and the "the server died
//!    mid-answer" path are one state machine here instead of three in a component tree.
//!
//! **The reasoning split, and where its rules come from.** `forgeloop/fleet/bench.py` IS THE
//! SOURCE OF TRUTH for how an OpenAI-compatible response is split into visible text and chain of
//! thought. It solved this before this file existed, for the same servers, and the rules here are
//! a deliberate mirror of `raw_parts`, `REASONING_FIELDS`, `THINK_OPEN`/`THINK_CLOSE` and
//! `split_think`. Where this file departs from it, it says so and says why — there is exactly one
//! such place, [`ThinkSplitter`], and the reason is that bench.py parses markers once over a
//! finished response while a chat window has to show text as it arrives.
//!
//! Two shapes carry reasoning and a single llama.cpp binary produces either one depending on
//! whether `--jinja` is on:
//!
//! * a dedicated `delta.reasoning_content` (or `delta.reasoning`) field, with `content` empty
//!   until the thought ends — this is Qwen3's shape and the common one;
//! * an in-band `<think>...</think>` span left inside `content`.
//!
//! Both are handled, and both are emitted as [`UiEvent::Reasoning`] rather than as text, so the UI
//! can collapse them. A reasoning model that produced nothing but [`UiEvent::Token`] events would
//! show a blank window for the entire thought, which at the 2 tok/s this machine actually runs is
//! minutes of something that looks broken.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::watch;
use tokio::task::JoinHandle;

use crate::events::{DoneReason, Emitter, ErrorCode, ErrorPayload, UiEvent};

// =================================================================================================
// SSE framing
// =================================================================================================

/// One thing pulled out of the event stream.
#[derive(Debug, Clone, PartialEq)]
pub enum SseFrame {
    /// A parsed JSON object from a `data:` line.
    Chunk(Value),
    /// `data: [DONE]`. Nothing after this matters.
    Done,
}

/// Turns arbitrary byte chunks into SSE frames.
///
/// **Byte-oriented on purpose.** The obvious version takes `&str` and is wrong: a chunk boundary
/// can fall in the middle of a multi-byte codepoint, and `String::from_utf8_lossy` on each chunk
/// would turn a perfectly good `é` into two replacement characters — reliably, on any non-ASCII
/// answer. Buffering bytes and decoding only whole lines cannot hit that, because a UTF-8
/// continuation byte is never `\n`.
///
/// The parsing rules are `bench.py`'s `Client.stream`, which is the source of truth:
///
/// * split on `\n` (Python iterates the HTTP response by line, which does the same);
/// * `strip()` the line, so a trailing `\r` from CRLF framing goes away for free;
/// * ignore anything that is empty or does not start with `data:` — that covers SSE comments
///   (`: keep-alive`), `event:` lines and blank separators;
/// * `[DONE]` ends the stream;
/// * **a chunk that will not parse as JSON is skipped, not fatal.** bench.py's reason applies
///   exactly here: a truncated final chunk is what a server killed mid-response produces, and it
///   should end the answer, not replace it with a parse error.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    done: bool,
}

/// Refuse to grow the line buffer past this. A `data:` line is one JSON chunk; a megabyte of it
/// without a newline is not a slow server, it is something that will never terminate, and an
/// unbounded `Vec` fed by a socket is how a chat window eats all the memory on the machine.
const MAX_SSE_LINE_BYTES: usize = 8 * 1024 * 1024;

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed bytes; get back whatever complete frames they completed.
    ///
    /// A `data:` line split across two calls is the normal case, not the edge case — reqwest hands
    /// over whatever arrived in a TCP segment, and at a few hundred bytes per chunk a JSON delta
    /// straddles reads constantly.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseFrame> {
        if self.done {
            return Vec::new();
        }
        let mut frames = Vec::new();
        for &byte in bytes {
            if byte == b'\n' {
                let line = std::mem::take(&mut self.buf);
                if let Some(frame) = Self::parse_line(&line) {
                    let finished = frame == SseFrame::Done;
                    frames.push(frame);
                    if finished {
                        self.done = true;
                        self.buf.clear();
                        return frames;
                    }
                }
            } else if self.buf.len() < MAX_SSE_LINE_BYTES {
                self.buf.push(byte);
            }
        }
        frames
    }

    /// Flush whatever is left when the body ends.
    ///
    /// A server that closes without a final newline still meant its last line. Python's line
    /// iteration yields that trailing fragment too, so ignoring it here would be a divergence from
    /// the source of truth in the one case where it costs the user their last few tokens.
    pub fn finish(&mut self) -> Vec<SseFrame> {
        if self.done {
            return Vec::new();
        }
        let line = std::mem::take(&mut self.buf);
        Self::parse_line(&line).into_iter().collect()
    }

    /// Has `[DONE]` been seen?
    pub fn saw_done(&self) -> bool {
        self.done
    }

    fn parse_line(raw: &[u8]) -> Option<SseFrame> {
        // Lossy, matching bench.py's `errors="replace"`: a malformed byte in a comment line must
        // not take down an answer that is otherwise arriving perfectly.
        let text = String::from_utf8_lossy(raw);
        let line = text.trim();
        if line.is_empty() || !line.starts_with("data:") {
            return None;
        }
        let payload = line["data:".len()..].trim();
        if payload == "[DONE]" {
            return Some(SseFrame::Done);
        }
        match serde_json::from_str::<Value>(payload) {
            // bench.py yields only objects (`isinstance(chunk, dict)`); a bare array or number on
            // a data line is not a chat chunk and pretending otherwise would push nonsense into
            // the extractor.
            Ok(value) if value.is_object() => Some(SseFrame::Chunk(value)),
            _ => None,
        }
    }
}

// =================================================================================================
// Reasoning extraction — a mirror of bench.py
// =================================================================================================

/// Message fields that carry a reasoning model's chain of thought, in preference order.
///
/// Mirrors `bench.py`'s `REASONING_FIELDS`. `reasoning_content` is llama-server's spelling (on
/// both `message` and a streamed `delta`); `reasoning` is what several OpenAI-compatible proxies
/// chose. Anything not on this list stays in `content` and is handled by the `<think>` path.
pub const REASONING_FIELDS: [&str; 2] = ["reasoning_content", "reasoning"];

/// The in-band markers a build that does NOT parse reasoning leaves in `content`.
/// `bench.py`'s `THINK_OPEN` / `THINK_CLOSE`.
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";

/// `(content, reasoning)` exactly as the server spelled them — **no `<think>` parsing**.
///
/// A line-for-line mirror of `bench.py`'s `raw_parts`, including the parts that look odd until you
/// read its docstring:
///
/// * `message` is tried before `delta`, and only one of them is read per choice;
/// * the reasoning fields are tried in order and **the first non-empty one wins** — a server that
///   sends both `reasoning_content` and `reasoning` must not have its thought counted twice;
/// * `found` guards the legacy `choices[].text` fallback, so a chat delta never also contributes a
///   completions-shaped body;
/// * an unexpected shape yields `("", "")` rather than an error, because an empty response is a
///   fact the caller acts on while an exception here would report a client bug as a model failure.
pub fn raw_parts(payload: &Value) -> (String, String) {
    let Some(choices) = payload.get("choices").and_then(Value::as_array) else {
        return (String::new(), String::new());
    };
    let mut content = String::new();
    let mut reasoning = String::new();
    for choice in choices {
        let Some(choice) = choice.as_object() else {
            continue;
        };
        let mut found = false;
        for holder in ["message", "delta"] {
            let Some(part) = choice.get(holder).and_then(Value::as_object) else {
                continue;
            };
            if let Some(body) = part.get("content").and_then(Value::as_str) {
                content.push_str(body);
                found = true;
            }
            for key in REASONING_FIELDS {
                if let Some(thought) = part.get(key).and_then(Value::as_str) {
                    if !thought.is_empty() {
                        reasoning.push_str(thought);
                        found = true;
                        break;
                    }
                }
            }
            if found {
                break;
            }
        }
        if found {
            continue;
        }
        if let Some(text) = choice.get("text").and_then(Value::as_str) {
            content.push_str(text);
        }
    }
    (content, reasoning)
}

/// Split in-band `<think>...</think>` markers out of one finished string -> `(visible, reasoning)`.
///
/// A mirror of `bench.py`'s `split_think`, handling the same three real shapes:
///
/// * `"<think>why</think>42"` — the ordinary case;
/// * `"why</think>42"` — the chat template pre-filled the opening tag, so the model only ever
///   emits the closer. Detected by a closing tag with no opener anywhere before it;
/// * `"<think>why"` — the budget ran out mid-thought; everything after the opener is reasoning and
///   the visible answer is empty.
///
/// Text with no markers comes back as `(text, "")`. Kept here as a batch function even though the
/// streaming path uses [`ThinkSplitter`], because it is the definition the incremental version is
/// tested against.
pub fn split_think(text: &str) -> (String, String) {
    if text.is_empty() {
        return (String::new(), String::new());
    }
    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut rest = text;

    if let Some(close_at) = rest.find(THINK_CLOSE) {
        if !rest[..close_at].contains(THINK_OPEN) {
            reasoning.push_str(&rest[..close_at]);
            rest = &rest[close_at + THINK_CLOSE.len()..];
        }
    }
    loop {
        let Some(open_at) = rest.find(THINK_OPEN) else {
            visible.push_str(rest);
            break;
        };
        visible.push_str(&rest[..open_at]);
        let after = &rest[open_at + THINK_OPEN.len()..];
        let Some(close_at) = after.find(THINK_CLOSE) else {
            reasoning.push_str(after); // unterminated: the budget ran out inside the thought
            break;
        };
        reasoning.push_str(&after[..close_at]);
        rest = &after[close_at + THINK_CLOSE.len()..];
    }
    (visible, reasoning)
}

/// One classified fragment out of the incremental splitter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Visible(String),
    Reasoning(String),
}

/// The longest prefix of a marker that has to be held back so a marker split across two chunks is
/// still recognised. `</think>` is 8 bytes, so 7 is the longest proper prefix.
const MARKER_HOLD: usize = THINK_CLOSE.len() - 1;

/// [`split_think`], incrementally.
///
/// **This is the one place that departs from bench.py, and here is exactly how much.** bench.py
/// accumulates the whole response and parses markers once at the end, for a reason it states: a
/// marker can arrive split across two SSE chunks. A chat window cannot wait for the end — that is
/// the entire feature — so this holds back the last [`MARKER_HOLD`] bytes, which is enough that a
/// marker straddling any chunk boundary is still found intact. For the two ordinary shapes the
/// output is *identical* to `split_think` over the concatenated input, and the test feeds every
/// possible chunking of a set of inputs to prove it.
///
/// The divergence is one case, and it is inherent rather than an oversight. bench.py's
/// pre-filled-opener rule — "a `</think>` with no opener before it means the whole prefix was
/// thought" — is a statement about the *entire* response, so it is not decidable from a prefix.
/// Precisely: **text already streamed cannot be reclassified.** If the closer arrives while the
/// prologue is still in `pending` (one chunk, or any chunking where the closer lands before the
/// prologue is committed) the answer is identical to `split_think`. If the prologue was streamed
/// first, it stays in the answer pane.
///
/// The alternative — holding all output until a marker or the end of the response — would blank
/// the window for the entire generation of every non-reasoning model, which is the failure this
/// file exists to prevent. So the prologue streams. What is still salvaged in that case is worth
/// naming: the marker itself is consumed rather than shown as literal `</think>` in the answer,
/// everything after it is correctly the answer, and anything not yet committed *is* reclassified.
/// And the shape only arises at all on a server that pre-fills the opener **and** declines to use
/// `reasoning_content`; when the dedicated field is present — Qwen3's actual behaviour, and the
/// path in [`emit_frames`] that never touches this splitter — there is no ambiguity to resolve.
#[derive(Debug, Default)]
pub struct ThinkSplitter {
    pending: String,
    inside: bool,
    /// Are we still before any marker? bench.py's pre-filled-opener rule is applied exactly once,
    /// at the very beginning of the response, and this is that "once". It is cleared when the rule
    /// fires and when an opener is consumed — **not** when ordinary visible text is committed,
    /// because a response whose thought is still arriving has not stopped being a prologue merely
    /// because some of it has already been shown. That is what keeps `"a</think>b</think>c"`
    /// matching the batch function, which treats only the first bare closer specially.
    prologue: bool,
}

impl ThinkSplitter {
    pub fn new() -> Self {
        Self {
            pending: String::new(),
            inside: false,
            prologue: true,
        }
    }

    /// Feed more content text; get back whatever can now be classified for certain.
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.pending.push_str(text);
        self.drain(false)
    }

    /// The stream ended. Flush the held-back tail.
    ///
    /// Whatever is left belongs to whichever side we were on, which is bench.py's rule for an
    /// unterminated span: text after an opener with no closer is reasoning.
    pub fn finish(&mut self) -> Vec<Piece> {
        self.drain(true)
    }

    fn drain(&mut self, final_flush: bool) -> Vec<Piece> {
        let mut out: Vec<Piece> = Vec::new();
        loop {
            if self.inside {
                if let Some(close_at) = self.pending.find(THINK_CLOSE) {
                    let thought: String = self.pending[..close_at].into();
                    self.pending = self.pending[close_at + THINK_CLOSE.len()..].into();
                    push_piece(&mut out, Piece::Reasoning(thought));
                    self.inside = false;
                    continue;
                }
                let keep = if final_flush {
                    0
                } else {
                    hold_back(&self.pending)
                };
                let cut = split_at_char_boundary(&self.pending, keep);
                if cut > 0 {
                    let thought: String = self.pending[..cut].into();
                    self.pending = self.pending[cut..].into();
                    push_piece(&mut out, Piece::Reasoning(thought));
                }
                break;
            }

            // Not inside a thought. An opener moves us in; while this is still the prologue, a
            // closer that arrives *first* means everything before it was thought — bench.py's
            // pre-filled-tag shape, applied to whatever has not been streamed yet.
            let open_at = self.pending.find(THINK_OPEN);
            let close_at = if self.prologue {
                self.pending.find(THINK_CLOSE)
            } else {
                None
            };
            match (open_at, close_at) {
                // A bare closer, and it comes first: the prologue was a thought. Whatever is still
                // pending is reclassified; whatever was already shown cannot be, and the marker
                // itself is consumed rather than left in the answer as literal text.
                (open, Some(close)) if close < open.unwrap_or(usize::MAX) => {
                    let thought: String = self.pending[..close].into();
                    self.pending = self.pending[close + THINK_CLOSE.len()..].into();
                    push_piece(&mut out, Piece::Reasoning(thought));
                    self.prologue = false;
                    continue;
                }
                (Some(open), _) => {
                    let seen: String = self.pending[..open].into();
                    self.pending = self.pending[open + THINK_OPEN.len()..].into();
                    push_piece(&mut out, Piece::Visible(seen));
                    self.inside = true;
                    self.prologue = false;
                    continue;
                }
                (None, None) => {
                    let keep = if final_flush {
                        0
                    } else {
                        hold_back(&self.pending)
                    };
                    let cut = split_at_char_boundary(&self.pending, keep);
                    if cut > 0 {
                        let seen: String = self.pending[..cut].into();
                        self.pending = self.pending[cut..].into();
                        push_piece(&mut out, Piece::Visible(seen));
                    }
                    break;
                }
                (None, Some(_)) => {
                    unreachable!("guarded above: with no opener, any closer comes first")
                }
            }
        }
        out
    }
}

/// Never emit an empty fragment, and merge a run of same-side fragments into one.
///
/// Purely so the event stream stays readable: three `Reasoning("")` events per chunk would be
/// three wakeups of the renderer for nothing.
fn push_piece(out: &mut Vec<Piece>, piece: Piece) {
    let empty = match &piece {
        Piece::Visible(s) | Piece::Reasoning(s) => s.is_empty(),
    };
    if empty {
        return;
    }
    match (out.last_mut(), &piece) {
        (Some(Piece::Visible(prev)), Piece::Visible(next)) => prev.push_str(next),
        (Some(Piece::Reasoning(prev)), Piece::Reasoning(next)) => prev.push_str(next),
        _ => out.push(piece),
    }
}

/// How many trailing bytes could still turn out to be the start of a marker.
///
/// Only a real *proper prefix* of one of the two markers counts, so ordinary text is never held:
/// `"...answer"` keeps nothing, `"...answer<"` keeps one byte, `"...</thin"` keeps six.
///
/// Compares **bytes**, never `&str` slices. Both markers are ASCII, so a tail that matches one is
/// ASCII too — but a tail that does not match may begin inside a multi-byte character, and taking
/// `&pending[len - keep..]` to find that out panics. (It did: `résumé` fed to the splitter, before
/// the slicing was moved to bytes.)
fn hold_back(pending: &str) -> usize {
    let bytes = pending.as_bytes();
    let max = MARKER_HOLD.min(bytes.len());
    for keep in (1..=max).rev() {
        let tail = &bytes[bytes.len() - keep..];
        if THINK_OPEN.as_bytes().starts_with(tail) || THINK_CLOSE.as_bytes().starts_with(tail) {
            return keep;
        }
    }
    0
}

/// The largest index `<= len - keep` that is a char boundary.
///
/// Slicing a `String` at a byte index that splits a codepoint panics, and `pending` is built from
/// arbitrary model output. Holding one extra byte for one extra chunk is free; panicking in a
/// token loop is not.
fn split_at_char_boundary(text: &str, keep: usize) -> usize {
    let mut cut = text.len().saturating_sub(keep);
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

// =================================================================================================
// Cancellation
// =================================================================================================

/// A one-way "stop now" flag, cloneable and awaitable.
///
/// A `watch` channel rather than an `AtomicBool` because the reader has to *wait* on it inside a
/// `select!` — polling a bool would mean the stop button only takes effect on the next token,
/// which at 2 tok/s is up to half a second of a UI that ignored a click, and forever if the model
/// has stopped producing entirely.
#[derive(Debug, Clone)]
pub struct CancelToken {
    tx: Arc<watch::Sender<bool>>,
}

/// The receiving half.
#[derive(Debug, Clone)]
pub struct CancelWatch {
    rx: watch::Receiver<bool>,
}

impl CancelToken {
    pub fn new() -> (CancelToken, CancelWatch) {
        let (tx, rx) = watch::channel(false);
        (CancelToken { tx: Arc::new(tx) }, CancelWatch { rx })
    }

    pub fn cancel(&self) {
        let _ = self.tx.send(true);
    }

    pub fn is_cancelled(&self) -> bool {
        *self.tx.borrow()
    }
}

impl CancelWatch {
    /// Resolves once cancelled, and never otherwise.
    pub async fn cancelled(&mut self) {
        loop {
            if *self.rx.borrow_and_update() {
                return;
            }
            if self.rx.changed().await.is_err() {
                // Every sender is gone, so cancellation can no longer happen. Park forever rather
                // than returning: returning would look exactly like a cancel to the `select!` and
                // would abort a healthy stream the moment the manager was dropped.
                std::future::pending::<()>().await;
            }
        }
    }
}

// =================================================================================================
// The client
// =================================================================================================

/// One message in a chat request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// What to ask for. Deliberately small: this bridge relays a conversation, it does not have
/// opinions about sampling. Anything not set here is left out of the body entirely so the server's
/// own defaults apply rather than ours.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    /// The model id to send. Comes from `serve --json`'s `model_id`; empty is allowed because
    /// llama-server serves exactly one model and ignores the field.
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

impl ChatRequest {
    fn to_body(&self) -> Value {
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": self.messages.iter()
                .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
                .collect::<Vec<_>>(),
            "stream": true,
        });
        let map = body.as_object_mut().expect("just built an object");
        if let Some(t) = self.temperature {
            map.insert("temperature".into(), serde_json::json!(t));
        }
        if let Some(n) = self.max_tokens {
            map.insert("max_tokens".into(), serde_json::json!(n));
        }
        body
    }
}

/// Where to send it, and what to send with it.
///
/// `api_key` is a plain `String` with no `Debug` that prints it and no `Serialize` at all — see the
/// manual `Debug` below. It is read from `fleet key new --json`, which is the only ForgeLoop
/// command that will ever print a key, and it stops here.
#[derive(Clone)]
pub struct ChatEndpoint {
    /// The OpenAI-compatible base, ending in `/v1` — `serve --json`'s `openai_base_url`.
    pub openai_base_url: String,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for ChatEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatEndpoint")
            .field("openai_base_url", &self.openai_base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl ChatEndpoint {
    fn completions_url(&self) -> String {
        format!(
            "{}/chat/completions",
            self.openai_base_url.trim_end_matches('/')
        )
    }
}

/// No byte from the server for this long means the connection is dead.
///
/// A *read* timeout and not a request timeout, and the difference is the whole point: a request
/// timeout would cut off a model that is answering correctly and slowly, which on this machine is
/// the normal case. What is not normal is silence — llama.cpp emits a token every ~500 ms at
/// 2 tok/s, so two minutes without one means the process is gone or wedged, not thinking.
const READ_TIMEOUT: Duration = Duration::from_secs(120);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Builds the one HTTP client this app uses.
///
/// No TLS backend is compiled in at all (see `Cargo.toml`), so this client can only speak
/// plaintext HTTP to the loopback gateway. That is intentional.
pub fn http_client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        // The gateway sends `Accept-Encoding: identity` upstream for the same reason we want no
        // compression on the way back: a compressor is a buffer wearing a disguise, and a buffered
        // token stream is not a token stream.
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .build()
}

/// How a stream ended: the same two arms as the terminal event it emitted.
///
/// A dedicated enum rather than a `DoneReason` plus an optional error, because those two fields
/// admit states that cannot happen — "cancelled *and* failed", "neither" — and one of them bit
/// during development. `StreamOutcome.reason` used to be a bare [`DoneReason`], and a failed
/// stream reported `EndOfStream`, which is indistinguishable from a server that simply closed
/// without `[DONE]`. A live test asserting on it therefore reported "no `[DONE]`" for what was
/// actually an authentication failure, and sent the search in the wrong direction entirely. Making
/// the ambiguity unrepresentable is cheaper than remembering it.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEnd {
    /// The stream finished. See [`DoneReason`] for how completely.
    Done(DoneReason),
    /// It did not. The same payload that went out as [`UiEvent::Error`].
    Failed(ErrorPayload),
}

impl StreamEnd {
    /// The finished reason, or `None` when it failed.
    pub fn done(&self) -> Option<DoneReason> {
        match self {
            StreamEnd::Done(reason) => Some(*reason),
            StreamEnd::Failed(_) => None,
        }
    }

    /// The failure, or `None` when it finished.
    pub fn failure(&self) -> Option<&ErrorPayload> {
        match self {
            StreamEnd::Done(_) => None,
            StreamEnd::Failed(error) => Some(error),
        }
    }
}

/// What a finished stream produced. Returned to the spawner; the UI learns the same things from
/// the [`UiEvent::Done`] / [`UiEvent::Error`] events.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamOutcome {
    pub end: StreamEnd,
    pub finish_reason: String,
    /// Whatever visible text arrived before the end, failure included. Text that reached the user
    /// is kept: an answer that was half delivered was still half delivered.
    pub visible: String,
    pub reasoning: String,
}

/// Relay one chat completion, emitting events as tokens arrive.
///
/// Terminal-event contract, and the UI may rely on it: **every stream ends with exactly one
/// terminal event** — a [`UiEvent::Done`] (including for a cancel, which is not a fault) or a
/// [`UiEvent::Error`], never both and never neither.
pub async fn stream_chat(
    http: &reqwest::Client,
    endpoint: &ChatEndpoint,
    request: &ChatRequest,
    stream_id: &str,
    emitter: &Emitter,
    mut cancel: CancelWatch,
) -> StreamOutcome {
    let mut builder = http
        .post(endpoint.completions_url())
        .json(&request.to_body());
    if let Some(key) = endpoint.api_key.as_ref() {
        // `Authorization: Bearer` — one of the two spellings `_presented_key` accepts in
        // `forgeloop/fleet/gateway/server.py`. The Anthropic shape's `x-api-key` is the other; this
        // path is the OpenAI one.
        builder = builder.bearer_auth(key);
    }

    let response = tokio::select! {
        biased;
        _ = cancel.cancelled() => return finish_cancelled(stream_id, emitter, String::new(), String::new()),
        result = builder.send() => result,
    };

    let response = match response {
        Ok(response) => response,
        Err(err) => {
            return fail(
                stream_id,
                emitter,
                ErrorPayload::new(
                    ErrorCode::Transport,
                    format!(
                        "could not reach the model endpoint at {}",
                        endpoint.completions_url()
                    ),
                )
                .with_detail(vec![redact(&err.to_string(), endpoint)]),
                String::new(),
                String::new(),
            )
        }
    };

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return fail(
            stream_id,
            emitter,
            ErrorPayload::new(
                ErrorCode::HttpStatus,
                gateway_message(&body).unwrap_or_else(|| {
                    format!("the model endpoint answered HTTP {}", status.as_u16())
                }),
            )
            .with_detail(vec![format!("HTTP {}", status.as_u16())]),
            String::new(),
            String::new(),
        );
    }

    let mut parser = SseParser::new();
    let mut splitter = ThinkSplitter::new();
    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut finish_reason = String::new();
    let mut body = response.bytes_stream();

    loop {
        let next = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                // Dropping `body` here closes the connection, which is what actually tells the
                // gateway (and through it llama-server) to stop generating. Without the drop the
                // model would keep burning the GPU on an answer nobody is reading.
                drop(body);
                return finish_cancelled(stream_id, emitter, visible, reasoning);
            }
            item = body.next() => item,
        };

        let frames = match next {
            Some(Ok(bytes)) => parser.push(&bytes),
            Some(Err(err)) => {
                // The server died, or the socket did, part-way through an answer. Whatever text
                // arrived is real and stays on screen; this reports why it stopped.
                return fail(
                    stream_id,
                    emitter,
                    ErrorPayload::new(
                        ErrorCode::Transport,
                        "the model server stopped responding part-way through the answer",
                    )
                    .with_detail(vec![redact(&err.to_string(), endpoint)]),
                    visible,
                    reasoning,
                );
            }
            None => {
                let tail = parser.finish();
                emit_frames(
                    &tail,
                    stream_id,
                    emitter,
                    &mut splitter,
                    &mut visible,
                    &mut reasoning,
                    &mut finish_reason,
                );
                break;
            }
        };

        emit_frames(
            &frames,
            stream_id,
            emitter,
            &mut splitter,
            &mut visible,
            &mut reasoning,
            &mut finish_reason,
        );
        if parser.saw_done() {
            break;
        }
    }

    flush_splitter(
        &mut splitter,
        stream_id,
        emitter,
        &mut visible,
        &mut reasoning,
    );

    // `[DONE]` is the only unambiguously complete ending. A body that simply stops is reported as
    // what it is — `EndOfStream` — rather than dressed up as a clean finish. The text is kept
    // either way; the difference is a fact the UI is allowed to show.
    let reason = if parser.saw_done() {
        DoneReason::Done
    } else {
        DoneReason::EndOfStream
    };
    emitter.emit(|seq| UiEvent::Done {
        seq,
        stream: stream_id.to_string(),
        reason,
        finish_reason: finish_reason.clone(),
        visible_chars: visible.chars().count(),
        reasoning_chars: reasoning.chars().count(),
    });
    StreamOutcome {
        end: StreamEnd::Done(reason),
        finish_reason,
        visible,
        reasoning,
    }
}

fn emit_frames(
    frames: &[SseFrame],
    stream_id: &str,
    emitter: &Emitter,
    splitter: &mut ThinkSplitter,
    visible: &mut String,
    reasoning: &mut String,
    finish_reason: &mut String,
) {
    for frame in frames {
        let SseFrame::Chunk(chunk) = frame else {
            continue;
        };
        if let Some(reason) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
        {
            if !reason.is_empty() {
                *finish_reason = reason.to_string();
            }
        }
        let (content, thought) = raw_parts(chunk);
        // The dedicated field is unambiguous and needs no marker parsing — this is the Qwen3 path
        // and it streams straight through.
        if !thought.is_empty() {
            reasoning.push_str(&thought);
            emitter.emit(|seq| UiEvent::Reasoning {
                seq,
                stream: stream_id.to_string(),
                text: thought.clone(),
            });
        }
        if content.is_empty() {
            // The very first delta of an OpenAI-shaped stream carries only `role` and no text at
            // all. It is not an error and it is not an empty answer; it is a header. Emitting a
            // zero-length token event for it would make the UI think generation had begun.
            continue;
        }
        for piece in splitter.push(&content) {
            emit_piece(piece, stream_id, emitter, visible, reasoning);
        }
    }
}

fn flush_splitter(
    splitter: &mut ThinkSplitter,
    stream_id: &str,
    emitter: &Emitter,
    visible: &mut String,
    reasoning: &mut String,
) {
    for piece in splitter.finish() {
        emit_piece(piece, stream_id, emitter, visible, reasoning);
    }
}

fn emit_piece(
    piece: Piece,
    stream_id: &str,
    emitter: &Emitter,
    visible: &mut String,
    reasoning: &mut String,
) {
    match piece {
        Piece::Visible(text) => {
            visible.push_str(&text);
            emitter.emit(|seq| UiEvent::Token {
                seq,
                stream: stream_id.to_string(),
                text,
            });
        }
        Piece::Reasoning(text) => {
            reasoning.push_str(&text);
            emitter.emit(|seq| UiEvent::Reasoning {
                seq,
                stream: stream_id.to_string(),
                text,
            });
        }
    }
}

fn finish_cancelled(
    stream_id: &str,
    emitter: &Emitter,
    visible: String,
    reasoning: String,
) -> StreamOutcome {
    // No splitter flush: whatever is still held back is at most a few bytes of a possible marker,
    // and showing a stray `</thi` because the user pressed stop would be worse than dropping it.
    emitter.emit(|seq| UiEvent::Done {
        seq,
        stream: stream_id.to_string(),
        reason: DoneReason::Cancelled,
        finish_reason: String::new(),
        visible_chars: visible.chars().count(),
        reasoning_chars: reasoning.chars().count(),
    });
    StreamOutcome {
        end: StreamEnd::Done(DoneReason::Cancelled),
        finish_reason: String::new(),
        visible,
        reasoning,
    }
}

/// Report a failure and end the stream.
///
/// `visible` and `reasoning` are whatever had already arrived. A server that dies half-way
/// through an answer has still delivered half an answer, and throwing that away here would make
/// the returned value disagree with what the user is looking at.
fn fail(
    stream_id: &str,
    emitter: &Emitter,
    error: ErrorPayload,
    visible: String,
    reasoning: String,
) -> StreamOutcome {
    emitter.emit(|seq| UiEvent::Error {
        seq,
        run: None,
        stream: Some(stream_id.to_string()),
        error: error.clone(),
    });
    StreamOutcome {
        end: StreamEnd::Failed(error),
        finish_reason: String::new(),
        visible,
        reasoning,
    }
}

/// Pull `error.message` out of a gateway error body.
///
/// The gateway answers failures as `{"error": {"message", "type", "param", "code"}}` — see
/// `forgeloop/fleet/gateway/server.py`, which builds that envelope precisely so a client shows a
/// sentence instead of a stack trace. Reading the sentence back out is the other half of that.
fn gateway_message(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    let message = value.get("error")?.get("message")?.as_str()?;
    (!message.is_empty()).then(|| message.to_string())
}

/// Strip anything key-shaped out of a transport error before it becomes an event payload.
///
/// reqwest error strings contain the URL, and while ForgeLoop never puts a key in a query string
/// the value here is a formatted error from a library, not a string this file built. Redacting on
/// the way out costs nothing and means a screenshot of an error dialog is safe to paste.
fn redact(text: &str, endpoint: &ChatEndpoint) -> String {
    match endpoint.api_key.as_deref() {
        Some(key) if !key.is_empty() => text.replace(key, "<redacted>"),
        _ => text.to_string(),
    }
}

// =================================================================================================
// The manager — what the window actually talks to
// =================================================================================================

/// Owns the in-flight streams so `cancel` has something to cancel.
///
/// One manager per app. It holds the endpoint (and therefore the key), which is the reason the
/// frontend's `send` command takes messages and gets back a stream id: at no point does JS learn
/// where the model is or what authenticates against it.
pub struct ChatManager {
    http: reqwest::Client,
    emitter: Arc<Emitter>,
    endpoint: Mutex<Option<ChatEndpoint>>,
    inflight: Arc<Mutex<HashMap<String, CancelToken>>>,
    next_id: AtomicU64,
}

/// What [`ChatManager::send`] hands back.
#[derive(Debug)]
pub struct StreamHandle {
    pub id: String,
    /// The relay task. The window drops this; the tests await it, which is how "cancel leaves no
    /// task running" becomes an assertion rather than a hope.
    pub join: JoinHandle<StreamOutcome>,
}

impl ChatManager {
    pub fn new(emitter: Arc<Emitter>) -> Result<Self, reqwest::Error> {
        Ok(Self {
            http: http_client()?,
            emitter,
            endpoint: Mutex::new(None),
            inflight: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
        })
    }

    /// Point chat at a running endpoint. Called by the supervisor when a session becomes ready,
    /// and with `None` when it stops — so a send after the model is gone fails with
    /// [`ErrorCode::NotRunning`] instead of hanging on a dead port.
    pub fn set_endpoint(&self, endpoint: Option<ChatEndpoint>) {
        *self.endpoint.lock().expect("chat endpoint lock poisoned") = endpoint;
    }

    pub fn endpoint(&self) -> Option<ChatEndpoint> {
        self.endpoint
            .lock()
            .expect("chat endpoint lock poisoned")
            .clone()
    }

    /// Start a stream. Returns immediately; tokens arrive as events.
    ///
    /// **Must be called from inside a Tokio runtime**, and says so with an error rather than a
    /// panic when it is not. That distinction is the whole of a shipped bug: this used to call
    /// `tokio::spawn` unconditionally, and `chat::tauri_glue::send_chat` was a *synchronous*
    /// `#[tauri::command]`. Tauri runs a synchronous command on the webview's main thread, which
    /// has no reactor, so the first message a user ever sent hit
    ///
    /// ```text
    /// thread 'main' panicked at src\chat.rs:1080:
    ///   there is no reactor running, must be called from the context of a Tokio 1.x runtime
    /// ```
    ///
    /// — and because that panic unwinds through the platform's event loop, which is `extern "C"`,
    /// it became `panic in a function that cannot unwind` and **aborted the process**
    /// (`STATUS_STACK_BUFFER_OVERRUN`). The window vanished, and the job object took the running
    /// model server down with it. Every Rust test called this from inside `#[tokio::test]`, so
    /// nothing in the suite could see it; it took driving the real window to find.
    ///
    /// The command is `async` now, which puts it on Tauri's own runtime and is the actual fix.
    /// This branch is the second half: a `send` that cannot spawn returns a red notice the user
    /// can read, and a future refactor back to a synchronous command costs a failed message rather
    /// than the application. `Handle::try_current` is exactly the question `tokio::spawn` asks
    /// before panicking, asked where the answer can be handled.
    pub fn send(&self, request: ChatRequest) -> Result<StreamHandle, ErrorPayload> {
        let endpoint = self.endpoint().ok_or_else(|| {
            ErrorPayload::new(
                ErrorCode::NotRunning,
                "no model is running, so there is nowhere to send this",
            )
        })?;
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            ErrorPayload::new(
                ErrorCode::Internal,
                "ForgeLoop could not start this message on its background runtime",
            )
            .with_detail(vec![
                error.to_string(),
                "ChatManager::send needs a Tokio runtime; `send_chat` must stay an async command."
                    .to_string(),
            ])
        })?;

        let id = format!("s{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let (token, watch) = CancelToken::new();
        self.inflight
            .lock()
            .expect("inflight lock poisoned")
            .insert(id.clone(), token);

        let http = self.http.clone();
        let emitter = self.emitter.clone();
        let inflight = self.inflight.clone();
        let stream_id = id.clone();
        let join = runtime.spawn(async move {
            let outcome =
                stream_chat(&http, &endpoint, &request, &stream_id, &emitter, watch).await;
            // Deregister in the task, not at the call site, so a stream that ends on its own is
            // forgotten just as reliably as one that is cancelled. A registry that only shrinks on
            // cancel is a registry that leaks one entry per message.
            inflight
                .lock()
                .expect("inflight lock poisoned")
                .remove(&stream_id);
            outcome
        });
        Ok(StreamHandle { id, join })
    }

    /// Ask one stream to stop. `false` when there was no such stream — already finished, or never
    /// started. Not an error: a stop button pressed as the last token lands is a race the user
    /// should never see a dialog about.
    pub fn cancel(&self, id: &str) -> bool {
        let token = self
            .inflight
            .lock()
            .expect("inflight lock poisoned")
            .get(id)
            .cloned();
        match token {
            Some(token) => {
                token.cancel();
                true
            }
            None => false,
        }
    }

    /// Cancel everything. Used when the model is stopped and when the window closes.
    pub fn cancel_all(&self) {
        let tokens: Vec<CancelToken> = self
            .inflight
            .lock()
            .expect("inflight lock poisoned")
            .values()
            .cloned()
            .collect();
        for token in tokens {
            token.cancel();
        }
    }

    /// How many streams are registered. The test for "cancel leaves no task running" reads this.
    pub fn inflight(&self) -> usize {
        self.inflight.lock().expect("inflight lock poisoned").len()
    }
}

// =================================================================================================
// Tauri glue
// =================================================================================================

/// The `#[tauri::command]` surface. Thin by design — every one of these is a forward to the
/// manager above, so the logic stays testable without a webview.
#[cfg(feature = "tauri-app")]
pub mod tauri_glue {
    use super::{ChatManager, ChatRequest};
    use crate::events::ErrorPayload;
    use tauri::State;

    /// Send a message. Returns the stream id; the answer arrives as events on
    /// [`crate::events::EVENT_CHANNEL`].
    ///
    /// **`async` is load-bearing and must stay.** Tauri runs a synchronous command on the
    /// webview's main thread and an asynchronous one on its own Tokio runtime;
    /// [`ChatManager::send`] spawns the relay task, and a spawn on the main thread panics through
    /// the platform event loop's `extern "C"` frame, which aborts the process rather than
    /// unwinding. This was synchronous, and the first chat message anyone sent killed the
    /// application. See [`ChatManager::send`] for the panic text and
    /// `chat::tests::sending_without_a_runtime_is_an_error_not_an_abort` for the regression test.
    ///
    /// It does no `await`ing of its own, and that is fine: what the signature buys is *where the
    /// body runs*, not concurrency inside it. `send` returns as soon as the task is spawned.
    #[tauri::command]
    pub async fn send_chat(
        manager: State<'_, std::sync::Arc<ChatManager>>,
        request: ChatRequest,
    ) -> Result<String, ErrorPayload> {
        manager.send(request).map(|handle| handle.id)
    }

    /// Stop an in-flight stream.
    #[tauri::command]
    pub fn cancel_chat(manager: State<'_, std::sync::Arc<ChatManager>>, stream_id: String) -> bool {
        manager.cancel(&stream_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{RecordingSink, UiEvent};
    use std::time::Instant;

    fn chunk(json: &str) -> SseFrame {
        SseFrame::Chunk(serde_json::from_str(json).expect("test json"))
    }

    // ---------------------------------------------------------------------------------------
    // SSE framing
    // ---------------------------------------------------------------------------------------

    #[test]
    fn parses_ordinary_data_lines() {
        let mut parser = SseParser::new();
        let frames = parser.push(b"data: {\"a\":1}\n\ndata: {\"a\":2}\n\n");
        assert_eq!(frames, vec![chunk(r#"{"a":1}"#), chunk(r#"{"a":2}"#)]);
    }

    #[test]
    fn a_data_line_split_across_reads_is_reassembled() {
        // The case that motivates a byte buffer at all: reqwest hands over TCP segments, not lines.
        let mut parser = SseParser::new();
        assert!(parser
            .push(b"data: {\"choices\":[{\"delta\":{\"cont")
            .is_empty());
        assert!(parser.push(b"ent\":\"hel").is_empty());
        let frames = parser.push(b"lo\"}}]}\n");
        assert_eq!(frames.len(), 1);
        let SseFrame::Chunk(value) = &frames[0] else {
            panic!("expected a chunk")
        };
        assert_eq!(raw_parts(value), ("hello".into(), String::new()));
    }

    #[test]
    fn a_multibyte_character_split_across_reads_survives() {
        // "é" is two bytes. A str-oriented parser would have replaced both halves with U+FFFD.
        let mut parser = SseParser::new();
        let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"café\"}}]}\n";
        let bytes = payload.as_bytes();
        let split = payload.find('é').expect("has the char") + 1;
        assert!(parser.push(&bytes[..split]).is_empty());
        let frames = parser.push(&bytes[split..]);
        let SseFrame::Chunk(value) = &frames[0] else {
            panic!("expected a chunk")
        };
        assert_eq!(raw_parts(value).0, "café");
    }

    #[test]
    fn done_ends_the_stream_and_nothing_after_it_is_read() {
        let mut parser = SseParser::new();
        let frames = parser.push(b"data: {\"a\":1}\ndata: [DONE]\ndata: {\"a\":2}\n");
        assert_eq!(frames, vec![chunk(r#"{"a":1}"#), SseFrame::Done]);
        assert!(parser.saw_done());
        assert!(parser.push(b"data: {\"a\":3}\n").is_empty());
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn crlf_comments_and_blank_lines_are_ignored() {
        let mut parser = SseParser::new();
        let frames = parser.push(b": keep-alive\r\n\r\nevent: message\r\ndata: {\"a\":1}\r\n\r\n");
        assert_eq!(frames, vec![chunk(r#"{"a":1}"#)]);
    }

    #[test]
    fn a_malformed_chunk_is_skipped_not_fatal() {
        // bench.py's rule verbatim: a truncated final chunk ends the answer, it does not replace
        // it with a parse error.
        let mut parser = SseParser::new();
        let frames = parser.push(b"data: {\"a\":1}\ndata: {not json\ndata: {\"a\":2}\n");
        assert_eq!(frames, vec![chunk(r#"{"a":1}"#), chunk(r#"{"a":2}"#)]);
    }

    #[test]
    fn data_without_a_space_and_with_leading_whitespace_still_parses() {
        let mut parser = SseParser::new();
        let frames = parser.push(b"  data:{\"a\":1}\n");
        assert_eq!(frames, vec![chunk(r#"{"a":1}"#)]);
    }

    #[test]
    fn a_trailing_line_without_a_newline_is_flushed_on_finish() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: {\"a\":1}").is_empty());
        assert_eq!(parser.finish(), vec![chunk(r#"{"a":1}"#)]);
    }

    #[test]
    fn a_non_object_data_line_is_not_a_chunk() {
        let mut parser = SseParser::new();
        assert!(parser.push(b"data: [1,2,3]\ndata: 7\n").is_empty());
    }

    // ---------------------------------------------------------------------------------------
    // raw_parts — the bench.py mirror
    // ---------------------------------------------------------------------------------------

    #[test]
    fn an_empty_first_delta_carrying_only_role_yields_nothing() {
        let value: Value =
            serde_json::from_str(r#"{"choices":[{"delta":{"role":"assistant"},"index":0}]}"#)
                .expect("test json");
        assert_eq!(raw_parts(&value), (String::new(), String::new()));
    }

    #[test]
    fn content_and_reasoning_are_split_by_field() {
        let value: Value = serde_json::from_str(
            r#"{"choices":[{"delta":{"content":"","reasoning_content":"let me think"}}]}"#,
        )
        .expect("test json");
        assert_eq!(raw_parts(&value), (String::new(), "let me think".into()));
    }

    #[test]
    fn the_first_non_empty_reasoning_field_wins() {
        // A server that sends both spellings must not have its thought counted twice.
        let value: Value = serde_json::from_str(
            r#"{"choices":[{"delta":{"reasoning_content":"a","reasoning":"b"}}]}"#,
        )
        .expect("test json");
        assert_eq!(raw_parts(&value).1, "a");
    }

    #[test]
    fn the_reasoning_alias_is_read_when_the_primary_field_is_absent() {
        let value: Value =
            serde_json::from_str(r#"{"choices":[{"delta":{"reasoning":"b"}}]}"#).expect("json");
        assert_eq!(raw_parts(&value).1, "b");
    }

    #[test]
    fn a_null_content_is_not_a_token() {
        // What llama.cpp b10588 actually sends as its first delta — captured off the wire from a
        // running gateway, not imagined. `content` is JSON `null`, not `""`, and a parser that
        // treated null as an empty string would be right by luck; one that unwrapped it would
        // panic on the very first chunk of every stream.
        let value: Value = serde_json::from_str(
            r#"{"choices":[{"finish_reason":null,"index":0,
                "delta":{"role":"assistant","content":null}}]}"#,
        )
        .expect("test json");
        assert_eq!(raw_parts(&value), (String::new(), String::new()));
    }

    #[test]
    fn message_is_preferred_over_delta_and_only_one_is_read() {
        let value: Value = serde_json::from_str(
            r#"{"choices":[{"message":{"content":"final"},"delta":{"content":"partial"}}]}"#,
        )
        .expect("test json");
        assert_eq!(raw_parts(&value).0, "final");
    }

    #[test]
    fn the_legacy_completions_shape_falls_back_to_text() {
        let value: Value =
            serde_json::from_str(r#"{"choices":[{"text":"legacy"}]}"#).expect("test json");
        assert_eq!(raw_parts(&value).0, "legacy");
    }

    #[test]
    fn an_unexpected_shape_is_empty_rather_than_an_error() {
        for raw in [
            r#"{}"#,
            r#"{"choices":[]}"#,
            r#"{"choices":"nope"}"#,
            r#"{"choices":[7]}"#,
        ] {
            let value: Value = serde_json::from_str(raw).expect("test json");
            assert_eq!(
                raw_parts(&value),
                (String::new(), String::new()),
                "for {raw}"
            );
        }
    }

    // ---------------------------------------------------------------------------------------
    // split_think — the batch definition
    // ---------------------------------------------------------------------------------------

    #[test]
    fn split_think_handles_the_three_real_shapes() {
        assert_eq!(
            split_think("<think>why</think>42"),
            ("42".into(), "why".into())
        );
        // The chat template pre-filled the opener, so only the closer is emitted.
        assert_eq!(split_think("why</think>42"), ("42".into(), "why".into()));
        // The budget ran out mid-thought.
        assert_eq!(split_think("<think>why"), (String::new(), "why".into()));
        // No markers at all: a no-op for every non-reasoning model.
        assert_eq!(
            split_think("just an answer"),
            ("just an answer".into(), String::new())
        );
        assert_eq!(split_think(""), (String::new(), String::new()));
    }

    #[test]
    fn split_think_concatenates_multiple_spans_in_order() {
        assert_eq!(
            split_think("a<think>one</think>b<think>two</think>c"),
            ("abc".into(), "onetwo".into())
        );
    }

    // ---------------------------------------------------------------------------------------
    // ThinkSplitter — the incremental version, checked against the batch one
    // ---------------------------------------------------------------------------------------

    fn run_splitter(chunks: &[&str]) -> (String, String) {
        let mut splitter = ThinkSplitter::new();
        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut take = |pieces: Vec<Piece>| {
            for piece in pieces {
                match piece {
                    Piece::Visible(s) => visible.push_str(&s),
                    Piece::Reasoning(s) => reasoning.push_str(&s),
                }
            }
        };
        for chunk in chunks {
            take(splitter.push(chunk));
        }
        take(splitter.finish());
        (visible, reasoning)
    }

    /// Every way of cutting `text` into `n` pieces, at char boundaries.
    fn every_chunking(text: &str) -> Vec<Vec<&str>> {
        let bounds: Vec<usize> = (0..=text.len())
            .filter(|&i| text.is_char_boundary(i))
            .collect();
        let mut out = vec![vec![text]];
        // Every single split point.
        for &i in &bounds {
            out.push(vec![&text[..i], &text[i..]]);
        }
        // Every pair of split points.
        for &i in &bounds {
            for &j in &bounds {
                if j >= i {
                    out.push(vec![&text[..i], &text[i..j], &text[j..]]);
                }
            }
        }
        // And one byte at a time, the worst case a slow model actually produces.
        let mut singles = Vec::new();
        for pair in bounds.windows(2) {
            singles.push(&text[pair[0]..pair[1]]);
        }
        out.push(singles);
        out
    }

    #[test]
    fn incremental_matches_batch_for_every_chunking() {
        // Every input here has its markers (if any) inside the first MARKER_HOLD bytes or after an
        // opener, which is the region where the incremental splitter is exactly equivalent. The
        // one shape that is not is pinned by its own test below.
        let inputs = [
            "just an answer",
            "<think>why</think>42",
            "<think>why",
            "a<think>one</think>b<think>two</think>c",
            "</think>42",
            "no markers but a < and a </ in it",
            "café<think>naïve</think>résumé",
            "<think></think>",
            "<think>a</think><think>b</think>",
        ];
        for input in inputs {
            let expected = split_think(input);
            for chunks in every_chunking(input) {
                assert_eq!(
                    run_splitter(&chunks),
                    expected,
                    "input {input:?} chunked as {chunks:?}"
                );
            }
        }
    }

    #[test]
    fn a_marker_split_across_a_chunk_boundary_is_still_found() {
        assert_eq!(
            run_splitter(&["<thi", "nk>why</thi", "nk>42"]),
            ("42".into(), "why".into())
        );
    }

    #[test]
    fn ordinary_text_is_never_held_back() {
        // The hold-back must only trigger on a real prefix of a marker, or a 2 tok/s model would
        // look like a 1 tok/s model.
        let mut splitter = ThinkSplitter::new();
        assert_eq!(splitter.push("hello"), vec![Piece::Visible("hello".into())]);
        assert_eq!(
            splitter.push(" world"),
            vec![Piece::Visible(" world".into())]
        );
        // A lone `<` could start `<think>`, so it waits — for exactly one more chunk.
        assert_eq!(splitter.push("<"), vec![]);
        assert_eq!(
            splitter.push("3 is small"),
            vec![Piece::Visible("<3 is small".into())]
        );
    }

    #[test]
    fn the_documented_divergence_is_text_already_streamed_and_nothing_else() {
        // The pre-filled-opener shape: a bare closer, with the thought before it. bench.py sees
        // the whole string at once and calls the prologue reasoning.
        let input = "a thought much longer than the hold window</think>the answer";
        let expected = (
            "the answer".to_string(),
            "a thought much longer than the hold window".to_string(),
        );
        assert_eq!(split_think(input), expected);

        // Delivered in one chunk — or in any chunking where the closer arrives before the
        // prologue has been committed — the incremental splitter agrees exactly.
        assert_eq!(run_splitter(&[input]), expected);
        assert_eq!(
            run_splitter(&[
                "a thought much longer than the hold window</think>",
                "the answer"
            ]),
            expected
        );

        // Delivered a byte at a time, the prologue is on screen before the closer exists, and no
        // splitter can un-show it. What it still gets right: the marker is consumed rather than
        // shown as literal text, and everything after it is correctly the answer.
        let byte_at_a_time: Vec<&str> = input
            .char_indices()
            .map(|(i, c)| &input[i..i + c.len_utf8()])
            .collect();
        let (visible, reasoning) = run_splitter(&byte_at_a_time);
        assert_eq!(
            visible,
            "a thought much longer than the hold windowthe answer"
        );
        assert_eq!(
            reasoning, "",
            "nothing was left to reclassify by the time the closer arrived"
        );
        assert!(
            !visible.contains(THINK_CLOSE),
            "the marker is never shown as text"
        );

        // An empty prologue — the response opens with the closer, which is what a template that
        // pre-fills `<think>\n` and a model that thinks for zero tokens produce — is exact under
        // any chunking, because there is nothing to have shown early.
        let empty_prologue = "</think>the answer";
        let per_char: Vec<&str> = empty_prologue
            .char_indices()
            .map(|(i, c)| &empty_prologue[i..i + c.len_utf8()])
            .collect();
        assert_eq!(run_splitter(&per_char), split_think(empty_prologue));
    }

    // ---------------------------------------------------------------------------------------
    // Frame -> event, end to end but without a socket
    // ---------------------------------------------------------------------------------------

    fn drive(lines: &str) -> (Arc<RecordingSink>, bool) {
        let sink = RecordingSink::new();
        let emitter = Emitter::new(sink.clone());
        let mut parser = SseParser::new();
        let mut splitter = ThinkSplitter::new();
        let (mut visible, mut reasoning, mut finish) =
            (String::new(), String::new(), String::new());
        let frames = parser.push(lines.as_bytes());
        emit_frames(
            &frames,
            "s1",
            &emitter,
            &mut splitter,
            &mut visible,
            &mut reasoning,
            &mut finish,
        );
        let tail = parser.finish();
        emit_frames(
            &tail,
            "s1",
            &emitter,
            &mut splitter,
            &mut visible,
            &mut reasoning,
            &mut finish,
        );
        flush_splitter(&mut splitter, "s1", &emitter, &mut visible, &mut reasoning);
        (sink, parser.saw_done())
    }

    #[test]
    fn a_reasoning_model_emits_thought_then_answer_as_different_kinds() {
        let (sink, done) = drive(concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning_content\":\"17+25\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"\",\"reasoning_content\":\" is 42\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n",
            "data: [DONE]\n",
        ));
        assert!(done);
        assert_eq!(sink.reasoning("s1"), "17+25 is 42");
        assert_eq!(sink.visible("s1"), "42");
        // The role-only header produced no event at all.
        assert_eq!(sink.kinds(), vec!["reasoning", "reasoning", "token"]);
    }

    #[test]
    fn an_in_band_think_span_is_classified_as_reasoning() {
        let (sink, _) = drive(concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>why</think>\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"42\"}}]}\n",
            "data: [DONE]\n",
        ));
        assert_eq!(sink.reasoning("s1"), "why");
        assert_eq!(sink.visible("s1"), "42");
    }

    #[test]
    fn a_stream_that_ends_without_done_still_yields_its_text() {
        let (sink, done) = drive(concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"half an ans\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"wer\"}}]}\n",
        ));
        assert!(
            !done,
            "no [DONE] was sent, and that must be visible to the caller"
        );
        assert_eq!(sink.visible("s1"), "half an answer");
    }

    #[test]
    fn no_event_is_emitted_for_an_empty_content_delta() {
        let (sink, _) = drive("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n");
        assert!(sink.events().is_empty());
    }

    // ---------------------------------------------------------------------------------------
    // Cancellation
    // ---------------------------------------------------------------------------------------

    #[tokio::test]
    async fn a_cancel_watch_resolves_only_after_cancel() {
        let (token, mut watch) = CancelToken::new();
        assert!(!token.is_cancelled());
        let waiting = tokio::time::timeout(Duration::from_millis(50), watch.cancelled()).await;
        assert!(waiting.is_err(), "must not resolve before it is cancelled");
        token.cancel();
        assert!(token.is_cancelled());
        tokio::time::timeout(Duration::from_millis(500), watch.cancelled())
            .await
            .expect("resolves once cancelled");
    }

    #[tokio::test]
    async fn a_cancel_watch_never_resolves_when_its_sender_is_dropped() {
        // Dropping the manager must not look like a cancel to a healthy stream.
        let (token, mut watch) = CancelToken::new();
        drop(token);
        let waiting = tokio::time::timeout(Duration::from_millis(50), watch.cancelled()).await;
        assert!(waiting.is_err(), "a dropped sender is not a cancellation");
    }

    #[test]
    fn a_request_body_asks_for_streaming_and_omits_what_was_not_set() {
        let request = ChatRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            model: "fleet".into(),
            temperature: None,
            max_tokens: None,
        };
        let body = request.to_body();
        assert_eq!(body["stream"], true);
        assert_eq!(body["model"], "fleet");
        assert_eq!(body["messages"][0]["role"], "user");
        assert!(
            body.get("temperature").is_none(),
            "unset knobs stay the server's own defaults"
        );
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn the_completions_url_is_built_from_the_v1_base() {
        let endpoint = ChatEndpoint {
            openai_base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: None,
        };
        assert_eq!(
            endpoint.completions_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        let trailing = ChatEndpoint {
            openai_base_url: "http://127.0.0.1:8080/v1/".into(),
            api_key: None,
        };
        assert_eq!(
            trailing.completions_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
    }

    #[test]
    fn the_api_key_is_not_in_the_debug_output() {
        let endpoint = ChatEndpoint {
            openai_base_url: "http://127.0.0.1:8080/v1".into(),
            api_key: Some("fl-supersecret".into()),
        };
        let rendered = format!("{endpoint:?}");
        assert!(
            !rendered.contains("supersecret"),
            "a key must not reach a log: {rendered}"
        );
    }

    #[test]
    fn a_gateway_error_body_yields_its_message() {
        let body = r#"{"error":{"message":"invalid api key","type":"invalid_request_error"}}"#;
        assert_eq!(gateway_message(body).as_deref(), Some("invalid api key"));
        assert_eq!(gateway_message("not json"), None);
        assert_eq!(gateway_message(r#"{"error":{}}"#), None);
    }

    // ---------------------------------------------------------------------------------------
    // End to end, over a real socket
    //
    // A hand-rolled listener rather than a mock HTTP layer. The behaviours under test here —
    // cancelling mid-body, and a server that dies with a chunk half-written — are properties of
    // the socket, and a mock that returns a canned `Response` would assert nothing about either.
    // ---------------------------------------------------------------------------------------

    use std::future::Future;
    use std::net::SocketAddr;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    /// Bind a port, accept exactly one connection, hand the socket to `handler`.
    async fn one_shot_server<F, Fut>(handler: F) -> SocketAddr
    where
        F: FnOnce(tokio::net::TcpStream) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let addr = listener.local_addr().expect("its address");
        tokio::spawn(async move {
            if let Ok((socket, _)) = listener.accept().await {
                handler(socket).await;
            }
        });
        addr
    }

    /// Read past the request head and its body, so the client is never blocked writing.
    async fn read_request(socket: &mut tokio::net::TcpStream) {
        use tokio::io::AsyncReadExt;
        let mut seen = Vec::new();
        let mut byte = [0u8; 1];
        while socket.read_exact(&mut byte).await.is_ok() {
            seen.push(byte[0]);
            if seen.ends_with(b"\r\n\r\n") {
                break;
            }
        }
        let head = String::from_utf8_lossy(&seen).to_lowercase();
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if length > 0 {
            let mut body = vec![0u8; length];
            let _ = socket.read_exact(&mut body).await;
        }
    }

    const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                            Cache-Control: no-cache\r\nConnection: close\r\n\r\n";

    fn manager() -> (Arc<ChatManager>, Arc<RecordingSink>) {
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink.clone()));
        (Arc::new(ChatManager::new(emitter).expect("a client")), sink)
    }

    fn ask() -> ChatRequest {
        ChatRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            model: "fleet".into(),
            temperature: None,
            max_tokens: None,
        }
    }

    #[tokio::test]
    async fn a_cancel_mid_stream_stops_it_and_leaves_no_task_running() {
        // The server sends two tokens and then holds the connection open forever, which is what a
        // model generating at 2 tok/s looks like from here.
        let addr = one_shot_server(|mut socket| async move {
            read_request(&mut socket).await;
            let _ = socket.write_all(SSE_HEAD.as_bytes()).await;
            for text in ["Once", " upon"] {
                let line =
                    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n");
                let _ = socket.write_all(line.as_bytes()).await;
                let _ = socket.flush().await;
            }
            tokio::time::sleep(Duration::from_secs(60)).await;
        })
        .await;

        let (manager, sink) = manager();
        manager.set_endpoint(Some(ChatEndpoint {
            openai_base_url: format!("http://{addr}/v1"),
            api_key: Some("fl-test".into()),
        }));

        let handle = manager.send(ask()).expect("an endpoint is set");
        assert_eq!(manager.inflight(), 1, "it is registered while it runs");

        // Wait for the text to actually be arriving before cancelling, so this tests a cancel
        // *mid-stream* and not a cancel that raced the request.
        let deadline = Instant::now() + Duration::from_secs(10);
        while sink.visible(&handle.id) != "Once upon" && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            sink.visible(&handle.id),
            "Once upon",
            "tokens arrived as they were sent"
        );

        assert!(manager.cancel(&handle.id), "there was something to cancel");

        // The task must actually finish. Without a timeout this test would hang rather than fail,
        // which is the difference between an assertion and a hope.
        let outcome = tokio::time::timeout(Duration::from_secs(10), handle.join)
            .await
            .expect("the relay task ends promptly after a cancel")
            .expect("it did not panic");

        assert_eq!(outcome.end, StreamEnd::Done(DoneReason::Cancelled));
        assert_eq!(
            outcome.visible, "Once upon",
            "text already received is kept"
        );
        assert_eq!(manager.inflight(), 0, "and nothing is left registered");

        // Exactly one terminal event, and it says cancelled rather than failed.
        let terminals: Vec<UiEvent> = sink
            .events()
            .into_iter()
            .filter(|e| matches!(e, UiEvent::Done { .. } | UiEvent::Error { .. }))
            .collect();
        assert_eq!(
            terminals.len(),
            1,
            "one terminal event per stream: {terminals:?}"
        );
        assert!(matches!(
            terminals[0],
            UiEvent::Done {
                reason: DoneReason::Cancelled,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn a_server_that_dies_mid_stream_is_reported_as_a_transport_failure() {
        // Chunked framing with the terminating chunk never written: the wire equivalent of
        // llama-server being killed while it was answering.
        let addr = one_shot_server(|mut socket| async move {
            read_request(&mut socket).await;
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                        Transfer-Encoding: chunked\r\n\r\n";
            let _ = socket.write_all(head.as_bytes()).await;
            let payload = "data: {\"choices\":[{\"delta\":{\"content\":\"half an\"}}]}\n\n";
            let _ = socket
                .write_all(format!("{:x}\r\n{payload}\r\n", payload.len()).as_bytes())
                .await;
            let _ = socket.flush().await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            // Dropped without `0\r\n\r\n`, so the body is truncated rather than finished.
            drop(socket);
        })
        .await;

        let (manager, sink) = manager();
        manager.set_endpoint(Some(ChatEndpoint {
            openai_base_url: format!("http://{addr}/v1"),
            api_key: None,
        }));
        let handle = manager.send(ask()).expect("an endpoint is set");
        tokio::time::timeout(Duration::from_secs(10), handle.join)
            .await
            .expect("the relay notices the death rather than hanging")
            .expect("it did not panic");

        // The text that did arrive was shown as it arrived...
        assert_eq!(sink.visible(&handle.id), "half an");
        // ...and the failure is reported as one, with a code the UI can branch on.
        let error = sink
            .events()
            .into_iter()
            .find_map(|e| match e {
                UiEvent::Error { error, .. } => Some(error),
                _ => None,
            })
            .expect("an error event");
        assert_eq!(error.code, ErrorCode::Transport);
        assert_eq!(manager.inflight(), 0);
    }

    #[tokio::test]
    async fn an_http_error_surfaces_the_gateways_own_sentence() {
        let addr = one_shot_server(|mut socket| async move {
            read_request(&mut socket).await;
            let body = r#"{"error":{"message":"invalid api key","type":"invalid_request_error","code":"invalid_api_key"}}"#;
            let response = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.flush().await;
        })
        .await;

        let (manager, sink) = manager();
        manager.set_endpoint(Some(ChatEndpoint {
            openai_base_url: format!("http://{addr}/v1"),
            api_key: Some("fl-wrong".into()),
        }));
        let handle = manager.send(ask()).expect("an endpoint is set");
        tokio::time::timeout(Duration::from_secs(10), handle.join)
            .await
            .expect("finishes")
            .expect("no panic");

        let error = sink
            .events()
            .into_iter()
            .find_map(|e| match e {
                UiEvent::Error { error, .. } => Some(error),
                _ => None,
            })
            .expect("an error event");
        assert_eq!(error.code, ErrorCode::HttpStatus);
        // The gateway wrote that sentence for a human; the app shows it rather than "HTTP 401".
        assert_eq!(error.message, "invalid api key");
        assert!(error.detail.iter().any(|d| d.contains("401")));
    }

    #[tokio::test]
    async fn a_send_with_no_running_model_is_refused_before_a_socket_is_opened() {
        let (manager, _sink) = manager();
        let refused = manager.send(ask()).expect_err("nothing to send to");
        assert_eq!(refused.code, ErrorCode::NotRunning);
        assert_eq!(manager.inflight(), 0);
    }

    /// **Regression test for a crash that killed the whole application.**
    ///
    /// `chat::tauri_glue::send_chat` was a *synchronous* `#[tauri::command]`. Tauri runs those on
    /// the webview's main thread, which has no Tokio reactor, so [`ChatManager::send`]'s
    /// `tokio::spawn` panicked — and the panic unwound into the platform event loop's `extern "C"`
    /// frame, which turns "panicked" into "aborted": `STATUS_STACK_BUFFER_OVERRUN`, no window, and
    /// the running model server taken down with the process. The first chat message a user ever
    /// sent did it, every time.
    ///
    /// **Note the attribute.** This is `#[test]`, not `#[tokio::test]`, and that is the entire
    /// point: every other test in this file runs inside a runtime, which is exactly why a suite of
    /// forty of them was green while the shipped app could not answer one message. A test can only
    /// catch this by being on a thread that has no reactor — the same position the main thread is
    /// in.
    #[test]
    fn sending_without_a_runtime_is_an_error_not_an_abort() {
        let sink = RecordingSink::new();
        let emitter = Arc::new(Emitter::new(sink));
        let manager = ChatManager::new(emitter).expect("a client");
        manager.set_endpoint(Some(ChatEndpoint {
            openai_base_url: "http://127.0.0.1:1/v1".into(),
            api_key: None,
        }));

        let refused = manager
            .send(ChatRequest {
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                }],
                model: "m".into(),
                temperature: None,
                max_tokens: None,
            })
            .expect_err("there is no runtime on this thread");
        assert_eq!(refused.code, ErrorCode::Internal);
        assert!(
            refused
                .detail
                .iter()
                .any(|line| line.contains("async command")),
            "the detail must name the fix, not just the symptom: {:?}",
            refused.detail
        );
        assert_eq!(
            manager.inflight(),
            0,
            "a send that could not spawn must not leave a registration behind"
        );

        // `cancel_chat` is the OTHER synchronous command on this manager, so it runs on the same
        // reactor-less thread. It is safe today — a `watch::Sender::send` needs no runtime — and
        // this is what keeps it safe: an edit that made cancellation asynchronous would abort the
        // window from the stop button rather than fail a test.
        assert!(!manager.cancel("s1"), "nothing was ever registered");
        manager.cancel_all();
    }

    #[tokio::test]
    async fn a_finished_stream_deregisters_itself() {
        let addr = one_shot_server(|mut socket| async move {
            read_request(&mut socket).await;
            let _ = socket.write_all(SSE_HEAD.as_bytes()).await;
            let _ = socket
                .write_all(
                    b"data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\
                      \"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                )
                .await;
            let _ = socket.flush().await;
        })
        .await;

        let (manager, _sink) = manager();
        manager.set_endpoint(Some(ChatEndpoint {
            openai_base_url: format!("http://{addr}/v1"),
            api_key: None,
        }));
        let handle = manager.send(ask()).expect("an endpoint is set");
        let outcome = tokio::time::timeout(Duration::from_secs(10), handle.join)
            .await
            .expect("finishes")
            .expect("no panic");
        assert_eq!(outcome.end, StreamEnd::Done(DoneReason::Done));
        assert_eq!(outcome.finish_reason, "stop");
        assert_eq!(outcome.visible, "42");
        assert_eq!(
            manager.inflight(),
            0,
            "a stream that ends on its own is forgotten too"
        );
    }
}
