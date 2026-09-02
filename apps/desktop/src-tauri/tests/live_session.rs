//! Live checks against a real `forgeloop fleet serve` and a real model.
//!
//! **Every test here is `#[ignore]`d.** They start a model server, hold VRAM for the duration and
//! take minutes, so they are not part of `cargo test`. They exist because the three things this
//! bridge most needs to be right about — that a start is narrated while it happens, that tokens
//! appear as they are generated, and that nothing survives a stop — cannot be established against
//! a fake. The unit tests prove the state machines; these prove the machines are wired to a real
//! process tree and a real model.
//!
//! Run them deliberately:
//!
//! ```text
//! cargo test --test live_session -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `--test-threads 1` is not optional: the rule under test is that there is exactly one managed
//! session, and two of these running at once would each be the other's violation.
//!
//! They need a model already in the cache (`forgeloop fleet cache`) so nothing here downloads
//! gigabytes on somebody's behalf.
//!
//! # What this model actually does, measured
//!
//! [`MODEL`] is the smallest Qwen3 — and on the development machine it is *slow*, which turns out
//! to be the useful property. Measured against the running gateway with `curl`:
//!
//! * "What is 17 + 25?" — **121 s and still going**, 237 chunks, every one of them
//!   `delta.reasoning_content`, `delta.content` never non-empty. About **2 tokens per second**.
//! * The same prompt with Qwen3's `/no_think` — 22.7 s, 11 `delta.content` tokens, `[DONE]`.
//!
//! The first of those is the exact scenario this bridge exists for: a window that rendered only
//! finished replies would show nothing at all for over two minutes and look broken, and one that
//! rendered `reasoning_content` as the answer would show the user a page of the model talking to
//! itself. So the reasoning test below does not wait for an answer — it asserts that thought
//! arrives *while* the model is thinking, and then cancels, which is what a person watching that
//! would do.
//!
//! Also measured, and load-bearing for [`forgeloop_desktop::chat::raw_parts`]: the first delta of
//! a real llama.cpp stream is `{"role":"assistant","content":null}` — a JSON `null`, not `""`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use forgeloop_desktop::chat::{ChatManager, ChatMessage, ChatRequest, StreamEnd};
use forgeloop_desktop::events::{
    DoneReason, Emitter, ErrorCode, RecordingSink, SessionSnapshot, SessionState, UiEvent,
};
use forgeloop_desktop::session::{ModelSupervisor, StartOptions};

/// Smallest cached Qwen3. A reasoning model, so the `reasoning_content` split is exercised for
/// real rather than against a fixture.
const MODEL: &str = "Qwen/Qwen3-0.6B-GGUF";

/// A start on this machine is ~145 s for this model, most of it the CLI's own Python startup and
/// planning. Five minutes leaves room for a colder cache without waiting on a wedged one forever.
const READY_TIMEOUT: Duration = Duration::from_secs(300);

fn harness() -> (Arc<ModelSupervisor>, Arc<ChatManager>, Arc<RecordingSink>) {
    let sink = RecordingSink::new();
    let emitter = Arc::new(Emitter::new(sink.clone()));
    let chat = Arc::new(ChatManager::new(emitter.clone()).expect("an http client"));
    let supervisor = Arc::new(ModelSupervisor::new(emitter, chat.clone()).expect("an http client"));
    (supervisor, chat, sink)
}

fn options() -> StartOptions {
    StartOptions {
        reference: MODEL.to_string(),
        context: None,
        port: None,
        // Off, so the endpoint document lands as soon as the model is loaded. The measurement is
        // the CLI's business and it has its own tests; what is under test here is the plumbing.
        bench: false,
        auth: true,
        assume_yes: true,
        timeout_s: Some(READY_TIMEOUT.as_secs()),
        replace_existing: false,
    }
}

fn ask(prompt: &str, model_id: &str, max_tokens: u32) -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            role: "user".into(),
            content: prompt.into(),
        }],
        model: model_id.to_string(),
        temperature: Some(0.0),
        max_tokens: Some(max_tokens),
    }
}

async fn wait_for_ready(supervisor: &ModelSupervisor) -> SessionSnapshot {
    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        let snapshot = supervisor.status();
        match snapshot.state {
            SessionState::Ready => return snapshot,
            SessionState::Failed | SessionState::Stopped => panic!(
                "the start failed: {:?}\nlast lines:\n{}",
                snapshot.error,
                snapshot.log_tail.join("\n")
            ),
            _ => {}
        }
        assert!(
            Instant::now() < deadline,
            "never became ready; last line: {}",
            snapshot.last_line
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Is this pid a live process? Used to prove `llama-server` is gone, which is the whole point.
fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        // CSV, so the pid is a delimited field rather than a substring of a line. `/FO TABLE`
        // would work most of the time and then report a dead process as alive because its pid
        // happened to appear inside a memory figure like "1,532 K". A check that is right by
        // coincidence is not a check, and this one is the assertion the whole file rests on.
        //
        // Run through `std::process::Command`, never a shell: this is a Windows-style `/FI` flag,
        // and a POSIX shell in the middle rewrites it into a path.
        std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output()
            .map(|out| {
                // A match is one CSV row: "name","<pid>","Console","1","12,345 K". No match is the
                // line "INFO: No tasks are running which match the specified criteria."
                String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\""))
            })
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
}

#[tokio::test]
#[ignore = "starts a real model server"]
async fn the_whole_bridge_against_a_real_model() {
    let (supervisor, chat, sink) = harness();
    let began = Instant::now();

    let first = supervisor
        .start(options())
        .await
        .expect("the start was accepted");
    assert_eq!(
        first.state,
        SessionState::Starting,
        "start returns before the model is ready, or the window has nothing to render for minutes"
    );
    assert!(
        first.child_pid.is_some(),
        "and it has already spawned something"
    );

    // --- one at a time -------------------------------------------------------------------------
    let refused = supervisor
        .start(options())
        .await
        .expect_err("a second managed session must be refused");
    assert_eq!(refused.code, ErrorCode::AlreadyRunning);

    let ready = wait_for_ready(&supervisor).await;
    let endpoint = ready
        .endpoint
        .clone()
        .expect("a ready session has an endpoint");
    println!(
        "ready in {:.1}s: {} ({}) at {} — llama-server pid {}",
        ready.elapsed_s, endpoint.model, endpoint.model_id, endpoint.openai_base_url, endpoint.pid
    );
    assert!(
        endpoint.auth_required,
        "the default start puts a key in front"
    );
    assert!(
        !endpoint.key_ids.is_empty(),
        "and names the public ids that work"
    );
    assert!(
        endpoint.measured.is_none(),
        "bench was off, so there is NO speed number — and the UI must show none rather than a guess"
    );

    // --- the start was narrated, not silent ----------------------------------------------------
    let events = sink.events();
    let lines: Vec<&String> = events
        .iter()
        .filter_map(|e| match e {
            UiEvent::Log { line, .. } => Some(line),
            _ => None,
        })
        .collect();
    assert!(!lines.is_empty(), "the CLI's own words must reach the UI");
    assert!(
        events.iter().any(|e| matches!(e, UiEvent::Progress { .. })),
        "a start must emit progress, or the window is a frozen spinner for two minutes"
    );
    println!("{} log lines; last: {:?}", lines.len(), lines.last());

    // --- llama-server is a real, live process --------------------------------------------------
    let model_pid = endpoint.pid;
    assert!(
        model_pid > 0,
        "the serve document names the model server's pid"
    );
    assert!(pid_alive(model_pid), "llama-server should be running now");

    // === the visible path: /no_think, which answers in one short burst =========================
    let visible_run = chat
        .send(ask(
            "What is 17 + 25? Answer with just the number. /no_think",
            &endpoint.model_id,
            256,
        ))
        .expect("a running model accepts a message");
    let outcome = tokio::time::timeout(Duration::from_secs(180), visible_run.join)
        .await
        .expect("the short answer arrives")
        .expect("the relay did not panic");
    println!(
        "no_think: end={:?} finish={:?} visible={:?}",
        outcome.end,
        outcome.finish_reason,
        outcome.visible.trim()
    );
    assert_eq!(
        outcome.end,
        StreamEnd::Done(DoneReason::Done),
        "a healthy stream ends with [DONE]; it failed with {:?}",
        outcome.end.failure()
    );
    assert!(
        outcome.visible.contains("42"),
        "visible answer was {:?}",
        outcome.visible
    );
    assert_eq!(
        sink.visible(&visible_run.id),
        outcome.visible,
        "the events and the return value agree"
    );
    assert!(
        !sink.visible(&visible_run.id).contains("<think>"),
        "no marker may leak into the answer pane"
    );
    assert_eq!(chat.inflight(), 0, "a finished stream deregisters itself");

    // === the reasoning path: thought arrives WHILE the model is thinking, then a cancel ========
    //
    // Measured: this prompt produces ~2 minutes of `reasoning_content` with `content` empty. The
    // assertion is not that it finishes — it is that the window is not blank while it does not.
    let thinking = chat
        .send(ask("What is 17 + 25?", &endpoint.model_id, 2048))
        .expect("a running model accepts a message");
    let sent_at = Instant::now();

    // The property under test is INCREMENTALITY, not speed. An earlier version of this asserted
    // "the first thought appears within 60 s" and failed at 69.9 s — which measured this machine's
    // prefill, not whether the bridge streams. Wall-clock thresholds against a local model are
    // assertions about somebody's GPU. What is actually claimed here is that the thought arrives
    // in many small pieces spread over time, because that is exactly the difference between a
    // window that fills in as the model works and one that sits blank and then blinks.
    let count_reasoning = || {
        sink.events()
            .iter()
            .filter(|e| matches!(e, UiEvent::Reasoning { stream, .. } if *stream == thinking.id))
            .count()
    };

    let deadline = sent_at + Duration::from_secs(240);
    while count_reasoning() == 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let first_at = sent_at.elapsed();
    assert!(
        count_reasoning() > 0,
        "no reasoning arrived at all within 240s; the split never fired"
    );

    // Now let more arrive. If the relay were buffering, this would still be 1 when the loop ends.
    let more_from = Instant::now();
    let deadline = more_from + Duration::from_secs(60);
    while count_reasoning() < 8 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let events_so_far = count_reasoning();
    let spread = more_from.elapsed();
    println!(
        "reasoning: first event after {:.1}s, {} events over the next {:.1}s — {:?}",
        first_at.as_secs_f64(),
        events_so_far,
        spread.as_secs_f64(),
        sink.reasoning(&thinking.id)
            .chars()
            .take(60)
            .collect::<String>()
    );
    assert!(
        events_so_far >= 8,
        "only {events_so_far} reasoning events; a relay that buffered would look exactly like this"
    );
    assert!(
        sink.visible(&thinking.id).is_empty(),
        "content is still empty while the model thinks — that text must NOT be in the answer pane"
    );

    // --- the user hits stop ---------------------------------------------------------------------
    assert_eq!(chat.inflight(), 1);
    assert!(chat.cancel(&thinking.id), "there was something to cancel");
    let cancelled_at = Instant::now();
    let cancelled = tokio::time::timeout(Duration::from_secs(30), thinking.join)
        .await
        .expect("a cancel takes effect promptly, even mid-generation")
        .expect("the relay did not panic");
    println!(
        "cancelled after {:.2}s, keeping {} chars of thought",
        cancelled_at.elapsed().as_secs_f64(),
        cancelled.reasoning.chars().count()
    );
    assert_eq!(cancelled.end, StreamEnd::Done(DoneReason::Cancelled));
    assert!(
        !cancelled.reasoning.is_empty(),
        "text already received is kept"
    );
    assert_eq!(chat.inflight(), 0, "and nothing is left registered");

    // === teardown: the assertion this whole file exists for ====================================
    let stopped = supervisor.stop().await.expect("stop works");
    assert_eq!(stopped.state, SessionState::Stopped);
    assert!(
        chat.endpoint().is_none(),
        "chat cannot be sent at a model that is gone"
    );
    assert!(
        chat.send(ask("hello", "", 16)).is_err(),
        "and a send after the stop is refused rather than hanging on a dead port"
    );

    // `llama-server` is a GRANDCHILD in its own process group, and ForgeLoop's own
    // `finally: session.stop()` does not run on Windows (measured — see `session::guard`). If the
    // job object were not doing its job, this pid would still be here holding VRAM.
    let deadline = Instant::now() + Duration::from_secs(20);
    while pid_alive(model_pid) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    assert!(
        !pid_alive(model_pid),
        "llama-server (pid {model_pid}) SURVIVED the stop and is holding VRAM"
    );

    // Idempotent, like Session.stop() on the Python side.
    let again = supervisor.stop().await.expect("stopping twice is fine");
    assert_eq!(again.state, SessionState::Stopped);
    println!("whole run: {:.1}s", began.elapsed().as_secs_f64());
}

/// Start a model, print its pid, and then block forever.
///
/// Not a test of anything on its own — it is the far half of the force-quit check, which cannot be
/// written as an ordinary test because the process under test has to die without running any of
/// its own code. Run the test binary directly, read the pid, kill the *test process*, confirm the
/// model server went with it:
///
/// ```text
/// cargo test --test live_session --no-run              # note the binary path
/// <binary> --ignored --nocapture live_start_then_block # prints LLAMA_PID=<n>
/// taskkill /F /PID <the test process>                  # a force-quit; no cleanup can run
/// tasklist /FI "PID eq <n>" /NH                        # must report no tasks
/// ```
///
/// Neither a `Drop` impl nor a signal handler can help there. Only the job object can, which is
/// why it is the mechanism and not the fallback.
#[tokio::test]
#[ignore = "blocks forever by design; used by the force-quit check in this test's docs"]
async fn live_start_then_block() {
    let (supervisor, _chat, _sink) = harness();
    supervisor
        .start(options())
        .await
        .expect("the start was accepted");
    let ready = wait_for_ready(&supervisor).await;
    let endpoint = ready.endpoint.expect("an endpoint");
    println!("LLAMA_PID={}", endpoint.pid);
    println!("SERVE_URL={}", endpoint.openai_base_url);
    // Deliberately no cleanup. The point is that there is none.
    std::future::pending::<()>().await;
}

/// Chat against an endpoint that is ALREADY running, named by the environment.
///
/// The full test above pays ~150 s of CLI startup before it can exercise a single token, which is
/// a poor loop to debug a chat problem in. This one attaches to a server started by hand:
///
/// ```text
/// forgeloop fleet serve <model> --json --yes --no-bench --no-auth --port 51999
/// FORGELOOP_TEST_ENDPOINT=http://127.0.0.1:51999/v1 \
///   cargo test --test live_session -- --ignored --nocapture attach_to_a_running_endpoint
/// ```
///
/// `FORGELOOP_TEST_KEY` supplies a plaintext when the endpoint was started with `--api-key`.
#[tokio::test]
#[ignore = "needs FORGELOOP_TEST_ENDPOINT pointing at a running gateway"]
async fn attach_to_a_running_endpoint() {
    let Ok(base) = std::env::var("FORGELOOP_TEST_ENDPOINT") else {
        eprintln!("FORGELOOP_TEST_ENDPOINT is not set; nothing to attach to");
        return;
    };
    let key = std::env::var("FORGELOOP_TEST_KEY")
        .ok()
        .filter(|k| !k.is_empty());
    let (_supervisor, chat, sink) = harness();
    chat.set_endpoint(Some(forgeloop_desktop::chat::ChatEndpoint {
        openai_base_url: base.clone(),
        api_key: key,
    }));

    let handle = chat
        .send(ask(
            "What is 17 + 25? Answer with just the number. /no_think",
            "",
            256,
        ))
        .expect("an endpoint is set");
    let outcome = tokio::time::timeout(Duration::from_secs(180), handle.join)
        .await
        .expect("an answer or a failure, not a hang")
        .expect("the relay did not panic");

    println!("end={:?}", outcome.end);
    println!("visible={:?}", outcome.visible);
    println!("reasoning={} chars", outcome.reasoning.chars().count());
    for event in sink.events() {
        if let UiEvent::Error { error, .. } = event {
            println!("ERROR EVENT: {error:?}");
        }
    }
    assert_eq!(outcome.end, StreamEnd::Done(DoneReason::Done));
    assert!(
        outcome.visible.contains("42"),
        "visible={:?}",
        outcome.visible
    );
}

/// A start that cannot work must explain itself in the CLI's words.
///
/// "A start that fails surfaces the server's last log lines, not a bare exit code" is a
/// requirement, and the only way to know it holds is to fail one. A reference that cannot resolve
/// fails during planning — before any download, so this is cheap and safe to run.
///
/// This test is also how the supervisor deadlock was found: the failure path used to hold the
/// session lock while reporting, so this hung at "Starting" forever instead of failing. The
/// timeline it prints is what made that visible — the state never moved and `status()` had stopped
/// answering — so the printing stays. Its cheap counterpart now runs in `cargo test`; see
/// `session::tests::a_refused_start_reports_the_clis_sentence_and_does_not_wedge_the_supervisor`.
#[tokio::test]
#[ignore = "runs the real CLI"]
async fn a_start_that_cannot_work_says_why() {
    let (supervisor, _chat, sink) = harness();
    let doomed = StartOptions {
        reference: "NoSuchOrg/NoSuchModel-GGUF".to_string(),
        ..options()
    };
    let began = Instant::now();
    eprintln!("[{:.1}s] starting", began.elapsed().as_secs_f64());
    supervisor
        .start(doomed)
        .await
        .expect("the spawn itself succeeds; the failure is the CLI's");
    eprintln!("[{:.1}s] start() returned", began.elapsed().as_secs_f64());

    let deadline = Instant::now() + Duration::from_secs(240);
    let mut last_state = None;
    loop {
        let snapshot = supervisor.status();
        if last_state != Some(snapshot.state) {
            eprintln!(
                "[{:.1}s] state -> {:?} ({:?})",
                began.elapsed().as_secs_f64(),
                snapshot.state,
                snapshot.phase
            );
            last_state = Some(snapshot.state);
        }
        if snapshot.state == SessionState::Failed {
            let error = snapshot.error.expect("a failed session carries its error");
            println!("code={:?}", error.code);
            println!("message={}", error.message);
            println!("detail ({} lines):", error.detail.len());
            for line in error.detail.iter().rev().take(6).rev() {
                println!("  | {line}");
            }
            assert!(
                !error.message.trim().is_empty(),
                "a failure with no sentence is a bare exit code by another name"
            );
            // The CLI's own words, not ours: nothing in this bridge writes the phrase below.
            assert!(
                !error.message.starts_with("ForgeLoop stopped") || !error.detail.is_empty(),
                "with no sentence from the CLI there must at least be its last lines"
            );
            assert!(
                sink.events()
                    .iter()
                    .any(|e| matches!(e, UiEvent::Error { .. })),
                "and the failure is pushed as an event, not only left in the snapshot"
            );
            return;
        }
        assert_ne!(
            snapshot.state,
            SessionState::Ready,
            "a model that does not exist must not report Ready"
        );
        assert!(
            Instant::now() < deadline,
            "the failure never surfaced; state={:?} last line={}",
            snapshot.state,
            snapshot.last_line
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}
