//! Drive every `#[tauri::command]` against the real fleet on this machine.
//!
//! **Why this file exists.** `cargo test` proves the state machines against stubs, and
//! `live_session.rs` proves the long-running half — the supervisor, the process tree, the token
//! stream — against a real model. Neither one calls the twelve *bridge* commands, which are the
//! ones a screen actually invokes on first paint. Those are the seam where a `--json` key rename,
//! a working-directory assumption or a missing interpreter shows up, and until this file existed
//! the only thing that had ever executed them was a human clicking.
//!
//! It calls the `commands::` functions themselves — the exact `#[tauri::command]` items registered
//! in `main.rs`'s `generate_handler!` — rather than the `cli::` wrappers underneath them, which is
//! the difference between testing the bridge and testing the IPC surface. That needs the
//! `tauri-app` feature (the module does not exist without it) and so the whole file is behind
//! `cfg(feature = "tauri-app")`; with the feature off it compiles to nothing rather than failing
//! to build.
//!
//! The five session/chat commands take `State<'_, Arc<...>>`, which cannot be constructed without
//! a running `App`, so those are driven through the same one-line bodies their `tauri_glue`
//! wrappers have — `supervisor.start(...)`, `chat.send(...)`, `supervisor.stop()`. That is stated
//! rather than hidden: what is covered here is everything those wrappers do except the `State`
//! lookup, and the `State` lookup is `main.rs`'s `app.manage()` call, which has no logic in it.
//!
//! Every test is `#[ignore]`d: they run the real CLI, and one of them starts a real model server
//! and holds VRAM for a couple of minutes.
//!
//! ```text
//! cargo test --features tauri-app --test live_commands -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `--test-threads 1` is not optional. `key_new`/`key_revoke` mutate one keystore, and the model
//! test's whole subject is that there is exactly one managed session.

#![cfg(feature = "tauri-app")]

use std::time::{Duration, Instant};

use serde_json::Value;

use forgeloop_desktop::commands;

// =================================================================================================
// Small readers over the CLI's documents.
//
// Deliberately `Option`-returning rather than indexing: a missing key is the failure this file is
// looking for, and `value["a"]["b"]` panics with a message that names neither the command nor the
// path. Every assertion below says what it wanted and prints what it got.
// =================================================================================================

/// Follow a dotted path through a document. `None` at the first missing step.
fn at<'a>(document: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.')
        .try_fold(document, |node, step| match step.parse::<usize>() {
            Ok(index) => node.get(index),
            Err(_) => node.get(step),
        })
}

/// The value at `path`, or a failure naming the path and dumping the top-level keys — which is the
/// information you need to fix a rename and is exactly what an index panic does not give you.
fn require<'a>(document: &'a Value, path: &str, what: &str) -> &'a Value {
    at(document, path).unwrap_or_else(|| {
        let keys: Vec<&String> = document
            .as_object()
            .map(|map| map.keys().collect())
            .unwrap_or_default();
        panic!("{what}: no `{path}` in the document. Top-level keys: {keys:?}")
    })
}

fn text(document: &Value, path: &str, what: &str) -> String {
    require(document, path, what)
        .as_str()
        .unwrap_or_else(|| panic!("{what}: `{path}` is not a string: {:?}", at(document, path)))
        .to_string()
}

fn number(document: &Value, path: &str, what: &str) -> f64 {
    require(document, path, what)
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: `{path}` is not a number: {:?}", at(document, path)))
}

fn gib(bytes: f64) -> f64 {
    bytes / 1024.0 / 1024.0 / 1024.0
}

/// Every bridge command returns `Result<_, CliError>`; a failure here is the thing this file is
/// for, so it is printed in full rather than through `expect`'s `Debug`.
fn unwrap_cli<T>(what: &str, result: Result<T, forgeloop_desktop::cli::CliError>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what} failed: {}\n{error:#?}", error.summary()),
    }
}

// =================================================================================================
// The twelve bridge commands
// =================================================================================================

/// `versions` — the first thing every screen calls, and the one that decides whether the app shows
/// itself or the setup instructions.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn versions_finds_this_machines_python_and_proves_the_cli_answers() {
    let began = Instant::now();
    let health = commands::versions().await;
    let interpreter = health
        .interpreter
        .as_ref()
        .unwrap_or_else(|| panic!("no interpreter: {:#?}", health.problem));

    println!("== versions ({:.1}s) ==", began.elapsed().as_secs_f64());
    println!("  argv        {}", interpreter.command_line());
    println!("  kind        {:?}", interpreter.kind);
    println!("  detail      {}", interpreter.detail);
    println!(
        "  version     {}.{}",
        interpreter.version.0, interpreter.version.1
    );
    println!("  repo_root   {}", interpreter.repo_root.display());
    println!("  has_package {}", interpreter.sees_forgeloop);
    println!("  app_version {}", health.app_version);
    println!("  cli_ok      {}", health.cli_ok);
    println!("  cache_root  {:?}", health.cache_root);

    assert!(
        interpreter.sees_forgeloop,
        "the interpreter cannot see the forgeloop package"
    );
    assert!(
        health.cli_ok,
        "the probing CLI call failed: {:#?}",
        health.cli_error
    );
    assert!(
        health.cache_root.is_some(),
        "`fleet cache` answered but named no root, so the About box has nothing to show"
    );

    // `recheck_interpreter` is the setup screen's "I have installed Python now, try again" button.
    // It throws the cached interpreter away and searches from scratch, so it is the one command
    // whose whole job is to NOT use the cache — and the only way to see that it still finds the
    // same machine is to run it after `versions` has populated that cache.
    let again = commands::recheck_interpreter().await;
    let rediscovered = again
        .interpreter
        .as_ref()
        .expect("the same interpreter is still there a second later");
    println!("== recheck_interpreter ==");
    println!("  argv        {}", rediscovered.command_line());
    println!("  cli_ok      {}", again.cli_ok);
    assert_eq!(
        rediscovered.argv, interpreter.argv,
        "a forced re-search found a different interpreter than the cached one"
    );
    assert!(
        again.cli_ok,
        "the CLI stopped answering: {:#?}",
        again.cli_error
    );
}

/// `search_models` — the model hub. **The one command here that needs the network.**
///
/// Reported rather than skipped when it cannot reach the Hub: an offline machine is a legitimate
/// state and the CLI has a sentence for it, but a test that quietly passed offline would be a test
/// that never ran anywhere.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI and reaches the Hugging Face Hub"]
async fn search_models_reaches_the_hub() {
    let began = Instant::now();
    let document = match commands::search_models("qwen3".to_string(), Some(5)).await {
        Ok(document) => document,
        Err(error) => {
            panic!(
                "search_models failed — if this machine is offline that is the CLI's own refusal \
                 and this test cannot run: {}\n{error:#?}",
                error.summary()
            )
        }
    };

    let results = require(&document, "results", "search")
        .as_array()
        .expect("results is a list");
    println!(
        "== search_models ({:.1}s) ==",
        began.elapsed().as_secs_f64()
    );
    println!(
        "  query {:?}, {} results",
        text(&document, "query", "search"),
        results.len()
    );
    for hit in results {
        println!(
            "  {:<48} {:<10} {:>9} downloads  fit={} ({})",
            text(hit, "repo_id", "result"),
            text(hit, "tier", "result"),
            number(hit, "downloads", "result"),
            text(hit, "fit.verdict", "result"),
            text(hit, "fit.basis", "result"),
        );
        // Every verdict on this screen is inferred from the parameter count in the repository NAME
        // at one assumed format. The screen has to label it as a guess, and these two fields are
        // what it labels it with — a search result rendered as a fact is the bug this pins.
        assert_eq!(
            text(hit, "fit.basis", "result"),
            "estimated-from-name",
            "a search verdict that claims a better basis than the name it was guessed from"
        );
        assert!(
            !text(hit, "fit.assumed_format", "result").is_empty(),
            "the assumed format is half the caveat and must not be empty"
        );
    }
    assert!(!results.is_empty(), "`qwen3` matches nothing on the Hub?");
}

/// `scan_machine` — this machine, as the fleet sees it.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn scan_machine_describes_this_machine() {
    let began = Instant::now();
    let document = unwrap_cli("scan_machine", commands::scan_machine(false).await);

    let cpu = text(&document, "hardware.cpu.model", "scan");
    let cores = number(&document, "hardware.cpu.physical_cores", "scan");
    let ram = number(&document, "hardware.memory.total_bytes", "scan");
    let gpu = text(&document, "hardware.gpus.0.name", "scan");
    let vram = number(&document, "hardware.gpus.0.vram_total_bytes", "scan");

    println!("== scan_machine ({:.1}s) ==", began.elapsed().as_secs_f64());
    println!("  fingerprint {}", text(&document, "fingerprint", "scan"));
    println!("  cpu         {cpu} ({cores:.0} physical cores)");
    println!("  ram         {:.1} GiB", gib(ram));
    println!("  gpu         {gpu} — {:.1} GiB VRAM", gib(vram));
    println!("  measured    {}", require(&document, "measured", "scan"));
    println!(
        "  runtime     {} {}",
        text(&document, "runtime.name", "scan"),
        text(&document, "runtime.version", "scan")
    );

    // Without `--bench` the bandwidth fields must be absent-as-null, never a spec-sheet figure
    // substituted for a measurement. This is the one property of this document a GUI can get
    // wrong in a way nobody notices.
    assert_eq!(
        require(&document, "measured", "scan"),
        &Value::Bool(false),
        "no --bench was asked for, so nothing may claim to be measured"
    );
    assert!(
        require(&document, "hardware.memory.measured_read_gbps", "scan").is_null(),
        "an unmeasured bandwidth must be null, not a number"
    );
    assert!(cores >= 1.0 && ram > 0.0 && vram > 0.0);
}

/// `recommend_models` — models this machine can actually run.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn recommend_models_returns_models_that_fit() {
    let began = Instant::now();
    let document = unwrap_cli(
        "recommend_models",
        commands::recommend_models(None, Some(3), None).await,
    );

    let picks = require(&document, "recommendations", "recommend")
        .as_array()
        .expect("recommendations is a list")
        .clone();
    println!(
        "== recommend_models ({:.1}s) ==",
        began.elapsed().as_secs_f64()
    );
    assert!(
        !picks.is_empty(),
        "nothing was recommended for this machine"
    );

    // A recommendation is FLAT — `display_name`, `reference`, `quant` — not nested under a `model`,
    // and `profile` here is the hardware FINGERPRINT, a string, not the profile object. So the
    // machine's real totals come from the command that owns them, which is also what the home
    // screen does: it renders `scan` and `recommend` side by side.
    println!("  profile   {}", text(&document, "profile", "recommend"));
    let machine = unwrap_cli("scan_machine", commands::scan_machine(false).await);
    let ram_total = number(&machine, "hardware.memory.total_bytes", "scan");
    let vram_total = number(&machine, "hardware.gpus.0.vram_total_bytes", "scan");
    println!(
        "  against   {:.1} GiB RAM, {:.1} GiB VRAM",
        gib(ram_total),
        gib(vram_total)
    );
    for pick in &picks {
        let name = text(pick, "display_name", "recommendation");
        let reference = text(pick, "reference", "recommendation");
        let quant = text(pick, "quant", "recommendation");
        let tps = number(pick, "expected.decode_tps", "recommendation");
        let basis = text(pick, "expected.basis", "recommendation");
        let vram = number(pick, "estimate.vram_bytes", "recommendation");
        let ram = number(pick, "estimate.ram_bytes", "recommendation");
        let caveats = require(pick, "caveats", "recommendation")
            .as_array()
            .map(Vec::len)
            .unwrap_or(0);
        println!("  {name} ({quant})");
        println!("    reference {reference}");
        println!(
            // `capability` is an object of per-axis scores, not a label. Printed whole rather
            // than reduced to one number — picking an axis would be this file deciding which one
            // matters, which is the fleet's call and not the bridge's.
            "    capability {}",
            require(pick, "capability", "recommendation")
        );
        println!("    expects   {tps:.1} tok/s  basis={basis}  caveats={caveats}");
        println!(
            "    footprint {:.2} GiB VRAM + {:.2} GiB RAM",
            gib(vram),
            gib(ram)
        );

        // "Models that fit" is the whole claim of this screen, and it is checkable against the
        // machine the same document just described. Nothing here re-derives a footprint — both
        // numbers are the CLI's.
        assert!(
            vram <= vram_total && ram <= ram_total,
            "`{name}` was recommended but does not fit: {:.2} GiB VRAM of {:.2}, {:.2} GiB RAM of \
             {:.2}",
            gib(vram),
            gib(vram_total),
            gib(ram),
            gib(ram_total)
        );
        assert!(
            !basis.is_empty(),
            "every predicted number carries its basis, or the GUI renders a prior as a fact"
        );
    }
}

/// `plan_model` on the 30B MoE — the decision this whole project is about: a model far larger than
/// this GPU's VRAM, placed by streaming its experts out of host RAM.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn plan_model_on_the_30b_returns_the_expert_offload_plan() {
    let began = Instant::now();
    let document = unwrap_cli(
        "plan_model",
        commands::plan_model(
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF".to_string(),
            None,
            None,
        )
        .await,
    );

    let mode = text(&document, "config.mode", "plan");
    let vram = number(&document, "estimate.vram_bytes", "plan");
    let ram = number(&document, "estimate.ram_bytes", "plan");
    let offloaded = number(
        &document,
        "estimate.breakdown.expert_offload_layers",
        "plan",
    );

    println!("== plan_model ({:.1}s) ==", began.elapsed().as_secs_f64());
    println!("  model     {}", text(&document, "display_name", "plan"));
    println!("  kind      {}", text(&document, "model.kind", "plan"));
    println!(
        "  params    {:.1}B total / {:.1}B active",
        number(&document, "model.params_total", "plan") / 1e9,
        number(&document, "model.params_active", "plan") / 1e9
    );
    println!("  mode      {mode}");
    println!("  quant     {}", text(&document, "model.quant", "plan"));
    println!(
        "  context   {}",
        number(&document, "config.context", "plan")
    );
    println!(
        "  gpu_layers {} of {}",
        number(&document, "config.gpu_layers", "plan"),
        number(&document, "config.layers_total", "plan")
    );
    println!("  extra     {}", require(&document, "config.extra", "plan"));
    println!("  vram      {:.2} GiB", gib(vram));
    println!("  ram       {:.2} GiB", gib(ram));
    println!("  experts on CPU: {offloaded:.0} layers");
    println!(
        "  predicted {:.1} tok/s decode (basis={}, confidence={:.2})",
        number(&document, "prediction.decode_tps", "plan"),
        text(&document, "prediction.basis", "plan"),
        number(&document, "prediction.confidence", "plan")
    );

    assert_eq!(
        text(&document, "stage", "plan"),
        "done",
        "the plan did not reach a decision"
    );
    assert_eq!(text(&document, "model.kind", "plan"), "moe");
    assert!(
        mode.contains("moe"),
        "a 30B model on a 6 GiB GPU must be planned as an expert offload, not as `{mode}`"
    );
    assert!(
        offloaded > 0.0,
        "the plan claims expert offload but places no experts on the CPU"
    );
    assert!(
        ram > vram,
        "an expert offload puts more in RAM ({:.1} GiB) than in VRAM ({:.1} GiB)",
        gib(ram),
        gib(vram)
    );
}

/// The three read-only commands a screen calls to fill a pane. Grouped because each is one call
/// and one assertion, and each pays a ~5 s Python start.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn cache_connect_and_inspect_answer() {
    let cache = unwrap_cli("cache_status", commands::cache_status().await);
    println!("== cache_status ==");
    println!("  root  {}", text(&cache, "root", "cache"));
    println!(
        "  {} models, {:.1} GiB",
        require(&cache, "models", "cache")
            .as_array()
            .map(Vec::len)
            .unwrap_or(0),
        gib(number(&cache, "total_bytes", "cache"))
    );

    // The connection details are nested under `endpoint`, and `connect.js` reads them there. A
    // `reachable: false` is still `ok: true` — the recipes are correct whether or not a server is
    // up right now — so nothing here asserts reachability.
    let connect = unwrap_cli("connect_info", commands::connect_info(None).await);
    println!("== connect_info ==");
    println!("  reachable {}", require(&connect, "reachable", "connect"));
    println!(
        "  base      {}",
        text(&connect, "endpoint.openai_base_url", "connect")
    );
    println!(
        "  anthropic {}",
        text(&connect, "endpoint.anthropic_base_url", "connect")
    );
    println!(
        "  auth      {} (key ids {})",
        require(&connect, "endpoint.auth_required", "connect"),
        require(&connect, "endpoint.key_ids", "connect")
    );
    println!(
        "  exposure  {}",
        text(&connect, "endpoint.exposure", "connect")
    );
    let recipes = require(&connect, "recipes", "connect")
        .as_array()
        .expect("recipes is a list");
    println!("  {} recipes: ", recipes.len());
    for recipe in recipes {
        println!(
            "    {:<16} {}",
            text(recipe, "tool", "recipe"),
            text(recipe, "title", "recipe")
        );
    }
    // A connect document is the one most likely to be screenshotted into a bug report, and the
    // rule is that it carries key *ids* and never a key. `fl-` + 32 is the shape a key has.
    assert!(
        !connect.to_string().split("fl-").skip(1).any(|rest| rest
            .chars()
            .take(32)
            .filter(char::is_ascii_alphanumeric)
            .count()
            >= 32),
        "a connect document must never carry a plaintext key"
    );

    // `fleet model` calls them `options`, not `versions`, and each carries `fits`/`why_not` rather
    // than a `verdict` — see `GUI_JSON_KEYS["model"]`.
    let model = unwrap_cli(
        "inspect_model",
        commands::inspect_model("Qwen/Qwen3-4B-GGUF".to_string()).await,
    );
    let options = require(&model, "options", "model")
        .as_array()
        .expect("options is a list");
    println!(
        "== inspect_model {} ({}) ==",
        text(&model, "reference", "model"),
        text(&model, "display_name", "model")
    );
    for option in options {
        let fits = at(option, "fits").and_then(Value::as_bool);
        println!(
            "  {:<10} {:<28} {:>7.2} GiB  measured={}  fits={}  chosen={}",
            text(option, "quant", "option"),
            text(option, "label", "option"),
            gib(number(option, "size_bytes", "option")),
            require(option, "size_measured", "option"),
            match fits {
                Some(true) => "yes",
                Some(false) => "no",
                None => "not evaluated",
            },
            require(option, "chosen", "option"),
        );
    }
    assert!(!options.is_empty(), "a real repo has options");
    assert!(
        options
            .iter()
            .any(|o| at(o, "chosen") == Some(&Value::Bool(true))),
        "no option was chosen, so the screen has nothing to highlight"
    );
}

/// `key_new` -> `keys_list` -> `key_revoke` -> `keys_list`. Creates one key and revokes the key it
/// created, so the keystore ends where it started.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI and writes to the keystore"]
async fn a_key_round_trips_and_is_revoked_again() {
    let label = format!("batch17-driver-{}", std::process::id());

    let before = unwrap_cli("keys_list (before)", commands::keys_list().await);
    let count_before = require(&before, "keys", "key list")
        .as_array()
        .map(Vec::len)
        .unwrap_or(0);

    let minted = unwrap_cli(
        "key_new",
        commands::key_new(Some(label.clone()), Some(1.0)).await,
    );
    println!("== key_new ==");
    println!("  id      {}", minted.key_id);
    println!("  name    {}", minted.name);
    println!("  expires {:?}", minted.expires_at);
    println!(
        "  key     {}... ({} chars, shown once and never again)",
        &minted.key.chars().take(6).collect::<String>(),
        minted.key.chars().count()
    );

    // The type exists to keep the plaintext out of a log line. If this ever prints the key, a
    // `#[derive(Debug)]` was added back.
    let debugged = format!("{minted:?}");
    assert!(
        !debugged.contains(&minted.key),
        "MintedKey's Debug leaked the plaintext: {debugged}"
    );
    assert!(minted.key.starts_with("fl-"), "a key is `fl-` prefixed");

    let during = unwrap_cli("keys_list (during)", commands::keys_list().await);
    let listed = require(&during, "keys", "key list")
        .as_array()
        .expect("keys is a list");
    // NOTE the asymmetry, which is the CLI's and is followed rather than smoothed over here: a
    // record in `key list` is keyed `id`, while `key new` and `key revoke` name the same value
    // `key_id`. `GUI_JSON_KEYS` pins both spellings and `connect.js` reads `record.id`; a driver
    // that guessed one spelling for all three would be the bug this file is looking for.
    println!("== keys_list ({} keys) ==", listed.len());
    for key in listed.iter().rev().take(6).rev() {
        println!(
            "  {:<14} {:<28} revoked={}",
            text(key, "id", "key"),
            text(key, "name", "key"),
            require(key, "revoked", "key")
        );
    }
    assert!(
        !during.to_string().contains(&minted.key),
        "`key list` must never carry a plaintext key — the keystore holds hashes"
    );
    let mine = listed
        .iter()
        .find(|key| text(key, "id", "key") == minted.key_id)
        .unwrap_or_else(|| panic!("the key just minted ({}) is not in the list", minted.key_id));
    assert_eq!(require(mine, "revoked", "key"), &Value::Bool(false));

    let revoked = unwrap_cli(
        "key_revoke",
        commands::key_revoke(minted.key_id.clone()).await,
    );
    println!("== key_revoke {} ==", minted.key_id);
    println!("  {revoked}");

    let after = unwrap_cli("keys_list (after)", commands::keys_list().await);
    let still = require(&after, "keys", "key list")
        .as_array()
        .expect("keys is a list");
    let mine_now = still
        .iter()
        .find(|key| text(key, "id", "key") == minted.key_id)
        .expect("a revoked key is still listed, marked revoked");
    assert_eq!(
        require(mine_now, "revoked", "key"),
        &Value::Bool(true),
        "the key this test created was not revoked; it is still live in the keystore"
    );
    println!(
        "  keystore: {} keys before, {} after (the one added is revoked)",
        count_before,
        still.len()
    );
}

/// The bridge refuses to run the five long-running subcommands, and refuses to put a key on a
/// command line. Both rules are enforced before a process is started, so this costs nothing.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs the real CLI"]
async fn the_bridge_refuses_what_it_says_it_refuses() {
    use forgeloop_desktop::cli::{self, CliError};
    for command in ["serve", "install", "optimize", "bench", "setup"] {
        match cli::run_json(&[command]) {
            Err(CliError::Refused { reason, .. }) => println!("  {command:<9} refused: {reason}"),
            other => panic!("`{command}` was not refused: {other:?}"),
        }
    }
    // A public key id is 12 characters and must keep working (`key revoke` takes one); a bare key
    // is 32+ and must not.
    match commands::key_revoke("fl-0123456789abcdef0123456789abcdef0123".to_string()).await {
        Err(CliError::Refused { .. }) => println!("  a plaintext key on a command line: refused"),
        other => panic!("a bare key was not refused: {other:?}"),
    }
}

// =================================================================================================
// The five long-running commands
// =================================================================================================

/// `start_model` -> chat -> `stop_model` against a real, already-cached model.
///
/// Qwen3-4B-Q4_K_M, which is in this machine's fleet cache at 2.3 GiB — nothing is downloaded.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "starts a real model server and holds VRAM"]
async fn start_chat_and_stop_a_real_model() {
    use std::sync::Arc;

    use forgeloop_desktop::chat::{ChatManager, ChatMessage, ChatRequest, StreamEnd};
    use forgeloop_desktop::events::{
        DoneReason, Emitter, LogStream, RecordingSink, SessionState, UiEvent,
    };
    use forgeloop_desktop::session::{ModelSupervisor, StartOptions};

    const MODEL: &str = "Qwen/Qwen3-4B-GGUF";
    const READY_TIMEOUT: Duration = Duration::from_secs(600);

    let sink = RecordingSink::new();
    let emitter = Arc::new(Emitter::new(sink.clone()));
    let chat = Arc::new(ChatManager::new(emitter.clone()).expect("an http client"));
    let supervisor = Arc::new(ModelSupervisor::new(emitter, chat.clone()).expect("an http client"));

    let began = Instant::now();
    // The body of `session::tauri_glue::start_model`, with **the options `run.js` actually
    // builds** — `bench: true`, `auth: true`, `assumeYes: true`, no port, no context override.
    // Copying the screen's settings rather than picking convenient ones is the point of this file:
    // `bench: false` is half a minute quicker and leaves `measured` null, which is exactly the
    // field the UI is allowed to render as a fact, so a driver that turned it off would never
    // exercise the one number that matters. `live_session.rs` covers the bench-off path and
    // asserts the absence there.
    let first = supervisor
        .start(StartOptions {
            reference: MODEL.to_string(),
            context: None,
            port: None,
            bench: true,
            auth: true,
            assume_yes: true,
            timeout_s: Some(READY_TIMEOUT.as_secs()),
            replace_existing: false,
        })
        .await
        .unwrap_or_else(|error| panic!("start_model was refused: {error:#?}"));
    println!("== start_model {MODEL} ==");
    println!(
        "  returned {:?} after {:.2}s, child pid {:?}",
        first.state,
        began.elapsed().as_secs_f64(),
        first.child_pid
    );
    assert_eq!(
        first.state,
        SessionState::Starting,
        "start_model returns before the model is up"
    );

    // `session_status`, polled the way the window polls it.
    let mut seen_phase = None;
    let deadline = Instant::now() + READY_TIMEOUT;
    let ready = loop {
        let snapshot = supervisor.status();
        if snapshot.phase != seen_phase {
            println!(
                "  [{:6.1}s] {:?} / {:?}  {}",
                snapshot.elapsed_s, snapshot.state, snapshot.phase, snapshot.last_line
            );
            seen_phase = snapshot.phase;
        }
        match snapshot.state {
            SessionState::Ready => break snapshot,
            SessionState::Failed | SessionState::Stopped => panic!(
                "the start failed: {:#?}\nlast lines:\n{}",
                snapshot.error,
                snapshot.log_tail.join("\n")
            ),
            _ => {}
        }
        assert!(
            Instant::now() < deadline,
            "never became ready: {}",
            snapshot.last_line
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    };

    let endpoint = ready
        .endpoint
        .clone()
        .expect("a ready session has an endpoint");
    println!("  READY in {:.1}s", ready.elapsed_s);
    println!("    model      {} ({})", endpoint.model, endpoint.model_id);
    println!("    base url   {}", endpoint.openai_base_url);
    println!("    llama pid  {}", endpoint.pid);
    println!(
        "    auth       {} (key ids {:?})",
        endpoint.auth_required, endpoint.key_ids
    );
    // `bench: true` was asked for, so `serve --json` must carry a `measured` block. What is in it
    // is the CLI's business — and on this machine it currently reports a FAILURE, which is a real
    // finding and not this test's to paper over:
    //
    //     ok: false, decode_tps: 0.0, sane: false,
    //     error: "decode phase failed: ... (HTTP 401): Invalid API Key"
    //
    // `fleet serve --api-key <id>` locks llama-server itself with `--api-key-file` (the "second
    // lock", `session._install_upstream_lock`), and the benchmarker talks to the model server
    // *directly* — by design, so it measures the runtime rather than the gateway's overhead. It
    // has no key for that direct port, so with the GUI's own defaults the measurement always
    // fails. The plaintext is deliberately not retained anywhere the benchmarker could reach it
    // ("a return value, not a field on anything"), so this is the fleet's decision to make, not
    // the bridge's.
    //
    // What the bridge and the screens must get right is what this asserts: a failed measurement
    // arrives **labelled**, so nobody renders 0.0 tok/s as a fact. `run.js` and `chat.js` both
    // gate on `measured.ok !== false`, pinned by `tests/test_desktop_shell.py`.
    let measured = endpoint
        .measured
        .as_ref()
        .expect("bench was on, so `serve --json` must carry a `measured` block");
    let succeeded = measured.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let decode = measured
        .get("decode_tps")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("no numeric `measured.decode_tps`: {measured}"));
    if succeeded {
        println!("    MEASURED   {decode:.1} tok/s decode (a reading, not a prediction)");
        assert!(
            decode > 0.0,
            "a successful measurement of {decode} tok/s is not a measurement: {measured}"
        );
    } else {
        let reason = measured
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or_default();
        println!("    MEASURED   FAILED — {reason}");
        assert!(
            !reason.is_empty(),
            "a measurement that failed must say why, or a zero reads as a reading: {measured}"
        );
        assert_eq!(
            measured.get("sane").and_then(Value::as_bool),
            Some(false),
            "a failed measurement must not claim to be sane: {measured}"
        );
    }

    let progress = sink
        .events()
        .iter()
        .filter(|e| matches!(e, UiEvent::Progress { .. }))
        .count();
    let logs: Vec<(LogStream, String)> = sink
        .events()
        .iter()
        .filter_map(|e| match e {
            UiEvent::Log { stream, line, .. } => Some((*stream, line.clone())),
            _ => None,
        })
        .collect();
    let from_stdout = logs
        .iter()
        .filter(|(stream, _)| *stream == LogStream::Stdout)
        .count();
    println!(
        "  narration: {progress} progress events, {} log lines ({from_stdout} from stdout)",
        logs.len()
    );
    for (stream, line) in logs.iter().rev().take(4).rev() {
        println!("    {stream:?} | {line}");
    }
    assert!(progress > 0, "a start with no progress is a frozen spinner");
    assert!(
        !logs.is_empty(),
        "the CLI's own words must reach the window"
    );

    // The `--json` document is a payload, not narration. Before this was fixed it arrived here as
    // 84 of 151 log lines and the Run screen painted every one of them into its Output pane — and
    // then lost them on a reload, because `log_tail` only ever held stderr.
    assert_eq!(
        from_stdout,
        0,
        "the endpoint document was pushed at the window as log lines: {:?}",
        logs.iter()
            .filter(|(stream, _)| *stream == LogStream::Stdout)
            .map(|(_, line)| line)
            .take(6)
            .collect::<Vec<_>>()
    );
    // And what the window WOULD paint on a reload is the same set it painted live.
    let live: Vec<&String> = logs.iter().map(|(_, line)| line).collect();
    let seeded = &ready.log_tail;
    assert!(
        seeded.iter().all(|line| live.contains(&line)),
        "log_tail holds lines the live pane never saw, so the two views disagree"
    );

    // `send_chat`, the body of `chat::tauri_glue::send_chat`.
    println!("== send_chat ==");
    let handle = chat
        .send(ChatRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "What is 17 + 25? Answer with just the number. /no_think".into(),
            }],
            model: endpoint.model_id.clone(),
            temperature: Some(0.0),
            max_tokens: Some(64),
        })
        .expect("a running model accepts a message");
    let stream_id = handle.id.clone();
    println!(
        "  stream {stream_id} sent at {:.1}s",
        began.elapsed().as_secs_f64()
    );

    let sent_at = Instant::now();
    let outcome = tokio::time::timeout(Duration::from_secs(300), handle.join)
        .await
        .expect("an answer, not a hang")
        .expect("the relay did not panic");
    let tokens = sink
        .events()
        .iter()
        .filter(|e| matches!(e, UiEvent::Token { stream, .. } if *stream == stream_id))
        .count();
    println!(
        "  {tokens} token events over {:.1}s; end={:?} finish={:?}",
        sent_at.elapsed().as_secs_f64(),
        outcome.end,
        outcome.finish_reason
    );
    println!("  visible: {:?}", outcome.visible.trim());
    println!("  reasoning: {} chars", outcome.reasoning.chars().count());
    assert_eq!(
        outcome.end,
        StreamEnd::Done(DoneReason::Done),
        "{:?}",
        outcome.end.failure()
    );
    assert!(
        tokens > 1,
        "only {tokens} token events — a relay that buffered would look like this"
    );
    assert!(
        outcome.visible.contains("42"),
        "visible={:?}",
        outcome.visible
    );
    assert!(
        !outcome.visible.contains("<think>"),
        "a marker leaked into the answer pane"
    );
    assert_eq!(
        sink.visible(&stream_id),
        outcome.visible,
        "events and return value agree"
    );
    assert_eq!(chat.inflight(), 0, "a finished stream deregisters itself");

    // `cancel_chat` — the stop button, against a generation long enough that there is something to
    // stop. `cancel` is a *synchronous* command, so on the real IPC path it runs on the webview's
    // main thread, which has no reactor; that is safe today and
    // `chat::tests::sending_without_a_runtime_is_an_error_not_an_abort` is what keeps it safe.
    // What this adds is the other half: that it takes effect on a real stream mid-generation.
    println!("== cancel_chat ==");
    let long = chat
        .send(ChatRequest {
            messages: vec![ChatMessage {
                role: "user".into(),
                content:
                    "Write a detailed essay about the history of the printing press. /no_think"
                        .into(),
            }],
            model: endpoint.model_id.clone(),
            temperature: Some(0.0),
            max_tokens: Some(2048),
        })
        .expect("the model is still running");
    let long_id = long.id.clone();

    // Wait for real text before cancelling. Cancelling before anything arrived would pass whether
    // or not cancellation works, which is the shape of a test that proves nothing.
    let deadline = Instant::now() + Duration::from_secs(180);
    while sink.visible(&long_id).is_empty() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let before_cancel = sink.visible(&long_id).chars().count();
    assert!(
        before_cancel > 0,
        "nothing was generated, so nothing was cancelled"
    );
    assert_eq!(chat.inflight(), 1);

    let asked_at = Instant::now();
    assert!(chat.cancel(&long_id), "there was a stream to cancel");
    let cancelled = tokio::time::timeout(Duration::from_secs(30), long.join)
        .await
        .expect("a cancel takes effect promptly, even mid-generation")
        .expect("the relay did not panic");
    println!(
        "  cancelled after {:.2}s, keeping {} chars already generated",
        asked_at.elapsed().as_secs_f64(),
        cancelled.visible.chars().count()
    );
    assert_eq!(cancelled.end, StreamEnd::Done(DoneReason::Cancelled));
    assert!(
        !cancelled.visible.is_empty(),
        "text that reached the user is kept: an answer half delivered was still half delivered"
    );
    assert_eq!(chat.inflight(), 0, "and nothing is left registered");
    assert!(
        !chat.cancel(&long_id),
        "cancelling a finished stream is false, not an error — the stop button races the last token"
    );

    // `stop_model`, the body of `session::tauri_glue::stop_model`.
    println!("== stop_model ==");
    let llama_pid = endpoint.pid;
    let stopped = supervisor.stop().await.expect("stop works");
    assert_eq!(stopped.state, SessionState::Stopped);
    assert!(
        chat.endpoint().is_none(),
        "chat cannot be aimed at a model that is gone"
    );

    let deadline = Instant::now() + Duration::from_secs(30);
    while pid_alive(llama_pid) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    println!(
        "  llama-server pid {llama_pid} alive after stop: {}",
        pid_alive(llama_pid)
    );
    assert!(
        !pid_alive(llama_pid),
        "llama-server (pid {llama_pid}) SURVIVED the stop and is holding VRAM until reboot"
    );
    println!("whole run: {:.1}s", began.elapsed().as_secs_f64());
}

/// Is this pid a live process? CSV so the pid is a delimited field rather than a substring of a
/// memory figure like "1,532 K" — see the same helper in `live_session.rs`.
fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output()
            .map(|out| String::from_utf8_lossy(&out.stdout).contains(&format!("\"{pid}\"")))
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
