#![forbid(unsafe_code)]

/// The bridge to the ForgeLoop CLI. The only place in this crate that starts a subprocess to ask
/// the fleet a question, and the only place that parses one of its `--json` documents.
pub mod cli;

/// Finding the Python the bridge runs. Its search order is a policed duplicate of
/// `packaging/launcher.py` — see the module docs and `tests/test_packaging.py`.
pub mod python;

/// Masking key-shaped text before it can cross into the window. A mirror of
/// `forgeloop.fleet.keys.redact_keys`, applied by the two types that reach the frontend.
pub mod redact;

/// The `invoke()` surface. Behind the `tauri-app` feature because it is the only part of this crate
/// that names `tauri`, which keeps `cargo test` free of the webview stack.
#[cfg(feature = "tauri-app")]
pub mod commands;

/// Every event the backend pushes at the window, as one typed enum on one channel. Read this
/// first: `session` and `chat` both speak through it and the frontend subscribes to nothing else.
pub mod events;

/// The managed model server — one long-running `forgeloop fleet serve` child, its output streamed
/// as progress, its endpoint polled until it answers, and its whole process tree accountable.
pub mod session;

/// Streaming chat against the gateway, driven from Rust so the API key never enters the webview.
pub mod chat;
