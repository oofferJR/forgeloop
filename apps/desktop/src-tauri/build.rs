//! Tauri's build step, run **only** when the `tauri-app` feature is on.
//!
//! `tauri_build::build()` reads `tauri.conf.json`, validates the capability files, resolves the
//! ACL, and on Windows compiles a resource file (icon, version info, manifest) into the binary. All
//! of that is required by the application binary and by none of the library's tests — and the
//! library is built without Tauri on purpose, so `cargo test` exercises the bridge without pulling
//! in a webview stack. Running the build step unconditionally would drag that requirement, and its
//! icon-must-exist check, into every plain `cargo test`.
//!
//! `CARGO_FEATURE_TAURI_APP` is set by Cargo for any build where the feature is enabled; there is
//! no `cfg!` available to a build script, so the environment variable is the mechanism.

fn main() {
    if std::env::var_os("CARGO_FEATURE_TAURI_APP").is_some() {
        tauri_build::build();
    }
}
