//! Finding the Python that ForgeLoop's CLI will run under.
//!
//! This is the single most likely reason the desktop app fails on somebody else's machine, so it
//! gets a module rather than a helper function. Everything the app can do — every screen, every
//! number on it — is a `forgeloop fleet <something> --json` subprocess, and none of it happens if
//! this module cannot answer one question: *which interpreter*.
//!
//! **The search order is a duplicate, and it is policed.** ForgeLoop already answers this question
//! twice — in [`packaging/launcher.py`] (`VENV_CANDIDATES` / `FALLBACK_COMMANDS`, the executable
//! specification) and in [`packaging/ForgeLoop.cmd`] (the batch file, which must find Python before
//! any Python can run). This is the third copy, and for the same unavoidable reason: a native
//! binary has no interpreter available to ask. `tests/test_packaging.py` reads the two constants
//! below back out of this file with a regex and asserts they equal the Python ones, exactly as it
//! already does for the `.cmd`. Change one, change all three, or the Python suite fails.
//!
//! **Candidates are probed by RUNNING them.** Never by `where python`, and never by trusting a path
//! because it exists. On Windows `where python` succeeds on a machine whose only "python" is the
//! Microsoft Store app-execution alias — a zero-byte stub that opens the Store instead of starting
//! anything — and a launcher that wired that stub in as its interpreter would open the Store every
//! time the user clicked a button. Running the candidate is the only check that distinguishes a
//! working interpreter from a name that resolves. The probe also answers the *next* question for
//! free: what version, and can it see the `forgeloop` package.
//!
//! The honest limit on that, stated rather than papered over: reaching bare `python` on a machine
//! where the alias is the only `python` will still flash the Store once, because the alias reacts to
//! being executed at all. That is why the mirrored order puts `py -3` first — the python.org
//! launcher is a real executable and is never the alias — and it is the same exposure
//! `ForgeLoop.cmd` has carried since Batch 16. Detecting the alias without running it would mean
//! re-implementing Windows' own `PATH` search here, which is a fourth copy of somebody else's
//! logic and precisely the kind of duplication this repository keeps getting bitten by.
//!
//! **What a failure returns.** [`PythonError`], a structured value with a headline, the list of
//! everything that was tried and what happened to it, and a list of [`Remedy`] the UI renders as
//! real instructions. Not a string: a GUI that can only print `"python not found"` has thrown away
//! everything it learned, and the user is left doing the diagnosis the app already did.
//!
//! [`packaging/launcher.py`]: ../../../../packaging/launcher.py
//! [`packaging/ForgeLoop.cmd`]: ../../../../packaging/ForgeLoop.cmd

// clippy::result_large_err — knowingly allowed, with the reason it is normally a real problem
// absent here. [`PythonError`] is large because it carries the whole diagnosis: every candidate
// that was tried, what happened to it, and the remedies. That is the entire value of this module's
// failure path and shrinking it would mean shrinking what the UI can say. The usual cost of a fat
// `Err` is paying for it on a hot path; there is no hot path here — discovery runs once per
// process and is then cached in `cli::INTERPRETER`, so the whole crate constructs at most one of
// these. `cli::CliError` boxes it at the boundary where it *is* stored in a variant beside eight
// others, which is where the cost would actually land.
#![allow(clippy::result_large_err)]

use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde::Serialize;

// =================================================================================================
// The mirrored search order
//
// These two constants are read out of this file by tests/test_packaging.py and compared to
// packaging/launcher.py. Keep them literal: no `concat!`, no computed strings, no reordering
// behind a `cfg`. The test parses source text, and source text is the only thing it can parse.
// =================================================================================================

/// Interpreters to look for INSIDE the checkout, in priority order, as path components relative to
/// the repository root.
///
/// MIRRORS `VENV_CANDIDATES` in `packaging/launcher.py`. The repo's own `.venv` wins because it is
/// the environment ForgeLoop's dependencies were installed into; a system Python that happens to be
/// first on `PATH` would fail at `import pydantic` and the user would get a subprocess that exits 1
/// with a traceback on stderr instead of a window with numbers in it.
///
/// Only the `Scripts\python.exe` layout is listed here, because that is what the Python constant
/// lists and this is a mirror. The POSIX layout lives in [`POSIX_VENV_CANDIDATES`], which is
/// additive and deliberately outside the mirror — see its own note.
pub const VENV_CANDIDATES: &[&[&str]] = &[
    &[".venv", "Scripts", "python.exe"],
    &["venv", "Scripts", "python.exe"],
];

/// Interpreters to look for on `PATH` when the checkout has no virtual environment, in priority
/// order.
///
/// MIRRORS `FALLBACK_COMMANDS` in `packaging/launcher.py`. `py -3` first because the Windows
/// launcher is installed by every python.org installer, resolves to a real interpreter, and is
/// never the Microsoft Store app-execution alias. Bare `python` second because it is what a conda
/// or Store install leaves behind.
pub const FALLBACK_COMMANDS: &[&[&str]] = &[&["py", "-3"], &["python"]];

/// The POSIX venv layout. **Not part of the mirror**, and appended rather than interleaved.
///
/// `packaging/launcher.py` omits these on purpose and says why: its only consumer is a Windows
/// batch file, which cannot execute an ELF binary, and on Linux and macOS the ForgeLoop launcher is
/// `python -m forgeloop.tui.app` — no discovery at all. A desktop binary has no such luxury: it is
/// the process, so it has to find the interpreter on every platform it runs on. Adding these to the
/// mirrored constant would make the cross-check fail for a reason that is not drift, so they live
/// here instead, appended after the mirrored entries (which simply never exist on POSIX).
///
/// macOS and Linux are untested — see the README. This list is what "should work in principle"
/// means concretely.
pub const POSIX_VENV_CANDIDATES: &[&[&str]] =
    &[&[".venv", "bin", "python3"], &["venv", "bin", "python3"]];

/// Extra `PATH` names tried on POSIX only, after [`FALLBACK_COMMANDS`]. Also outside the mirror.
/// `python3` and not `python`, because `python` is already in the mirrored list and on most modern
/// distributions it is either absent or a symlink to the same binary.
pub const POSIX_FALLBACK_COMMANDS: &[&[&str]] = &[&["python3"]];

// =================================================================================================
// Where the checkout is
// =================================================================================================

/// Overrides the repository root. Set this when the app is not sitting inside a checkout — which is
/// every installed build, until a future batch ships an interpreter alongside the binary.
pub const ROOT_ENV_VAR: &str = "FORGELOOP_ROOT";

/// Overrides the interpreter outright. The value is an executable path, or an executable followed
/// by arguments separated by spaces (`py -3` is legal). When it is set, nothing below is searched:
/// the named interpreter is probed, and if the probe fails that is a hard error rather than a
/// reason to go looking elsewhere. A user who names an interpreter has said something specific and
/// silently using a different one would be worse than failing.
pub const PYTHON_ENV_VAR: &str = "FORGELOOP_PYTHON";

/// The file whose presence identifies a ForgeLoop checkout. Chosen because it is the exact module
/// this app runs (`-m forgeloop.cli fleet ...` dispatches into it); a root that has it but is
/// somehow otherwise broken will fail loudly on the first command with a real traceback, which is a
/// better failure than picking a directory that merely looks plausible.
pub const ROOT_MARKER: &[&str] = &["forgeloop", "fleet", "cli.py"];

/// The lowest Python this can drive. The package's own floor; below it the CLI does not import.
pub const MIN_PYTHON: (u32, u32) = (3, 10);

/// How long a single probe may take before it is abandoned. Generous on purpose: a cold
/// `python.exe` on a spinning disk, behind an on-access virus scanner, genuinely takes seconds the
/// first time. The cost of being wrong in the tight direction is an app that reports "no Python" on
/// a machine that has one.
const PROBE_TIMEOUT: Duration = Duration::from_secs(20);

/// The probe program. One line, single-quoted throughout so the argument contains no `"` and
/// Windows command-line quoting has nothing to get wrong.
///
/// `find_spec` and not `import`: it answers "is the package on this interpreter's path" without
/// paying for pydantic and PyYAML, which is the difference between a 0.1 s probe and a 2 s one on
/// an app that probes up to four candidates at startup. The limit is real and is stated in
/// [`Interpreter::sees_forgeloop`]: a checkout that is present but whose dependencies were never
/// installed passes this probe and fails on the first actual command. That failure arrives as a
/// [`crate::cli::CliError::NonZeroExit`] carrying the `ImportError` on stderr, which the UI can
/// render — so it is a diagnosable failure, just a later one.
const PROBE_SOURCE: &str = "import sys,importlib.util;print('FORGELOOP_PROBE|%d|%d|%d'%(sys.version_info[0],sys.version_info[1],1 if importlib.util.find_spec('forgeloop') else 0))";

/// What the probe prints. Matched exactly, so an interpreter that starts, prints a deprecation
/// warning to stdout and exits 0 does not read as a successful probe.
const PROBE_SENTINEL: &str = "FORGELOOP_PROBE|";

// =================================================================================================
// The answer
// =================================================================================================

/// Where a resolved interpreter came from. Not load-bearing for execution; it exists so a support
/// conversation is one line long instead of twenty, and so the About box can say which Python the
/// numbers on screen were computed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InterpreterKind {
    /// Named by [`PYTHON_ENV_VAR`].
    Override,
    /// Found inside the checkout.
    Venv,
    /// Found on `PATH`.
    Path,
}

/// A resolved way to run Python, and everything the probe learned about it.
#[derive(Debug, Clone, Serialize)]
pub struct Interpreter {
    /// The command prefix — `["C:\\...\\python.exe"]` or `["py", "-3"]` — to which the caller
    /// appends `-m forgeloop.cli fleet ...`. A prefix rather than a single path precisely because
    /// `py -3` is two words and a resolver that returned only a path could not express it.
    pub argv: Vec<String>,
    pub kind: InterpreterKind,
    /// Human-readable provenance, e.g. `virtual environment in the checkout (.venv\Scripts\python.exe)`.
    pub detail: String,
    /// `(major, minor)` as the interpreter reported them.
    pub version: (u32, u32),
    /// Could this interpreter *find* the `forgeloop` package, with the checkout on its path?
    ///
    /// True does not mean the CLI will run: `importlib.util.find_spec` locates the package without
    /// importing it, so a checkout whose third-party dependencies were never installed answers true
    /// here and then fails on `import pydantic`. It is the cheap half of the question, and the
    /// expensive half is answered by the first real command.
    pub sees_forgeloop: bool,
    /// The checkout this interpreter will be pointed at.
    pub repo_root: PathBuf,
}

impl Interpreter {
    /// `argv` as a single line, for display and for the remedies. Quoted where a path has a space.
    pub fn command_line(&self) -> String {
        self.argv
            .iter()
            .map(|part| {
                if part.contains(' ') {
                    format!("\"{part}\"")
                } else {
                    part.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// One candidate that was tried, and what happened to it. The UI shows this list verbatim when
/// discovery fails, because "here is everywhere I looked" is the difference between a user who can
/// fix their machine and one who files an issue.
#[derive(Debug, Clone, Serialize)]
pub struct Attempt {
    /// What was run, as a command line.
    pub candidate: String,
    /// `venv`, `path` or `override` — where the candidate came from.
    pub origin: &'static str,
    /// What happened, in words: `ok`, `not present`, `did not start`, `timed out`,
    /// `Python 3.9 is too old`, `cannot see the forgeloop package`.
    pub outcome: String,
    /// Whether this candidate produced a usable interpreter.
    pub usable: bool,
}

/// One thing the user can do about it. `command` is a line they can copy; it is `None` when the
/// remedy is a download rather than a command.
#[derive(Debug, Clone, Serialize)]
pub struct Remedy {
    pub title: String,
    pub detail: String,
    pub command: Option<String>,
}

/// Why there is no interpreter — as a value the UI renders into instructions, never as a string.
///
/// The three kinds are genuinely different situations with different fixes, and collapsing them
/// into one message would hide which one the user is in.
#[derive(Debug, Clone, Serialize)]
pub struct PythonError {
    /// `no_repo_root` | `no_interpreter` | `override_unusable`.
    pub kind: &'static str,
    /// One sentence, safe to put in a heading.
    pub headline: String,
    /// A paragraph explaining what was expected and what was found.
    pub detail: String,
    /// The checkout that was searched, when one was identified at all.
    pub repo_root: Option<String>,
    /// Everything that was tried, in order. Empty when the root was never found.
    pub attempts: Vec<Attempt>,
    /// What to do, most likely first.
    pub remedies: Vec<Remedy>,
}

// =================================================================================================
// Discovery
// =================================================================================================

/// Find the repository root, or explain why not.
///
/// Three sources, in this order:
///
/// 1. **[`ROOT_ENV_VAR`]**, if set. An explicit answer beats every guess, and it is the escape
///    hatch for the installed build that lives in `Program Files` with no checkout above it. A set
///    but wrong value is an error rather than a reason to fall through: the user said where it is.
/// 2. **The executable's own location**, walking up until [`ROOT_MARKER`] is found. This is what
///    works during development (`apps/desktop/src-tauri/target/debug/ForgeLoop.exe` is five levels
///    down) and it is anchored to the binary rather than the working directory for exactly the
///    reason `ForgeLoop.cmd` is anchored to `%~dp0`: a shortcut can set any "Start in" folder it
///    likes, and a program launched from Explorer has no dependable working directory.
/// 3. **The working directory**, walking up. The documented fallback. It exists for one real case —
///    a binary copied out of `target/` and run from inside a checkout, which is what a developer
///    does the first time they try to reproduce a report — and it is last because it is the source
///    that can be wrong without anybody noticing.
pub fn find_repo_root() -> Result<PathBuf, PythonError> {
    if let Some(raw) = non_empty_env(ROOT_ENV_VAR) {
        let root = PathBuf::from(&raw);
        if has_marker(&root) {
            return Ok(absolute(&root));
        }
        return Err(PythonError {
            kind: "no_repo_root",
            headline: format!("{ROOT_ENV_VAR} does not point at a ForgeLoop checkout"),
            detail: format!(
                "{ROOT_ENV_VAR} is set to {raw}, but there is no {} underneath it. ForgeLoop is \
                 not guessing past an explicit setting: unset the variable to let the app search \
                 for itself, or point it at the folder that contains the `forgeloop` package.",
                marker_path()
            ),
            repo_root: Some(raw),
            attempts: Vec::new(),
            remedies: vec![Remedy {
                title: format!("Point {ROOT_ENV_VAR} at the checkout"),
                detail: format!(
                    "It must name the folder that directly contains `{}`.",
                    marker_path()
                ),
                command: Some(format!("set {ROOT_ENV_VAR}=C:\\path\\to\\forgeloop")),
            }],
        });
    }

    let mut searched: Vec<String> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            searched.push(dir.display().to_string());
            if let Some(found) = walk_up_for_marker(dir) {
                return Ok(found);
            }
        }
    }
    if let Ok(cwd) = env::current_dir() {
        searched.push(cwd.display().to_string());
        if let Some(found) = walk_up_for_marker(&cwd) {
            return Ok(found);
        }
    }

    Err(PythonError {
        kind: "no_repo_root",
        headline: "ForgeLoop could not find its own source folder".to_string(),
        detail: format!(
            "The app looks for `{}` in its own folder and every folder above it, then does the \
             same from the folder it was started in. Neither search found one. That normally means \
             the app was installed somewhere on its own, away from the ForgeLoop checkout it needs \
             to run.\n\nSearched upward from: {}",
            marker_path(),
            if searched.is_empty() {
                "(nowhere — the operating system would not say where this program is)".to_string()
            } else {
                searched.join("  and  ")
            }
        ),
        repo_root: None,
        attempts: Vec::new(),
        remedies: vec![
            Remedy {
                title: format!("Tell ForgeLoop where the checkout is with {ROOT_ENV_VAR}"),
                detail: format!(
                    "Set it to the folder that contains `{}`, then start the app again.",
                    marker_path()
                ),
                command: Some(format!("setx {ROOT_ENV_VAR} C:\\path\\to\\forgeloop")),
            },
            Remedy {
                title: "Or run the app from inside the checkout".to_string(),
                detail: "A build under `apps/desktop/src-tauri/target/` finds the checkout on its \
                         own, with nothing to configure."
                    .to_string(),
                command: None,
            },
        ],
    })
}

/// Find an interpreter, or explain why there is none. Runs every candidate it considers.
///
/// The order is [`VENV_CANDIDATES`] (plus [`POSIX_VENV_CANDIDATES`] off Windows), then
/// [`FALLBACK_COMMANDS`] (plus [`POSIX_FALLBACK_COMMANDS`] off Windows). In-checkout beats
/// on-`PATH` unconditionally, matching `packaging/launcher.py` and for its reason: an interpreter
/// sitting next to the source is overwhelmingly likely to be the one the source was installed into.
///
/// A candidate is accepted when it starts, reports at least [`MIN_PYTHON`], and can see the
/// `forgeloop` package. A candidate that starts but fails one of the other two is recorded in
/// [`PythonError::attempts`] with the reason, and shapes the remedies — "you have Python 3.9, it is
/// too old" and "you have Python, it cannot see ForgeLoop" need opposite instructions and the app
/// knows which one it is looking at.
///
/// **This does not diverge from `launcher.py` by probing the venv candidates too.** That is a
/// deliberate difference and worth the seconds: the batch file pays a probe on every launch for a
/// single run and gains nothing on the happy path, while this app discovers once per process and
/// then reuses the answer for every button in the session — and, unlike a console launcher, it has
/// somewhere good to put the failure.
pub fn discover() -> Result<Interpreter, PythonError> {
    let root = find_repo_root()?;
    discover_in(&root)
}

/// [`discover`] against an explicit root. Separated so the unit tests can describe a machine
/// instead of depending on the one they are running on.
pub fn discover_in(root: &Path) -> Result<Interpreter, PythonError> {
    let mut attempts: Vec<Attempt> = Vec::new();

    if let Some(raw) = non_empty_env(PYTHON_ENV_VAR) {
        let argv = split_command(&raw);
        if argv.is_empty() {
            return Err(override_error(root, &raw, "it is blank", &attempts));
        }
        return match probe(&argv, root) {
            Ok(found) => Ok(Interpreter {
                argv,
                kind: InterpreterKind::Override,
                detail: format!("named by {PYTHON_ENV_VAR} ({raw})"),
                version: found.version,
                sees_forgeloop: found.sees_forgeloop,
                repo_root: root.to_path_buf(),
            }),
            Err(why) => {
                attempts.push(Attempt {
                    candidate: raw.clone(),
                    origin: "override",
                    outcome: why.clone(),
                    usable: false,
                });
                Err(override_error(root, &raw, &why, &attempts))
            }
        };
    }

    for parts in venv_candidates() {
        let path = parts
            .iter()
            .fold(root.to_path_buf(), |acc, part| acc.join(part));
        let display = path.display().to_string();
        if !path.is_file() {
            attempts.push(Attempt {
                candidate: display,
                origin: "venv",
                outcome: "not present".to_string(),
                usable: false,
            });
            continue;
        }
        let argv = vec![display.clone()];
        match probe(&argv, root) {
            Ok(found) => {
                attempts.push(Attempt {
                    candidate: display,
                    origin: "venv",
                    outcome: format!("ok — Python {}.{}", found.version.0, found.version.1),
                    usable: true,
                });
                return Ok(Interpreter {
                    argv,
                    kind: InterpreterKind::Venv,
                    detail: format!(
                        "virtual environment in the checkout ({})",
                        parts.join(std::path::MAIN_SEPARATOR_STR)
                    ),
                    version: found.version,
                    sees_forgeloop: found.sees_forgeloop,
                    repo_root: root.to_path_buf(),
                });
            }
            Err(why) => attempts.push(Attempt {
                candidate: display,
                origin: "venv",
                outcome: why,
                usable: false,
            }),
        }
    }

    for command in fallback_commands() {
        let argv: Vec<String> = command.iter().map(|s| (*s).to_string()).collect();
        let display = command.join(" ");
        match probe(&argv, root) {
            Ok(found) => {
                attempts.push(Attempt {
                    candidate: display.clone(),
                    origin: "path",
                    outcome: format!("ok — Python {}.{}", found.version.0, found.version.1),
                    usable: true,
                });
                return Ok(Interpreter {
                    argv,
                    kind: InterpreterKind::Path,
                    detail: format!("{display} on PATH"),
                    version: found.version,
                    sees_forgeloop: found.sees_forgeloop,
                    repo_root: root.to_path_buf(),
                });
            }
            Err(why) => attempts.push(Attempt {
                candidate: display,
                origin: "path",
                outcome: why,
                usable: false,
            }),
        }
    }

    Err(no_interpreter_error(root, attempts))
}

/// The full venv search list for this platform: the mirrored entries first, always.
fn venv_candidates() -> Vec<&'static [&'static str]> {
    let mut all: Vec<&'static [&'static str]> = VENV_CANDIDATES.to_vec();
    if !cfg!(windows) {
        all.extend_from_slice(POSIX_VENV_CANDIDATES);
    }
    all
}

/// The full `PATH` search list for this platform: the mirrored entries first, always.
fn fallback_commands() -> Vec<&'static [&'static str]> {
    let mut all: Vec<&'static [&'static str]> = FALLBACK_COMMANDS.to_vec();
    if !cfg!(windows) {
        all.extend_from_slice(POSIX_FALLBACK_COMMANDS);
    }
    all
}

// =================================================================================================
// The probe
// =================================================================================================

/// What one successful probe learned.
#[derive(Debug, Clone, Copy)]
struct Probed {
    version: (u32, u32),
    sees_forgeloop: bool,
}

/// Run one candidate and decide whether it is usable. `Err` is the human sentence that goes in
/// [`Attempt::outcome`].
///
/// The child is given the checkout on `PYTHONPATH` and the checkout as its working directory, which
/// is what `ForgeLoop.cmd` does and for the same reason: a checkout that was never
/// `pip install -e`-ed still works, so the probe's answer about `forgeloop` is the answer the real
/// command will get. The environment is otherwise scrubbed by [`crate::cli::child_env`] — the probe
/// is a subprocess like any other and gets the same treatment.
fn probe(argv: &[String], root: &Path) -> Result<Probed, String> {
    let Some((program, rest)) = argv.split_first() else {
        return Err("nothing to run".to_string());
    };

    let mut command = Command::new(program);
    command
        .args(rest)
        .arg("-c")
        .arg(PROBE_SOURCE)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command.env_clear();
    for (name, value) in crate::cli::child_env(root) {
        command.env(name, value);
    }
    crate::cli::hide_console(&mut command);

    let output = match crate::cli::run_to_completion(command, PROBE_TIMEOUT) {
        Ok(output) => output,
        Err(crate::cli::RunFailure::Spawn(message)) => {
            // The overwhelmingly common case on Windows is "the file was not found", which for a
            // PATH candidate simply means that name is not installed. Reported as-is: the OS's own
            // sentence is more accurate than anything paraphrased here.
            return Err(format!("did not start ({message})"));
        }
        Err(crate::cli::RunFailure::TimedOut { .. }) => {
            return Err(format!(
                "timed out after {} seconds",
                PROBE_TIMEOUT.as_secs()
            ))
        }
    };

    if !output.status_ok {
        let tail = crate::cli::last_line(&output.stderr);
        return Err(if tail.is_empty() {
            format!("exited with code {}", output.code_text())
        } else {
            format!("exited with code {} — {tail}", output.code_text())
        });
    }

    let Some(line) = output
        .stdout
        .lines()
        .find(|line| line.trim_start().starts_with(PROBE_SENTINEL))
    else {
        // It ran, it exited 0, and it did not print what a Python interpreter running this program
        // would print. That is not an interpreter, whatever else it is.
        return Err("started but did not answer as a Python interpreter".to_string());
    };

    let fields: Vec<&str> = line.trim().split('|').collect();
    if fields.len() != 4 {
        return Err("answered in a shape this app does not understand".to_string());
    }
    let major = fields[1]
        .parse::<u32>()
        .map_err(|_| "unreadable version".to_string())?;
    let minor = fields[2]
        .parse::<u32>()
        .map_err(|_| "unreadable version".to_string())?;
    let sees_forgeloop = fields[3].trim() == "1";

    if (major, minor) < MIN_PYTHON {
        return Err(format!(
            "Python {major}.{minor} is older than the {}.{} ForgeLoop needs",
            MIN_PYTHON.0, MIN_PYTHON.1
        ));
    }
    if !sees_forgeloop {
        return Err(format!(
            "Python {major}.{minor} works, but cannot see the forgeloop package"
        ));
    }

    Ok(Probed {
        version: (major, minor),
        sees_forgeloop,
    })
}

// =================================================================================================
// Building the failure
// =================================================================================================

/// The remedies for "nothing worked", chosen from what the attempts actually showed.
///
/// Three shapes, and they are not interchangeable. A machine where something ran but was too old
/// needs a download; a machine where something ran but could not see the package needs
/// `pip install -e`; a machine where nothing ran at all needs Python. Printing all three every time
/// would be the same as printing none of them.
fn no_interpreter_error(root: &Path, attempts: Vec<Attempt>) -> PythonError {
    let saw_old = attempts.iter().any(|a| a.outcome.contains("older than"));
    let saw_blind = attempts.iter().any(|a| a.outcome.contains("cannot see"));
    let root_display = root.display().to_string();

    let mut remedies: Vec<Remedy> = Vec::new();

    if saw_blind {
        remedies.push(Remedy {
            title: "Install ForgeLoop into the Python you have".to_string(),
            detail: "A Python was found and it works — it just does not have ForgeLoop's \
                     dependencies. Installing the checkout in place fixes it and does not copy \
                     anything."
                .to_string(),
            command: Some(format!("python -m pip install -e \"{root_display}\"")),
        });
        remedies.push(Remedy {
            title: "Or make the virtual environment the app looks for first".to_string(),
            detail: format!(
                "A `.venv` inside {root_display} wins over anything on PATH, which is what keeps \
                 ForgeLoop's dependencies out of your system Python."
            ),
            command: Some(format!(
                "python -m venv \"{root_display}\\.venv\" && \"{root_display}\\.venv\\Scripts\\python.exe\" -m pip install -e \"{root_display}\""
            )),
        });
    }

    if saw_old || !saw_blind {
        remedies.push(Remedy {
            title: format!("Install Python {}.{} or newer", MIN_PYTHON.0, MIN_PYTHON.1),
            detail:
                "From python.org/downloads. Tick \"Add python.exe to PATH\" in the installer — \
                     it is the one checkbox that decides whether this works afterwards."
                    .to_string(),
            command: None,
        });
    }

    remedies.push(Remedy {
        title: format!("Or name the interpreter yourself with {PYTHON_ENV_VAR}"),
        detail: "Set it to the full path of a python.exe that has ForgeLoop installed. Nothing \
                 else is searched when it is set."
            .to_string(),
        command: Some(format!("setx {PYTHON_ENV_VAR} C:\\path\\to\\python.exe")),
    });

    PythonError {
        kind: "no_interpreter",
        headline: "ForgeLoop could not find a Python it can run".to_string(),
        detail: format!(
            "The app looks for a virtual environment inside {root_display} first, then for `py -3` \
             and `python` on PATH, and it checks each one by running it rather than by trusting a \
             name. Every candidate is listed below with what happened to it."
        ),
        repo_root: Some(root_display),
        attempts,
        remedies,
    }
}

fn override_error(root: &Path, raw: &str, why: &str, attempts: &[Attempt]) -> PythonError {
    PythonError {
        kind: "override_unusable",
        headline: format!("{PYTHON_ENV_VAR} names an interpreter that will not run"),
        detail: format!(
            "{PYTHON_ENV_VAR} is set to {raw}, and running it {why}. ForgeLoop does not search past \
             an explicit setting — using a different interpreter than the one you named would be \
             worse than stopping here. Unset the variable to let the app search for itself."
        ),
        repo_root: Some(root.display().to_string()),
        attempts: attempts.to_vec(),
        remedies: vec![
            Remedy {
                title: format!("Correct or clear {PYTHON_ENV_VAR}"),
                detail: "It takes an executable, optionally followed by arguments — `py -3` is \
                         legal, and so is a full path to a python.exe."
                    .to_string(),
                command: Some(format!("set {PYTHON_ENV_VAR}=")),
            },
        ],
    }
}

// =================================================================================================
// Small helpers
// =================================================================================================

fn marker_path() -> String {
    ROOT_MARKER.join("/")
}

fn has_marker(root: &Path) -> bool {
    ROOT_MARKER
        .iter()
        .fold(root.to_path_buf(), |acc, part| acc.join(part))
        .is_file()
}

/// Walk `start` and each of its ancestors looking for [`ROOT_MARKER`]. Returns an absolute path.
fn walk_up_for_marker(start: &Path) -> Option<PathBuf> {
    let mut here = Some(start);
    while let Some(dir) = here {
        if has_marker(dir) {
            return Some(absolute(dir));
        }
        here = dir.parent();
    }
    None
}

/// Best-effort absolute path. `canonicalize` is deliberately not used: on Windows it returns a
/// `\\?\` extended-length path, which is correct, works, and looks like a bug to every user who
/// reads it in an error message.
fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// An environment variable's value, or `None` when it is unset or blank. Blank counts as unset
/// because `set FORGELOOP_PYTHON=` is how a user clears one, and treating that as "an interpreter
/// called empty string" would be a confusing way to fail.
fn non_empty_env(name: &str) -> Option<String> {
    env::var_os(name)
        .map(|value| value.to_string_lossy().trim().to_string())
        .filter(|value| !value.is_empty())
}

/// Split [`PYTHON_ENV_VAR`] into a command and its arguments.
///
/// Whitespace-separated, with no quote handling, and that is a stated limit rather than an
/// oversight: the two shapes this needs to accept are a bare path and `py -3`. A path with a space
/// in it (`C:\Program Files\Python\python.exe`) would be split wrongly here — so it is accepted
/// whole when the value names a file that exists, which is the case that matters and is checkable
/// without writing a shell parser.
fn split_command(raw: &str) -> Vec<String> {
    if Path::new(raw).is_file() {
        return vec![raw.to_string()];
    }
    raw.split_whitespace().map(str::to_string).collect()
}

/// Is this name one the child is allowed to keep? See [`crate::cli::child_env`] for the policy;
/// this is here because the probe and the real calls must not differ about it.
pub(crate) fn is_secretish(name: &OsStr) -> bool {
    let upper = name.to_string_lossy().to_uppercase();
    const MARKERS: &[&str] = &["KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL"];
    MARKERS.iter().any(|marker| upper.contains(marker))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A directory that looks like a checkout, so `find_repo_root` and `discover_in` have something
    /// real to walk. Nothing is executed against it.
    fn fake_checkout(dir: &Path) {
        let marker = ROOT_MARKER
            .iter()
            .fold(dir.to_path_buf(), |acc, part| acc.join(part));
        fs::create_dir_all(marker.parent().expect("marker has a parent")).expect("mkdir");
        fs::write(&marker, b"# fake\n").expect("write marker");
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let base = env::temp_dir().join(format!(
            "forgeloop-desktop-test-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("mkdir temp");
        base
    }

    #[test]
    fn the_mirrored_constants_are_the_ones_the_python_suite_checks() {
        // Not a tautology: it pins the SHAPE the regex in tests/test_packaging.py parses. A change
        // that made these computed rather than literal would still compile and would silently stop
        // being checkable from Python.
        assert_eq!(
            VENV_CANDIDATES,
            &[
                &[".venv", "Scripts", "python.exe"][..],
                &["venv", "Scripts", "python.exe"][..]
            ]
        );
        assert_eq!(FALLBACK_COMMANDS, &[&["py", "-3"][..], &["python"][..]]);
    }

    #[test]
    fn venv_candidates_lead_with_the_mirrored_entries_on_every_platform() {
        let all = venv_candidates();
        assert!(all.len() >= VENV_CANDIDATES.len());
        assert_eq!(&all[..VENV_CANDIDATES.len()], VENV_CANDIDATES);
        let fallbacks = fallback_commands();
        assert_eq!(&fallbacks[..FALLBACK_COMMANDS.len()], FALLBACK_COMMANDS);
    }

    #[test]
    fn the_root_is_found_by_walking_up_from_a_nested_directory() {
        let root = temp_dir("walkup");
        fake_checkout(&root);
        let nested = root
            .join("apps")
            .join("desktop")
            .join("src-tauri")
            .join("target");
        fs::create_dir_all(&nested).expect("mkdir nested");
        assert_eq!(walk_up_for_marker(&nested), Some(root.clone()));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_directory_without_the_marker_is_not_a_checkout() {
        let root = temp_dir("nomarker");
        assert!(walk_up_for_marker(&root).is_none() || has_marker(&root));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_interpreter_that_does_not_exist_is_recorded_rather_than_panicking() {
        let root = temp_dir("missing");
        fake_checkout(&root);
        let argv = vec![root
            .join("definitely-not-an-interpreter.exe")
            .display()
            .to_string()];
        let outcome = probe(&argv, &root).expect_err("a missing file cannot probe");
        assert!(
            outcome.starts_with("did not start"),
            "expected a spawn failure, got {outcome:?}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn secretish_names_are_recognised_case_insensitively() {
        for name in ["ANTHROPIC_API_KEY", "hf_token", "My_Secret", "DB_PASSWORD"] {
            assert!(
                is_secretish(OsStr::new(name)),
                "{name} should be secret-ish"
            );
        }
        for name in ["FORGELOOP_HOME", "PATH", "HF_HOME", "FORGELOOP_OFFLINE"] {
            assert!(!is_secretish(OsStr::new(name)), "{name} is not a secret");
        }
    }

    #[test]
    fn a_path_with_a_space_survives_the_override_split() {
        // `split_whitespace` would cut this in half; the file-exists check is what saves it.
        let root = temp_dir("space");
        let dir = root.join("Program Files");
        fs::create_dir_all(&dir).expect("mkdir");
        let exe = dir.join("python.exe");
        fs::write(&exe, b"not really").expect("write");
        assert_eq!(
            split_command(&exe.display().to_string()),
            vec![exe.display().to_string()]
        );
        assert_eq!(
            split_command("py -3"),
            vec!["py".to_string(), "-3".to_string()]
        );
        let _ = fs::remove_dir_all(&root);
    }
}
