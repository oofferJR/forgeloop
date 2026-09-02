//! Masking anything key-shaped before it can reach the window.
//!
//! # Why this module exists, and what it is defending against
//!
//! Exactly one document in ForgeLoop carries a plaintext API key: `fleet key new --json`, whose
//! `key` field is readable once because the keystore holds a SHA-256 digest and nothing can print
//! it again. The desktop app reads that document in [`crate::cli::key_new`], puts the plaintext in
//! a [`crate::cli::MintedKey`] whose hand-written `Debug` renders `<redacted>`, and hands it to the
//! one screen that is supposed to show it.
//!
//! That is the happy path, and it was the only path anybody had looked at. The leak is on the
//! **failure** path, and it is the shape this repository keeps getting bitten by — a redactor that
//! covers the case it was written for while a second caller walks straight past it:
//!
//! * `run_json_with` reports a command whose stdout would not parse as `CliError::NotJson`, and
//!   that variant carries `stdout_head` — *the beginning of whatever the command actually printed*.
//!   For `key new` that text is the document, and the document is the key. All it takes is one
//!   library on the interpreter's path writing a deprecation warning to stdout.
//! * `connect.js`'s `mintErrorNotice` already knew this. It is the one place in the frontend that
//!   withholds the technical detail, and its comment names the correct fix: *"redact `stdout_head`
//!   for the `key new` invocation in `cli.rs`, using the same shape-based pattern the Python
//!   package already publishes as `forgeloop.fleet.keys.BARE_KEY_RE`."*
//! * But the Run screen never goes through `mintErrorNotice`. `ModelSupervisor::start` mints the
//!   session's key itself, and on failure it wrote `format!("{err:?}")` — the whole `CliError`,
//!   derived `Debug`, `stdout_head` and all — into an `ErrorPayload` detail, which `run.js` renders
//!   into a **copy field** behind a disclosure. The frontend's careful withholding protected one of
//!   the two callers.
//!
//! So the masking belongs here: below both callers, applied by the two types that actually cross
//! the IPC boundary ([`crate::cli::CliError`] and [`crate::events::ErrorPayload`]), where a third
//! caller cannot forget it.
//!
//! # Where the two types differ, stated rather than left even
//!
//! [`crate::cli::CliError`]'s free-text fields are [`crate::cli::Masked`], which masks on
//! conversion. That is a guarantee of the *type*: a variant built anywhere, by anyone, including
//! `commands.rs`'s hand-built `Spawn`, cannot hold an unmasked key. It was checked against a real
//! minted key — with the masking applied only inside `run_json_with`, a hand-built `NotJson` handed
//! the key straight back out of `serde_json::to_string`; with `Masked` it does not, and the old
//! code no longer compiles.
//!
//! [`crate::events::ErrorPayload`] masks in `new` and `with_detail` instead, which is weaker: its
//! fields are `pub`, so a struct literal would bypass it. There is no such literal in this crate
//! (every construction goes through those two functions) and the same newtype would ripple through
//! `SessionSnapshot` and a dozen `assert_eq!(error.message, "…")` comparisons for a smaller gain.
//! That is a trade, and this is where it is written down rather than assumed.
//!
//! # The pattern is a mirror, and it is policed
//!
//! [`redact_keys`] is `forgeloop.fleet.keys.redact_keys` — the same function, the same pattern
//! (`KEYISH_RE`), the same replacement ([`KEY_REDACTION`]). The broad pattern and not the strict
//! `BARE_KEY_RE`, for `redact_keys`'s own stated reason: this is a log scrubber's question ("could
//! this be a key? then do not print it"), not an identity test, and over-redaction in an error
//! detail costs a reader nothing. `tests/test_desktop_shell.py` reads the constants below back out
//! of this file and compares them to `forgeloop/fleet/keys.py`, the same way `tests/test_packaging.py`
//! polices the interpreter search order — a copy in this repository gets an executable check or it
//! does not get to exist.
//!
//! Hand-rolled rather than a `regex` dependency. The pattern is four rules long, this crate keeps a
//! deliberately small dependency list, and a scanner that can be read in one screen is easier to
//! compare against the Python than a second regex dialect would be.
//!
//! # What this does not do
//!
//! It cannot recognise a key that has been truncated, re-encoded or split across a chunk boundary,
//! and no pattern can — `keys.py` says the same thing about its own. Shape matching is the last
//! line, not the first: the first is that the plaintext exists in exactly one struct in this
//! process, is never serialised into an event, and is never written to a file. This module exists
//! so that a mistake in that discipline is a masked string rather than a credential in a screenshot.

/// What a masked key is replaced with. Mirrors `KEY_REDACTION` in `forgeloop/fleet/keys.py`; keeps
/// the `fl-` so a reader can tell a ForgeLoop key was removed rather than some other token.
pub const KEY_REDACTION: &str = "fl-<redacted>";

/// The separators that can follow `fl`. Mirrors the `[-_]` in `KEYISH_RE`. `fl_` is there because
/// `generate` will never emit it but a hand-edited key file or a tool that normalised a hyphen
/// might, and one more harmless mask is cheaper than one unmasked key.
const KEYISH_SEPARATORS: &[char] = &['-', '_'];

/// How many token characters must follow the separator. Mirrors the `{6,}` in `KEYISH_RE` — six and
/// not `BARE_KEY_RE`'s thirty-two, because a *short* key minted by an injected `rng` is exactly what
/// a scripted deployment produces, and this is the scrubber's question rather than the identity
/// test's.
const KEYISH_MIN_CHARS: usize = 6;

/// Is `c` a character `KEYISH_RE`'s trailing class accepts (`[A-Za-z0-9_\-]`)?
fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Is `c` a regex word character, for the `\b` at the front of the pattern?
///
/// ASCII-only, matching Python's `re` on a `str` closely enough for the one thing it decides here:
/// `-` and whitespace are non-word (so `id=fl-abcdef` and `foo-fl-abcdef` both match at `fl`),
/// while `_` and letters are word characters (so `xfl-abcdef` and `a_fl-abcdef` do not).
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Mask anything key-shaped in `text`. The one masker on this side of the boundary.
///
/// Returns `text` unchanged — without allocating a copy of the scanned string beyond the result —
/// when there is nothing to mask, which is every call on every path but a failing one.
pub fn redact_keys(text: &str) -> String {
    // The overwhelmingly common case, checked before the character walk: no `fl` at all.
    if !text.contains("fl") {
        return text.to_string();
    }

    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == 'f'
            && chars.get(i + 1) == Some(&'l')
            && chars
                .get(i + 2)
                .is_some_and(|c| KEYISH_SEPARATORS.contains(c))
            // The `\b`: the character before `f` must not be a word character.
            && (i == 0 || !is_word_char(chars[i - 1]))
        {
            let mut end = i + 3;
            while end < chars.len() && is_token_char(chars[end]) {
                end += 1;
            }
            if end - (i + 3) >= KEYISH_MIN_CHARS {
                out.push_str(KEY_REDACTION);
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// [`redact_keys`] over a whole JSON document, structurally.
///
/// A refusal document is a `serde_json::Value` and the key could be anywhere in it — a `key` field,
/// an `error` sentence quoting a label the keystore rejected *for being a pasted key*
/// (`KeyStore.create` refuses one, and its message names what it refused). Walking the value rather
/// than re-serialising and re-parsing keeps the document's shape exactly as the CLI wrote it.
pub fn redact_value(value: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::String(text) => Value::String(redact_keys(&text)),
        Value::Array(items) => Value::Array(items.into_iter().map(redact_value).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(name, item)| (name, redact_value(item)))
                .collect(),
        ),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key the way `secrets.token_urlsafe(32)` produces one: `fl-` and 43 token characters.
    const REAL_KEY: &str = "fl-Zx8Qw2LmP0aTvB7nRcYuKj1EdHsGiF4oWqA6XyNzM3U";

    #[test]
    fn a_real_key_is_masked_wherever_it_appears() {
        let text = format!("  \"key\": \"{REAL_KEY}\",\n  \"warning\": \"once only\"");
        let out = redact_keys(&text);
        assert!(!out.contains(REAL_KEY), "the key survived: {out}");
        assert!(
            out.contains(KEY_REDACTION),
            "and it must say one was removed"
        );
        assert!(out.contains("\"warning\""), "the rest of the text is kept");
    }

    #[test]
    fn the_json_document_key_new_prints_is_masked_field_and_all() {
        // The exact shape of `_key_new`'s `--json` document, which is the one thing in ForgeLoop
        // that carries a credential and therefore the one thing this must never let through.
        let document = format!(
            r#"{{"command":"key","ok":true,"action":"new","key_id":"e4b51a51ce37","key":"{REAL_KEY}"}}"#
        );
        let masked = redact_keys(&document);
        assert!(!masked.contains(REAL_KEY));
        // The public id is 12 hex characters with no `fl-`, and it must keep working: it is what
        // `key revoke` takes and what an error message names.
        assert!(
            masked.contains("e4b51a51ce37"),
            "the public id is not a key"
        );
    }

    #[test]
    fn a_value_is_masked_at_every_depth() {
        let document: serde_json::Value = serde_json::from_str(&format!(
            r#"{{"ok":false,"error":"that label looks like a key: {REAL_KEY}","notes":["{REAL_KEY}"]}}"#
        ))
        .expect("valid json");
        let masked = redact_value(document).to_string();
        assert!(!masked.contains(REAL_KEY), "leaked: {masked}");
        assert_eq!(
            masked.matches(KEY_REDACTION).count(),
            2,
            "both the sentence and the array element: {masked}"
        );
    }

    #[test]
    fn ordinary_prose_and_paths_are_left_alone() {
        for text in [
            "forgeloop fleet key list",
            "the fleet could not start",
            "C:\\Users\\jaabi\\Downloads\\forgeloop\\.venv\\Scripts\\python.exe",
            "no key with id e4b51a51ce37",
            // Under the 6-character floor.
            "fl-abc",
            // `\b` fails: the character before `fl` is a word character.
            "awful-configuration",
            "a_fl-abcdefghij",
        ] {
            assert_eq!(redact_keys(text), text, "over-masked: {text}");
        }
    }

    #[test]
    fn the_scrubber_floor_is_six_not_thirty_two() {
        // `BARE_KEY_RE`'s floor would let a short test-minted key through; `KEYISH_RE`'s does not,
        // and this is the difference the two patterns exist to express.
        assert_eq!(redact_keys("fl-abcdef"), KEY_REDACTION);
        assert_eq!(redact_keys("fl_abcdef"), KEY_REDACTION);
    }

    #[test]
    fn masking_does_not_split_a_multi_byte_character() {
        let text = format!("modèle — {REAL_KEY} — fin");
        let out = redact_keys(&text);
        assert!(out.starts_with("modèle — "), "{out}");
        assert!(out.ends_with(" — fin"), "{out}");
        assert!(!out.contains(REAL_KEY));
    }

    #[test]
    fn two_keys_on_one_line_both_go() {
        let out = redact_keys(&format!("old={REAL_KEY} new={REAL_KEY}"));
        assert_eq!(out, format!("old={KEY_REDACTION} new={KEY_REDACTION}"));
    }
}
