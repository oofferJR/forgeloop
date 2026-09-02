/**
 * format.js — the GUI's number formatting, matching `forgeloop/fleet/util.py` exactly.
 *
 * ## Why this file is a port and not a rewrite
 *
 * The desktop app and the CLI describe the same machine. If the window says a model is `17.3 GB`
 * and `forgeloop fleet cache` says `17.28 GiB` for the same file, the user does not conclude that
 * one of them rounds differently — they conclude that ForgeLoop does not know how big the file is,
 * and from then on they check every number it shows. So every convention below is copied from
 * `forgeloop/fleet/util.py`, which is the owner, and the conventions are unusual enough to be worth
 * restating so nobody "fixes" them:
 *
 * - **Binary divisor, SI-looking label.** `fmt_bytes` divides by 1024 and prints `GB`. That is a
 *   stated compromise in util.py's docstring, not an oversight: nvidia-smi, Task Manager and every
 *   GGUF download page report binary quantities, and half of them label them `GB`. A `GB` printed
 *   anywhere in ForgeLoop means 2^30 bytes.
 * - **`?` for unknown, never `0`.** Hardware detection is partial by design. A missing PCIe width
 *   or an unmeasured bandwidth prints `?`, which the reader can act on; `0.0 GB/s` is a lie that
 *   would then feed a feasibility judgement.
 * - **One decimal.** `18.3 GB`, `12.4 tok/s`. Sub-kilobyte byte counts print whole (`512 B`).
 * - **Negatives keep their sign.** The planner formats deficits; a headroom of `-2.1 GB` must not
 *   read as `2.1 GB`.
 *
 * ## The part that is not obvious: rounding
 *
 * Python's `f"{v:.1f}"` rounds half to **even**, on the exact value of the double. JavaScript's
 * `Number.prototype.toFixed` rounds half **up** (the spec says: of the two equally-close integers,
 * "pick the larger n"). They agree on every value except an exact tie — and exact ties are not
 * hypothetical here, because our inputs are integers divided by powers of 1024, which are exactly
 * representable. 1342177280 bytes is exactly 1.25 GB: Python prints `1.2 GB`, `toFixed(1)` prints
 * `1.3 GB`. One byte count, two answers, in the two UIs of the same program.
 *
 * So {@link fixed} does not use `toFixed`. It decomposes the double into an exact rational
 * `M / 2^s` (every finite double is one), scales by a power of ten, and rounds half-to-even in
 * BigInt. That is exact for *every* finite input, not just the common ones, and it is why
 * `tests/test_desktop_format_parity.py` can assert character-for-character agreement with util.py
 * over thousands of generated cases rather than "close enough".
 *
 * ## What is deliberately missing
 *
 * `util.bar()` is not ported. It draws a meter out of eighth-block glyphs because a terminal has no
 * other way to draw one; a window does, and `components.progressLine()` is it. Porting it would
 * give the GUI a second, worse progress bar whose only advantage is that it looks like the
 * terminal's — which is imitating the constraint instead of the design.
 *
 * Every function here is pure and total: no throws, no DOM, no globals. `null`, `undefined`, `NaN`,
 * `Infinity`, booleans and non-numeric junk all funnel to {@link UNKNOWN}.
 */

/** What every formatter prints when it has no number. Matches util.py; never `"0"`, never `"—"`. */
export const UNKNOWN = "?";

/** Unit ladder for {@link bytes}. Binary steps, SI-looking labels — see the module note. */
const BYTE_UNITS = ["B", "KB", "MB", "GB", "TB", "PB", "EB"];

/**
 * Coerce to a finite JS number, or `null`.
 *
 * Mirrors util.py's `_finite`, including its exclusion of booleans: `true` is not `1` for display
 * purposes, and a detector that returned a bool where a float was expected is a bug we would rather
 * see as `?` than as `1.0 GB`. Numeric strings are accepted because JSON from a shell-out is not
 * always typed the way you hope, and rejecting `"4096"` would show `?` for a number we plainly have.
 *
 * @param {unknown} x
 * @returns {number|null}
 */
function finite(x) {
  if (x === null || x === undefined || typeof x === "boolean") return null;
  const v = typeof x === "number" ? x : Number(x);
  return Number.isFinite(v) ? v : null;
}

/**
 * Split a finite double into an exact numerator/denominator pair: `v === Number(m) / 2^s`.
 *
 * Every finite IEEE-754 double is a dyadic rational, so this loop terminates: multiplying by two
 * only increments the exponent and never touches the mantissa, so it is lossless, and after at most
 * 1074 doublings (the subnormal floor) the value is an integer. The bound is asserted rather than
 * assumed — a non-terminating loop in a formatter would hang the whole window, and that is a worse
 * failure than a wrong digit.
 *
 * @param {number} v a finite, non-negative double
 * @returns {{m: bigint, s: number}}
 */
function toDyadic(v) {
  let x = v;
  let s = 0;
  while (!Number.isInteger(x) && s < 1100) {
    x *= 2;
    s += 1;
  }
  // `BigInt(x)` is exact for any integral double, including ones above 2^53: the double IS that
  // integer, and BigInt conversion reads it exactly rather than going through decimal.
  return { m: BigInt(x), s };
}

const TEN = 10n;

/** `10n ** BigInt(n)`, for small n. */
function pow10(n) {
  let out = 1n;
  for (let i = 0; i < n; i += 1) out *= TEN;
  return out;
}

/**
 * Format `v` with exactly `digits` decimal places, rounding half to **even** on the exact value of
 * the double — i.e. what Python's `f"{v:.{digits}f}"` does, which `toFixed` does not.
 *
 * Exported because the same rule has to apply anywhere a screen formats a number that the CLI also
 * formats, and a screen reaching for `toFixed` is how the two drift apart again.
 *
 * @param {number} v a finite double
 * @param {number} digits number of decimal places, >= 0
 * @returns {string} e.g. `"1.2"`, `"-0.0"`, `"1024.0"`
 */
export function fixed(v, digits) {
  const sign = v < 0 || Object.is(v, -0) ? "-" : "";
  const { m, s } = toDyadic(Math.abs(v));

  // value = m / 2^s. We want round_half_even(value * 10^digits) as an integer.
  const num = m * pow10(digits);
  const den = 1n << BigInt(s);
  let q = num / den;
  const r = num % den;
  const twice = r * 2n;
  if (twice > den || (twice === den && (q & 1n) === 1n)) q += 1n;

  if (digits === 0) return sign + q.toString();
  const str = q.toString().padStart(digits + 1, "0");
  const cut = str.length - digits;
  return `${sign}${str.slice(0, cut)}.${str.slice(cut)}`;
}

/**
 * A byte count as `"18.3 GB"`. Binary divisor, SI-looking label, one decimal.
 *
 * Port of `util.fmt_bytes`, including two details that look like bugs and are not:
 *
 * - Sub-kilobyte values print as whole bytes (`"512 B"`, not `"512.0 B"`) — a fractional byte is
 *   nonsense.
 * - The unit is chosen *before* rounding, so 1048575 bytes prints `"1024.0 KB"` rather than
 *   `"1.0 MB"`. util.py does the same thing for the same reason: the ladder step is a property of
 *   the number, and rounding is a property of the display. Changing it here would make the two UIs
 *   disagree on exactly one value in a thousand, which is the worst possible frequency for a bug.
 *
 * @param {unknown} n bytes
 * @param {number} [digits=1]
 * @returns {string}
 */
export function bytes(n, digits = 1) {
  const v = finite(n);
  if (v === null) return UNKNOWN;
  const sign = v < 0 ? "-" : "";
  const abs = Math.abs(v);

  // Unit selection done in exact arithmetic so it cannot disagree with Python's, whose `v /= 1024.0`
  // is itself exact (dividing by a power of two only shifts the exponent).
  const { m, s } = toDyadic(abs);
  let idx = 0;
  while (idx < BYTE_UNITS.length - 1 && m >= 1n << BigInt(s + 10 * idx + 10)) idx += 1;

  if (idx === 0) {
    // Python's `int(v)` truncates toward zero; BigInt division does too, for a positive numerator.
    return `${sign}${(m >> BigInt(s)).toString()} B`;
  }
  const scaled = abs / 2 ** (10 * idx); // exact: a power-of-two divide
  return `${sign}${fixed(scaled, digits)} ${BYTE_UNITS[idx]}`;
}

/**
 * A token rate as `"12.4 tok/s"`. Port of `util.fmt_tps`.
 *
 * util.py's docstring carries a warning that applies with more force in a GUI: this says nothing
 * about whether the number was measured or predicted. The caller must render that separately — see
 * `components.estimatedBadge()`, and `PerfPrediction.basis` on the CLI side, which is `analytic`,
 * `measured` or `learned`. A predicted rate shown as if observed is the failure this repo refuses.
 *
 * @param {unknown} x tokens per second
 * @param {number} [digits=1]
 */
export function tps(x, digits = 1) {
  const v = finite(x);
  if (v === null) return UNKNOWN;
  return `${fixed(v, digits)} tok/s`;
}

/**
 * A **fraction** (0.734) as a percentage (`"73%"`). Port of `util.pct`.
 *
 * Takes a fraction, not an already-multiplied percentage, because the fleet computes ratios
 * everywhere and multiplying at the call site is where off-by-100 bugs breed. The multiply happens
 * here in double arithmetic before rounding — identical to util.py's `v * 100.0`, which matters:
 * rounding the exact rational instead would disagree with the CLI on tie values.
 *
 * @param {unknown} x a fraction in [0, 1]
 * @param {number} [digits=0]
 */
export function pct(x, digits = 0) {
  const v = finite(x);
  if (v === null) return UNKNOWN;
  return `${fixed(v * 100.0, digits)}%`;
}

/**
 * A duration for humans: `"820 ms"`, `"4.2 s"`, `"1m 12s"`, `"2h 5m"`, `"3d 4h"`.
 *
 * Port of `util.human_duration`. Lossy by design — this is display, never arithmetic. Anything
 * under a millisecond collapses to `"<1 ms"` (exactly zero prints `"0 ms"`), and negatives keep
 * their sign so a clock-skew bug shows up as `"-3.0 s"` instead of vanishing.
 *
 * @param {unknown} seconds
 */
export function duration(seconds) {
  const raw = finite(seconds);
  if (raw === null) return UNKNOWN;
  const sign = raw < 0 ? "-" : "";
  const v = Math.abs(raw);
  if (v < 0.001) return v === 0 ? "0 ms" : `${sign}<1 ms`;
  if (v < 1.0) return `${sign}${fixed(v * 1000.0, 0)} ms`;
  if (v < 60.0) return `${sign}${fixed(v, 1)} s`;
  if (v < 3600.0) return `${sign}${Math.floor(v / 60)}m ${Math.trunc(v % 60)}s`;
  if (v < 86400.0) return `${sign}${Math.floor(v / 3600)}h ${Math.trunc((v % 3600) / 60)}m`;
  return `${sign}${Math.floor(v / 86400)}d ${Math.trunc((v % 86400) / 3600)}h`;
}

/**
 * An integer with thousands separators: `1234567` -> `"1,234,567"`. Matches Python's `f"{n:,}"`,
 * which the CLI uses for download counts and request totals.
 *
 * Grouped by hand rather than with `toLocaleString`, deliberately: `toLocaleString` follows the
 * webview's locale, so the same build would print `1,234` for one user and `1.234` for another
 * while the CLI printed `1,234` for both. A number that changes shape by locale is a number two
 * people cannot compare over a screenshot.
 *
 * @param {unknown} n
 */
export function count(n) {
  const v = finite(n);
  if (v === null) return UNKNOWN;
  const sign = v < 0 ? "-" : "";
  const digitsOnly = Math.trunc(Math.abs(v)).toString();
  return sign + digitsOnly.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/**
 * `true` when a value would render as something other than {@link UNKNOWN}.
 *
 * For screens deciding whether to show a field at all versus showing it as `?`. Both are legitimate
 * — a stat tile with nothing to say is better hidden, but a *labelled* value that is missing is
 * information ("we could not measure this") and should stay visible as `?`.
 *
 * @param {unknown} x
 */
export function isKnown(x) {
  return finite(x) !== null;
}

/**
 * An ISO-8601 UTC timestamp (`"2026-08-30T11:22:08Z"`, as the CLI emits) as a local date-time.
 *
 * Local, not UTC: the timestamps a user sees in this window are about *their* machine — when they
 * made a key, when a server last answered — and a window has the user's timezone available where a
 * piped CLI does not. Anything unparseable returns {@link UNKNOWN} rather than `"Invalid Date"`.
 *
 * The rendered string is locale-formatted on purpose (unlike {@link count}): a date is being read
 * by one person on one machine, not compared across screenshots.
 *
 * @param {unknown} iso
 */
export function timestamp(iso) {
  if (typeof iso !== "string" || iso === "") return UNKNOWN;
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return UNKNOWN;
  const d = new Date(t);
  return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
}

/**
 * Shorten a long path for display, keeping the head and the tail: the drive and the filename are
 * what identify a file to a person, and the middle is what makes it not fit.
 *
 * Purely cosmetic, and it must never be what gets copied — `components.copyField()` copies the
 * value it was given, not the elided one. A UI that copies an ellipsis is worse than one that
 * wraps.
 *
 * @param {unknown} p
 * @param {number} [max=52]
 */
export function elidePath(p, max = 52) {
  if (typeof p !== "string" || p === "") return UNKNOWN;
  if (p.length <= max) return p;
  const sep = p.includes("\\") ? "\\" : "/";
  const parts = p.split(sep);
  const tail = parts[parts.length - 1];
  const head = parts.slice(0, 2).join(sep);
  const joined = `${head}${sep}…${sep}${tail}`;
  // If the filename alone blows the budget, elide inside it rather than returning something longer
  // than what we were asked to shorten.
  if (joined.length <= max) return joined;
  const keep = Math.max(8, max - 1);
  return `…${tail.slice(tail.length - keep)}`;
}
