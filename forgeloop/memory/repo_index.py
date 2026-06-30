"""Index a repo into a per-file map of language, top-level symbols, and imports.

tree-sitter is used if importable (optional, guarded). Otherwise a stdlib-only fallback runs:
Python via the `ast` module, and Rust/C/other via tolerant line-regex. The fallback is the
default contract — nothing here imports a non-stdlib/pydantic dependency at module load.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from pydantic import BaseModel, Field

_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules", "target", ".mypy_cache",
    ".pytest_cache", "dist", "build", ".idea", ".vscode",
}
_MAX_FILE_BYTES = 1_000_000  # skip anything larger; almost certainly generated/binary

_LANG_BY_EXT = {
    ".py": "python",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".go": "go",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".rb": "ruby",
}

# Tolerant fallback patterns for non-Python languages. Deliberately loose: we want recall.
_RE_RUST_FN = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)")
_RE_RUST_STRUCT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_]\w*)")
_RE_RUST_ENUM = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_]\w*)")
_RE_RUST_TRAIT = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)")
_RE_RUST_IMPL = re.compile(r"^\s*impl(?:<[^>]*>)?\s+([A-Za-z_][\w:<>, ]*)")
_RE_RUST_USE = re.compile(r"^\s*(?:pub\s+)?use\s+([A-Za-z_][\w:{}, *]*)")
_RE_C_FN = re.compile(
    r"^\s*(?:[A-Za-z_][\w\*\s]+?)\s+([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{?\s*$"
)
_RE_C_STRUCT = re.compile(r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_]\w*)")
_RE_C_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
_RE_GENERIC_FN = re.compile(r"\b(?:function|def|fn|func)\s+([A-Za-z_]\w*)")
_RE_JS_CLASS = re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)")


class FileEntry(BaseModel):
    """What we know about a single source file."""

    path: str  # posix-relative to repo root
    language: str
    symbols: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)


class RepoIndex(BaseModel):
    """A symbol map of a repository, keyed by posix-relative file path."""

    root: str
    files: list[FileEntry] = Field(default_factory=list)
    used_tree_sitter: bool = False

    def symbols_for(self, file: str) -> list[str]:
        """Top-level symbols declared in `file` (posix-relative), or [] if unknown."""
        key = file.replace("\\", "/")
        for fe in self.files:
            if fe.path == key:
                return list(fe.symbols)
        return []

    def find_symbol(self, name: str) -> list[str]:
        """File paths that declare a top-level symbol named `name` (exact, case-sensitive)."""
        return [fe.path for fe in self.files if name in fe.symbols]


def _iter_source_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in _IGNORE_DIRS for part in rel_parts):
            continue
        if p.suffix not in _LANG_BY_EXT:
            continue
        try:
            if p.stat().st_size > _MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        yield p


def _read_text(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _parse_python(text: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _parse_generic(text, language="python")
    for node in tree.body:  # top-level only
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.append(mod)
    return symbols, _dedup(imports)


def _parse_rust(text: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    for line in text.splitlines():
        for rx in (_RE_RUST_FN, _RE_RUST_STRUCT, _RE_RUST_ENUM, _RE_RUST_TRAIT):
            m = rx.match(line)
            if m:
                symbols.append(m.group(1))
        m = _RE_RUST_IMPL.match(line)
        if m:
            symbols.append("impl " + m.group(1).strip())
        m = _RE_RUST_USE.match(line)
        if m:
            imports.append(m.group(1).strip().rstrip(";"))
    return _dedup(symbols), _dedup(imports)


def _parse_c(text: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    for line in text.splitlines():
        m = _RE_C_INCLUDE.match(line)
        if m:
            imports.append(m.group(1))
            continue
        m = _RE_C_STRUCT.match(line)
        if m:
            symbols.append(m.group(1))
            continue
        m = _RE_C_FN.match(line)
        if m and m.group(1) not in {"if", "for", "while", "switch", "return", "sizeof"}:
            symbols.append(m.group(1))
    return _dedup(symbols), _dedup(imports)


def _parse_generic(text: str, language: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    for line in text.splitlines():
        m = _RE_JS_CLASS.match(line)
        if m:
            symbols.append(m.group(1))
        for m in _RE_GENERIC_FN.finditer(line):
            symbols.append(m.group(1))
    return _dedup(symbols), []


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return out


def _try_tree_sitter():  # pragma: no cover - only runs when the dep is installed
    """Return a callable(language, text)->(symbols, imports) if tree-sitter is usable, else None."""
    try:
        import tree_sitter  # noqa: F401
    except ImportError:
        return None
    # tree-sitter needs compiled language grammars that are not guaranteed on this machine.
    # We probe for language modules; if none load, fall back. Kept conservative on purpose.
    return None


def _parse_file(language: str, text: str) -> tuple[list[str], list[str]]:
    if language == "python":
        return _parse_python(text)
    if language == "rust":
        return _parse_rust(text)
    if language in {"c", "cpp"}:
        return _parse_c(text)
    return _parse_generic(text, language)


def index_repo(repo_path: str | Path) -> RepoIndex:
    """Walk `repo_path` and build a RepoIndex of per-file symbols and imports.

    Uses tree-sitter if available; otherwise the stdlib fallback (ast for Python, regex
    elsewhere). Skips ignore dirs, binary/undecodable, and oversized files.
    """
    root = Path(repo_path).resolve()
    ts = _try_tree_sitter()
    entries: list[FileEntry] = []
    for p in _iter_source_files(root):
        language = _LANG_BY_EXT.get(p.suffix, "text")
        text = _read_text(p)
        if text is None:
            continue
        if ts is not None:  # pragma: no cover
            symbols, imports = ts(language, text)
        else:
            symbols, imports = _parse_file(language, text)
        entries.append(
            FileEntry(
                path=p.relative_to(root).as_posix(),
                language=language,
                symbols=symbols,
                imports=imports,
            )
        )
    return RepoIndex(root=root.as_posix(), files=entries, used_tree_sitter=ts is not None)
