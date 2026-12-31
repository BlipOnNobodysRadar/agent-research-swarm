"""Sandboxed, read-only local codebase inspection tools for `agent-research-swarm audit`.

Zero external dependencies (stdlib only). Provides four core code-auditing tools plus
optional git-diff inspection, all strictly confined to the target directory with
automatic secret-file blocking, binary detection, and exact 1-indexed line tracking:

  - `list_code_files`: list non-ignored, non-secret source files with line counts & sizes
  - `read_code_file`: read exact 1-indexed line ranges with SHA-256 & chunk pagination
  - `search_code`: fast literal/regex search across source files with context lines
  - `get_code_outline`: Python AST + multi-language symbol/route outline extractor
  - `read_git_diff` (optional): read-only diff viewer scoped to non-secret target files

All code outputs are wrapped in explicit `<LOCAL_CODE_*>` untrusted-data envelopes so
comments, strings, or test fixtures inside an audited codebase cannot hijack auditors.
"""
from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MAX_FILE_BYTES = 2_000_000  # 2 MB safety ceiling for listing/search/outline
DEFAULT_READ_MAX_LINES = 250
MAX_READ_LINES = 600
DEFAULT_READ_MAX_CHARS = 24_000
MAX_READ_CHARS = 48_000
MIN_READ_CHARS = 2_000
DEFAULT_MANIFEST_MAX_FILES = 250

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        ".svelte-kit",
        "dist",
        "build",
        "target",
        "out",
        "coverage",
        ".coverage",
        ".eggs",
        ".idea",
        ".vscode",
        ".gradle",
        "Pods",
        "local_runs",
        "runs",
        ".cache",
        "site-packages",
        "Binaries",
        "Intermediate",
        "DerivedDataCache",
        "Saved",
        "worktrees",
        "staging",
    }
)

DEFAULT_IGNORE_DIR_SUFFIXES: tuple[str, ...] = (".egg-info", ".dist-info")

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".psd",
        ".mp3", ".mp4", ".wav", ".ogg", ".flac", ".webm", ".mov", ".avi", ".mkv",
        ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".exe", ".dll", ".so", ".dylib", ".pyd", ".whl", ".egg", ".pyc", ".pyo",
        ".class", ".jar", ".apk", ".aab", ".ipa", ".o", ".obj", ".lib", ".a", ".pdb",
        ".bin", ".dat", ".db", ".sqlite", ".sqlite3", ".parquet", ".arrow", ".feather",
        ".pt", ".pth", ".ckpt", ".safetensors", ".gguf", ".onnx", ".npy", ".npz",
        ".h5", ".hdf5", ".pkl", ".pickle", ".woff", ".woff2", ".ttf", ".otf", ".eot",
        ".blend", ".fbx", ".glb", ".gltf", ".uasset", ".umap", ".pak", ".wasm",
    }
)

# Secret templates that are safe to inspect (never hold real credentials)
SAFE_ENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        ".env.schema",
    }
)

SECRET_BASENAME_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.ppk",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    "*.secret",
    "*.secrets",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "id_ecdsa",
    "id_ecdsa.*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "_netrc",
    ".git-credentials",
    "htpasswd",
    ".htpasswd",
    "*credentials*.json",
    "*service-account*.json",
    "*service_account*.json",
    "*token*.json",
    "kubeconfig",
    "*.kubeconfig",
    "terraform.tfvars",
    "*.tfvars",
    "*.tfstate",
    "*.tfstate.*",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "secrets.toml",
    "secrets.env",
)

SECRET_REL_SUBPATHS: tuple[str, ...] = (
    ".aws/credentials",
    ".aws/config",
    ".docker/config.json",
)


def is_secret_path(rel_posix: str) -> bool:
    """Return True if a repo-relative path looks like a secret/credential file."""
    clean = (rel_posix or "").replace("\\", "/").strip("/")
    if not clean:
        return False
    clean_low = clean.lower()
    for sub in SECRET_REL_SUBPATHS:
        if clean_low == sub or clean_low.endswith("/" + sub):
            return True
    parts = [p for p in clean.split("/") if p]
    for seg in parts:
        low = seg.lower()
        if low in SAFE_ENV_TEMPLATES:
            continue
        for pat in SECRET_BASENAME_GLOBS:
            if fnmatch.fnmatchcase(low, pat):
                return True
    return False


def is_ignored_dir_name(name: str) -> bool:
    if name in DEFAULT_IGNORE_DIRS:
        return True
    low = name.lower()
    return any(low.endswith(sfx) for sfx in DEFAULT_IGNORE_DIR_SUFFIXES)


def is_ignored_rel_path(rel_posix: str) -> bool:
    clean = (rel_posix or "").replace("\\", "/").strip("/")
    if not clean:
        return False
    parts = [p for p in clean.split("/") if p]
    # Check directory segments (and final segment if it is a known ignored dir)
    return any(is_ignored_dir_name(seg) for seg in parts)


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    pat = (pattern or "").replace("\\", "/").strip()
    while pat.startswith("./"):
        pat = pat[2:]
    pat = pat.lstrip("/")
    i = 0
    n = len(pat)
    out: list[str] = ["^"]
    while i < n:
        if pat.startswith("/**/", i):
            out.append("(?:/|/.+/)")
            i += 4
        elif i == 0 and pat.startswith("**/", i):
            out.append("(?:.+/)?")
            i += 3
        elif pat.startswith("/**", i) and i + 3 == n:
            out.append("(?:/.*)?")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out), re.IGNORECASE)


def match_rel_glob(rel_posix: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob supporting `*`, `?`, and `**`."""
    rel = (rel_posix or "").replace("\\", "/").strip("/")
    pat = (pattern or "").replace("\\", "/").strip()
    while pat.startswith("./"):
        pat = pat[2:]
    pat = pat.lstrip("/")
    if not pat:
        return True
    rx = _glob_to_regex(pat)
    if rx.match(rel):
        return True
    if "/" not in pat:
        basename = rel.rsplit("/", 1)[-1]
        if rx.match(basename):
            return True
    return False


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
        if b"\x00" in head:
            return True
    except OSError:
        return True
    return False


def _count_lines_fast(path: Path) -> int:
    try:
        data = path.read_bytes()
    except OSError:
        return 0
    if not data:
        return 0
    count = data.count(b"\n")
    return count if data.endswith(b"\n") else count + 1


def _wrap_code_output(tag: str, attrs: dict[str, Any], body: str) -> str:
    attr_parts = [
        f'{k}="{str(v).replace(chr(34), chr(39)).replace("<", "").replace(">", "")}"'
        for k, v in attrs.items()
    ]
    attr_s = (" " + " ".join(attr_parts)) if attr_parts else ""
    safe_body = re.sub(rf"</{re.escape(tag)}\s*>", f"</{tag}_ESCAPED>", body, flags=re.IGNORECASE)
    return f"<{tag}{attr_s}>\n{safe_body}\n</{tag}>"


@dataclass(frozen=True)
class CodeFileInfo:
    rel_path: str
    size_bytes: int
    lines: int
    ext: str


@dataclass
class CodebaseContext:
    """Immutable-root, read-only local codebase view for parallel code-audit agents."""

    target_path: Path
    include_globs: tuple[str, ...] = ()
    exclude_globs: tuple[str, ...] = ()
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    git_diff_ref: str = ""
    repo_root: Path = field(init=False)
    single_file_rel: str | None = field(init=False, default=None)
    _lock: threading.Lock = field(init=False, repr=False, default_factory=threading.Lock)
    _cached_files: list[CodeFileInfo] | None = field(init=False, repr=False, default=None)
    _is_git_repo_cache: bool | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        resolved = Path(self.target_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Audit target does not exist: {resolved}")
        self.target_path = resolved
        if resolved.is_file():
            self.repo_root = resolved.parent
            self.single_file_rel = resolved.name
        else:
            self.repo_root = resolved
            self.single_file_rel = None
        self.include_globs = tuple(str(g).strip() for g in self.include_globs if str(g).strip())
        self.exclude_globs = tuple(str(g).strip() for g in self.exclude_globs if str(g).strip())
        self.git_diff_ref = str(self.git_diff_ref or "").strip()

    @property
    def display_name(self) -> str:
        return self.target_path.name or str(self.target_path)

    def is_git_repo(self) -> bool:
        if self._is_git_repo_cache is not None:
            return self._is_git_repo_cache
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.repo_root), "rev-parse", "--is-inside-work-tree"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
                check=False,
            )
            self._is_git_repo_cache = proc.returncode == 0 and proc.stdout.decode("utf-8", errors="ignore").strip().lower() == "true"
        except Exception:
            self._is_git_repo_cache = False
        return self._is_git_repo_cache

    def _matches_scope(self, rel_posix: str, *, enforce_include: bool = True) -> bool:
        if self.single_file_rel is not None:
            return rel_posix.lower() == self.single_file_rel.lower()
        if is_secret_path(rel_posix):
            return False
        if any(match_rel_glob(rel_posix, g) for g in self.exclude_globs):
            return False
        if enforce_include and self.include_globs:
            return any(match_rel_glob(rel_posix, g) for g in self.include_globs)
        return True

    def resolve_safe_path(
        self,
        raw_path: str,
        *,
        allow_dir: bool = False,
        enforce_include: bool = False,
    ) -> tuple[Path, str]:
        """Resolve a user/model-supplied path strictly within `self.repo_root`."""
        s = str(raw_path or "").strip()
        if "\x00" in s:
            raise ValueError("PATH_INVALID: NUL byte in path.")

        if not s or s in {".", "./", ".\\"}:
            if not allow_dir:
                raise ValueError("PATH_INVALID: Empty file path.")
            return self.repo_root, ""

        norm = s.replace("\\", "/")
        # Reject UNC / network paths explicitly
        if norm.startswith("//"):
            raise ValueError(f"PATH_OUTSIDE_TARGET: UNC/network path blocked: {raw_path!r}")

        cand_path = Path(s)
        if cand_path.is_absolute():
            # Allow only if absolute path resolves cleanly inside repo_root (e.g. model copied full path)
            try:
                resolved = cand_path.resolve()
            except OSError as exc:
                raise ValueError(f"PATH_INVALID: {exc}") from exc
            if not resolved.is_relative_to(self.repo_root):
                if norm.startswith("/") and not re.match(r"^[A-Za-z]:", norm):
                    resolved_rel = (self.repo_root / norm.lstrip("/")).resolve()
                    if resolved_rel.is_relative_to(self.repo_root) and resolved_rel.exists():
                        resolved = resolved_rel
                    else:
                        raise ValueError(f"PATH_OUTSIDE_TARGET: {raw_path!r} escapes {self.repo_root}")
                else:
                    raise ValueError(f"PATH_OUTSIDE_TARGET: {raw_path!r} escapes {self.repo_root}")
        elif norm.startswith("/") and not re.match(r"^[A-Za-z]:", norm):
            # Windows treats '/etc/passwd' as drive-relative (is_absolute()==False).
            # Only accept a leading '/' if it maps to an existing file/dir strictly inside repo_root.
            try:
                resolved_rel = (self.repo_root / norm.lstrip("/")).resolve()
            except OSError as exc:
                raise ValueError(f"PATH_INVALID: {exc}") from exc
            if resolved_rel.is_relative_to(self.repo_root) and resolved_rel.exists():
                resolved = resolved_rel
            else:
                raise ValueError(f"PATH_OUTSIDE_TARGET: {raw_path!r} escapes {self.repo_root}")
        else:
            while norm.startswith("./"):
                norm = norm[2:]
            try:
                resolved = (self.repo_root / norm).resolve()
            except OSError as exc:
                raise ValueError(f"PATH_INVALID: {exc}") from exc
            if not resolved.is_relative_to(self.repo_root):
                raise ValueError(f"PATH_OUTSIDE_TARGET: {raw_path!r} escapes {self.repo_root}")

        rel_posix = "" if resolved == self.repo_root else resolved.relative_to(self.repo_root).as_posix()

        if rel_posix and is_secret_path(rel_posix):
            raise ValueError(f"SECRET_BLOCKED: Refusing to access sensitive file {rel_posix!r}.")
        if rel_posix and is_ignored_rel_path(rel_posix):
            # Allow only if explicitly matched by --include
            if not (self.include_globs and any(match_rel_glob(rel_posix, g) for g in self.include_globs)):
                raise ValueError(f"IGNORED_PATH: Path {rel_posix!r} is inside an ignored build/cache/venv directory.")
        if rel_posix and any(match_rel_glob(rel_posix, g) for g in self.exclude_globs):
            raise ValueError(f"EXCLUDED_PATH: Path {rel_posix!r} matches --exclude filter.")
        if self.single_file_rel is not None and rel_posix and rel_posix.lower() != self.single_file_rel.lower():
            raise ValueError(f"PATH_OUTSIDE_TARGET: Single-file audit scoped strictly to {self.single_file_rel!r}.")
        if enforce_include and rel_posix and self.include_globs and not any(match_rel_glob(rel_posix, g) for g in self.include_globs):
            raise ValueError(f"OUTSIDE_INCLUDE_SCOPE: Path {rel_posix!r} does not match --include filters.")

        if not resolved.exists():
            raise FileNotFoundError(f"NOT_FOUND: {rel_posix or '.'} does not exist.")
        if resolved.is_dir() and not allow_dir:
            raise ValueError(f"IS_DIRECTORY: {rel_posix or '.'} is a directory; use list_code_files instead.")
        return resolved, rel_posix

    def scan_files(self, *, refresh: bool = False) -> list[CodeFileInfo]:
        """Return sorted inventory of readable, non-secret, non-binary source files."""
        with self._lock:
            if self._cached_files is not None and not refresh:
                return list(self._cached_files)

            found: list[CodeFileInfo] = []
            if self.single_file_rel is not None:
                p = self.target_path
                if not is_secret_path(self.single_file_rel) and not _is_binary_file(p):
                    st_sz = p.stat().st_size
                    if st_sz <= self.max_file_bytes:
                        found.append(
                            CodeFileInfo(
                                rel_path=self.single_file_rel,
                                size_bytes=st_sz,
                                lines=_count_lines_fast(p),
                                ext=(p.suffix.lower() or "(no-ext)"),
                            )
                        )
            else:
                for root_str, dirs, files in os.walk(self.repo_root, topdown=True, followlinks=False):
                    root_p = Path(root_str)
                    # Prune ignored directories and symlinks escaping repo_root in-place
                    kept_dirs: list[str] = []
                    for d in sorted(dirs):
                        if is_ignored_dir_name(d):
                            continue
                        dp = root_p / d
                        if dp.is_symlink():
                            try:
                                if not dp.resolve().is_relative_to(self.repo_root):
                                    continue
                            except OSError:
                                continue
                        kept_dirs.append(d)
                    dirs[:] = kept_dirs

                    for fname in sorted(files):
                        fp = root_p / fname
                        if fp.is_symlink():
                            try:
                                if not fp.resolve().is_relative_to(self.repo_root):
                                    continue
                            except OSError:
                                continue
                        try:
                            rel_posix = fp.relative_to(self.repo_root).as_posix()
                        except ValueError:
                            continue
                        if not self._matches_scope(rel_posix, enforce_include=True):
                            continue
                        try:
                            st = fp.stat()
                        except OSError:
                            continue
                        if st.st_size > self.max_file_bytes:
                            continue
                        if _is_binary_file(fp):
                            continue
                        found.append(
                            CodeFileInfo(
                                rel_path=rel_posix,
                                size_bytes=st.st_size,
                                lines=_count_lines_fast(fp),
                                ext=(fp.suffix.lower() or "(no-ext)"),
                            )
                        )

            found.sort(key=lambda info: info.rel_path.lower())
            self._cached_files = found
            return list(found)


# ---------------------------------------------------------------------------
# Git Diff Helper (read-only, flag-injection safe, secret-filtered)
# ---------------------------------------------------------------------------
def _validate_git_ref(ref: str) -> str:
    clean = str(ref or "").strip()
    if not clean:
        return "working"
    if clean.startswith("-"):
        raise ValueError(f"INVALID_GIT_REF: git ref cannot start with '-': {clean!r}")
    if any(ch in clean for ch in ("\x00", "\n", "\r")):
        raise ValueError("INVALID_GIT_REF: control character in git ref.")
    return clean


def _run_git_cmd(repo_root: Path, git_args: list[str], *, timeout: float = 15.0) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["GIT_PAGER"] = "cat"
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", "-C", str(repo_root), *git_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        env=env,
        check=False,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def get_git_changed_files(ctx: CodebaseContext) -> list[str]:
    """Return non-secret repo-relative paths changed relative to `ctx.git_diff_ref`."""
    if not ctx.git_diff_ref or not ctx.is_git_repo():
        return []
    ref = _validate_git_ref(ctx.git_diff_ref)
    changed: list[str] = []
    if ref.lower() == "working":
        rc, out, _ = _run_git_cmd(ctx.repo_root, ["status", "--porcelain", "-uall"])
        if rc == 0:
            for ln in out.splitlines():
                if len(ln) < 4:
                    continue
                raw_p = ln[3:].strip()
                if " -> " in raw_p:
                    raw_p = raw_p.split(" -> ", 1)[1].strip()
                raw_p = raw_p.strip('"').replace("\\", "/")
                if raw_p and not is_ignored_rel_path(raw_p) and ctx._matches_scope(raw_p, enforce_include=True):
                    changed.append(raw_p)
    else:
        rc, out, _ = _run_git_cmd(ctx.repo_root, ["diff", "--name-only", "--no-color", ref, "--"])
        if rc == 0:
            for ln in out.splitlines():
                raw_p = ln.strip().strip('"').replace("\\", "/")
                if raw_p and not is_ignored_rel_path(raw_p) and ctx._matches_scope(raw_p, enforce_include=True):
                    changed.append(raw_p)
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for p in changed:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


# ---------------------------------------------------------------------------
# Repository Manifest Builder (shared KV-cacheable orientation block)
# ---------------------------------------------------------------------------
def build_repo_manifest(
    ctx: CodebaseContext,
    *,
    max_listed_files: int = DEFAULT_MANIFEST_MAX_FILES,
) -> tuple[str, dict[str, Any]]:
    """Build a concise, deterministic Markdown manifest of the target codebase."""
    files = ctx.scan_files()
    total_files = len(files)
    total_lines = sum(f.lines for f in files)
    total_bytes = sum(f.size_bytes for f in files)

    ext_counts: dict[str, int] = {}
    ext_lines: dict[str, int] = {}
    dir_stats: dict[str, list[int]] = {}  # top_dir -> [files, lines]
    for f in files:
        ext_counts[f.ext] = ext_counts.get(f.ext, 0) + 1
        ext_lines[f.ext] = ext_lines.get(f.ext, 0) + f.lines
        top_dir = f.rel_path.split("/", 1)[0] if "/" in f.rel_path else "(root)"
        bucket = dir_stats.setdefault(top_dir, [0, 0])
        bucket[0] += 1
        bucket[1] += f.lines

    top_exts = sorted(ext_lines.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ext_summary = ", ".join(f"`{ext}` ({ext_counts[ext]}f / {ln:,}L)" for ext, ln in top_exts) or "none"

    lines: list[str] = [
        f"- **Target:** `{ctx.display_name}` (`{total_files}` readable source files · `{total_lines:,}` lines · `{total_bytes / 1024.0:.1f} KB`)",
        f"- **Languages / Extensions:** {ext_summary}",
    ]
    if ctx.include_globs:
        lines.append(f"- **Include Scope:** {', '.join(f'`{g}`' for g in ctx.include_globs)}")
    if ctx.exclude_globs:
        lines.append(f"- **Exclude Filters:** {', '.join(f'`{g}`' for g in ctx.exclude_globs)}")

    changed_files = get_git_changed_files(ctx)
    if ctx.git_diff_ref:
        if changed_files:
            shown_chg = changed_files[:40]
            extra_chg = f" (+{len(changed_files) - len(shown_chg)} more)" if len(changed_files) > len(shown_chg) else ""
            lines.append(
                f"- **Git Diff Focus (`{ctx.git_diff_ref}`):** `{len(changed_files)}` changed file(s): "
                + ", ".join(f"`{p}`" for p in shown_chg)
                + extra_chg
            )
        else:
            lines.append(f"- **Git Diff Focus (`{ctx.git_diff_ref}`):** *(0 changed files detected or not a git repo)*")

    if total_files == 0:
        lines.append("\n*(No readable non-secret source files matched the target/filters.)*")
    elif total_files <= max_listed_files:
        lines.append("\n### File Inventory (path | lines | size)")
        for f in files:
            kb = f.size_bytes / 1024.0
            lines.append(f"- `{f.rel_path}` ({f.lines}L, {kb:.1f} KB)")
    else:
        lines.append("\n### Top-Level Directory Summary")
        for dname, (fc, lc) in sorted(dir_stats.items(), key=lambda kv: (-kv[1][1], kv[0])):
            lines.append(f"- `{dname}/`: {fc} files, {lc:,} lines")
        lines.append(f"\n### File Inventory Sample (first {max_listed_files} of {total_files} files — use `list_code_files` for full tree)")
        for f in files[:max_listed_files]:
            kb = f.size_bytes / 1024.0
            lines.append(f"- `{f.rel_path}` ({f.lines}L, {kb:.1f} KB)")

    stats = {
        "target_name": ctx.display_name,
        "target_path": str(ctx.target_path),
        "repo_root": str(ctx.repo_root),
        "total_files": total_files,
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "file_paths": [f.rel_path for f in files],
        "git_diff_ref": ctx.git_diff_ref,
        "changed_files": changed_files,
    }
    return "\n".join(lines), stats


# ---------------------------------------------------------------------------
# Tool 1: list_code_files
# ---------------------------------------------------------------------------
def tool_list_code_files(
    ctx: CodebaseContext,
    *,
    path: str = "",
    glob: str = "",
    max_results: int = 200,
) -> dict[str, Any]:
    """List readable source files under the target (or a subdirectory), with line counts & sizes."""
    sub_prefix = ""
    if (path or "").strip():
        try:
            resolved, rel_posix = ctx.resolve_safe_path(path, allow_dir=True)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}
        if resolved.is_file():
            sub_prefix = rel_posix
        else:
            sub_prefix = rel_posix.rstrip("/")

    limit = max(1, min(int(max_results or 200), 500))
    files = ctx.scan_files()
    matched: list[CodeFileInfo] = []
    for f in files:
        if sub_prefix:
            if f.rel_path != sub_prefix and not f.rel_path.startswith(sub_prefix + "/"):
                continue
        if glob and not match_rel_glob(f.rel_path, glob):
            continue
        matched.append(f)

    total_matched = len(matched)
    shown = matched[:limit]
    rows = [
        {"path": f.rel_path, "lines": f.lines, "size_bytes": f.size_bytes}
        for f in shown
    ]
    body_lines = [f"Matched {total_matched} file(s) (showing {len(shown)}):"]
    for f in shown:
        body_lines.append(f"  {f.rel_path}  ({f.lines} lines, {f.size_bytes / 1024.0:.1f} KB)")
    if total_matched > len(shown):
        body_lines.append(f"  [... {total_matched - len(shown)} more files omitted; narrow with path= or glob= ...]")

    return {
        "ok": True,
        "count": len(shown),
        "total_matched": total_matched,
        "files": rows,
        "content": _wrap_code_output(
            "LOCAL_CODE_LIST",
            {"path": sub_prefix or ".", "glob": glob or "*", "shown": len(shown), "total": total_matched},
            "\n".join(body_lines),
        ),
    }


# ---------------------------------------------------------------------------
# Tool 2: read_code_file (1-indexed line numbers + SHA-256 + contiguous paging)
# ---------------------------------------------------------------------------
def tool_read_code_file(
    ctx: CodebaseContext,
    *,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    max_lines: int = DEFAULT_READ_MAX_LINES,
    max_chars: int = DEFAULT_READ_MAX_CHARS,
) -> dict[str, Any]:
    """Read exact 1-indexed line ranges from a local file inside the target repository."""
    try:
        resolved, rel_posix = ctx.resolve_safe_path(path, allow_dir=False)
    except (ValueError, FileNotFoundError) as exc:
        return {"ok": False, "path": str(path or ""), "error": str(exc)}

    try:
        st_sz = resolved.stat().st_size
    except OSError as exc:
        return {"ok": False, "path": rel_posix, "error": f"STAT_ERROR: {exc}"}

    if st_sz > ctx.max_file_bytes:
        return {
            "ok": False,
            "path": rel_posix,
            "error": f"FILE_TOO_LARGE: {rel_posix} is {st_sz:,} bytes (cap {ctx.max_file_bytes:,} bytes).",
        }
    if _is_binary_file(resolved):
        return {"ok": False, "path": rel_posix, "error": f"BINARY_FILE: {rel_posix} appears to be binary."}

    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        return {"ok": False, "path": rel_posix, "error": f"READ_ERROR: {exc}"}

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)

    char_cap = max(MIN_READ_CHARS, min(int(max_chars or DEFAULT_READ_MAX_CHARS), MAX_READ_CHARS))
    line_cap = max(1, min(int(max_lines or DEFAULT_READ_MAX_LINES), MAX_READ_LINES))

    if total_lines == 0:
        return {
            "ok": True,
            "path": rel_posix,
            "start_line": 1,
            "end_line": 0,
            "total_lines": 0,
            "lines_returned": 0,
            "has_more": False,
            "next_start_line": None,
            "truncated": False,
            "file_sha256": file_sha256,
            "content": _wrap_code_output(
                "LOCAL_CODE_FILE",
                {"path": rel_posix, "lines": "0-0/0", "sha256": file_sha256[:12]},
                "(empty file)",
            ),
        }

    s_line = max(1, int(start_line or 1))
    if s_line > total_lines:
        return {
            "ok": True,
            "path": rel_posix,
            "start_line": s_line,
            "end_line": total_lines,
            "total_lines": total_lines,
            "lines_returned": 0,
            "has_more": False,
            "next_start_line": None,
            "truncated": True,
            "file_sha256": file_sha256,
            "content": _wrap_code_output(
                "LOCAL_CODE_FILE",
                {"path": rel_posix, "lines": f"{s_line}-{total_lines}/{total_lines}", "sha256": file_sha256[:12]},
                f"[... requested start_line={s_line} > total_lines={total_lines}; 0 lines remaining ...]",
            ),
        }

    if end_line is not None and int(end_line) >= s_line:
        req_end = min(total_lines, int(end_line), s_line + MAX_READ_LINES - 1)
    else:
        req_end = min(total_lines, s_line + line_cap - 1)

    num_w = max(4, len(str(total_lines)))
    formatted: list[str] = []
    acc_chars = 0
    actual_end = s_line - 1
    hit_char_cap = False

    for line_no in range(s_line, req_end + 1):
        raw_ln = all_lines[line_no - 1]
        entry = f"L{line_no:0{num_w}d}: {raw_ln}"
        # Always include at least the first line (trimmed if absurdly long) so paging always advances
        if formatted and (acc_chars + len(entry) + 1 > char_cap):
            hit_char_cap = True
            break
        if len(entry) > char_cap:
            entry = entry[: max(200, char_cap - 40)] + " [... line truncated ...]"
            hit_char_cap = True
        formatted.append(entry)
        acc_chars += len(entry) + 1
        actual_end = line_no
        if hit_char_cap:
            break

    has_more = actual_end < total_lines
    next_start = (actual_end + 1) if has_more else None
    truncated = (s_line > 1) or has_more
    lines_returned = len(formatted)

    footer_notes: list[str] = []
    if has_more:
        footer_notes.append(
            f"[... showing lines {s_line}-{actual_end} of {total_lines} ({total_lines - actual_end} remaining). "
            f"To continue reading, call read_code_file(path={rel_posix!r}, start_line={next_start}) ...]"
        )
    elif s_line > 1:
        footer_notes.append(f"[... end of file (lines {s_line}-{actual_end} of {total_lines}) ...]")

    body = "\n".join(formatted)
    if footer_notes:
        body += "\n\n" + "\n".join(footer_notes)

    return {
        "ok": True,
        "path": rel_posix,
        "start_line": s_line,
        "end_line": actual_end,
        "total_lines": total_lines,
        "lines_returned": lines_returned,
        "has_more": has_more,
        "next_start_line": next_start,
        "truncated": truncated,
        "file_sha256": file_sha256,
        "content": _wrap_code_output(
            "LOCAL_CODE_FILE",
            {"path": rel_posix, "lines": f"{s_line}-{actual_end}/{total_lines}", "sha256": file_sha256[:12]},
            body,
        ),
    }


# ---------------------------------------------------------------------------
# Tool 3: search_code (fast pure-Python literal/regex search with context)
# ---------------------------------------------------------------------------
def tool_search_code(
    ctx: CodebaseContext,
    *,
    pattern: str,
    path: str = "",
    glob: str = "",
    is_regex: bool = False,
    case_sensitive: bool = False,
    max_results: int = 50,
    context_lines: int = 1,
) -> dict[str, Any]:
    """Search across non-secret, non-binary source files for literal text or regex matches."""
    pat_str = str(pattern or "")
    if not pat_str.strip():
        return {"ok": False, "error": "Empty search pattern."}

    sub_prefix = ""
    if (path or "").strip():
        try:
            resolved, rel_posix = ctx.resolve_safe_path(path, allow_dir=True)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}
        sub_prefix = rel_posix.rstrip("/") if resolved.is_dir() else rel_posix

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        rx = re.compile(pat_str if is_regex else re.escape(pat_str), flags)
    except re.error as exc:
        return {"ok": False, "error": f"INVALID_REGEX: {exc}"}

    limit = max(1, min(int(max_results or 50), 150))
    ctx_n = max(0, min(int(context_lines or 0), 3))

    files = ctx.scan_files()
    hits: list[dict[str, Any]] = []
    matched_files: list[str] = []
    matched_file_set: set[str] = set()
    truncated_hits = False
    rendered_blocks: list[str] = []

    for f in files:
        if sub_prefix:
            if f.rel_path != sub_prefix and not f.rel_path.startswith(sub_prefix + "/"):
                continue
        if glob and not match_rel_glob(f.rel_path, glob):
            continue

        fp = ctx.repo_root / f.rel_path
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if rx.search(line):
                if len(hits) >= limit:
                    truncated_hits = True
                    break
                lno = idx + 1
                if f.rel_path not in matched_file_set:
                    matched_file_set.add(f.rel_path)
                    matched_files.append(f.rel_path)
                snippet = line[:300] + ("..." if len(line) > 300 else "")
                hits.append({"path": f.rel_path, "line": lno, "text": snippet})

                lo = max(0, idx - ctx_n)
                hi = min(len(lines), idx + ctx_n + 1)
                blk = [f"--- {f.rel_path}:L{lno} ---"]
                for ci in range(lo, hi):
                    marker = ">" if ci == idx else " "
                    ln_txt = lines[ci][:300] + ("..." if len(lines[ci]) > 300 else "")
                    blk.append(f"{marker} L{ci + 1:04d}: {ln_txt}")
                rendered_blocks.append("\n".join(blk))
        if truncated_hits:
            break

    header = f"Search {pat_str!r} ({'regex' if is_regex else 'literal'}): {len(hits)} match(es) across {len(matched_files)} file(s)"
    if truncated_hits:
        header += f" [capped at {limit} matches; narrow with path= or glob=]"
    body = header + ("\n\n" + "\n\n".join(rendered_blocks) if rendered_blocks else "\n(no matches)")

    return {
        "ok": True,
        "pattern": pat_str,
        "count": len(hits),
        "truncated": truncated_hits,
        "matched_files": matched_files,
        "matches": hits,
        "content": _wrap_code_output(
            "LOCAL_CODE_SEARCH",
            {"pattern": pat_str[:80], "matches": len(hits), "files": len(matched_files)},
            body,
        ),
    }


# ---------------------------------------------------------------------------
# Tool 4: get_code_outline (Python AST + multi-language regex symbol outline)
# ---------------------------------------------------------------------------
def _format_py_args(args: ast.arguments) -> str:
    parts: list[str] = []
    pos_all = list(args.posonlyargs) + list(args.args)
    n_def = len(args.defaults)
    def_start = len(pos_all) - n_def
    for idx, a in enumerate(pos_all):
        s = a.arg
        if idx >= def_start:
            s += "=..."
        parts.append(s)
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(a.arg + ("=..." if d is not None else ""))
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    sig = ", ".join(parts)
    return sig[:100] + ("..." if len(sig) > 100 else "")


def _outline_python(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"  [SYNTAX_ERROR at L{exc.lineno or '?'}]: {exc.msg}"]

    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
            base_s = f"({', '.join(bases)})" if bases else ""
            end_l = getattr(node, "end_lineno", node.lineno) or node.lineno
            out.append(f"  class {node.name}{base_s}  [L{node.lineno}-L{end_l}]")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    c_end = getattr(child, "end_lineno", child.lineno) or child.lineno
                    out.append(f"    {prefix} {child.name}({_format_py_args(child.args)})  [L{child.lineno}-L{c_end}]")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            end_l = getattr(node, "end_lineno", node.lineno) or node.lineno
            out.append(f"  {prefix} {node.name}({_format_py_args(node.args)})  [L{node.lineno}-L{end_l}]")
    return out


_GENERIC_OUTLINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:class|struct|enum|interface|trait|record|impl)\s+([A-Za-z_][A-Za-z0-9_<>: ]{0,60})")),
    ("fn", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:function|fn|func|def)\s+([A-Za-z_][A-Za-z0-9_]{0,60})\s*\(")),
    ("const_fn", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]{0,60})\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)\s*=>")),
    ("route", re.compile(r"^\s*@(?:app|router|bp)\.(?:get|post|put|patch|delete|route|websocket)\s*\(([^)]{0,80})\)")),
)


def _outline_generic(text: str, ext: str) -> list[str]:
    out: list[str] = []
    if ext in {".md", ".markdown"}:
        for i, ln in enumerate(text.splitlines(), start=1):
            if re.match(r"^\s*#{1,3}\s+\S", ln):
                out.append(f"  {ln.strip()[:100]}  [L{i}]")
        return out[:40]
    for i, ln in enumerate(text.splitlines(), start=1):
        for kind, rx in _GENERIC_OUTLINE_PATTERNS:
            m = rx.match(ln)
            if m:
                out.append(f"  {kind} {m.group(1).strip()[:80]}  [L{i}]")
                break
        if len(out) >= 80:
            out.append("  [... outline truncated at 80 symbols ...]")
            break
    return out


def tool_get_code_outline(
    ctx: CodebaseContext,
    *,
    path: str = "",
    glob: str = "",
    max_files: int = 40,
) -> dict[str, Any]:
    """Extract classes, functions, methods, routes, and line ranges across files."""
    sub_prefix = ""
    if (path or "").strip():
        try:
            resolved, rel_posix = ctx.resolve_safe_path(path, allow_dir=True)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}
        sub_prefix = rel_posix.rstrip("/") if resolved.is_dir() else rel_posix

    limit = max(1, min(int(max_files or 40), 100))
    files = ctx.scan_files()
    selected: list[CodeFileInfo] = []
    for f in files:
        if sub_prefix:
            if f.rel_path != sub_prefix and not f.rel_path.startswith(sub_prefix + "/"):
                continue
        if glob and not match_rel_glob(f.rel_path, glob):
            continue
        selected.append(f)

    total_matched = len(selected)
    shown = selected[:limit]
    blocks: list[str] = []
    for f in shown:
        fp = ctx.repo_root / f.rel_path
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        syms = _outline_python(text) if f.ext == ".py" else _outline_generic(text, f.ext)
        hdr = f"### {f.rel_path} ({f.lines}L)"
        if syms:
            blocks.append(hdr + "\n" + "\n".join(syms))
        else:
            blocks.append(hdr + "\n  (no top-level classes/functions detected)")

    if total_matched > len(shown):
        blocks.append(f"[... {total_matched - len(shown)} more files omitted; filter with path= or glob= ...]")

    return {
        "ok": True,
        "count": len(shown),
        "total_matched": total_matched,
        "files": [f.rel_path for f in shown],
        "content": _wrap_code_output(
            "LOCAL_CODE_OUTLINE",
            {"path": sub_prefix or ".", "files_shown": len(shown), "total_matched": total_matched},
            "\n\n".join(blocks) if blocks else "(no matching files)",
        ),
    }


# ---------------------------------------------------------------------------
# Tool 5: read_git_diff (read-only diff inspection when inside a git repo)
# ---------------------------------------------------------------------------
def _parse_diff_git_paths(header_line: str) -> tuple[str, str] | None:
    """Parse (old_path, new_path) from `diff --git a/... b/...` or quoted `\"a/...\" \"b/...\"`."""
    m_quoted = re.match(r'^diff --git "a/(.+?)" "b/(.+)"$', header_line)
    if m_quoted:
        return m_quoted.group(1), m_quoted.group(2)
    m_plain = re.match(r"^diff --git a/(.+?) b/(.+)$", header_line)
    if m_plain:
        return m_plain.group(1), m_plain.group(2)
    return None


def _filter_secret_hunks(diff_text: str, ctx: CodebaseContext | None = None) -> str:
    """Strip any diff hunk belonging to a secret, ignored, or out-of-scope path."""
    if not diff_text:
        return ""
    out_chunks: list[str] = []
    cur_chunk: list[str] = []
    skip = False

    def _flush() -> None:
        if cur_chunk and not skip:
            out_chunks.append("\n".join(cur_chunk))

    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            _flush()
            cur_chunk = [ln]
            parsed = _parse_diff_git_paths(ln)
            if parsed:
                p1, p2 = parsed
                skip = is_secret_path(p1) or is_secret_path(p2) or is_ignored_rel_path(p1) or is_ignored_rel_path(p2)
                if not skip and ctx is not None:
                    if not (ctx._matches_scope(p1, enforce_include=False) and ctx._matches_scope(p2, enforce_include=False)):
                        skip = True
            else:
                skip = True
        else:
            cur_chunk.append(ln)
    _flush()
    return "\n".join(out_chunks)


def tool_read_git_diff(
    ctx: CodebaseContext,
    *,
    path: str = "",
    ref: str = "",
    max_chars: int = DEFAULT_READ_MAX_CHARS,
    offset: int = 0,
) -> dict[str, Any]:
    """Read unified git diff relative to `ref` (or `ctx.git_diff_ref` / working tree)."""
    if not ctx.is_git_repo():
        return {"ok": False, "error": "NOT_A_GIT_REPO: Target directory is not inside a git repository."}

    eff_ref = (ref or ctx.git_diff_ref or "working").strip()
    try:
        eff_ref = _validate_git_ref(eff_ref)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    rel_target = ""
    if (path or "").strip():
        try:
            _, rel_target = ctx.resolve_safe_path(path, allow_dir=True)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}

    path_args = ["--", rel_target] if rel_target else ["--"]
    if eff_ref.lower() == "working":
        # Prefer diff vs HEAD (covers staged + unstaged); fallback to unstaged diff if unborn HEAD
        rc, out, err = _run_git_cmd(ctx.repo_root, ["diff", "--no-color", "HEAD", *path_args])
        if rc != 0:
            rc, out, err = _run_git_cmd(ctx.repo_root, ["diff", "--no-color", *path_args])
    else:
        rc, out, err = _run_git_cmd(ctx.repo_root, ["diff", "--no-color", eff_ref, *path_args])

    if rc != 0:
        return {"ok": False, "error": f"GIT_DIFF_ERROR: {err.strip()[:300]}"}

    safe_diff = _filter_secret_hunks(out, ctx=ctx)
    total_chars = len(safe_diff)
    cap = max(MIN_READ_CHARS, min(int(max_chars or DEFAULT_READ_MAX_CHARS), MAX_READ_CHARS))
    start = max(0, min(int(offset or 0), total_chars))
    chunk = safe_diff[start : start + cap]
    end_off = start + len(chunk)
    has_more = end_off < total_chars
    body = chunk if chunk else "(no diff hunks)"
    if has_more:
        body += (
            f"\n\n[... git diff truncated at {end_off}/{total_chars} chars. "
            f"Call read_git_diff(path={rel_target!r}, ref={eff_ref!r}, offset={end_off}) to continue ...]"
        )

    return {
        "ok": True,
        "ref": eff_ref,
        "path": rel_target or ".",
        "total_chars": total_chars,
        "offset": start,
        "end_offset": end_off,
        "has_more": has_more,
        "next_offset": end_off if has_more else None,
        "content": _wrap_code_output(
            "LOCAL_GIT_DIFF",
            {"ref": eff_ref, "path": rel_target or ".", "range": f"{start}-{end_off}/{total_chars}"},
            body,
        ),
    }


# ---------------------------------------------------------------------------
# OpenAI / OpenRouter Function Tool Schemas & Dispatcher
# ---------------------------------------------------------------------------
CODE_AUDIT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_code_files",
            "description": (
                "List readable source files in the audited local codebase (read-only, $0) with line counts and sizes. "
                "Use `path` to scope to a subdirectory and `glob` (e.g. '*.py', 'src/**/*.ts') to filter."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional repo-relative subdirectory or file path."},
                    "glob": {"type": "string", "description": "Optional glob filter such as '*.py' or 'tests/**'."},
                    "max_results": {"type": "integer", "description": "Max files to return (1-500, default 200)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_code_outline",
            "description": (
                "Extract classes, functions, methods, routes, and exact line ranges across one or more files "
                "(Python AST + multi-language regex, read-only, $0). Great first call to map structure before reading files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional repo-relative file or directory path."},
                    "glob": {"type": "string", "description": "Optional glob filter such as '*.py'."},
                    "max_files": {"type": "integer", "description": "Max files to outline (1-100, default 40)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_code_file",
            "description": (
                "Read exact 1-indexed numbered source lines (`L0001: ...`) from a file in the audited codebase (read-only, $0). "
                "Always read real code before claiming a bug or citing line numbers. When `has_more=true`, pass `next_start_line` "
                "as `start_line` to read subsequent chunks in full."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repo-relative file path (e.g. 'src/app/router.py')."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end_line": {"type": "integer", "description": "Optional 1-indexed inclusive end line."},
                    "max_lines": {"type": "integer", "description": "Max lines per call (1-600, default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Search across local codebase source files for a literal string or regex pattern (read-only, $0). "
                "Returns exact `path:Lline` matches with surrounding context lines to trace call sites, usages, and edge cases."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Literal string or regex pattern to search for."},
                    "path": {"type": "string", "description": "Optional repo-relative file or directory scope."},
                    "glob": {"type": "string", "description": "Optional glob filter (e.g. '*.py')."},
                    "is_regex": {"type": "boolean", "description": "Interpret pattern as regex (default false = literal)."},
                    "case_sensitive": {"type": "boolean", "description": "Case-sensitive match (default false)."},
                    "max_results": {"type": "integer", "description": "Max matches to return (1-150, default 50)."},
                    "context_lines": {"type": "integer", "description": "Context lines before/after each match (0-3, default 1)."},
                },
                "required": ["pattern"],
            },
        },
    },
]

GIT_DIFF_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_git_diff",
        "description": (
            "Read the unified git diff for the target codebase (read-only, $0). "
            "Use `path` to inspect diff for one file/folder and `offset` to paginate long diffs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Optional repo-relative file or directory scope."},
                "ref": {"type": "string", "description": "Optional git base ref (default: configured --git-diff or 'working')."},
                "offset": {"type": "integer", "description": "Optional character offset for paginating long diffs (default 0)."},
            },
        },
    },
}

CODE_AUDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {"list_code_files", "get_code_outline", "read_code_file", "search_code", "read_git_diff"}
)


def get_code_audit_tool_schemas(ctx: CodebaseContext) -> list[dict[str, Any]]:
    """Return the tool schemas enabled for an audit session."""
    schemas = list(CODE_AUDIT_TOOL_SCHEMAS)
    if ctx.git_diff_ref or ctx.is_git_repo():
        schemas.append(GIT_DIFF_TOOL_SCHEMA)
    return schemas


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(val)


def _safe_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def execute_code_tool(ctx: CodebaseContext, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a sandboxed read-only local codebase tool call."""
    if not isinstance(arguments, dict):
        return {"ok": False, "error": f"Invalid arguments for {name!r}: expected JSON object."}
    if name == "list_code_files":
        return tool_list_code_files(
            ctx,
            path=str(arguments.get("path") or ""),
            glob=str(arguments.get("glob") or ""),
            max_results=_safe_int(arguments.get("max_results"), 200),
        )
    if name == "get_code_outline":
        return tool_get_code_outline(
            ctx,
            path=str(arguments.get("path") or ""),
            glob=str(arguments.get("glob") or ""),
            max_files=_safe_int(arguments.get("max_files"), 40),
        )
    if name == "read_code_file":
        raw_end = arguments.get("end_line")
        end_val = _safe_int(raw_end, -1)
        return tool_read_code_file(
            ctx,
            path=str(arguments.get("path") or ""),
            start_line=_safe_int(arguments.get("start_line"), 1),
            end_line=(end_val if end_val >= 1 else None),
            max_lines=_safe_int(arguments.get("max_lines"), DEFAULT_READ_MAX_LINES),
            max_chars=_safe_int(arguments.get("max_chars"), DEFAULT_READ_MAX_CHARS),
        )
    if name == "search_code":
        return tool_search_code(
            ctx,
            pattern=str(arguments.get("pattern") or ""),
            path=str(arguments.get("path") or ""),
            glob=str(arguments.get("glob") or ""),
            is_regex=_parse_bool(arguments.get("is_regex", False)),
            case_sensitive=_parse_bool(arguments.get("case_sensitive", False)),
            max_results=_safe_int(arguments.get("max_results"), 50),
            context_lines=_safe_int(arguments.get("context_lines"), 1),
        )
    if name == "read_git_diff":
        return tool_read_git_diff(
            ctx,
            path=str(arguments.get("path") or ""),
            ref=str(arguments.get("ref") or ""),
            offset=_safe_int(arguments.get("offset"), 0),
        )
    return {"ok": False, "error": f"Unknown code audit tool: {name!r}"}
