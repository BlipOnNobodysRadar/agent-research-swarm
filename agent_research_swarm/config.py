"""Portable environment & .env configuration helpers (stdlib only).

Lookup precedence for keys and optional path overrides:
  1. Process environment (`os.environ`)
  2. Current working directory `.env` (`Path.cwd() / ".env"`)
  3. Package / checkout root `.env` (`REPO_ROOT / ".env"`)
  4. Optional shared `.env` pointed to by `AGENT_RESEARCH_SWARM_ENV_FILE` (or legacy `DEEPSEEK_SWARM_ENV_FILE`)

Never prints, logs, or persists secret values.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent


def read_dotenv_key(env_path: Path | None, key_name: str) -> str | None:
    """Read a single KEY=VALUE entry from a .env file without mutating os.environ."""
    if env_path is None or not env_path.is_file():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return None
    return None


def resolve_extra_env_file(*, search_roots: tuple[Path | None, ...] = ()) -> Path | None:
    """Resolve optional AGENT_RESEARCH_SWARM_ENV_FILE (or legacy DEEPSEEK_SWARM_ENV_FILE) path."""
    raw = os.environ.get("AGENT_RESEARCH_SWARM_ENV_FILE") or os.environ.get("DEEPSEEK_SWARM_ENV_FILE")
    if not raw:
        for root in search_roots:
            if root is None:
                continue
            raw = (
                read_dotenv_key(root / ".env", "AGENT_RESEARCH_SWARM_ENV_FILE")
                or read_dotenv_key(root / ".env", "DEEPSEEK_SWARM_ENV_FILE")
            )
            if raw:
                break
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_file() else None


def resolve_config_value(
    key_name: str,
    *,
    package_root: Path | None = None,
    extra_env_file: Path | None = None,
    include_cwd: bool = True,
) -> str | None:
    """Resolve a config or secret value across env, CWD .env, package .env, and optional shared .env."""
    if not key_name:
        return None
    direct = os.environ.get(key_name)
    if direct and direct.strip():
        return direct.strip()

    pkg_root = REPO_ROOT if package_root is None else package_root
    candidates: list[Path] = []
    if include_cwd:
        try:
            cwd_env = Path.cwd() / ".env"
            candidates.append(cwd_env)
        except OSError:
            pass
    if pkg_root is not None:
        pkg_env = pkg_root / ".env"
        if pkg_env not in candidates:
            candidates.append(pkg_env)

    for env_path in candidates:
        val = read_dotenv_key(env_path, key_name)
        if val:
            return val

    if extra_env_file is not None:
        val = read_dotenv_key(extra_env_file, key_name)
        if val:
            return val

    if key_name not in {"AGENT_RESEARCH_SWARM_ENV_FILE", "DEEPSEEK_SWARM_ENV_FILE"}:
        roots = tuple(p.parent for p in candidates)
        shared = resolve_extra_env_file(search_roots=roots)
        if shared is not None and shared not in candidates and shared != extra_env_file:
            val = read_dotenv_key(shared, key_name)
            if val:
                return val

    return None
