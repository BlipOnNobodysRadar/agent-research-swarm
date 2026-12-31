#!/usr/bin/env python3
"""Agent Research Swarm CLI — zero-dep parallel researcher swarm with anti-search-smuggling.

Usage:
  agent-research-swarm preview --problem "..." [--count 20] [--domain-pace normal|fast]
  agent-research-swarm run --problem "..." [--count 20] [--domain-pace normal|fast] [--search hybrid] [--max-cost 1.00] [--dry-run]
  agent-research-swarm verify --claim "Claim | https://url" [--claims-file claims.json] [--from-run <run_dir>] [--search hybrid]
  agent-research-swarm audit --target <repo_dir> [--focus "..."] [--count 12] [--max-cost 0.50] [--dry-run]
  agent-research-swarm inspect <run_dir>
  agent-research-swarm packet <run_dir>
  agent-research-swarm lenses [--mode research|audit] [--count 20|50|12] [--domain-pace normal|fast]
  agent-research-swarm balance
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .client import (
    AUDIT_FOOTER_MARKER,
    DEFAULT_API_BASE,
    DEFAULT_MODEL,
    FULL_PRECISION_QUANTIZATIONS,
    OPENROUTER_ONLY_SEARCH_MODES,
    PROVIDER_PRESETS,
    VALID_SEARCH_MODES,
    BudgetGuard,
    ResearcherResult,
    _merge_char_intervals,
    check_openrouter_balance,
    dedup_urls,
    detect_report_truncation,
    estimate_run_cost,
    has_api_key,
    resolve_api_key,
    resolve_provider_api_key,
    run_single_researcher,
    summarize_code_read_records,
    summarize_fetch_records,
)
from .code_tools import (
    CodebaseContext,
    build_repo_manifest,
)
from .config import REPO_ROOT, resolve_config_value
from .tools import (
    DEFAULT_FETCH_MAX_CHARS,
    MAX_FETCH_MAX_CHARS,
    MIN_FETCH_MAX_CHARS,
    is_local_search_available,
)
from .lenses import (
    ALL_20_AUDIT_LENSES,
    AUDIT_CORE_12_LENSES,
    VALID_DOMAIN_PACES,
    Lens,
    LintFinding,
    VerifyClaim,
    build_audit_system_prompt,
    build_audit_user_prompt,
    build_system_prompt,
    build_user_prompt,
    build_verify_system_prompt,
    build_verify_user_prompt,
    format_temporal_windows,
    lint_swarm_plan,
    load_custom_lenses,
    parse_verify_claims,
    resolve_slot_search_modes,
    resolve_today,
    select_audit_lenses,
    select_default_lenses,
    should_exclude_context,
    verify_claim_to_lens,
)
from .local_server import (
    DEFAULT_INKLING_CTX,
    DEFAULT_INKLING_DSPARK_PATH,
    DEFAULT_INKLING_KV_TYPE,
    DEFAULT_INKLING_MODEL_PATH,
    DEFAULT_INKLING_SLOTS,
    DEFAULT_LLAMA_SERVER_EXE,
    ManagedInklingServer,
    is_loopback_base_url,
    parse_kv_types,
    resolve_dspark_path,
    resolve_llama_server_exe,
    resolve_preset_model_path,
    yield_requested,
)

HERE = REPO_ROOT
DEFAULT_RUNS_ROOT = Path("runs")
MAX_CONTEXT_FILE_CHARS = 24_000


def _resolve_runs_root() -> Path:
    """Resolve output runs directory from AGENT_RESEARCH_SWARM_RUNS_DIR (or legacy DEEPSEEK_SWARM_RUNS_DIR) or ./runs."""
    if DEFAULT_RUNS_ROOT != Path("runs"):
        return DEFAULT_RUNS_ROOT
    env_dir = (
        resolve_config_value("AGENT_RESEARCH_SWARM_RUNS_DIR", package_root=HERE, include_cwd=(HERE == REPO_ROOT))
        or resolve_config_value("DEEPSEEK_SWARM_RUNS_DIR", package_root=HERE, include_cwd=(HERE == REPO_ROOT))
    )
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.cwd() / "runs"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].strip("-")) or "swarm"


def _load_problem(args: argparse.Namespace) -> str:
    if getattr(args, "problem_file", None):
        p = Path(args.problem_file)
        if not p.is_file():
            raise SystemExit(f"ERROR: --problem-file not found: {p}")
        text = p.read_text(encoding="utf-8-sig").strip()
    elif getattr(args, "problem", None) == "-":
        text = sys.stdin.read().strip()
    elif getattr(args, "problem", None):
        text = str(args.problem).strip()
    else:
        raise SystemExit("ERROR: Provide --problem (or --problem - for stdin) or --problem-file with the user's verbatim problem.")
    if not text:
        raise SystemExit("ERROR: Problem statement is empty.")
    return text


def _load_context_files(paths: list[str] | None) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for raw_p in paths or []:
        p = Path(raw_p)
        if not p.is_file():
            raise SystemExit(f"ERROR: --context-file not found: {p}")
        content = p.read_text(encoding="utf-8-sig", errors="replace")
        if len(content) > MAX_CONTEXT_FILE_CHARS:
            content = content[:MAX_CONTEXT_FILE_CHARS] + f"\n\n[... truncated at {MAX_CONTEXT_FILE_CHARS} chars ...]"
        blocks.append((p.name, content))
    return blocks


def _resolve_lenses(args: argparse.Namespace) -> list[Lens]:
    count = int(getattr(args, "count", 20))
    lenses_file = getattr(args, "lenses_file", None)
    ensure_wildcards = not bool(getattr(args, "no_wildcards", False))
    domain_pace = str(getattr(args, "domain_pace", "normal") or "normal").lower().strip()
    if lenses_file:
        return load_custom_lenses(
            Path(lenses_file),
            count=count if getattr(args, "count_explicit", False) else None,
            ensure_wildcards=ensure_wildcards,
            domain_pace=domain_pace,
        )
    return select_default_lenses(count, domain_pace=domain_pace)


def _format_lint_findings(findings: list[LintFinding]) -> str:
    if not findings:
        return "LINT: CLEAN (0 search-smuggling or narrowing warnings)"
    lines = [f"LINT: {len(findings)} finding(s):"]
    for f in findings:
        lines.append(f"  [{f.severity}] {f.code} ({f.lens_slug}): {f.message}")
    return "\n".join(lines)


def _thinness_flags(
    meta: dict[str, Any],
    *,
    search_mode: str,
    report_text: str | None = None,
    run_kind: str | None = None,
) -> list[str]:
    flags: list[str] = []
    if meta.get("status") != "ok":
        flags.append(f"status={meta.get('status')}")
        return flags
    eff_kind = str(run_kind or meta.get("run_kind") or "research").lower()
    if meta.get("finish_reason") == "length":
        flags.append("truncated_output(length)")
    trunc_signals = meta.get("truncation_signals")
    if trunc_signals is None and report_text:
        trunc_signals = detect_report_truncation(report_text, report_kind=eff_kind)
    for sig in trunc_signals or []:
        if sig and sig not in flags:
            flags.append(str(sig))
    words = int(meta.get("words") or 0)
    if eff_kind == "audit":
        files_read_n = int(meta.get("unique_files_read_count") or len(meta.get("files_read") or []))
        if words < 250:
            flags.append(f"thin_words({words})")
        if files_read_n == 0:
            flags.append("no_files_read")
        return flags
    sources = int(meta.get("unique_source_count") or 0)
    duration_s = float(meta.get("duration_s") or 0.0)
    eff_mode = str(meta.get("search_engine") or search_mode or "")
    if words < 350:
        flags.append(f"thin_words({words})")
    if eff_mode != "none" and sources == 0:
        flags.append("no_verified_sources")
    if eff_mode != "none" and duration_s < 8.0 and sources < 2:
        flags.append(f"fast_shallow({duration_s:.1f}s)")
    return flags


_AUDIT_TAG_BULLET_RE = re.compile(
    r"^\s*(?:[-*+]\s+|\d+[\.\)]\s+|#{2,4}\s+)(?:[*_`~\s])*\[(CRITICAL|HIGH|MEDIUM|LOW|IMPROVEMENT|SIMPLIFICATION)\]",
    re.IGNORECASE | re.MULTILINE,
)
_AUDIT_SEVERITY_FIELD_RE = re.compile(
    r"^\s*(?:[-*+]\s+)?(?:[*_`~\s])*(?:ID\s*&\s*)?Severity(?:[*_`~\s])*[:\-]\s*(?:[*_`~\s])*\[?(CRITICAL|HIGH|MEDIUM|LOW)\]?",
    re.IGNORECASE | re.MULTILINE,
)


def _extract_audit_severities(report_text: str | None) -> dict[str, int]:
    counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "IMPROVEMENT": 0}
    if not report_text:
        return counts
    body = report_text.split(AUDIT_FOOTER_MARKER, 1)[0]
    bullet_hits = _AUDIT_TAG_BULLET_RE.findall(body)
    for raw_tag in bullet_hits:
        t = raw_tag.upper()
        if t in {"IMPROVEMENT", "SIMPLIFICATION"}:
            counts["IMPROVEMENT"] += 1
        elif t in counts:
            counts[t] += 1
    # Fallback for reports using `Severity: HIGH` field syntax instead of leading `[HIGH]` bullets
    if (counts["CRITICAL"] + counts["HIGH"] + counts["MEDIUM"] + counts["LOW"]) == 0:
        for raw_tag in _AUDIT_SEVERITY_FIELD_RE.findall(body):
            t = raw_tag.upper()
            if t in counts:
                counts[t] += 1
    return counts


def _format_audit_severities_cell(sev: dict[str, int]) -> str:
    return f"C:{sev.get('CRITICAL', 0)} H:{sev.get('HIGH', 0)} M:{sev.get('MEDIUM', 0)} L:{sev.get('LOW', 0)} I:{sev.get('IMPROVEMENT', 0)}"


def _extract_uninspected_file_citations(
    report_text: str | None,
    *,
    repo_files: list[str] | None,
    inspected_files: set[str],
) -> list[str]:
    if not report_text or not repo_files:
        return []
    body = report_text.split(AUDIT_FOOTER_MARKER, 1)[0]
    # Strip the header lines we prepended before checking prose citations
    inspected_low = {p.replace("\\", "/").strip("/").lower() for p in inspected_files if p}
    uninspected: list[str] = []
    for rel_p in repo_files:
        norm = str(rel_p or "").replace("\\", "/").strip("/")
        if not norm or norm.lower() in inspected_low:
            continue
        # Match full repo-relative path (requires slash or explicit file extension to avoid matching generic English words)
        if "/" not in norm and "." not in norm:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_./\\-]){re.escape(norm)}(?![A-Za-z0-9_./\\-])", re.IGNORECASE)
        if pat.search(body):
            uninspected.append(norm)
    return sorted(set(uninspected))


def _audit_severity_sort_key(meta: dict[str, Any], sev: dict[str, int]) -> tuple[int, int, int, int, int]:
    """Order audit reports Severity-First (CRITICAL -> HIGH -> Contrarian -> Wildcard -> rest)."""
    c = int(sev.get("CRITICAL", 0))
    h = int(sev.get("HIGH", 0))
    m = int(sev.get("MEDIUM", 0))
    kind = str(meta.get("kind") or "territory").lower()
    slot = int(meta.get("slot") or 0)
    if c > 0:
        tier = 0
    elif h > 0:
        tier = 1
    elif kind == "contrarian":
        tier = 2
    elif kind == "wildcard":
        tier = 3
    elif m > 0:
        tier = 4
    else:
        tier = 5
    return (tier, -c, -h, -m, slot)


def _format_line_ranges(ranges: list[list[int]]) -> str:
    parts = [f"L{r[0]}-L{r[1]}" for r in ranges if isinstance(r, list) and len(r) == 2]
    return ", ".join(parts)


def _build_verified_audit_footer(
    meta: dict[str, Any],
    *,
    repo_files: list[str] | None = None,
    report_text: str | None = None,
) -> str:
    """Build deterministic ground-truth provenance & tool telemetry footer from meta/*.json."""
    tool_stats: dict[str, list[int]] = {}
    err_samples: list[str] = []
    failover_counts: dict[str, int] = {}
    for call in meta.get("local_tool_calls") or []:
        if not isinstance(call, dict):
            continue
        tname = str(call.get("tool") or "unknown")
        bucket = tool_stats.setdefault(tname, [0, 0])  # [ok, total]
        bucket[1] += 1
        if call.get("ok"):
            bucket[0] += 1
            fb_to = str(call.get("fallback_backend") or "").strip()
            if fb_to:
                fb_from = str(call.get("fallback_from") or "primary").strip()
                k = f"{fb_from}->{fb_to}"
                failover_counts[k] = failover_counts.get(k, 0) + 1
        else:
            err = str(call.get("error") or "").strip()
            if err:
                short_err = f"{tname}: {err[:90]}"
                if short_err not in err_samples and len(err_samples) < 5:
                    err_samples.append(short_err)

    if str(meta.get("run_kind") or "").lower() == "audit":
        code_tool_order = ("read_code_file", "search_code", "get_code_outline", "list_code_files", "read_git_diff")
        telemetry_parts: list[str] = []
        for tname in code_tool_order:
            if tname in tool_stats:
                ok_n, tot_n = tool_stats[tname]
                telemetry_parts.append(f"`{tname}` {ok_n}/{tot_n} ok")
        for tname, (ok_n, tot_n) in sorted(tool_stats.items()):
            if tname not in code_tool_order:
                telemetry_parts.append(f"`{tname}` {ok_n}/{tot_n} ok")

        raw_code_recs = [r for r in (meta.get("code_read_records") or []) if isinstance(r, dict)]
        complete_files, partial_files = summarize_code_read_records(raw_code_recs)
        comp_paths = sorted(complete_files.keys())
        part_paths = sorted(partial_files.keys())
        searched_files = sorted(set(str(x) for x in (meta.get("code_searched_files") or []) if x))
        inspected_all = set(comp_paths) | set(part_paths) | set(searched_files)
        uninspected_cited = _extract_uninspected_file_citations(
            report_text,
            repo_files=repo_files,
            inspected_files=inspected_all,
        )
        trunc = meta.get("truncation_signals") or []
        lines: list[str] = [
            "",
            AUDIT_FOOTER_MARKER,
            "### Verified Code-Audit Telemetry & File Inspection Provenance (Programmatic · Source of Truth)",
            "> Auto-generated from `meta/*.json`. Overrides any self-reported file/line inspection claims above.",
            f"- **Tool Calls:** {', '.join(telemetry_parts) if telemetry_parts else 'none (0 code inspection tool calls)'}",
            (
                f"- **Verified Files Inspected:** `{len(comp_paths) + len(part_paths)}` file(s) read via `read_code_file` "
                f"(`{len(comp_paths)}` in full, `{len(part_paths)}` partially) · `{len(searched_files)}` matched via `search_code`"
            ),
        ]
        if err_samples:
            lines.append(f"- **Tool Errors Observed:** {'; '.join(f'`{e}`' for e in err_samples)}")
        if trunc:
            lines.append(f"- **Integrity Flags:** {', '.join(f'`{s}`' for s in trunc)}")
        if comp_paths:
            lines.append("- **Source Files Read in Full:**")
            for p in comp_paths:
                rec = complete_files[p]
                sha = str(rec.get("file_sha256") or "")[:12]
                tot_l = int(rec.get("total_lines") or 0)
                sha_s = f", sha256=`{sha}`" if sha else ""
                lines.append(f"  - `{p}` (`{tot_l}/{tot_l} lines`{sha_s})")
        else:
            lines.append("- **Source Files Read in Full:** *(none)*")
        if part_paths:
            lines.append("- **Source Files Read Partially:**")
            for p in part_paths:
                rec = partial_files[p]
                sha = str(rec.get("file_sha256") or "")[:12]
                tot_l = int(rec.get("total_lines") or 0)
                cov_l = int(rec.get("covered_lines") or 0)
                rng_s = _format_line_ranges(rec.get("ranges") or [])
                rng_part = f" [{rng_s}]" if rng_s else ""
                sha_s = f", sha256=`{sha}`" if sha else ""
                lines.append(f"  - `{p}` (`{cov_l}/{tot_l} lines`{rng_part}{sha_s})")
        if uninspected_cited:
            lines.append(
                "- **WARNING — Repo Files Cited Without Reading/Searching:** "
                + ", ".join(f"`{p}`" for p in uninspected_cited[:15])
                + " *(verify directly on disk before acting)*"
            )
        return "\n".join(lines) + "\n"

    telemetry_parts = []
    for tname in ("web_search", "fetch_url", "arxiv_search", "github_search", "hn_search"):
        if tname in tool_stats:
            ok_n, tot_n = tool_stats[tname]
            telemetry_parts.append(f"`{tname}` {ok_n}/{tot_n} ok")
    for tname, (ok_n, tot_n) in sorted(tool_stats.items()):
        if tname not in {"web_search", "fetch_url", "arxiv_search", "github_search", "hn_search"}:
            telemetry_parts.append(f"`{tname}` {ok_n}/{tot_n} ok")

    engine = str(meta.get("search_engine") or "")
    raw_records = [r for r in (meta.get("fetch_records") or []) if isinstance(r, dict)]
    if raw_records:
        complete_by_key, partial_by_key = summarize_fetch_records(raw_records)
        fetched = sorted(complete_by_key.keys())
        partial_fetched = sorted(partial_by_key.keys())
    else:
        fetched = dedup_urls([str(u).strip() for u in (meta.get("fetched_urls") or []) if str(u).strip()])
        partial_fetched = [
            u
            for u in dedup_urls([str(u).strip() for u in (meta.get("partial_fetched_urls") or []) if str(u).strip()])
            if u not in set(fetched)
        ]
        complete_by_key = {u: {"url": u} for u in fetched}
        partial_by_key = {u: {"url": u, "truncated": True} for u in partial_fetched}

    total_src = int(meta.get("unique_source_count") or 0)
    trunc = meta.get("truncation_signals") or []

    grounded_line = (
        f"- **Verified Grounded URLs:** `{total_src}` retrieved total · **`{len(fetched)}` fetched in full via `fetch_url`**"
        + (f" · **`{len(partial_fetched)}` fetched PARTIALLY (truncated)**" if partial_fetched else "")
    )
    lines: list[str] = [
        "",
        AUDIT_FOOTER_MARKER,
        "### Verified Harness Telemetry & Provenance (Programmatic · Source of Truth)",
        "> Auto-generated from `meta/*.json`. Overrides any self-reported tool counts or 'read in full' claims above.",
        f"- **Search Engine:** `{engine or 'default'}` · **Tool Calls:** {', '.join(telemetry_parts) if telemetry_parts else 'none (0 local tool calls)'}",
        grounded_line,
    ]
    if err_samples:
        lines.append(f"- **Tool Errors Observed:** {'; '.join(f'`{e}`' for e in err_samples)}")
    if failover_counts:
        fb_str = ", ".join(f"`{k}` x{v}" for k, v in sorted(failover_counts.items()))
        lines.append(f"- **Search Fallbacks / Failovers:** {fb_str}")
    if trunc:
        lines.append(f"- **Integrity Flags:** {', '.join(f'`{s}`' for s in trunc)}")
    if fetched:
        lines.append("- **Primary URLs Actually Fetched in Full:**")
        for u in fetched:
            rec = complete_by_key.get(u) or {}
            ext_c = int(rec.get("extracted_chars") or 0)
            del_c = int(rec.get("delivered_chars") or ext_c)
            sha = str(rec.get("doc_sha256") or "")[:12]
            if ext_c or sha:
                meta_parts = []
                if ext_c:
                    meta_parts.append(f"`{del_c}/{ext_c} chars`")
                if sha:
                    meta_parts.append(f"sha256=`{sha}`")
                lines.append(f"  - {u} ({', '.join(meta_parts)})")
            else:
                lines.append(f"  - {u}")
    else:
        lines.append("- **Primary URLs Actually Fetched in Full:** *(none — snippet/abstract-only or truncated-only researcher; verify decisive claims before acting)*")
    if partial_fetched:
        lines.append("- **Primary URLs Fetched PARTIALLY (Truncated — NOT Read in Full):**")
        for u in partial_fetched:
            rec = partial_by_key.get(u) or {}
            ext_c = int(rec.get("extracted_chars") or 0)
            cov_c = int(rec.get("covered_chars") or rec.get("delivered_chars") or 0)
            sha = str(rec.get("doc_sha256") or "")[:12]
            src_reason = str(rec.get("source_truncation_reason") or "").strip() if rec.get("source_truncated") else ""
            meta_parts = []
            if src_reason:
                meta_parts.append(f"source={src_reason}")
            if ext_c or cov_c:
                meta_parts.append(f"`{cov_c}/{ext_c} chars`")
            if sha:
                meta_parts.append(f"sha256=`{sha}`")
            suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
            lines.append(f"  - {u} — **truncated**{suffix}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Subcommand: lenses
# ---------------------------------------------------------------------------
def cmd_lenses(args: argparse.Namespace) -> int:
    mode = str(getattr(args, "mode", "research") or "research").lower().strip()
    if mode == "audit":
        count = int(args.count) if getattr(args, "count_explicit", False) else len(AUDIT_CORE_12_LENSES)
        lenses = select_audit_lenses(count)
        print(f"Default Orthogonal Code-Audit Deck ({len(lenses)} auditors, max {len(ALL_20_AUDIT_LENSES)}):")
        for idx, l in enumerate(lenses, start=1):
            tag = f"[{l.kind.upper()}] " if l.kind != "territory" else ""
            print(f"  {idx:02d}. {tag}{l.title} ({l.slug})")
            print(f"      Focus: {l.territory}")
        return 0
    domain_pace = str(getattr(args, "domain_pace", "normal") or "normal")
    lenses = select_default_lenses(args.count, domain_pace=domain_pace)
    print(f"Default Orthogonal Discovery Deck ({len(lenses)} researchers, domain_pace={domain_pace}):")
    for idx, l in enumerate(lenses, start=1):
        tags: list[str] = []
        if l.kind != "territory":
            tags.append(l.kind.upper())
        if should_exclude_context(l):
            tags.append("CTX-ISOLATED")
        tag = f"[{'/'.join(tags)}] " if tags else ""
        print(f"  {idx:02d}. {tag}{l.title} ({l.slug})")
        print(f"      Territory: {l.territory}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: balance
# ---------------------------------------------------------------------------
def cmd_balance(args: argparse.Namespace) -> int:
    info = check_openrouter_balance(api_base=args.api_base)
    rem = info.get("remaining_usd")
    if rem is not None:
        print(f"OpenRouter remaining credits: ${rem:.4f}")
    else:
        print("OpenRouter remaining credits: unavailable")
    if args.json:
        print(json.dumps(info, indent=2))
    return 0


# ---------------------------------------------------------------------------
def _resolve_effective_slot_search_modes(
    search_mode: str,
    lenses: list[Lens],
    *,
    exa_key_present: bool,
    tavily_key_present: bool,
    local_search_ready: bool,
) -> tuple[list[str], str]:
    """Resolve per-slot search modes with graceful fallback when optional local-search is absent."""
    slot_search_modes = resolve_slot_search_modes(search_mode, lenses)
    fallback_note = ""
    if search_mode == "local" and not local_search_ready:
        fallback_note = "optional local-search not installed; live runs require local-search or --search exa/free"
    elif search_mode == "hybrid":
        if not local_search_ready:
            if exa_key_present:
                slot_search_modes = ["exa"] * len(lenses)
                fallback_note = "optional local-search not installed; routing all slots to direct Exa"
            elif tavily_key_present:
                slot_search_modes = ["tavily"] * len(lenses)
                fallback_note = "optional local-search not installed & EXA_API_KEY missing; routing all slots to Tavily"
            else:
                slot_search_modes = ["free"] * len(lenses)
                fallback_note = "optional local-search not installed & EXA_API_KEY missing; routing all slots to $0 free primary tools (set EXA_API_KEY for Exa)"
        elif not exa_key_present:
            slot_search_modes = ["local"] * len(lenses)
    elif search_mode == "local-hybrid" and not local_search_ready:
        if exa_key_present:
            slot_search_modes = ["exa"] * len(lenses)
            fallback_note = "optional local-search not installed; routing all slots to direct Exa"
        elif tavily_key_present:
            slot_search_modes = ["tavily"] * len(lenses)
            fallback_note = "optional local-search not installed; routing all slots to Tavily"
        else:
            slot_search_modes = ["free"] * len(lenses)
            fallback_note = "optional local-search not installed; routing all slots to $0 free primary tools"
    return slot_search_modes, fallback_note


# Subcommand: preview (zero-spend inspection of exact handoff prompts)
# ---------------------------------------------------------------------------
def cmd_preview(args: argparse.Namespace) -> int:
    problem = _load_problem(args)
    context_blocks = _load_context_files(args.context_file)
    domain_pace = str(getattr(args, "domain_pace", "normal") or "normal")
    lenses = _resolve_lenses(args)
    findings = lint_swarm_plan(problem, lenses)

    provider, _, _, search_mode = _resolve_provider_settings(args)
    slot_search_modes, fallback_note = _resolve_effective_slot_search_modes(
        search_mode,
        lenses,
        exa_key_present=has_api_key("EXA_API_KEY"),
        tavily_key_present=has_api_key("TAVILY_API_KEY"),
        local_search_ready=is_local_search_available(),
    )

    # Show slot 1 (territory lens) and first wildcard slot (if present)
    slots_to_show: list[int] = [args.slot] if args.slot else [1]
    if not args.slot:
        for i, l in enumerate(lenses, start=1):
            if l.kind == "wildcard" and i not in slots_to_show:
                slots_to_show.append(i)
                break

    for slot_num in slots_to_show:
        if slot_num < 1 or slot_num > len(lenses):
            raise SystemExit(f"ERROR: --slot {slot_num} out of range 1..{len(lenses)}")

    unique_modes = list(dict.fromkeys(slot_search_modes))
    sys_prompts_by_mode = {
        eff_mode: build_system_prompt(
            search_mode=eff_mode,
            max_searches=args.max_searches,
            has_local_tools=(eff_mode != "none"),
            domain_pace=domain_pace,
        )
        for eff_mode in unique_modes
    }

    print("=== ANTI-SMUGGLING LINT ===")
    print(_format_lint_findings(findings))
    fb_s = f" [{fallback_note}]" if fallback_note else ""
    print(f"Resolved Provider: {provider} | Search Mode: {search_mode} -> slot engines={', '.join(unique_modes)}{fb_s}")
    print()

    if len(unique_modes) == 1:
        print(f"=== SYSTEM PROMPT (IDENTICAL FOR ALL RESEARCHERS · engine={unique_modes[0]}) ===")
        print(sys_prompts_by_mode[unique_modes[0]])
        print()
    else:
        for eff_mode in unique_modes:
            print(f"=== SYSTEM PROMPT (SLOTS USING engine={eff_mode}) ===")
            print(sys_prompts_by_mode[eff_mode])
            print()

    for slot_num in slots_to_show:
        lens = lenses[slot_num - 1]
        eff_mode = slot_search_modes[slot_num - 1]
        excluded = should_exclude_context(lens)
        slot_ctx = None if excluded else context_blocks
        user_prompt = build_user_prompt(
            problem=problem,
            lens=lens,
            slot_index=slot_num,
            total_slots=len(lenses),
            sibling_lenses=lenses,
            context_blocks=slot_ctx,
            domain_pace=domain_pace,
        )
        ctx_tag = ", context=EXCLUDED" if (excluded and context_blocks) else ""
        print(f"=== SAMPLE USER PROMPT: SLOT {slot_num:02d}/{len(lenses):02d} ({lens.slug}, kind={lens.kind}, engine={eff_mode}{ctx_tag}) ===")
        print(user_prompt)
        print()

    return 0


def _resolve_provider_settings(
    args: argparse.Namespace,
    plan: dict[str, Any] | None = None,
    *,
    default_search_override: str | None = None,
) -> tuple[str, str, str, str]:
    """Return (provider, api_base, key_env, search_mode) with clean preset defaults."""
    provider = (
        args.provider
        if getattr(args, "provider_explicit", False)
        else str((plan or {}).get("provider") or args.provider or "openrouter")
    ).lower().strip()
    preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["openrouter"])

    if getattr(args, "base_url_explicit", False) and args.base_url:
        api_base = args.base_url.strip()
    elif getattr(args, "api_base_explicit", False) and args.api_base:
        api_base = args.api_base.strip()
    elif plan and plan.get("api_base") and not getattr(args, "provider_explicit", False):
        api_base = str(plan["api_base"])
    else:
        api_base = str(preset["api_base"])

    if getattr(args, "api_key_env_explicit", False) and args.api_key_env:
        key_env = args.api_key_env.strip()
    elif plan and ("api_key_env" in plan) and not getattr(args, "provider_explicit", False):
        key_env = str(plan["api_key_env"])
    else:
        key_env = str(preset["key_env"])

    if getattr(args, "search_explicit", False):
        search_mode = str(args.search)
    elif plan and plan.get("search_mode") and not getattr(args, "provider_explicit", False):
        search_mode = str(plan["search_mode"])
    elif default_search_override is not None:
        search_mode = str(default_search_override)
    else:
        search_mode = str(preset["default_search"])
        # Prefer direct Exa search automatically whenever EXA_API_KEY is configured
        # (direct highlights, $0 OpenRouter search markup, full start_published_date support).
        if provider == "openrouter" and search_mode == "parallel-fast" and has_api_key("EXA_API_KEY"):
            search_mode = "exa"
        # On non-OpenRouter providers (e.g. dl.new, local llama-server presets), auto-upgrade
        # from `free` to direct `exa` (if EXA_API_KEY is set) or `tavily` (if TAVILY_API_KEY is set).
        elif provider != "openrouter" and search_mode == "free":
            if has_api_key("EXA_API_KEY"):
                search_mode = "exa"
            elif has_api_key("TAVILY_API_KEY"):
                search_mode = "tavily"

    if provider != "openrouter" and search_mode in OPENROUTER_ONLY_SEARCH_MODES:
        raise SystemExit(
            f"ERROR: --search {search_mode} uses OpenRouter server tools and requires --provider openrouter. "
            f"For --provider {provider}, use --search exa / --search exa-lite ($10/mo free Exa credits), "
            f"--search tavily (1,000/mo free), --search free (local $0 arXiv/GitHub/HN/fetch_url), or --search none."
        )

    return provider, api_base, key_env, search_mode


# ---------------------------------------------------------------------------
# Subcommand: run & verify (shared slot pool execution)
# ---------------------------------------------------------------------------
def _clamp_fetch_max_chars(val: Any) -> int:
    try:
        num = int(val if val is not None else DEFAULT_FETCH_MAX_CHARS)
    except (TypeError, ValueError):
        num = DEFAULT_FETCH_MAX_CHARS
    return max(MIN_FETCH_MAX_CHARS, min(num, MAX_FETCH_MAX_CHARS))


def _execute_swarm_run(
    *,
    args: argparse.Namespace,
    run_kind: str,
    run_dir: Path,
    problem: str,
    lenses: list[Lens],
    context_blocks: list[tuple[str, str]],
    domain_pace: str,
    provider: str,
    api_base: str,
    key_env: str,
    search_mode: str,
    model: str,
    max_searches: int,
    max_turns: int,
    max_tokens: int | None,
    fetch_max_chars: int = DEFAULT_FETCH_MAX_CHARS,
    reasoning_effort: str,
    full_precision: bool,
    concurrency_target: int,
    temperature: float,
    timeout_s: float,
    findings: list[LintFinding],
    verify_claims: list[VerifyClaim] | None = None,
    target_constraints: str = "",
    wave1_run_dir: str | None = None,
    anchor_date: dt.date | None = None,
    code_context: CodebaseContext | None = None,
    repo_manifest: str = "",
    repo_stats: dict[str, Any] | None = None,
) -> int:
    anchor = resolve_today(anchor_date)
    active_preset = PROVIDER_PRESETS.get(provider, {})
    is_local_preset = bool(active_preset.get("local_server", False))
    is_loopback = is_loopback_base_url(api_base)
    is_local_server = (is_local_preset or provider == "custom") and is_loopback
    is_flat = (bool(active_preset.get("flat_plan", False)) and not is_local_preset) or is_local_server
    supports_reasoning = provider == "openrouter" or bool(
        active_preset.get("supports_openai_reasoning_effort", False)
    )
    exa_key_present = has_api_key("EXA_API_KEY")
    tavily_key_present = has_api_key("TAVILY_API_KEY")
    local_search_ready = is_local_search_available()
    slot_search_modes, local_search_fallback_note = _resolve_effective_slot_search_modes(
        search_mode,
        lenses,
        exa_key_present=exa_key_present,
        tavily_key_present=tavily_key_present,
        local_search_ready=local_search_ready,
    )
    if search_mode == "local" and not local_search_ready and not args.dry_run:
        print(
            "ERROR: --search local requires the optional `local-search` backend, which is not installed in this environment. "
            "Use --search exa / --search exa-lite (with EXA_API_KEY), --search tavily, --search parallel-fast, or --search free.",
            file=sys.stderr,
        )
        return 1
    hybrid_exa_slots = sum(1 for m in slot_search_modes if m == "exa")
    hybrid_local_slots = sum(1 for m in slot_search_modes if m == "local")
    local_hybrid_exa_slots = (
        sum(1 for m in slot_search_modes if m == "local-hybrid") if exa_key_present else 0
    )
    exa_capable_slots = hybrid_exa_slots + local_hybrid_exa_slots
    use_direct_exa = (search_mode == "exa-lite") or (
        search_mode in {"hybrid", "local-hybrid"} and exa_key_present and exa_capable_slots > 0
    ) or (
        search_mode == "exa" and (exa_key_present or provider != "openrouter")
    )
    est = estimate_run_cost(
        count=len(lenses),
        model=model,
        search_mode=search_mode,
        max_searches=max_searches,
        full_precision=full_precision,
        direct_exa=use_direct_exa,
        hybrid_exa_slots=exa_capable_slots if search_mode in {"hybrid", "local-hybrid"} else None,
    )

    server_exe = resolve_llama_server_exe(getattr(args, "server_exe", None))
    preset_model_path = active_preset.get("default_model_path")
    default_local_model_path = Path(preset_model_path) if preset_model_path else DEFAULT_INKLING_MODEL_PATH
    model_path = resolve_preset_model_path(
        provider,
        explicit=getattr(args, "model_path", None),
        fallback=default_local_model_path,
    )
    dspark_path = resolve_dspark_path()
    use_dspark = bool(args.dspark) and provider == "inkling"
    server_slots = (
        max(1, int(args.server_slots))
        if getattr(args, "server_slots_explicit", False) and args.server_slots is not None
        else max(1, min(DEFAULT_INKLING_SLOTS, len(lenses), concurrency_target))
    )

    label_map = {
        "inkling": "Inkling Local Swarm",
        "qwen38-riemann": "Qwen3.8-Riemann Local Swarm",
        "muse-glimmer": "Muse-Glimmer-1.5 Local Swarm",
        "qwen4-35b": "Qwen4-35B-A3B Local Swarm",
    }
    swarm_label = label_map.get(provider, "Agent Research Swarm")
    if run_kind == "verify":
        swarm_label = f"{swarm_label} Wave-2 Cold Red-Team Verify"
    elif run_kind == "audit":
        swarm_label = f"{swarm_label} Local Codebase Audit"
    server_kv_k_val, server_kv_v_val = parse_kv_types(
        str(args.server_kv_type),
        kv_type_k=(str(args.server_kv_k).strip() if getattr(args, "server_kv_k", "") else None),
        kv_type_v=(str(args.server_kv_v).strip() if getattr(args, "server_kv_v", "") else None),
    )
    kv_disp = f"{server_kv_k_val or 'f16'}/{server_kv_v_val or 'f16'}"
    key_label = key_env if key_env else "local (no key needed)"
    role_noun = "code auditors" if run_kind == "audit" else ("cold verifiers" if run_kind == "verify" else "researchers")
    print(f"{swarm_label} Plan ({len(lenses)} {role_noun})")
    print(f"  Provider:    {provider} ({api_base}, key={key_label})")
    print(
        f"  Model:       {model} (reasoning={reasoning_effort if supports_reasoning else 'model-default'}, "
        f"temp={temperature:g}, concurrency={concurrency_target}, timeout={timeout_s:g}s)"
    )
    if run_kind == "audit":
        rs = repo_stats or {}
        diff_note = f" · git_diff={rs.get('git_diff_ref')}" if rs.get("git_diff_ref") else ""
        print(
            f"  Target:      {rs.get('target_path', '')} "
            f"({int(rs.get('total_files') or 0)} files · {int(rs.get('total_lines') or 0):,} lines{diff_note})"
        )
        print(f"  Date Anchor: {anchor.isoformat()} · Mode: read-only local codebase bug-finding & edge-case audit")
        has_external_search = any(m != "none" for m in slot_search_modes)
        if is_loopback and not has_external_search:
            print(f"  Data Scope:  local loopback LLM ({api_base}); source excerpts stay offline (0 external API calls)")
        elif is_loopback and has_external_search:
            print(
                f"  Data Scope:  local loopback LLM ({api_base}), with external search enabled (--search {search_mode}); "
                "search queries may hit external backends (pass --search none for fully offline mode)"
            )
        else:
            search_clause = (
                "web search disabled (--search none)"
                if not has_external_search
                else f"external search enabled (--search {search_mode})"
            )
            print(
                f"  Data Scope:  read-only source excerpts sent to configured LLM API ({api_base}); "
                f"{search_clause} (use a local loopback --base-url with --search none for fully offline audits)"
            )
        if context_blocks:
            print(f"  Context:     {len(context_blocks)} reference file(s) attached")
    else:
        print(f"  Date Anchor: {anchor.isoformat()}" + (f" · Domain Pace: {domain_pace}" if run_kind == "research" else " · Mode: cold non-owning red-team"))
        if run_kind == "research" and context_blocks:
            iso_count = sum(1 for l in lenses if should_exclude_context(l))
            print(f"  Context:     {len(context_blocks)} file(s) attached; physically withheld from {iso_count}/{len(lenses)} wildcard/contrarian/recent-shifts slots")
    if provider == "openrouter":
        if full_precision:
            print(f"  Precision:   native FP8+ ({','.join(FULL_PRECISION_QUANTIZATIONS)}; blocks mxfp4/fp4 re-quants)")
        else:
            print("  Precision:   any quantization (--allow-any-quant)")
    if (is_local_preset and is_loopback) or bool(args.auto_server):
        gguf_ok = "present" if model_path.is_file() else "MISSING"
        exe_ok = "present" if server_exe.is_file() else "MISSING"
        mode_s = (
            f"auto-launch (slots={server_slots}, ctx={args.server_ctx}, kv={kv_disp}, "
            f"fit={'ON' if args.server_fit else 'OFF(ngl=99)'}, "
            f"kv_unified={'OFF' if args.no_kv_unified else 'ON'}, dspark={'ON' if use_dspark else 'OFF'})"
            if args.auto_server
            else "connect to running server (or pass --auto-server)"
        )
        print(f"  Local GPU:   {mode_s} | llama-server={exe_ok}, GGUF={gguf_ok} ({model_path.name})")
    search_note = ""
    if search_mode == "hybrid":
        if local_search_fallback_note:
            if hybrid_exa_slots > 0 and exa_key_present:
                search_note = (
                    f" [{local_search_fallback_note}; <= {hybrid_exa_slots * max(0, max_searches)} calls, "
                    f"~${est['exa_credits_typical']:.3f} / max ${est['exa_credits_high']:.3f} Exa credits]"
                )
            else:
                search_note = f" [{local_search_fallback_note}]"
        else:
            ek_s = "Exa ready" if exa_key_present else "EXA_API_KEY missing (auto failover to $0 local-search)"
            search_note = (
                f" [split: {hybrid_exa_slots} Exa + {hybrid_local_slots} $0 local-search (auto local failover); {ek_s}; "
                f"~${est['exa_credits_typical']:.3f} / max ${est['exa_credits_high']:.3f} Exa credits]"
            )
    elif use_direct_exa and search_mode != "local-hybrid":
        key_state = "direct Exa key ready" if exa_key_present else "EXA_API_KEY missing"
        exa_type = "lite" if search_mode == "exa-lite" else "auto"
        search_note = (
            f" [{key_state}; type={exa_type}; <= {len(lenses) * max(0, max_searches)} calls, "
            f"~${est['exa_credits_typical']:.3f} / max ${est['exa_credits_high']:.3f} Exa credits]"
        )
    elif search_mode == "exa":
        search_note = " [via OpenRouter $0.007/req; set EXA_API_KEY to use direct Exa API credits]"
    elif search_mode == "tavily":
        key_state = "key ready" if tavily_key_present else "TAVILY_API_KEY missing"
        search_note = f" [{key_state}; <= {len(lenses) * max(0, max_searches)} basic credits max]"
    elif search_mode == "local":
        search_note = f" [{local_search_fallback_note or 'optional $0 CPU-only local-search plugin'}]"
    elif search_mode == "local-hybrid":
        if local_search_fallback_note:
            if hybrid_exa_slots > 0 and exa_key_present:
                search_note = (
                    f" [{local_search_fallback_note}; <= {hybrid_exa_slots * max(0, max_searches)} calls, "
                    f"~${est['exa_credits_typical']:.3f} / max ${est['exa_credits_high']:.3f} Exa credits]"
                )
            else:
                search_note = f" [{local_search_fallback_note}]"
        else:
            fb_target = "Exa" if exa_key_present else ("Tavily" if tavily_key_present else "none (pure local)")
            if fb_target == "Exa":
                search_note = (
                    f" [$0 local-search first; escalates degraded/sparse queries to Exa; "
                    f"<= {exa_capable_slots * max(0, max_searches)} calls, "
                    f"~${est['exa_credits_typical']:.3f} / max ${est['exa_credits_high']:.3f} Exa credits]"
                )
            else:
                search_note = f" [$0 local-search first; escalates degraded/sparse queries to {fb_target}]"
    print(f"  Search:      {search_mode} (max_searches~{max_searches}/slot, max_turns={max_turns}){search_note}")
    if is_local_server:
        exa_cap_note = f" | Exa Hard Cap: ${args.max_cost:.2f} (--max-cost)" if use_direct_exa else ""
        print(f"  Cost Mode:   Local GPU ($0.00 marginal inference; tracks local tokens, reasoning & tok/s{exa_cap_note})")
    elif is_flat:
        exa_cap_note = f" | Exa Hard Cap: ${args.max_cost:.2f} (--max-cost)" if use_direct_exa else ""
        print(f"  Cost Mode:   Flat/Free weekly plan ($0.00 marginal; tracks counted tokens @ 2% cache weight{exa_cap_note})")
    else:
        print(f"  Hard Cap:    ${args.max_cost:.2f} (--max-cost; governs LLM + direct Exa spend)")
        exa_est_s = (
            f" + direct Exa ~${est['exa_credits_typical']:.3f} (max ${est['exa_credits_high']:.3f})"
            if est["exa_credits_high"] > 0
            else ""
        )
        print(
            f"  Est. Cost:   ${est['total_low'] + est['exa_credits_low']:.3f} - ${est['total_high'] + est['exa_credits_high']:.3f} "
            f"(typical ${est['total_typical'] + est['exa_credits_typical']:.3f} = tokens ${est['tokens_typical']:.3f} + search ${est['search_typical']:.3f}{exa_est_s})"
        )
    print(f"  Output Dir:  {run_dir}")
    if run_kind == "research":
        print(f"  {_format_lint_findings(findings)}")

    errors = [f for f in findings if f.severity == "ERROR"]
    if getattr(args, "strict_lint", False) and errors:
        print("ABORTED: --strict-lint blocked run due to search-smuggling / narrowing ERROR findings.", file=sys.stderr)
        return 2

    if not is_flat and est["total_low"] > args.max_cost:
        print(
            f"WARNING: Even low-end estimate (${est['total_low']:.3f}) exceeds --max-cost (${args.max_cost:.2f}). "
            "Swarm will halt early at cap.",
            file=sys.stderr,
        )

    if args.dry_run:
        print("\nDRY-RUN ONLY (0 network calls, $0.00 spent). Deck preview:")
        for idx, l in enumerate(lenses, start=1):
            eng_tag = f" ({slot_search_modes[idx - 1]})" if search_mode == "hybrid" else ""
            iso_tag = " [ctx-isolated]" if (run_kind == "research" and context_blocks and should_exclude_context(l)) else ""
            print(f"  {idx:02d}. [{l.kind}]{eng_tag}{iso_tag} {l.title}")
        if is_local_preset:
            sub_tip = "audit" if run_kind == "audit" else ("verify" if run_kind == "verify" else "run")
            target_tip = f' --target "{(repo_stats or {}).get("target_path", "")}"' if run_kind == "audit" else ""
            print(
                f"\nTip (live local run): agent-research-swarm {sub_tip}{target_tip} --provider {provider} "
                f"--auto-server --model-path <path-to-gguf> --search {search_mode}"
            )
        elif run_kind == "audit":
            print(f'\nTip: run `agent-research-swarm audit --target "{(repo_stats or {}).get("target_path", "")}" --preview` to inspect exact auditor prompts and repo manifest.')
        elif run_kind == "research":
            print("\nTip: run `agent-research-swarm preview --problem ...` to inspect the exact verbatim researcher prompts.")
        return 0

    api_key = resolve_provider_api_key(
        provider,
        api_base,
        key_env,
        key_env_explicit=getattr(args, "api_key_env_explicit", False),
    )
    tavily_api_key = (
        resolve_api_key("TAVILY_API_KEY")
        if ("tavily" in slot_search_modes or (search_mode == "local-hybrid" and tavily_key_present))
        else None
    )
    exa_api_key = (
        resolve_api_key("EXA_API_KEY")
        if (
            (search_mode in {"exa-lite"} or (search_mode == "exa" and (exa_key_present or provider != "openrouter")))
            or ("exa" in slot_search_modes and exa_key_present)
            or (search_mode in {"hybrid", "local-hybrid"} and exa_key_present)
        )
        else None
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = run_dir / "reports"
    meta_dir = run_dir / "meta"
    reports_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    plan_record: dict[str, Any] = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "anchor_date": anchor.isoformat(),
        "run_kind": run_kind,
        "domain_pace": domain_pace,
        "problem": problem,
        "context_blocks": [{"label": lbl, "content": body} for lbl, body in context_blocks],
        "provider": provider,
        "api_base": api_base,
        "api_key_env": key_env,
        "model": model,
        "full_precision": full_precision,
        "search_mode": search_mode,
        "slot_search_modes": slot_search_modes,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "concurrency": concurrency_target,
        "timeout": timeout_s,
        "max_searches": max_searches,
        "max_turns": max_turns,
        "max_tokens": max_tokens,
        "fetch_max_chars": fetch_max_chars,
        "max_cost_usd": args.max_cost,
        "lenses": [l.to_dict() for l in lenses],
        "lint_findings": [f.__dict__ for f in findings],
        "cost_estimate_usd": est,
    }
    if run_kind == "verify":
        plan_record["verify_claims"] = [vc.to_dict() for vc in (verify_claims or [])]
        plan_record["target_constraints"] = target_constraints
        if wave1_run_dir:
            plan_record["wave1_run_dir"] = wave1_run_dir
    elif run_kind == "audit" and code_context is not None:
        rs = repo_stats or {}
        plan_record["audit_target"] = {
            "target_path": str(code_context.target_path),
            "repo_root": str(code_context.repo_root),
            "target_name": code_context.display_name,
            "include_globs": list(code_context.include_globs),
            "exclude_globs": list(code_context.exclude_globs),
            "git_diff_ref": code_context.git_diff_ref,
            "total_files": int(rs.get("total_files") or 0),
            "total_lines": int(rs.get("total_lines") or 0),
            "total_bytes": int(rs.get("total_bytes") or 0),
            "file_paths": list(rs.get("file_paths") or []),
            "changed_files": list(rs.get("changed_files") or []),
        }
        plan_record["repo_manifest"] = repo_manifest
    _atomic_write_text(run_dir / "plan.json", json.dumps(plan_record, ensure_ascii=False, indent=2))

    has_git_diff_tool = bool(code_context is not None and (code_context.git_diff_ref or code_context.is_git_repo()))
    sys_prompts_by_mode: dict[str, str] = {}
    for eff_mode in sorted(set(slot_search_modes)):
        if run_kind == "verify":
            sys_prompts_by_mode[eff_mode] = build_verify_system_prompt(
                search_mode=eff_mode,
                max_searches=max_searches,
                has_local_tools=(eff_mode != "none"),
                today=anchor,
            )
        elif run_kind == "audit":
            sys_prompts_by_mode[eff_mode] = build_audit_system_prompt(
                has_git_diff=has_git_diff_tool,
                search_mode=eff_mode,
                max_searches=max_searches,
                today=anchor,
            )
        else:
            sys_prompts_by_mode[eff_mode] = build_system_prompt(
                search_mode=eff_mode,
                max_searches=max_searches,
                has_local_tools=(eff_mode != "none"),
                domain_pace=domain_pace,
                today=anchor,
            )

    # Identify slots to run (respecting --resume checkpointing)
    pending_slots: list[tuple[int, Lens]] = []
    skipped = 0
    prior_llm_cost_usd = 0.0
    prior_exa_cost_usd = 0.0
    prior_slot_spend: dict[int, float] = {}
    prior_slot_exa_spend: dict[int, float] = {}
    for idx, lens in enumerate(lenses, start=1):
        meta_path = meta_dir / f"{idx:02d}_{lens.slug}.json"
        if args.resume and meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                slot_cum = max(0.0, float(existing.get("prior_attempts_cost_usd") or 0.0)) + max(
                    0.0, float(existing.get("cost_usd") or 0.0)
                )
                slot_exa_cum = max(0.0, float(existing.get("prior_attempts_exa_cost_usd") or 0.0)) + max(
                    0.0, float(existing.get("exa_cost_usd") or 0.0)
                )
                prior_llm_cost_usd += slot_cum
                prior_exa_cost_usd += slot_exa_cum
                rpt_path = reports_dir / f"{idx:02d}_{lens.slug}.md"
                rpt_txt = rpt_path.read_text(encoding="utf-8") if rpt_path.is_file() else None
                thin = _thinness_flags(existing, search_mode=search_mode, report_text=rpt_txt, run_kind=run_kind)
                if existing.get("status") == "ok" and (not args.retry_thin or not thin):
                    skipped += 1
                    continue
                prior_slot_spend[idx] = slot_cum
                prior_slot_exa_spend[idx] = slot_exa_cum
            except Exception:
                pass
        pending_slots.append((idx, lens))

    prior_total_cost_usd = prior_llm_cost_usd + prior_exa_cost_usd
    if skipped or (args.resume and prior_total_cost_usd > 0):
        exa_resume_s = f" + Exa=${prior_exa_cost_usd:.4f}" if prior_exa_cost_usd > 0 else ""
        print(
            f"Resuming: skipping {skipped} already-completed slot(s) "
            f"(prior LLM spend=${prior_llm_cost_usd:.4f}{exa_resume_s}); launching {len(pending_slots)}."
        )

    budget = BudgetGuard(args.max_cost, initial_spent_usd=prior_total_cost_usd)
    concurrency = max(1, min(concurrency_target, len(pending_slots) or 1))
    if getattr(args, "launch_stagger", None) is not None:
        stagger_s = max(0.0, float(args.launch_stagger))
    elif provider == "openrouter" and not is_local_server and not is_loopback_base_url(api_base):
        stagger_s = 1.0
    else:
        stagger_s = 0.0
    active_yield_check = yield_requested if (is_local_server or os.environ.get("RES_YIELD_FILE")) else None

    repo_file_list = list((repo_stats or {}).get("file_paths") or [])

    def _worker(slot_num: int, lens: Lens) -> ResearcherResult:
        eff_search_mode = slot_search_modes[slot_num - 1]
        ctx_excluded = (run_kind == "verify") or (
            run_kind == "research" and should_exclude_context(lens) and bool(context_blocks)
        )
        prior_attempt_cost = float(prior_slot_spend.get(slot_num, 0.0))
        prior_attempt_exa_cost = float(prior_slot_exa_spend.get(slot_num, 0.0))
        rpt_file = reports_dir / f"{slot_num:02d}_{lens.slug}.md"
        if active_yield_check is not None:
            should_y, y_msg = active_yield_check()
            if should_y:
                res = ResearcherResult(
                    slot=slot_num,
                    slug=lens.slug,
                    title=lens.title,
                    kind=lens.kind,
                    status="yielded",
                    error=f"Yielded before start: {y_msg or 'GPU yield requested'}",
                    provider=provider,
                    model=model,
                    search_engine=eff_search_mode,
                    run_kind=run_kind,
                )
                y_meta = res.to_meta_dict()
                y_meta["context_excluded"] = ctx_excluded
                if prior_attempt_cost > 0:
                    y_meta["prior_attempts_cost_usd"] = round(prior_attempt_cost, 6)
                if prior_attempt_exa_cost > 0:
                    y_meta["prior_attempts_exa_cost_usd"] = round(prior_attempt_exa_cost, 6)
                _atomic_write_text(
                    meta_dir / f"{slot_num:02d}_{lens.slug}.json",
                    json.dumps(y_meta, ensure_ascii=False, indent=2),
                )
                if rpt_file.is_file():
                    rpt_file.unlink()
                return res

        if run_kind == "verify" and verify_claims is not None:
            vc = verify_claims[slot_num - 1]
            user_prompt = build_verify_user_prompt(
                vc=vc,
                slot_index=slot_num,
                total_slots=len(lenses),
                target_constraints=target_constraints,
                today=anchor,
            )
        elif run_kind == "audit":
            user_prompt = build_audit_user_prompt(
                focus=problem,
                lens=lens,
                slot_index=slot_num,
                total_slots=len(lenses),
                sibling_lenses=lenses,
                repo_manifest=repo_manifest,
                context_blocks=context_blocks,
                today=anchor,
            )
        else:
            slot_ctx = None if should_exclude_context(lens) else context_blocks
            user_prompt = build_user_prompt(
                problem=problem,
                lens=lens,
                slot_index=slot_num,
                total_slots=len(lenses),
                sibling_lenses=lenses,
                context_blocks=slot_ctx,
                today=anchor,
                domain_pace=domain_pace,
            )
        res = run_single_researcher(
            slot=slot_num,
            slug=lens.slug,
            title=lens.title,
            kind=lens.kind,
            system_prompt=sys_prompts_by_mode[eff_search_mode],
            user_prompt=user_prompt,
            api_key=api_key,
            budget=budget,
            provider=provider,
            model=model,
            search_mode=eff_search_mode,
            max_searches=max_searches,
            max_turns=max_turns,
            max_tokens=max_tokens,
            fetch_max_chars=fetch_max_chars,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            full_precision=full_precision,
            api_base=api_base,
            timeout=timeout_s,
            tavily_api_key=tavily_api_key,
            tavily_api_url=args.tavily_api_url,
            exa_api_key=exa_api_key,
            exa_api_url=args.exa_api_url,
            yield_check=active_yield_check,
            run_kind=run_kind,
            code_context=code_context,
        )
        # Checkpoint atomically right away
        meta_obj = res.to_meta_dict()
        meta_obj["context_excluded"] = ctx_excluded
        if prior_attempt_cost > 0:
            meta_obj["prior_attempts_cost_usd"] = round(prior_attempt_cost, 6)
        if prior_attempt_exa_cost > 0:
            meta_obj["prior_attempts_exa_cost_usd"] = round(prior_attempt_exa_cost, 6)
        if run_kind == "verify" and verify_claims is not None:
            meta_obj["claim"] = verify_claims[slot_num - 1].claim
            meta_obj["primary_url"] = verify_claims[slot_num - 1].primary_url
        if run_kind == "audit":
            sev = _extract_audit_severities(res.report_md)
            meta_obj["severity_counts"] = sev
            inspected_set = set(meta_obj.get("files_read") or []) | set(meta_obj.get("code_searched_files") or [])
            meta_obj["uninspected_cited_files"] = _extract_uninspected_file_citations(
                res.report_md,
                repo_files=repo_file_list,
                inspected_files=inspected_set,
            )
        _atomic_write_text(meta_dir / f"{slot_num:02d}_{lens.slug}.json", json.dumps(meta_obj, ensure_ascii=False, indent=2))
        if res.report_md:
            tps_note = f" · **Speed:** {meta_obj['avg_tok_per_s']:.1f} tok/s" if meta_obj.get("avg_tok_per_s") else ""
            eng_note = f" · **Engine:** `{eff_search_mode}`" if search_mode == "hybrid" else ""
            iso_note = " · **Context:** physically excluded" if (run_kind == "research" and ctx_excluded) else ""
            if run_kind == "audit":
                n_comp = len(meta_obj.get("complete_files_read") or [])
                n_part = len(meta_obj.get("partial_files_read") or [])
                sev_str = _format_audit_severities_cell(meta_obj.get("severity_counts") or {})
                header = (
                    f"# Code Auditor {slot_num:02d}/{len(lenses):02d}: {lens.title}\n"
                    f"- **Lens slug:** `{lens.slug}` (`{lens.kind}`)\n"
                    f"- **Model:** `{res.model}` · **Turns:** {res.turns} · **Duration:** {res.duration_s:.1f}s · "
                    f"**Cost:** `${res.cost_usd:.4f}`{tps_note} · **Files Read:** {n_comp + n_part} "
                    f"(`{n_comp}` full / `{n_part}` partial) · **Findings:** `{sev_str}`\n\n"
                )
                footer = _build_verified_audit_footer(meta_obj, repo_files=repo_file_list, report_text=res.report_md)
            else:
                role_hdr = "Cold Auditor" if run_kind == "verify" else "Researcher"
                header = (
                    f"# {role_hdr} {slot_num:02d}/{len(lenses):02d}: {lens.title}\n"
                    f"- **Lens slug:** `{lens.slug}` (`{lens.kind}`){eng_note}{iso_note}\n"
                    f"- **Model:** `{res.model}` · **Turns:** {res.turns} · **Duration:** {res.duration_s:.1f}s · "
                    f"**Cost:** `${res.cost_usd:.4f}`{tps_note} · **Sources:** {meta_obj['unique_source_count']} "
                    f"(`{len(meta_obj['fetched_urls'])}` fetched)\n\n"
                )
                footer = _build_verified_audit_footer(meta_obj)
            _atomic_write_text(rpt_file, header + res.report_md + "\n" + footer)
        elif rpt_file.is_file():
            rpt_file.unlink()
        return res

    def _run_pool() -> None:
        if not pending_slots:
            return
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {}
            for i, (s, l) in enumerate(pending_slots):
                if stagger_s > 0.0 and 0 < i < concurrency:
                    time.sleep(stagger_s)
                futs[pool.submit(_worker, s, l)] = (s, l)
            for fut in as_completed(futs):
                s, l = futs[fut]
                res = fut.result()
                m = res.to_meta_dict()
                flags = _thinness_flags(m, search_mode=search_mode, report_text=res.report_md, run_kind=run_kind)
                flag_str = f" [{', '.join(flags)}]" if flags else ""
                tps_str = f"  {m['avg_tok_per_s']:5.1f}t/s" if m.get("avg_tok_per_s") else ""
                eng_str = f" [{m['search_engine']}]" if search_mode == "hybrid" and m.get("search_engine") else ""
                if run_kind == "audit":
                    n_f = int(m.get("unique_files_read_count") or 0)
                    n_c = len(m.get("complete_files_read") or [])
                    sev = _extract_audit_severities(res.report_md)
                    sev_s = f"C:{sev['CRITICAL']}/H:{sev['HIGH']}/M:{sev['MEDIUM']}/L:{sev['LOW']}"
                    print(
                        f"  [{s:02d}/{len(lenses):02d}] {res.status.upper():13s} {l.slug:38s} "
                        f"{m['words']:4d}w  {n_f:2d}f({n_c:2d}full)  {sev_s:15s}  "
                        f"${res.cost_usd:.4f}  {res.duration_s:5.1f}s{tps_str}{flag_str}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{s:02d}/{len(lenses):02d}] {res.status.upper():13s} {l.slug:34s} "
                        f"{m['words']:4d}w  {m['unique_source_count']:2d}src/{len(m['fetched_urls']):2d}f  "
                        f"${res.cost_usd:.4f}  {res.duration_s:5.1f}s{tps_str}{eng_str}{flag_str}",
                        flush=True,
                    )

    use_managed_server = ((is_local_preset and is_loopback) or bool(args.auto_server)) and bool(pending_slots)
    if use_managed_server:
        slots_to_launch = (
            max(1, int(args.server_slots))
            if getattr(args, "server_slots_explicit", False) and args.server_slots is not None
            else max(1, min(DEFAULT_INKLING_SLOTS, len(pending_slots), concurrency))
        )
        mgr = ManagedInklingServer(
            api_base=api_base,
            auto_launch=bool(args.auto_server),
            server_exe=server_exe,
            model_path=model_path,
            dspark_path=dspark_path,
            alias=model,
            ctx_size=int(args.server_ctx),
            slots=slots_to_launch,
            kv_type=str(args.server_kv_type),
            kv_type_k=(str(args.server_kv_k).strip() if getattr(args, "server_kv_k", "") else None),
            kv_type_v=(str(args.server_kv_v).strip() if getattr(args, "server_kv_v", "") else None),
            kv_unified=not bool(args.no_kv_unified),
            fit=bool(args.server_fit),
            use_dspark=use_dspark,
            temp=temperature,
            top_p=float(active_preset.get("default_top_p", 1.0)),
            top_k=int(active_preset.get("default_top_k", 0)),
            min_p=float(active_preset.get("default_min_p", 0.0)),
            reasoning_format=str(active_preset.get("reasoning_format", "")),
            extra_args=active_preset.get("server_extra_args"),
            force_gpu=bool(args.force_gpu),
            log_path=run_dir / "llama-server.log",
        )
        try:
            with mgr:
                if mgr.reused:
                    print(f"Local server: reusing healthy server at {api_base}", flush=True)
                elif mgr.started_by_us:
                    print(
                        f"Local server: started {model_path.name} on {api_base} in {mgr.load_s:.1f}s "
                        f"(slots={slots_to_launch}, ctx={args.server_ctx}, kv={kv_disp}, "
                        f"dspark={'ON' if use_dspark else 'OFF'})",
                        flush=True,
                    )
                _run_pool()
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        finally:
            if mgr.started_by_us:
                print("Local server: shut down cleanly (GPU VRAM released).", flush=True)
    else:
        _run_pool()

    summary = _build_summary(run_dir)
    _atomic_write_text(run_dir / "SUMMARY.json", json.dumps(summary, ensure_ascii=False, indent=2))
    packet_path, est_tokens = _write_synthesis_packet(run_dir, today=anchor)

    hosts_note = f" | Hosts: {', '.join(summary['routed_providers'])}" if summary.get("routed_providers") else ""
    tps_done = f" | Avg Speed: {summary['avg_tok_per_s']:.1f} tok/s" if summary.get("avg_tok_per_s") else ""
    exa_done = (
        f" | Exa Searches: {summary['total_exa_search_calls']} (${summary['total_exa_cost_usd']:.4f} credits)"
        if use_direct_exa or summary.get("total_exa_search_calls")
        else ""
    )
    tavily_done = f" | Tavily Searches: {summary['total_tavily_search_calls']}" if search_mode == "tavily" or summary.get("total_tavily_search_calls") else ""
    local_done = f" | Local Searches: {summary['total_local_search_calls']}" if search_mode in {"local", "local-hybrid"} or summary.get("total_local_search_calls") else ""
    yield_done = f", yielded={summary['yielded_count']}" if summary.get("yielded_count") else ""
    audit_done = ""
    if run_kind == "audit":
        sc = summary.get("severity_counts") or {}
        audit_done = (
            f" | Files Read: {summary.get('files_read_count', 0)}/{summary.get('repo_total_files', 0)} "
            f"({summary.get('complete_files_read_count', 0)} full) | "
            f"Findings: {_format_audit_severities_cell(sc)}"
        )
    print(
        f"\nDONE: {summary['ok_count']}/{summary['total_count']} ok "
        f"(thin={summary['thin_count']}, halted={summary['halted_count']}{yield_done}, err={summary['error_count']}) | "
        f"Total Cost: ${summary['total_cost_usd']:.4f}"
        + audit_done
        + (f" | dl Counted Tok: {summary['total_dl_counted_tokens']:,}" if provider == "dl" else "")
        + tps_done
        + local_done
        + exa_done
        + tavily_done
        + hosts_note
    )
    print(f"Synthesis Packet (unfiltered, ~{est_tokens:,} est tok): {packet_path}")
    if est_tokens > 90_000:
        print("NOTE: Packet exceeds ~90K tokens — synthesize in a fresh long-context frontier model session so every report is read in full.")
    if run_kind == "research":
        verify_search = "hybrid" if local_search_ready else ("exa" if exa_key_present else "free")
        print(
            f'Recommended Wave-2 Cold Red-Team (default after synthesis): '
            f'agent-research-swarm verify --from-run "{run_dir}" --claims-file "<top_claims.json>" --search {verify_search}'
        )
    if summary.get("yielded_count", 0) > 0:
        sub_cmd = "audit" if run_kind == "audit" else ("verify" if run_kind == "verify" else "run")
        print(f'YIELDED cleanly for higher-priority GPU job. Resume with: agent-research-swarm {sub_cmd} --resume "{run_dir}"' + (" --auto-server" if args.auto_server else ""))
        return 75
    return 0 if summary["ok_count"] > 0 else 1


def _resolve_runtime_knobs(
    args: argparse.Namespace,
    plan: dict[str, Any] | None,
    *,
    default_concurrency_override: int | None = None,
    default_max_searches_override: int | None = None,
    default_max_turns_override: int | None = None,
    default_search_override: str | None = None,
) -> tuple[str, str, str, str, str, int, int, int | None, int, str, bool, int, float, float]:
    provider, api_base, key_env, search_mode = _resolve_provider_settings(
        args,
        plan,
        default_search_override=default_search_override,
    )
    preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["openrouter"])
    default_model = str(preset.get("default_model", DEFAULT_MODEL))
    def_searches = default_max_searches_override if default_max_searches_override is not None else 6
    def_turns = default_max_turns_override if default_max_turns_override is not None else 8
    if plan is not None:
        model = (
            args.model
            if args.model_explicit
            else (default_model if getattr(args, "provider_explicit", False) else str(plan.get("model", default_model)))
        )
        max_searches = args.max_searches if args.max_searches_explicit else int(plan.get("max_searches", def_searches))
        max_turns = args.max_turns if args.max_turns_explicit else int(plan.get("max_turns", def_turns))
        max_tokens = args.max_tokens if args.max_tokens_explicit else plan.get("max_tokens", None)
        fetch_max_chars = _clamp_fetch_max_chars(
            args.fetch_max_chars
            if getattr(args, "fetch_max_chars_explicit", False)
            else plan.get("fetch_max_chars", DEFAULT_FETCH_MAX_CHARS)
        )
        reasoning_effort = args.reasoning_effort if args.reasoning_explicit else str(plan.get("reasoning_effort", "medium"))
        full_precision = (not args.allow_any_quant) if args.allow_any_quant_explicit else bool(plan.get("full_precision", True))
        default_conc = default_concurrency_override or int(preset.get("default_concurrency", 8))
        concurrency_target = (
            int(args.concurrency)
            if getattr(args, "concurrency_explicit", False)
            else int(plan.get("concurrency", default_conc))
        )
        default_temp = float(preset.get("default_temperature", 0.4))
        temperature = (
            float(args.temperature)
            if getattr(args, "temperature_explicit", False) and args.temperature is not None
            else float(plan.get("temperature", default_temp))
        )
        default_to = float(preset.get("default_timeout", 120.0))
        timeout_s = (
            float(args.timeout)
            if getattr(args, "timeout_explicit", False)
            else float(plan.get("timeout", default_to))
        )
    else:
        model = args.model if getattr(args, "model_explicit", False) else default_model
        max_searches = int(args.max_searches) if getattr(args, "max_searches_explicit", False) else (
            default_max_searches_override if default_max_searches_override is not None else int(args.max_searches)
        )
        max_turns = int(args.max_turns) if getattr(args, "max_turns_explicit", False) else (
            default_max_turns_override if default_max_turns_override is not None else int(args.max_turns)
        )
        max_tokens = args.max_tokens
        fetch_max_chars = _clamp_fetch_max_chars(getattr(args, "fetch_max_chars", DEFAULT_FETCH_MAX_CHARS))
        reasoning_effort = args.reasoning_effort
        full_precision = not args.allow_any_quant
        default_conc = default_concurrency_override or int(preset.get("default_concurrency", 8))
        concurrency_target = (
            int(args.concurrency)
            if getattr(args, "concurrency_explicit", False)
            else default_conc
        )
        temperature = (
            float(args.temperature)
            if getattr(args, "temperature_explicit", False) and args.temperature is not None
            else float(preset.get("default_temperature", 0.4))
        )
        timeout_s = (
            float(args.timeout)
            if getattr(args, "timeout_explicit", False)
            else float(preset.get("default_timeout", 120.0))
        )
    return (
        provider,
        api_base,
        key_env,
        search_mode,
        model,
        max_searches,
        max_turns,
        max_tokens,
        fetch_max_chars,
        reasoning_effort,
        full_precision,
        concurrency_target,
        temperature,
        timeout_s,
    )


def cmd_run(args: argparse.Namespace) -> int:
    anchor_date: dt.date | None = None
    if args.resume:
        run_dir = Path(args.resume)
        plan_path = run_dir / "plan.json"
        if not plan_path.is_file():
            raise SystemExit(f"ERROR: Cannot --resume; missing {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan.get("run_kind") == "verify":
            return cmd_verify(args)
        if plan.get("run_kind") == "audit":
            return cmd_audit(args)
        if not getattr(args, "max_cost_explicit", False) and plan.get("max_cost_usd") is not None:
            args.max_cost = float(plan["max_cost_usd"])
        problem = str(plan["problem"])
        context_blocks = [(c["label"], c["content"]) for c in plan.get("context_blocks", [])]
        lenses = [Lens(**d) for d in plan["lenses"]]
        domain_pace = str(plan.get("domain_pace") or "normal")
        if plan.get("anchor_date"):
            try:
                anchor_date = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
            except ValueError:
                anchor_date = None
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(args, plan)
    else:
        problem = _load_problem(args)
        context_blocks = _load_context_files(args.context_file)
        domain_pace = str(getattr(args, "domain_pace", "normal") or "normal")
        lenses = _resolve_lenses(args)
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(args, None)
        if args.out_dir:
            run_dir = Path(args.out_dir)
        else:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            prefix_map = {
                "inkling": "inkling-swarm",
                "qwen38-riemann": "qwen38-swarm",
                "muse-glimmer": "glimmer15-swarm",
                "qwen4-35b": "qwen4-swarm",
            }
            prefix = prefix_map.get(provider, "research-swarm")
            run_dir = _resolve_runs_root() / f"{prefix}-{ts}-{_slugify(problem)}"

    findings = lint_swarm_plan(problem, lenses)
    return _execute_swarm_run(
        args=args,
        run_kind="research",
        run_dir=run_dir,
        problem=problem,
        lenses=lenses,
        context_blocks=context_blocks,
        domain_pace=domain_pace,
        provider=provider,
        api_base=api_base,
        key_env=key_env,
        search_mode=search_mode,
        model=model,
        max_searches=max_searches,
        max_turns=max_turns,
        max_tokens=max_tokens,
        fetch_max_chars=fetch_max_chars,
        reasoning_effort=reasoning_effort,
        full_precision=full_precision,
        concurrency_target=concurrency_target,
        temperature=temperature,
        timeout_s=timeout_s,
        findings=findings,
        anchor_date=anchor_date,
    )


def cmd_verify(args: argparse.Namespace) -> int:
    """Wave-2 cold non-owning adversarial verification of top 3-5 load-bearing claims."""
    anchor_date: dt.date | None = None
    wave1_run_dir: str | None = None
    if args.resume:
        run_dir = Path(args.resume)
        plan_path = run_dir / "plan.json"
        if not plan_path.is_file():
            raise SystemExit(f"ERROR: Cannot --resume; missing {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        verify_claims = [VerifyClaim(**d) for d in plan.get("verify_claims") or []]
        if not verify_claims:
            raise SystemExit(f"ERROR: {plan_path} is not a Wave-2 verify run (missing verify_claims).")
        if not getattr(args, "max_cost_explicit", False) and plan.get("max_cost_usd") is not None:
            args.max_cost = float(plan["max_cost_usd"])
        lenses = [Lens(**d) for d in plan["lenses"]]
        target_constraints = str(plan.get("target_constraints") or "")
        wave1_run_dir = plan.get("wave1_run_dir")
        problem = str(plan.get("problem") or "Wave-2 Cold Red-Team Audit")
        if plan.get("anchor_date"):
            try:
                anchor_date = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
            except ValueError:
                anchor_date = None
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(
            args,
            plan,
            default_concurrency_override=5,
            default_max_searches_override=12,
            default_max_turns_override=14,
        )
    else:
        claims_file = Path(args.claims_file) if getattr(args, "claims_file", None) else None
        if claims_file is not None and not claims_file.is_file():
            raise SystemExit(f"ERROR: --claims-file not found: {claims_file}")
        try:
            verify_claims = parse_verify_claims(getattr(args, "claim", None) or (), claims_file)
        except ValueError as exc:
            raise SystemExit(f"ERROR: {exc}") from exc

        lenses = []
        seen_slugs: dict[str, int] = {}
        for idx, vc in enumerate(verify_claims, start=1):
            base_l = verify_claim_to_lens(idx, vc)
            n = seen_slugs.get(base_l.slug, 0)
            seen_slugs[base_l.slug] = n + 1
            slug = base_l.slug if n == 0 else f"{base_l.slug}-{n + 1}"
            lenses.append(Lens(slug, base_l.title, base_l.territory, base_l.where_to_look, base_l.anti_blindspot_note, base_l.kind))

        target_constraints = str(getattr(args, "target_constraints", "") or "").strip()
        from_run = getattr(args, "from_run", None)
        if from_run:
            wave1_run_dir = str(Path(from_run).resolve())
        problem = f"Wave-2 Cold Red-Team / Supersession Audit ({len(verify_claims)} bare claims)"
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(
            args,
            None,
            default_concurrency_override=5,
            default_max_searches_override=12,
            default_max_turns_override=14,
        )

        if args.out_dir:
            run_dir = Path(args.out_dir)
        elif from_run:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = Path(from_run) / f"verify-{ts}"
        else:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = _resolve_runs_root() / f"deepseek-verify-{ts}-{_slugify(verify_claims[0].title or verify_claims[0].claim)}"

    return _execute_swarm_run(
        args=args,
        run_kind="verify",
        run_dir=run_dir,
        problem=problem,
        lenses=lenses,
        context_blocks=[],
        domain_pace="fast",
        provider=provider,
        api_base=api_base,
        key_env=key_env,
        search_mode=search_mode,
        model=model,
        max_searches=max_searches,
        max_turns=max_turns,
        max_tokens=max_tokens,
        fetch_max_chars=fetch_max_chars,
        reasoning_effort=reasoning_effort,
        full_precision=full_precision,
        concurrency_target=concurrency_target,
        temperature=temperature,
        timeout_s=timeout_s,
        findings=[],
        verify_claims=verify_claims,
        target_constraints=target_constraints,
        wave1_run_dir=wave1_run_dir,
        anchor_date=anchor_date,
    )


def _load_audit_focus(args: argparse.Namespace, target_name: str) -> str:
    focus_file = getattr(args, "focus_file", None) or getattr(args, "problem_file", None)
    if focus_file:
        p = Path(focus_file)
        if not p.is_file():
            raise SystemExit(f"ERROR: --focus-file not found: {p}")
        text = p.read_text(encoding="utf-8-sig").strip()
        if text:
            return text
    raw = getattr(args, "focus", None) or getattr(args, "problem", None)
    if raw == "-":
        text = sys.stdin.read().strip()
        if text:
            return text
    elif raw and str(raw).strip():
        return str(raw).strip()
    return (
        f"Comprehensive bug-finding, edge-case auditing, test-gap detection, and high-ROI improvement review "
        f"of local codebase `{target_name}`. Hunt for real logic/numerical/state/concurrency/interface/Windows/security "
        f"defects directly in the source files on disk and propose concrete fixes and falsification tests."
    )


def _resolve_audit_lenses(args: argparse.Namespace) -> list[Lens]:
    count = int(getattr(args, "count", len(AUDIT_CORE_12_LENSES)))
    lenses_file = getattr(args, "lenses_file", None)
    ensure_wildcards = not bool(getattr(args, "no_wildcards", False))
    if lenses_file:
        loaded = load_custom_lenses(
            Path(lenses_file),
            count=count if getattr(args, "count_explicit", False) else None,
            ensure_wildcards=False,
            domain_pace="normal",
        )
        if ensure_wildcards:
            target = count if getattr(args, "count_explicit", False) else len(loaded)
            min_wild = 0 if target < 3 else (1 if target < 15 else 2)
            have_wild = sum(1 for l in loaded if l.kind == "wildcard")
            have_contra = sum(1 for l in loaded if l.kind == "contrarian")
            extras: list[Lens] = []
            if target >= 5 and have_contra == 0:
                extras.append(next(l for l in ALL_20_AUDIT_LENSES if l.kind == "contrarian"))
            audit_wilds = [l for l in ALL_20_AUDIT_LENSES if l.kind == "wildcard"]
            need_wild = max(0, min_wild - have_wild)
            for w in audit_wilds:
                if len([e for e in extras if e.kind == "wildcard"]) >= need_wild:
                    break
                if w.slug not in {l.slug for l in loaded}:
                    extras.append(w)
            if extras:
                if getattr(args, "count_explicit", False) and len(loaded) + len(extras) > count:
                    keep = max(0, count - len(extras))
                    loaded = loaded[:keep] + extras
                else:
                    loaded = loaded + extras
        return loaded
    return select_audit_lenses(count)


def cmd_audit(args: argparse.Namespace) -> int:
    """Direct parallel local codebase bug-finding, edge-case auditing, and improvement swarm."""
    anchor_date: dt.date | None = None
    if args.resume:
        run_dir = Path(args.resume)
        plan_path = run_dir / "plan.json"
        if not plan_path.is_file():
            raise SystemExit(f"ERROR: Cannot --resume; missing {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        audit_meta = plan.get("audit_target") or {}
        target_str = str(audit_meta.get("target_path") or "").strip()
        if not target_str:
            raise SystemExit(f"ERROR: {plan_path} is not a codebase audit run (missing audit_target).")
        if not getattr(args, "max_cost_explicit", False) and plan.get("max_cost_usd") is not None:
            args.max_cost = float(plan["max_cost_usd"])
        try:
            code_ctx = CodebaseContext(
                target_path=Path(target_str),
                include_globs=tuple(audit_meta.get("include_globs") or ()),
                exclude_globs=tuple(audit_meta.get("exclude_globs") or ()),
                git_diff_ref=str(audit_meta.get("git_diff_ref") or ""),
            )
        except FileNotFoundError as exc:
            raise SystemExit(f"ERROR: {exc}") from exc
        repo_manifest, repo_stats = build_repo_manifest(code_ctx)
        problem = str(plan.get("problem") or _load_audit_focus(args, code_ctx.display_name))
        context_blocks = [(c["label"], c["content"]) for c in plan.get("context_blocks", [])]
        lenses = [Lens(**d) for d in plan["lenses"]]
        if plan.get("anchor_date"):
            try:
                anchor_date = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
            except ValueError:
                anchor_date = None
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(
            args,
            plan,
            default_concurrency_override=8,
            default_max_searches_override=0,
            default_max_turns_override=14,
            default_search_override="none",
        )
    else:
        raw_target = getattr(args, "target", None)
        if not raw_target:
            raise SystemExit("ERROR: Provide --target <path-to-repo-or-file> (or --resume <run_dir>).")
        try:
            code_ctx = CodebaseContext(
                target_path=Path(raw_target),
                include_globs=tuple(getattr(args, "include", None) or ()),
                exclude_globs=tuple(getattr(args, "exclude", None) or ()),
                git_diff_ref=str(getattr(args, "git_diff", "") or ""),
            )
        except FileNotFoundError as exc:
            raise SystemExit(f"ERROR: {exc}") from exc

        repo_manifest, repo_stats = build_repo_manifest(code_ctx)
        if int(repo_stats.get("total_files") or 0) == 0:
            raise SystemExit(
                f"ERROR: No readable non-secret source files found under {code_ctx.target_path}. "
                "Check --target, --include, or --exclude filters."
            )

        problem = _load_audit_focus(args, code_ctx.display_name)
        context_blocks = _load_context_files(getattr(args, "context_file", None))
        lenses = _resolve_audit_lenses(args)
        (
            provider, api_base, key_env, search_mode, model,
            max_searches, max_turns, max_tokens, fetch_max_chars, reasoning_effort,
            full_precision, concurrency_target, temperature, timeout_s,
        ) = _resolve_runtime_knobs(
            args,
            None,
            default_concurrency_override=8,
            default_max_searches_override=6 if getattr(args, "search_explicit", False) and str(args.search) != "none" else 0,
            default_max_turns_override=14,
            default_search_override="none",
        )

        if getattr(args, "preview", False):
            has_git = bool(code_ctx.git_diff_ref or code_ctx.is_git_repo())
            sys_prompt = build_audit_system_prompt(
                has_git_diff=has_git,
                search_mode=search_mode,
                max_searches=max_searches,
            )
            print("=== AUDIT TARGET MANIFEST ===")
            print(repo_manifest)
            print()
            print("=== SYSTEM PROMPT (IDENTICAL FOR ALL AUDITORS) ===")
            print(sys_prompt)
            print()
            slot_arg = getattr(args, "slot", None)
            slots_to_show = [slot_arg] if slot_arg else [1]
            if not slot_arg:
                for i, l in enumerate(lenses, start=1):
                    if l.kind == "wildcard" and i not in slots_to_show:
                        slots_to_show.append(i)
                        break
            for slot_num in slots_to_show:
                if slot_num < 1 or slot_num > len(lenses):
                    raise SystemExit(f"ERROR: --slot {slot_num} out of range 1..{len(lenses)}")
                lens = lenses[slot_num - 1]
                up = build_audit_user_prompt(
                    focus=problem,
                    lens=lens,
                    slot_index=slot_num,
                    total_slots=len(lenses),
                    sibling_lenses=lenses,
                    repo_manifest=repo_manifest,
                    context_blocks=context_blocks,
                )
                print(f"=== SAMPLE USER PROMPT: SLOT {slot_num:02d}/{len(lenses):02d} ({lens.slug}, kind={lens.kind}) ===")
                print(up)
                print()
            return 0

        if args.out_dir:
            run_dir = Path(args.out_dir)
        else:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            prefix_map = {
                "inkling": "inkling-audit",
                "qwen38-riemann": "qwen38-audit",
                "muse-glimmer": "glimmer15-audit",
                "qwen4-35b": "qwen4-audit",
            }
            prefix = prefix_map.get(provider, "deepseek-audit")
            run_dir = _resolve_runs_root() / f"{prefix}-{ts}-{_slugify(code_ctx.display_name)}"

    return _execute_swarm_run(
        args=args,
        run_kind="audit",
        run_dir=run_dir,
        problem=problem,
        lenses=lenses,
        context_blocks=context_blocks,
        domain_pace="normal",
        provider=provider,
        api_base=api_base,
        key_env=key_env,
        search_mode=search_mode,
        model=model,
        max_searches=max_searches,
        max_turns=max_turns,
        max_tokens=max_tokens,
        fetch_max_chars=fetch_max_chars,
        reasoning_effort=reasoning_effort,
        full_precision=full_precision,
        concurrency_target=concurrency_target,
        temperature=temperature,
        timeout_s=timeout_s,
        findings=[],
        anchor_date=anchor_date,
        code_context=code_ctx,
        repo_manifest=repo_manifest,
        repo_stats=repo_stats,
    )


# ---------------------------------------------------------------------------
# Subcommands: inspect & packet
# ---------------------------------------------------------------------------
def _load_run_metas(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise SystemExit(f"ERROR: Not a swarm run directory (missing {plan_path})")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    meta_dir = run_dir / "meta"
    metas: list[dict[str, Any]] = []
    if meta_dir.is_dir():
        for p in sorted(meta_dir.glob("*.json")):
            try:
                metas.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    metas.sort(key=lambda m: int(m.get("slot") or 0))
    return plan, metas


def _read_report_for_meta(run_dir: Path, meta: dict[str, Any]) -> str | None:
    slot = int(meta.get("slot") or 0)
    slug = str(meta.get("slug") or "")
    rpt = run_dir / "reports" / f"{slot:02d}_{slug}.md"
    if rpt.is_file():
        try:
            return rpt.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    return None


def _build_summary(run_dir: Path) -> dict[str, Any]:
    plan, metas = _load_run_metas(run_dir)
    search_mode = str(plan.get("search_mode") or "parallel-fast")
    run_kind = str(plan.get("run_kind") or "research")
    ok_count = sum(1 for m in metas if m.get("status") == "ok")
    halted_count = sum(1 for m in metas if m.get("status") == "budget_halted")
    yielded_count = sum(1 for m in metas if m.get("status") == "yielded")
    error_count = sum(1 for m in metas if m.get("status") == "error")
    thin_slots: list[dict[str, Any]] = []
    for m in metas:
        rpt_txt = _read_report_for_meta(run_dir, m) if m.get("truncation_signals") is None else None
        flags = _thinness_flags(m, search_mode=search_mode, report_text=rpt_txt, run_kind=run_kind)
        if flags and m.get("status") == "ok":
            thin_slots.append({"slot": m.get("slot"), "slug": m.get("slug"), "flags": flags})

    routed_hosts: list[str] = []
    for m in metas:
        for h in m.get("routed_providers") or []:
            if h and h not in routed_hosts:
                routed_hosts.append(str(h))

    tps_vals = [float(m["avg_tok_per_s"]) for m in metas if float(m.get("avg_tok_per_s") or 0.0) > 0]
    avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_kind": run_kind,
        "provider": plan.get("provider", "openrouter"),
        "routed_providers": routed_hosts,
        "full_precision": plan.get("full_precision", True),
        "model": plan.get("model"),
        "search_mode": search_mode,
        "total_count": len(plan.get("lenses") or []),
        "completed_meta_count": len(metas),
        "ok_count": ok_count,
        "thin_count": len(thin_slots),
        "halted_count": halted_count,
        "yielded_count": yielded_count,
        "error_count": error_count,
        "total_prompt_tokens": sum(int(m.get("prompt_tokens") or 0) for m in metas),
        "total_completion_tokens": sum(int(m.get("completion_tokens") or 0) for m in metas),
        "total_cached_tokens": sum(int(m.get("cached_tokens") or 0) for m in metas),
        "total_dl_counted_tokens": sum(int(m.get("dl_counted_tokens") or 0) for m in metas),
        "total_reasoning_chars": sum(int(m.get("reasoning_chars") or 0) for m in metas),
        "avg_tok_per_s": avg_tps,
        "total_tavily_search_calls": sum(int(m.get("tavily_search_calls") or 0) for m in metas),
        "total_exa_search_calls": sum(int(m.get("exa_search_calls") or 0) for m in metas),
        "total_exa_cost_usd": round(
            sum(float(m.get("prior_attempts_exa_cost_usd") or 0.0) + float(m.get("exa_cost_usd") or 0.0) for m in metas),
            6,
        ),
        "total_local_search_calls": sum(int(m.get("local_search_calls") or 0) for m in metas),
        "total_cost_usd": round(
            sum(
                float(m.get("prior_attempts_cost_usd") or 0.0)
                + float(m.get("cost_usd") or 0.0)
                + float(m.get("prior_attempts_exa_cost_usd") or 0.0)
                + float(m.get("exa_cost_usd") or 0.0)
                for m in metas
            ),
            6,
        ),
        "total_llm_cost_usd": round(
            sum(float(m.get("prior_attempts_cost_usd") or 0.0) + float(m.get("cost_usd") or 0.0) for m in metas),
            6,
        ),
        "independent_search_spend": {
            "exa_cost_usd": round(
                sum(float(m.get("prior_attempts_exa_cost_usd") or 0.0) + float(m.get("exa_cost_usd") or 0.0) for m in metas),
                6,
            ),
            "exa_search_calls": sum(int(m.get("exa_search_calls") or 0) for m in metas),
            "tavily_search_calls": sum(int(m.get("tavily_search_calls") or 0) for m in metas),
            "local_search_calls": sum(int(m.get("local_search_calls") or 0) for m in metas),
            "governed_by_budget_guard": True,
        },
        "total_partial_fetches": sum(len(m.get("partial_fetched_urls") or []) for m in metas),
        "thin_slots": thin_slots,
    }
    if run_kind == "audit":
        audit_target = plan.get("audit_target") or {}
        repo_files = [str(p) for p in (audit_target.get("file_paths") or []) if p]
        all_code_recs: list[dict[str, Any]] = []
        sev_totals = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "IMPROVEMENT": 0}
        for m in metas:
            for r in m.get("code_read_records") or []:
                if isinstance(r, dict):
                    all_code_recs.append(r)
            sev = m.get("severity_counts")
            if not isinstance(sev, dict):
                sev = _extract_audit_severities(_read_report_for_meta(run_dir, m))
            for k in sev_totals:
                sev_totals[k] += int(sev.get(k) or 0)
        comp_map, part_map = summarize_code_read_records(all_code_recs)
        read_set = set(comp_map.keys()) | set(part_map.keys())
        summary["audit_target_path"] = str(audit_target.get("target_path") or "")
        summary["repo_total_files"] = len(repo_files)
        summary["files_read_count"] = len(read_set)
        summary["complete_files_read_count"] = len(comp_map)
        summary["partial_files_read_count"] = len(part_map)
        summary["unread_files_count"] = len([p for p in repo_files if p not in read_set])
        summary["severity_counts"] = sev_totals
    return summary


_ARXIV_URL_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|html|pdf|e-print)|huggingface\.co/papers)/(\d{2})(\d{2})\.(\d{4,5})",
    re.IGNORECASE,
)
_ARXIV_OLD_URL_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([a-z-]+(?:\.[a-z-]+)?)/(\d{2})(\d{2})\d{3}",
    re.IGNORECASE,
)
_ARXIV_TEXT_ID_RE = re.compile(r"\barXiv:(\d{2})(\d{2})\.(\d{4,5})\b", re.IGNORECASE)
_URL_PATH_YEAR_RE = re.compile(
    r"(?:^|/)(199\d|20\d{2})(?:/|-(?:0[1-9]|1[0-2])(?:/|-|$)|\.[a-z])",
    re.IGNORECASE,
)
_BODY_URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]]+")
_VERDICT_TOKENS = r"CONFIRMED|NARROWED|SUPERSEDED|REFUTED|UNREPLICATED_FRONTIER|UNVERIFIABLE"
_VERDICT_RE = re.compile(
    rf"(?:^|\n)\s*(?:[-*+]\s*)?(?:#+\s*)?(?:[*_`~\s])*Verdict(?:[*_`~\s])*[:\-–—]?(?:[*_`~\s]|\[|<)*(?<![A-Za-z0-9])({_VERDICT_TOKENS})(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _canonical_source_key(url: str) -> str:
    u = str(url or "").strip().rstrip(".,;:!?)")
    m_new = _ARXIV_URL_ID_RE.search(u)
    if m_new:
        return f"arxiv:{m_new.group(1)}{m_new.group(2)}.{m_new.group(3)}"
    m_old = _ARXIV_OLD_URL_RE.search(u)
    if m_old:
        return f"arxiv:{m_old.group(1).lower()}/{m_old.group(2)}{m_old.group(3)}"
    low = u.lower()
    if low.startswith("http://"):
        return "https://" + u[7:]
    return u


def _year_from_url(url: str, *, max_year: int) -> int | None:
    m_new = _ARXIV_URL_ID_RE.search(url)
    if m_new:
        yy, mm = int(m_new.group(1)), int(m_new.group(2))
        if 7 <= yy <= 99 and 1 <= mm <= 12:
            y = 2000 + yy
            if 1990 <= y <= max_year:
                return y
    m_old = _ARXIV_OLD_URL_RE.search(url)
    if m_old:
        yy, mm = int(m_old.group(2)), int(m_old.group(3))
        if 1 <= mm <= 12:
            y = (1900 + yy) if yy >= 91 else (2000 + yy)
            if 1990 <= y <= max_year:
                return y
    # Inspect URL path only (skip scheme/host/query IDs)
    path_part = re.sub(r"^https?://[^/]+", "", url).split("?", 1)[0].split("#", 1)[0]
    m_path = _URL_PATH_YEAR_RE.search(path_part)
    if m_path:
        y = int(m_path.group(1))
        if 1990 <= y <= max_year:
            return y
    return None


def extract_slot_citation_years(
    meta: dict[str, Any],
    report_text: str | None = None,
    *,
    today: dt.date | None = None,
) -> dict[int, int]:
    """Compute a deduplicated {year: count} breakdown from source_dates, cited URLs & arXiv IDs."""
    cur_year = resolve_today(today).year
    max_year = cur_year + 1
    by_key: dict[str, int] = {}

    # 1. Explicit verified tool dates take highest precedence
    raw_sd = meta.get("source_dates")
    if isinstance(raw_sd, dict):
        for u, d_str in raw_sd.items():
            m_y = re.match(r"^(199\d|20\d{2})", str(d_str or "").strip())
            if not m_y:
                continue
            y = int(m_y.group(1))
            if 1990 <= y <= max_year:
                by_key[_canonical_source_key(str(u))] = y

    # 2. All retrieved/cited URLs in meta
    url_pool: list[str] = []
    for field_name in ("fetched_urls", "citation_urls", "sources"):
        vals = meta.get(field_name)
        if isinstance(vals, list):
            url_pool.extend(str(u) for u in vals if u)

    # 3. URLs and explicit arXiv:YYMM.NNNNN IDs in report prose (excluding programmatic footer)
    clean_body = (report_text or "").split(AUDIT_FOOTER_MARKER, 1)[0]
    if clean_body:
        for raw_u in _BODY_URL_RE.findall(clean_body):
            url_pool.append(raw_u.rstrip(".,;:!?)"))
        for m_id in _ARXIV_TEXT_ID_RE.finditer(clean_body):
            yy, mm, num = int(m_id.group(1)), int(m_id.group(2)), m_id.group(3)
            if 7 <= yy <= 99 and 1 <= mm <= 12:
                y = 2000 + yy
                if 1990 <= y <= max_year:
                    by_key.setdefault(f"arxiv:{yy:02d}{mm:02d}.{num}", y)

    for u in url_pool:
        key = _canonical_source_key(u)
        if not key or key in by_key:
            continue
        y = _year_from_url(u, max_year=max_year)
        if y is not None:
            by_key[key] = y

    counts: dict[int, int] = {}
    for y in by_key.values():
        counts[y] = counts.get(y, 0) + 1
    return dict(sorted(counts.items(), reverse=True))


def format_citation_years_cell(
    year_counts: dict[int, int],
    *,
    today: dt.date | None = None,
    is_classics: bool = False,
) -> str:
    """Format per-slot citation years compactly and flag stale slots relative to `today`."""
    if not year_counts:
        return "—"
    cur_y = resolve_today(today).year
    c_fut = sum(v for y, v in year_counts.items() if y > cur_y)
    c_cur = year_counts.get(cur_y, 0)
    c_prev = year_counts.get(cur_y - 1, 0)
    c_old = sum(v for y, v in year_counts.items() if y <= cur_y - 2)
    total = sum(year_counts.values())

    parts: list[str] = []
    if c_fut:
        parts.append(f">{cur_y}:{c_fut}")
    if c_cur:
        parts.append(f"{cur_y}:{c_cur}")
    if c_prev:
        parts.append(f"{cur_y - 1}:{c_prev}")
    if c_old:
        parts.append(f"<={cur_y - 2}:{c_old}")
    summary = ", ".join(parts) if parts else "—"
    if not is_classics and total >= 2 and (c_old / total) >= 0.60:
        summary += " [STALE?]"
    return summary


_TIER_LABELS: tuple[str, ...] = (
    "Recent Shifts",
    "Contrarian",
    "Graveyard/Failures",
    "Wildcard",
    "Benchmarks/Lit",
    "Territory",
    "Classics",
)


def disruption_first_sort_key(meta: dict[str, Any]) -> tuple[int, int, int]:
    """Order reports Disruption-First to prevent primacy anchoring to legacy orthodoxy.

    Order: recent-shifts -> contrarian -> graveyard/failure-modes -> wildcards ->
           benchmarks/literature -> remaining territories -> classics.
    """
    slug = str(meta.get("slug") or "").lower()
    kind = str(meta.get("kind") or "territory").lower()
    slot = int(meta.get("slot") or 0)

    if slug == "frontier-paradigm-shift-12m" or slug.startswith("frontier-paradigm"):
        return (0, 0, slot)
    if slug in {"recent-shifts-and-stale-audit", "recent-2025-2026-shifts"} or slug.startswith("recent-shifts"):
        return (0, 1, slot)
    if kind == "contrarian" or "contrarian" in slug:
        return (1, 0, slot)
    if slug == "graveyard-and-failure-modes":
        return (2, 0, slot)
    if slug in {"adversarial-tail-risk", "benchmark-gaming-and-goodhart", "negative-space-unsolved-gaps"} or any(
        tok in slug for tok in ("graveyard", "failure-mode", "anti-pattern")
    ):
        return (2, 1, slot)
    if kind == "wildcard" or slug.startswith("wildcard"):
        return (3, 0, slot)
    bench_lit_rank = {
        "empirical-benchmarks": 0,
        "verification-and-falsification": 1,
        "academic-literature": 2,
        "practitioner-postmortems": 3,
        "oss-issues-and-patches": 4,
        "adjacent-field-transfer": 5,
        "algorithmic-representation-shift": 6,
        "specs-standards-internals": 7,
    }
    if slug in bench_lit_rank:
        return (4, bench_lit_rank[slug], slot)
    if slug in {"forgotten-classics-and-boring-tech", "historical-patents-and-industrial"}:
        return (6, 0 if slug == "forgotten-classics-and-boring-tech" else 1, slot)
    return (5, 0, slot)


def _extract_verify_verdict(report_text: str | None) -> str:
    if not report_text:
        return "—"
    body = report_text.split(AUDIT_FOOTER_MARKER, 1)[0]
    m = _VERDICT_RE.search(body)
    return m.group(1).upper() if m else "UNPARSED"


def _write_synthesis_packet(run_dir: Path, *, today: dt.date | None = None) -> tuple[Path, int]:
    """Assemble EVERY completed researcher's FULL, UNFILTERED report in Disruption-First order."""
    plan, metas = _load_run_metas(run_dir)
    summary = _build_summary(run_dir)
    search_mode = str(plan.get("search_mode") or "parallel-fast")
    run_kind = str(plan.get("run_kind") or "research")
    domain_pace = str(plan.get("domain_pace") or "normal")
    reports_dir = run_dir / "reports"

    anchor = today
    if anchor is None and plan.get("anchor_date"):
        try:
            anchor = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
        except ValueError:
            anchor = None
    win = format_temporal_windows(anchor)
    anchor_dt = dt.date.fromisoformat(win["today"])

    # Pre-load report texts & per-slot citation-year / severity breakdowns
    report_bodies: dict[int, str] = {}
    slot_years: dict[int, dict[int, int]] = {}
    slot_sevs: dict[int, dict[str, int]] = {}
    corpus_years: dict[int, int] = {}
    for m in metas:
        slot = int(m.get("slot") or 0)
        body = _read_report_for_meta(run_dir, m)
        if body is not None:
            report_bodies[slot] = body
        if run_kind == "audit":
            sev = m.get("severity_counts")
            slot_sevs[slot] = sev if isinstance(sev, dict) else _extract_audit_severities(body)
        else:
            yc = extract_slot_citation_years(m, body, today=anchor_dt)
            slot_years[slot] = yc
            for y, c in yc.items():
                corpus_years[y] = corpus_years.get(y, 0) + c

    if run_kind == "verify":
        ordered_metas = list(metas)
    elif run_kind == "audit":
        ordered_metas = sorted(metas, key=lambda m: _audit_severity_sort_key(m, slot_sevs.get(int(m.get("slot") or 0), {})))
    else:
        ordered_metas = sorted(metas, key=disruption_first_sort_key)

    corpus_year_str = (
        " · ".join(f"`{y}`: {c}" for y, c in sorted(corpus_years.items(), reverse=True))
        if corpus_years
        else "*(no dated URLs / arXiv IDs detected)*"
    )

    all_raw_records: list[dict[str, Any]] = []
    legacy_complete_urls: set[str] = set()
    legacy_partial_records: dict[str, dict[str, Any]] = {}
    for m in ordered_metas:
        recs = [r for r in (m.get("fetch_records") or []) if isinstance(r, dict)]
        if recs:
            all_raw_records.extend(recs)
        else:
            for u in dedup_urls([str(x).strip() for x in (m.get("fetched_urls") or []) if str(x).strip()]):
                legacy_complete_urls.add(u)
            for u in dedup_urls([str(x).strip() for x in (m.get("partial_fetched_urls") or []) if str(x).strip()]):
                legacy_partial_records.setdefault(u, {"url": u, "truncated": True})

    pkt_complete_map, pkt_partial_records = summarize_fetch_records(all_raw_records)
    pkt_complete_urls: set[str] = set(pkt_complete_map.keys()) | legacy_complete_urls
    for cu, lrec in legacy_partial_records.items():
        if cu not in pkt_complete_urls:
            pkt_partial_records.setdefault(cu, lrec)
    for cu in pkt_complete_urls:
        pkt_partial_records.pop(cu, None)

    provenance_summary_lines: list[str] = [
        f"- **Fetch Provenance Summary:** `{len(pkt_complete_urls)}` unique URL(s) fetched in full · "
        f"`{len(pkt_partial_records)}` unique URL(s) fetched PARTIALLY (truncated — verify full text before trusting tail claims)",
    ]
    if pkt_partial_records:
        for cu in sorted(pkt_partial_records.keys())[:10]:
            r = pkt_partial_records[cu]
            ec = int(r.get("extracted_chars") or 0)
            dc = int(r.get("covered_chars") or r.get("delivered_chars") or 0)
            sha = str(r.get("doc_sha256") or "")[:12]
            src_reason = str(r.get("source_truncation_reason") or "").strip() if r.get("source_truncated") else ""
            parts: list[str] = []
            if src_reason:
                parts.append(f"source={src_reason}")
            if ec or dc:
                parts.append(f"`{dc}/{ec} chars`")
            if sha:
                parts.append(f"sha256=`{sha}`")
            det = f" ({', '.join(parts)})" if parts else ""
            provenance_summary_lines.append(f"  - Partial/truncated: {cu}{det}")

    meta_header_line = (
        f"- **Model:** `{plan.get('model')}` · **Provider:** `{plan.get('provider', 'openrouter')}`"
        + (f" (`{', '.join(summary['routed_providers'])}`)" if summary.get("routed_providers") else "")
        + f" · **Search:** `{search_mode}`"
        + (f" ({summary['total_local_search_calls']} local calls)" if summary.get("total_local_search_calls") else "")
        + (
            f" ({summary['total_exa_search_calls']} Exa calls / `${summary['total_exa_cost_usd']:.4f}` credits)"
            if summary.get("total_exa_search_calls")
            else ""
        )
        + (f" ({summary['total_tavily_search_calls']} Tavily calls)" if summary.get("total_tavily_search_calls") else "")
        + f" · **Completed:** `{summary['ok_count']}/{summary['total_count']}` · **Total Spend:** `${summary['total_cost_usd']:.4f}`"
        + (f" · **Avg Local Speed:** `{summary['avg_tok_per_s']:.1f} tok/s`" if summary.get("avg_tok_per_s") else "")
        + f" · **Anchor Date:** `{win['today']}`"
        + (f" · **Domain Pace:** `{domain_pace}`" if run_kind == "research" else "")
    )

    if run_kind == "verify":
        lines: list[str] = [
            "# Agent Research Swarm — Wave-2 Cold Red-Team / Supersession Audit Packet",
            "",
            "> **Cold Red-Team Synthesis Contract:** Each auditor below received ONLY the bare claim + primary URL "
            "(zero Wave-1 praise or consensus). Treat `REFUTED`, `SUPERSEDED`, or `NARROWED` verdicts backed by primary "
            "URLs as hard design gates; quarantine `UNREPLICATED_FRONTIER` claims until locally verified.",
            "",
            "## Run Coverage & Cold Verdict Audit",
            meta_header_line,
            f"- **Corpus Citation Years (dated sources across slots):** {corpus_year_str}",
            *provenance_summary_lines,
            "",
            "| Slot | Claim Audited | Verdict | Engine | Status | Words | Sources (Fetched) | Citation Years | Cost | Flags |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ]
        for m in ordered_metas:
            slot = int(m.get("slot") or 0)
            rpt_txt = report_bodies.get(slot)
            flags = ", ".join(_thinness_flags(m, search_mode=search_mode, report_text=rpt_txt)) or "clean"
            eng = str(m.get("search_engine") or search_mode)
            fetched_n = len(m.get("fetched_urls") or [])
            verdict = _extract_verify_verdict(rpt_txt)
            yrs = format_citation_years_cell(slot_years.get(slot, {}), today=anchor_dt, is_classics=False)
            claim_lbl = str(m.get("title") or m.get("claim") or "")
            lines.append(
                f"| {slot:02d} | {claim_lbl} | `{verdict}` | `{eng}` | `{m.get('status')}` | "
                f"{int(m.get('words') or 0)} | {int(m.get('unique_source_count') or 0)} ({fetched_n}) | "
                f"{yrs} | `${float(m.get('cost_usd') or 0.0):.4f}` | {flags} |"
            )
        lines.extend(["", "---", "", "## Full Unfiltered Cold Red-Team Reports", ""])
    elif run_kind == "audit":
        audit_target = plan.get("audit_target") or {}
        repo_files = [str(p) for p in (audit_target.get("file_paths") or []) if p]
        all_code_recs: list[dict[str, Any]] = []
        for m in ordered_metas:
            for r in m.get("code_read_records") or []:
                if isinstance(r, dict):
                    all_code_recs.append(r)
        comp_map, part_map = summarize_code_read_records(all_code_recs)
        read_set = set(comp_map.keys()) | set(part_map.keys())
        unread_files = [p for p in repo_files if p not in read_set]
        sev_totals = summary.get("severity_counts") or {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "IMPROVEMENT": 0}

        cov_lines = [
            f"- **Target Codebase:** `{audit_target.get('target_path', '')}` (`{len(repo_files)}` readable files · `{int(audit_target.get('total_lines') or 0):,}` lines)",
            (
                f"- **Swarm File Coverage (Programmatic):** `{len(read_set)}/{len(repo_files)}` repo file(s) read via `read_code_file` "
                f"(`{len(comp_map)}` read in full · `{len(part_map)}` read partially · `{len(unread_files)}` unread)"
            ),
            f"- **Raw Severity Rollup (Before Deduplication):** `{_format_audit_severities_cell(sev_totals)}`",
        ]
        if audit_target.get("git_diff_ref"):
            cov_lines.append(
                f"- **Git Diff Focus:** `{audit_target.get('git_diff_ref')}` ({len(audit_target.get('changed_files') or [])} changed files)"
            )
        if unread_files:
            sample_unread = ", ".join(f"`{p}`" for p in unread_files[:25])
            more_u = f" (+{len(unread_files) - 25} more)" if len(unread_files) > 25 else ""
            cov_lines.append(f"- **Unread Repo Files (Coverage Blindspots):** {sample_unread}{more_u}")

        lines = [
            "# Agent Research Swarm — Local Codebase Bug-Finding & Audit Synthesis Packet",
            "",
            "## Mandatory Code-Audit Synthesis Contract",
            "- **Read EVERY auditor report in full (Severity-First order):** Slots with `[CRITICAL]` / `[HIGH]` findings, Contrarian simplifiers, and Wildcard deep-readers appear first.",
            "- **Verify Against Real Code Before Patching:** Confirm every `[CRITICAL]` / `[HIGH]` finding against the actual line numbers on disk. Treat any file flagged `Cited Without Reading` as unverified until inspected.",
            "- **Deduplicate — Do NOT Blindly Vote-Count:** Merge overlapping reports of the same root bug (independent catches corroborate severity, while a single sharp deep-read bug beats 10 clean passes).",
            "- **Output Structure:** Produce a prioritized **Fix Queue**: (1) `P0/P1` Verified Bugs & Edge Cases (with exact `file:Lline` + regression test), (2) `P2` High-ROI Improvements & Simplifications, (3) Test Blindspots to Add, and (4) Rejected False Positives.",
            "",
            "## Audit Objective",
            "<AUDIT_OBJECTIVE>",
            str(plan.get("problem") or "").strip(),
            "</AUDIT_OBJECTIVE>",
            "",
            "## Repository Coverage & Per-Slot Audit Summary (Severity-First Order)",
            meta_header_line,
            *cov_lines,
            "",
            "| Slot | Priority | Lens | Kind | Status | Words | Files Read (Full/Part) | Severities (C/H/M/L/I) | Cost | Flags |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | :--- |",
        ]
        audit_tier_labels = ("CRITICAL", "HIGH", "Contrarian", "Wildcard", "MEDIUM", "Clean/Low")
        for m in ordered_metas:
            slot = int(m.get("slot") or 0)
            rpt_txt = report_bodies.get(slot)
            flags = ", ".join(_thinness_flags(m, search_mode=search_mode, report_text=rpt_txt, run_kind="audit")) or "clean"
            sev = slot_sevs.get(slot) or _extract_audit_severities(rpt_txt)
            t_idx = _audit_severity_sort_key(m, sev)[0]
            t_lbl = audit_tier_labels[t_idx] if 0 <= t_idx < len(audit_tier_labels) else "Clean/Low"
            n_full = len(m.get("complete_files_read") or [])
            n_part = len(m.get("partial_files_read") or [])
            lines.append(
                f"| {slot:02d} | {t_lbl} | {m.get('title')} | `{m.get('kind')}` | `{m.get('status')}` | "
                f"{int(m.get('words') or 0)} | {n_full + n_part} ({n_full}/{n_part}) | "
                f"`{_format_audit_severities_cell(sev)}` | `${float(m.get('cost_usd') or 0.0):.4f}` | {flags} |"
            )
        lines.extend(["", "---", "", "## Full Unfiltered Code Auditor Reports (Severity-First Order)", ""])
    else:
        lines = [
            "# Agent Research Swarm — Full Unfiltered Synthesis Packet",
            "",
            "## Mandatory Synthesis Contract (Anti-Anchoring & Premise-Supersession)",
            f"- **Date Anchor:** `{win['today']}` (unreplicated frontier threshold `< 6 months` = since `{win['since_6m']}`; recent shift windows = `12m >= {win['since_12m']}`, `18m >= {win['since_18m']}`).",
            "- **Read EVERY report in full (Kit Langton / Dax Rule):** Reports below are ordered **Disruption-First** (`recent-shifts → contrarian → graveyard/failure-modes → wildcards → benchmarks/literature → classics`) to prevent primacy anchoring to legacy orthodoxy.",
            "- **FORBIDDEN — Slot-Count Majority Voting:** Never weight recommendations by how many slots mentioned them (\"12 of 20 researchers suggest X\" is invalid — it measures pretraining frequency, not truth). One primary-source refutation or recent paradigm shift overturns 15 stale repetitions.",
            "- **REQUIRED — Supersession & Regime-Validity Table:** Include a table mapping every load-bearing claim/mechanism: `Old Claim + Date & Tested Substrate/Scale` → `Superseded / Narrowed By What (Primary URL + Date)` OR `Still Invariant (Why)`.",
            f"- **REQUIRED — Quarantine Unverified `< 6mo` Frontier Claims:** Any claim dated `{win['since_6m']}` or newer that lacks independent replication or shipping code MUST be placed in a dedicated **`Needs Verification / Unreplicated Frontier`** bucket rather than treated as settled fact.",
            f"- **RECOMMENDED DEFAULT — Wave-2 Cold Red-Team Audit (`agent-research-swarm verify`):** Before committing to the top 3–5 load-bearing claims or tools surfaced here, run 3–5 cold non-owning verification slots stripped of Wave-1 praise:",
            f'  `agent-research-swarm verify --from-run "{run_dir}" --claims-file "<top_claims.json>" --search hybrid --max-cost 0.35`',
            "",
            "## Verbatim User Problem",
            "<USER_PROBLEM_VERBATIM>",
            str(plan.get("problem") or "").strip(),
            "</USER_PROBLEM_VERBATIM>",
            "",
            "## Run Coverage & Temporal Provenance Audit (Ordered Disruption-First)",
            meta_header_line,
            f"- **Corpus Citation Years (dated sources across slots):** {corpus_year_str}",
            *provenance_summary_lines,
            "",
            "| Slot | Tier | Lens | Kind | Engine | Status | Words | Sources (Fetched) | Citation Years | Cost | Flags |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
        ]

        for m in ordered_metas:
            slot = int(m.get("slot") or 0)
            rpt_txt = report_bodies.get(slot)
            flags = ", ".join(_thinness_flags(m, search_mode=search_mode, report_text=rpt_txt)) or "clean"
            eng = str(m.get("search_engine") or search_mode)
            fetched_n = len(m.get("fetched_urls") or [])
            tier_idx = disruption_first_sort_key(m)[0]
            tier_lbl = _TIER_LABELS[tier_idx] if 0 <= tier_idx < len(_TIER_LABELS) else "Territory"
            slug = str(m.get("slug") or "")
            is_classics = slug in {"forgotten-classics-and-boring-tech", "historical-patents-and-industrial"}
            yrs = format_citation_years_cell(slot_years.get(slot, {}), today=anchor_dt, is_classics=is_classics)
            kind_cell = f"`{m.get('kind')}`" + (" (ctx-isolated)" if m.get("context_excluded") else "")
            lines.append(
                f"| {slot:02d} | {tier_lbl} | {m.get('title')} | {kind_cell} | `{eng}` | `{m.get('status')}` | "
                f"{int(m.get('words') or 0)} | {int(m.get('unique_source_count') or 0)} ({fetched_n}) | "
                f"{yrs} | `${float(m.get('cost_usd') or 0.0):.4f}` | {flags} |"
            )

        lines.extend(["", "---", "", "## Full Unfiltered Researcher Reports (Disruption-First Order)", ""])

    audit_repo_files = (plan.get("audit_target") or {}).get("file_paths") if run_kind == "audit" else None
    for m in ordered_metas:
        slot = int(m.get("slot") or 0)
        slug = str(m.get("slug") or "")
        rpt = reports_dir / f"{slot:02d}_{slug}.md"
        if rpt.is_file():
            body = rpt.read_text(encoding="utf-8").strip()
            if AUDIT_FOOTER_MARKER not in body:
                body = body + "\n" + _build_verified_audit_footer(m, repo_files=audit_repo_files, report_text=body).rstrip()
            lines.append(body)
            lines.append("\n---\n")
        else:
            role_miss = "Code Auditor" if run_kind == "audit" else "Researcher"
            lines.append(f"### {role_miss} {slot:02d}: {m.get('title')} — MISSING ({m.get('status')}: {m.get('error')})\n\n---\n")

    packet_text = "\n".join(lines).strip() + "\n"
    packet_path = run_dir / "SYNTHESIS_PACKET.md"
    _atomic_write_text(packet_path, packet_text)
    est_tokens = max(1, len(packet_text) // 4)
    return packet_path, est_tokens


def cmd_inspect(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    plan, metas = _load_run_metas(run_dir)
    summary = _build_summary(run_dir)
    search_mode = str(plan.get("search_mode") or "parallel-fast")
    run_kind = str(plan.get("run_kind") or "research")

    print(f"Swarm Inspect: {run_dir}")
    hosts_s = f" | Hosts: {', '.join(summary['routed_providers'])}" if summary.get("routed_providers") else ""
    tps_s = f" | Speed: {summary['avg_tok_per_s']:.1f} tok/s" if summary.get("avg_tok_per_s") else ""
    exa_s = (
        f" | Exa: {summary['total_exa_search_calls']} (${summary['total_exa_cost_usd']:.4f} credits)"
        if summary.get("total_exa_search_calls")
        else ""
    )
    tavily_s = f" | Tavily: {summary['total_tavily_search_calls']}" if summary.get("total_tavily_search_calls") else ""
    local_s = f" | Local: {summary['total_local_search_calls']}" if summary.get("total_local_search_calls") else ""
    yield_s = f" | Yielded: {summary['yielded_count']}" if summary.get("yielded_count") else ""
    audit_s = ""
    if run_kind == "audit":
        sc = summary.get("severity_counts") or {}
        audit_s = (
            f" | Files: {summary.get('files_read_count', 0)}/{summary.get('repo_total_files', 0)} "
            f"({summary.get('complete_files_read_count', 0)} full) | "
            f"Findings: {_format_audit_severities_cell(sc)}"
        )
    print(
        f"  Model: {summary['model']} | Kind: {run_kind} | Search: {search_mode} | "
        f"OK: {summary['ok_count']}/{summary['total_count']} | Thin: {summary['thin_count']} | "
        f"Halted: {summary['halted_count']}{yield_s} | Err: {summary['error_count']} | Cost: ${summary['total_cost_usd']:.4f}"
        f"{audit_s}{tps_s}{local_s}{exa_s}{tavily_s}{hosts_s}"
    )
    print("")
    for m in metas:
        rpt_txt = _read_report_for_meta(run_dir, m) if (run_kind == "audit" or m.get("truncation_signals") is None) else None
        flags = _thinness_flags(m, search_mode=search_mode, report_text=rpt_txt, run_kind=run_kind)
        flag_s = f"  WARN: {', '.join(flags)}" if flags else ""
        tps_item = f"  {float(m['avg_tok_per_s']):5.1f}t/s" if float(m.get("avg_tok_per_s") or 0.0) > 0 else ""
        eng_item = f" [{m['search_engine']}]" if search_mode == "hybrid" and m.get("search_engine") else ""
        if run_kind == "audit":
            n_f = int(m.get("unique_files_read_count") or len(m.get("files_read") or []))
            n_c = len(m.get("complete_files_read") or [])
            sev = m.get("severity_counts")
            if not isinstance(sev, dict):
                sev = _extract_audit_severities(rpt_txt)
            sev_s = f"C:{sev.get('CRITICAL', 0)}/H:{sev.get('HIGH', 0)}/M:{sev.get('MEDIUM', 0)}/L:{sev.get('LOW', 0)}"
            print(
                f"  {int(m.get('slot') or 0):02d}. [{m.get('status'):13s}] {str(m.get('slug')):38s} "
                f"{int(m.get('words') or 0):4d}w  {n_f:2d}f({n_c:2d}full)  {sev_s:15s}  "
                f"${float(m.get('cost_usd') or 0.0):.4f}  {float(m.get('duration_s') or 0.0):5.1f}s{tps_item}{flag_s}"
            )
        else:
            print(
                f"  {int(m.get('slot') or 0):02d}. [{m.get('status'):13s}] {str(m.get('slug')):34s} "
                f"{int(m.get('words') or 0):4d}w  {int(m.get('unique_source_count') or 0):2d}src/{len(m.get('fetched_urls') or []):2d}f  "
                f"${float(m.get('cost_usd') or 0.0):.4f}  {float(m.get('duration_s') or 0.0):5.1f}s{tps_item}{eng_item}{flag_s}"
            )
    if summary["thin_count"] or summary["halted_count"] or summary.get("yielded_count") or summary["error_count"]:
        sub_tip = "audit" if run_kind == "audit" else ("verify" if run_kind == "verify" else "run")
        print(f'\nTip: Re-run missing/thin slots cleanly with: agent-research-swarm {sub_tip} --resume "{run_dir}" --retry-thin')
    return 0


def cmd_packet(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    packet_path, est_tokens = _write_synthesis_packet(run_dir)
    print(f"WROTE: {packet_path} (~{est_tokens:,} est tokens)")
    if est_tokens > 90_000:
        print("NOTE: >90K tokens — synthesize in a fresh long-context frontier model session so every report is read in full.")
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------
def _add_shared_execution_args(
    p_sub: argparse.ArgumentParser,
    *,
    default_max_cost: float = 1.00,
    default_concurrency: int = 8,
    default_max_searches: int = 6,
    default_max_turns: int = 8,
) -> None:
    p_sub.add_argument("--provider", choices=("openrouter", "dl", "inkling", "qwen38-riemann", "muse-glimmer", "qwen4-35b", "custom"), default="openrouter", help="Provider preset: openrouter (default), dl (dl.new flat/free weekly plan), inkling (:8082), qwen38-riemann (:8083), muse-glimmer (Muse-Glimmer-1.5-30B on :8084), qwen4-35b (Qwen4-35B-A3B on :8085), or custom.")
    p_sub.add_argument("--base-url", default="", help="Override OpenAI-compatible base URL (e.g. https://api.dl.new/v1 or http://127.0.0.1:8082/v1).")
    p_sub.add_argument("--api-key-env", default="", help="Env var / .env key name holding the bearer API key (default: OPENROUTER_API_KEY, DL_API_KEY, or none for local inkling).")
    p_sub.add_argument("--search", choices=VALID_SEARCH_MODES, default="parallel-fast", help="Search backend (default: auto-prefers direct exa whenever EXA_API_KEY is set, else parallel-fast on openrouter / tavily / free). Modes: exa (auto, $7/1k Exa credits), exa-lite (lite, $4/1k), tavily (1k/mo free), parallel-fast ($1/1k OpenRouter), free ($0 arXiv/GitHub/HN/fetch_url), none, plus optional local-search modes hybrid/local/local-hybrid (hybrid gracefully routes to exa when local-search is not installed).")
    p_sub.add_argument("--model", default=DEFAULT_MODEL, help=f"Model slug (default: {DEFAULT_MODEL} on openrouter/dl; Inkling-2-Mini on --provider inkling).")
    p_sub.add_argument("--allow-any-quant", action="store_true", help="OpenRouter only: disable default native-FP8+ quantization filter (allows cheaper mxfp4/fp4 re-quantized hosts or models with only 'unknown' quant endpoints).")
    p_sub.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"), default="medium", help="Reasoning effort (default: medium; supported on openrouter and local inkling).")
    p_sub.add_argument("--temperature", type=float, default=None, help="Sampling temperature override (default: 0.4 on openrouter/dl, 1.0 on inkling).")
    p_sub.add_argument("--max-searches", type=int, default=default_max_searches, help=f"Web search cap per slot (default: {default_max_searches}; strictly enforced on Exa direct and Tavily).")
    p_sub.add_argument("--max-turns", type=int, default=default_max_turns, help=f"Max tool-loop turns per slot (default: {default_max_turns}).")
    p_sub.add_argument("--max-tokens", type=int, default=None, help="Optional per-turn output+reasoning token cap (default: uncapped / omitted).")
    p_sub.add_argument("--fetch-max-chars", type=int, default=DEFAULT_FETCH_MAX_CHARS, help=f"Maximum characters per fetch_url call, clamped [{MIN_FETCH_MAX_CHARS}, {MAX_FETCH_MAX_CHARS}] (default: {DEFAULT_FETCH_MAX_CHARS}).")
    p_sub.add_argument("--max-cost", type=float, default=default_max_cost, help=f"Hard USD circuit breaker across the whole run (default: {default_max_cost:.2f}).")
    p_sub.add_argument("--concurrency", type=int, default=default_concurrency, help=f"Concurrent worker threads (default: {default_concurrency} on openrouter/dl; 4 on local presets).")
    p_sub.add_argument("--launch-stagger", type=float, default=None, help="Seconds to stagger initial concurrent launches for OpenRouter KV-cache reuse (default: 1.0 on live OpenRouter, 0.0 on local/dry-run).")
    p_sub.add_argument("--timeout", type=float, default=120.0, help="Per-HTTP-call timeout in seconds (default: 120 on cloud; 300 on local presets).")
    p_sub.add_argument("--auto-server", action="store_true", help="Local presets only: auto-launch llama-server (with VRAM safety check) if not already listening, and shut it down cleanly on exit.")
    p_sub.add_argument("--server-slots", type=int, default=None, help=f"Parallel llama-server slots (-np) when --auto-server launches local server (default: min({DEFAULT_INKLING_SLOTS}, count, concurrency)).")
    p_sub.add_argument("--server-ctx", type=int, default=DEFAULT_INKLING_CTX, help=f"Total llama-server KV context (-c) when --auto-server launches local server (default: {DEFAULT_INKLING_CTX} shared across slots via --kv-unified).")
    p_sub.add_argument("--server-kv-type", default=DEFAULT_INKLING_KV_TYPE, help=f"KV cache quantization (-ctk/-ctv) when --auto-server launches a local server; accepts single type (e.g. q8_0) or asymmetric K/V pair (default: {DEFAULT_INKLING_KV_TYPE}).")
    p_sub.add_argument("--server-kv-k", default="", help="Override K-cache quantization (-ctk) independently of --server-kv-type (e.g. q8_0).")
    p_sub.add_argument("--server-kv-v", default="", help="Override V-cache quantization (-ctv) independently of --server-kv-type (e.g. q4_0).")
    p_sub.add_argument("--server-fit", action="store_true", help="Local --auto-server: let llama-server auto-fit layers (--fit on, omitting -ngl) instead of explicit -ngl 99 --fit off.")
    p_sub.add_argument("--no-kv-unified", action="store_true", help="Local --auto-server: disable --kv-unified shared KV pool (use fixed per-slot context slicing instead).")
    p_sub.add_argument("--dspark", action="store_true", help="Local inkling --auto-server: enable dspark-Inkling-2-Mini speculative draft model.")
    p_sub.add_argument("--force-gpu", action="store_true", help="Local --auto-server: bypass >4 GiB nvidia-smi VRAM safety check.")
    p_sub.add_argument("--model-path", default="", help=f"Local --auto-server: override GGUF path (default: {DEFAULT_INKLING_MODEL_PATH}).")
    p_sub.add_argument("--server-exe", default="", help=f"Local --auto-server: override llama-server.exe path (default: {DEFAULT_LLAMA_SERVER_EXE}).")
    p_sub.add_argument("--out-dir", help="Output run directory.")
    p_sub.add_argument("--resume", help="Resume an interrupted run directory, skipping completed ok slots.")
    p_sub.add_argument("--retry-thin", action="store_true", help="With --resume, also re-run slots flagged as thin/shallow.")
    p_sub.add_argument("--dry-run", action="store_true", help="Validate, lint, and estimate cost with 0 network calls and $0 spend.")
    p_sub.add_argument("--api-base", default=DEFAULT_API_BASE, help=argparse.SUPPRESS)
    p_sub.add_argument("--tavily-api-url", default="https://api.tavily.com/search", help=argparse.SUPPRESS)
    p_sub.add_argument("--exa-api-url", default="https://api.exa.ai/search", help=argparse.SUPPRESS)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-research-swarm",
        description="Zero-dep parallel DeepSeek researcher swarm with anti-search-smuggling & hard-$ cap.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # run
    p_run = sub.add_parser("run", help="Launch (or --dry-run / --resume) a parallel researcher swarm.")
    p_run.add_argument("--problem", help="User's VERBATIM problem statement (do not paraphrase or preload a solution).")
    p_run.add_argument("--problem-file", help="Path to file containing the user's verbatim problem.")
    p_run.add_argument("--context-file", action="append", default=[], help="Optional raw reference file (labeled NOT an approved solution; physically withheld from wildcard/contrarian/recent-shifts slots). Repeatable.")
    p_run.add_argument("--count", type=int, default=20, help="Number of researchers (1-50, default 20).")
    p_run.add_argument("--domain-pace", choices=VALID_DOMAIN_PACES, default="normal", help="Domain change pace: 'normal' (default) or 'fast' (AI/ML/agents/inference: adds Frontier Paradigm-Shift 12m slot & reframes classics to timeless invariants only).")
    p_run.add_argument("--lenses-file", help="Optional JSON file with custom territory lenses (still linted & wildcard-protected).")
    p_run.add_argument("--no-wildcards", action="store_true", help="Opt out of automatic Wildcard/Contrarian slot protection on custom lenses.")
    p_run.add_argument("--strict-lint", action="store_true", help="Abort if anti-smuggling linter reports any ERROR findings.")
    _add_shared_execution_args(p_run, default_max_cost=1.00, default_concurrency=8, default_max_searches=6, default_max_turns=8)

    # verify (Wave-2 cold red-team / supersession audit — recommended default after Wave-1 synthesis)
    p_ver = sub.add_parser("verify", help="Wave-2 cold non-owning red-team / supersession audit on 3-5 bare claims (recommended default after Wave 1).")
    p_ver.add_argument("--claim", action="append", default=[], help="Bare claim to audit (optionally 'Claim text | https://primary-url'). Repeatable.")
    p_ver.add_argument("--claims-file", help="JSON (list/dict) or line-oriented text/Markdown file of bare claims + primary URLs.")
    p_ver.add_argument("--target-constraints", default="", help="Optional brief hard physical constraints (e.g. 'Single RTX 4090 24GB, Windows') — never Wave-1 praise.")
    p_ver.add_argument("--from-run", help="Optional Wave-1 run directory (writes verify-<ts>/ inside it for traceability; never leaks Wave-1 praise into prompts).")
    _add_shared_execution_args(p_ver, default_max_cost=0.35, default_concurrency=5, default_max_searches=12, default_max_turns=14)

    # audit (Direct local codebase bug-finding, edge-case auditing, and improvement swarm)
    p_aud = sub.add_parser("audit", help="Parallel read-only code-review & bug-hunting swarm over a local codebase on disk.")
    p_aud.add_argument("--target", help="Path to local codebase directory or single file to audit.")
    p_aud.add_argument("--focus", "--problem", dest="focus", help="Optional audit objective/focus (defaults to comprehensive bug, edge-case, test-gap, and improvement audit).")
    p_aud.add_argument("--focus-file", "--problem-file", dest="focus_file", help="Optional path to UTF-8 file describing audit focus/goals.")
    p_aud.add_argument("--context-file", action="append", default=[], help="Optional reference doc/spec/log (e.g. DESIGN.md, failing test log). Repeatable.")
    p_aud.add_argument("--include", action="append", default=[], help="Optional glob filter(s) to restrict audited files (e.g. 'src/**', '*.py'). Repeatable.")
    p_aud.add_argument("--exclude", action="append", default=[], help="Optional glob filter(s) to exclude files (e.g. 'vendor/**', '*.min.js'). Repeatable.")
    p_aud.add_argument("--git-diff", default="", help="Optional git base ref (e.g. 'working', 'HEAD~1', 'main') to highlight changed files and enable read_git_diff.")
    p_aud.add_argument("--count", type=int, default=len(AUDIT_CORE_12_LENSES), help=f"Number of parallel code auditors (1-{len(ALL_20_AUDIT_LENSES)}, default {len(AUDIT_CORE_12_LENSES)}).")
    p_aud.add_argument("--lenses-file", help="Optional JSON file with custom code-audit lenses (wildcard/contrarian protected).")
    p_aud.add_argument("--no-wildcards", action="store_true", help="Opt out of automatic Wildcard/Contrarian slot protection on custom lenses.")
    p_aud.add_argument("--preview", action="store_true", help="Print target repo manifest and exact auditor prompts (0 network calls, $0).")
    p_aud.add_argument("--slot", type=int, help="With --preview, specific 1-based slot number to print.")
    _add_shared_execution_args(p_aud, default_max_cost=0.50, default_concurrency=8, default_max_searches=0, default_max_turns=14)
    p_aud.set_defaults(search="none")

    # preview
    p_prev = sub.add_parser("preview", help="Print the exact verbatim prompts researchers receive (0 network calls, $0).")
    p_prev.add_argument("--provider", choices=("openrouter", "dl", "inkling", "qwen38-riemann", "muse-glimmer", "qwen4-35b", "custom"), default="openrouter", help="Provider preset used to resolve default search mode (default: openrouter).")
    p_prev.add_argument("--base-url", default="", help=argparse.SUPPRESS)
    p_prev.add_argument("--api-base", default=DEFAULT_API_BASE, help=argparse.SUPPRESS)
    p_prev.add_argument("--api-key-env", default="", help=argparse.SUPPRESS)
    p_prev.add_argument("--problem", help="User's verbatim problem statement.")
    p_prev.add_argument("--problem-file", help="Path to verbatim problem file.")
    p_prev.add_argument("--context-file", action="append", default=[], help="Optional raw context file.")
    p_prev.add_argument("--count", type=int, default=20, help="Swarm size (default: 20).")
    p_prev.add_argument("--domain-pace", choices=VALID_DOMAIN_PACES, default="normal", help="Domain change pace: normal|fast.")
    p_prev.add_argument("--lenses-file", help="Optional custom lenses JSON.")
    p_prev.add_argument("--no-wildcards", action="store_true")
    p_prev.add_argument("--search", choices=VALID_SEARCH_MODES, default="parallel-fast")
    p_prev.add_argument("--max-searches", type=int, default=6)
    p_prev.add_argument("--slot", type=int, help="Specific 1-based slot number to print (default: slot 1 + first wildcard).")

    # inspect
    p_ins = sub.add_parser("inspect", help="Audit a completed/partial run for cost, source coverage, and thinness.")
    p_ins.add_argument("run_dir", help="Path to swarm run directory.")

    # packet
    p_pkt = sub.add_parser("packet", help="Rebuild SYNTHESIS_PACKET.md with every researcher's full unfiltered report.")
    p_pkt.add_argument("run_dir", help="Path to swarm run directory.")

    # lenses
    p_len = sub.add_parser("lenses", help="List built-in orthogonal discovery or code-audit lenses.")
    p_len.add_argument("--mode", choices=("research", "audit"), default="research", help="Deck mode: 'research' (default, 20/50) or 'audit' (codebase bug-hunting, 12/20).")
    p_len.add_argument("--count", type=int, default=20, help="Deck size (1-50 for research, 1-20 for audit; defaults to 20 / 12).")
    p_len.add_argument("--domain-pace", choices=VALID_DOMAIN_PACES, default="normal", help="Domain change pace (research mode): normal|fast.")

    # balance
    p_bal = sub.add_parser("balance", help="Check remaining OpenRouter credits ($0 free call).")
    p_bal.add_argument("--json", action="store_true", help="Also print raw JSON response.")
    p_bal.add_argument("--api-base", default=DEFAULT_API_BASE, help=argparse.SUPPRESS)

    return p


def _flag_present(raw_argv: list[str], flag: str) -> bool:
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in raw_argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)

    # Track explicit flags for --resume and --lenses-file precedence
    args.count_explicit = _flag_present(raw_argv, "--count")
    args.provider_explicit = _flag_present(raw_argv, "--provider")
    args.base_url_explicit = _flag_present(raw_argv, "--base-url")
    args.api_base_explicit = _flag_present(raw_argv, "--api-base")
    args.api_key_env_explicit = _flag_present(raw_argv, "--api-key-env")
    args.search_explicit = _flag_present(raw_argv, "--search")
    args.model_explicit = _flag_present(raw_argv, "--model")
    args.reasoning_explicit = _flag_present(raw_argv, "--reasoning-effort")
    args.temperature_explicit = _flag_present(raw_argv, "--temperature")
    args.concurrency_explicit = _flag_present(raw_argv, "--concurrency")
    args.timeout_explicit = _flag_present(raw_argv, "--timeout")
    args.server_slots_explicit = _flag_present(raw_argv, "--server-slots")
    args.max_searches_explicit = _flag_present(raw_argv, "--max-searches")
    args.max_turns_explicit = _flag_present(raw_argv, "--max-turns")
    args.max_tokens_explicit = _flag_present(raw_argv, "--max-tokens")
    args.fetch_max_chars_explicit = _flag_present(raw_argv, "--fetch-max-chars")
    args.max_cost_explicit = _flag_present(raw_argv, "--max-cost")
    args.allow_any_quant_explicit = _flag_present(raw_argv, "--allow-any-quant")

    if args.cmd == "lenses":
        return cmd_lenses(args)
    if args.cmd == "balance":
        return cmd_balance(args)
    if args.cmd == "preview":
        return cmd_preview(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "inspect":
        return cmd_inspect(args)
    if args.cmd == "packet":
        return cmd_packet(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
