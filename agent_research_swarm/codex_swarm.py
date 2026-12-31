#!/usr/bin/env python3
"""Codex Parallel Research Swarm CLI (`codex-swarm`).

Runs the exact same anti-search-smuggling orthogonal discovery deck (20 or 50
territory/contrarian/wildcard lenses from `lenses.py`) using parallel headless
`codex exec` workers (`gpt-6.3-astra`, `--effort high`, `--web-search live`,
`--sandbox read-only`, `--ephemeral`, `--no-subagents`, desktop computer-use OFF).

Writes the EXACT same on-disk schema as `agent-research-swarm` (`plan.json`,
`reports/01_<slug>.md`, `meta/01_<slug>.json`, `SUMMARY.json`,
`SYNTHESIS_PACKET.md`), so `agent-research-swarm inspect <run_dir>` and apples-to-apples
comparisons across cloud and local models work seamlessly.

Zero external dependencies (stdlib only).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .client import (
    AUDIT_FOOTER_MARKER,
    dedup_urls,
    detect_report_truncation,
)
from .lenses import (
    VALID_DOMAIN_PACES,
    Lens,
    VerifyClaim,
    build_system_prompt,
    build_user_prompt,
    build_verify_system_prompt,
    build_verify_user_prompt,
    lint_swarm_plan,
    parse_verify_claims,
    resolve_today,
    should_exclude_context,
    verify_claim_to_lens,
)
from .swarm import (
    _atomic_write_text,
    _build_summary,
    _format_lint_findings,
    _load_context_files,
    _load_problem,
    _resolve_lenses,
    _resolve_runs_root,
    _slugify,
    _thinness_flags,
    _write_synthesis_packet,
)

DEFAULT_CODEX_MODEL = "gpt-6.3-astra"
DEFAULT_CODEX_EFFORT = "high"
DEFAULT_CODEX_CONCURRENCY = 6
DEFAULT_CODEX_TIMEOUT_S = 600.0
DEFAULT_CODEX_CONFIG = Path.home() / ".codex" / "config.toml"

URL_RE = re.compile(r"https?://[^\s<>\"'`\)\]]+")


def resolve_codex_exe(explicit: str | None = None) -> Path:
    """Resolve the full Codex Desktop CLI (never `.sandbox-bin/codex.exe`)."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("CODEX_CLI_PATH"):
        candidates.append(os.environ["CODEX_CLI_PATH"])

    if DEFAULT_CODEX_CONFIG.is_file():
        try:
            raw = DEFAULT_CODEX_CONFIG.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"""CODEX_CLI_PATH\s*=\s*['"]([^'"]+)['"]""", raw)
            if m:
                candidates.append(m.group(1))
        except OSError:
            pass

    which_codex = shutil.which("codex")
    if which_codex:
        candidates.append(which_codex)

    for raw_c in candidates:
        p = Path(raw_c.strip())
        if p.is_file() and ".sandbox-bin" not in str(p).lower():
            return p

    raise SystemExit(
        "ERROR: Could not locate full Codex CLI (`CODEX_CLI_PATH` in ~/.codex/config.toml or PATH). "
        "Pass --codex-exe explicitly."
    )


def _extract_urls(text: str) -> list[str]:
    found: list[str] = []
    for m in URL_RE.findall(text or ""):
        cleaned = m.rstrip(".,;:!?)")
        if cleaned:
            found.append(cleaned)
    return dedup_urls(found)


def _parse_codex_jsonl(jsonl_text: str) -> dict[str, Any]:
    """Extract best-effort token counts, tool/web-search counts, and URLs from `codex exec --json`."""
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    tool_counts: dict[str, int] = {}
    search_queries: list[str] = []
    event_urls: list[str] = []
    opened_urls: list[str] = []
    errors: list[str] = []
    turns = 0

    for line in (jsonl_text or "").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue

        ev_type = str(ev.get("type") or "")
        if ev_type in {"turn.completed", "response.completed"}:
            turns += 1
            usage = ev.get("usage") or {}
            if isinstance(usage, dict):
                prompt_tokens += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                cached_tokens += int(usage.get("cached_input_tokens") or usage.get("cached_tokens") or 0)
                completion_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        elif ev_type == "error":
            msg = str(ev.get("message") or ev.get("error") or "")
            if msg:
                errors.append(msg[:240])
        elif ev_type in {"item.completed", "item.started"}:
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            itype = str(item.get("type") or "")
            if ev_type == "item.completed" and itype in {
                "web_search",
                "web_search_call",
                "command_execution",
                "mcp_tool_call",
                "function_call",
            }:
                tool_counts[itype] = tool_counts.get(itype, 0) + 1
                action = item.get("action") if isinstance(item.get("action"), dict) else {}
                q = item.get("query") or action.get("query")
                if isinstance(q, str) and q.strip():
                    search_queries.append(q.strip())
                if action.get("type") == "open_page" and isinstance(action.get("url"), str) and action["url"].strip():
                    opened_urls.append(action["url"].strip())
                raw_dump = json.dumps(item, ensure_ascii=False)
                event_urls.extend(_extract_urls(raw_dump))

    return {
        "turns": max(1, turns),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "tool_counts": tool_counts,
        "search_queries": search_queries,
        "event_urls": dedup_urls(event_urls),
        "opened_urls": dedup_urls(opened_urls),
        "errors": errors,
    }


def _swap_codex_tools_block(base_sys: str, web_search_mode: str) -> str:
    if web_search_mode != "disabled":
        codex_tools_block = (
            f"- You have Codex's native LIVE web search (`--web-search {web_search_mode}`) and read-only web/page inspection. "
            "Use live web search actively to uncover real primary sources: engineering postmortems, arXiv papers, "
            "GitHub issues/PRs/code, RFCs, benchmarks, and HN/forum war stories. Use explicit date-bounded/recent queries "
            "anchored to today's date when auditing staleness or frontier shifts. Read primary pages in depth rather than "
            "stopping at snippets.\n"
            "- **Strict operational rules:** Do NOT spawn nested subagents. Do NOT modify files or run destructive commands. "
            "Do NOT read or touch personal home-directory configuration or unrelated local state. Work purely as an independent web researcher "
            "and output the complete Markdown report directly as your final message."
        )
    else:
        codex_tools_block = (
            "- Web search is disabled for this run. Clearly separate established literature/patterns from hypotheses "
            "and mark unverified claims explicitly.\n"
            "- **Strict operational rules:** Do NOT spawn nested subagents. Do NOT read or touch personal home-directory configuration."
        )
    return re.sub(
        r"## Available Research Tools\n.*?\n\n## Required Output Format",
        f"## Available Research Tools\n{codex_tools_block}\n\n## Required Output Format",
        base_sys,
        flags=re.S,
    )


def _build_codex_researcher_prompt(
    *,
    problem: str,
    lens: Lens,
    slot_index: int,
    total_slots: int,
    sibling_lenses: list[Lens],
    context_blocks: list[tuple[str, str]],
    web_search_mode: str,
    domain_pace: str = "normal",
    today: dt.date | None = None,
) -> str:
    base_sys = build_system_prompt(
        search_mode="none",
        max_searches=12,
        has_local_tools=False,
        domain_pace=domain_pace,
        today=today,
    )
    base_sys = _swap_codex_tools_block(base_sys, web_search_mode)

    slot_ctx = None if should_exclude_context(lens) else context_blocks
    user_part = build_user_prompt(
        problem=problem,
        lens=lens,
        slot_index=slot_index,
        total_slots=total_slots,
        sibling_lenses=sibling_lenses,
        context_blocks=slot_ctx,
        today=today,
        domain_pace=domain_pace,
    )
    return f"{base_sys}\n\n---\n\n{user_part}\n"


def _build_codex_verify_prompt(
    *,
    vc: VerifyClaim,
    slot_index: int,
    total_slots: int,
    web_search_mode: str,
    target_constraints: str = "",
    today: dt.date | None = None,
) -> str:
    base_sys = build_verify_system_prompt(
        search_mode="none",
        max_searches=12,
        has_local_tools=False,
        today=today,
    )
    base_sys = _swap_codex_tools_block(base_sys, web_search_mode)
    user_part = build_verify_user_prompt(
        vc=vc,
        slot_index=slot_index,
        total_slots=total_slots,
        target_constraints=target_constraints,
        today=today,
    )
    return f"{base_sys}\n\n---\n\n{user_part}\n"


def _append_verified_footer(
    body: str,
    *,
    web_search_mode: str,
    telemetry: dict[str, Any],
    cited_urls: list[str],
) -> str:
    clean = body.rstrip()
    if AUDIT_FOOTER_MARKER in clean:
        clean = clean.split(AUDIT_FOOTER_MARKER, 1)[0].rstrip()

    tc = telemetry.get("tool_counts") or {}
    tc_str = ", ".join(f"`{k}` {v}" for k, v in sorted(tc.items())) if tc else "none reported in JSONL"
    event_urls = telemetry.get("event_urls") or []
    all_urls = dedup_urls(list(event_urls) + list(cited_urls))

    lines = [
        clean,
        "",
        AUDIT_FOOTER_MARKER,
        "### Verified Harness Telemetry & Provenance (Programmatic · Source of Truth)",
        "> Auto-generated from `codex exec --json` telemetry and report URL extraction.",
        f"- **Runtime:** `codex-swarm` (`codex exec`, `--web-search {web_search_mode}`, `--sandbox read-only`, `--ephemeral`)",
        f"- **Tool Events Logged:** {tc_str}",
        f"- **Cited / Event URLs:** `{len(all_urls)}` unique (`{len(event_urls)}` in tool events, `{len(cited_urls)}` in report prose)",
    ]
    if telemetry.get("errors"):
        lines.append(f"- **Runtime Errors Observed:** {'; '.join(telemetry['errors'][:5])}")
    return "\n".join(lines) + "\n"


def _run_codex_slot(
    *,
    codex_exe: Path,
    model: str,
    effort: str,
    web_search_mode: str,
    timeout_s: float,
    slot_num: int,
    total_slots: int,
    lens: Lens,
    prompt_text: str,
    scratch_cwd: Path,
    run_dir: Path,
    context_excluded: bool = False,
    run_kind: str = "research",
    claim_text: str = "",
    primary_url: str = "",
) -> dict[str, Any]:
    t0 = time.monotonic()
    # Write -o to a plain non-reparse temp path (Windows Codex CLI rejects junction/reparse -o targets)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"codex_swarm_s{slot_num:02d}_"))
    out_file = tmp_dir / "last_message.md"
    raw_events_path = run_dir / "raw_events" / f"{slot_num:02d}_{lens.slug}.jsonl"
    raw_events_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(codex_exe),
        "exec",
        "-m",
        model,
        "--effort",
        effort,
        "--web-search",
        web_search_mode,
        "--sandbox",
        "read-only",
        "--no-subagents",
        "--no-read-memories",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-c",
        'service_tier="standard"',
        "-c",
        'approval_policy="never"',
        "-c",
        'plugins."computer-use@openai-bundled".enabled=false',
        "-c",
        'plugins."unified-computer-use@openai-bundled".enabled=false',
        "-C",
        str(scratch_cwd),
        "-o",
        str(out_file),
        "-",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"

    status = "ok"
    err_msg = ""
    raw_stdout = ""
    raw_stderr = ""
    content = ""

    try:
        proc = subprocess.run(
            cmd,
            input=prompt_text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=timeout_s,
            check=False,
        )
        raw_stdout = proc.stdout.decode("utf-8", errors="replace")
        raw_stderr = proc.stderr.decode("utf-8", errors="replace")
        _atomic_write_text(raw_events_path, raw_stdout)

        if out_file.is_file():
            content = out_file.read_text(encoding="utf-8", errors="replace").strip()

        if proc.returncode != 0 and not content:
            status = "error"
            tail_err = (raw_stderr.strip() or raw_stdout.strip())[-400:]
            err_msg = f"codex exec exited {proc.returncode}: {tail_err}"
        elif not content:
            status = "error"
            err_msg = f"codex exec returned empty output (rc={proc.returncode})"
    except subprocess.TimeoutExpired:
        status = "error"
        err_msg = f"timeout after {timeout_s:.0f}s"
    except Exception as exc:
        status = "error"
        err_msg = f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    duration_s = round(time.monotonic() - t0, 2)
    telemetry = _parse_codex_jsonl(raw_stdout)
    if status == "error" and telemetry.get("errors"):
        err_msg = f"codex exec error: {'; '.join(telemetry['errors'][:3])}"
    cited_urls = _extract_urls(content)
    all_urls = dedup_urls(list(telemetry.get("event_urls") or []) + cited_urls)
    trunc_signals = detect_report_truncation(content) if content else ["empty_output"]
    words = len(content.split()) if content else 0

    role_hdr = "Cold Auditor" if run_kind == "verify" else "Researcher"
    iso_note = " · **Context:** physically excluded" if (run_kind == "research" and context_excluded) else ""
    header = (
        f"# {role_hdr} {slot_num:02d}/{total_slots:02d}: {lens.title}\n"
        f"- **Lens slug:** `{lens.slug}` (`{lens.kind}`){iso_note}\n"
        f"- **Model:** `{model}` (`effort={effort}`, Codex CLI) · **Duration:** {duration_s:.1f}s · "
        f"**Cost:** `$0.0000` (Codex quota) · **Sources:** {len(all_urls)} "
        f"(`{len(telemetry.get('event_urls') or [])}` event URLs)\n\n"
    )
    if status == "ok":
        body_with_footer = _append_verified_footer(
            content,
            web_search_mode=web_search_mode,
            telemetry=telemetry,
            cited_urls=cited_urls,
        )
    else:
        body_with_footer = f"## ERROR\n\n`{err_msg}`\n"

    rpt_path = run_dir / "reports" / f"{slot_num:02d}_{lens.slug}.md"
    _atomic_write_text(rpt_path, header + body_with_footer)

    meta: dict[str, Any] = {
        "slot": slot_num,
        "slug": lens.slug,
        "title": lens.title,
        "kind": lens.kind,
        "model": f"{model} ({effort})",
        "provider": "codex",
        "search_mode": f"codex-{web_search_mode}",
        "status": status,
        "error": err_msg or None,
        "duration_s": duration_s,
        "turns": telemetry["turns"],
        "words": words,
        "prompt_tokens": telemetry["prompt_tokens"],
        "completion_tokens": telemetry["completion_tokens"],
        "cached_tokens": telemetry["cached_tokens"],
        "cost_usd": 0.0,
        "unique_source_count": len(all_urls),
        "sources": all_urls,
        "fetched_urls": telemetry.get("opened_urls") or [],
        "tool_counts": telemetry.get("tool_counts") or {},
        "search_queries": telemetry.get("search_queries") or [],
        "truncation_signals": trunc_signals,
        "routed_providers": ["Codex-CLI"],
        "context_excluded": bool(context_excluded),
    }
    if run_kind == "verify":
        meta["claim"] = claim_text
        meta["primary_url"] = primary_url
    meta_path = run_dir / "meta" / f"{slot_num:02d}_{lens.slug}.json"
    _atomic_write_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def cmd_run(args: argparse.Namespace) -> int:
    codex_exe = resolve_codex_exe(args.codex_exe)
    anchor_date: dt.date | None = None

    if args.resume:
        run_dir = Path(args.resume)
        plan_path = run_dir / "plan.json"
        if not plan_path.is_file():
            raise SystemExit(f"ERROR: Cannot --resume; missing {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan.get("run_kind") == "verify":
            return cmd_verify(args)
        problem = str(plan["problem"])
        context_blocks = [(c["label"], c["content"]) for c in plan.get("context_blocks", [])]
        lenses = [Lens(**d) for d in plan["lenses"]]
        domain_pace = str(plan.get("domain_pace") or "normal")
        if plan.get("anchor_date"):
            try:
                anchor_date = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
            except ValueError:
                anchor_date = None
        raw_plan_model = str(plan.get("codex_model") or plan.get("model") or DEFAULT_CODEX_MODEL)
        raw_plan_model = re.sub(r"\s*\([^)]*\)\s*$", "", raw_plan_model).strip()
        model = args.model or raw_plan_model or DEFAULT_CODEX_MODEL
        effort = args.effort or str(plan.get("reasoning_effort") or DEFAULT_CODEX_EFFORT)
        web_search_mode = args.web_search or str(plan.get("codex_web_search") or "live")
        concurrency = int(args.concurrency or plan.get("concurrency") or DEFAULT_CODEX_CONCURRENCY)
        timeout_s = float(args.timeout or plan.get("timeout") or DEFAULT_CODEX_TIMEOUT_S)
    else:
        problem = _load_problem(args)
        context_blocks = _load_context_files(args.context_file)
        domain_pace = str(getattr(args, "domain_pace", "normal") or "normal")
        lenses = _resolve_lenses(args)
        model = args.model or DEFAULT_CODEX_MODEL
        effort = args.effort or DEFAULT_CODEX_EFFORT
        web_search_mode = args.web_search or "live"
        concurrency = int(args.concurrency or DEFAULT_CODEX_CONCURRENCY)
        timeout_s = float(args.timeout or DEFAULT_CODEX_TIMEOUT_S)
        if args.out_dir:
            run_dir = Path(args.out_dir)
        else:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = _resolve_runs_root() / f"codex-swarm-{ts}-{_slugify(problem)}"

    anchor = resolve_today(anchor_date)
    findings = lint_swarm_plan(problem, lenses)
    errors = [f for f in findings if f.severity == "ERROR"]
    print("=== ANTI-SMUGGLING PREFLIGHT ===")
    print(_format_lint_findings(findings))
    if errors and args.strict_lint:
        print("ABORTED: --strict-lint failed on ERROR findings.", file=sys.stderr)
        return 2

    print()
    print(f"Codex CLI   : {codex_exe}")
    print(f"Model/Effort: {model} (effort={effort}, service_tier=standard)")
    print(f"Date / Pace : {anchor.isoformat()} (domain_pace={domain_pace})")
    if context_blocks:
        iso_n = sum(1 for l in lenses if should_exclude_context(l))
        print(f"Context     : {len(context_blocks)} file(s); physically withheld from {iso_n}/{len(lenses)} wildcard/contrarian/recent-shifts slots")
    print(f"Web Search  : {web_search_mode} (sandbox=read-only, ephemeral=on, no-subagents, computer-use=off)")
    print(f"Researchers : {len(lenses)} (concurrency={concurrency}, timeout={timeout_s:.0f}s/slot)")
    print(f"Output Dir  : {run_dir}")

    if args.dry_run:
        print("\n[DRY RUN] No Codex quota spent and no processes launched.")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(exist_ok=True)
    (run_dir / "meta").mkdir(exist_ok=True)

    plan_obj = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "anchor_date": anchor.isoformat(),
        "run_kind": "research",
        "domain_pace": domain_pace,
        "provider": "codex",
        "model": f"{model} ({effort})",
        "codex_model": model,
        "reasoning_effort": effort,
        "search_mode": f"codex-{web_search_mode}",
        "codex_web_search": web_search_mode,
        "full_precision": True,
        "concurrency": concurrency,
        "timeout": timeout_s,
        "problem": problem,
        "context_blocks": [{"label": lbl, "content": txt} for lbl, txt in context_blocks],
        "lenses": [l.to_dict() for l in lenses],
    }
    _atomic_write_text(run_dir / "plan.json", json.dumps(plan_obj, ensure_ascii=False, indent=2))

    # Determine pending slots (supports --resume and --retry-thin)
    pending: list[tuple[int, Lens]] = []
    for idx, lens in enumerate(lenses, start=1):
        meta_path = run_dir / "meta" / f"{idx:02d}_{lens.slug}.json"
        if meta_path.is_file():
            try:
                prev = json.loads(meta_path.read_text(encoding="utf-8"))
                if prev.get("status") == "ok":
                    if args.retry_thin:
                        flags = _thinness_flags(prev, search_mode=f"codex-{web_search_mode}")
                        if not flags:
                            continue
                    else:
                        continue
            except Exception:
                pass
        pending.append((idx, lens))

    if not pending:
        print("All slots already completed cleanly.")
    else:
        print(f"\nDispatching {len(pending)}/{len(lenses)} Codex researcher slots...\n", flush=True)
        scratch_cwd = Path(tempfile.mkdtemp(prefix="codex_swarm_cwd_"))
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending)))) as pool:
                futs = {}
                for idx, lens in pending:
                    ctx_excluded = should_exclude_context(lens) and bool(context_blocks)
                    prompt_text = _build_codex_researcher_prompt(
                        problem=problem,
                        lens=lens,
                        slot_index=idx,
                        total_slots=len(lenses),
                        sibling_lenses=lenses,
                        context_blocks=context_blocks,
                        web_search_mode=web_search_mode,
                        domain_pace=domain_pace,
                        today=anchor,
                    )
                    fut = pool.submit(
                        _run_codex_slot,
                        codex_exe=codex_exe,
                        model=model,
                        effort=effort,
                        web_search_mode=web_search_mode,
                        timeout_s=timeout_s,
                        slot_num=idx,
                        total_slots=len(lenses),
                        lens=lens,
                        prompt_text=prompt_text,
                        scratch_cwd=scratch_cwd,
                        run_dir=run_dir,
                        context_excluded=ctx_excluded,
                        run_kind="research",
                    )
                    futs[fut] = (idx, lens)

                for fut in as_completed(futs):
                    idx, lens = futs[fut]
                    m = fut.result()
                    flags = _thinness_flags(m, search_mode=f"codex-{web_search_mode}")
                    flag_s = f"  [{','.join(flags)}]" if flags else ""
                    print(
                        f"  [{idx:02d}/{len(lenses):02d}] {m['status']:5s}  {lens.slug:32s}  "
                        f"{m['words']:4d}w  {m['unique_source_count']:2d}src  "
                        f"{m['duration_s']:5.1f}s{flag_s}",
                        flush=True,
                    )
        finally:
            shutil.rmtree(scratch_cwd, ignore_errors=True)

    summary = _build_summary(run_dir)
    _atomic_write_text(run_dir / "SUMMARY.json", json.dumps(summary, ensure_ascii=False, indent=2))
    packet_path, est_tokens = _write_synthesis_packet(run_dir, today=anchor)

    print(
        f"\nDONE: {summary['ok_count']}/{summary['total_count']} ok "
        f"(thin={summary['thin_count']}, err={summary['error_count']}) | "
        f"Prompt Tok: {summary['total_prompt_tokens']:,} | Output Tok: {summary['total_completion_tokens']:,}"
    )
    print(f"Synthesis Packet (unfiltered, ~{est_tokens:,} est tok): {packet_path}")
    print(f'Inspect with: agent-research-swarm inspect "{run_dir}"')
    print(f'Recommended Wave-2 Cold Red-Team (default after synthesis): codex-swarm verify --from-run "{run_dir}" --claims-file "<top_claims.json>"')
    return 0 if summary["ok_count"] > 0 else 1


def cmd_verify(args: argparse.Namespace) -> int:
    """Wave-2 cold non-owning red-team / supersession audit via parallel Codex CLI slots."""
    codex_exe = resolve_codex_exe(args.codex_exe)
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
        lenses = [Lens(**d) for d in plan["lenses"]]
        target_constraints = str(plan.get("target_constraints") or "")
        wave1_run_dir = plan.get("wave1_run_dir")
        if plan.get("anchor_date"):
            try:
                anchor_date = dt.date.fromisoformat(str(plan["anchor_date"])[:10])
            except ValueError:
                anchor_date = None
        raw_plan_model = str(plan.get("codex_model") or plan.get("model") or DEFAULT_CODEX_MODEL)
        raw_plan_model = re.sub(r"\s*\([^)]*\)\s*$", "", raw_plan_model).strip()
        model = args.model or raw_plan_model or DEFAULT_CODEX_MODEL
        effort = args.effort or str(plan.get("reasoning_effort") or DEFAULT_CODEX_EFFORT)
        web_search_mode = args.web_search or str(plan.get("codex_web_search") or "live")
        concurrency = int(args.concurrency or plan.get("concurrency") or 5)
        timeout_s = float(args.timeout or plan.get("timeout") or DEFAULT_CODEX_TIMEOUT_S)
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
        model = args.model or DEFAULT_CODEX_MODEL
        effort = args.effort or DEFAULT_CODEX_EFFORT
        web_search_mode = args.web_search or "live"
        concurrency = int(args.concurrency or 5)
        timeout_s = float(args.timeout or DEFAULT_CODEX_TIMEOUT_S)
        if args.out_dir:
            run_dir = Path(args.out_dir)
        elif from_run:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = Path(from_run) / f"verify-{ts}"
        else:
            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = _resolve_runs_root() / f"codex-verify-{ts}-{_slugify(verify_claims[0].title or verify_claims[0].claim)}"

    anchor = resolve_today(anchor_date)
    print(f"Codex CLI   : {codex_exe}")
    print(f"Model/Effort: {model} (effort={effort}, service_tier=standard)")
    print(f"Date / Mode : {anchor.isoformat()} (Wave-2 cold non-owning red-team audit)")
    print(f"Web Search  : {web_search_mode} (sandbox=read-only, ephemeral=on, no-subagents, computer-use=off)")
    print(f"Cold Audits : {len(lenses)} claims (concurrency={concurrency}, timeout={timeout_s:.0f}s/slot)")
    print(f"Output Dir  : {run_dir}")

    if args.dry_run:
        print("\n[DRY RUN] No Codex quota spent and no processes launched.")
        for idx, vc in enumerate(verify_claims, start=1):
            print(f"  {idx:02d}. {vc.claim[:90]}" + (f" | {vc.primary_url}" if vc.primary_url else ""))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(exist_ok=True)
    (run_dir / "meta").mkdir(exist_ok=True)

    plan_obj: dict[str, Any] = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "anchor_date": anchor.isoformat(),
        "run_kind": "verify",
        "domain_pace": "fast",
        "provider": "codex",
        "model": f"{model} ({effort})",
        "codex_model": model,
        "reasoning_effort": effort,
        "search_mode": f"codex-{web_search_mode}",
        "codex_web_search": web_search_mode,
        "full_precision": True,
        "concurrency": concurrency,
        "timeout": timeout_s,
        "problem": f"Wave-2 Cold Red-Team / Supersession Audit ({len(verify_claims)} bare claims)",
        "context_blocks": [],
        "lenses": [l.to_dict() for l in lenses],
        "verify_claims": [vc.to_dict() for vc in verify_claims],
        "target_constraints": target_constraints,
    }
    if wave1_run_dir:
        plan_obj["wave1_run_dir"] = wave1_run_dir
    _atomic_write_text(run_dir / "plan.json", json.dumps(plan_obj, ensure_ascii=False, indent=2))

    pending: list[tuple[int, Lens, VerifyClaim]] = []
    for idx, (lens, vc) in enumerate(zip(lenses, verify_claims), start=1):
        meta_path = run_dir / "meta" / f"{idx:02d}_{lens.slug}.json"
        if meta_path.is_file():
            try:
                prev = json.loads(meta_path.read_text(encoding="utf-8"))
                if prev.get("status") == "ok":
                    if args.retry_thin:
                        flags = _thinness_flags(prev, search_mode=f"codex-{web_search_mode}")
                        if not flags:
                            continue
                    else:
                        continue
            except Exception:
                pass
        pending.append((idx, lens, vc))

    if not pending:
        print("All cold verification slots already completed cleanly.")
    else:
        print(f"\nDispatching {len(pending)}/{len(lenses)} cold Codex red-team slots...\n", flush=True)
        scratch_cwd = Path(tempfile.mkdtemp(prefix="codex_verify_cwd_"))
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pending)))) as pool:
                futs = {}
                for idx, lens, vc in pending:
                    prompt_text = _build_codex_verify_prompt(
                        vc=vc,
                        slot_index=idx,
                        total_slots=len(lenses),
                        web_search_mode=web_search_mode,
                        target_constraints=target_constraints,
                        today=anchor,
                    )
                    fut = pool.submit(
                        _run_codex_slot,
                        codex_exe=codex_exe,
                        model=model,
                        effort=effort,
                        web_search_mode=web_search_mode,
                        timeout_s=timeout_s,
                        slot_num=idx,
                        total_slots=len(lenses),
                        lens=lens,
                        prompt_text=prompt_text,
                        scratch_cwd=scratch_cwd,
                        run_dir=run_dir,
                        context_excluded=True,
                        run_kind="verify",
                        claim_text=vc.claim,
                        primary_url=vc.primary_url,
                    )
                    futs[fut] = (idx, lens)

                for fut in as_completed(futs):
                    idx, lens = futs[fut]
                    m = fut.result()
                    flags = _thinness_flags(m, search_mode=f"codex-{web_search_mode}")
                    flag_s = f"  [{','.join(flags)}]" if flags else ""
                    print(
                        f"  [{idx:02d}/{len(lenses):02d}] {m['status']:5s}  {lens.slug:32s}  "
                        f"{m['words']:4d}w  {m['unique_source_count']:2d}src  "
                        f"{m['duration_s']:5.1f}s{flag_s}",
                        flush=True,
                    )
        finally:
            shutil.rmtree(scratch_cwd, ignore_errors=True)

    summary = _build_summary(run_dir)
    _atomic_write_text(run_dir / "SUMMARY.json", json.dumps(summary, ensure_ascii=False, indent=2))
    packet_path, est_tokens = _write_synthesis_packet(run_dir, today=anchor)
    print(
        f"\nDONE: {summary['ok_count']}/{summary['total_count']} ok "
        f"(thin={summary['thin_count']}, err={summary['error_count']}) | "
        f"Prompt Tok: {summary['total_prompt_tokens']:,} | Output Tok: {summary['total_completion_tokens']:,}"
    )
    print(f"Cold Audit Packet (~{est_tokens:,} est tok): {packet_path}")
    return 0 if summary["ok_count"] > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codex-swarm",
        description="Burn Codex Quota parallel research swarm (20-50 gpt-6.3-astra agents on the agent-research-swarm orthogonal lens deck).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run (or resume) a parallel Codex Astra research swarm.")
    r.add_argument("--problem", help="Verbatim user problem text (or '-' for stdin).")
    r.add_argument("--problem-file", help="Path to UTF-8 text file containing the verbatim user problem.")
    r.add_argument("--context-file", action="append", help="Raw reference file(s) quarantined under <CURRENT_SITUATION_RAW> (physically withheld from wildcard/contrarian/recent-shifts slots).")
    r.add_argument("--count", type=int, default=20, help="Number of researchers (default: 20, up to 50).")
    r.add_argument("--domain-pace", choices=VALID_DOMAIN_PACES, default="normal", help="Domain change pace: normal (default) or fast (adds Frontier Paradigm-Shift 12m slot & reframes classics to timeless invariants only).")
    r.add_argument("--lenses-file", help="Optional custom JSON territory lenses file.")
    r.add_argument("--no-wildcards", action="store_true", help="Disable automatic Wildcard/Contrarian protection.")
    r.add_argument("--strict-lint", action="store_true", help="Abort if anti-smuggling linter reports ERRORs.")
    r.add_argument("--model", default=None, help=f"Codex model slug (default: {DEFAULT_CODEX_MODEL}).")
    r.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh"], help=f"Reasoning effort (default: {DEFAULT_CODEX_EFFORT}).")
    r.add_argument("--web-search", default=None, choices=["live", "cached", "indexed", "disabled"], help="Codex web search mode (default: live).")
    r.add_argument("--concurrency", type=int, default=None, help=f"Max concurrent Codex workers (default: {DEFAULT_CODEX_CONCURRENCY}).")
    r.add_argument("--timeout", type=float, default=None, help=f"Per-researcher timeout in seconds (default: {DEFAULT_CODEX_TIMEOUT_S:.0f}).")
    r.add_argument("--out-dir", help="Explicit output directory.")
    r.add_argument("--resume", help="Resume an existing run directory (skips completed ok slots).")
    r.add_argument("--retry-thin", action="store_true", help="With --resume, also re-run slots flagged thin/truncated.")
    r.add_argument("--codex-exe", help="Explicit path to Codex CLI exe (auto-read from ~/.codex/config.toml).")
    r.add_argument("--dry-run", action="store_true", help="Run anti-smuggling lint and print plan without launching Codex.")
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("verify", help="Wave-2 cold non-owning red-team / supersession audit on 3-5 bare claims (recommended default after Wave 1).")
    v.add_argument("--claim", action="append", default=[], help="Bare claim to audit (optionally 'Claim text | https://primary-url'). Repeatable.")
    v.add_argument("--claims-file", help="JSON (list/dict) or line-oriented text/Markdown file of bare claims + primary URLs.")
    v.add_argument("--target-constraints", default="", help="Optional hard physical constraints (never Wave-1 praise).")
    v.add_argument("--from-run", help="Optional Wave-1 run directory (writes verify-<ts>/ inside it).")
    v.add_argument("--model", default=None, help=f"Codex model slug (default: {DEFAULT_CODEX_MODEL}).")
    v.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh"], help=f"Reasoning effort (default: {DEFAULT_CODEX_EFFORT}).")
    v.add_argument("--web-search", default=None, choices=["live", "cached", "indexed", "disabled"], help="Codex web search mode (default: live).")
    v.add_argument("--concurrency", type=int, default=None, help="Max concurrent Codex cold verifiers (default: 5).")
    v.add_argument("--timeout", type=float, default=None, help=f"Per-verifier timeout in seconds (default: {DEFAULT_CODEX_TIMEOUT_S:.0f}).")
    v.add_argument("--out-dir", help="Explicit output directory.")
    v.add_argument("--resume", help="Resume an existing verify run directory.")
    v.add_argument("--retry-thin", action="store_true", help="With --resume, also re-run slots flagged thin/truncated.")
    v.add_argument("--codex-exe", help="Explicit path to Codex CLI exe (auto-read from ~/.codex/config.toml).")
    v.add_argument("--dry-run", action="store_true", help="Validate claims and print plan without launching Codex.")
    v.set_defaults(func=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
