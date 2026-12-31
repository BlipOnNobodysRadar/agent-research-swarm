"""Unit and mock-server E2E tests for `agent-research-swarm audit` (0 real API spend)."""
from __future__ import annotations

import http.server
import io
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SWARM_DIR = Path(__file__).resolve().parent.parent
if str(SWARM_DIR) not in sys.path:
    sys.path.insert(0, str(SWARM_DIR))

from agent_research_swarm import client, code_tools, lenses, swarm


def _make_sample_repo(root: Path) -> None:
    """Create a realistic miniature local codebase with deliberate edge cases and secret traps."""
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / ".venv" / "lib").mkdir(parents=True, exist_ok=True)
    (root / "node_modules" / "dep").mkdir(parents=True, exist_ok=True)

    (root / "README.md").write_text("# Sample Repo\n\nMinimal test target.\n", encoding="utf-8")
    (root / "pkg" / "__init__.py").write_text("from .calc import divide_mean\n", encoding="utf-8")

    # Multi-chunk file (> 30 lines so pagination tests exercise chunk merging cleanly)
    calc_lines = [
        '"""Numeric helpers with an intentional zero-length bug."""',
        "from __future__ import annotations",
        "",
        "class RunningStats:",
        "    def __init__(self) -> None:",
        "        self.items: list[float] = []",
        "",
        "    def add(self, value: float) -> None:",
        "        self.items.append(value)",
        "",
        "    def mean(self) -> float:",
        "        return sum(self.items) / len(self.items)",
        "",
    ]
    for i in range(1, 26):
        calc_lines.append(f"# filler comment line {i}")
    calc_lines.extend(
        [
            "def divide_mean(values: list[float], scale: float = 1.0) -> float:",
            "    total = sum(values)",
            "    return (total / len(values)) / scale",
            "",
        ]
    )
    (root / "pkg" / "calc.py").write_text("\n".join(calc_lines) + "\n", encoding="utf-8")
    (root / "pkg" / "web.ts").write_text(
        "export interface Metrics { ok: boolean }\n"
        "export async function fetchMetrics(url: string) {\n"
        "  return fetch(url);\n"
        "}\n"
        "export const renderCard = (x: string) => x;\n",
        encoding="utf-8",
    )
    (root / "pkg" / "broken.py").write_text("def bad_syntax(:\n    pass\n", encoding="utf-8")
    (root / "tests" / "test_calc.py").write_text(
        "from pkg.calc import divide_mean\n"
        "def test_basic():\n"
        "    assert divide_mean([2.0, 4.0]) == 3.0\n",
        encoding="utf-8",
    )
    # Secret & ignored & binary files that MUST NEVER be exposed
    (root / ".env").write_text("OPENROUTER_API_KEY=sk-secret-do-not-leak\n", encoding="utf-8")
    (root / ".env.local").write_text("SECRET_TOKEN=topsecret\n", encoding="utf-8")
    (root / ".env.example").write_text("OPENROUTER_API_KEY=your-key-here\n", encoding="utf-8")
    (root / "private.pem").write_text("-----BEGIN PRIVATE KEY-----\nSECRET\n", encoding="utf-8")
    (root / "id_rsa").write_text("PRIVATE_KEY_DATA\n", encoding="utf-8")
    (root / "service-account-prod.json").write_text('{"private_key":"secret"}\n', encoding="utf-8")
    (root / ".venv" / "lib" / "site.py").write_text("IGNORED_VENV = True\n", encoding="utf-8")
    (root / "node_modules" / "dep" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (root / "pkg" / "blob.bin").write_bytes(b"\x00\x01\x02BINARY_DATA\xff")


class TestCodeToolsContainmentAndSafety(unittest.TestCase):
    def test_scan_excludes_secrets_binaries_and_ignored_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)
            ctx = code_tools.CodebaseContext(root)
            paths = {f.rel_path for f in ctx.scan_files()}
            self.assertIn("pkg/calc.py", paths)
            self.assertIn("pkg/web.ts", paths)
            self.assertIn("tests/test_calc.py", paths)
            self.assertIn(".env.example", paths)
            # Secrets, binaries, and ignored dirs must be excluded
            for forbidden in (
                ".env",
                ".env.local",
                "private.pem",
                "id_rsa",
                "service-account-prod.json",
                ".venv/lib/site.py",
                "node_modules/dep/index.js",
                "pkg/blob.bin",
            ):
                self.assertNotIn(forbidden, paths)

    def test_path_containment_blocks_traversal_outside_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            _make_sample_repo(repo)
            outside = base / "outside.txt"
            outside.write_text("OUTSIDE_SECRET", encoding="utf-8")

            ctx = code_tools.CodebaseContext(repo)
            blocked_cases = [
                ("../outside.txt", "PATH_OUTSIDE_TARGET"),
                (str(outside), "PATH_OUTSIDE_TARGET"),
                ("\\\\server\\share\\file.txt", "PATH_OUTSIDE_TARGET"),
                ("/etc/passwd", "PATH_OUTSIDE_TARGET"),
                (".env", "SECRET_BLOCKED"),
                (".env.local", "SECRET_BLOCKED"),
                ("private.pem", "SECRET_BLOCKED"),
                ("id_rsa", "SECRET_BLOCKED"),
                ("service-account-prod.json", "SECRET_BLOCKED"),
                (".venv/lib/site.py", "IGNORED_PATH"),
                ("pkg/blob.bin", "BINARY_FILE"),
            ]
            for raw_p, expected_code in blocked_cases:
                out = code_tools.tool_read_code_file(ctx, path=raw_p)
                self.assertFalse(out["ok"], f"Expected {raw_p!r} to be blocked, got {out}")
                self.assertIn(expected_code, out["error"], f"For {raw_p!r}, got {out['error']}")

            # Benign normalized paths inside repo work cleanly (including Windows backslash)
            ok_win = code_tools.tool_read_code_file(ctx, path=r"pkg\calc.py", start_line=1, end_line=5)
            self.assertTrue(ok_win["ok"])
            self.assertEqual(ok_win["path"], "pkg/calc.py")
            self.assertEqual(ok_win["start_line"], 1)
            self.assertEqual(ok_win["end_line"], 5)

            ok_lead_slash = code_tools.tool_read_code_file(ctx, path="/pkg/calc.py", start_line=1, end_line=3)
            self.assertTrue(ok_lead_slash["ok"])
            self.assertEqual(ok_lead_slash["path"], "pkg/calc.py")

    def test_include_exclude_globs_and_single_file_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)

            ctx_inc = code_tools.CodebaseContext(root, include_globs=("pkg/**",), exclude_globs=("**/broken.py",))
            paths = [f.rel_path for f in ctx_inc.scan_files()]
            self.assertIn("pkg/calc.py", paths)
            self.assertIn("pkg/web.ts", paths)
            self.assertNotIn("pkg/broken.py", paths)
            self.assertNotIn("tests/test_calc.py", paths)
            # Excluded file cannot be read directly either
            excl_read = code_tools.tool_read_code_file(ctx_inc, path="pkg/broken.py")
            self.assertFalse(excl_read["ok"])
            self.assertIn("EXCLUDED_PATH", excl_read["error"])

            # Single-file target mode
            ctx_single = code_tools.CodebaseContext(root / "pkg" / "calc.py")
            self.assertEqual([f.rel_path for f in ctx_single.scan_files()], ["calc.py"])
            self.assertTrue(code_tools.tool_read_code_file(ctx_single, path="calc.py")["ok"])
            other = code_tools.tool_read_code_file(ctx_single, path="web.ts")
            self.assertFalse(other["ok"])
            self.assertIn("PATH_OUTSIDE_TARGET", other["error"])

    def test_read_pagination_contiguous_coverage_outline_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_sample_repo(root)
            ctx = code_tools.CodebaseContext(root)

            # Chunked read of pkg/calc.py
            r1 = code_tools.tool_read_code_file(ctx, path="pkg/calc.py", start_line=1, max_lines=20)
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["has_more"])
            self.assertTrue(r1["truncated"])
            self.assertEqual(r1["start_line"], 1)
            self.assertEqual(r1["end_line"], 20)
            self.assertEqual(r1["next_start_line"], 21)
            self.assertIn("L0001:", r1["content"])

            # Partial summary after chunk 1
            comp1, part1 = client.summarize_code_read_records([r1])
            self.assertEqual(comp1, {})
            self.assertIn("pkg/calc.py", part1)
            self.assertEqual(part1["pkg/calc.py"]["ranges"], [[1, 20]])

            # Read remainder
            r2 = code_tools.tool_read_code_file(ctx, path="pkg/calc.py", start_line=r1["next_start_line"], max_lines=50)
            self.assertTrue(r2["ok"])
            self.assertFalse(r2["has_more"])
            self.assertEqual(r2["end_line"], r2["total_lines"])

            # Merged records certify pkg/calc.py read IN FULL
            comp2, part2 = client.summarize_code_read_records([r1, r2])
            self.assertIn("pkg/calc.py", comp2)
            self.assertEqual(part2, {})

            # Outline extracts Python AST + syntax error + TypeScript symbols
            ol = code_tools.tool_get_code_outline(ctx, path="pkg")
            self.assertTrue(ol["ok"])
            self.assertIn("class RunningStats", ol["content"])
            self.assertIn("def divide_mean(values, scale=...)", ol["content"])
            self.assertIn("SYNTAX_ERROR", ol["content"])
            self.assertIn("fetchMetrics", ol["content"])
            self.assertIn("renderCard", ol["content"])

            # Search finds literal & regex matches and rejects bad regex cleanly
            s_lit = code_tools.tool_search_code(ctx, pattern="divide_mean", glob="*.py")
            self.assertTrue(s_lit["ok"])
            self.assertGreaterEqual(s_lit["count"], 2)
            self.assertIn("pkg/calc.py", s_lit["matched_files"])
            self.assertIn("tests/test_calc.py", s_lit["matched_files"])

            s_bad = code_tools.tool_search_code(ctx, pattern="[unclosed", is_regex=True)
            self.assertFalse(s_bad["ok"])
            self.assertIn("INVALID_REGEX", s_bad["error"])

    def test_git_diff_tool_filters_secrets_and_blocks_flag_injection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(["git", "init", str(root)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@local"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / ".env").write_text("API_KEY=old\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-m", "init"], check=True, stdout=subprocess.PIPE)

            # Modify both app.py and .env
            (root / "app.py").write_text("x = 2\ny = x / 0\n", encoding="utf-8")
            (root / ".env").write_text("API_KEY=new-secret-value\n", encoding="utf-8")

            ctx = code_tools.CodebaseContext(root, git_diff_ref="working")
            changed = code_tools.get_git_changed_files(ctx)
            self.assertIn("app.py", changed)
            self.assertNotIn(".env", changed)

            diff_out = code_tools.tool_read_git_diff(ctx)
            self.assertTrue(diff_out["ok"])
            self.assertIn("y = x / 0", diff_out["content"])
            self.assertNotIn("new-secret-value", diff_out["content"])

            # Reject git flag injection via ref
            bad_ref = code_tools.tool_read_git_diff(ctx, ref="--output=pwned.txt")
            self.assertFalse(bad_ref["ok"])
            self.assertIn("INVALID_GIT_REF", bad_ref["error"])


class TestAuditLensesAndParsing(unittest.TestCase):
    def test_select_audit_lenses_preserves_contrarian_and_wildcard(self) -> None:
        for n in (1, 2, 4, 6, 12, 16, 20):
            deck = lenses.select_audit_lenses(n)
            self.assertEqual(len(deck), n)
            self.assertEqual(len({l.slug for l in deck}), n)
            if n >= 2:
                self.assertGreaterEqual(sum(1 for l in deck if l.kind == "wildcard"), 1)
            if n >= 4:
                self.assertGreaterEqual(sum(1 for l in deck if l.kind == "contrarian"), 1)
            if n >= 16:
                self.assertEqual(sum(1 for l in deck if l.kind == "wildcard"), 2)
                self.assertEqual(sum(1 for l in deck if l.kind == "contrarian"), 2)

    def test_severity_and_uninspected_citation_extractors(self) -> None:
        sample_report = """### 1. Executive Verdict
No false alarms here; real bugs below.

### 2. Verified Bugs & Edge Cases
- **[CRITICAL]** Zero-division crash on empty list
  - **Location:** `pkg/calc.py:L11-L12`
- **[HIGH]** Unchecked zero scale factor
  - **Location:** `pkg/calc.py:L40-L42`
- **[MEDIUM]** Broken syntax in `pkg/broken.py`
  - **Location:** `pkg/broken.py:L1-L2`

### 3. High-ROI Improvements & Simplifications
- **[SIMPLIFICATION] Consolidate mean helpers** — `pkg/calc.py:L11-L42`
- **[IMPROVEMENT] Guard fetch errors** — `pkg/web.ts:L2-L4`

### 4. Test Gaps & Silent-Green Blindspots
Missing empty-input test in `tests/test_calc.py`.

### 5. Files & Line Ranges Inspected (Audit Trail)
Inspected `pkg/calc.py:L1-L42`.
"""
        sev = swarm._extract_audit_severities(sample_report)
        self.assertEqual(sev, {"CRITICAL": 1, "HIGH": 1, "MEDIUM": 1, "LOW": 0, "IMPROVEMENT": 2})

        # Audit truncation detector recognizes audit sections cleanly
        self.assertEqual(client.detect_report_truncation(sample_report, report_kind="audit"), [])

        # Uninspected citation detector flags files cited in prose that were never read/searched
        uninspected = swarm._extract_uninspected_file_citations(
            sample_report,
            repo_files=["pkg/calc.py", "pkg/broken.py", "pkg/web.ts", "tests/test_calc.py", "README.md"],
            inspected_files={"pkg/calc.py"},
        )
        self.assertEqual(uninspected, ["pkg/broken.py", "pkg/web.ts", "tests/test_calc.py"])


class TestAuditMockServerE2E(unittest.TestCase):
    def test_audit_cli_e2e_tool_loop_packet_inspect_and_retry_thin(self) -> None:
        """Full E2E test of `agent-research-swarm audit` with mock OpenAI-compatible server ($0)."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "my_new_app"
            repo.mkdir()
            _make_sample_repo(repo)
            out_dir = base / "audit_run"

            slot_turns: dict[str, int] = {}
            slot_lock = threading.Lock()
            seen_tool_names: set[str] = set()
            retry_mode = {"active": False}

            class MockAuditHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    for t in body.get("tools") or []:
                        fn = (t.get("function") or {}).get("name")
                        if fn:
                            seen_tool_names.add(fn)
                    msgs = body.get("messages") or []
                    user0 = str(msgs[1].get("content") or "") if len(msgs) > 1 else ""
                    is_slot2 = "Code Auditor 02/" in user0
                    slot_key = "slot2" if is_slot2 else "slot1"
                    with slot_lock:
                        slot_turns[slot_key] = slot_turns.get(slot_key, 0) + 1
                        step = slot_turns[slot_key]

                    if slot_key == "slot2" and not retry_mode["active"]:
                        # Deliberately produce a thin no-files-read report on first run so --retry-thin is verified
                        msg = {
                            "role": "assistant",
                            "content": "### 1. Executive Verdict\nLooks fine without reading any files.\n",
                        }
                    elif step == 1 or (slot_key == "slot2" and retry_mode["active"] and step == 2):
                        # Turn 1: call outline + read_code_file chunk 1 + search_code
                        msg = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"tc_{slot_key}_1",
                                    "type": "function",
                                    "function": {"name": "get_code_outline", "arguments": json.dumps({"path": "pkg"})},
                                },
                                {
                                    "id": f"tc_{slot_key}_2",
                                    "type": "function",
                                    "function": {
                                        "name": "read_code_file",
                                        "arguments": json.dumps({"path": "pkg/calc.py", "start_line": 1, "max_lines": 20}),
                                    },
                                },
                                {
                                    "id": f"tc_{slot_key}_3",
                                    "type": "function",
                                    "function": {
                                        "name": "search_code",
                                        "arguments": json.dumps({"pattern": "divide_mean"}),
                                    },
                                },
                            ],
                        }
                    elif (slot_key == "slot1" and step == 2) or (slot_key == "slot2" and retry_mode["active"] and step == 3):
                        # Turn 2: paginate rest of pkg/calc.py so it certifies read-in-full + read tests/test_calc.py
                        msg = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"tc_{slot_key}_4",
                                    "type": "function",
                                    "function": {
                                        "name": "read_code_file",
                                        "arguments": json.dumps({"path": "pkg/calc.py", "start_line": 21, "max_lines": 50}),
                                    },
                                },
                                {
                                    "id": f"tc_{slot_key}_5",
                                    "type": "function",
                                    "function": {
                                        "name": "read_code_file",
                                        "arguments": json.dumps({"path": "tests/test_calc.py", "start_line": 1, "max_lines": 50}),
                                    },
                                },
                            ],
                        }
                    else:
                        # Final turn: full 5-section evidence-backed audit report (>= 260 words so not thin)
                        sev_tag = "[CRITICAL]" if slot_key == "slot1" else "[HIGH]"
                        filler = " ".join(["Verified directly from numbered source lines on disk."] * 28)
                        report = (
                            f"### 1. Executive Verdict\n"
                            f"- Found verified division-by-zero defects in `pkg/calc.py` affecting both `RunningStats.mean` and `divide_mean`.\n\n"
                            f"### 2. Verified Bugs & Edge Cases\n"
                            f"- **{sev_tag}** ZeroDivisionError on empty input in `RunningStats.mean` and `divide_mean`\n"
                            f"  - **Location:** `pkg/calc.py:L11-L12` and `pkg/calc.py:L39-L41`\n"
                            f"  - **Code Evidence:** `return sum(self.items) / len(self.items)`\n"
                            f"  - **Trigger & Failure Mode:** Calling `RunningStats().mean()` or `divide_mean([])` raises `ZeroDivisionError`; passing `scale=0.0` also crashes.\n"
                            f"  - **Concrete Fix:** Guard `if not values: raise ValueError('values must be non-empty')` and `if scale == 0: raise ValueError('scale must be non-zero')`.\n"
                            f"  - **Verification Test:** Assert `pytest.raises(ValueError)` for `divide_mean([])` and `divide_mean([1.0], scale=0.0)`.\n\n"
                            f"### 3. High-ROI Improvements & Simplifications\n"
                            f"- **[IMPROVEMENT] Unify mean helper** — `pkg/calc.py:L11-L41`\n"
                            f"  - **Why it matters:** Prevents validation logic from drifting between `RunningStats.mean` and `divide_mean`.\n"
                            f"  - **Concrete change:** Delegate `RunningStats.mean()` to shared validated helper. {filler}\n\n"
                            f"### 4. Test Gaps & Silent-Green Blindspots\n"
                            f"- `tests/test_calc.py:L1-L3` only checks non-empty positive inputs and omits zero-length and `scale=0.0` cases.\n"
                            f"- Also noticed `pkg/web.ts` lacks response status checking.\n\n"
                            f"### 5. Files & Line Ranges Inspected (Audit Trail)\n"
                            f"- `pkg/calc.py:L1-L42` (read in full across two contiguous chunks)\n"
                            f"- `tests/test_calc.py:L1-L3` (read in full)\n"
                        )
                        msg = {"role": "assistant", "content": report}

                    resp = {
                        "id": "chatcmpl-audit-test",
                        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1200, "completion_tokens": 400, "cost": 0.0012},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            with socketserver.TCPServer(("127.0.0.1", 0), MockAuditHandler) as srv:
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    api_base = f"http://127.0.0.1:{port}/v1"

                    # 1. Dry-run & preview (0 HTTP calls)
                    buf_dry = io.StringIO()
                    with redirect_stdout(buf_dry):
                        rc_dry = swarm.main(["audit", "--target", str(repo), "--count", "2", "--dry-run"])
                    self.assertEqual(rc_dry, 0)
                    self.assertIn("DRY-RUN ONLY", buf_dry.getvalue())
                    self.assertIn("Search:      none", buf_dry.getvalue())

                    buf_prev = io.StringIO()
                    with redirect_stdout(buf_prev):
                        rc_prev = swarm.main(["audit", "--target", str(repo), "--count", "2", "--preview"])
                    self.assertEqual(rc_prev, 0)
                    self.assertIn("AUDIT TARGET MANIFEST", buf_prev.getvalue())
                    self.assertIn("pkg/calc.py", buf_prev.getvalue())
                    self.assertNotIn(".env.local", buf_prev.getvalue())

                    # 2. Live mock run (2 auditors: slot 1 reads files cleanly, slot 2 skips reading -> flagged thin)
                    buf_run = io.StringIO()
                    with redirect_stdout(buf_run):
                        rc_run = swarm.main(
                            [
                                "audit",
                                "--target", str(repo),
                                "--count", "2",
                                "--provider", "custom",
                                "--base-url", api_base,
                                "--out-dir", str(out_dir),
                                "--concurrency", "1",
                            ]
                        )
                    self.assertEqual(rc_run, 0)
                    # Local code tools only (no web search tools leaked when --search defaults to none)
                    self.assertTrue({"list_code_files", "get_code_outline", "read_code_file", "search_code"}.issubset(seen_tool_names))
                    self.assertNotIn("web_search", seen_tool_names)
                    self.assertNotIn("fetch_url", seen_tool_names)

                    summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["run_kind"], "audit")
                    self.assertEqual(summary["ok_count"], 2)
                    self.assertEqual(summary["thin_count"], 1)
                    self.assertIn("no_files_read", summary["thin_slots"][0]["flags"])
                    self.assertEqual(summary["complete_files_read_count"], 2)
                    self.assertEqual(summary["severity_counts"]["CRITICAL"], 1)

                    packet_txt = (out_dir / "SYNTHESIS_PACKET.md").read_text(encoding="utf-8")
                    self.assertIn("Local Codebase Bug-Finding & Audit Synthesis Packet", packet_txt)
                    self.assertIn("Swarm File Coverage (Programmatic)", packet_txt)
                    self.assertIn("Unread Repo Files (Coverage Blindspots)", packet_txt)
                    self.assertIn("**WARNING — Repo Files Cited Without Reading/Searching:** `pkg/web.ts`", packet_txt)

                    # 3. Inspect CLI handles audit runs cleanly
                    buf_ins = io.StringIO()
                    with redirect_stdout(buf_ins):
                        rc_ins = swarm.main(["inspect", str(out_dir)])
                    self.assertEqual(rc_ins, 0)
                    self.assertIn("Kind: audit", buf_ins.getvalue())
                    self.assertIn("no_files_read", buf_ins.getvalue())
                    self.assertIn("agent-research-swarm audit --resume", buf_ins.getvalue())

                    # 4. Resume + --retry-thin repairs slot 2 cleanly without rerunning slot 1
                    retry_mode["active"] = True
                    buf_res = io.StringIO()
                    with redirect_stdout(buf_res):
                        rc_res = swarm.main(
                            [
                                "run",
                                "--resume", str(out_dir),
                                "--retry-thin",
                                "--concurrency", "1",
                            ]
                        )
                    self.assertEqual(rc_res, 0)
                    summary2 = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary2["thin_count"], 0)
                    self.assertEqual(summary2["severity_counts"]["CRITICAL"], 1)
                    self.assertEqual(summary2["severity_counts"]["HIGH"], 1)
                finally:
                    srv.shutdown()


if __name__ == "__main__":
    unittest.main()
