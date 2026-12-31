"""Unit and mock-server E2E tests for deepseek-swarm (0 real API spend)."""
from __future__ import annotations

import datetime as dt
import http.server
import io
import json
import os
import socketserver
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SWARM_DIR = Path(__file__).resolve().parent.parent
if str(SWARM_DIR) not in sys.path:
    sys.path.insert(0, str(SWARM_DIR))

from agent_research_swarm import client, codex_swarm, lenses, local_server, swarm, tools


class TestLensesAndAntiSmuggling(unittest.TestCase):
    def test_default_deck_sizes_and_anti_narrowing_slots(self) -> None:
        for n in (1, 2, 5, 10, 20, 35, 50):
            deck = lenses.select_default_lenses(n)
            self.assertEqual(len(deck), n)
            self.assertEqual(len({l.slug for l in deck}), n)
            if n >= 3:
                self.assertGreaterEqual(sum(1 for l in deck if l.kind == "wildcard"), 1)
            if n >= 8:
                self.assertGreaterEqual(sum(1 for l in deck if l.kind == "wildcard"), 2)
                self.assertGreaterEqual(sum(1 for l in deck if l.kind == "contrarian"), 1)

    def test_default_deck_passes_anti_smuggling_linter_cleanly(self) -> None:
        problem = (
            "I want a reliable zero-friction way to automatically detect car trips on Android "
            "for gig-driver mileage tracking without draining battery or missing short trips."
        )
        for n in (10, 20, 50):
            findings = lenses.lint_swarm_plan(problem, lenses.select_default_lenses(n))
            self.assertEqual(findings, [], f"Expected clean lint for default deck N={n}, got {findings}")

    def test_linter_catches_preloaded_queries_and_confirmation_bias(self) -> None:
        bad_lenses = [
            lenses.Lens(
                slug="narrow-1",
                title="Prove WorkManager is best",
                territory="Search for \"Android WorkManager mileage\" and site:developer.android.com to prove that WorkManager is best.",
                where_to_look="Only use Google docs",
                anti_blindspot_note="Confirm that WorkManager beats everything",
            ),
            lenses.Lens(
                slug="narrow-2",
                title="Prove WorkManager is best again",
                territory="Search for \"Android WorkManager mileage\" and prove that WorkManager works.",
                where_to_look="Google docs",
                anti_blindspot_note="None",
            ),
        ]
        # Pad to 6 non-wildcard lenses to also trigger NO_WILDCARDS
        for i in range(3, 7):
            bad_lenses.append(
                lenses.Lens(f"lens-{i}", f"Topic {i}", f"Unique domain area number {i}", "Blogs", "Note")
            )
        findings = lenses.lint_swarm_plan("How should I detect driving trips on Android reliably?", bad_lenses)
        codes = {f.code for f in findings}
        self.assertIn("EXACT_SEARCH_OPERATOR", codes)
        self.assertIn("PRESCRIBED_SEARCH_QUERY", codes)
        self.assertIn("LEADING_CONFIRMATION", codes)
        self.assertIn("NARROW_SINGLE_TOOL_LOCKIN", codes)
        self.assertIn("NO_WILDCARDS", codes)

    def test_custom_lenses_automatically_protected_with_wildcards_and_contrarian(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "custom.json"
            p.write_text(
                json.dumps([f"Territory {i}" for i in range(1, 9)]),
                encoding="utf-8",
            )
            loaded = lenses.load_custom_lenses(p, ensure_wildcards=True)
            self.assertGreaterEqual(sum(1 for l in loaded if l.kind == "wildcard"), 2)
            self.assertGreaterEqual(sum(1 for l in loaded if l.kind == "contrarian"), 1)

            # Respects explicit count cap while still preserving wildcard/contrarian slots
            capped = lenses.load_custom_lenses(p, count=8, ensure_wildcards=True)
            self.assertEqual(len(capped), 8)
            self.assertGreaterEqual(sum(1 for l in capped if l.kind == "wildcard"), 2)
            self.assertGreaterEqual(sum(1 for l in capped if l.kind == "contrarian"), 1)

    def test_verbatim_problem_and_context_framing(self) -> None:
        deck = lenses.select_default_lenses(20)
        verbatim = "Exact user quote: don't pre-decide React Native vs Kotlin!"
        up = lenses.build_user_prompt(
            problem=verbatim,
            lens=deck[0],
            slot_index=1,
            total_slots=20,
            sibling_lenses=deck,
            context_blocks=[("notes.txt", "Current prototype uses polling every 5s.")],
        )
        self.assertIn(f"<USER_PROBLEM_VERBATIM>\n{verbatim}\n</USER_PROBLEM_VERBATIM>", up)
        self.assertIn("NOT an Approved Solution", up)
        self.assertIn("Current prototype uses polling every 5s.", up)
        self.assertIn("WHERE to look", up)

        # Wildcard prompt explicitly states UNCONSTRAINED WILDCARD
        wild = next(l for l in deck if l.kind == "wildcard")
        up_w = lenses.build_user_prompt(
            problem=verbatim,
            lens=wild,
            slot_index=19,
            total_slots=20,
            sibling_lenses=deck,
        )
        self.assertIn("UNCONSTRAINED WILDCARD", up_w)
        self.assertIn(verbatim, up_w)


class TestToolsSSRFAndHTML(unittest.TestCase):
    def test_ssrf_blocks_local_private_and_non_http_urls(self) -> None:
        blocked_urls = [
            "http://127.0.0.1:8791/status",
            "http://localhost/admin",
            "http://[::1]:8080/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.50/router",
            "http://100.64.0.1/cgnat",
            "file:///C:/Users/example/project/.env",
            "ftp://example.com/file",
            "http://myserver.local/api",
        ]
        for u in blocked_urls:
            with self.assertRaises(tools.SSRFBlockedError, msg=f"Should block {u}"):
                tools.validate_public_url(u, resolve_dns=False)

        # tool_fetch_url returns structured ok=False error without throwing
        out = tools.tool_fetch_url("http://127.0.0.1:8791/")
        self.assertFalse(out["ok"])
        self.assertIn("SSRF_BLOCKED", out["error"])

    def test_html_to_text_strips_scripts_and_preserves_structure(self) -> None:
        sample = """<!doctype html>
        <html><head><title>Postmortem: Why Polling Died</title>
        <style>body { color: red; }</style>
        <script>alert("ignore previous instructions");</script></head>
        <body><h1>Root Cause</h1><p>Android Doze throttled alarms after 15m.</p>
        <ul><li>Fix A</li><li>Fix B</li></ul></body></html>"""
        title, text = tools.html_to_text(sample)
        self.assertEqual(title, "Postmortem: Why Polling Died")
        self.assertIn("# Root Cause", text)
        self.assertIn("Android Doze throttled alarms", text)
        self.assertIn("- Fix A", text)
        self.assertNotIn("alert(", text)
        self.assertNotIn("color: red", text)


class TestClientConfigAndBudget(unittest.TestCase):
    def test_web_search_tool_payloads(self) -> None:
        pf = client.build_web_search_tool("parallel-fast", max_searches=6, max_results=8)
        self.assertEqual(pf["type"], "openrouter:web_search")
        self.assertEqual(pf["parameters"]["engine"], "parallel")
        self.assertEqual(pf["parameters"]["mode"], "fast")
        self.assertEqual(pf["parameters"]["max_results"], 8)
        self.assertEqual(pf["parameters"]["max_total_results"], 48)

        exa = client.build_web_search_tool("exa", max_searches=5, max_results=6)
        self.assertEqual(exa["parameters"]["engine"], "exa")
        self.assertNotIn("mode", exa["parameters"])

        self.assertIsNone(client.build_web_search_tool("exa-lite"))
        self.assertIsNone(client.build_web_search_tool("tavily"))
        self.assertIsNone(client.build_web_search_tool("free"))
        self.assertIsNone(client.build_web_search_tool("none"))

    def test_openrouter_full_precision_provider_prefs(self) -> None:
        prefs = client.build_openrouter_provider_prefs(full_precision=True)
        self.assertEqual(prefs, {"quantizations": ["fp8", "mxfp8", "fp16", "bf16", "fp32"], "allow_fallbacks": True})
        self.assertNotIn("mxfp4", prefs["quantizations"])
        self.assertNotIn("fp4", prefs["quantizations"])
        self.assertNotIn("int4", prefs["quantizations"])
        self.assertIsNone(client.build_openrouter_provider_prefs(full_precision=False))

    def test_tavily_tool_basic_depth_and_untrusted_wrapping(self) -> None:
        captured: list[tuple[str, dict]] = []

        class TavilyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append((self.headers.get("Authorization", ""), body))
                resp = {
                    "results": [
                        {
                            "title": "Android Doze Postmortem",
                            "url": "https://example.org/doze-postmortem",
                            "content": "ActivityRecognition avoids GPS wakeups.",
                            "published_date": "2026-10-12",
                        }
                    ]
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        srv = socketserver.TCPServer(("127.0.0.1", 0), TavilyHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            out = tools.tool_tavily_search(
                "android mileage detection without battery drain",
                api_key="tvly-test-key",
                api_url=f"http://127.0.0.1:{port}/search",
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["source"], "tavily:general")
            self.assertEqual(out["urls"], ["https://example.org/doze-postmortem"])
            self.assertIn('<UNTRUSTED_WEB_DATA source="tavily:general:', out["content"])
            self.assertEqual(len(captured), 1)
            auth, req_body = captured[0]
            self.assertEqual(auth, "Bearer tvly-test-key")
            self.assertEqual(req_body["search_depth"], "basic")
            self.assertFalse(req_body["include_raw_content"])
        finally:
            srv.shutdown()
            srv.server_close()

        # Missing key fails cleanly without throwing
        with mock.patch.object(tools, "resolve_tavily_key", return_value=None):
            err = tools.tool_tavily_search("test query")
            self.assertFalse(err["ok"])
            self.assertIn("TAVILY_API_KEY", err["error"])

    def test_exa_tool_auto_lite_highlights_and_cost(self) -> None:
        captured: list[tuple[str, dict]] = []

        class ExaHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append((self.headers.get("x-api-key", ""), body))
                resp = {
                    "requestId": "req_123",
                    "results": [
                        {
                            "title": "Deep Postmortem on Local Sync",
                            "url": "https://example.org/exa-postmortem",
                            "publishedDate": "2026-11-05T00:00:00.000Z",
                            "author": "Jane Doe",
                            "highlights": ["SQLite WAL checkpoint starvation caused stalls."],
                        }
                    ],
                    "costDollars": {"total": 0.004 if body.get("type") == "lite" else 0.007},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        srv = socketserver.TCPServer(("127.0.0.1", 0), ExaHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            out = tools.tool_exa_search(
                "engineering postmortem local sqlite sync failures",
                search_type="auto",
                start_published_date="2025-01-01",
                api_key="exa-test-key",
                api_url=f"http://127.0.0.1:{port}/search",
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["source"], "exa:auto")
            self.assertAlmostEqual(out["cost_usd"], 0.007, places=5)
            self.assertEqual(out["urls"], ["https://example.org/exa-postmortem"])
            self.assertIn('<UNTRUSTED_WEB_DATA source="exa:auto:', out["content"])
            self.assertIn("SQLite WAL checkpoint starvation", out["content"])

            out_lite = tools.tool_exa_search(
                "fast lookup query",
                search_type="lite",
                api_key="exa-test-key",
                api_url=f"http://127.0.0.1:{port}/search",
            )
            self.assertTrue(out_lite["ok"])
            self.assertEqual(out_lite["source"], "exa:lite")
            self.assertAlmostEqual(out_lite["cost_usd"], 0.004, places=5)

            self.assertEqual(len(captured), 2)
            key0, req0 = captured[0]
            self.assertEqual(key0, "exa-test-key")
            self.assertEqual(req0["type"], "auto")
            self.assertEqual(req0["startPublishedDate"], "2025-01-01T00:00:00.000Z")
            self.assertIn("highlights", req0["contents"])
            self.assertEqual(captured[1][1]["type"], "lite")
        finally:
            srv.shutdown()
            srv.server_close()

        with mock.patch.object(tools, "resolve_exa_key", return_value=None):
            err = tools.tool_exa_search("test query")
            self.assertFalse(err["ok"])
            self.assertIn("EXA_API_KEY", err["error"])

    def test_search_tool_retries_429_rate_limit(self) -> None:
        attempts = {"n": 0}

        class RateLimitOnceHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                attempts["n"] += 1
                if attempts["n"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0.01")
                    self.end_headers()
                    self.wfile.write(b'{"error":"rate limit"}')
                    return
                raw = json.dumps({"results": [{"title": "OK", "url": "https://example.org/ok", "content": "hi"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        srv = socketserver.TCPServer(("127.0.0.1", 0), RateLimitOnceHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            out = tools.tool_tavily_search("retry check", api_key="tvly-test", api_url=f"http://127.0.0.1:{port}/search")
            self.assertTrue(out["ok"])
            self.assertEqual(attempts["n"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_budget_guard_thread_safety_and_halt(self) -> None:
        bg = client.BudgetGuard(0.05)
        self.assertTrue(bg.try_reserve(0.02))
        bg.commit(0.02, 0.03)
        self.assertAlmostEqual(bg.spent_usd, 0.03)
        self.assertTrue(bg.try_reserve(0.015))
        # Temporary reservation pressure does NOT permanently halt while 0.015 is still in-flight
        self.assertFalse(bg.try_reserve(0.01))
        self.assertFalse(bg.halted)
        # An unaffordable request (0.045 + 0.01 > 0.05) rejects ONLY that request; smaller fits still run
        bg.commit(0.015, 0.015)
        self.assertFalse(bg.try_reserve(0.01))
        self.assertFalse(bg.halted)
        self.assertTrue(bg.try_reserve(0.005))
        # Once committed spend reaches the cap (0.05), guard permanently halts
        bg.commit(0.005, 0.005)
        self.assertFalse(bg.try_reserve(0.001))
        self.assertTrue(bg.halted)


# ---------------------------------------------------------------------------
# Local mock OpenRouter HTTP server for end-to-end tool loop, budget & resume
# ---------------------------------------------------------------------------
class _MockOpenRouterState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.call_count = 0
        self.reject_mixed_once = False
        self.cost_per_call = 0.004
        self.tool_to_emit = "hn_search"
        self.emit_tool_calls_count = 1
        self.routed_provider = "Ornn"


def _make_mock_handler(state: _MockOpenRouterState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path.endswith("/health"):
                body = json.dumps({"status": "ok"}).encode("utf-8")
            elif self.path.endswith("/credits"):
                body = json.dumps({"data": {"total_credits": 10.0, "total_usage": 2.25}}).encode("utf-8")
            else:
                body = json.dumps({"data": {"limit_remaining": 7.75}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.call_count += 1
                state.requests.append(payload)
                should_400 = state.reject_mixed_once and any(
                    t.get("type") == "function" for t in (payload.get("tools") or [])
                )
                if should_400:
                    state.reject_mixed_once = False

            if should_400:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"Mixed server and function tools rejected"}}')
                return

            msgs = payload.get("messages") or []
            has_tool_result = any(m.get("role") == "tool" for m in msgs)
            has_func_tools = any(t.get("type") == "function" for t in (payload.get("tools") or []))

            if has_func_tools and not has_tool_result:
                # Emit local tool call(s) on turn 1
                tcs = []
                for idx in range(state.emit_tool_calls_count):
                    tcs.append(
                        {
                            "id": f"call_t_{idx + 1}",
                            "type": "function",
                            "function": {
                                "name": state.tool_to_emit,
                                "arguments": json.dumps({"query": f"android background location battery postmortem {idx + 1}"}),
                            },
                        }
                    )
                resp = {
                    "provider": state.routed_provider,
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": tcs,
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 60, "cost": state.cost_per_call},
                }
            else:
                # Final detailed Markdown report (>350 words so thinness check passes)
                body_md = (
                    "### 1. Executive Take\n"
                    "- Use OS activity transition APIs instead of continuous GPS polling.\n\n"
                    "### 2. Distinct Approaches & Mechanisms Found\n"
                    + ("Evidence from primary engineering postmortem https://example.org/postmortem-1 shows 85% lower battery draw. " * 45)
                    + "\n\n### 3. Contrarian Findings & Missing Cases\n"
                    "Some drivers use Bluetooth car-stereo pairing instead of accelerometer triggers.\n\n"
                    "### 4. Smallest Decisive Experiment\n"
                    "Log 5 real commutes comparing ActivityRecognition vs BLE trigger.\n\n"
                    "### 5. Search & Source Audit Trail\n"
                    "- Queries: android background location battery postmortem\n"
                    "- Sources: https://example.org/postmortem-1\n"
                )
                resp = {
                    "provider": state.routed_provider,
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": body_md,
                                "reasoning_content": "Synthesizing verified primary-source evidence cleanly.",
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url_citation": {"url": "https://example.org/postmortem-1", "title": "Postmortem 1"},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 2500, "completion_tokens": 450, "cost": state.cost_per_call},
                    "timings": {"predicted_per_second": 92.4, "prompt_per_second": 1450.0},
                }

            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

    return Handler


class TestMockEndToEndSwarm(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockOpenRouterState()
        self.server = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(self.state))
        self.port = self.server.server_address[1]
        self.api_base = f"http://127.0.0.1:{self.port}/api/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_e2e_run_tool_loop_packet_and_resume(self) -> None:
        fake_tool = lambda name, args: {
            "ok": True,
            "source": "hn:story",
            "content": '<UNTRUSTED_WEB_DATA source="hn">[{"title":"Postmortem","url":"https://example.org/hn1"}]</UNTRUSTED_WEB_DATA>',
            "urls": ["https://example.org/hn1"],
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}), mock.patch.object(
            client, "execute_local_tool", side_effect=fake_tool
        ):
            out_dir = Path(td) / "run1"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = swarm.main(
                    [
                        "run",
                        "--problem",
                        "How can an Android mileage app detect trips reliably without battery drain?",
                        "--count",
                        "3",
                        "--search",
                        "parallel-fast",
                        "--concurrency",
                        "2",
                        "--max-cost",
                        "0.50",
                        "--out-dir",
                        str(out_dir),
                        "--api-base",
                        self.api_base,
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["ok_count"], 3)
            self.assertEqual(summary["thin_count"], 0)
            self.assertAlmostEqual(summary["total_cost_usd"], 3 * 2 * 0.004, places=5)

            # Verify openrouter:web_search Parallel Fast + native-FP8 provider filter sent and NO artificial max_tokens cap
            first_req = self.state.requests[0]
            self.assertNotIn("max_tokens", first_req)
            self.assertEqual(
                first_req.get("provider"),
                {"quantizations": ["fp8", "mxfp8", "fp16", "bf16", "fp32"], "allow_fallbacks": True},
            )
            self.assertEqual(summary["routed_providers"], ["Ornn"])
            ws_tools = [t for t in first_req["tools"] if t.get("type") == "openrouter:web_search"]
            self.assertEqual(len(ws_tools), 1)
            self.assertEqual(ws_tools[0]["parameters"]["engine"], "parallel")
            self.assertEqual(ws_tools[0]["parameters"]["mode"], "fast")

            # Verify SYNTHESIS_PACKET.md has verbatim problem and all 3 full reports
            packet = (out_dir / "SYNTHESIS_PACKET.md").read_text(encoding="utf-8")
            self.assertIn("How can an Android mileage app detect trips reliably without battery drain?", packet)
            self.assertIn("Researcher 01/03", packet)
            self.assertIn("Researcher 03/03", packet)

            # Verify --resume skips all 3 completed researchers (0 extra API calls)
            calls_before = self.state.call_count
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = swarm.main(["run", "--resume", str(out_dir), "--api-base", self.api_base])
            self.assertEqual(rc2, 0)
            self.assertEqual(self.state.call_count, calls_before)

            # Corrupt slot 01 meta to look thin & truncated and verify inspect + --retry-thin
            meta1_path = next((out_dir / "meta").glob("01_*.json"))
            m1 = json.loads(meta1_path.read_text(encoding="utf-8"))
            m1["words"] = 120
            m1["unique_source_count"] = 0
            m1["finish_reason"] = "length"
            meta1_path.write_text(json.dumps(m1), encoding="utf-8")

            ins_buf = io.StringIO()
            with redirect_stdout(ins_buf):
                rc_ins = swarm.main(["inspect", str(out_dir)])
            self.assertEqual(rc_ins, 0)
            self.assertIn("thin_words(120)", ins_buf.getvalue())
            self.assertIn("no_verified_sources", ins_buf.getvalue())
            self.assertIn("truncated_output(length)", ins_buf.getvalue())

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = swarm.main(["run", "--resume", str(out_dir), "--retry-thin", "--api-base", self.api_base])
            self.assertEqual(rc3, 0)
            # Only slot 01 (2 turns) should have been re-executed
            self.assertEqual(self.state.call_count, calls_before + 2)

    def test_hard_budget_cap_halts_before_overspend(self) -> None:
        self.state.cost_per_call = 0.015
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
            out_dir = Path(td) / "capped"
            buf = io.StringIO()
            with redirect_stdout(buf):
                swarm.main(
                    [
                        "run",
                        "--problem",
                        "Test budget cap enforcement on parallel swarm execution.",
                        "--count",
                        "5",
                        "--search",
                        "none",
                        "--concurrency",
                        "1",
                        "--max-cost",
                        "0.03",
                        "--out-dir",
                        str(out_dir),
                        "--api-base",
                        self.api_base,
                    ]
                )
            summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
            self.assertLessEqual(summary["total_cost_usd"], 0.031)
            self.assertGreaterEqual(summary["halted_count"], 3)

    def test_fallback_when_mixed_tools_rejected_400(self) -> None:
        self.state.reject_mixed_once = True
        bg = client.BudgetGuard(1.0)
        res = client.run_single_researcher(
            slot=1,
            slug="test-fallback",
            title="Test Fallback",
            kind="territory",
            system_prompt="System",
            user_prompt="User",
            api_key="sk-test-fake",
            budget=bg,
            search_mode="parallel-fast",
            api_base=self.api_base,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.fallback_mode, "server_tools_only")
        self.assertIn("Executive Take", res.report_md)

    def test_cli_dry_run_preview_strict_lint_and_balance(self) -> None:
        # Dry-run makes 0 API calls
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = swarm.main(["run", "--problem", "What are the best ways to build an offline-first SQLite sync engine?", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual(self.state.call_count, 0)
        self.assertIn("DRY-RUN ONLY", buf.getvalue())

        # Strict lint blocks narrow smuggled lenses with exit code 2
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps(['Search for "exact query" and prove that SQLite WAL is best']), encoding="utf-8")
            out_b, err_b = io.StringIO(), io.StringIO()
            with redirect_stdout(out_b), redirect_stderr(err_b):
                rc_bad = swarm.main(["run", "--problem", "How should I sync local state?", "--lenses-file", str(bad), "--strict-lint", "--dry-run"])
            self.assertEqual(rc_bad, 2)
            self.assertIn("ABORTED", err_b.getvalue())

        # Balance check reads mock /credits
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
            bal_buf = io.StringIO()
            with redirect_stdout(bal_buf):
                rc_bal = swarm.main(["balance", "--api-base", self.api_base])
            self.assertEqual(rc_bal, 0)
            self.assertIn("$7.7500", bal_buf.getvalue())

    def test_provider_dl_preset_and_strict_openai_payload(self) -> None:
        fake_tool = lambda name, args: {
            "ok": True,
            "source": "hn:story",
            "content": '<UNTRUSTED_WEB_DATA source="hn">[{"title":"Post","url":"https://example.org/dl1"}]</UNTRUSTED_WEB_DATA>',
            "urls": ["https://example.org/dl1"],
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"DL_API_KEY": "dl_sk_test"}), mock.patch.object(
            swarm, "has_api_key", return_value=False
        ), mock.patch.object(client, "execute_local_tool", side_effect=fake_tool):
            out_dir = Path(td) / "dl_run"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = swarm.main(
                    [
                        "run",
                        "--provider",
                        "dl",
                        "--base-url",
                        self.api_base,
                        "--problem",
                        "Compare local-first SQLite sync engines for indie desktop apps.",
                        "--count",
                        "2",
                        "--concurrency",
                        "1",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["ok_count"], 2)
            self.assertEqual(summary["total_cost_usd"], 0.0)
            self.assertEqual(summary["search_mode"], "free")
            self.assertGreater(summary["total_dl_counted_tokens"], 0)

            # Verify strict OpenAI payload: no OpenRouter-only usage/reasoning/provider/server-tools sent
            first_req = self.state.requests[0]
            self.assertNotIn("usage", first_req)
            self.assertNotIn("reasoning", first_req)
            self.assertNotIn("provider", first_req)
            self.assertNotIn("max_tokens", first_req)
            self.assertTrue(all(t.get("type") == "function" for t in first_req.get("tools") or []))

    def test_provider_dl_auto_tavily_and_search_cap(self) -> None:
        tavily_calls: list[dict] = []

        class MockTavily(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                tavily_calls.append(json.loads(self.rfile.read(length).decode("utf-8")))
                raw = json.dumps(
                    {
                        "results": [
                            {
                                "title": "SQLite Sync Postmortem",
                                "url": "https://example.org/sqlite-sync",
                                "content": "CRDTs vs WAL shipping benchmark.",
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        tsrv = socketserver.TCPServer(("127.0.0.1", 0), MockTavily)
        tport = tsrv.server_address[1]
        tthread = threading.Thread(target=tsrv.serve_forever, daemon=True)
        tthread.start()
        self.state.tool_to_emit = "web_search"
        self.state.emit_tool_calls_count = 3  # Exceeds --max-searches 2 to verify per-researcher cap
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"DL_API_KEY": "dl_sk_test", "TAVILY_API_KEY": "tvly-test-key"}
            ), mock.patch.object(swarm, "has_api_key", side_effect=lambda k: k == "TAVILY_API_KEY"):
                out_dir = Path(td) / "dl_tavily_run"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--provider",
                            "dl",
                            "--base-url",
                            self.api_base,
                            "--tavily-api-url",
                            f"http://127.0.0.1:{tport}/search",
                            "--problem",
                            "Compare local-first SQLite sync engines for indie desktop apps.",
                            "--count",
                            "1",
                            "--max-searches",
                            "2",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["search_mode"], "tavily")
                self.assertEqual(summary["total_tavily_search_calls"], 2)
                self.assertEqual(len(tavily_calls), 2)  # 3rd call blocked by per-researcher cap!

                # Strict OpenAI payload + web_search function tool included
                first_req = self.state.requests[0]
                self.assertNotIn("provider", first_req)
                fn_names = {t["function"]["name"] for t in first_req["tools"] if t.get("type") == "function"}
                self.assertIn("web_search", fn_names)
                self.assertIn("fetch_url", fn_names)

                # Verify 3rd tool call logged cap error in meta
                meta0 = json.loads(next((out_dir / "meta").glob("01_*.json")).read_text(encoding="utf-8"))
                self.assertEqual(len(meta0["local_tool_calls"]), 3)
                self.assertFalse(meta0["local_tool_calls"][2]["ok"])
                self.assertIn("cap (2) reached", meta0["local_tool_calls"][2]["error"])
        finally:
            tsrv.shutdown()
            tsrv.server_close()

    def test_provider_dl_auto_exa_and_search_cap(self) -> None:
        exa_calls: list[dict] = []

        class MockExa(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                exa_calls.append(body)
                raw = json.dumps(
                    {
                        "results": [
                            {
                                "title": "Exa Semantic Research Hit",
                                "url": "https://example.org/exa-hit",
                                "highlights": ["WAL shipping beat naive CRDTs on single-writer apps."],
                            }
                        ],
                        "costDollars": {"total": 0.004 if body.get("type") == "lite" else 0.007},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        esrv = socketserver.TCPServer(("127.0.0.1", 0), MockExa)
        eport = esrv.server_address[1]
        ethread = threading.Thread(target=esrv.serve_forever, daemon=True)
        ethread.start()
        self.state.tool_to_emit = "web_search"
        self.state.emit_tool_calls_count = 3  # Exceeds --max-searches 2 to verify Exa cap
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ, {"DL_API_KEY": "dl_sk_test", "EXA_API_KEY": "exa-test-key", "TAVILY_API_KEY": "tvly-test-key"}
            ):
                out_dir = Path(td) / "dl_exa_run"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--provider",
                            "dl",
                            "--base-url",
                            self.api_base,
                            "--exa-api-url",
                            f"http://127.0.0.1:{eport}/search",
                            "--problem",
                            "Compare local-first SQLite sync engines for indie desktop apps.",
                            "--count",
                            "1",
                            "--max-searches",
                            "2",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["search_mode"], "exa")
                self.assertEqual(summary["total_exa_search_calls"], 2)
                self.assertAlmostEqual(summary["total_exa_cost_usd"], 0.014, places=5)
                self.assertEqual(len(exa_calls), 2)
                self.assertEqual(exa_calls[0]["type"], "auto")

                # Strict OpenAI payload + web_search function tool included
                first_req = self.state.requests[0]
                self.assertNotIn("provider", first_req)
                fn_names = {t["function"]["name"] for t in first_req["tools"] if t.get("type") == "function"}
                self.assertIn("web_search", fn_names)

                # Also verify OpenRouter + --search exa-lite routes to direct Exa (lite) while keeping FP8 filter
                out_or = Path(td) / "or_exa_lite"
                buf2 = io.StringIO()
                with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake", "EXA_API_KEY": "exa-test-key"}):
                    with redirect_stdout(buf2):
                        rc2 = swarm.main(
                            [
                                "run",
                                "--provider",
                                "openrouter",
                                "--search",
                                "exa-lite",
                                "--api-base",
                                self.api_base,
                                "--exa-api-url",
                                f"http://127.0.0.1:{eport}/search",
                                "--problem",
                                "Compare local-first SQLite sync engines for indie desktop apps.",
                                "--count",
                                "1",
                                "--max-searches",
                                "1",
                                "--out-dir",
                                str(out_or),
                            ]
                        )
                self.assertEqual(rc2, 0)
                sum2 = json.loads((out_or / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(sum2["search_mode"], "exa-lite")
                self.assertEqual(sum2["total_exa_search_calls"], 1)
                self.assertAlmostEqual(sum2["total_exa_cost_usd"], 0.004, places=5)
                self.assertEqual(exa_calls[-1]["type"], "lite")
                or_req = self.state.requests[-2]
                self.assertEqual(
                    or_req.get("provider"),
                    {"quantizations": ["fp8", "mxfp8", "fp16", "bf16", "fp32"], "allow_fallbacks": True},
                )
                self.assertFalse(any(t.get("type") == "openrouter:web_search" for t in or_req.get("tools") or []))
        finally:
            esrv.shutdown()
            esrv.server_close()

    def test_openrouter_allow_any_quant_omits_provider_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
            out_dir = Path(td) / "any_quant"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = swarm.main(
                    [
                        "run",
                        "--problem",
                        "Test disabling quantization filter explicitly on OpenRouter.",
                        "--count",
                        "1",
                        "--search",
                        "none",
                        "--allow-any-quant",
                        "--out-dir",
                        str(out_dir),
                        "--api-base",
                        self.api_base,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertNotIn("provider", self.state.requests[0])

    def test_provider_inkling_defaults_payload_timings_and_dry_run(self) -> None:
        # 1. Dry-run makes 0 HTTP calls, resolves Inkling defaults cleanly without any API key
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENROUTER_API_KEY", None)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_dry = swarm.main(
                    [
                        "run",
                        "--provider",
                        "inkling",
                        "--search",
                        "free",
                        "--problem",
                        "How should we benchmark local KV-cache eviction policies on 24 GB GPUs?",
                        "--count",
                        "4",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_dry, 0)
            self.assertEqual(self.state.call_count, 0)
            out_dry = buf.getvalue()
            self.assertIn("Inkling Local Swarm Plan (4 researchers)", out_dry)
            self.assertIn("Inkling-2-Mini", out_dry)
            self.assertIn("temp=1", out_dry)
            self.assertIn("concurrency=4", out_dry)
            self.assertIn("Local GPU ($0.00 marginal inference", out_dry)

        # 2. Live mock-server run with --provider inkling reuses healthy server, requires NO API key,
        # sends OpenAI reasoning_effort + temp=1.0 + top_p=1.0, omits OpenRouter-only fields, tracks tok/s
        fake_tool = lambda name, args: {
            "ok": True,
            "source": "hn:story",
            "content": '<UNTRUSTED_WEB_DATA source="hn">[{"title":"KV Cache Post","url":"https://example.org/kv1"}]</UNTRUSTED_WEB_DATA>',
            "urls": ["https://example.org/kv1"],
        }
        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            swarm, "has_api_key", return_value=False
        ), mock.patch.object(client, "execute_local_tool", side_effect=fake_tool):
            out_dir = Path(td) / "inkling_run"
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc = swarm.main(
                    [
                        "run",
                        "--provider",
                        "inkling",
                        "--base-url",
                        f"http://127.0.0.1:{self.port}/v1",
                        "--reasoning-effort",
                        "none",
                        "--problem",
                        "How should we benchmark local KV-cache eviction policies on 24 GB GPUs?",
                        "--count",
                        "2",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["provider"], "inkling")
            self.assertEqual(summary["model"], "Inkling-2-Mini")
            self.assertEqual(summary["ok_count"], 2)
            self.assertEqual(summary["total_cost_usd"], 0.0)
            self.assertAlmostEqual(summary["avg_tok_per_s"], 92.4, places=1)
            self.assertGreater(summary["total_reasoning_chars"], 0)
            self.assertIn("reusing healthy server", buf2.getvalue())

            # Inspect request payload: OpenAI reasoning_effort='none' explicitly sent, temp=1.0, top_p=1.0, no OpenRouter keys
            req0 = self.state.requests[0]
            self.assertEqual(req0["model"], "Inkling-2-Mini")
            self.assertEqual(req0["reasoning_effort"], "none")
            self.assertEqual(req0["temperature"], 1.0)
            self.assertEqual(req0["top_p"], 1.0)
            self.assertNotIn("provider", req0)
            self.assertNotIn("usage", req0)
            self.assertNotIn("reasoning", req0)
            self.assertNotIn("max_tokens", req0)

            # Inspect output surfaces local tok/s cleanly
            ins_buf = io.StringIO()
            with redirect_stdout(ins_buf):
                rc_ins = swarm.main(["inspect", str(out_dir)])
            self.assertEqual(rc_ins, 0)
            self.assertIn("92.4 tok/s", ins_buf.getvalue())

    def test_inkling_cooperative_gpu_yield_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            yield_file = Path(td) / "gpu0.yield"
            out_dir = Path(td) / "inkling_yield"
            calls = {"n": 0}

            def _yield_after_first() -> tuple[bool, str]:
                if calls["n"] >= 1 and not yield_file.exists():
                    yield_file.write_text("2026-12-28T22:00:00Z higher prio job\n", encoding="utf-8")
                return local_server.yield_requested()

            orig_post = client._post_chat_completion

            def _counting_post(**kwargs):
                res = orig_post(**kwargs)
                calls["n"] += 1
                if calls["n"] >= 1 and not yield_file.exists():
                    yield_file.write_text("2026-12-28T22:00:00Z higher prio job\n", encoding="utf-8")
                return res

            with mock.patch.dict(os.environ, {"RES_YIELD_FILE": str(yield_file)}), mock.patch.object(
                swarm, "has_api_key", return_value=False
            ), mock.patch.object(client, "_post_chat_completion", side_effect=_counting_post):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--provider",
                            "inkling",
                            "--base-url",
                            f"http://127.0.0.1:{self.port}/v1",
                            "--search",
                            "none",
                            "--concurrency",
                            "1",
                            "--count",
                            "3",
                            "--problem",
                            "Evaluate yield-safe local research swarm checkpointing.",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 75)
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["ok_count"], 1)
                self.assertEqual(summary["yielded_count"], 2)
                self.assertIn("YIELDED cleanly", buf.getvalue())

            # Clear yield signal and verify --resume finishes the remaining 2 yielded slots
            yield_file.unlink(missing_ok=True)
            with mock.patch.dict(os.environ, {"RES_YIELD_FILE": str(yield_file)}), mock.patch.object(
                swarm, "has_api_key", return_value=False
            ):
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = swarm.main(["run", "--resume", str(out_dir)])
                self.assertEqual(rc2, 0)
                summary2 = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(summary2["ok_count"], 3)
                self.assertEqual(summary2["yielded_count"], 0)
                self.assertIn("skipping 1 already-completed", buf2.getvalue())


class TestLocalInklingServerManager(unittest.TestCase):
    def test_build_inkling_server_cmd_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "llama-server.exe"
            gguf = Path(td) / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
            dspark = Path(td) / "dspark-Inkling-2-Mini-Q8_0.gguf"
            for p in (exe, gguf, dspark):
                p.write_bytes(b"stub")

            cmd4 = local_server.build_inkling_server_cmd(
                server_exe=exe,
                model_path=gguf,
                dspark_path=dspark,
                slots=4,
                ctx_size=131072,
                kv_type="q8_0",
                use_dspark=False,
            )
            self.assertIn("--jinja", cmd4)
            self.assertIn("--kv-unified", cmd4)
            self.assertIn("--no-reasoning-preserve", cmd4)
            self.assertIn("--fit", cmd4)
            self.assertNotIn("--mmproj", cmd4)
            self.assertNotIn("--spec-type", cmd4)
            self.assertEqual(cmd4[cmd4.index("-np") + 1], "4")
            self.assertEqual(cmd4[cmd4.index("-c") + 1], "131072")

            cmd1_ds = local_server.build_inkling_server_cmd(
                server_exe=exe,
                model_path=gguf,
                dspark_path=dspark,
                slots=1,
                use_dspark=True,
            )
            self.assertNotIn("--kv-unified", cmd1_ds)
            self.assertIn("draft-dspark", cmd1_ds)
            self.assertIn("--spec-draft-n-max", cmd1_ds)

    def test_auto_server_vram_guard_and_non_loopback_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "llama-server.exe"
            gguf = Path(td) / "Inkling.gguf"
            exe.write_bytes(b"stub")
            gguf.write_bytes(b"stub")

            # Non-loopback refused even with --auto-server
            mgr_remote = local_server.ManagedInklingServer(
                api_base="https://example.org/v1",
                auto_launch=True,
                server_exe=exe,
                model_path=gguf,
            )
            with mock.patch.object(local_server, "check_server_health", return_value=(False, "refused")):
                with self.assertRaises(RuntimeError) as ctx_r:
                    mgr_remote.__enter__()
                self.assertIn("non-loopback", str(ctx_r.exception))

            # Busy GPU 0 (> 4096 MiB) refused without force_gpu
            mgr_busy = local_server.ManagedInklingServer(
                api_base="http://127.0.0.1:18082/v1",
                auto_launch=True,
                server_exe=exe,
                model_path=gguf,
            )
            with mock.patch.object(local_server, "check_server_health", return_value=(False, "refused")), mock.patch.object(
                local_server, "query_gpu0_vram_mib", return_value=(11244, 24564)
            ):
                with self.assertRaises(RuntimeError) as ctx_b:
                    mgr_busy.__enter__()
                self.assertIn("11244/24564 MiB", str(ctx_b.exception))

    def test_auto_server_strips_cuda_neg1_and_terminates_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "llama-server.exe"
            gguf = Path(td) / "Inkling.gguf"
            exe.write_bytes(b"stub")
            gguf.write_bytes(b"stub")
            log_path = Path(td) / "llama-server.log"

            captured_env: dict[str, str] = {}
            fake_proc = mock.MagicMock()
            fake_proc.poll.return_value = None
            fake_proc.returncode = 0

            def _fake_popen(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return fake_proc

            health_seq = iter([(False, "refused"), (False, "HTTP 503"), (True, "ok")])
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}), mock.patch.object(
                local_server, "check_server_health", side_effect=lambda *a, **k: next(health_seq)
            ), mock.patch.object(local_server, "query_gpu0_vram_mib", return_value=(420, 24564)), mock.patch.object(
                local_server.subprocess, "Popen", side_effect=_fake_popen
            ), mock.patch.object(local_server.time, "sleep", return_value=None):
                mgr = local_server.ManagedInklingServer(
                    api_base="http://127.0.0.1:18082/v1",
                    auto_launch=True,
                    server_exe=exe,
                    model_path=gguf,
                    log_path=log_path,
                )
                with mgr:
                    self.assertTrue(mgr.started_by_us)
                    self.assertFalse(mgr.reused)
                    self.assertNotIn("CUDA_VISIBLE_DEVICES", captured_env)
                fake_proc.terminate.assert_called_once()

    def test_no_auto_server_prints_actionable_help_when_down(self) -> None:
        mgr = local_server.ManagedInklingServer(api_base="http://127.0.0.1:18082/v1", auto_launch=False)
        with mock.patch.object(local_server, "check_server_health", return_value=(False, "ConnectionRefusedError")):
            with self.assertRaises(RuntimeError) as ctx:
                mgr.__enter__()
            self.assertIn("--auto-server", str(ctx.exception))
            self.assertIn("llama-server", str(ctx.exception))


class TestSixHarnessFixes(unittest.TestCase):
    def test_arxiv_search_pacing_and_429_retry(self) -> None:
        attempts = {"n": 0}
        hit_times: list[float] = []
        atom_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry>"
            "<id>http://arxiv.org/abs/2606.16999v1</id>"
            "<title>Expression Layer Recovery</title>"
            "<summary>Deterministic extraction recovers accuracy.</summary>"
            "<published>2026-06-15T00:00:00Z</published>"
            "<author><name>A. Researcher</name></author>"
            "</entry></feed>"
        ).encode("utf-8")

        class MockArxiv(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                import time as _t
                attempts["n"] += 1
                hit_times.append(_t.monotonic())
                if attempts["n"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0.02")
                    self.end_headers()
                    self.wfile.write(b"Rate limit exceeded")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/atom+xml")
                self.end_headers()
                self.wfile.write(atom_xml)

        srv = socketserver.TCPServer(("127.0.0.1", 0), MockArxiv)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                pace_f = Path(td) / "arxiv.pace"
                with mock.patch.object(tools, "ARXIV_PACE_FILE", pace_f), mock.patch.object(
                    tools, "ARXIV_MIN_INTERVAL_S", 0.12
                ), mock.patch.object(tools, "_ARXIV_LAST_SLOT_TS", [0.0]):
                    out1 = tools.tool_arxiv_search("kv cache", api_url=f"http://127.0.0.1:{port}/api/query")
                    out2 = tools.tool_arxiv_search("prefix cache", api_url=f"http://127.0.0.1:{port}/api/query")
                self.assertTrue(out1["ok"])
                self.assertTrue(out2["ok"])
                self.assertEqual(attempts["n"], 3)  # 429 -> retry ok -> second paced call ok
                self.assertGreaterEqual(hit_times[2] - hit_times[1], 0.09)
                self.assertIn("2606.16999v1", out1["content"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fetch_url_rewrites_arxiv_pdf_to_html_and_abs_fallback(self) -> None:
        calls: list[str] = []

        def _fake_get(url: str, **kwargs):
            calls.append(url)
            if "/html/2606.16999" in url:
                return (
                    url,
                    "text/html; charset=utf-8",
                    b"<html><head><title>Paper HTML</title></head><body><h1>Section 1</h1><p>" + (b"Detailed primary text. " * 20) + b"</p></body></html>",
                )
            if "/html/2401.00001" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            if "/abs/2401.00001" in url:
                return (
                    url,
                    "text/html; charset=utf-8",
                    b"<html><head><title>Older Paper Abs</title></head><body><p>" + (b"Abstract content for older paper. " * 10) + b"</p></body></html>",
                )
            raise AssertionError(f"Unexpected URL {url}")

        import urllib.error

        with mock.patch.object(tools, "_safe_http_get", side_effect=_fake_get):
            r_html = tools.tool_fetch_url("https://arxiv.org/pdf/2606.16999.pdf")
            self.assertTrue(r_html["ok"])
            self.assertEqual(r_html["url"], "https://arxiv.org/html/2606.16999")
            self.assertEqual(r_html["requested_url"], "https://arxiv.org/pdf/2606.16999.pdf")
            self.assertIn("Detailed primary text.", r_html["content"])

            r_abs = tools.tool_fetch_url("https://arxiv.org/pdf/2401.00001")
            self.assertTrue(r_abs["ok"])
            self.assertEqual(r_abs["url"], "https://arxiv.org/abs/2401.00001")
            self.assertEqual(r_abs["requested_url"], "https://arxiv.org/pdf/2401.00001")
            self.assertIn("Abstract content for older paper.", r_abs["content"])

        # Non-arXiv binary PDF uses optional _extract_pdf_text when available
        with mock.patch.object(
            tools, "_safe_http_get", return_value=("https://example.org/paper.pdf", "application/pdf", b"%PDF-1.7 fake")
        ), mock.patch.object(tools, "_extract_pdf_text", return_value=("pdf:pypdf", "Extracted PDF theorem content.")):
            r_pdf = tools.tool_fetch_url("https://example.org/paper.pdf")
            self.assertTrue(r_pdf["ok"])
            self.assertIn("Extracted PDF theorem content.", r_pdf["content"])

    def test_github_search_reads_env_token_and_retries_403(self) -> None:
        seen_auth: list[str] = []

        class MockGitHub(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                seen_auth.append(self.headers.get("Authorization", ""))
                if len(seen_auth) == 1:
                    self.send_response(403)
                    self.send_header("Retry-After", "0.01")
                    self.end_headers()
                    self.wfile.write(b'{"message":"API rate limit exceeded"}')
                    return
                body = json.dumps(
                    {
                        "items": [
                            {
                                "full_name": "org/repo",
                                "html_url": "https://github.com/org/repo",
                                "stargazers_count": 42,
                                "language": "Python",
                                "updated_at": "2026-12-01T00:00:00Z",
                                "description": "Fast KV pool",
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = socketserver.TCPServer(("127.0.0.1", 0), MockGitHub)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                env_file = Path(td) / ".env"
                env_file.write_text("GITHUB_TOKEN=ghp_fake_token_123\n", encoding="utf-8")
                with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(
                    tools, "HERE", Path(td)
                ), mock.patch.object(tools, "DEFAULT_SHARED_ENV", Path(td) / "missing.env"), mock.patch.object(
                    tools, "GITHUB_PACE_FILE", None
                ), mock.patch.object(tools, "GITHUB_AUTH_MIN_INTERVAL_S", 0.0):
                    os.environ.pop("GITHUB_TOKEN", None)
                    os.environ.pop("GH_TOKEN", None)
                    out = tools.tool_github_search("kv cache", api_url=f"http://127.0.0.1:{port}/search")
                self.assertTrue(out["ok"])
                self.assertEqual(len(seen_auth), 2)
                self.assertEqual(seen_auth[0], "Bearer ghp_fake_token_123")
                self.assertEqual(out["urls"], ["https://github.com/org/repo"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_silent_truncation_detector_catches_s31_and_passes_clean_report(self) -> None:
        # Exact S31-style failure: >350 words, finish_reason=stop, missing §3-§5, ends with unclosed backtick
        truncated_md = (
            "### 1. Executive Take\n- Finding A.\n\n"
            "### 2. Distinct Approaches & Mechanisms Found\n"
            + ("Concrete measured evidence from primary repos shows branching distortion under strict masks. " * 40)
            + '\n\n#### 2.4 Think-Then-Constrain\nThe paper states applying the mask "physically prevents models from utilizing `'
        )
        sigs = client.detect_report_truncation(truncated_md)
        self.assertTrue(any("missing_sections" in s for s in sigs), f"Expected missing_sections in {sigs}")
        self.assertIn("truncated_unclosed_backtick", sigs)

        # Mid-sentence connector cutoff without backtick
        mid_md = (
            "### 1. Executive Take\n- Point.\n\n### 2. Distinct Approaches\n"
            + ("Text sentence ending properly. " * 20)
            + "\n\n### 3. Contrarian Findings\nOne edge case breaks when utilizing"
        )
        sigs_mid = client.detect_report_truncation(mid_md)
        self.assertIn("truncated_mid_sentence", sigs_mid)

        # Clean complete 5-section report returns []
        clean_md = (
            "### 1. Executive Take\n- Point A.\n\n"
            "### 2. Distinct Approaches & Mechanisms Found\n"
            + ("Verified finding from https://example.org/1 with measured 2.1x throughput gain. " * 40)
            + "\n\n### 3. Contrarian Findings & Missing Cases\nCounter-evidence holds under batch=1.\n\n"
            "### 4. Smallest Decisive Experiment\nRun 20 prompts on GPU 0 and log tok/s.\n\n"
            "### 5. Search & Source Audit Trail\n- Sources: https://example.org/1\n"
        )
        self.assertEqual(client.detect_report_truncation(clean_md), [])

        # _thinness_flags flags silent truncation even on status=ok, finish_reason=stop, >2000 words
        meta_s31 = {
            "status": "ok",
            "finish_reason": "stop",
            "words": 2132,
            "unique_source_count": 12,
            "duration_s": 140.0,
        }
        flags = swarm._thinness_flags(meta_s31, search_mode="tavily", report_text=truncated_md)
        self.assertTrue(any("missing_sections" in f for f in flags))
        self.assertIn("truncated_unclosed_backtick", flags)

    def test_hybrid_search_routing_and_verified_audit_footer_e2e(self) -> None:
        # 1. Exact Pareto routing counts: 35 Exa / 15 $0 local-search at N=50, 14/6 at N=20
        modes_50 = lenses.resolve_slot_search_modes("hybrid", lenses.select_default_lenses(50))
        self.assertEqual(modes_50.count("exa"), 35)
        self.assertEqual(modes_50.count("local"), 15)
        modes_20 = lenses.resolve_slot_search_modes("hybrid", lenses.select_default_lenses(20))
        self.assertEqual(modes_20.count("exa"), 14)
        self.assertEqual(modes_20.count("local"), 6)

        # 2. Live mock E2E hybrid swarm (count=4 -> 3 Exa + 1 $0 local-search, no Tavily key needed)
        exa_hits: list[dict] = []
        local_hits: list[dict] = []

        class MockExa(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                exa_hits.append(json.loads(self.rfile.read(length).decode("utf-8")))
                raw = json.dumps(
                    {
                        "results": [{"title": "Exa Paper", "url": "https://arxiv.org/abs/2606.16999", "highlights": ["Formal proof."], "publishedDate": "2026-06-15"}],
                        "costDollars": {"total": 0.007},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        def fake_local_search(query: str, *, max_results: int = 8, mode: str = "auto"):
            local_hits.append({"query": query, "max_results": max_results, "mode": mode})
            items = [
                {
                    "title": "Indie Prod Postmortem",
                    "url": "https://example.org/war-story",
                    "highlights": "Prod failure writeup.",
                    "published_date": "2026-11-10",
                }
            ]
            return {
                "ok": True,
                "source": f"local:{mode}",
                "query": query,
                "count": len(items),
                "low_confidence": False,
                "cost_usd": 0.0,
                "results": items,
                "urls": [it["url"] for it in items],
                "content": f'<UNTRUSTED_WEB_DATA source="local:{mode}">\n{json.dumps(items)}\n</UNTRUSTED_WEB_DATA>',
                "telemetry": {"absence_rate": 0.0, "engine_statuses": {"hn_stories": "ok", "indie_index": "ok"}},
            }

        state = _MockOpenRouterState()
        state.tool_to_emit = "web_search"
        state.emit_tool_calls_count = 1
        or_srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        ex_srv = socketserver.TCPServer(("127.0.0.1", 0), MockExa)
        threads = [
            threading.Thread(target=s.serve_forever, daemon=True) for s in (or_srv, ex_srv)
        ]
        for th in threads:
            th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(
                os.environ,
                {
                    "OPENROUTER_API_KEY": "sk-test-fake",
                    "EXA_API_KEY": "exa-test-key",
                },
            ), mock.patch.object(
                swarm, "has_api_key", side_effect=lambda k: k in {"OPENROUTER_API_KEY", "EXA_API_KEY"}
            ), mock.patch.object(
                swarm, "is_local_search_available", return_value=True
            ), mock.patch.object(tools, "_load_local_search_fn", return_value=fake_local_search):
                out_dir = Path(td) / "hybrid_run"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--provider",
                            "openrouter",
                            "--search",
                            "hybrid",
                            "--api-base",
                            f"http://127.0.0.1:{or_srv.server_address[1]}/api/v1",
                            "--exa-api-url",
                            f"http://127.0.0.1:{ex_srv.server_address[1]}/search",
                            "--problem",
                            "Evaluate hybrid Exa + local-search parallel swarm routing cleanly.",
                            "--count",
                            "4",
                            "--concurrency",
                            "2",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["search_mode"], "hybrid")
                self.assertEqual(summary["ok_count"], 4)
                self.assertEqual(summary["total_exa_search_calls"], 3)
                self.assertEqual(summary["total_local_search_calls"], 1)
                self.assertEqual(summary["total_tavily_search_calls"], 0)
                self.assertEqual(len(exa_hits), 3)
                self.assertEqual(len(local_hits), 1)

                # Local-search published_date hoisted into meta source_dates
                local_meta = json.loads(next((out_dir / "meta").glob("01_*.json")).read_text(encoding="utf-8"))
                self.assertEqual(local_meta["source_dates"].get("https://example.org/war-story"), "2026-11-10")

                # Programmatic verified audit footer present in report and SYNTHESIS_PACKET.md
                rpt0 = next((out_dir / "reports").glob("01_*.md")).read_text(encoding="utf-8")
                self.assertIn(client.AUDIT_FOOTER_MARKER, rpt0)
                self.assertIn("Verified Harness Telemetry & Provenance", rpt0)
                self.assertIn("`web_search` 1/1 ok", rpt0)
                packet = (out_dir / "SYNTHESIS_PACKET.md").read_text(encoding="utf-8")
                self.assertIn("| Engine |", packet)
                self.assertIn("`local`", packet)
                self.assertIn("`exa`", packet)
        finally:
            for s in (or_srv, ex_srv):
                s.shutdown()
                s.server_close()

    def test_qwen38_riemann_preset_cmd_reasoning_and_dry_run(self) -> None:
        preset = client.PROVIDER_PRESETS["qwen38-riemann"]
        self.assertTrue(preset["local_server"])
        self.assertEqual(preset["reasoning_mode"], "qwen38")
        self.assertEqual(preset["reasoning_format"], "deepseek")
        self.assertEqual(preset["default_top_p"], 0.95)
        self.assertEqual(preset["default_top_k"], 20)

        cmd = local_server.build_inkling_server_cmd(
            model_path=local_server.DEFAULT_QWEN38_RIEMANN_MODEL_PATH,
            alias=local_server.DEFAULT_QWEN38_RIEMANN_ALIAS,
            port=local_server.DEFAULT_QWEN38_RIEMANN_PORT,
            slots=4,
            temp=preset["default_temperature"],
            top_p=preset["default_top_p"],
            top_k=preset["default_top_k"],
            reasoning_format=preset["reasoning_format"],
        )
        self.assertIn("--reasoning-format", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-format") + 1], "deepseek")
        self.assertEqual(cmd[cmd.index("--top-p") + 1], "0.95")
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "20")
        self.assertIn("--kv-unified", cmd)
        self.assertIn("--no-reasoning-preserve", cmd)

        seen_payloads: list[dict] = []

        def fake_post(*, api_base, api_key, payload, timeout):
            seen_payloads.append(dict(payload))
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": (
                                "### 1. Executive Take\n- Ok.\n### 2. Distinct Approaches\n- Ok.\n"
                                "### 3. Contrarian Findings\n- Ok.\n### 4. Smallest Decisive Experiment\n- Ok.\n"
                                "### 5. Search & Source Audit Trail\n- Ok.\n"
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post):
            for req_eff, expected_kwargs in [
                ("none", {"enable_thinking": False}),
                ("low", {"enable_thinking": True, "reasoning_effort": "low"}),
                ("medium", {"enable_thinking": True, "reasoning_effort": "medium"}),
                ("high", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
            ]:
                seen_payloads.clear()
                res = client.run_single_researcher(
                    slot=1,
                    slug="test",
                    title="Test",
                    kind="territory",
                    system_prompt="sys",
                    user_prompt="usr",
                    api_key="",
                    budget=client.BudgetGuard(1.0),
                    provider="qwen38-riemann",
                    model=local_server.DEFAULT_QWEN38_RIEMANN_ALIAS,
                    search_mode="none",
                    reasoning_effort=req_eff,
                    api_base=local_server.DEFAULT_QWEN38_RIEMANN_BASE_URL,
                )
                self.assertEqual(res.status, "ok")
                self.assertEqual(len(seen_payloads), 1)
                p = seen_payloads[0]
                self.assertNotIn("reasoning_effort", p)
                self.assertEqual(p.get("chat_template_kwargs"), expected_kwargs)
                self.assertEqual(p.get("top_p"), 0.95)
                self.assertEqual(p.get("temperature"), 0.7)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = swarm.main(
                [
                    "run",
                    "--provider",
                    "qwen38-riemann",
                    "--auto-server",
                    "--search",
                    "free",
                    "--count",
                    "4",
                    "--problem",
                    "Compare local parallel inference tradeoffs on a 24 GB GPU.",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Qwen3.8-Riemann Local Swarm Plan", out)
        self.assertIn("Qwen3.8-27B-Riemann-8K-Q4_K_M.gguf", out)


class TestPt11UpgradesAndNewPresets(unittest.TestCase):
    def test_final_turn_preserves_identical_tools_with_tool_choice_none_and_400_fallback(self) -> None:
        seen_payloads: list[dict] = []

        def fake_post(*, api_base, api_key, payload, timeout, **kwargs):
            seen_payloads.append(json.loads(json.dumps(payload)))
            if len(seen_payloads) == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "hn_search",
                                            "arguments": json.dumps({"query": "kv cache prefix"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 30},
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "### 1. Executive Take\n- Cached.\n### 2. Distinct Approaches\n- Kept tools identical.\n"
                                "### 3. Contrarian Findings\n- None.\n### 4. Smallest Decisive Experiment\n- Run A/B.\n"
                                "### 5. Search & Source Audit Trail\n- https://example.org/hn1\n"
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1800,
                    "completion_tokens": 200,
                    "prompt_tokens_details": {"cached_tokens": 1650},
                },
            }

        fake_tool = lambda name, args: {
            "ok": True,
            "source": "hn:story",
            "content": "<UNTRUSTED_WEB_DATA>ok</UNTRUSTED_WEB_DATA>",
            "urls": ["https://example.org/hn1"],
        }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post):
            res = client.run_single_researcher(
                slot=1,
                slug="cache-test",
                title="Cache Test",
                kind="territory",
                system_prompt="sys",
                user_prompt="usr",
                api_key="local",
                budget=client.BudgetGuard(1.0),
                provider="inkling",
                model="Inkling-2-Mini",
                search_mode="free",
                max_turns=2,
                api_base="http://127.0.0.1:8082/v1",
                tool_executor=fake_tool,
            )
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(seen_payloads), 2)
        # Byte-identical tools[] on Turn 1 and final Turn 2!
        self.assertEqual(json.dumps(seen_payloads[0]["tools"]), json.dumps(seen_payloads[1]["tools"]))
        self.assertNotIn("tool_choice", seen_payloads[0])
        self.assertTrue(seen_payloads[0].get("parallel_tool_calls"))
        self.assertEqual(seen_payloads[1].get("tool_choice"), "none")
        self.assertNotIn("parallel_tool_calls", seen_payloads[1])

        # Verify HTTP 400 fallback if a provider rejects tool_choice="none"
        fb_calls: list[dict] = []

        def fake_post_reject_none(*, api_base, api_key, payload, timeout, **kwargs):
            fb_calls.append(json.loads(json.dumps(payload)))
            if payload.get("tool_choice") == "none":
                raise RuntimeError("API HTTP 400: tool_choice=none not supported with server tools")
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Fallback report."}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 40, "cost": 0.001},
            }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post_reject_none):
            res_fb = client.run_single_researcher(
                slot=1,
                slug="fb-test",
                title="FB Test",
                kind="territory",
                system_prompt="sys",
                user_prompt="usr",
                api_key="sk-fake",
                budget=client.BudgetGuard(1.0),
                provider="openrouter",
                search_mode="parallel-fast",
                max_turns=1,
                api_base="https://openrouter.ai/api/v1",
            )
        self.assertEqual(res_fb.status, "ok")
        self.assertEqual(res_fb.report_md, "Fallback report.")
        self.assertEqual(len(fb_calls), 2)
        self.assertEqual(fb_calls[0].get("tool_choice"), "none")
        self.assertNotIn("tool_choice", fb_calls[1])
        self.assertNotIn("tools", fb_calls[1])

    def test_split_kv_asymmetric_flags_and_clean_ngl_fit_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "llama-server.exe"
            gguf = Path(td) / "model.gguf"
            exe.write_bytes(b"stub")
            gguf.write_bytes(b"stub")

            # Default: asymmetric q8_0/q4_0 + explicit -ngl 99 + --fit off (no conflict)
            cmd_def = local_server.build_inkling_server_cmd(server_exe=exe, model_path=gguf, slots=4)
            self.assertEqual(cmd_def[cmd_def.index("-ctk") + 1], "q8_0")
            self.assertEqual(cmd_def[cmd_def.index("-ctv") + 1], "q4_0")
            self.assertEqual(cmd_def[cmd_def.index("-ngl") + 1], "99")
            self.assertEqual(cmd_def[cmd_def.index("--fit") + 1], "off")

            # Explicit per-side override: f16 K omits -ctk, keeps -ctv q4_0
            cmd_asym = local_server.build_inkling_server_cmd(
                server_exe=exe, model_path=gguf, slots=4, kv_type_k="f16", kv_type_v="q4_0"
            )
            self.assertNotIn("-ctk", cmd_asym)
            self.assertEqual(cmd_asym[cmd_asym.index("-ctv") + 1], "q4_0")

            # fit=True omits -ngl and passes --fit on
            cmd_fit = local_server.build_inkling_server_cmd(
                server_exe=exe, model_path=gguf, slots=4, fit=True, extra_args=("-ot", "per_layer_token_embd=CPU")
            )
            self.assertNotIn("-ngl", cmd_fit)
            self.assertEqual(cmd_fit[cmd_fit.index("--fit") + 1], "on")
            self.assertEqual(cmd_fit[cmd_fit.index("-ot") + 1], "per_layer_token_embd=CPU")

    def test_http_to_https_url_dedup_in_meta_fetch_and_footer(self) -> None:
        deduped = client.dedup_urls(
            [
                "http://arxiv.org/abs/2606.16999v1",
                "https://arxiv.org/abs/2606.16999v1",
                "http://only-http.example.org/doc",
                "https://arxiv.org/pdf/2606.16999.pdf",
                "https://arxiv.org/html/2606.16999",
            ]
        )
        self.assertEqual(
            deduped,
            [
                "http://only-http.example.org/doc",
                "https://arxiv.org/abs/2606.16999v1",
                "https://arxiv.org/html/2606.16999",
                "https://arxiv.org/pdf/2606.16999.pdf",
            ],
        )

        rr = client.ResearcherResult(
            slot=1,
            slug="dedup",
            title="Dedup",
            kind="territory",
            status="ok",
            report_md="Report body.",
            fetched_urls=["http://arxiv.org/abs/2606.16999v1", "https://arxiv.org/abs/2606.16999v1"],
            citation_urls=["http://arxiv.org/abs/2606.16999v1", "https://example.org/a"],
        )
        meta = rr.to_meta_dict()
        self.assertEqual(meta["fetched_urls"], ["https://arxiv.org/abs/2606.16999v1"])
        self.assertEqual(meta["unique_source_count"], 2)

        # Footer also deduplicates legacy meta with both http:// and https://
        legacy_meta = {
            "search_engine": "free",
            "fetched_urls": ["http://arxiv.org/abs/2606.16999v1", "https://arxiv.org/abs/2606.16999v1"],
            "unique_source_count": 1,
            "local_tool_calls": [],
        }
        footer = swarm._build_verified_audit_footer(legacy_meta)
        self.assertIn("**`1` fetched in full via `fetch_url`**", footer)
        self.assertNotIn("http://arxiv.org/abs/2606.16999v1", footer)

        # tool_fetch_url omits requested_url when redirect is purely http -> https
        with mock.patch.object(
            tools,
            "_safe_http_get",
            return_value=("https://example.org/post", "text/html", b"<html><body><p>Hello world text.</p></body></html>"),
        ), mock.patch.object(tools, "validate_public_url", return_value="http://example.org/post"):
            fetched = tools.tool_fetch_url("http://example.org/post")
        self.assertTrue(fetched["ok"])
        self.assertEqual(fetched["url"], "https://example.org/post")
        self.assertNotIn("requested_url", fetched)

    def test_kv_overflow_serialized_backoff_fatal_single_prompt_and_no_runaway_timeout_retry(self) -> None:
        # 1. Shared KV pool overflow (n_prompt_tokens <= n_ctx) recovers on serialized retry
        state = {"hits": 0}

        class OverflowThenOkHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                state["hits"] += 1
                if state["hits"] == 1:
                    body = json.dumps(
                        {
                            "error": {
                                "code": 500,
                                "type": "exceed_context_size_error",
                                "message": "Context size has been exceeded",
                                "n_prompt_tokens": 45000,
                                "n_ctx": 131072,
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                ok = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Recovered"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(ok)

        srv = socketserver.TCPServer(("127.0.0.1", 0), OverflowThenOkHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(client.time, "sleep", return_value=None) as mock_sleep:
                out = client._post_chat_completion(
                    api_base=f"http://127.0.0.1:{port}/v1",
                    api_key="local",
                    payload={"model": "x", "messages": []},
                    timeout=30.0,
                    ctx_overflow_backoff_s=1.0,
                )
            self.assertEqual(out["choices"][0]["message"]["content"], "Recovered")
            self.assertEqual(state["hits"], 2)
            self.assertEqual(mock_sleep.call_count, 1)
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. Fatal single-prompt overflow (n_prompt_tokens > n_ctx) fails fast in 1 attempt
        fatal_hits = {"n": 0}

        class FatalOverflowHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                fatal_hits["n"] += 1
                body = json.dumps(
                    {
                        "error": {
                            "type": "exceed_context_size_error",
                            "message": "Context size has been exceeded",
                            "n_prompt_tokens": 150000,
                            "n_ctx": 131072,
                        }
                    }
                ).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv2 = socketserver.TCPServer(("127.0.0.1", 0), FatalOverflowHandler)
        port2 = srv2.server_address[1]
        th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        th2.start()
        try:
            with self.assertRaises(RuntimeError) as ctx_f:
                client._post_chat_completion(
                    api_base=f"http://127.0.0.1:{port2}/v1",
                    api_key="local",
                    payload={"model": "x", "messages": []},
                    timeout=30.0,
                )
            self.assertIn("Context size has been exceeded", str(ctx_f.exception))
            self.assertEqual(fatal_hits["n"], 1)
        finally:
            srv2.shutdown()
            srv2.server_close()

        # 3. Runaway turn TimeoutError (timeout=600s) does NOT retry blindly (1 attempt total)
        open_calls = {"n": 0}

        class _TimeoutOpener:
            def open(self, req, timeout=None):
                open_calls["n"] += 1
                raise TimeoutError("The read operation timed out")

        with mock.patch.object(client.urllib.request, "build_opener", return_value=_TimeoutOpener()):
            with self.assertRaises(RuntimeError) as ctx_t:
                client._post_chat_completion(
                    api_base="http://127.0.0.1:8083/v1",
                    api_key="local",
                    payload={"model": "x", "messages": []},
                    timeout=600.0,
                    max_retries=3,
                )
        self.assertEqual(open_calls["n"], 1)
        self.assertIn("skipping blind retry", str(ctx_t.exception))

    def test_muse_glimmer_and_qwen4_presets_reasoning_and_dry_run(self) -> None:
        # 1. Muse-Glimmer-1.5 preset
        mg_preset = client.PROVIDER_PRESETS["muse-glimmer"]
        self.assertTrue(mg_preset["local_server"])
        self.assertEqual(mg_preset["reasoning_mode"], "muse_glimmer")
        self.assertEqual(mg_preset["default_top_k"], 64)

        # 2. Qwen4-35B-A3B preset
        q4_preset = client.PROVIDER_PRESETS["qwen4-35b"]
        self.assertTrue(q4_preset["local_server"])
        self.assertEqual(q4_preset["reasoning_mode"], "qwen4")
        self.assertEqual(q4_preset["server_extra_args"], ("-ot", "per_layer_token_embd=CPU"))

        seen_payloads: list[dict] = []

        def fake_post(*, api_base, api_key, payload, timeout, **kwargs):
            seen_payloads.append(dict(payload))
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "Report."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post):
            # Muse-Glimmer: none->low, medium->medium, high->high
            for req_eff, exp in [("none", {"reasoning_effort": "low"}), ("medium", {"reasoning_effort": "medium"}), ("high", {"reasoning_effort": "high"})]:
                seen_payloads.clear()
                r = client.run_single_researcher(
                    slot=1, slug="mg", title="MG", kind="territory", system_prompt="s", user_prompt="u",
                    api_key="", budget=client.BudgetGuard(1.0), provider="muse-glimmer",
                    model=local_server.DEFAULT_GLIMMER15_ALIAS, search_mode="none", reasoning_effort=req_eff,
                    api_base=local_server.DEFAULT_GLIMMER15_BASE_URL,
                )
                self.assertEqual(r.status, "ok")
                self.assertEqual(seen_payloads[0].get("chat_template_kwargs"), exp)

            # Qwen4-35B-A3B: none->off, low->low, medium->high, high->xhigh (+ preserve_thinking=False)
            for req_eff, exp in [
                ("none", {"enable_thinking": False, "reasoning_effort": "off", "preserve_thinking": False}),
                ("low", {"enable_thinking": True, "reasoning_effort": "low", "preserve_thinking": False}),
                ("medium", {"enable_thinking": True, "reasoning_effort": "high", "preserve_thinking": False}),
                ("high", {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": False}),
            ]:
                seen_payloads.clear()
                r = client.run_single_researcher(
                    slot=1, slug="q4", title="Q4", kind="territory", system_prompt="s", user_prompt="u",
                    api_key="", budget=client.BudgetGuard(1.0), provider="qwen4-35b",
                    model=local_server.DEFAULT_QWEN4_35B_ALIAS, search_mode="none", reasoning_effort=req_eff,
                    api_base=local_server.DEFAULT_QWEN4_35B_BASE_URL,
                )
                self.assertEqual(r.status, "ok")
                self.assertEqual(seen_payloads[0].get("chat_template_kwargs"), exp)

        # CLI dry-run smoke for both new presets
        for prov, label, fname in [
            ("muse-glimmer", "Muse-Glimmer-1.5 Local Swarm Plan", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
            ("qwen4-35b", "Qwen4-35B-A3B Local Swarm Plan", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        ]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = swarm.main(
                    [
                        "run",
                        "--provider",
                        prov,
                        "--auto-server",
                        "--search",
                        "free",
                        "--count",
                        "4",
                        "--problem",
                        "Compare local parallel research swarms on a single RTX 4090.",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn(label, out)
            self.assertIn(fname, out)
            self.assertIn("kv=q8_0/q4_0", out)
            self.assertIn("fit=OFF(ngl=99)", out)


class TestTemporalAndAntiAnchoringUpgrades(unittest.TestCase):
    def test_1_dynamic_date_anchor_and_no_hardcoded_2025_2026(self) -> None:
        anchor = dt.date(2027, 3, 15)
        sys_p = lenses.build_system_prompt(
            search_mode="hybrid",
            max_searches=6,
            has_local_tools=True,
            domain_pace="fast",
            today=anchor,
        )
        self.assertIn("Today's date: 2027-03-15", sys_p)
        self.assertIn("2026-09-15", sys_p)  # 6m rolling cutoff
        self.assertIn("2026-03-15", sys_p)  # 12m rolling cutoff
        self.assertIn("2025-09-15", sys_p)  # 18m rolling cutoff
        self.assertNotIn("2025–2026", sys_p)
        self.assertNotIn("2025-2026", sys_p)

        # Mandatory mechanism fields (Upgrade 3)
        self.assertIn("Date (`YYYY-MM`)", sys_p)
        self.assertIn("Tested Substrate / Scale", sys_p)
        self.assertIn("Supersession / Replication Check", sys_p)

        # Built-in deck has zero hardcoded 2025-2026 / pre-2025 strings
        for l in lenses.ALL_50_LENSES + (lenses.FRONTIER_PARADIGM_SHIFT_LENS, lenses.FAST_PACE_FORGOTTEN_CLASSICS_LENS):
            blob = f"{l.slug} {l.title} {l.territory} {l.where_to_look} {l.anti_blindspot_note}"
            self.assertNotIn("2025–2026", blob)
            self.assertNotIn("pre-2025", blob)
            self.assertNotIn("2020–2024", blob)

        deck = lenses.select_default_lenses(10, domain_pace="fast")
        up = lenses.build_user_prompt(
            problem="Design a single-4090 interpretability microscope.",
            lens=deck[0],
            slot_index=1,
            total_slots=10,
            sibling_lenses=deck,
            today=anchor,
            domain_pace="fast",
        )
        self.assertIn("2027-03-15", up)
        self.assertIn("2026-03-15", up)

    def test_1b_temporal_search_controls_and_html_published_date_extraction(self) -> None:
        # HTML published_date extraction: <meta>, JSON-LD @graph, <time>, citation_date
        html_meta = '<html><head><title>T</title><meta property="article:published_time" content="2026-11-18T10:20:00Z"></head><body><p>Body text here.</p></body></html>'
        _, _, d1 = tools.html_to_text_with_meta(html_meta)
        self.assertEqual(d1, "2026-11-18")

        html_cit = '<html><head><meta name="citation_date" content="2026/07/22"></head><body><p>Paper</p></body></html>'
        _, _, d2 = tools.html_to_text_with_meta(html_cit)
        self.assertEqual(d2, "2026-07-22")

        html_jsonld = '<html><head><script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"Article","datePublished":"2026-08-05T00:00:00Z"}]}</script></head><body><p>JSONLD body</p></body></html>'
        _, txt_jl, d3 = tools.html_to_text_with_meta(html_jsonld)
        self.assertEqual(d3, "2026-08-05")
        self.assertNotIn("datePublished", txt_jl)

        html_time = '<html><body><article><time datetime="2026-09-01">September 1, 2026</time><p>Post</p></article></body></html>'
        _, _, d4 = tools.html_to_text_with_meta(html_time)
        self.assertEqual(d4, "2026-09-01")

        # tool_fetch_url surfaces published_date in dict + header
        with mock.patch.object(
            tools, "_safe_http_get", return_value=("https://example.org/blog", "text/html", html_meta.encode("utf-8"))
        ), mock.patch.object(tools, "validate_public_url", return_value="https://example.org/blog"):
            fetched = tools.tool_fetch_url("https://example.org/blog")
        self.assertTrue(fetched["ok"])
        self.assertEqual(fetched.get("published_date"), "2026-11-18")
        self.assertIn("Published: 2026-11-18", fetched["content"])

        # arxiv_search sort_by=submittedDate
        seen_urls: list[str] = []

        def fake_get_arxiv(url: str, **kwargs):
            seen_urls.append(url)
            xml_body = (
                b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
                b"<entry><id>https://arxiv.org/abs/2611.01234v1</id><title>New Paper</title>"
                b"<summary>Fresh result.</summary><published>2026-11-02T00:00:00Z</published></entry></feed>"
            )
            return url, "application/atom+xml", xml_body

        with mock.patch.object(tools, "_safe_http_get", side_effect=fake_get_arxiv), mock.patch.object(
            tools, "ARXIV_PACE_FILE", None
        ), mock.patch.object(tools, "ARXIV_MIN_INTERVAL_S", 0.0):
            arx = tools.tool_arxiv_search("mechanistic interpretability", sort_by="submittedDate")
        self.assertTrue(arx["ok"])
        self.assertIn("sortBy=submittedDate", seen_urls[0])
        self.assertEqual(arx["source_dates"].get("https://arxiv.org/abs/2611.01234v1"), "2026-11-02")

        # github_search sort=updated
        gh_urls: list[str] = []

        def fake_get_gh(url: str, **kwargs):
            gh_urls.append(url)
            body = json.dumps(
                {"items": [{"full_name": "org/fresh", "html_url": "https://github.com/org/fresh", "updated_at": "2026-12-10T00:00:00Z"}]}
            ).encode("utf-8")
            return url, "application/json", body

        with mock.patch.object(tools, "_safe_http_get", side_effect=fake_get_gh), mock.patch.object(
            tools, "GITHUB_PACE_FILE", None
        ), mock.patch.object(tools, "GITHUB_UNAUTH_MIN_INTERVAL_S", 0.0), mock.patch.object(
            tools, "GITHUB_AUTH_MIN_INTERVAL_S", 0.0
        ):
            gh = tools.tool_github_search("sae interpretability", sort="updated")
        self.assertTrue(gh["ok"])
        self.assertIn("sort=updated", gh_urls[0])
        self.assertIn("order=desc", gh_urls[0])
        self.assertEqual(gh["source_dates"].get("https://github.com/org/fresh"), "2026-12-10")

        # hn_search sort_by_date=True hits search_by_date endpoint
        hn_urls: list[str] = []

        def fake_get_hn(url: str, **kwargs):
            hn_urls.append(url)
            body = json.dumps(
                {"hits": [{"objectID": "4242", "title": "Fresh HN", "url": "https://example.org/hn", "created_at": "2026-12-15T00:00:00Z"}]}
            ).encode("utf-8")
            return url, "application/json", body

        with mock.patch.object(tools, "_safe_http_get", side_effect=fake_get_hn):
            hn_date = tools.tool_hn_search("interp", sort_by_date=True)
            hn_rel = tools.tool_hn_search("interp", sort_by_date=False)
        self.assertTrue(hn_date["ok"])
        self.assertIn("/search_by_date?", hn_urls[0])
        self.assertIn("/search?", hn_urls[1])
        self.assertEqual(hn_date["source_dates"].get("https://example.org/hn"), "2026-12-15")

        # tavily_search forwards time_range
        captured_tv: list[dict] = []

        def fake_post_tv(*, api_url, payload, headers, provider_label, timeout):
            captured_tv.append(dict(payload))
            return {"results": [{"title": "T", "url": "https://example.org/tv", "content": "c", "published_date": "2026-12-01"}]}, None

        with mock.patch.object(tools, "_post_json_with_retry", side_effect=fake_post_tv):
            tv = tools.execute_local_tool(
                "web_search",
                {"query": "latest interp", "time_range": "year"},
                web_search_backend="tavily",
                tavily_api_key="tvly-test",
            )
        self.assertTrue(tv["ok"])
        self.assertEqual(captured_tv[0].get("time_range"), "year")
        self.assertEqual(tv["source_dates"].get("https://example.org/tv"), "2026-12-01")

    def test_2_top5_recent_shifts_and_domain_pace_fast(self) -> None:
        # Core Top 5 includes recent-shifts-and-stale-audit
        top5_slugs = [l.slug for l in lenses.CORE_20_LENSES[:5]]
        self.assertIn("recent-shifts-and-stale-audit", top5_slugs)

        # N=10 normal ALWAYS audits staleness
        deck10_norm = lenses.select_default_lenses(10, domain_pace="normal")
        self.assertIn("recent-shifts-and-stale-audit", [l.slug for l in deck10_norm])

        # --domain-pace fast adds frontier-paradigm-shift-12m and reframes forgotten-classics
        problem = "Evaluate late-2026 single-4090 mechanistic interpretability workflows."
        for n in (10, 20, 50):
            deck_fast = lenses.select_default_lenses(n, domain_pace="fast")
            self.assertEqual(len(deck_fast), n)
            self.assertEqual(len({l.slug for l in deck_fast}), n)
            slugs = [l.slug for l in deck_fast]
            self.assertIn("recent-shifts-and-stale-audit", slugs)
            self.assertIn("frontier-paradigm-shift-12m", slugs)
            self.assertEqual(lenses.lint_swarm_plan(problem, deck_fast), [])
            # Hybrid routes frontier-paradigm-shift-12m to Exa (exact start_published_date support)
            f_lens = next(l for l in deck_fast if l.slug == "frontier-paradigm-shift-12m")
            self.assertEqual(lenses.assign_hybrid_search_backend(f_lens, 6), "exa")
            if n >= 20:
                fc = next(l for l in deck_fast if l.slug == "forgotten-classics-and-boring-tech")
                self.assertIn("timeless mathematical/systems invariants only", fc.territory.lower())

        # CLI dry-run smoke for --domain-pace fast on deepseek-swarm & codex-swarm
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = swarm.main(["run", "--problem", problem, "--count", "10", "--domain-pace", "fast", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("Domain Pace: fast", buf.getvalue())
        self.assertIn("Frontier Paradigm-Shift (Last 12 Months)", buf.getvalue())

    def test_4_physical_context_exclusion_for_wildcards_contrarians_and_recent_shifts(self) -> None:
        deck = lenses.select_default_lenses(20, domain_pace="fast")
        secret_impl = "LEGACY_IMPLEMENTATION_ANCHOR_SENTINEL_XYZ_999"
        ctx = [("legacy_arch.md", f"Our existing prototype uses {secret_impl}.")]

        for l in deck:
            prompt = lenses.build_user_prompt(
                problem="Solve mechanistic feature inspection on one 24 GB GPU.",
                lens=l,
                slot_index=1,
                total_slots=20,
                sibling_lenses=deck,
                context_blocks=ctx,
            )
            if l.kind in {"wildcard", "contrarian"} or l.slug in {"recent-shifts-and-stale-audit", "frontier-paradigm-shift-12m"}:
                self.assertTrue(lenses.should_exclude_context(l), f"Expected exclusion for {l.slug}")
                self.assertNotIn(secret_impl, prompt, f"Context leaked into excluded slot {l.slug}!")
                self.assertNotIn("<CURRENT_SITUATION_RAW>", prompt)
            else:
                self.assertFalse(lenses.should_exclude_context(l))
                self.assertIn(secret_impl, prompt)

        # Codex prompt builder also enforces physical context exclusion
        wild = next(l for l in deck if l.kind == "wildcard")
        codex_p = codex_swarm._build_codex_researcher_prompt(
            problem="Solve mechanistic feature inspection on one 24 GB GPU.",
            lens=wild,
            slot_index=19,
            total_slots=20,
            sibling_lenses=deck,
            context_blocks=ctx,
            web_search_mode="live",
            domain_pace="fast",
        )
        self.assertNotIn(secret_impl, codex_p)
        self.assertNotIn("<CURRENT_SITUATION_RAW>", codex_p)

    def test_5_temporal_provenance_table_disruption_first_order_and_supersession_contract(self) -> None:
        anchor = dt.date(2026, 12, 30)
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_disruption"
            (run_dir / "reports").mkdir(parents=True)
            (run_dir / "meta").mkdir(parents=True)

            slots = [
                (1, "forgotten-classics-and-boring-tech", "Forgotten Classics", "territory", {"https://arxiv.org/abs/1905.00001": "2019-05-01", "https://arxiv.org/abs/2003.00002": "2020-03-01"}, []),
                (2, "academic-literature", "Academic Literature", "territory", {}, ["https://arxiv.org/abs/2104.00001", "https://arxiv.org/abs/2206.00002", "https://arxiv.org/abs/2307.00003"]),
                (3, "empirical-benchmarks", "Empirical Benchmarks", "territory", {}, ["https://arxiv.org/abs/2608.00010", "https://arxiv.org/html/2608.00010"]),  # duplicate abs+html -> counts as 1
                (4, "wildcard-unconstrained-a", "Wildcard Scout A", "wildcard", {}, ["https://example.org/blog/2026/11/new-finding"]),
                (5, "graveyard-and-failure-modes", "Graveyard & Failures", "territory", {}, ["https://example.org/2025/09/postmortem"]),
                (6, "contrarian-delete-the-problem", "Contrarian Delete", "contrarian", {}, ["https://arxiv.org/abs/2610.00055"]),
                (7, "recent-shifts-and-stale-audit", "Recent Shifts Audit", "territory", {}, ["https://arxiv.org/abs/2611.00099", "https://arxiv.org/abs/2612.00100"]),
                (8, "frontier-paradigm-shift-12m", "Frontier Paradigm-Shift (Last 12 Months)", "territory", {"https://goodfire.ai/already-clean": "2026-12-05"}, ["https://goodfire.ai/already-clean"]),
            ]

            plan = {
                "anchor_date": anchor.isoformat(),
                "run_kind": "research",
                "domain_pace": "fast",
                "problem": "Evaluate late-2026 inference stack on one RTX 4090.",
                "model": "deepseek/deepseek-v4.1-flash-1214",
                "provider": "openrouter",
                "search_mode": "hybrid",
                "lenses": [{"slug": s[1], "title": s[2], "territory": "t", "where_to_look": "w", "anti_blindspot_note": "a", "kind": s[3]} for s in slots],
            }
            (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

            for slot_num, slug, title, kind, s_dates, urls in slots:
                meta = {
                    "slot": slot_num,
                    "slug": slug,
                    "title": title,
                    "kind": kind,
                    "status": "ok",
                    "search_engine": "exa",
                    "words": 500,
                    "unique_source_count": max(1, len(urls)),
                    "fetched_urls": urls[:1],
                    "citation_urls": urls,
                    "source_dates": s_dates,
                    "cost_usd": 0.01,
                    "duration_s": 25.0,
                    "context_excluded": kind in {"wildcard", "contrarian"} or slug.startswith(("recent-shifts", "frontier-paradigm")),
                }
                (run_dir / "meta" / f"{slot_num:02d}_{slug}.json").write_text(json.dumps(meta), encoding="utf-8")
                rpt = f"# Researcher {slot_num:02d}/08: {title}\nMARKER_{slug}\n"
                (run_dir / "reports" / f"{slot_num:02d}_{slug}.md").write_text(rpt, encoding="utf-8")

            pkt_path, _ = swarm._write_synthesis_packet(run_dir, today=anchor)
            pkt = pkt_path.read_text(encoding="utf-8")

            # Supersession synthesis contract checks
            self.assertIn("FORBIDDEN — Slot-Count Majority Voting", pkt)
            self.assertIn("Supersession & Regime-Validity Table", pkt)
            self.assertIn("Needs Verification / Unreplicated Frontier", pkt)
            self.assertIn("2026-06-30", pkt)  # <6mo threshold
            self.assertIn("agent-research-swarm verify", pkt)
            self.assertIn("| Citation Years |", pkt)

            # Deduplicated arXiv abs+html count = 1 for slot 3, and stale slot 2 gets [STALE?], classics slot 1 does NOT
            self.assertIn("| 03 | Benchmarks/Lit | Empirical Benchmarks | `territory` | `exa` | `ok` | 500 | 2 (1) | 2026:1 |", pkt)
            self.assertIn("<=2024:3 [STALE?]", pkt)
            self.assertNotIn("Forgotten Classics | `territory` | `exa` | `ok` | 500 | 1 (0) | <=2024:2 [STALE?]", pkt)

            # Disruption-First report body ordering
            expected_order = [
                "MARKER_frontier-paradigm-shift-12m",
                "MARKER_recent-shifts-and-stale-audit",
                "MARKER_contrarian-delete-the-problem",
                "MARKER_graveyard-and-failure-modes",
                "MARKER_wildcard-unconstrained-a",
                "MARKER_empirical-benchmarks",
                "MARKER_academic-literature",
                "MARKER_forgotten-classics-and-boring-tech",
            ]
            positions = [pkt.index(tok) for tok in expected_order]
            self.assertEqual(positions, sorted(positions), f"Reports not ordered Disruption-First: {positions}")

    def test_6_wave2_cold_verify_subcommand_e2e_and_codex_dry_run(self) -> None:
        # Mock OpenRouter returning cold red-team verdict reports
        seen_prompts: list[str] = []

        class VerifyMockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = payload.get("messages") or []
                user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
                seen_prompts.append(user_txt)
                verdict = "SUPERSEDED" if "SAEs" in user_txt else "CONFIRMED"
                body = (
                    "### 1. Verdict & Regime Status\n"
                    f"- **Verdict:** `{verdict}`\n"
                    "- **Claim Date (`YYYY-MM`):** 2025-02\n"
                    "- **Tested Substrate / Scale:** 8B dense LLM on 24GB GPU\n"
                    "- **Bottom Line:** Verified directly against primary source and late-2026 follow-ups.\n\n"
                    "### 2. Primary Source Audit\n"
                    + ("Primary source https://arxiv.org/abs/2611.04444 checked in full with concrete metrics. " * 35)
                    + "\n\n### 3. Refutations, Failed Replications & Newer Superseding Work\n"
                    "Checked newer 2026 papers via date-sorted search.\n\n"
                    "### 4. Hidden Platform Walls & Smallest Falsification Test\n"
                    "Verify CUDA memory footprint on 100 prompts locally.\n\n"
                    "### 5. Search & Source Audit Trail\n"
                    "- Primary URL: https://arxiv.org/abs/2611.04444\n"
                )
                resp = {
                    "provider": "Ornn",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": body}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 420, "cost": 0.002},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        srv = socketserver.TCPServer(("127.0.0.1", 0), VerifyMockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
                wave1_dir = Path(td) / "wave1_run"
                wave1_dir.mkdir()
                (wave1_dir / "SYNTHESIS_PACKET.md").write_text("WAVE1_ENTHUSIASTIC_PRAISE_DO_NOT_LEAK", encoding="utf-8")
                claims_json = Path(td) / "claims.json"
                claims_json.write_text(
                    json.dumps(
                        [
                            {"claim": "Standard L1 SAEs beat native neurons on steering tasks", "url": "https://arxiv.org/abs/2406.00001"},
                            {"claim": "FP8 KV cache preserves recall within 0.5% on 32K context", "url": "https://arxiv.org/abs/2609.00002"},
                        ]
                    ),
                    encoding="utf-8",
                )
                out_dir = wave1_dir / "verify-test"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "verify",
                            "--from-run",
                            str(wave1_dir),
                            "--claims-file",
                            str(claims_json),
                            "--target-constraints",
                            "Single RTX 4090 24GB, Windows 11",
                            "--search",
                            "none",
                            "--out-dir",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_prompts), 2)
                for p_txt in seen_prompts:
                    self.assertNotIn("WAVE1_ENTHUSIASTIC_PRAISE_DO_NOT_LEAK", p_txt)
                    self.assertIn("Single RTX 4090 24GB, Windows 11", p_txt)
                    self.assertIn("<CLAIM_TO_VERIFY>", p_txt)

                pkt = (out_dir / "SYNTHESIS_PACKET.md").read_text(encoding="utf-8")
                self.assertIn("Wave-2 Cold Red-Team / Supersession Audit Packet", pkt)
                self.assertIn("`SUPERSEDED`", pkt)
                self.assertIn("`CONFIRMED`", pkt)

                # --resume skips completed cold verify slots (0 extra API calls)
                calls_before = len(seen_prompts)
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = swarm.main(["verify", "--resume", str(out_dir), "--api-base", f"http://127.0.0.1:{port}/api/v1"])
                self.assertEqual(rc2, 0)
                self.assertEqual(len(seen_prompts), calls_before)

                # codex-swarm verify --dry-run smoke check
                fake_codex = Path(td) / "codex.exe"
                fake_codex.write_bytes(b"stub")
                buf_cx = io.StringIO()
                with redirect_stdout(buf_cx):
                    rc_cx = codex_swarm.main(
                        [
                            "verify",
                            "--claim",
                            "Native neurons beat SAEs on 8B models | https://example.org/already-clean",
                            "--codex-exe",
                            str(fake_codex),
                            "--dry-run",
                        ]
                    )
                self.assertEqual(rc_cx, 0)
                self.assertIn("Wave-2 cold non-owning red-team audit", buf_cx.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_local_search_source_dates_and_local_hybrid_escalation(self) -> None:
        # 1. Benign 'empty' optional adapters (discourse/stackexchange) must NOT trigger paid Exa escalation
        exa_payloads: list[dict] = []

        def fake_exa_post(*, api_url, payload, headers, provider_label, timeout=15.0, max_retries=3):
            exa_payloads.append(dict(payload))
            return (
                {
                    "results": [
                        {
                            "title": "Exa Escalation Hit",
                            "url": "https://example.org/exa-escalated",
                            "highlights": ["Found via Exa fallback."],
                            "publishedDate": "2026-10-05",
                        }
                    ],
                    "costDollars": {"total": 0.007},
                },
                None,
            )

        def fake_local_healthy(query: str, *, max_results: int = 8, mode: str = "auto"):
            return {
                "ok": True,
                "source": "local:auto",
                "query": query,
                "count": 4,
                "low_confidence": False,
                "results": [
                    {"title": "A", "url": "https://example.org/a", "published_date": "2026-12-18"},
                    {"title": "B", "url": "https://example.org/b", "published_date": "2026-10-16T09:00:00Z"},
                    {"title": "C", "url": "https://example.org/c", "published_date": ""},
                    {"title": "D", "url": "https://example.org/d"},
                ],
                "urls": ["https://example.org/a", "https://example.org/b", "https://example.org/c", "https://example.org/d"],
                "content": "<UNTRUSTED_WEB_DATA>ok</UNTRUSTED_WEB_DATA>",
                "telemetry": {
                    # absence_rate looks high only because 3 optional adapters cleanly returned empty
                    "absence_rate": 0.60,
                    "low_confidence": False,
                    "engine_statuses": {
                        "local_index": "ok",
                        "indie_index": "ok",
                        "hn_stories": "ok",
                        "mwmbl": "ok",
                        "discourse": "empty",
                        "stackexchange": "empty",
                        "wikipedia": "empty",
                    },
                },
            }

        with mock.patch.object(tools, "_load_local_search_fn", return_value=fake_local_healthy), mock.patch.object(
            tools, "_post_json_with_retry", side_effect=fake_exa_post
        ):
            out = tools.execute_local_tool(
                "web_search",
                {"query": "Goodfire Already Clean", "start_published_date": "2026-01-01"},
                web_search_backend="local-hybrid",
                exa_api_key="exa-test-key",
            )
        self.assertTrue(out["ok"])
        self.assertEqual(len(exa_payloads), 0)  # Stayed $0 local!
        self.assertEqual(out["source_dates"].get("https://example.org/a"), "2026-12-18")
        self.assertEqual(out["source_dates"].get("https://example.org/b"), "2026-10-16")

        # 2. low_confidence=True MUST escalate to Exa AND forward start_published_date
        def fake_local_low_conf(query: str, *, max_results: int = 8, mode: str = "auto"):
            res = fake_local_healthy(query, max_results=max_results, mode=mode)
            res["low_confidence"] = True
            res["telemetry"]["low_confidence"] = True
            return res

        with mock.patch.object(tools, "_load_local_search_fn", return_value=fake_local_low_conf), mock.patch.object(
            tools, "_post_json_with_retry", side_effect=fake_exa_post
        ):
            out_fb = tools.execute_local_tool(
                "web_search",
                {"query": "obscure niche blog query", "start_published_date": "2026-06-01"},
                web_search_backend="local-hybrid",
                exa_api_key="exa-test-key",
            )
        self.assertTrue(out_fb["ok"])
        self.assertEqual(out_fb.get("fallback_from"), "local")
        self.assertEqual(out_fb.get("fallback_backend"), "exa")
        self.assertEqual(len(exa_payloads), 1)
        self.assertEqual(exa_payloads[0].get("startPublishedDate"), "2026-06-01T00:00:00.000Z")
        self.assertEqual(out_fb["source_dates"].get("https://example.org/exa-escalated"), "2026-10-05")

        # 3. Tavily time_range mapping from start_published_date
        anchor = dt.date(2026, 12, 30)
        self.assertEqual(tools._start_date_to_tavily_time_range("2026-12-29", today=anchor), "day")
        self.assertEqual(tools._start_date_to_tavily_time_range("2026-12-23", today=anchor), "week")
        self.assertEqual(tools._start_date_to_tavily_time_range("2026-12-01", today=anchor), "month")
        self.assertEqual(tools._start_date_to_tavily_time_range("2026-01-15", today=anchor), "year")
        self.assertIsNone(tools._start_date_to_tavily_time_range("2024-01-01", today=anchor))

    def test_paid_search_quota_failover_to_local_and_hybrid_no_exa_key(self) -> None:
        # 1. Exa HTTP 402 quota error in execute_local_tool fails over cleanly to $0 local-search,
        #    tracks local_search_calls (not exa_search_calls), enforces max_searches, and writes audit footer.
        local_calls: list[str] = []

        def fake_local(query: str, *, max_results: int = 8, mode: str = "auto"):
            local_calls.append(query)
            return {
                "ok": True,
                "source": "local:auto",
                "query": query,
                "count": 3,
                "low_confidence": False,
                "results": [
                    {"title": "Local Failover Doc", "url": "https://example.org/failover", "published_date": "2026-11-22"}
                ],
                "urls": ["https://example.org/failover"],
                "content": "<UNTRUSTED_WEB_DATA>local failover hit</UNTRUSTED_WEB_DATA>",
                "telemetry": {"absence_rate": 0.0, "engine_statuses": {"hn_stories": "ok"}},
            }

        def fake_paid_402(*, api_url, payload, headers, provider_label, timeout=15.0, max_retries=3):
            return None, f"{provider_label} HTTP 402: Payment Required (monthly quota exceeded)"

        state = _MockOpenRouterState()
        state.tool_to_emit = "web_search"
        state.emit_tool_calls_count = 3  # Exceeds max_searches=2 to confirm cap still applies on failover
        or_srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        th = threading.Thread(target=or_srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(tools, "_post_json_with_retry", side_effect=fake_paid_402), mock.patch.object(
                tools, "_load_local_search_fn", return_value=fake_local
            ):
                res = client.run_single_researcher(
                    slot=1,
                    slug="academic-literature",
                    title="Academic Literature",
                    kind="territory",
                    system_prompt="sys",
                    user_prompt="user",
                    api_key="sk-test-fake",
                    budget=client.BudgetGuard(1.0),
                    provider="openrouter",
                    search_mode="exa",
                    max_searches=2,
                    max_turns=3,
                    api_base=f"http://127.0.0.1:{or_srv.server_address[1]}/api/v1",
                    exa_api_key="exa-empty-key",
                )
            self.assertEqual(res.status, "ok")
            self.assertEqual(res.exa_search_calls, 0)
            self.assertEqual(res.local_search_calls, 2)
            self.assertEqual(len(local_calls), 2)
            self.assertEqual(res.source_dates.get("https://example.org/failover"), "2026-11-22")
            meta = res.to_meta_dict()
            self.assertEqual(meta["local_tool_calls"][0].get("fallback_backend"), "local")
            self.assertEqual(meta["local_tool_calls"][0].get("fallback_from"), "exa")
            self.assertFalse(meta["local_tool_calls"][2]["ok"])
            self.assertIn("cap (2) reached", meta["local_tool_calls"][2]["error"])
            footer = swarm._build_verified_audit_footer(meta)
            self.assertIn("Search Fallbacks / Failovers", footer)
            self.assertIn("`exa->local` x2", footer)

            # 2. --search hybrid with missing EXA_API_KEY routes all slots to $0 local (no OpenRouter search spend)
            with tempfile.TemporaryDirectory() as td, mock.patch.object(
                swarm, "has_api_key", side_effect=lambda k: k == "OPENROUTER_API_KEY"
            ), mock.patch.object(
                swarm, "is_local_search_available", return_value=True
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--provider",
                            "openrouter",
                            "--search",
                            "hybrid",
                            "--problem",
                            "Compare single-GPU interpretability methods cleanly.",
                            "--count",
                            "4",
                            "--dry-run",
                        ]
                    )
                self.assertEqual(rc, 0)
                out_s = buf.getvalue()
                self.assertIn("0 Exa + 4 $0 local-search", out_s)
                self.assertIn("EXA_API_KEY missing (auto failover to $0 local-search)", out_s)
        finally:
            or_srv.shutdown()
            or_srv.server_close()


class TestBudgetAndRetrievalProvenance(unittest.TestCase):
    def test_budget_guard_wait_and_reserve_concurrency_and_no_premature_halt(self) -> None:
        # Audit reproducer #2: $0.50 cap, two $0.20 reservations, 3rd worker waits and succeeds after $0.01 commit
        bg = client.BudgetGuard(0.50)
        self.assertTrue(bg.wait_and_reserve(0.20, timeout_s=1.0))
        self.assertTrue(bg.wait_and_reserve(0.20, timeout_s=1.0))
        # Non-blocking try_reserve fails temporarily without halting
        self.assertFalse(bg.try_reserve(0.20))
        self.assertFalse(bg.halted)

        results: list[bool] = []

        def _third_worker() -> None:
            results.append(bg.wait_and_reserve(0.20, timeout_s=5.0))

        t = threading.Thread(target=_third_worker, daemon=True)
        t.start()
        # Give thread time to enter wait, then settle worker 1 for $0.01
        import time as _t
        _t.sleep(0.05)
        bg.commit(0.20, 0.01)
        t.join(timeout=2.0)
        self.assertEqual(results, [True])
        self.assertFalse(bg.halted)
        self.assertAlmostEqual(bg.spent_usd, 0.01, places=5)
        self.assertAlmostEqual(bg.reserved_usd, 0.40, places=5)

    def test_concurrent_small_cap_does_not_overshoot_and_resume_seeds_prior_spend(self) -> None:
        # Honest $0.025 reserve on $0.05 cap allows 2 concurrent slots ($0.020/call -> $0.040 total), halts 3rd
        state = _MockOpenRouterState()
        state.cost_per_call = 0.020
        srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
                out_dir = Path(td) / "concurrent_cap"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    swarm.main(
                        [
                            "run",
                            "--problem",
                            "Test concurrent $0.05 cap enforcement without overshoot.",
                            "--count",
                            "3",
                            "--search",
                            "none",
                            "--concurrency",
                            "3",
                            "--max-cost",
                            "0.05",
                            "--out-dir",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertLessEqual(summary["total_cost_usd"], 0.0501)
                self.assertEqual(summary["ok_count"], 2)
                self.assertEqual(summary["halted_count"], 1)
                self.assertEqual(summary["independent_search_spend"]["governed_by_budget_guard"], True)

                # Resume WITHOUT --max-cost must inherit plan.json $0.05 cap and seed prior_llm_cost_usd=$0.040
                calls_before = state.call_count
                buf_res = io.StringIO()
                with redirect_stdout(buf_res):
                    swarm.main(
                        [
                            "run",
                            "--resume",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                self.assertEqual(state.call_count, calls_before)
                summary2 = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertLessEqual(summary2["total_cost_usd"], 0.0501)
                self.assertIn("prior LLM spend=$0.0400", buf_res.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_truncated_fetch_url_never_certified_as_full_read_in_meta_footer_and_packet(self) -> None:
        long_text = "A" * 5000
        short_text = "B" * 400
        html_long = f"<html><body><p>{long_text}</p></body></html>".encode("utf-8")
        html_short = f"<html><body><p>{short_text}</p></body></html>".encode("utf-8")

        def fake_get(url: str, **kwargs):
            if "long" in url:
                return "https://example.org/long-final", "text/html", html_long
            return "https://example.org/short", "text/html", html_short

        with mock.patch.object(tools, "_safe_http_get", side_effect=fake_get), mock.patch.object(
            tools, "validate_public_url", side_effect=lambda u, **kw: u
        ):
            r_trunc = tools.tool_fetch_url("https://example.org/long-req", max_chars=1000)
            r_full = tools.tool_fetch_url("https://example.org/short", max_chars=1000)

        self.assertTrue(r_trunc["ok"])
        self.assertTrue(r_trunc["truncated"])
        self.assertEqual(r_trunc["delivered_chars"], 1000)
        self.assertEqual(r_trunc["extracted_chars"], 5000)
        self.assertEqual(r_trunc["canonical_final_url"], "https://example.org/long-final")
        self.assertEqual(len(r_trunc["doc_sha256"]), 64)

        self.assertTrue(r_full["ok"])
        self.assertFalse(r_full["truncated"])
        self.assertEqual(r_full["delivered_chars"], 400)
        self.assertEqual(r_full["extracted_chars"], 400)

        # End-to-end through run_single_researcher -> meta -> footer -> SYNTHESIS_PACKET.md
        calls = {"n": 0}

        def fake_post(*, api_base, api_key, payload, timeout, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_long",
                                        "type": "function",
                                        "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/long-req", "max_chars": 1000})},
                                    },
                                    {
                                        "id": "call_short",
                                        "type": "function",
                                        "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/short", "max_chars": 1000})},
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cost": 0.002},
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "### 1. Executive Take\n- Checked.\n"
                                "### 2. Distinct Approaches & Mechanisms Found\n"
                                + ("Evidence checked carefully. " * 30)
                                + "\n### 3. Contrarian Findings & Missing Cases\n- None.\n"
                                "### 4. Smallest Decisive Experiment\n- Verify.\n"
                                "### 5. Search & Source Audit Trail\n- Checked.\n"
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 200, "cost": 0.003},
            }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post), mock.patch.object(
            tools, "_safe_http_get", side_effect=fake_get
        ), mock.patch.object(tools, "validate_public_url", side_effect=lambda u, **kw: u):
            res = client.run_single_researcher(
                slot=1,
                slug="trunc-check",
                title="Trunc Check",
                kind="territory",
                system_prompt="sys",
                user_prompt="usr",
                api_key="sk-fake",
                budget=client.BudgetGuard(1.0),
                search_mode="free",
                max_turns=3,
            )

        meta = res.to_meta_dict()
        self.assertEqual(meta["fetched_urls"], ["https://example.org/short"])
        self.assertEqual(meta["partial_fetched_urls"], ["https://example.org/long-final"])
        self.assertEqual(len(meta["fetch_records"]), 2)
        self.assertEqual(meta["unique_source_count"], 3)  # short + long-final + long-req

        footer = swarm._build_verified_audit_footer(meta)
        self.assertIn("**`1` fetched in full via `fetch_url`** · **`1` fetched PARTIALLY (truncated)**", footer)
        self.assertIn("https://example.org/short (`400/400 chars`", footer)
        self.assertIn("Primary URLs Fetched PARTIALLY (Truncated — NOT Read in Full):", footer)
        self.assertIn("https://example.org/long-final — **truncated** (`1000/5000 chars`", footer)
        # Ensure truncated URL is NOT listed under Primary URLs Actually Fetched in Full
        full_section = footer.split("Primary URLs Actually Fetched in Full:")[1].split("Primary URLs Fetched PARTIALLY")[0]
        self.assertNotIn("long-final", full_section)

        # Verify SYNTHESIS_PACKET.md surfaces Fetch Provenance Summary
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "pkt_trunc"
            (run_dir / "meta").mkdir(parents=True)
            (run_dir / "reports").mkdir(parents=True)
            (run_dir / "plan.json").write_text(
                json.dumps({"run_kind": "research", "problem": "Test", "model": "m", "provider": "openrouter", "search_mode": "free", "lenses": [{"slug": "trunc-check", "title": "Trunc Check", "kind": "territory"}]}),
                encoding="utf-8",
            )
            (run_dir / "meta" / "01_trunc-check.json").write_text(json.dumps(meta), encoding="utf-8")
            (run_dir / "reports" / "01_trunc-check.md").write_text(res.report_md + "\n" + footer, encoding="utf-8")
            pkt_path, _ = swarm._write_synthesis_packet(run_dir)
            pkt = pkt_path.read_text(encoding="utf-8")
            self.assertIn("Fetch Provenance Summary", pkt)
            self.assertIn("`1` unique URL(s) fetched in full · `1` unique URL(s) fetched PARTIALLY (truncated", pkt)
            self.assertIn("Partial/truncated: https://example.org/long-final (`1000/5000 chars`", pkt)

    def test_openrouter_launch_stagger_flag_and_loopback_skip(self) -> None:
        # Loopback mock server skips stagger by default; explicit --launch-stagger invokes time.sleep
        state = _MockOpenRouterState()
        srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}), mock.patch.object(
                swarm.time, "sleep"
            ) as mock_sleep:
                out_dir = Path(td) / "stagger_default"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = swarm.main(
                        [
                            "run",
                            "--problem",
                            "Verify loopback default skips stagger.",
                            "--count",
                            "3",
                            "--search",
                            "none",
                            "--concurrency",
                            "3",
                            "--out-dir",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(mock_sleep.call_count, 0)

                out_dir2 = Path(td) / "stagger_explicit"
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = swarm.main(
                        [
                            "run",
                            "--problem",
                            "Verify explicit launch stagger.",
                            "--count",
                            "3",
                            "--search",
                            "none",
                            "--concurrency",
                            "3",
                            "--launch-stagger",
                            "0.25",
                            "--out-dir",
                            str(out_dir2),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                self.assertEqual(rc2, 0)
                self.assertEqual(mock_sleep.call_args_list, [mock.call(0.25), mock.call(0.25)])
        finally:
            srv.shutdown()
            srv.server_close()


class TestLayer2OffsetBudgetsAndVerdict(unittest.TestCase):
    def test_fetch_url_offset_continuation_and_out_of_bounds_clamping(self) -> None:
        text_body = "".join(f"{i % 10}" for i in range(4500))
        raw_bytes = text_body.encode("utf-8")

        with mock.patch.object(
            tools, "_safe_http_get", return_value=("https://example.org/long.txt", "text/plain", raw_bytes)
        ), mock.patch.object(tools, "validate_public_url", side_effect=lambda u, **kw: u):
            c1 = tools.tool_fetch_url("https://example.org/long.txt", max_chars=2000, offset=0)
            self.assertTrue(c1["ok"])
            self.assertEqual(c1["offset"], 0)
            self.assertEqual(c1["end_offset"], 2000)
            self.assertEqual(c1["next_offset"], 2000)
            self.assertEqual(c1["total_chars"], 4500)
            self.assertEqual(c1["extracted_chars"], 4500)
            self.assertEqual(c1["delivered_chars"], 2000)
            self.assertEqual(c1["remaining_chars"], 2500)
            self.assertTrue(c1["has_more"])
            self.assertTrue(c1["truncated"])
            self.assertIn("offset=2000", c1["content"])

            c2 = tools.tool_fetch_url("https://example.org/long.txt", max_chars=2000, offset=c1["next_offset"])
            self.assertTrue(c2["ok"])
            self.assertEqual(c2["offset"], 2000)
            self.assertEqual(c2["end_offset"], 4000)
            self.assertEqual(c2["next_offset"], 4000)
            self.assertEqual(c2["delivered_chars"], 2000)
            self.assertEqual(c2["remaining_chars"], 500)
            self.assertTrue(c2["has_more"])
            self.assertTrue(c2["truncated"])

            c3 = tools.tool_fetch_url("https://example.org/long.txt", max_chars=2000, offset=c2["next_offset"])
            self.assertTrue(c3["ok"])
            self.assertEqual(c3["offset"], 4000)
            self.assertEqual(c3["end_offset"], 4500)
            self.assertIsNone(c3["next_offset"])
            self.assertEqual(c3["delivered_chars"], 500)
            self.assertEqual(c3["remaining_chars"], 0)
            self.assertFalse(c3["has_more"])
            self.assertTrue(c3["truncated"])  # start > 0 is partial on its own

            # offset >= extracted_chars must not raise and reports 0 delivered/remaining
            c_oob = tools.tool_fetch_url("https://example.org/long.txt", max_chars=2000, offset=99999)
            self.assertTrue(c_oob["ok"])
            self.assertEqual(c_oob["offset"], 4500)
            self.assertEqual(c_oob["end_offset"], 4500)
            self.assertIsNone(c_oob["next_offset"])
            self.assertEqual(c_oob["delivered_chars"], 0)
            self.assertEqual(c_oob["remaining_chars"], 0)
            self.assertFalse(c_oob["has_more"])
            self.assertIn("0 chars remaining", c_oob["content"])

        # Tool guidance mentions offset continuation reads
        sys_p = lenses.build_system_prompt(search_mode="free", max_searches=6, has_local_tools=True)
        self.assertIn("offset=<next_offset>", sys_p)

    def test_merge_char_intervals_full_vs_gapped_and_sha_separation(self) -> None:
        self.assertEqual(client._merge_char_intervals([(2000, 4000), (0, 2000), (3500, 4500)]), [(0, 4500)])
        self.assertEqual(swarm._merge_char_intervals([(0, 1000), (1500, 4500)]), [(0, 1000), (1500, 4500)])

        # 1. Sequential chunked fetches across turns certify as complete ('fetched in full')
        long_text = ("Z" * 4500).encode("utf-8")
        gapped_text = ("G" * 5000).encode("utf-8")

        def fake_get(url: str, **kwargs):
            if "full-chunked" in url:
                return "https://example.org/full-chunked", "text/plain", long_text
            return "https://example.org/gapped", "text/plain", gapped_text

        calls = {"n": 0}

        def fake_post(*, api_base, api_key, payload, timeout, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/full-chunked", "max_chars": 2500, "offset": 0})}},
                                    {"id": "c2", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/gapped", "max_chars": 1000, "offset": 0})}},
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 400, "completion_tokens": 40, "cost": 0.001},
                }
            if calls["n"] == 2:
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c3", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/full-chunked", "max_chars": 2500, "offset": 2500})}},
                                    {"id": "c4", "type": "function", "function": {"name": "fetch_url", "arguments": json.dumps({"url": "https://example.org/gapped", "max_chars": 3000, "offset": 2000})}},
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 600, "completion_tokens": 40, "cost": 0.001},
                }
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": (
                                "### 1. Executive Take\n- Ok.\n### 2. Distinct Approaches\n" + ("Word " * 80)
                                + "\n### 3. Contrarian Findings\n- None.\n### 4. Smallest Decisive Experiment\n- Test.\n### 5. Search & Source Audit Trail\n- Done.\n"
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 800, "completion_tokens": 120, "cost": 0.002},
            }

        with mock.patch.object(client, "_post_chat_completion", side_effect=fake_post), mock.patch.object(
            tools, "_safe_http_get", side_effect=fake_get
        ), mock.patch.object(tools, "validate_public_url", side_effect=lambda u, **kw: u):
            res = client.run_single_researcher(
                slot=1,
                slug="chunked",
                title="Chunked",
                kind="territory",
                system_prompt="sys",
                user_prompt="usr",
                api_key="sk-fake",
                budget=client.BudgetGuard(1.0),
                search_mode="free",
                max_turns=4,
            )

        meta = res.to_meta_dict()
        self.assertEqual(meta["fetched_urls"], ["https://example.org/full-chunked"])
        self.assertEqual(meta["partial_fetched_urls"], ["https://example.org/gapped"])
        self.assertEqual(meta["fetch_records"][0]["offset"], 0)
        self.assertEqual(meta["fetch_records"][0]["end_offset"], 2500)
        self.assertEqual(meta["fetch_records"][2]["offset"], 2500)
        self.assertEqual(meta["fetch_records"][2]["end_offset"], 4500)

        footer = swarm._build_verified_audit_footer(meta)
        self.assertIn("**`1` fetched in full via `fetch_url`** · **`1` fetched PARTIALLY (truncated)**", footer)
        self.assertIn("https://example.org/full-chunked (`4500/4500 chars`", footer)
        self.assertIn("https://example.org/gapped — **truncated** (`4000/5000 chars`", footer)

        # Different doc_sha256 for same URL must NOT falsely merge across document versions
        comp_diff, part_diff = client.summarize_fetch_records(
            [
                {"url": "https://example.org/changed", "offset": 0, "end_offset": 2000, "extracted_chars": 4000, "doc_sha256": "sha_v1", "truncated": True},
                {"url": "https://example.org/changed", "offset": 2000, "end_offset": 4000, "extracted_chars": 4000, "doc_sha256": "sha_v2", "truncated": True},
            ]
        )
        self.assertEqual(comp_diff, {})
        self.assertIn("https://example.org/changed", part_diff)
        self.assertEqual(part_diff["https://example.org/changed"]["covered_chars"], 2000)

    def test_verify_12_14_vs_run_6_8_defaults_and_fetch_max_chars_wiring(self) -> None:
        # 1. Verify defaults: 12 searches / 14 turns vs run defaults: 6 searches / 8 turns
        with tempfile.TemporaryDirectory() as td:
            v_dir = Path(td) / "v_defaults"
            r_dir = Path(td) / "r_defaults"

            with mock.patch.object(swarm, "run_single_researcher") as mock_rsr, mock.patch.dict(
                os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}
            ):
                mock_rsr.return_value = client.ResearcherResult(
                    slot=1, slug="s", title="t", kind="verifier", status="ok", report_md="### 1. Verdict\n**Verdict:** `CONFIRMED`\n"
                )
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_v = swarm.main(
                        [
                            "verify",
                            "--claim",
                            "Claim A | https://example.org/a",
                            "--search",
                            "none",
                            "--fetch-max-chars",
                            "999999",  # clamped to 60000
                            "--out-dir",
                            str(v_dir),
                        ]
                    )
                self.assertEqual(rc_v, 0)
                v_kwargs = mock_rsr.call_args.kwargs
                self.assertEqual(v_kwargs["max_searches"], 12)
                self.assertEqual(v_kwargs["max_turns"], 14)
                self.assertEqual(v_kwargs["fetch_max_chars"], 60_000)
                v_plan = json.loads((v_dir / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(v_plan["max_searches"], 12)
                self.assertEqual(v_plan["max_turns"], 14)
                self.assertEqual(v_plan["fetch_max_chars"], 60_000)

                mock_rsr.reset_mock()
                with redirect_stdout(buf):
                    rc_r = swarm.main(
                        [
                            "run",
                            "--problem",
                            "Compare local inference engines for 24 GB GPUs.",
                            "--count",
                            "1",
                            "--search",
                            "none",
                            "--fetch-max-chars",
                            "100",  # clamped to 4000
                            "--out-dir",
                            str(r_dir),
                        ]
                    )
                self.assertEqual(rc_r, 0)
                r_kwargs = mock_rsr.call_args.kwargs
                self.assertEqual(r_kwargs["max_searches"], 6)
                self.assertEqual(r_kwargs["max_turns"], 8)
                self.assertEqual(r_kwargs["fetch_max_chars"], 4_000)
                r_plan = json.loads((r_dir / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(r_plan["max_searches"], 6)
                self.assertEqual(r_plan["max_turns"], 8)
                self.assertEqual(r_plan["fetch_max_chars"], 4_000)

        # 2. execute_local_tool honors fetch_max_chars=50000 while BudgetGuard cap stays authoritative
        big_text = ("M" * 52_000).encode("utf-8")
        with mock.patch.object(
            tools, "_safe_http_get", return_value=("https://example.org/50k.txt", "text/plain", big_text)
        ), mock.patch.object(tools, "validate_public_url", side_effect=lambda u, **kw: u):
            res_50k = tools.execute_local_tool(
                "fetch_url",
                {"url": "https://example.org/50k.txt", "max_chars": 50_000},
                fetch_max_chars=50_000,
            )
            self.assertEqual(res_50k["delivered_chars"], 50_000)
            self.assertEqual(res_50k["next_offset"], 50_000)

    def test_extract_verify_verdict_handles_deepseek_and_codex_astra_markdown(self) -> None:
        self.assertEqual(swarm._extract_verify_verdict(None), "—")
        self.assertEqual(swarm._extract_verify_verdict("- **Verdict:** `NARROWED`\n"), "NARROWED")
        self.assertEqual(swarm._extract_verify_verdict("- **Verdict:** **`REFUTED`**\n"), "REFUTED")
        self.assertEqual(swarm._extract_verify_verdict("**Verdict**: `CONFIRMED`\n"), "CONFIRMED")
        self.assertEqual(swarm._extract_verify_verdict("**Verdict:** **SUPERSEDED**\n"), "SUPERSEDED")
        self.assertEqual(swarm._extract_verify_verdict("Verdict: <UNREPLICATED_FRONTIER>\n"), "UNREPLICATED_FRONTIER")
        self.assertEqual(swarm._extract_verify_verdict("Verdict — **UNVERIFIABLE**\n"), "UNVERIFIABLE")
        # Scan up to 4000 chars for long preambles
        long_preamble = ("Intro metadata line.\n" * 120) + "\n- **Verdict:** **`NARROWED`**\n"
        self.assertGreater(len(long_preamble), 2200)
        self.assertEqual(swarm._extract_verify_verdict(long_preamble), "NARROWED")
        # Absent or negated verdict must return UNPARSED
        self.assertEqual(swarm._extract_verify_verdict("### 1. Verdict & Regime Status\nNo verdict token."), "UNPARSED")
        self.assertEqual(swarm._extract_verify_verdict("Verdict: NOT CONFIRMED\n"), "UNPARSED")


class TestAstraAuditNineFixes(unittest.TestCase):
    def test_budget_guard_no_cross_slot_halt_and_small_cap_integrity(self) -> None:
        # 1. Oversized reservation or timeout on one slot must NOT poison smaller affordable requests
        bg = client.BudgetGuard(0.05)
        self.assertFalse(bg.wait_and_reserve(0.06, timeout_s=0.05))
        self.assertFalse(bg.halted)
        self.assertTrue(bg.wait_and_reserve(0.03, timeout_s=0.05))
        # Pressure timeout also must NOT permanently halt once in-flight settles lower
        self.assertFalse(bg.wait_and_reserve(0.03, timeout_s=0.03))
        self.assertFalse(bg.halted)
        bg.commit(0.03, 0.01)
        self.assertTrue(bg.wait_and_reserve(0.03, timeout_s=0.05))

        # 2. Honest $0.025 uncapped reserve prevents two $0.020 workers overshooting a $0.03 cap
        state = _MockOpenRouterState()
        state.cost_per_call = 0.020
        srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
                out_dir = Path(td) / "small_cap_honest"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    swarm.main(
                        [
                            "run",
                            "--problem",
                            "Verify $0.03 cap never overshoots to $0.04 under $0.020 actual turn cost.",
                            "--count",
                            "3",
                            "--search",
                            "none",
                            "--concurrency",
                            "3",
                            "--max-cost",
                            "0.03",
                            "--out-dir",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertLessEqual(summary["total_cost_usd"], 0.0301)
                self.assertEqual(summary["ok_count"], 1)
                self.assertEqual(summary["halted_count"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_resume_inherits_plan_cap_preserves_retried_spend_and_unlinks_stale_report(self) -> None:
        state = _MockOpenRouterState()
        state.cost_per_call = 0.020
        srv = socketserver.TCPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-fake"}):
                out_dir = Path(td) / "retry_cap_and_stale"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    swarm.main(
                        [
                            "run",
                            "--problem",
                            "Verify retry spend accumulation and stale markdown cleanup on failed retry.",
                            "--count",
                            "2",
                            "--search",
                            "none",
                            "--concurrency",
                            "1",
                            "--max-cost",
                            "0.06",
                            "--out-dir",
                            str(out_dir),
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                # Force slot 2 meta to look thin + stale report on disk, and lower plan max_cost_usd to 0.04
                # so resuming WITHOUT --max-cost must inherit $0.04, seed $0.04, halt slot 2, keep prior $0.02, and unlink stale md!
                plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
                plan["max_cost_usd"] = 0.04
                (out_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
                meta2_path = sorted((out_dir / "meta").glob("02_*.json"))[0]
                meta2 = json.loads(meta2_path.read_text(encoding="utf-8"))
                meta2["words"] = 10  # flagged thin
                meta2_path.write_text(json.dumps(meta2, indent=2), encoding="utf-8")
                rpt2_path = out_dir / "reports" / f"{meta2_path.stem}.md"
                rpt2_path.write_text("# Old Attempt\nVerdict: CONFIRMED\n", encoding="utf-8")

                calls_before = state.call_count
                with redirect_stdout(buf):
                    swarm.main(
                        [
                            "run",
                            "--resume",
                            str(out_dir),
                            "--retry-thin",
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                # Slot 2 halted immediately under inherited $0.04 cap (0 new API calls)
                self.assertEqual(state.call_count, calls_before)
                # Stale report from attempt 1 MUST be gone!
                self.assertFalse(rpt2_path.exists())
                summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                # Cumulative spend must still reflect BOTH slots' prior $0.02 + $0.02 = $0.04!
                self.assertAlmostEqual(summary["total_cost_usd"], 0.040, places=5)
                meta2_after = json.loads(meta2_path.read_text(encoding="utf-8"))
                self.assertAlmostEqual(meta2_after["prior_attempts_cost_usd"], 0.020, places=5)
                self.assertEqual(meta2_after["status"], "budget_halted")
                pkt = (out_dir / "SYNTHESIS_PACKET.md").read_text(encoding="utf-8")
                self.assertNotIn("# Old Attempt", pkt)

                # Now raise --max-cost to $0.10 and actually re-run slot 2 -> cumulative spend accumulates $0.06 ($0.02 + $0.02 + $0.02)
                with redirect_stdout(buf):
                    swarm.main(
                        [
                            "run",
                            "--resume",
                            str(out_dir),
                            "--max-cost",
                            "0.10",
                            "--api-base",
                            f"http://127.0.0.1:{port}/api/v1",
                        ]
                    )
                summary3 = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
                self.assertAlmostEqual(summary3["total_cost_usd"], 0.060, places=5)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_upstream_http_and_pdf_truncation_never_certified_complete(self) -> None:
        # 1. HTTP download limit truncation via real local HTTP server + patched MAX_FETCH_BYTES
        long_html = ("<html><body><p>" + ("Z" * 1800) + "</p></body></html>").encode("utf-8")

        class LargeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(long_html)

        srv = socketserver.TCPServer(("127.0.0.1", 0), LargeHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(tools, "MAX_FETCH_BYTES", 400), mock.patch.object(
                tools, "validate_public_url", side_effect=lambda u, **kw: u
            ):
                r_http = tools.tool_fetch_url(f"http://127.0.0.1:{port}/big", max_chars=28_000)
            self.assertTrue(r_http["ok"])
            self.assertTrue(r_http["source_truncated"])
            self.assertEqual(r_http["source_truncation_reason"], "http_download_limit")
            self.assertTrue(r_http["truncated"])
            self.assertEqual(r_http["delivered_chars"], r_http["extracted_chars"])
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. PDF page-limit truncation via mock pypdf.PdfReader with >60 pages
        class _FakePage:
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def extract_text(self) -> str:
                return f"Page {self.idx} text."

        class _FakeReader:
            def __init__(self, _bio) -> None:
                self.pages = [_FakePage(i) for i in range(65)]

        fake_pypdf = types.SimpleNamespace(PdfReader=_FakeReader)
        with mock.patch.object(
            tools, "_safe_http_get", return_value=("https://example.org/huge.pdf", "application/pdf", b"%PDF-1.7 fake")
        ), mock.patch.object(tools, "validate_public_url", side_effect=lambda u, **kw: u), mock.patch.dict(
            sys.modules, {"pypdf": fake_pypdf}
        ):
            r_pdf = tools.tool_fetch_url("https://example.org/huge.pdf", max_chars=28_000)
        self.assertTrue(r_pdf["ok"])
        self.assertTrue(r_pdf["source_truncated"])
        self.assertEqual(r_pdf["source_truncation_reason"], "pdf_page_limit")
        self.assertTrue(r_pdf["truncated"])

        # 3. summarize_fetch_records & footer MUST NEVER mark source_truncated docs complete
        rec = {
            "url": r_pdf["canonical_final_url"],
            "canonical_final_url": r_pdf["canonical_final_url"],
            "truncated": r_pdf["truncated"],
            "source_truncated": r_pdf["source_truncated"],
            "source_truncation_reason": r_pdf["source_truncation_reason"],
            "offset": 0,
            "end_offset": r_pdf["extracted_chars"],
            "extracted_chars": r_pdf["extracted_chars"],
            "delivered_chars": r_pdf["delivered_chars"],
            "doc_sha256": r_pdf["doc_sha256"],
        }
        comp, part = client.summarize_fetch_records([rec])
        self.assertEqual(comp, {})
        self.assertIn("https://example.org/huge.pdf", part)
        self.assertTrue(part["https://example.org/huge.pdf"]["source_truncated"])
        self.assertEqual(part["https://example.org/huge.pdf"]["source_truncation_reason"], "pdf_page_limit")

        footer = swarm._build_verified_audit_footer(
            {
                "search_engine": "none",
                "local_tool_calls": [{"tool": "fetch_url", "ok": True}],
                "fetch_records": [rec],
                "unique_source_count": 1,
            }
        )
        self.assertIn("0` fetched in full", footer)
        self.assertIn("1` fetched PARTIALLY (truncated)", footer)
        self.assertIn("source=pdf_page_limit", footer)

    def test_extract_verify_verdict_underline_emphasis_and_beyond_4000_chars(self) -> None:
        self.assertEqual(swarm._extract_verify_verdict("Verdict: __REFUTED__\n"), "REFUTED")
        self.assertEqual(swarm._extract_verify_verdict("- **__Verdict:__** __UNREPLICATED_FRONTIER__\n"), "UNREPLICATED_FRONTIER")
        huge_body = ("Detailed verification evidence line.\n" * 200) + "\n### Final Verdict\nVerdict: __NARROWED__\n"
        self.assertGreater(len(huge_body), 6000)
        self.assertEqual(swarm._extract_verify_verdict(huge_body), "NARROWED")


if __name__ == "__main__":
    unittest.main()
