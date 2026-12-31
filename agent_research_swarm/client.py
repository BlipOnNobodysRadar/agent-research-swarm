"""OpenRouter & OpenAI-compatible HTTP client, web search config, and hard-$ budget guard.

Zero external dependencies (stdlib urllib + threading).
Reads API keys safely inside Python from environment variables, `.env` in the current
working directory or package root, or an optional shared `.env` pointed to by
`AGENT_RESEARCH_SWARM_ENV_FILE` (never prints or persists keys).
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .code_tools import (
    CODE_AUDIT_TOOL_NAMES,
    execute_code_tool,
    get_code_audit_tool_schemas,
)
from .config import REPO_ROOT, resolve_config_value
from .local_server import (
    DEFAULT_GLIMMER15_ALIAS,
    DEFAULT_GLIMMER15_BASE_URL,
    DEFAULT_GLIMMER15_MODEL_PATH,
    DEFAULT_INKLING_ALIAS,
    DEFAULT_INKLING_BASE_URL,
    DEFAULT_INKLING_MODEL_PATH,
    DEFAULT_QWEN38_RIEMANN_ALIAS,
    DEFAULT_QWEN38_RIEMANN_BASE_URL,
    DEFAULT_QWEN38_RIEMANN_MODEL_PATH,
    DEFAULT_QWEN4_35B_ALIAS,
    DEFAULT_QWEN4_35B_BASE_URL,
    DEFAULT_QWEN4_35B_MODEL_PATH,
    is_loopback_base_url,
)
from .tools import (
    DEFAULT_EXA_API_URL,
    DEFAULT_FETCH_MAX_CHARS,
    DEFAULT_TAVILY_API_URL,
    EXA_WEB_SEARCH_SCHEMA,
    LOCAL_SEARCH_WEB_SCHEMA,
    LOCAL_TOOL_SCHEMAS,
    MAX_FETCH_MAX_CHARS,
    MIN_FETCH_MAX_CHARS,
    TAVILY_WEB_SEARCH_SCHEMA,
    execute_local_tool,
    resolve_exa_key,
)

HERE = REPO_ROOT
DEFAULT_OPENROUTER_ENV: Path | None = None
DEFAULT_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"

# Native precision and wider for OpenRouter routing (blocks mxfp4/fp4/fp6/int4 re-quants).
# DeepSeek-V4.1-Flash-1214 ships native FP8 dense/attention + FP4 routed experts (quant_method="fp8").
FULL_PRECISION_QUANTIZATIONS: tuple[str, ...] = ("fp8", "mxfp8", "fp16", "bf16", "fp32")

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "api_base": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "requires_api_key": True,
        "default_model": DEFAULT_MODEL,
        "default_search": "parallel-fast",
        "default_concurrency": 8,
        "default_temperature": 0.4,
        "default_timeout": 120.0,
        "supports_openrouter_tools": True,
        "supports_openai_reasoning_effort": False,
        "flat_plan": False,
        "local_server": False,
    },
    "dl": {
        "api_base": "https://api.dl.new/v1",
        "key_env": "DL_API_KEY",
        "requires_api_key": True,
        "default_model": DEFAULT_MODEL,
        "default_search": "free",
        "default_concurrency": 8,
        "default_temperature": 0.4,
        "default_timeout": 120.0,
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": False,
        "flat_plan": True,
        "local_server": False,
    },
    "inkling": {
        "api_base": DEFAULT_INKLING_BASE_URL,
        "key_env": "",
        "requires_api_key": False,
        "default_model": DEFAULT_INKLING_ALIAS,
        "default_model_path": str(DEFAULT_INKLING_MODEL_PATH),
        "default_search": "free",
        "default_concurrency": 4,
        "default_temperature": 1.0,
        "default_top_p": 1.0,
        "default_top_k": 0,
        "default_min_p": 0.0,
        "default_timeout": 300.0,
        "reasoning_format": "",
        "reasoning_mode": "openai",
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": True,
        "flat_plan": True,
        "local_server": True,
    },
    "qwen38-riemann": {
        "api_base": DEFAULT_QWEN38_RIEMANN_BASE_URL,
        "key_env": "",
        "requires_api_key": False,
        "default_model": DEFAULT_QWEN38_RIEMANN_ALIAS,
        "default_model_path": str(DEFAULT_QWEN38_RIEMANN_MODEL_PATH),
        "default_search": "free",
        "default_concurrency": 4,
        "default_temperature": 0.7,
        "default_top_p": 0.95,
        "default_top_k": 20,
        "default_min_p": 0.0,
        "default_timeout": 600.0,
        "reasoning_format": "deepseek",
        "reasoning_mode": "qwen38",
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": True,
        "flat_plan": True,
        "local_server": True,
    },
    "muse-glimmer": {
        "api_base": DEFAULT_GLIMMER15_BASE_URL,
        "key_env": "",
        "requires_api_key": False,
        "default_model": DEFAULT_GLIMMER15_ALIAS,
        "default_model_path": str(DEFAULT_GLIMMER15_MODEL_PATH),
        "default_search": "free",
        "default_concurrency": 4,
        "default_temperature": 1.0,
        "default_top_p": 0.95,
        "default_top_k": 64,
        "default_min_p": 0.0,
        "default_timeout": 300.0,
        "reasoning_format": "",
        "reasoning_mode": "muse_glimmer",
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": True,
        "flat_plan": True,
        "local_server": True,
    },
    "qwen4-35b": {
        "api_base": DEFAULT_QWEN4_35B_BASE_URL,
        "key_env": "",
        "requires_api_key": False,
        "default_model": DEFAULT_QWEN4_35B_ALIAS,
        "default_model_path": str(DEFAULT_QWEN4_35B_MODEL_PATH),
        "default_search": "free",
        "default_concurrency": 4,
        "default_temperature": 1.0,
        "default_top_p": 0.95,
        "default_top_k": 20,
        "default_min_p": 0.0,
        "default_timeout": 300.0,
        "reasoning_format": "deepseek",
        "reasoning_mode": "qwen4",
        "server_extra_args": ("-ot", "per_layer_token_embd=CPU"),
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": True,
        "flat_plan": True,
        "local_server": True,
    },
    "custom": {
        "api_base": "http://127.0.0.1:8080/v1",
        "key_env": "",
        "requires_api_key": False,
        "default_model": DEFAULT_MODEL,
        "default_search": "free",
        "default_concurrency": 4,
        "default_temperature": 0.4,
        "default_timeout": 180.0,
        "supports_openrouter_tools": False,
        "supports_openai_reasoning_effort": False,
        "flat_plan": False,
        "local_server": False,
    },
}

# Live OpenRouter native-FP8 pricing as of 2026-12-28 (fallback estimator if provider omits usage.cost)
# Note: $0.02/$0.10 PrimaLabs is re-quantized mxfp4; Ornn fp8 floor is $0.02/$0.22 ($0.006 cache).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # model_id: (input_per_1m, output_per_1m, cache_read_per_1m)
    "deepseek/deepseek-v4.1-flash-1214": (0.02, 0.22, 0.006),
    "deepseek/deepseek-v4.1-flash": (0.05, 0.24, 0.018),
    "deepseek/deepseek-v4-pro": (0.86, 1.52, 0.10),
}

# Conservative upper-bound provider pricing used ONLY for pre-call BudgetGuard reservations
# so allow_fallbacks routing to higher-priced hosts cannot silently overshoot --max-cost.
MODEL_RESERVE_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # model_id: (max_input_per_1m, max_output_per_1m)
    "deepseek/deepseek-v4.1-flash-1214": (0.04, 0.30),
    "deepseek/deepseek-v4.1-flash": (0.10, 0.36),
    "deepseek/deepseek-v4-pro": (1.20, 3.20),
}

MODEL_PRICING_ANY_QUANT_PER_1M: dict[str, tuple[float, float, float]] = {
    "deepseek/deepseek-v4.1-flash-1214": (0.02, 0.10, 0.018),
}

SEARCH_MODE_COST_PER_REQ: dict[str, float] = {
    "parallel-fast": 0.001,
    "parallel-turbo": 0.001,
    "exa": 0.007,       # OpenRouter Exa cost ($0.007/req) when EXA_API_KEY is unset; $0 OpenRouter cost when direct Exa is used
    "exa-lite": 0.0,    # Direct Exa Starter credits ($0.004/req in Exa credits, $0 OpenRouter search fee)
    "tavily": 0.0,      # Free tier: 1,000 basic searches/mo, no card (tracked via tavily_search_calls)
    "hybrid": 0.0,      # Split-engine: ~70% direct Exa auto + ~30% $0 CPU-only local-search (auto local failover)
    "local": 0.0,       # Standalone CPU-only local-search ($0/query, ONNX MiniLM-L12 + BGE hybrid index)
    "local-hybrid": 0.0,# Local-search $0 first; escalates sparse/low-confidence/hard-fail queries to Exa/Tavily
    "free": 0.0,
    "none": 0.0,
}

EXA_DIRECT_CREDIT_COST_PER_REQ: dict[str, float] = {
    "exa": 0.007,
    "exa-lite": 0.004,
    "hybrid": 0.007,
    "local-hybrid": 0.007,
}

OPENROUTER_ONLY_SEARCH_MODES = frozenset({"parallel-fast", "parallel-turbo"})
VALID_SEARCH_MODES = tuple(SEARCH_MODE_COST_PER_REQ.keys())


def _read_dotenv_key(env_path: Path, key_name: str) -> str | None:
    if not env_path.is_file():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return None
    return None


def resolve_api_key(key_env: str = "OPENROUTER_API_KEY") -> str:
    """Resolve an API key from env or local .env files without ever logging its value."""
    key = resolve_config_value(
        key_env,
        package_root=HERE,
        extra_env_file=DEFAULT_OPENROUTER_ENV,
        include_cwd=(HERE == REPO_ROOT),
    )
    if not key:
        raise RuntimeError(
            f"{key_env} not found in environment, ./.env, {HERE / '.env'}, or AGENT_RESEARCH_SWARM_ENV_FILE."
        )
    return key.strip()


def has_api_key(key_env: str) -> bool:
    """Return True if an API key is configured in env or local .env files (never exposes value)."""
    if not key_env:
        return False
    try:
        resolve_api_key(key_env)
        return True
    except RuntimeError:
        return False


def resolve_provider_api_key(
    provider: str,
    api_base: str,
    key_env: str,
    *,
    key_env_explicit: bool = False,
) -> str:
    """Resolve bearer key for a provider; local loopback endpoints default to 'local' without requiring a secret."""
    if key_env_explicit and key_env:
        return resolve_api_key(key_env)
    p = (provider or "openrouter").lower().strip()
    preset = PROVIDER_PRESETS.get(p)
    if preset is not None and not preset.get("requires_api_key", True):
        if key_env and has_api_key(key_env):
            return resolve_api_key(key_env)
        return "local"
    if p == "custom" and is_loopback_base_url(api_base) and not key_env_explicit:
        if key_env and has_api_key(key_env):
            return resolve_api_key(key_env)
        return "local"
    return resolve_api_key(key_env or "OPENROUTER_API_KEY")


def build_openrouter_provider_prefs(
    *,
    full_precision: bool = True,
    quantizations: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any] | None:
    """Build OpenRouter's `provider` routing filter (native FP8+ by default to block mxfp4/fp4 re-quants)."""
    if quantizations is not None:
        q_list = [str(q).strip().lower() for q in quantizations if str(q).strip()]
        if not q_list:
            return None
        return {"quantizations": q_list, "allow_fallbacks": True}
    if full_precision:
        return {"quantizations": list(FULL_PRECISION_QUANTIZATIONS), "allow_fallbacks": True}
    return None


def resolve_openrouter_key() -> str:
    """Resolve OPENROUTER_API_KEY without ever logging or exposing its value."""
    return resolve_api_key("OPENROUTER_API_KEY")


def build_web_search_tool(search_mode: str, *, max_searches: int = 6, max_results: int = 8) -> dict[str, Any] | None:
    """Build the OpenRouter `openrouter:web_search` server tool payload for the given mode."""
    mode = search_mode.lower().strip()
    if mode not in VALID_SEARCH_MODES:
        raise ValueError(f"Unsupported search mode {search_mode!r}; choose from {VALID_SEARCH_MODES}")
    if mode in {"exa-lite", "tavily", "hybrid", "local", "local-hybrid", "free", "none"}:
        return None

    per_call = max(1, min(int(max_results), 10))  # <=10 keeps Parallel at flat $0.001/req
    total_cap = max(per_call, min(int(max_searches) * per_call, 60))

    if mode == "parallel-fast":
        return {
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "parallel",
                "mode": "fast",
                "search_context_size": "medium",
                "max_results": per_call,
                "max_total_results": total_cap,
            },
        }
    if mode == "parallel-turbo":
        return {
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "parallel",
                "mode": "turbo",
                "search_context_size": "medium",
                "max_results": per_call,
                "max_total_results": total_cap,
            },
        }
    if mode == "exa":
        return {
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "exa",
                "search_context_size": "medium",
                "max_results": per_call,
                "max_total_results": total_cap,
            },
        }
    return None


def estimate_run_cost(
    *,
    count: int,
    model: str = DEFAULT_MODEL,
    search_mode: str = "parallel-fast",
    max_searches: int = 6,
    full_precision: bool = True,
    direct_exa: bool = False,
    hybrid_exa_slots: int | None = None,
) -> dict[str, float]:
    """Return low / typical / high USD estimates for a swarm run (offline, $0)."""
    if not full_precision and model in MODEL_PRICING_ANY_QUANT_PER_1M:
        in_rate, out_rate, _ = MODEL_PRICING_ANY_QUANT_PER_1M[model]
    else:
        in_rate, out_rate, _ = MODEL_PRICING_PER_1M.get(model, (0.05, 0.24, 0.018))
    if direct_exa and search_mode in {"exa", "exa-lite", "hybrid", "local-hybrid"}:
        search_rate = 0.0
    else:
        search_rate = SEARCH_MODE_COST_PER_REQ.get(search_mode, 0.0)
    exa_credit_rate = (
        EXA_DIRECT_CREDIT_COST_PER_REQ.get(search_mode, 0.0)
        if (direct_exa or search_mode in {"exa-lite", "hybrid"})
        else 0.0
    )
    if search_mode in {"hybrid", "local-hybrid"}:
        if hybrid_exa_slots is not None:
            exa_slot_count = max(0, int(hybrid_exa_slots))
        elif search_mode == "hybrid":
            exa_slot_count = max(1, round(count * 0.70))
        else:
            exa_slot_count = count if direct_exa else 0
    else:
        exa_slot_count = count

    # Per researcher token assumptions: low (60K in / 4K out), typical (140K in / 8K out), high (250K in / 12K out)
    low_tok = (60_000 / 1e6) * in_rate + (4_000 / 1e6) * out_rate
    typ_tok = (140_000 / 1e6) * in_rate + (8_000 / 1e6) * out_rate
    hi_tok = (250_000 / 1e6) * in_rate + (12_000 / 1e6) * out_rate

    eff_max_searches = max(0, int(max_searches))
    if eff_max_searches <= 0:
        low_search = typ_search = hi_search = 0.0
        low_exa = typ_exa = hi_exa = 0.0
    else:
        low_search = max(1, eff_max_searches // 2) * search_rate if search_rate > 0 else 0.0
        typ_search = max(1, round(eff_max_searches * 0.85)) * search_rate if search_rate > 0 else 0.0
        hi_search = eff_max_searches * search_rate if search_rate > 0 else 0.0

        low_exa = max(1, eff_max_searches // 2) * exa_credit_rate if exa_credit_rate > 0 else 0.0
        typ_exa = max(1, round(eff_max_searches * 0.85)) * exa_credit_rate if exa_credit_rate > 0 else 0.0
        hi_exa = eff_max_searches * exa_credit_rate if exa_credit_rate > 0 else 0.0

    return {
        "tokens_low": round(count * low_tok, 4),
        "tokens_typical": round(count * typ_tok, 4),
        "tokens_high": round(count * hi_tok, 4),
        "search_low": round(count * low_search, 4),
        "search_typical": round(count * typ_search, 4),
        "search_high": round(count * hi_search, 4),
        "exa_credits_low": round(exa_slot_count * low_exa, 4),
        "exa_credits_typical": round(exa_slot_count * typ_exa, 4),
        "exa_credits_high": round(exa_slot_count * hi_exa, 4),
        "total_low": round(count * (low_tok + low_search), 4),
        "total_typical": round(count * (typ_tok + typ_search), 4),
        "total_high": round(count * (hi_tok + hi_search), 4),
    }


def check_openrouter_balance(*, api_base: str = DEFAULT_API_BASE, api_key: str | None = None, timeout: float = 15.0) -> dict[str, Any]:
    """Free ($0) check of OpenRouter key limits and remaining credits."""
    key = api_key or resolve_openrouter_key()
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "User-Agent": "AgentResearchSwarm/1.0",
    }
    out: dict[str, Any] = {}
    for endpoint, slot in (("credits", "credits"), ("key", "key")):
        req = urllib.request.Request(f"{api_base.rstrip('/')}/{endpoint}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                out[slot] = data.get("data", data)
        except urllib.error.HTTPError as exc:
            out[f"{slot}_error"] = f"HTTP {exc.code}"
        except Exception as exc:
            out[f"{slot}_error"] = f"{type(exc).__name__}: {exc}"

    credits_obj = out.get("credits") or {}
    key_obj = out.get("key") or {}
    remaining = None
    if isinstance(credits_obj, dict) and "total_credits" in credits_obj and "total_usage" in credits_obj:
        try:
            remaining = round(float(credits_obj["total_credits"]) - float(credits_obj["total_usage"]), 6)
        except (TypeError, ValueError):
            remaining = None
    if remaining is None and isinstance(key_obj, dict) and key_obj.get("limit_remaining") is not None:
        try:
            remaining = round(float(key_obj["limit_remaining"]), 6)
        except (TypeError, ValueError):
            remaining = None
    out["remaining_usd"] = remaining
    return out


# ---------------------------------------------------------------------------
# Thread-safe hard dollar budget circuit breaker
# ---------------------------------------------------------------------------
class BudgetGuard:
    """Thread-safe shared USD cap with in-flight reservations to prevent concurrent overshoot."""

    def __init__(self, max_cost_usd: float, initial_spent_usd: float = 0.0) -> None:
        self.max_cost_usd = max(0.0, float(max_cost_usd))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._spent_usd = max(0.0, float(initial_spent_usd))
        self._reserved_usd = 0.0
        self._halted = self._spent_usd >= self.max_cost_usd - 1e-12

    def try_reserve(self, estimated_turn_usd: float = 0.002) -> bool:
        est = max(0.0, float(estimated_turn_usd))
        with self._cond:
            if self._halted or self._spent_usd >= self.max_cost_usd - 1e-12:
                self._halted = True
                return False
            if self._spent_usd + self._reserved_usd + est > self.max_cost_usd + 1e-12:
                return False
            self._reserved_usd += est
            return True

    def wait_and_reserve(self, estimated_turn_usd: float = 0.002, timeout_s: float = 120.0) -> bool:
        est = max(0.0, float(estimated_turn_usd))
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while True:
                if self._halted or self._spent_usd >= self.max_cost_usd - 1e-12:
                    self._halted = True
                    self._cond.notify_all()
                    return False
                if self._spent_usd + self._reserved_usd + est <= self.max_cost_usd + 1e-12:
                    self._reserved_usd += est
                    return True
                # If no in-flight reservation could possibly free enough headroom for `est`,
                # reject ONLY this oversized request without poisoning smaller concurrent slots.
                if self._reserved_usd <= 0.0 or self._spent_usd + est > self.max_cost_usd + 1e-12:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)

    def commit(self, reserved_usd: float, actual_usd: float) -> None:
        with self._cond:
            self._reserved_usd = max(0.0, self._reserved_usd - max(0.0, float(reserved_usd)))
            self._spent_usd += max(0.0, float(actual_usd))
            if self._spent_usd >= self.max_cost_usd - 1e-12:
                self._halted = True
            self._cond.notify_all()

    def release(self, reserved_usd: float) -> None:
        with self._cond:
            self._reserved_usd = max(0.0, self._reserved_usd - max(0.0, float(reserved_usd)))
            self._cond.notify_all()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved_usd

    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted


# ---------------------------------------------------------------------------
# Silent truncation detector (catches finish_reason=stop mid-sentence cutoffs)
# ---------------------------------------------------------------------------
AUDIT_FOOTER_MARKER = "<!-- VERIFIED_AUDIT_FOOTER_START -->"

_SECTION_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("s3", re.compile(r"^\s*#{1,4}\s*(?:3[\.\):]|contrarian|missing\s+cases)", re.IGNORECASE | re.MULTILINE)),
    ("s4", re.compile(r"^\s*#{1,4}\s*(?:4[\.\):]|smallest\s+decisive|decisive\s+experiment)", re.IGNORECASE | re.MULTILINE)),
    ("s5", re.compile(r"^\s*#{1,4}\s*(?:5[\.\):]|search\s*&?\s*source|audit\s+trail)", re.IGNORECASE | re.MULTILINE)),
)

_AUDIT_SECTION_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("s3", re.compile(r"^\s*#{1,4}\s*(?:3[\.\):]|high[\-\s]*roi\s+improvements?|improvements?\s*&?\s*simplif)", re.IGNORECASE | re.MULTILINE)),
    ("s4", re.compile(r"^\s*#{1,4}\s*(?:4[\.\):]|test\s+gaps?|silent[\-\s]*green|blindspots?)", re.IGNORECASE | re.MULTILINE)),
    ("s5", re.compile(r"^\s*#{1,4}\s*(?:5[\.\):]|files?\s*&?\s*line|audit\s+trail|inspected)", re.IGNORECASE | re.MULTILINE)),
)

_DANGLING_TAIL_WORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "for", "with", "from", "by",
        "and", "or", "but", "that", "which", "who", "as", "is", "are",
        "was", "were", "be", "been", "being", "into", "onto", "upon",
        "using", "utilizing", "via", "without", "within", "between",
        "through", "under", "over", "against", "across", "during", "before",
        "after", "if", "when", "while", "where", "because", "whether",
    }
)


def detect_report_truncation(report_md: str, *, report_kind: str = "research") -> list[str]:
    """Detect silent mid-sentence/missing-section truncation even when finish_reason='stop'."""
    text = (report_md or "").split(AUDIT_FOOTER_MARKER, 1)[0].strip()
    if not text:
        return []

    signals: list[str] = []

    # 1. Unclosed fenced code block
    fence_count = len(re.findall(r"^\s*```", text, re.MULTILINE))
    if fence_count % 2 == 1:
        signals.append("truncated_unclosed_code_fence")

    # 2. Missing required tail sections (only enforce on substantial reports >= 150 words)
    words = text.split()
    if len(words) >= 150:
        checks = _AUDIT_SECTION_CHECKS if (report_kind or "").lower() == "audit" else _SECTION_CHECKS
        missing = [label for label, pat in checks if not pat.search(text)]
        if len(missing) >= 2:
            signals.append(f"missing_sections({','.join(missing)})")

    # 3. Inspect final non-empty prose line for mid-sentence cutoff
    non_empty = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if non_empty:
        last_raw = non_empty[-1].strip()
        # Strip horizontal rule lines above end if present
        while len(non_empty) > 1 and re.match(r"^[-*_]{3,}$", last_raw):
            non_empty.pop()
            last_raw = non_empty[-1].strip()

        is_table = last_raw.startswith("|") or last_raw.endswith("|")
        is_fence = last_raw.startswith("```")
        is_heading = last_raw.startswith("#")
        if not is_fence and not is_table:
            if last_raw.count("`") % 2 == 1:
                signals.append("truncated_unclosed_backtick")
            elif re.search(r"\[[^\]]*\]\([^)]*$", last_raw) or last_raw.endswith(("(", "[", "{")):
                signals.append("truncated_dangling_syntax")
            elif not is_heading:
                cleaned = last_raw.rstrip("*_ ")
                # Ignore lines ending in URLs or standard terminal punctuation
                ends_url = bool(re.search(r"https?://\S+$", cleaned))
                ends_terminal = bool(cleaned) and cleaned[-1] in ".!?:)]}\"'`>—–"
                if cleaned and not ends_url and not ends_terminal:
                    tail_tokens = re.findall(r"[A-Za-z]+", cleaned)
                    # Flag if it ends on a dangling connector/preposition or a long sentence (>=12 words) with no stop
                    if tail_tokens and tail_tokens[-1].lower() in _DANGLING_TAIL_WORDS:
                        signals.append("truncated_mid_sentence")
                    elif len(cleaned.split()) >= 14 and not re.match(r"^(?:[-*+]|\d+\.)\s+", last_raw):
                        signals.append("truncated_no_terminal_punct")

    return signals


def dedup_urls(urls: list[str]) -> list[str]:
    """Deduplicate URLs, collapsing http:// -> https:// redirect pairs to the https:// form."""
    by_key: dict[str, str] = {}
    for raw in urls:
        u = str(raw or "").strip()
        if not u:
            continue
        low = u.lower()
        if low.startswith("http://"):
            key = "https://" + u[7:]
            if key not in by_key:
                by_key[key] = u
        elif low.startswith("https://"):
            key = "https://" + u[8:]
            by_key[key] = u
        else:
            by_key.setdefault(u, u)
    return sorted(by_key.values())


def _merge_char_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) character intervals."""
    clean = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not clean:
        return []
    merged: list[tuple[int, int]] = [clean[0]]
    for start, end in clean[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def summarize_fetch_records(
    fetch_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Aggregate chunked fetch_url records by (canonical_final_url, doc_sha256).

    A document is certified complete ('fetched in full') iff its merged
    [offset, end_offset) intervals contiguously cover [0, extracted_chars)
    (or legacy `not truncated` when offsets are absent).
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in fetch_records:
        if not isinstance(rec, dict):
            continue
        raw_u = str(rec.get("canonical_final_url") or rec.get("url") or "").strip()
        if not raw_u:
            continue
        canon_u = dedup_urls([raw_u])[0]
        sha = str(rec.get("doc_sha256") or "").strip()
        grouped.setdefault((canon_u, sha), []).append(rec)

    complete_by_url: dict[str, dict[str, Any]] = {}
    partial_by_url: dict[str, dict[str, Any]] = {}

    for (canon_u, sha), recs in grouped.items():
        ext_chars = max(int(r.get("extracted_chars") or r.get("total_chars") or 0) for r in recs)
        intervals: list[tuple[int, int]] = []
        legacy_full = False
        for r in recs:
            r_ext = int(r.get("extracted_chars") or r.get("total_chars") or ext_chars or 0)
            if "offset" in r and "end_offset" in r:
                s = max(0, int(r.get("offset") or 0))
                e = int(r.get("end_offset") or 0)
                if ext_chars > 0:
                    e = min(ext_chars, e)
                if e > s:
                    intervals.append((s, e))
            elif not r.get("truncated"):
                legacy_full = True
                if r_ext > 0:
                    intervals.append((0, r_ext))
            else:
                d_c = int(r.get("delivered_chars") or 0)
                if d_c > 0:
                    intervals.append((0, min(ext_chars, d_c) if ext_chars > 0 else d_c))

        merged = _merge_char_intervals(intervals)
        covered_chars = sum(e - s for s, e in merged)
        source_truncated = any(bool(r.get("source_truncated")) for r in recs)
        trunc_reasons = sorted(
            {
                str(r.get("source_truncation_reason") or "").strip()
                for r in recs
                if r.get("source_truncated") and r.get("source_truncation_reason")
            }
        )
        if source_truncated:
            is_complete = False
        elif ext_chars > 0:
            is_complete = len(merged) == 1 and merged[0][0] == 0 and merged[0][1] >= ext_chars
        else:
            is_complete = legacy_full or any(not r.get("truncated") for r in recs)

        summary_rec: dict[str, Any] = {
            "url": canon_u,
            "canonical_final_url": canon_u,
            "doc_sha256": sha,
            "extracted_chars": ext_chars,
            "covered_chars": covered_chars,
            "delivered_chars": covered_chars,
            "intervals": [[s, e] for s, e in merged],
            "truncated": not is_complete,
        }
        if source_truncated:
            summary_rec["source_truncated"] = True
            summary_rec["source_truncation_reason"] = "+".join(trunc_reasons) if trunc_reasons else "upstream_limit"
        if is_complete:
            prev = complete_by_url.get(canon_u)
            if prev is None or ext_chars > int(prev.get("extracted_chars") or 0):
                complete_by_url[canon_u] = summary_rec
        else:
            prev = partial_by_url.get(canon_u)
            if prev is None or covered_chars > int(prev.get("covered_chars") or 0):
                partial_by_url[canon_u] = summary_rec

    for cu in complete_by_url:
        partial_by_url.pop(cu, None)

    return complete_by_url, partial_by_url


def summarize_code_read_records(
    read_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Aggregate chunked `read_code_file` records by (rel_path, file_sha256).

    A source file is certified read in full iff its merged 1-indexed inclusive
    line ranges contiguously cover [1, total_lines] (or total_lines == 0).
    """
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in read_records:
        if not isinstance(rec, dict):
            continue
        rel_p = str(rec.get("path") or "").replace("\\", "/").strip("/")
        if not rel_p:
            continue
        sha = str(rec.get("file_sha256") or "").strip()
        grouped.setdefault((rel_p, sha), []).append(rec)

    complete_by_path: dict[str, dict[str, Any]] = {}
    partial_by_path: dict[str, dict[str, Any]] = {}

    for (rel_p, sha), recs in grouped.items():
        total_lines = max(int(r.get("total_lines") or 0) for r in recs)
        intervals: list[tuple[int, int]] = []
        for r in recs:
            s_ln = max(1, int(r.get("start_line") or 1))
            e_ln = int(r.get("end_line") or 0)
            if total_lines > 0:
                e_ln = min(total_lines, e_ln)
            if e_ln >= s_ln:
                # Half-open [s_ln, e_ln + 1) so adjacent chunks like 1..250 and 251..400 merge cleanly
                intervals.append((s_ln, e_ln + 1))

        merged = _merge_char_intervals(intervals)
        covered_lines = sum(e - s for s, e in merged)
        ranges = [[s, e - 1] for s, e in merged]
        if total_lines == 0:
            is_complete = True
        else:
            is_complete = len(merged) == 1 and merged[0][0] == 1 and merged[0][1] >= total_lines + 1

        summary_rec: dict[str, Any] = {
            "path": rel_p,
            "file_sha256": sha,
            "total_lines": total_lines,
            "covered_lines": covered_lines,
            "ranges": ranges,
            "truncated": not is_complete,
        }
        if is_complete:
            prev = complete_by_path.get(rel_p)
            if prev is None or total_lines >= int(prev.get("total_lines") or 0):
                complete_by_path[rel_p] = summary_rec
        else:
            prev = partial_by_path.get(rel_p)
            if prev is None or covered_lines > int(prev.get("covered_lines") or 0):
                partial_by_path[rel_p] = summary_rec

    for cp in complete_by_path:
        partial_by_path.pop(cp, None)

    return complete_by_path, partial_by_path


# ---------------------------------------------------------------------------
# Researcher execution loop
# ---------------------------------------------------------------------------
@dataclass
class ResearcherResult:
    slot: int
    slug: str
    title: str
    kind: str
    status: str  # "ok" | "budget_halted" | "yielded" | "error"
    report_md: str = ""
    error: str = ""
    duration_s: float = 0.0
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    reasoning_chars: int = 0
    tok_per_s_samples: list[float] = field(default_factory=list)
    local_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    fetched_urls: list[str] = field(default_factory=list)
    fetch_records: list[dict[str, Any]] = field(default_factory=list)
    code_read_records: list[dict[str, Any]] = field(default_factory=list)
    code_searched_files: list[str] = field(default_factory=list)
    citation_urls: list[str] = field(default_factory=list)
    source_dates: dict[str, str] = field(default_factory=dict)
    fallback_mode: str = ""
    finish_reason: str = ""
    routed_providers: list[str] = field(default_factory=list)
    tavily_search_calls: int = 0
    exa_search_calls: int = 0
    exa_cost_usd: float = 0.0
    local_search_calls: int = 0
    provider: str = "openrouter"
    model: str = DEFAULT_MODEL
    search_engine: str = ""
    run_kind: str = "research"

    def to_meta_dict(self) -> dict[str, Any]:
        words = len(self.report_md.split()) if self.report_md else 0
        complete_by_url, partial_by_url = summarize_fetch_records(self.fetch_records)
        fetched = dedup_urls(list(complete_by_url.keys()) + self.fetched_urls)
        fetched_set = set(fetched)
        partial_fetched = [u for u in dedup_urls(list(partial_by_url.keys())) if u not in fetched_set]
        cited = dedup_urls(self.citation_urls)
        all_sources = dedup_urls(fetched + partial_fetched + cited)
        uncached_prompt = max(0, self.prompt_tokens - self.cached_tokens)
        dl_counted_tokens = round(self.cached_tokens * 0.02 + uncached_prompt + self.completion_tokens)
        avg_tps = (
            round(sum(self.tok_per_s_samples) / len(self.tok_per_s_samples), 2)
            if self.tok_per_s_samples
            else 0.0
        )
        trunc_signals = (
            detect_report_truncation(self.report_md, report_kind=self.run_kind)
            if self.status == "ok" and self.report_md
            else []
        )
        meta: dict[str, Any] = {
            "slot": self.slot,
            "slug": self.slug,
            "title": self.title,
            "kind": self.kind,
            "run_kind": self.run_kind,
            "status": self.status,
            "error": self.error,
            "provider": self.provider,
            "search_engine": self.search_engine,
            "routed_providers": list(self.routed_providers),
            "model": self.model,
            "fallback_mode": self.fallback_mode,
            "finish_reason": self.finish_reason,
            "truncation_signals": trunc_signals,
            "duration_s": round(self.duration_s, 2),
            "turns": self.turns,
            "words": words,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "dl_counted_tokens": dl_counted_tokens,
            "reasoning_chars": self.reasoning_chars,
            "avg_tok_per_s": avg_tps,
            "tavily_search_calls": self.tavily_search_calls,
            "exa_search_calls": self.exa_search_calls,
            "exa_cost_usd": round(self.exa_cost_usd, 6),
            "local_search_calls": self.local_search_calls,
            "cost_usd": round(self.cost_usd, 6),
            "local_tool_call_count": len(self.local_tool_calls),
            "local_tool_calls": self.local_tool_calls,
            "fetched_urls": fetched,
            "complete_fetched_urls": fetched,
            "partial_fetched_urls": partial_fetched,
            "fetch_records": list(self.fetch_records),
            "citation_urls": cited,
            "source_dates": dict(sorted(self.source_dates.items())),
            "unique_source_count": len(all_sources),
        }
        if self.run_kind == "audit" or self.code_read_records or self.code_searched_files:
            complete_files, partial_files = summarize_code_read_records(self.code_read_records)
            all_read = sorted(set(complete_files.keys()) | set(partial_files.keys()))
            meta["files_read"] = all_read
            meta["complete_files_read"] = sorted(complete_files.keys())
            meta["partial_files_read"] = sorted(partial_files.keys())
            meta["code_read_records"] = list(self.code_read_records)
            meta["code_searched_files"] = sorted(set(self.code_searched_files))
            meta["unique_files_read_count"] = len(all_read)
        return meta


def _extract_annotations_urls(message: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    for ann in message.get("annotations") or []:
        if not isinstance(ann, dict):
            continue
        if ann.get("type") == "url_citation":
            uc = ann.get("url_citation") or {}
            u = uc.get("url")
            if isinstance(u, str) and u.startswith(("http://", "https://")):
                urls.append(u)
        elif isinstance(ann.get("url"), str) and ann["url"].startswith(("http://", "https://")):
            urls.append(ann["url"])
    return urls


def _extract_cost_and_tokens(resp_json: dict[str, Any], model: str, *, flat_plan: bool = False) -> tuple[int, int, int, float]:
    usage = resp_json.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)

    if flat_plan:
        return pt, ct, cached, 0.0

    raw_cost = usage.get("cost")
    if raw_cost is not None:
        try:
            return pt, ct, cached, max(0.0, float(raw_cost))
        except (TypeError, ValueError):
            pass

    # Fallback local cost computation when provider omits usage.cost
    in_rate, out_rate, cache_rate = MODEL_PRICING_PER_1M.get(model, (0.05, 0.24, 0.018))
    uncached = max(0, pt - cached)
    est = (uncached / 1e6) * in_rate + (cached / 1e6) * cache_rate + (ct / 1e6) * out_rate
    return pt, ct, cached, est


_LOCAL_CTX_OVERFLOW_LOCK = threading.Lock()
_CTX_OVERFLOW_PATTERNS: tuple[str, ...] = (
    "context size has been exceeded",
    "exceed_context_size",
    "exceeds the available context",
    "kv cache is full",
    "insufficient kv",
)
RUNAWAY_TIMEOUT_NO_RETRY_MIN_ELAPSED_S = 60.0
RUNAWAY_TIMEOUT_NO_RETRY_THRESHOLD_S = 180.0


def _classify_context_overflow(err_body: str) -> tuple[bool, bool]:
    """Return (is_context_overflow, is_fatal_single_prompt_exceeds_ctx)."""
    low = (err_body or "").lower()
    is_overflow = any(pat in low for pat in _CTX_OVERFLOW_PATTERNS)
    parsed: dict[str, Any] | None = None
    try:
        obj = json.loads(err_body)
        if isinstance(obj, dict):
            err_obj = obj.get("error")
            parsed = err_obj if isinstance(err_obj, dict) else obj
    except Exception:
        parsed = None

    if parsed is not None:
        err_type = str(parsed.get("type") or "").lower()
        if "exceed_context_size" in err_type:
            is_overflow = True
        if is_overflow:
            try:
                n_prompt = int(parsed.get("n_prompt_tokens") or 0)
                n_ctx = int(parsed.get("n_ctx") or 0)
                if n_prompt > 0 and n_ctx > 0 and n_prompt > n_ctx:
                    return True, True
            except (TypeError, ValueError):
                pass
    return is_overflow, False


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True
    return "timed out" in str(exc).lower()


def _post_chat_completion(
    *,
    api_base: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float = 120.0,
    max_retries: int = 3,
    ctx_overflow_retries: int = 4,
    ctx_overflow_backoff_s: float = 4.0,
    yield_check: Callable[[], tuple[bool, str]] | None = None,
) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "HTTP-Referer": "https://github.com/BlipOnNobodysRadar/agent-research-swarm",
        "X-Title": "Agent Research Swarm",
        "User-Agent": "AgentResearchSwarm/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    is_local = is_loopback_base_url(api_base)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_local else None
    label = api_base if is_local else "API"

    last_exc: Exception | None = None
    attempt = 0
    ctx_attempts = 0
    while True:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        req_t0 = time.monotonic()
        try:
            cm = opener.open(req, timeout=timeout) if opener is not None else urllib.request.urlopen(req, timeout=timeout)
            with cm as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:600]
            except Exception:
                pass

            is_ctx_overflow, is_fatal_single_ctx = _classify_context_overflow(err_body)
            if is_ctx_overflow:
                if is_fatal_single_ctx or not is_local or ctx_attempts >= ctx_overflow_retries:
                    raise RuntimeError(f"{label} HTTP {exc.code}: {err_body}") from exc
                if yield_check is not None:
                    should_y, y_msg = yield_check()
                    if should_y:
                        raise RuntimeError(
                            f"{label} HTTP {exc.code} (yielded instead of retrying KV overflow: {y_msg}): {err_body}"
                        ) from exc
                # Serialize retries across concurrent local slots so sibling turns can drain and release
                # shared --kv-unified cells instead of lockstep-slamming the same 500 wall.
                with _LOCAL_CTX_OVERFLOW_LOCK:
                    if yield_check is not None:
                        should_y, y_msg = yield_check()
                        if should_y:
                            raise RuntimeError(
                                f"{label} HTTP {exc.code} (yielded during KV backoff: {y_msg}): {err_body}"
                            ) from exc
                    backoff = min(
                        30.0,
                        ctx_overflow_backoff_s * (1.0 + 0.5 * ctx_attempts) + random.uniform(0.3, 1.2),
                    )
                    time.sleep(backoff)
                ctx_attempts += 1
                last_exc = RuntimeError(f"HTTP {exc.code}: {err_body}")
                continue

            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                backoff = min(20.0, (1.5 ** attempt) + random.uniform(0.2, 0.9))
                time.sleep(backoff)
                attempt += 1
                last_exc = RuntimeError(f"HTTP {exc.code}: {err_body}")
                continue
            raise RuntimeError(f"{label} HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            elapsed = time.monotonic() - req_t0
            if _is_timeout_exception(exc) and (
                elapsed >= min(RUNAWAY_TIMEOUT_NO_RETRY_MIN_ELAPSED_S, timeout * 0.5)
                or timeout >= RUNAWAY_TIMEOUT_NO_RETRY_THRESHOLD_S
            ):
                raise RuntimeError(
                    f"{label} request timed out after {elapsed:.1f}s "
                    f"(timeout={timeout:g}s; skipping blind retry on runaway turn): {exc}"
                ) from exc
            if attempt < max_retries:
                time.sleep(min(15.0, (1.5 ** attempt) + random.uniform(0.2, 0.8)))
                attempt += 1
                last_exc = exc
                continue
            raise RuntimeError(f"Network error calling {label}: {exc}") from exc

    raise RuntimeError(f"{label} request failed after retries: {last_exc}")


def run_single_researcher(
    *,
    slot: int,
    slug: str,
    title: str,
    kind: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    budget: BudgetGuard,
    provider: str = "openrouter",
    model: str = DEFAULT_MODEL,
    search_mode: str = "parallel-fast",
    max_searches: int = 6,
    max_turns: int = 8,
    fetch_max_chars: int = DEFAULT_FETCH_MAX_CHARS,
    reasoning_effort: str = "medium",
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    full_precision: bool = True,
    provider_prefs: dict[str, Any] | None = None,
    api_base: str = DEFAULT_API_BASE,
    timeout: float = 120.0,
    tavily_api_key: str | None = None,
    tavily_api_url: str = DEFAULT_TAVILY_API_URL,
    exa_api_key: str | None = None,
    exa_api_url: str = DEFAULT_EXA_API_URL,
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    yield_check: Callable[[], tuple[bool, str]] | None = None,
    run_kind: str = "research",
    code_context: Any | None = None,
) -> ResearcherResult:
    """Execute one independent multi-turn researcher agent under the shared USD budget cap."""
    t0 = time.monotonic()
    exec_fn = tool_executor or execute_local_tool
    eff_fetch_max_chars = max(MIN_FETCH_MAX_CHARS, min(int(fetch_max_chars or DEFAULT_FETCH_MAX_CHARS), MAX_FETCH_MAX_CHARS))
    provider_norm = provider.lower().strip()
    preset = PROVIDER_PRESETS.get(provider_norm, {})
    is_openrouter = provider_norm == "openrouter"
    is_local_preset = bool(preset.get("local_server", False))
    is_local_loopback = (
        is_local_preset or provider_norm == "custom"
    ) and is_loopback_base_url(api_base)
    is_flat_plan = (
        bool(preset.get("flat_plan", False)) and not is_local_preset
    ) or is_local_loopback
    supports_openai_reasoning = bool(preset.get("supports_openai_reasoning_effort", False))
    reasoning_mode = str(preset.get("reasoning_mode", "openai" if supports_openai_reasoning else "")).lower()
    eff_temp = float(preset.get("default_temperature", 0.4)) if temperature is None else float(temperature)
    preset_top_p = preset.get("default_top_p")
    eff_top_p = (float(preset_top_p) if preset_top_p is not None else None) if top_p is None else float(top_p)
    eff_provider_prefs = (
        dict(provider_prefs)
        if (is_openrouter and provider_prefs is not None)
        else (build_openrouter_provider_prefs(full_precision=full_precision) if is_openrouter else None)
    )
    mode_norm = search_mode.lower().strip()
    res = ResearcherResult(
        slot=slot,
        slug=slug,
        title=title,
        kind=kind,
        status="ok",
        provider=provider,
        model=model,
        search_engine=mode_norm,
        run_kind=run_kind,
    )
    use_local_search = mode_norm in {"local", "local-hybrid"}
    use_tavily = mode_norm == "tavily"
    resolved_exa_key = exa_api_key if exa_api_key is not None else resolve_exa_key()
    use_direct_exa = (mode_norm == "exa-lite") or (mode_norm == "exa" and (bool(resolved_exa_key) or not is_openrouter))
    allow_web_search_tool = max_searches is None or max_searches > 0
    web_search_client_enabled = allow_web_search_tool and (use_local_search or use_direct_exa or use_tavily)
    web_tool = (
        None
        if (not allow_web_search_tool or use_local_search or use_direct_exa or use_tavily or not is_openrouter)
        else build_web_search_tool(mode_norm, max_searches=max_searches)
    )
    include_local = mode_norm != "none"
    tools: list[dict[str, Any]] = []
    allowed_client_tools: set[str] = set()
    if code_context is not None:
        tools.extend(get_code_audit_tool_schemas(code_context))
        allowed_client_tools.update(CODE_AUDIT_TOOL_NAMES)
    if web_tool is not None:
        tools.append(web_tool)
    if web_search_client_enabled:
        allowed_client_tools.add("web_search")
        if use_local_search:
            tools.append(LOCAL_SEARCH_WEB_SCHEMA)
        elif use_direct_exa:
            tools.append(EXA_WEB_SEARCH_SCHEMA)
        elif use_tavily:
            tools.append(TAVILY_WEB_SEARCH_SCHEMA)
    if include_local:
        tools.extend(LOCAL_TOOL_SCHEMAS)
        allowed_client_tools.update({"fetch_url", "arxiv_search", "github_search", "hn_search"})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    or_search_reserve = (
        0.0
        if (not allow_web_search_tool or use_local_search or use_direct_exa or use_tavily)
        else SEARCH_MODE_COST_PER_REQ.get(mode_norm, 0.0)
    )
    max_observed_turn_cost = 0.0

    def _calc_turn_reserve() -> float:
        if is_flat_plan:
            return 0.0
        in_rate, out_rate = MODEL_RESERVE_PRICING_PER_1M.get(model, (1.20, 3.20))
        est_in_toks = max(4_000, sum(len(json.dumps(m, default=str)) for m in messages) // 3 + 2_000)
        est_out_toks = int(max_tokens) if max_tokens is not None else 65_536
        pricing_bound = (est_in_toks * in_rate + est_out_toks * out_rate) / 1_000_000.0
        if max_tokens is not None:
            llm_est = max(0.005, pricing_bound, max_observed_turn_cost)
        else:
            llm_est = max(0.025, pricing_bound, max_observed_turn_cost)
        return round(llm_est + or_search_reserve, 6)

    for turn in range(1, max_turns + 1):
        est_turn_reserve = _calc_turn_reserve()
        if yield_check is not None:
            should_yield, y_msg = yield_check()
            if should_yield:
                res.status = "yielded"
                res.error = f"Yielded cleanly before turn {turn}: {y_msg or 'GPU yield requested'}"
                break

        if not is_flat_plan and not budget.wait_and_reserve(est_turn_reserve):
            res.status = "budget_halted"
            res.error = f"Halted before turn {turn}: shared --max-cost (${budget.max_cost_usd:.2f}) reached."
            break

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": eff_temp,
        }
        if eff_top_p is not None:
            payload["top_p"] = eff_top_p
        if is_openrouter:
            payload["usage"] = {"include": True}
            if eff_provider_prefs is not None:
                payload["provider"] = eff_provider_prefs
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        if is_openrouter and reasoning_effort and reasoning_effort.lower() != "none":
            payload["reasoning"] = {"effort": reasoning_effort.lower()}
        elif supports_openai_reasoning and reasoning_effort:
            eff_norm = reasoning_effort.lower()
            if reasoning_mode == "qwen38":
                # Qwen3.8-27B-Riemann-8K Jinja template supports ('xhigh', 'medium', 'low') when
                # enable_thinking is true, and raises on 'high' or 'none'.
                if eff_norm == "none":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                else:
                    qwen_eff = "xhigh" if eff_norm == "high" else eff_norm
                    payload["chat_template_kwargs"] = {
                        "enable_thinking": True,
                        "reasoning_effort": qwen_eff,
                    }
            elif reasoning_mode == "qwen4":
                # Qwen4-35B-A3B Jinja template supports ('xhigh', 'high', 'low', 'off') and raises on
                # 'medium' or 'none'; map standard 'medium' to Qwen4's documented default 'high'.
                if eff_norm == "none":
                    payload["chat_template_kwargs"] = {
                        "enable_thinking": False,
                        "reasoning_effort": "off",
                        "preserve_thinking": False,
                    }
                else:
                    q4_eff = {"low": "low", "medium": "high", "high": "xhigh"}.get(eff_norm, "high")
                    payload["chat_template_kwargs"] = {
                        "enable_thinking": True,
                        "reasoning_effort": q4_eff,
                        "preserve_thinking": False,
                    }
            elif reasoning_mode == "muse_glimmer":
                # Muse-Glimmer-1.5 Jinja template supports ('low', 'medium', 'high', 'xhigh') and
                # raises on 'none'; map 'none' to minimum supported 'low'.
                mg_eff = "low" if eff_norm == "none" else eff_norm
                payload["chat_template_kwargs"] = {"reasoning_effort": mg_eff}
            else:
                # Inkling-2-Mini chat template defaults omitted reasoning_effort to 0.9 ("high"),
                # so explicitly pass "none" / "low" / "medium" / "high" on every request.
                payload["reasoning_effort"] = eff_norm
        if tools:
            # Keep `tools` byte-identical on EVERY turn (including final turn) so the system prompt
            # KV prefix stays cached in llama-server & OpenRouter; suppress tool calls on final turn
            # via `tool_choice="none"`.
            payload["tools"] = tools
            if turn < max_turns:
                payload["parallel_tool_calls"] = True
            else:
                payload["tool_choice"] = "none"

        post_kwargs: dict[str, Any] = {
            "api_base": api_base,
            "api_key": api_key,
            "payload": payload,
            "timeout": timeout,
        }
        if yield_check is not None:
            post_kwargs["yield_check"] = yield_check

        try:
            resp = _post_chat_completion(**post_kwargs)
        except RuntimeError as exc:
            err_s = str(exc)
            # Graceful fallback if provider rejects `tool_choice="none"` on the final turn with HTTP 400
            if "HTTP 400" in err_s and payload.get("tool_choice") == "none":
                fallback_payload = dict(payload)
                fallback_payload.pop("tool_choice", None)
                fallback_payload.pop("tools", None)
                fallback_payload.pop("parallel_tool_calls", None)
                post_kwargs["payload"] = fallback_payload
                try:
                    resp = _post_chat_completion(**post_kwargs)
                except Exception as exc2:
                    if not is_flat_plan:
                        budget.release(est_turn_reserve)
                    res.status = "error"
                    res.error = str(exc2)
                    break
            # Graceful fallback if provider rejects mixed server+client tools with HTTP 400
            elif "HTTP 400" in err_s and web_tool is not None and include_local and not res.fallback_mode:
                res.fallback_mode = "server_tools_only"
                tools = [
                    web_tool,
                    {"type": "openrouter:web_fetch", "parameters": {"engine": "direct"}},
                ]
                payload["tools"] = tools
                post_kwargs["payload"] = payload
                try:
                    resp = _post_chat_completion(**post_kwargs)
                except Exception as exc2:
                    if not is_flat_plan:
                        budget.release(est_turn_reserve)
                    res.status = "error"
                    res.error = str(exc2)
                    break
            else:
                if not is_flat_plan:
                    budget.release(est_turn_reserve)
                if is_openrouter and full_precision and "HTTP 404" in err_s and "endpoint" in err_s.lower():
                    err_s += " (Hint: if this model only has 'unknown' quantization endpoints on OpenRouter, retry with --allow-any-quant.)"
                res.status = "error"
                res.error = err_s
                break
        except Exception as exc:
            if not is_flat_plan:
                budget.release(est_turn_reserve)
            res.status = "error"
            res.error = str(exc)
            break

        routed_host = str(resp.get("provider") or "").strip()
        if routed_host and routed_host not in res.routed_providers:
            res.routed_providers.append(routed_host)

        timings = resp.get("timings")
        if isinstance(timings, dict):
            raw_tps = timings.get("predicted_per_second")
            if raw_tps is not None:
                try:
                    tps_val = float(raw_tps)
                    if tps_val > 0:
                        res.tok_per_s_samples.append(tps_val)
                except (TypeError, ValueError):
                    pass

        pt, ct, cached, turn_cost = _extract_cost_and_tokens(resp, model, flat_plan=is_flat_plan)
        if not is_flat_plan:
            budget.commit(est_turn_reserve, turn_cost)
            max_observed_turn_cost = max(max_observed_turn_cost, turn_cost)
        res.turns += 1
        res.prompt_tokens += pt
        res.completion_tokens += ct
        res.cached_tokens += cached
        res.cost_usd += turn_cost

        choices = resp.get("choices") or []
        if not choices:
            res.status = "error"
            res.error = "Empty choices in chat completion response."
            break
        choice0 = choices[0]
        res.finish_reason = str(choice0.get("finish_reason") or "")
        msg = choice0.get("message") or {}
        res.citation_urls.extend(_extract_annotations_urls(msg))
        rc_text = msg.get("reasoning_content")
        if isinstance(rc_text, str) and rc_text:
            res.reasoning_chars += len(rc_text)

        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            ).strip()

        if not tool_calls or turn == max_turns:
            res.report_md = str(content).strip()
            break

        # Append assistant tool_calls message and execute local tools
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
        messages.append(assistant_msg)

        for tc in tool_calls:
            tc_id = str(tc.get("id") or f"call_{turn}_{len(res.local_tool_calls)}")
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                args = dict(parsed_args) if isinstance(parsed_args, dict) else {}
            except Exception:
                args = {}

            slot_web_calls = res.local_search_calls + res.exa_search_calls + res.tavily_search_calls
            search_cap_reached = max_searches is not None and max_searches >= 0 and slot_web_calls >= max_searches
            if fn_name in CODE_AUDIT_TOOL_NAMES and code_context is not None:
                if tool_executor is not None:
                    tool_out = tool_executor(fn_name, args)
                else:
                    tool_out = execute_code_tool(code_context, fn_name, args)
            elif fn_name == "web_search" and not web_search_client_enabled:
                tool_out = {
                    "ok": False,
                    "error": (
                        f"web_search is disabled for this run (search_mode={mode_norm!r}, "
                        f"max_searches={max_searches}). Do not call web_search."
                    ),
                }
            elif fn_name not in allowed_client_tools:
                tool_out = {
                    "ok": False,
                    "error": f"Tool {fn_name!r} is not enabled for this run.",
                }
            elif fn_name == "web_search" and use_local_search and search_cap_reached:
                tool_out = {
                    "ok": False,
                    "error": (
                        f"Per-researcher web_search cap ({max_searches}) reached. "
                        "Use fetch_url, arxiv_search, github_search, hn_search, or synthesize your report now."
                    ),
                }
            elif fn_name == "web_search" and use_direct_exa and search_cap_reached:
                tool_out = {
                    "ok": False,
                    "error": (
                        f"Per-researcher web_search cap ({max_searches}) reached to protect monthly Exa credits. "
                        "Use fetch_url, arxiv_search, github_search, hn_search, or synthesize your report now."
                    ),
                }
            elif fn_name == "web_search" and use_tavily and search_cap_reached:
                tool_out = {
                    "ok": False,
                    "error": (
                        f"Per-researcher web_search cap ({max_searches}) reached to protect monthly Tavily quota. "
                        "Use fetch_url, arxiv_search, github_search, hn_search, or synthesize your report now."
                    ),
                }
            elif fn_name == "web_search":
                backend = mode_norm if (use_local_search or use_direct_exa) else "tavily"
                exa_reserve = 0.0
                if use_direct_exa:
                    exa_reserve = 0.004 if mode_norm == "exa-lite" else 0.007
                elif use_local_search and mode_norm == "local-hybrid" and bool(resolved_exa_key):
                    exa_reserve = 0.007

                eff_exa_key_for_call = resolved_exa_key
                exa_reserved = False
                allow_exa_fb = True
                if exa_reserve > 0.0:
                    if budget.wait_and_reserve(exa_reserve):
                        exa_reserved = True
                    elif use_direct_exa:
                        tool_out = {
                            "ok": False,
                            "error": (
                                f"Shared --max-cost (${budget.max_cost_usd:.2f}) reached; "
                                "direct Exa web_search blocked to prevent overspend."
                            ),
                        }
                        eff_exa_key_for_call = ""
                        allow_exa_fb = False
                    else:
                        # local-hybrid: allow $0 local-search to proceed without paid Exa escalation
                        eff_exa_key_for_call = ""
                        allow_exa_fb = False

                if not (use_direct_exa and exa_reserve > 0.0 and not exa_reserved):
                    try:
                        if exec_fn is execute_local_tool:
                            tool_out = execute_local_tool(
                                fn_name,
                                args,
                                web_search_backend=backend,
                                tavily_api_key=tavily_api_key,
                                tavily_api_url=tavily_api_url,
                                exa_api_key=eff_exa_key_for_call,
                                exa_api_url=exa_api_url,
                                allow_exa_fallback=allow_exa_fb,
                            )
                        else:
                            tool_out = exec_fn(fn_name, args)
                    except Exception as exc:
                        if exa_reserved:
                            budget.release(exa_reserve)
                            exa_reserved = False
                        tool_out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

                    if tool_out.get("ok"):
                        fb_used = str(tool_out.get("fallback_backend") or "")
                        if fb_used == "local" or (use_local_search and not fb_used):
                            res.local_search_calls += 1
                            if exa_reserved:
                                budget.release(exa_reserve)
                        elif fb_used == "exa" or (use_direct_exa and not fb_used):
                            actual_exa = max(0.0, float(tool_out.get("cost_usd") or 0.0))
                            res.exa_search_calls += 1
                            res.exa_cost_usd += actual_exa
                            if exa_reserved:
                                budget.commit(exa_reserve, actual_exa)
                            elif actual_exa > 0.0:
                                budget.commit(0.0, actual_exa)
                        else:
                            res.tavily_search_calls += 1
                            if exa_reserved:
                                budget.release(exa_reserve)
                    elif exa_reserved:
                        budget.release(exa_reserve)
            elif fn_name == "fetch_url" and exec_fn is execute_local_tool:
                tool_out = execute_local_tool(
                    fn_name,
                    args,
                    fetch_max_chars=eff_fetch_max_chars,
                )
            else:
                tool_out = exec_fn(fn_name, args)
            log_entry: dict[str, Any] = {
                "turn": turn,
                "tool": fn_name,
                "args": args,
                "ok": bool(tool_out.get("ok")),
            }
            if tool_out.get("fallback_backend"):
                log_entry["fallback_from"] = str(tool_out.get("fallback_from") or "")
                log_entry["fallback_backend"] = str(tool_out.get("fallback_backend") or "")
            if not tool_out.get("ok"):
                log_entry["error"] = str(tool_out.get("error") or "")
            res.local_tool_calls.append(log_entry)

            if fn_name == "read_code_file" and tool_out.get("ok"):
                c_path = str(tool_out.get("path") or "").replace("\\", "/").strip("/")
                if c_path:
                    res.code_read_records.append(
                        {
                            "path": c_path,
                            "start_line": int(tool_out.get("start_line") or 1),
                            "end_line": int(tool_out.get("end_line") or 0),
                            "total_lines": int(tool_out.get("total_lines") or 0),
                            "lines_returned": int(tool_out.get("lines_returned") or 0),
                            "truncated": bool(tool_out.get("truncated", False)),
                            "file_sha256": str(tool_out.get("file_sha256") or ""),
                        }
                    )
            elif fn_name == "search_code" and tool_out.get("ok"):
                for mf in tool_out.get("matched_files") or []:
                    mfs = str(mf or "").replace("\\", "/").strip("/")
                    if mfs and mfs not in res.code_searched_files:
                        res.code_searched_files.append(mfs)

            if fn_name == "fetch_url" and tool_out.get("ok"):
                pub_date = str(tool_out.get("published_date") or "").strip()
                u_f = str(tool_out.get("canonical_final_url") or tool_out.get("url") or "").strip()
                u_r = str(tool_out.get("requested_url") or "").strip()
                src_trunc = bool(tool_out.get("source_truncated", False))
                src_trunc_reason = str(tool_out.get("source_truncation_reason") or "").strip()
                is_trunc = bool(tool_out.get("truncated", False)) or src_trunc
                ext_chars = int(
                    tool_out.get("extracted_chars")
                    if tool_out.get("extracted_chars") is not None
                    else (tool_out.get("chars") or 0)
                )
                del_chars = int(
                    tool_out.get("delivered_chars")
                    if tool_out.get("delivered_chars") is not None
                    else ext_chars
                )
                offset_val = int(tool_out.get("offset") or 0)
                end_offset_val = int(
                    tool_out.get("end_offset")
                    if tool_out.get("end_offset") is not None
                    else (offset_val + del_chars)
                )
                doc_sha = str(tool_out.get("doc_sha256") or "").strip()
                if u_f:
                    rec: dict[str, Any] = {
                        "url": u_f,
                        "canonical_final_url": u_f,
                        "truncated": is_trunc,
                        "offset": offset_val,
                        "end_offset": end_offset_val,
                        "extracted_chars": ext_chars,
                        "delivered_chars": del_chars,
                        "doc_sha256": doc_sha,
                    }
                    if src_trunc:
                        rec["source_truncated"] = True
                        if src_trunc_reason:
                            rec["source_truncation_reason"] = src_trunc_reason
                    if u_r and u_r != u_f:
                        rec["requested_url"] = u_r
                    if pub_date:
                        rec["published_date"] = pub_date
                    res.fetch_records.append(rec)
                    if is_trunc:
                        res.citation_urls.append(u_f)
                    else:
                        res.fetched_urls.append(u_f)
                    if pub_date:
                        res.source_dates[u_f] = pub_date
                if u_r:
                    res.citation_urls.append(u_r)
                    if pub_date:
                        res.source_dates[u_r] = pub_date
            if isinstance(tool_out.get("source_dates"), dict):
                for s_url, s_date in tool_out["source_dates"].items():
                    su = str(s_url or "").strip()
                    sd = str(s_date or "").strip()
                    if su and sd:
                        res.source_dates.setdefault(su, sd)
            for u in tool_out.get("urls") or []:
                if isinstance(u, str):
                    res.citation_urls.append(u)

            tool_text = tool_out.get("content") if tool_out.get("ok") else json.dumps(tool_out, ensure_ascii=False)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": str(tool_text or ""),
                }
            )

        # If we just completed the penultimate turn, nudge the model to synthesize its final report cleanly
        if turn == max_turns - 1:
            nudge_text = (
                "You have reached your final turn. Write your complete, evidence-backed Markdown code audit report now "
                "using all 5 required sections and citing only exact `path:Lstart-Lend` lines you actually read in this session."
                if run_kind == "audit"
                else (
                    "You have reached your final turn. Write your complete, evidence-backed Markdown report now "
                    "using all 5 required sections and citing only exact retrieved URLs."
                )
            )
            messages.append({"role": "user", "content": nudge_text})

    if res.status == "ok" and not res.report_md:
        # Grab any last non-empty assistant content if loop ended mid-tool
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                res.report_md = str(m["content"]).strip()
                break
        if not res.report_md:
            res.status = "error"
            detail_parts = []
            if res.finish_reason:
                detail_parts.append(f"finish_reason={res.finish_reason}")
            if res.reasoning_chars:
                detail_parts.append(f"reasoning_chars={res.reasoning_chars}")
            suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""
            res.error = f"Researcher finished without producing a Markdown report{suffix}."

    if res.fetch_records:
        comp_by_url, _ = summarize_fetch_records(res.fetch_records)
        if comp_by_url:
            res.fetched_urls = dedup_urls(list(comp_by_url.keys()) + res.fetched_urls)

    res.duration_s = time.monotonic() - t0
    return res
