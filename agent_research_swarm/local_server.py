"""Managed local llama-server lifecycle and GPU safety helpers for local GGUF swarms.

Zero external dependencies (stdlib only).
Supports:
  - Reusing an already-running local llama-server (e.g. http://127.0.0.1:8084/v1)
  - Optional ephemeral auto-launch (--auto-server) with preflight nvidia-smi VRAM guard,
    clean CUDA_VISIBLE_DEVICES clearing for the child process, /health polling, and
    guaranteed shutdown in finally so GPU VRAM is always released
  - Optional cooperative GPU yielding via RES_YIELD_FILE (exits 75 for external schedulers)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .config import resolve_config_value

DEFAULT_LLAMA_SERVER_EXE = Path("llama-server")
DEFAULT_INKLING_MODEL_PATH = Path("models/Inkling-2-Mini-UD-Q4_K_XL.gguf")
DEFAULT_INKLING_DSPARK_PATH = Path("models/dspark-Inkling-2-Mini-Q8_0.gguf")
DEFAULT_INKLING_HOST = "127.0.0.1"
DEFAULT_INKLING_PORT = 8082
DEFAULT_INKLING_BASE_URL = f"http://{DEFAULT_INKLING_HOST}:{DEFAULT_INKLING_PORT}/v1"
DEFAULT_INKLING_ALIAS = "Inkling-2-Mini"
DEFAULT_QWEN38_RIEMANN_MODEL_PATH = Path("models/Qwen3.8-27B-Riemann-8K-Q4_K_M.gguf")
DEFAULT_QWEN38_RIEMANN_PORT = 8083
DEFAULT_QWEN38_RIEMANN_BASE_URL = f"http://{DEFAULT_INKLING_HOST}:{DEFAULT_QWEN38_RIEMANN_PORT}/v1"
DEFAULT_QWEN38_RIEMANN_ALIAS = "Qwen3.8-27B-Riemann-8K"
DEFAULT_GLIMMER15_MODEL_PATH = Path("models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
DEFAULT_GLIMMER15_PORT = 8084
DEFAULT_GLIMMER15_BASE_URL = f"http://{DEFAULT_INKLING_HOST}:{DEFAULT_GLIMMER15_PORT}/v1"
DEFAULT_GLIMMER15_ALIAS = "Muse-Glimmer-1.5-30B"
DEFAULT_QWEN4_35B_MODEL_PATH = Path("models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DEFAULT_QWEN4_35B_PORT = 8085
DEFAULT_QWEN4_35B_BASE_URL = f"http://{DEFAULT_INKLING_HOST}:{DEFAULT_QWEN4_35B_PORT}/v1"
DEFAULT_QWEN4_35B_ALIAS = "Qwen4-35B-A3B"

PRESET_MODEL_ENV_VARS: dict[str, str] = {
    "inkling": "AGENT_RESEARCH_SWARM_INKLING_MODEL",
    "qwen38-riemann": "AGENT_RESEARCH_SWARM_QWEN38_MODEL",
    "muse-glimmer": "AGENT_RESEARCH_SWARM_GLIMMER15_MODEL",
    "qwen4-35b": "AGENT_RESEARCH_SWARM_QWEN4_35B_MODEL",
}


def resolve_llama_server_exe(explicit: str | Path | None = None) -> Path:
    """Resolve llama-server executable from CLI flag, LLAMA_SERVER_EXE env/.env, or PATH."""
    if explicit and str(explicit).strip():
        return Path(str(explicit).strip()).expanduser()
    env_val = resolve_config_value("LLAMA_SERVER_EXE")
    if env_val:
        return Path(env_val).expanduser()
    found = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if found:
        return Path(found)
    return DEFAULT_LLAMA_SERVER_EXE


def resolve_preset_model_path(provider: str, *, explicit: str | Path | None = None, fallback: Path | None = None) -> Path:
    """Resolve local GGUF path from CLI flag, provider env/.env override, or preset placeholder."""
    if explicit and str(explicit).strip():
        return Path(str(explicit).strip()).expanduser()
    env_name = PRESET_MODEL_ENV_VARS.get((provider or "").lower().strip(), "")
    if env_name:
        env_val = resolve_config_value(env_name)
        if env_val:
            return Path(env_val).expanduser()
    return fallback if fallback is not None else DEFAULT_INKLING_MODEL_PATH


def resolve_dspark_path() -> Path:
    """Resolve optional speculative draft GGUF path from env/.env or placeholder."""
    env_val = resolve_config_value("AGENT_RESEARCH_SWARM_INKLING_DSPARK") or resolve_config_value("DEEPSEEK_SWARM_INKLING_DSPARK")
    if env_val:
        return Path(env_val).expanduser()
    return DEFAULT_INKLING_DSPARK_PATH
DEFAULT_INKLING_CTX = 131072
DEFAULT_INKLING_KV_TYPE_K = "q8_0"
DEFAULT_INKLING_KV_TYPE_V = "q4_0"
DEFAULT_INKLING_KV_TYPE = f"{DEFAULT_INKLING_KV_TYPE_K}/{DEFAULT_INKLING_KV_TYPE_V}"
DEFAULT_INKLING_SLOTS = 4
DEFAULT_VRAM_BUSY_THRESHOLD_MIB = 4096

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_base_url(api_base: str) -> bool:
    """Return True if api_base targets localhost / 127.0.0.1 / ::1."""
    raw = (api_base or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
        host = (parsed.hostname or "").strip().lower()
        return host in _LOOPBACK_HOSTS
    except Exception:
        return False


def parse_host_port(
    api_base: str,
    *,
    default_host: str = DEFAULT_INKLING_HOST,
    default_port: int = DEFAULT_INKLING_PORT,
) -> tuple[str, int]:
    """Extract (host, port) from an OpenAI-compatible base URL."""
    parsed = urllib.parse.urlparse((api_base or "").strip())
    host = (parsed.hostname or default_host).strip() or default_host
    if parsed.port is not None:
        port = int(parsed.port)
    elif parsed.scheme.lower() == "https":
        port = 443
    elif parsed.scheme.lower() == "http":
        port = 80
    else:
        port = default_port
    return host, port


def health_url_from_base(api_base: str) -> str:
    """Map http://127.0.0.1:8082/v1 -> http://127.0.0.1:8082/health."""
    parsed = urllib.parse.urlparse((api_base or DEFAULT_INKLING_BASE_URL).strip())
    scheme = parsed.scheme or "http"
    host, port = parse_host_port(api_base)
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"{scheme}://{host_fmt}:{port}/health"


def _loopback_opener() -> urllib.request.OpenerDirector:
    """Build an opener that bypasses system HTTP proxies for local loopback requests."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_server_health(api_base: str, *, timeout: float = 2.5) -> tuple[bool, str]:
    """Check GET /health on a local llama-server. Returns (healthy, detail)."""
    url = health_url_from_base(api_base)
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    opener = _loopback_opener() if is_loopback_base_url(api_base) else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            if body:
                try:
                    data = json.loads(body)
                    status = str(data.get("status") or "").lower()
                    if status and status != "ok":
                        return False, f"status={status}"
                except json.JSONDecodeError:
                    pass
            return True, "ok"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def query_gpu0_vram_mib() -> tuple[int, int] | None:
    """Read-only nvidia-smi check for GPU 0 VRAM (used_mib, total_mib). Never touches CUDA."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
        first_line = out.splitlines()[0].strip() if out else ""
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 2:
            return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        return None
    return None


def yield_requested() -> tuple[bool, str]:
    """Check optional external cooperative GPU yield signal file (RES_YIELD_FILE)."""
    raw = os.environ.get("RES_YIELD_FILE", "").strip()
    if not raw:
        return False, ""
    p = Path(raw)
    if not p.exists():
        return False, ""
    try:
        msg = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return True, (msg[0][:200] if msg else "GPU yield requested")
    except OSError:
        return True, "GPU yield requested"


def parse_kv_types(
    kv_type: str = DEFAULT_INKLING_KV_TYPE,
    *,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
) -> tuple[str, str]:
    """Resolve (cache_type_k, cache_type_v) from 'k/v' shorthand or explicit overrides."""
    raw = (kv_type or "").strip().lower()
    base_k = ""
    base_v = ""
    if raw:
        for sep in ("/", ",", ":"):
            if sep in raw:
                parts = [p.strip() for p in raw.split(sep, 1)]
                base_k, base_v = parts[0], parts[1]
                break
        else:
            base_k, base_v = raw, raw
    eff_k = (kv_type_k.strip().lower() if kv_type_k is not None and kv_type_k.strip() else base_k)
    eff_v = (kv_type_v.strip().lower() if kv_type_v is not None and kv_type_v.strip() else base_v)
    return eff_k, eff_v


def build_inkling_server_cmd(
    *,
    server_exe: Path = DEFAULT_LLAMA_SERVER_EXE,
    model_path: Path = DEFAULT_INKLING_MODEL_PATH,
    alias: str = DEFAULT_INKLING_ALIAS,
    host: str = DEFAULT_INKLING_HOST,
    port: int = DEFAULT_INKLING_PORT,
    ctx_size: int = DEFAULT_INKLING_CTX,
    slots: int = DEFAULT_INKLING_SLOTS,
    kv_type: str = DEFAULT_INKLING_KV_TYPE,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
    kv_unified: bool = True,
    ngl: int | None = 99,
    fit: bool = False,
    use_dspark: bool = False,
    dspark_path: Path | None = DEFAULT_INKLING_DSPARK_PATH,
    temp: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    reasoning_format: str = "",
    extra_args: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Construct the verified RTX 4090 swarm command for local llama-server models."""
    n_slots = max(1, int(slots))
    cmd = [
        str(server_exe),
        "-m",
        str(model_path),
        "--alias",
        str(alias),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--jinja",
    ]
    if fit:
        # Let llama-server auto-fit layers/KV without conflicting user -ngl.
        cmd.extend(["--fit", "on"])
    else:
        if ngl is not None:
            cmd.extend(["-ngl", str(int(ngl))])
        # llama-server defaults --fit to 'on' and aborts fitting when -ngl is explicit; disable cleanly.
        cmd.extend(["--fit", "off"])
    cmd.extend(
        [
            "-fa",
            "on",
            "-c",
            str(int(ctx_size)),
            "-np",
            str(n_slots),
            "--no-reasoning-preserve",
            "--temp",
            f"{float(temp):g}",
            "--top-p",
            f"{float(top_p):g}",
            "--top-k",
            str(int(top_k)),
            "--min-p",
            f"{float(min_p):g}",
        ]
    )
    if reasoning_format:
        cmd.extend(["--reasoning-format", str(reasoning_format).strip()])
    kv_k, kv_v = parse_kv_types(kv_type, kv_type_k=kv_type_k, kv_type_v=kv_type_v)
    if kv_k and kv_k != "f16":
        cmd.extend(["-ctk", kv_k])
    if kv_v and kv_v != "f16":
        cmd.extend(["-ctv", kv_v])
    if n_slots > 1 and kv_unified:
        cmd.append("--kv-unified")
    if use_dspark and dspark_path is not None and Path(dspark_path).is_file():
        cmd.extend(
            [
                "-md",
                str(dspark_path),
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                "2",
                "-ngld",
                "99",
            ]
        )
    if extra_args:
        cmd.extend([str(a) for a in extra_args])
    return cmd


def _clean_gpu_child_env() -> dict[str, str]:
    """Copy env for a local GPU llama-server child, clearing CUDA_VISIBLE_DEVICES=-1 if set."""
    env = dict(os.environ)
    cvd = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd in {"-1", ""}:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


class ManagedInklingServer:
    """Ensure local Inkling-2-Mini llama-server is healthy; optionally auto-launch and cleanly shut down."""

    def __init__(
        self,
        *,
        api_base: str = DEFAULT_INKLING_BASE_URL,
        auto_launch: bool = False,
        server_exe: Path = DEFAULT_LLAMA_SERVER_EXE,
        model_path: Path = DEFAULT_INKLING_MODEL_PATH,
        dspark_path: Path = DEFAULT_INKLING_DSPARK_PATH,
        alias: str = DEFAULT_INKLING_ALIAS,
        ctx_size: int = DEFAULT_INKLING_CTX,
        slots: int = DEFAULT_INKLING_SLOTS,
        kv_type: str = DEFAULT_INKLING_KV_TYPE,
        kv_type_k: str | None = None,
        kv_type_v: str | None = None,
        kv_unified: bool = True,
        ngl: int | None = 99,
        fit: bool = False,
        use_dspark: bool = False,
        temp: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        reasoning_format: str = "",
        extra_args: list[str] | tuple[str, ...] | None = None,
        force_gpu: bool = False,
        vram_busy_threshold_mib: int = DEFAULT_VRAM_BUSY_THRESHOLD_MIB,
        startup_timeout_s: float = 180.0,
        log_path: Path | None = None,
    ) -> None:
        self.api_base = api_base
        self.auto_launch = auto_launch
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.dspark_path = Path(dspark_path)
        self.alias = alias
        self.ctx_size = int(ctx_size)
        self.slots = max(1, int(slots))
        self.kv_type = kv_type
        self.kv_type_k = kv_type_k
        self.kv_type_v = kv_type_v
        self.kv_unified = kv_unified
        self.ngl = ngl
        self.fit = bool(fit)
        self.use_dspark = use_dspark
        self.temp = float(temp)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.min_p = float(min_p)
        self.reasoning_format = str(reasoning_format or "").strip()
        self.extra_args = tuple(str(a) for a in (extra_args or ()))
        self.force_gpu = force_gpu
        self.vram_busy_threshold_mib = int(vram_busy_threshold_mib)
        self.startup_timeout_s = float(startup_timeout_s)
        self.log_path = Path(log_path) if log_path is not None else None

        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self.reused = False
        self.started_by_us = False
        self.load_s = 0.0
        self.cmd: list[str] = []

    def __enter__(self) -> "ManagedInklingServer":
        if not is_loopback_base_url(self.api_base):
            raise RuntimeError(
                f"Refusing managed local server for non-loopback base URL: {self.api_base}. "
                "Local llama-server management only supports localhost / 127.0.0.1."
            )
        healthy, detail = check_server_health(self.api_base, timeout=2.5)
        if healthy:
            self.reused = True
            return self

        if not self.auto_launch:
            host, port = parse_host_port(self.api_base)
            raise RuntimeError(
                f"No healthy local llama-server at {self.api_base} ({detail}).\n"
                f"Option 1 (auto-launch): pass `--auto-server --server-exe <llama-server> --model-path <model.gguf>`\n"
                f"Option 2 (manual server on :{port}):\n"
                f"  llama-server -m <model.gguf> --host {host} --port {port} -np {self.slots} -c {self.ctx_size} --jinja --kv-unified"
            )

        if not self.server_exe.is_file():
            raise FileNotFoundError(
                f"llama-server executable not found at {self.server_exe}. "
                "Pass --server-exe <path>, set LLAMA_SERVER_EXE, or put llama-server on PATH."
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Local GGUF model not found at {self.model_path}. "
                "Pass --model-path <path-to-model.gguf> or set the corresponding AGENT_RESEARCH_SWARM_*_MODEL env var."
            )

        if not self.force_gpu:
            vram = query_gpu0_vram_mib()
            if vram is not None:
                used_mib, total_mib = vram
                if used_mib > self.vram_busy_threshold_mib:
                    raise RuntimeError(
                        f"GPU 0 already has {used_mib}/{total_mib} MiB VRAM in use "
                        f"(> {self.vram_busy_threshold_mib} MiB safety threshold). "
                        "Free GPU VRAM first or pass `--force-gpu` to override."
                    )

        host, port = parse_host_port(self.api_base)
        self.cmd = build_inkling_server_cmd(
            server_exe=self.server_exe,
            model_path=self.model_path,
            alias=self.alias,
            host=host,
            port=port,
            ctx_size=self.ctx_size,
            slots=self.slots,
            kv_type=self.kv_type,
            kv_type_k=self.kv_type_k,
            kv_type_v=self.kv_type_v,
            kv_unified=self.kv_unified,
            ngl=self.ngl,
            fit=self.fit,
            use_dspark=self.use_dspark,
            dspark_path=self.dspark_path,
            temp=self.temp,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            reasoning_format=self.reasoning_format,
            extra_args=self.extra_args,
        )

        stdout_target: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_path, "wb")
            stdout_target = self._log_fh

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=stdout_target,
            stderr=subprocess.STDOUT,
            env=_clean_gpu_child_env(),
            creationflags=creationflags,
        )
        self.started_by_us = True

        deadline = t0 + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                tail = self._read_log_tail()
                self.close()
                raise RuntimeError(
                    f"llama-server exited early (rc={rc}) while loading {self.model_path.name}."
                    + (f"\n--- llama-server log tail ---\n{tail}" if tail else "")
                )
            ok, _ = check_server_health(self.api_base, timeout=2.0)
            if ok:
                self.load_s = round(time.monotonic() - t0, 2)
                return self
            time.sleep(1.0)

        tail = self._read_log_tail()
        self.close()
        raise TimeoutError(
            f"llama-server did not become healthy at {self.api_base} within {self.startup_timeout_s:.0f}s."
            + (f"\n--- llama-server log tail ---\n{tail}" if tail else "")
        )

    def _read_log_tail(self, max_chars: int = 2400) -> str:
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
            except Exception:
                pass
        if self.log_path is not None and self.log_path.is_file():
            try:
                return self.log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:].strip()
            except OSError:
                return ""
        return ""

    def close(self) -> None:
        if self.proc is not None and not self.reused:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            finally:
                self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
