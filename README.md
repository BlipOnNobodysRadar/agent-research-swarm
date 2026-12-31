# DeepSeek Swarm (`deepseek-swarm`)

A **zero-dependency**, Python stdlib-only CLI for running **20–50 parallel, anti-search-smuggling research agents**, **Wave-2 cold red-team verification**, and **parallel read-only local codebase bug audits** — with first-class **[Exa](https://exa.ai)** semantic search, hard USD budget circuit breakers, checkpointed `--resume`, and full unfiltered synthesis packets.

- **Zero runtime dependencies:** Pure Python 3.10+ standard library (`urllib`, `threading`, `ast`, `html.parser`).
- **Exa-first search:** Direct Exa REST search (`--search exa` / `--search exa-lite`) with extracted query-relevant highlights, `startPublishedDate` recency filtering, and zero intermediary search markup — plus `$0` primary-source tools (`fetch_url`, `arxiv_search`, `github_search`, `hn_search`).
- **Hard budget & integrity guards:** Thread-safe shared `--max-cost` USD circuit breaker with in-flight reservations governing both LLM inference and direct Exa search spend (including cumulative `--resume` accounting), deterministic `meta/*.json` provenance footers, contiguous chunked-read tracking, and silent truncation detection.
- **Cross-platform:** Works on Linux, macOS, and Windows.

---

## Why This Exists (Conceptual Credits)

Single-prompt "deep research" tools and naive agent swarms fail in two predictable ways:

1. **Search Smuggling** *(credit: **Dan Shapiro**)* — An orchestrator paraphrases the user's question around its own assumed solution and hands agents narrow, confirmation-seeking queries.
2. **Lossy Pre-Summarization** *(credit: **Kit Langton**)* — Running 20–50 parallel explorers is wasted if an intermediate summarizer averages away the single contrarian finding, obscure GitHub issue, or forgotten postmortem that would have flipped the design.

`deepseek-swarm` prevents both structurally:

1. **Verbatim Problem Envelope (`<USER_PROBLEM_VERBATIM>`) + Physical Context Exclusion:** Every researcher receives the exact unparaphrased problem statement plus dynamic `Today's date: YYYY-MM-DD` rolling cutoffs (`6m`/`12m`/`18m`). Raw files passed via `--context-file` are labeled *NOT an approved solution* and **physically withheld** from Wildcard, Contrarian, and Recent-Shifts/Frontier slots to eliminate contextual drag.
2. **20 / 50 Orthogonal Territory Lenses + `--domain-pace fast|normal`:** Lenses partition *where* to look (postmortems, academic literature, adjacent fields, OSS issues/patches, recent breakthroughs, failure modes, specs/RFCs, benchmarks, classics, etc.) — never *what answer* to find. `--domain-pace fast` adds a dedicated `Frontier Paradigm-Shift (Last 12 Months)` slot and reframes classics to timeless invariants only.
3. **Guaranteed Unconstrained Wildcard & Contrarian Slots:** Both built-in and custom `--lenses-file` decks automatically preserve unconstrained **Wildcard Scouts** and **Contrarian** slots.
4. **Preflight Anti-Smuggling Linter:** Audits custom lens decks before spending a cent, flagging raw search operators (`site:`, `filetype:`), prescribed query strings, confirmation-seeking phrasing (`prove that...`), narrow single-tool lock-in, and overlapping territories (`--strict-lint` aborts on errors).
5. **Disruption-First Synthesis Packet (`SYNTHESIS_PACKET.md`) + Wave-2 Cold Verification (`verify`):** Assembles every completed report **in full, unfiltered**, ordered Disruption-First (`recent-shifts -> contrarian -> graveyard/failures -> wildcards -> benchmarks/literature -> classics`) with an auto-computed per-slot `Citation Years` table, explicit ban on slot-count majority voting, and a dedicated `verify` subcommand for 3–5 cold non-owning red-team audits stripped of Wave-1 praise.

---

## Install

Requires **Python 3.10+** and zero third-party packages:

```bash
git clone https://github.com/BlipOnNobodysRadar/deepseek-swarm.git
cd deepseek-swarm
pip install -e .
```

Or run directly from a checkout without installing:

```bash
python -m deepseek_swarm --help
```

---

## Exa Quickstart (2 Minutes)

1. Copy `.env.example` to `.env` (in your current working directory or repo root) and set your keys:

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=sk-or-...
EXA_API_KEY=...
```

> When `EXA_API_KEY` is configured, `deepseek-swarm` automatically defaults to **direct Exa search** (`--search exa`, using Exa's `auto` mode with extracted highlights and `startPublishedDate` recency filtering). Without `EXA_API_KEY`, `--provider openrouter` falls back to OpenRouter server search (`--search parallel-fast`) or you can run pure `$0` primary tools (`--search free`).

2. **Preview the exact prompts (`$0`, 0 network calls):**

```bash
deepseek-swarm preview \
  --problem "How can we detect driving trips on Android reliably without draining battery?" \
  --search exa
```

3. **Dry-run cost estimate & anti-smuggling lint (`$0`, 0 network calls):**

```bash
deepseek-swarm run \
  --problem-file problem.txt \
  --count 20 \
  --search exa \
  --max-cost 0.50 \
  --dry-run
```

4. **Launch a 20-researcher Exa swarm under a hard `$0.50` combined cap (LLM + Exa):**

```bash
deepseek-swarm run \
  --problem-file problem.txt \
  --count 20 \
  --domain-pace fast \
  --search exa \
  --max-cost 0.50
```

> `--max-cost` governs **combined LLM + direct Exa search spend** across all concurrent slots and `--resume` retries. For 20 researchers running up to 6 Exa `auto` calls each, raise `--max-cost` (e.g. `1.00`) or use `--search exa-lite` (`$4/1k`) if you want all 20 slots to complete without hitting the `$0.50` breaker.

5. **Inspect coverage, retry any thin/failed slots, and read `SYNTHESIS_PACKET.md`:**

```bash
deepseek-swarm inspect ./runs/deepseek-swarm-...
deepseek-swarm run --resume ./runs/deepseek-swarm-... --retry-thin
```

Outputs are written atomically to `./runs/<run-id>/` (override via `--out-dir` or `DEEPSEEK_SWARM_RUNS_DIR`):
- `plan.json` — full reproducible run config, lenses, and lint findings
- `reports/01_<slug>.md` — individual researcher reports + programmatic provenance footers
- `meta/01_<slug>.json` — tokens, cost, tool telemetry, fetched URLs, and citation dates
- `SUMMARY.json` — rollup metrics and thin-slot diagnostics
- `SYNTHESIS_PACKET.md` — full unfiltered Disruption-First packet ready for long-context frontier synthesis

---

## Core Workflows

### 1. Research Swarm (`deepseek-swarm run`)

```bash
# 20 researchers with direct Exa auto highlights (recommended)
deepseek-swarm run --problem-file problem.txt --count 20 --search exa --max-cost 0.50

# High-volume 50-researcher sweep with Exa lite ($4/1k requests)
deepseek-swarm run --problem-file problem.txt --count 50 --search exa-lite --max-cost 1.00

# Fast-moving domains (AI, ML research, agents, inference): adds 12-month Frontier Paradigm-Shift slot
deepseek-swarm run --problem-file problem.txt --count 20 --domain-pace fast --search exa --max-cost 0.50

# Pure $0 search (arXiv + GitHub + Hacker News + SSRF-guarded fetch_url)
deepseek-swarm run --problem-file problem.txt --count 20 --search free --max-cost 0.25

# List built-in 20/50 research lenses or 12/20 code-audit lenses
deepseek-swarm lenses --count 20 --domain-pace fast
deepseek-swarm lenses --mode audit
```

### 2. Wave-2 Cold Red-Team Verification (`deepseek-swarm verify`)

Before committing to top Wave-1 findings, audit 3–5 bare claims + primary URLs with cold non-owning verifiers stripped of Wave-1 praise:

```bash
deepseek-swarm verify \
  --from-run ./runs/deepseek-swarm-... \
  --claims-file top_claims.json \
  --target-constraints "Single 24GB GPU, Linux/Windows" \
  --search exa \
  --max-cost 0.35
```

Each slot returns a structured verdict (`CONFIRMED` | `NARROWED` | `SUPERSEDED` | `REFUTED` | `UNREPLICATED_FRONTIER` | `UNVERIFIABLE`) backed by fetched primary sources.

### 3. Direct Local Codebase Audit (`deepseek-swarm audit`)

Run 12–20 parallel, read-only code auditors directly over any local repository or file (`--search none` by default so web search is disabled):

> **Privacy disclosure:** With the default `--provider openrouter` (or any remote `--base-url`), `deepseek-swarm audit` sends read-only source excerpts inspected by the auditors to the configured remote LLM API (`https://openrouter.ai/api/v1` by default). For **fully offline / zero-egress** audits where source code never leaves your machine, run against a local loopback server (`http://127.0.0.1:...` / `localhost`, e.g., `--provider custom --base-url http://127.0.0.1:8080/v1 --model <name>`) with `--search none` (the default).

```bash
# Zero-cost dry-run and manifest/prompt preview (0 network calls)
deepseek-swarm audit --target ./my-project --dry-run
deepseek-swarm audit --target ./my-project --preview

# 12 parallel read-only code auditors via OpenRouter (~$0.05-$0.20; web search disabled, code sent to LLM API)
deepseek-swarm audit --target ./my-project --max-cost 0.50

# Fully offline audit against a local loopback OpenAI-compatible server (--search none default; 0 external network calls)
deepseek-swarm audit --target ./my-project --provider custom --base-url http://127.0.0.1:8080/v1 --model local-model

# Scope to globs, spec docs, or a git diff
deepseek-swarm audit \
  --target ./my-project \
  --focus "Audit authentication, persistence, and error handling for bugs and edge cases." \
  --context-file ./my-project/DESIGN.md \
  --include "src/**" \
  --git-diff working \
  --max-cost 0.50
```

Built-in read-only code tools: `list_code_files`, `get_code_outline` (Python AST + multi-language symbols/routes), `read_code_file` (1-indexed line numbers + SHA-256 + chunk pagination), `search_code` (literal/regex + context lines), and `read_git_diff`.

### 4. Local `llama-server` & Optional `codex-swarm`

- **Local GGUF models (`llama.cpp` `llama-server`):** Point `--provider custom --base-url http://127.0.0.1:8080/v1 --model <name>` at any OpenAI-compatible local server, or use built-in presets (`--provider muse-glimmer`, `--provider qwen4-35b`, `--provider qwen38-riemann`, `--provider inkling`) with `--auto-server --server-exe <path> --model-path <model.gguf>` (includes `nvidia-smi` VRAM guard, guaranteed shutdown in `finally`, and optional cooperative yield via `RES_YIELD_FILE` exiting `75`).
- **Codex CLI (`codex-swarm`):** Runs the same orthogonal lens deck and output schema via parallel headless `codex exec` workers (`--sandbox read-only --ephemeral --no-subagents`, desktop computer-use disabled).

---

## Search Backends

| `--search` | Backend | Notes |
| --- | --- | --- |
| `exa` *(auto-default when `EXA_API_KEY` set)* | Direct Exa `POST /search` (`type: "auto"`, highlights) | `$7/1k` Exa credits, `$0` OpenRouter markup, `startPublishedDate` filtering, capped per slot. |
| `exa-lite` | Direct Exa `POST /search` (`type: "lite"`, highlights) | `$4/1k` Exa credits, low-latency cached index for 50-agent sweeps. |
| `tavily` | Direct Tavily `POST /search` (`basic` depth) | 1 credit/req (1,000/mo free tier), `time_range` filtering, capped per slot. |
| `parallel-fast` / `parallel-turbo` | OpenRouter server search | `$1/1k` via OpenRouter (`--provider openrouter` only; fallback when `EXA_API_KEY` is unset). |
| `free` | Local `$0` primary tools only | `arxiv_search` (paced) + `github_search` + `hn_search` + SSRF-guarded `fetch_url`. |
| `none` | Web search disabled | Default for `deepseek-swarm audit` (LLM inference still goes to `--provider`; pair with a local loopback provider for fully offline execution). |
| `hybrid` / `local` / `local-hybrid` | Optional `local-search` plugin + Exa | When optional `local-search` is not installed, `hybrid` and `local-hybrid` gracefully route to direct Exa / Tavily / `free`. |

---

## Security & Safety

- **SSRF protection (`fetch_url`):** Blocks `localhost`, `.local`, `.internal`, trailing-dot variants, `127.0.0.0/8`, RFC 1918, `169.254.0.0/16`, CGNAT `100.64.0.0/10`, `0.0.0.0/8`, `::1`, IPv4-mapped IPv6 private ranges, non-HTTP(S) schemes, and redirect hops to non-public IPs.
- **Prompt-injection boundaries:** All fetched web pages and local source files are wrapped in `<UNTRUSTED_WEB_DATA>` / `<LOCAL_CODE_*>` delimiters with closing-tag escaping.
- **Secret-file containment (`audit`):** Strict `Path.resolve()` containment inside `--target`; blocks `.env*`, `*.env`, `*.pem`, `*.key`, `*.ppk`, `id_rsa*`, `id_ed25519*`, `.aws/credentials`, `.docker/config.json`, `*service-account*.json`, `*token*.json`, `*.tfvars`, `*.tfstate*`, etc. (while allowing `.env.example`), and strips secret/out-of-scope hunks from `read_git_diff`.
- **Credential hygiene:** Keys are read from process env or `.env` internally and never printed, logged, or written to run artifacts.
- **Hard budget cap:** `--max-cost` enforces a thread-safe USD reservation guard across concurrent workers covering both LLM inference and direct Exa search spend (including cumulative `--resume` accounting).

---

## Tests

Run the full offline unit, mock-server E2E, and privacy-gate test suite (zero network calls, zero API spend):

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

On Windows PowerShell:

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'; python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

---

## License

[MIT](LICENSE) — Copyright (c) 2026 BlipOnNobodysRadar (BlipForge).
