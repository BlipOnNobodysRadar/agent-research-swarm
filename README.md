# Agent Research Swarm (`agent-research-swarm`)

> **What it does:** Run **20–50 parallel research agents**, **Wave-2 cold red-team audits**, or **read-only local codebase audits** from one zero-dependency Python 3.10+ CLI and drop-in **Agent Skill** — across cloud APIs, Codex CLI, or `$0` local `llama.cpp` / `vLLM` servers, with direct **[Exa](https://exa.ai)** search, a hard USD spend circuit breaker, and full unfiltered synthesis packets.

## How It Works (1-Glance Pipeline)

```mermaid
flowchart LR
    P["Verbatim Problem (No Paraphrasing)"] -->|"fans out"| L["20-50 Orthogonal Lenses"]
    L -->|"enforces cap"| B["Shared --max-cost Breaker"]
    B -->|"writes full reports"| S["Disruption-First Synthesis Packet"]
    S -->|"strips praise"| V["Wave-2 Cold Red-Team Verify"]
```

*Figure 1 — Every researcher receives your unedited problem statement across orthogonal territories (Wildcard & Contrarian slots physically excluded from `--context-file` drag), writes full provenance-backed reports under a shared USD cap, and feeds cold non-owning verification.*

## 2-Minute Quickstart

Requires **Python 3.10+** and zero third-party packages:

```bash
git clone https://github.com/BlipOnNobodysRadar/agent-research-swarm.git
cd agent-research-swarm
pip install -e .
cp .env.example .env   # add OPENROUTER_API_KEY (and optional EXA_API_KEY)
```

Preview prompts (`$0`, zero network calls), then launch a capped 20-agent swarm:

```bash
# 1. Dry-run cost estimate + anti-smuggling lens lint ($0)
agent-research-swarm run --problem-file problem.txt --count 20 --search exa --max-cost 0.50 --dry-run

# 2. Run 20 parallel researchers under a hard $0.50 combined cap (LLM + Exa)
agent-research-swarm run --problem-file problem.txt --count 20 --domain-pace fast --search exa --max-cost 0.50

# 3. Inspect coverage, retry thin slots, and cold-verify top Wave-1 claims
agent-research-swarm inspect ./runs/research-swarm-...
agent-research-swarm verify --from-run ./runs/research-swarm-... --claims-file top_claims.json --max-cost 0.35
```

**Install as an Agent Skill:** Copy [`skills/agent-research-swarm/`](skills/agent-research-swarm/SKILL.md) into your coding agent's skills directory (Antigravity, Claude Code, Codex CLI, Cursor, or Gemini CLI) so your agent knows when to fan out a swarm, how to prevent search smuggling, and how to synthesize Disruption-First packets.

## Model-Agnostic Backends & Multi-Model Field Data

`agent-research-swarm` works with **any OpenRouter model**, **any local or remote OpenAI-compatible endpoint** (`--provider custom --base-url ...`), built-in local `llama-server` presets, or **Codex CLI** (`codex-swarm`).

**Why `deepseek/deepseek-v4.1-flash-1214` is the cloud default:** Across 45+ production runs (`1,000+` completed agent slots), DeepSeek-V4.1-Flash (native FP8+) hit the **Pareto-optimal frontier of capability and cost efficiency** — median **`$0.32` LLM token spend** for a 20+ agent swarm, ~2-minute per-slot turnaround, `5.0` full-text primary fetches per slot, and strong critical debunking across arXiv, GitHub, and HN. Swap models freely with `--model` or `--provider custom`.

| Backend / Model | Observed Speed & Cost | Primary Fetches / Slot | Practical Verdict |
| :--- | :--- | :--- | :--- |
| **`deepseek/deepseek-v4.1-flash-1214`** *(cloud default)* | `~$0.32` LLM / 20-agent (`122s/slot`) | `5.0` med (`2,781` across 23 runs) | **Pareto-optimal default** (`508/514` ok, 98.8%). Best quality-per-dollar. |
| **`gpt-6.3-astra (high)`** *(via `codex-swarm`)* | Codex quota (`330s/slot`) | `22.0` med on `verify` (`15/15` ok) | **Deepest Wave-2 verifier** & broad recall (`449/465` research ok). |
| **`Muse-Glimmer-1.5-30B`** *(local 24GB GPU, Q4_K_XL)* | **`$0` cash**, `30.8 tok/s` (`349s/slot`) | `6.0` med (`25` fetches / 4 slots) | **#1 local quality.** Best GitHub war-story hunting & density. |
| **`Qwen4-35B-A3B`** *(local 24GB GPU, IQ4_XS)* | **`$0` cash**, `85.7 tok/s` (`121s/slot`) | `4.5` med (`16` fetches / 4 slots) | **#1 local speed / arXiv** (`2.8×` faster than Glimmer; skips GH issues). |

> **Key lesson when testing new local models:** *Raw word count actively inverts quality.* In head-to-head local reviews, `Muse-Glimmer-1.5-30B` beat `Qwen4-35B-A3B` in practical utility despite 20% fewer words (`2,128` vs `2,667` median), while both outperformed `Inkling-2-Mini` (`32.0 tok/s`, only `2.0` fetches/slot). Judge candidate models by full-text `fetched_urls`, source diversity, and non-thin completion rate.

## Honest Trade-Offs & Privacy Guardrails

- **Privacy disclosure:** `agent-research-swarm audit` disables web search by default (`--search none`), **but sends inspected code excerpts to `--provider` (`openrouter` by default)**. For zero-egress offline audits, point `--provider custom --base-url http://127.0.0.1:8080/v1` at a local loopback server.
- **Hard budget stops cleanly mid-swarm:** `--max-cost` caps **combined LLM + direct Exa spend** across concurrent workers and `--resume`. For 20 agents × 6 Exa `auto` calls, raise `--max-cost 1.00` or use `--search exa-lite` (`$4/1k`) to avoid early cutoff.
- **Built-in SSRF, secret-file & injection boundaries:** `fetch_url` blocks private/loopback/metadata IPs; `audit` blocks `.env`, keys, and credentials via `Path.resolve()` containment; fetched text is isolated in `<UNTRUSTED_WEB_DATA>` tags.

## Search Backends

| `--search` | Engine | Cost / Cap | Best For |
| :--- | :--- | :--- | :--- |
| **`exa`** *(default if key set)* | Direct Exa `auto` + highlights | `$7/1k`, `$0` markup | High-precision 20-agent research |
| **`exa-lite`** | Direct Exa `lite` cached index | `$4/1k`, low latency | 50-agent sweeps under `$1.00` |
| **`free`** | arXiv + GitHub + HN + `fetch_url` | `$0` search spend | Zero-budget primary-source sweeps |
| **`none`** | Web search disabled | `$0` search spend | Local codebase `audit` runs |

*(Also supports `tavily`, OpenRouter `parallel-fast`/`parallel-turbo`, and optional `local-search` hybrid routing — see full reference below.)*

## Why This Exists

Most single-prompt deep-research agents fail in two structural ways: **Search Smuggling** *(Dan Shapiro)* — paraphrasing your prompt around an assumed answer — and **Lossy Pre-Summarization** *(Kit Langton)* — averaging away the one contrarian issue or postmortem that flips the design. `agent-research-swarm` blocks both via verbatim `<USER_PROBLEM_VERBATIM>` envelopes, physical context exclusion on Wildcard/Contrarian/Recent-Shift slots, a preflight anti-smuggling linter (`--strict-lint`), Disruption-First unfiltered assembly (`SYNTHESIS_PACKET.md`), and cold Wave-2 verification (`verify`).

---

<details>
<summary>Core CLI Recipes: Local Codebase Audit, Custom Models, Resume/Retry & codex-swarm</summary>

### Direct Local Codebase Audit (`agent-research-swarm audit`)

```bash
# Zero-cost dry-run & prompt preview (0 network calls)
agent-research-swarm audit --target ./my-project --dry-run

# 12 parallel read-only auditors scoped to git diff + globs
agent-research-swarm audit \
  --target ./my-project \
  --focus "Audit auth, persistence, and error handling for edge-case bugs." \
  --include "src/**" \
  --git-diff working \
  --max-cost 0.50

# Fully offline zero-egress audit against a local loopback server
agent-research-swarm audit --target ./my-project --provider custom --base-url http://127.0.0.1:8080/v1 --model local-model
```

### Multi-Model Routing, Resume & Codex Workers

- **Any OpenRouter model:** `agent-research-swarm run --problem-file problem.txt --model <model-slug> --count 20 --search exa --max-cost 1.00`
- **Any local OpenAI-compatible server (`llama.cpp`, `vLLM`, `Ollama`):** `agent-research-swarm run --provider custom --base-url http://127.0.0.1:8080/v1 --model <name> --problem-file problem.txt --count 20 --search exa`
- **Managed local `llama-server` presets:** Supports `--provider muse-glimmer|qwen4-35b|qwen38-riemann|inkling` with `--auto-server`, `nvidia-smi` VRAM guard, guaranteed shutdown, and `RES_YIELD_FILE` cooperative yield (`exit 75`).
- **Resume thin/failed slots:** `agent-research-swarm run --resume ./runs/research-swarm-... --retry-thin`
- **Codex CLI (`codex-swarm`):** Runs the same orthogonal lenses via read-only ephemeral `codex exec` workers (desktop computer-use disabled).

</details>

<details>
<summary>Output Artifacts, Full Security Details & Offline Test Suite</summary>

- **Run outputs (`./runs/<run-id>/`):** `plan.json` (config + lint findings), `reports/01_<slug>.md` (full reports + provenance footers), `meta/01_<slug>.json` (tokens, spend, URLs, citation years), `SUMMARY.json`, and `SYNTHESIS_PACKET.md`.
- **Additional search modes:** `tavily` (1k/mo free), `parallel-fast` / `parallel-turbo` (`$1/1k` OpenRouter fallback), `hybrid` / `local-hybrid` (graceful fallback if optional `local-search` is absent).
- **SSRF & secret containment:** Blocks `localhost`, `.local`, `.internal`, `127.0.0.0/8`, RFC 1918, `169.254.0.0/16`, CGNAT `100.64.0.0/10`, `::1`, non-HTTP(S) schemes, and redirect hops to private IPs; blocks `.env*` (except `.env.example`), `*.pem`, `*.key`, `id_rsa*`, `.aws/credentials`, `*token*.json`, and `*.tfstate*`.
- **Offline test suite (zero network calls, `$0`):**

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

</details>

## License

[MIT](LICENSE) — Copyright (c) 2026 BlipOnNobodysRadar (BlipForge).
