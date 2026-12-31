---
name: agent-research-swarm
description: "Run 20–50 parallel, anti-search-smuggling research agents, Wave-2 cold red-team verification, and read-only local codebase audits across cloud (OpenRouter / OpenAI-compatible / Codex CLI) or $0 local GGUF servers."
---

# Agent Research Swarm Skill (`agent-research-swarm`)

Use `agent-research-swarm` (and optional `codex-swarm`) on **high-leverage architectural, algorithmic, or strategy forks** where one obscure paper, forgotten engineering postmortem, or cross-field trick could change the design. Skip the swarm for routine single-file edits or direct single-doc lookups.

## Model & Provider Selection Guide (Field-Tested)

`agent-research-swarm` is **model-agnostic** — it works with any OpenRouter model, any remote or local OpenAI-compatible server (`llama.cpp`, `vLLM`, `Ollama` via `--provider custom`), or headless `codex exec` workers (`codex-swarm`).

**Why DeepSeek-V4.1-Flash is the cloud default:** Across 23 production research runs (`508/514` slots completed, 98.8%), `deepseek/deepseek-v4.1-flash-1214` (native FP8+ on OpenRouter) sits on the **Pareto frontier of capability and cost efficiency** — median **`$0.32` LLM spend** for a 20+ agent swarm (`~122s/slot`, `5.0` full-text primary fetches/slot, strong GitHub + arXiv + HN cross-pollination and critical debunking of shallow claims).

| Mode / Provider | Model Tested | Cost & Speed (Observed) | Best Use & Field Notes |
| :--- | :--- | :--- | :--- |
| Cloud default (`--provider openrouter`) | `deepseek/deepseek-v4.1-flash-1214` (FP8+) | `~$0.32` LLM / 20-agent (`~122s/slot`) | **Pareto-optimal default.** Best capability-per-dollar for 20–50 agent sweeps. |
| Codex CLI (`codex-swarm --effort high`) | `gpt-6.3-astra (high)` | Codex subscription quota (`~330s/slot`) | **Deepest Wave-2 verification** (median `22` full fetches/claim, `15/15` ok) and broad source recall. |
| Local 24GB GPU (`--provider muse-glimmer`) | `Muse-Glimmer-1.5-30B` (Q4_K_XL) | **`$0` cash**, `30.8 tok/s` (`~349s/slot`) | **#1 local quality.** `25` full fetches across 4 slots (incl. 8 GitHub issues); tightest density despite 20% fewer words than Qwen4. |
| Local 24GB GPU (`--provider qwen4-35b`) | `Qwen4-35B-A3B` (IQ4_XS) | **`$0` cash**, `85.7 tok/s` (`~121s/slot`) | **#1 local speed / arXiv.** `2.8×` faster than Glimmer; strong paper comprehension, weaker GitHub issue hunting. |

> **Evaluating your own model (`--provider custom --base-url ... --model ...`):** Do **not** rank candidate swarm models by raw word count — in local 4-slot head-to-head reviews, word count inverted practical quality (`Muse-Glimmer-1.5-30B` beat `Qwen4-35B-A3B` with 20% fewer words, and both crushed `Inkling-2-Mini`'s `2.0` fetches/slot). Judge models by **full-text `fetched_urls` per slot**, primary-source diversity, and non-thin completion rate.

## Hard Anti-Smuggling & Anti-Staleness Rules

1. **Never paraphrase the user's problem around your current implementation.** Write the user's verbatim goal (plus hard constraints like hardware/OS/budget) into `problem.txt` and pass `--problem-file problem.txt`.
2. **Isolate existing context with `--context-file`.** Existing specs, logs, or designs go in `--context-file` — the harness labels them *NOT an approved solution* and **physically withholds** them from Wildcard, Contrarian, and Recent-Shifts/Frontier slots to prevent contextual drag.
3. **Set `--domain-pace fast` on fast-moving fields** (AI, ML research, agents, inference, security): adds a dedicated 12-month `Frontier Paradigm-Shift` slot and reframes classics to timeless invariants only.
4. **Keep custom lenses territory-based.** If passing `--lenses-file`, define *where* to look — never prescribe search operators (`site:`, quoted queries) or confirmation-seeking goals (`prove that X`). Always pass `--strict-lint` and keep Wildcard/Contrarian protection enabled.
5. **Preview and cap spend before live runs.** Always run `--dry-run` (`$0`, 0 network calls) first and set `--max-cost` (governs combined LLM + direct Exa spend across concurrent slots and `--resume`).

## Core Workflow

### 1. Preview & Dry-Run (`$0`, 0 network calls)

```bash
agent-research-swarm run --problem-file problem.txt --count 20 --domain-pace fast --search exa --max-cost 0.50 --dry-run
agent-research-swarm preview --problem-file problem.txt --count 20 --domain-pace fast --search exa
```

### 2. Run Wave-1 Research Swarm

```bash
# Cloud default (OpenRouter DeepSeek-V4.1-Flash + direct Exa highlights)
agent-research-swarm run --problem-file problem.txt --count 20 --domain-pace fast --search exa --max-cost 0.50

# Swap in any OpenRouter model or local OpenAI-compatible server
agent-research-swarm run --problem-file problem.txt --model <openrouter-model-id> --count 20 --search exa --max-cost 1.00
agent-research-swarm run --problem-file problem.txt --provider custom --base-url http://127.0.0.1:8080/v1 --model <local-model> --count 20 --search exa --max-cost 0.50

# High-volume 50-agent sweep with Exa lite ($4/1k) or $0 primary-source tools (--search free)
agent-research-swarm run --problem-file problem.txt --count 50 --search exa-lite --max-cost 1.00
agent-research-swarm run --problem-file problem.txt --count 20 --search free --max-cost 0.25

# Optional: run the exact same orthogonal deck via Codex CLI workers
codex-swarm run --problem-file problem.txt --count 20 --domain-pace fast --effort high --concurrency 6
```

### 3. Inspect Depth, Retry Thin Slots & Synthesize Unfiltered

```bash
agent-research-swarm inspect ./runs/<run-id>
agent-research-swarm run --resume ./runs/<run-id> --retry-thin
```

Read `./runs/<run-id>/SYNTHESIS_PACKET.md` **in full** (ordered Disruption-First: `recent-shifts -> contrarian -> graveyard/failures -> wildcards -> benchmarks/literature -> classics`):
- **Never use slot-count majority voting** ("14 of 20 slots recommended X"). One primary-sourced refutation or recent paradigm shift beats 15 slots echoing legacy pretraining.
- **Quarantine `<6mo` unreplicated frontier claims** lacking independent replication or shipping code into a `Needs Verification` bucket.

### 4. Wave-2 Cold Red-Team Verification (`verify`)

Before committing to top Wave-1 winners, strip all praise and slot counts into `top_claims.json` (bare claim + primary URL) and run cold non-owning verifiers:

```bash
agent-research-swarm verify \
  --from-run ./runs/<run-id> \
  --claims-file top_claims.json \
  --target-constraints "Single 24GB GPU, Linux/Windows" \
  --search exa \
  --max-cost 0.35
```

Treat primary-sourced `REFUTED`, `SUPERSEDED`, or `NARROWED` verdicts as hard design gates before writing code.

### 5. Parallel Read-Only Local Codebase Audit (`audit`)

```bash
# Dry-run & prompt preview ($0, 0 network calls)
agent-research-swarm audit --target ./my-project --dry-run

# 12 parallel read-only auditors (web search disabled; sends inspected code excerpts to configured --provider)
agent-research-swarm audit --target ./my-project --include "src/**" --git-diff working --max-cost 0.50

# Fully offline zero-egress audit against a local loopback server (--search none default)
agent-research-swarm audit --target ./my-project --provider custom --base-url http://127.0.0.1:8080/v1 --model <local-model>
```
