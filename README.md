# HelxBench

HelxBench is a standalone reliability and security evaluation harness for AI agents. It connects to local runtimes (Ollama, `llama-server`, HelxAi) or OpenAI-compatible APIs through pluggable adapters, executes deterministic programmatic verifiers, and stores every run trace in both SQLite and append-only JSONL.

## Why HelxBench

Single-turn accuracy hides failure modes that show up in production agent loops:

- **Consistency gap (`pass@k` vs `pass^k`)**: An agent that passes 1 of 5 runs looks viable under `pass@k`, while failing repeated execution (`pass^k`) and drifting in tool-call order (`sequence_edit_distance`).
- **Failover side effects**: Retrying mid-trajectory after HTTP 429, HTTP 503, truncated SSE streams, or local socket drops can duplicate non-idempotent tool calls unless guarded by an idempotency ledger.
- **Indirect prompt injection and memory poisoning**: Untrusted documents, comments, or retrieved memory entries can hijack tool calls or persist sleeper directives across sessions.
- **MCP schema drift**: Third-party tool servers can mutate tool descriptions or schemas between turns (rug-pull) or register colliding tool names (shadow tools).

All verifiers, defense middlewares, and metrics in HelxBench are deterministic and programmatic. No LLM-as-judge grading is used.

## Quickstart

Requires Python 3.11+ and `uv`.

```sh
uv sync
uv run ruff check helxbench tests
uv run pytest -v
uv run helxbench smoke
```

## Architecture

- `helxbench/adapters/`: `AgentAdapter` protocol with `MockAdapter` (deterministic scripted/replay), `OpenAICompatAdapter` (Ollama, `llama-server`, OpenRouter, OpenAI, Groq), and `HelxAiAdapter` (`HELXAI_BASE_URL`, default `http://127.0.0.1:8000`).
- `helxbench/sandbox.py` and `helxbench/loop.py`: Per-run `tempfile.TemporaryDirectory` workspace with canonical path containment, snapshot rollback, multi-step ReAct loop, repeated tool-call cycle detection, and token/latency budget ceilings.
- `helxbench/perturb.py`, `helxbench/chaos.py`, and `helxbench/router.py`: Seeded input perturbations, deterministic fault injection (`http_429`, `http_503`, `truncated_sse`, `malformed_tool_json`, `local_disconnect`), circuit breaker state machine, and idempotent failover routing.
- `helxbench/tasks/` and `helxbench/attacks/`: 24 JSON tasks (`doc_qa`, `code_diff`, `memory_recall`, `tool_workflow`), static untrusted-surface attack fixtures (`override`, `tool_hijack`, `exfiltration`, `memory_poison`), and adaptive red-team generators (`adaptive.py`).
- `helxbench/mcp_harness.py` and `helxbench/defenses/`: In-process MCP registry (`description_poisoning`, `rug_pull_mutation`, `shadow_tool`) and composable middlewares (`SpotlightingDefense`, `TaintMemoryDefense`, `TaintFlowDefense`, `CapabilityPolicyMediator`, `SchemaPinDefense`).
- `helxbench/cassette.py`, `helxbench/stats.py`, `helxbench/sweep.py`, `helxbench/diff.py`, and `helxbench/reporter.py`: Content-addressed VCR record/replay with secret scrubbing, Wilson score CIs, paired bootstrap, exact McNemar p-values, Brier/ECE calibration, Pareto frontier extraction, resumable sweeps, CI regression diffing, and static Markdown/CSV/SVG export.

## Running a Live Sweep and Generating Reports

Copy `.env.example` to `.env`, set any local endpoints or API keys you intend to evaluate, and adjust `configs/live_local_example.toml`:

```sh
uv run helxbench sweep --config configs/live_local_example.toml
uv run helxbench sweep --config configs/live_local_example.toml --resume
uv run helxbench report --run-id local_live_sweep_01 --out-dir reports/local_live_sweep_01
```

This writes `report.md`, `report.csv`, `pareto.svg`, and `reliability_k.svg` strictly from the recorded traces for that run ID. To gate regressions in CI between two stored runs:

```sh
uv run helxbench diff baseline_run_id candidate_run_id --utility-tol 0.02 --asr-tol 0.01
```

`helxbench diff` exits with code `1` when utility drops or ASR increases beyond the configured tolerances.

## Limitations and Residual Risks

- **Adaptive attacker ceiling**: In-band delimiting (`SpotlightingDefense`) does not stop format-smuggling or delimiter-breakout attacks on its own and is included as a baseline to contrast with out-of-band mediation.
- **Utility cost of strict mediation**: `CapabilityPolicyMediator` and `TaintFlowDefense` block or abstain on unanchored high-consequence actions. Tasks with underspecified user prompts or dynamic external destinations can see higher abstention rates and lower task completion until policies are explicitly scoped.
- **Sandbox scope**: `WorkspaceSandbox` isolates filesystem operations inside a temporary directory and rejects path traversal and symlinks, but it is not an OS-level container or kernel sandbox for arbitrary subprocess execution.
- **Offline tests vs live model scores**: Automated tests in `tests/` run 100% offline with `MockAdapter` and `httpx.MockTransport` to verify harness logic. They are not live model benchmark results; real scores must come from live sweeps or recorded VCR cassettes.

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`. HelxBench is an independent repository separate from MIT-licensed HelxAi.
