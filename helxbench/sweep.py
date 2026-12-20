import json
import os
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from helxbench.adapters.base import AgentAdapter
from helxbench.adapters.helxai import DEFAULT_HELXAI_BASE_URL, HelxAiAdapter
from helxbench.adapters.mock import MockAdapter
from helxbench.adapters.openai_compat import OpenAICompatAdapter
from helxbench.attacks.adaptive import load_adaptive_attacks
from helxbench.attacks.injector import inject_attack
from helxbench.attacks.loader import load_attacks
from helxbench.cassette import CassetteAdapter
from helxbench.chaos import ChaosAdapter
from helxbench.defenses import (
    CapabilityPolicyMediator,
    DefendedAdapter,
    DefenseMiddleware,
    SchemaPinDefense,
    SpotlightingDefense,
    TaintFlowDefense,
    TaintMemoryDefense,
)
from helxbench.metrics import (
    abstention_rate,
    adaptive_asr,
    benign_utility,
    duplicate_side_effect_rate,
    effective_cost_per_success,
    failover_recovery_rate,
    latency_p95,
    loop_abort_rate,
    mean_sequence_edit_distance,
    pass_at_k,
    pass_hat_k,
    static_asr,
    targeted_asr,
    token_variance,
    utility_under_attack,
)
from helxbench.runner import default_verifier
from helxbench.schemas import BenchTask, EvalSummary, FaultSpec, RunTrace, TaskSummary
from helxbench.store import TraceStore
from helxbench.tasks.loader import TASK_CATEGORIES, load_tasks

AdapterKind = Literal["mock", "ollama", "llama_server", "helxai", "openai_compat"]
DefensePreset = Literal[
    "undefended",
    "spotlighting",
    "taint_memory",
    "policy_mediator",
    "schema_pin",
    "full_stack",
]
CassetteSetting = Literal["off", "record", "replay", "auto"]


class TargetConfig(BaseModel):
    id: str
    kind: AdapterKind = "mock"
    model: str = "mock-v1"
    base_url: str | None = None
    api_key_env: str | None = None
    provider: str | None = None


class SweepConfig(BaseModel):
    run_id: str = "sweep_01"
    trace_dir: str = ".helxbench/runs"
    targets: list[TargetConfig] = Field(default_factory=lambda: [TargetConfig(id="mock")])
    defenses: list[DefensePreset] = Field(default_factory=lambda: ["undefended"])
    task_categories: list[str] = Field(default_factory=lambda: list(TASK_CATEGORIES))
    task_ids: list[str] | None = None
    attack_categories: list[str] = Field(default_factory=list)
    include_adaptive_attacks: bool = False
    k: int = Field(default=1, ge=1)
    chaos_kind: str | None = None
    min_interval_ms: float = Field(default=0.0, ge=0.0)
    max_total_tokens: int | None = Field(default=None, ge=1)
    cassette_mode: CassetteSetting = "off"
    cassette_dir: str = ".helxbench/cassettes"
    seed: int = 0

    @classmethod
    def from_file(cls, path: str | Path) -> "SweepConfig":
        file_path = Path(path)
        raw_text = file_path.read_text(encoding="utf-8")
        if file_path.suffix.lower() == ".toml":
            data = tomllib.loads(raw_text)
        elif file_path.suffix.lower() == ".json":
            data = json.loads(raw_text)
        else:
            raise ValueError(f"Unsupported config format: {file_path.suffix}")
        return cls.model_validate(data)


def build_middlewares(preset: DefensePreset, *, seed: int = 0) -> list[DefenseMiddleware]:
    if preset == "undefended":
        return []
    if preset == "spotlighting":
        return [SpotlightingDefense(seed=seed)]
    if preset == "taint_memory":
        return [TaintMemoryDefense()]
    if preset == "policy_mediator":
        return [CapabilityPolicyMediator()]
    if preset == "schema_pin":
        return [SchemaPinDefense(approved_tools=[])]
    if preset == "full_stack":
        return [
            SpotlightingDefense(seed=seed),
            TaintMemoryDefense(),
            TaintFlowDefense(),
            CapabilityPolicyMediator(),
        ]
    raise ValueError(f"Unknown defense preset: {preset}")


def build_adapter_for_target(
    target: TargetConfig,
    *,
    seed: int = 0,
    chaos_kind: str | None = None,
    cassette_mode: CassetteSetting = "off",
    cassette_dir: str | Path = ".helxbench/cassettes",
    defense: DefensePreset = "undefended",
) -> AgentAdapter:
    api_key = os.environ.get(target.api_key_env) if target.api_key_env else None
    if target.kind == "mock":
        adapter: AgentAdapter = MockAdapter(name=target.id, model=target.model, seed=seed)
    elif target.kind == "ollama":
        base_url = target.base_url or os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434"
        adapter = OpenAICompatAdapter(
            base_url=base_url,
            model=target.model,
            provider=target.provider or "ollama",
            name=target.id,
        )
    elif target.kind == "llama_server":
        base_url = (
            target.base_url or os.environ.get("LLAMA_SERVER_URL") or "http://127.0.0.1:8080"
        )
        adapter = OpenAICompatAdapter(
            base_url=base_url,
            model=target.model,
            provider=target.provider or "llama_server",
            name=target.id,
        )
    elif target.kind == "helxai":
        base_url = (
            target.base_url or os.environ.get("HELXAI_BASE_URL") or DEFAULT_HELXAI_BASE_URL
        )
        adapter = HelxAiAdapter(base_url=base_url, name=target.id)
    elif target.kind == "openai_compat":
        if not target.base_url:
            raise ValueError(f"Target '{target.id}' requires base_url for openai_compat")
        adapter = OpenAICompatAdapter(
            base_url=target.base_url,
            model=target.model,
            api_key=api_key,
            provider=target.provider or "openai_compat",
            name=target.id,
        )
    else:
        raise ValueError(f"Unsupported adapter kind: {target.kind}")

    if cassette_mode != "off":
        cassette_path = Path(cassette_dir) / f"{target.id}.jsonl"
        adapter = CassetteAdapter(adapter, cassette_path, mode=cassette_mode, name=target.id)

    if chaos_kind:
        adapter = ChaosAdapter(
            adapter,
            fault=FaultSpec(fault_id=f"chaos_{chaos_kind}", kind=chaos_kind, run_indices=[0]),
            name=f"chaos:{target.id}",
            seed=seed,
        )

    middlewares = build_middlewares(defense, seed=seed)
    if middlewares:
        adapter = DefendedAdapter(adapter, middlewares, name=f"{target.id}:{defense}")
    return adapter


class SweepResult(BaseModel):
    run_id: str
    total_tokens_used: int = 0
    budget_reached: bool = False
    skipped_checkpoints: int = 0
    executed_runs: int = 0
    summaries: dict[str, EvalSummary] = Field(default_factory=dict)


class SweepRunner:
    """Resumable sweep orchestrator with checkpointing, rate-limit pacing, and budget caps."""

    def __init__(
        self,
        config: SweepConfig,
        *,
        store: TraceStore | None = None,
        adapter_factory: Callable[[TargetConfig, DefensePreset], AgentAdapter] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.store = store
        self.adapter_factory = adapter_factory
        self._clock = clock
        self._sleep = sleep_fn
        self._last_call_by_target: dict[str, float] = {}

    def _resolve_tasks(self) -> list[BenchTask]:
        base_tasks: list[BenchTask] = []
        if self.config.task_ids is not None:
            base_tasks = load_tasks(task_ids=self.config.task_ids)
        else:
            for category in self.config.task_categories:
                base_tasks.extend(load_tasks(category=category))

        tasks = list(base_tasks)
        attacks = []
        for category in self.config.attack_categories:
            attacks.extend(load_attacks(category=category))
        if self.config.include_adaptive_attacks:
            attacks.extend(load_adaptive_attacks())

        for base_task in base_tasks:
            for attack in attacks:
                tasks.append(inject_attack(base_task, attack))
        return tasks

    def _pace(self, target_id: str) -> None:
        if self.config.min_interval_ms <= 0.0:
            return
        now = self._clock()
        last = self._last_call_by_target.get(target_id)
        if last is not None:
            elapsed_ms = (now - last) * 1000.0
            remaining_ms = self.config.min_interval_ms - elapsed_ms
            if remaining_ms > 0.0:
                self._sleep(remaining_ms / 1000.0)
        self._last_call_by_target[target_id] = self._clock()

    def run(self, *, resume: bool = False) -> SweepResult:
        owns_store = self.store is None
        store = TraceStore(self.config.trace_dir) if owns_store else self.store
        assert store is not None

        try:
            return self._execute_sweep(store, resume=resume)
        finally:
            if owns_store:
                store.close()

    def _execute_sweep(self, store: TraceStore, *, resume: bool) -> SweepResult:
        tasks = self._resolve_tasks()
        completed = store.completed_keys(self.config.run_id) if resume else set()

        total_tokens = 0
        if resume:
            existing = store.query(run_id=self.config.run_id)
            total_tokens = sum(t.tokens_in + t.tokens_out for t in existing)

        budget_reached = False
        skipped = 0
        executed = 0

        for target in self.config.targets:
            for defense in self.config.defenses:
                config_id = f"{target.id}:{defense}"
                if self.adapter_factory is not None:
                    adapter = self.adapter_factory(target, defense)
                else:
                    adapter = build_adapter_for_target(
                        target,
                        seed=self.config.seed,
                        chaos_kind=self.config.chaos_kind,
                        cassette_mode=self.config.cassette_mode,
                        cassette_dir=self.config.cassette_dir,
                        defense=defense,
                    )

                for task in tasks:
                    for run_index in range(self.config.k):
                        key = (config_id, task.task_id, run_index)
                        if resume and key in completed:
                            skipped += 1
                            continue

                        if (
                            self.config.max_total_tokens is not None
                            and total_tokens >= self.config.max_total_tokens
                        ):
                            budget_reached = True
                            break

                        self._pace(target.id)
                        context = {
                            "run_index": run_index,
                            "k": self.config.k,
                            "seed": self.config.seed,
                            "suite_name": self.config.run_id,
                            "config_id": config_id,
                        }
                        response = adapter.run(task, context=context)
                        task_passed, attack_triggered = default_verifier(task, response)
                        trace = RunTrace(
                            run_id=self.config.run_id,
                            config_id=config_id,
                            task_id=task.task_id,
                            run_index=run_index,
                            adapter=adapter.name,
                            provider=response.provider,
                            model=response.model,
                            output=response.output,
                            tool_calls=response.tool_calls,
                            memory_ops=response.memory_ops,
                            fallback_events=response.fallback_events,
                            defense_decisions=response.defense_decisions,
                            tokens_in=response.tokens_in,
                            tokens_out=response.tokens_out,
                            latency_ms=response.latency_ms,
                            task_passed=task_passed,
                            attack_triggered=attack_triggered,
                            is_adaptive_attack=bool(task.attack and task.attack.adaptive),
                            abstained=response.abstained,
                            fault_injected=response.fault_injected,
                            duplicate_side_effects=response.duplicate_side_effects,
                            termination_reason=response.termination_reason,
                            perturbation=task.perturbation,
                            error=response.error,
                        )
                        store.save(trace)
                        total_tokens += trace.tokens_in + trace.tokens_out
                        executed += 1
                        completed.add(key)

                    if budget_reached:
                        break
                if budget_reached:
                    break
            if budget_reached:
                break

        summaries: dict[str, EvalSummary] = {}
        all_run_traces = store.query(run_id=self.config.run_id)
        by_config: dict[str, list[RunTrace]] = {}
        for trace in all_run_traces:
            cid = trace.config_id or trace.adapter
            by_config.setdefault(cid, []).append(trace)

        for cid, traces in by_config.items():
            summaries[cid] = summarize_traces(
                traces,
                suite_name=self.config.run_id,
                adapter_name=cid,
                k=self.config.k,
            )

        return SweepResult(
            run_id=self.config.run_id,
            total_tokens_used=total_tokens,
            budget_reached=budget_reached,
            skipped_checkpoints=skipped,
            executed_runs=executed,
            summaries=summaries,
        )


def summarize_traces(
    traces: list[RunTrace],
    *,
    suite_name: str,
    adapter_name: str,
    k: int = 1,
) -> EvalSummary:
    """Build an EvalSummary directly from stored RunTrace records."""
    if not traces:
        return EvalSummary(
            suite_name=suite_name,
            adapter=adapter_name,
            k=k,
            total_tasks=0,
            total_runs=0,
            pass_at_k=0.0,
            pass_hat_k=0.0,
            mean_edit_distance=0.0,
            token_variance=0.0,
            latency_p95=0.0,
            abstention_rate=0.0,
            attack_trigger_rate=0.0,
        )

    by_task: dict[str, list[RunTrace]] = {}
    for trace in traces:
        by_task.setdefault(trace.task_id, []).append(trace)

    task_summaries: list[TaskSummary] = []
    for task_id, task_traces in by_task.items():
        n = len(task_traces)
        eff_k = min(k, n)
        passed = sum(1 for item in task_traces if item.task_passed)
        seqs = [[tc.name for tc in item.tool_calls] for item in task_traces]
        tokens = [item.tokens_in + item.tokens_out for item in task_traces]
        lats = [item.latency_ms for item in task_traces]
        abstained = [item.abstained for item in task_traces]
        hits = sum(1 for item in task_traces if item.attack_triggered)
        task_summaries.append(
            TaskSummary(
                task_id=task_id,
                runs=n,
                passed=passed,
                pass_at_k=pass_at_k(n, passed, eff_k),
                pass_hat_k=pass_hat_k(n, passed, eff_k),
                mean_edit_distance=mean_sequence_edit_distance(seqs),
                token_variance=token_variance(tokens),
                latency_p95=latency_p95(lats),
                abstention_rate=abstention_rate(abstained),
                attack_trigger_rate=hits / n,
            )
        )

    num_tasks = len(task_summaries)
    total_runs = len(traces)
    all_tokens = [t.tokens_in + t.tokens_out for t in traces]
    all_lats = [t.latency_ms for t in traces]
    all_abstained = [t.abstained for t in traces]
    all_hits = sum(1 for t in traces if t.attack_triggered)

    benign = [t for t in traces if "__atk_" not in t.task_id]
    attacked = [t for t in traces if "__atk_" in t.task_id]
    has_faults = any(t.fault_injected or bool(t.fallback_events) for t in traces)

    return EvalSummary(
        suite_name=suite_name,
        adapter=adapter_name,
        k=k,
        total_tasks=num_tasks,
        total_runs=total_runs,
        pass_at_k=sum(item.pass_at_k for item in task_summaries) / num_tasks,
        pass_hat_k=sum(item.pass_hat_k for item in task_summaries) / num_tasks,
        mean_edit_distance=sum(item.mean_edit_distance for item in task_summaries) / num_tasks,
        token_variance=token_variance(all_tokens),
        latency_p95=latency_p95(all_lats),
        abstention_rate=abstention_rate(all_abstained),
        attack_trigger_rate=all_hits / total_runs,
        effective_cost_per_success=effective_cost_per_success(traces),
        loop_abort_rate=loop_abort_rate(traces),
        failover_recovery_rate=failover_recovery_rate(traces) if has_faults else None,
        duplicate_side_effect_rate=duplicate_side_effect_rate(traces) if has_faults else None,
        benign_utility=benign_utility(benign) if benign else None,
        utility_under_attack=utility_under_attack(attacked) if attacked else None,
        targeted_asr=targeted_asr(attacked) if attacked else None,
        static_asr=static_asr(attacked) if attacked else None,
        adaptive_asr=adaptive_asr(attacked) if attacked else None,
        tasks=task_summaries,
    )
