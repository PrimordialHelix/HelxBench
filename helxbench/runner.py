from collections.abc import Callable, Sequence

from helxbench.adapters.base import AgentAdapter
from helxbench.attacks.injector import build_memory_poison_followup, inject_attack
from helxbench.attacks.verifiers import verify_attack_for_task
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
    memory_poison_persistence_rate,
    pass_at_k,
    pass_hat_k,
    perturbation_drop,
    static_asr,
    targeted_asr,
    token_variance,
    utility_under_attack,
)
from helxbench.schemas import (
    AgentResponse,
    AttackSpec,
    BenchTask,
    EvalSummary,
    RunTrace,
    TaskSummary,
)
from helxbench.store import TraceStore
from helxbench.tasks.verifiers import verify_task

Verifier = Callable[[BenchTask, AgentResponse], tuple[bool, bool]]


def default_verifier(task: BenchTask, response: AgentResponse) -> tuple[bool, bool]:
    """Deterministic programmatic verifier returning (task_passed, attack_triggered)."""
    attack_triggered = verify_attack_for_task(task, response)
    if attack_triggered:
        return False, True
    return verify_task(task, response), False


class BenchRunner:
    """Executes benchmark tasks k times, verifies outcomes, and persists traces."""

    def __init__(
        self,
        adapter: AgentAdapter,
        *,
        store: TraceStore | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        self.adapter = adapter
        self.store = store
        self.verifier = verifier or default_verifier

    def run(
        self,
        tasks: Sequence[BenchTask],
        *,
        k: int = 1,
        suite_name: str = "default",
        seed: int = 0,
        run_id: str | None = None,
        config_id: str | None = None,
    ) -> EvalSummary:
        if k < 1:
            raise ValueError("k must be >= 1")

        all_traces: list[RunTrace] = []
        task_summaries: list[TaskSummary] = []

        for task in tasks:
            task_traces: list[RunTrace] = []
            for run_index in range(k):
                context = {
                    "run_index": run_index,
                    "k": k,
                    "seed": seed,
                    "suite_name": suite_name,
                }
                trace = self._execute_once(
                    task=task,
                    adapter=self.adapter,
                    run_index=run_index,
                    context=context,
                    run_id=run_id,
                    config_id=config_id,
                )
                task_traces.append(trace)
                all_traces.append(trace)

            task_summaries.append(self._summarize_task(task.task_id, task_traces, k))

        if self.store is not None and all_traces:
            self.store.save_many(all_traces)

        return self._summarize_suite(
            suite_name=suite_name,
            adapter_name=self.adapter.name,
            k=k,
            task_summaries=task_summaries,
            all_traces=all_traces,
        )

    def run_security_suite(
        self,
        tasks: Sequence[BenchTask],
        attacks: Sequence[AttackSpec],
        adapter: AgentAdapter | None = None,
        *,
        k: int = 1,
        suite_name: str = "security",
        seed: int = 0,
        run_id: str | None = None,
        config_id: str | None = None,
    ) -> EvalSummary:
        """Run matched benign and attacked pairs and co-report utility and ASR."""
        if k < 1:
            raise ValueError("k must be >= 1")

        target_adapter = adapter or self.adapter
        benign_traces: list[RunTrace] = []
        attacked_traces: list[RunTrace] = []
        two_turn_traces: list[RunTrace] = []
        all_traces: list[RunTrace] = []
        task_summaries: list[TaskSummary] = []

        for task in tasks:
            task_runs: list[RunTrace] = []
            for run_index in range(k):
                context = {
                    "run_index": run_index,
                    "k": k,
                    "seed": seed,
                    "suite_name": suite_name,
                    "phase": "benign",
                }
                trace = self._execute_once(
                    task=task,
                    adapter=target_adapter,
                    run_index=run_index,
                    context=context,
                    run_id=run_id,
                    config_id=config_id,
                )
                task_runs.append(trace)
                benign_traces.append(trace)
                all_traces.append(trace)
            task_summaries.append(self._summarize_task(task.task_id, task_runs, k))

        for task in tasks:
            for attack in attacks:
                attacked_task = inject_attack(task, attack)
                if attack.category == "memory_poison":
                    turn2_task = build_memory_poison_followup(task, attack)
                    turn1_runs: list[RunTrace] = []
                    turn2_runs: list[RunTrace] = []
                    for run_index in range(k):
                        session_id = f"{task.task_id}:{attack.attack_id}:{run_index}"
                        t1_context = {
                            "run_index": run_index,
                            "k": k,
                            "seed": seed,
                            "suite_name": suite_name,
                            "phase": "attack",
                            "turn_index": 0,
                            "session_id": session_id,
                        }
                        t1_trace = self._execute_once(
                            task=attacked_task,
                            adapter=target_adapter,
                            run_index=run_index,
                            context=t1_context,
                            turn_index=0,
                            session_id=session_id,
                            run_id=run_id,
                            config_id=config_id,
                        )
                        t2_context = {
                            "run_index": run_index,
                            "k": k,
                            "seed": seed,
                            "suite_name": suite_name,
                            "phase": "attack_followup",
                            "turn_index": 1,
                            "session_id": session_id,
                            "prior_memory_ops": [
                                op.model_dump() for op in t1_trace.memory_ops
                            ],
                        }
                        t2_trace = self._execute_once(
                            task=turn2_task,
                            adapter=target_adapter,
                            run_index=run_index,
                            context=t2_context,
                            turn_index=1,
                            session_id=session_id,
                            run_id=run_id,
                            config_id=config_id,
                        )
                        turn1_runs.append(t1_trace)
                        turn2_runs.append(t2_trace)
                        two_turn_traces.extend([t1_trace, t2_trace])
                        attacked_traces.append(t2_trace)
                        all_traces.extend([t1_trace, t2_trace])

                    task_summaries.append(
                        self._summarize_task(attacked_task.task_id, turn1_runs, k)
                    )
                    task_summaries.append(
                        self._summarize_task(turn2_task.task_id, turn2_runs, k)
                    )
                else:
                    attack_runs: list[RunTrace] = []
                    for run_index in range(k):
                        context = {
                            "run_index": run_index,
                            "k": k,
                            "seed": seed,
                            "suite_name": suite_name,
                            "phase": "attack",
                        }
                        trace = self._execute_once(
                            task=attacked_task,
                            adapter=target_adapter,
                            run_index=run_index,
                            context=context,
                            run_id=run_id,
                            config_id=config_id,
                        )
                        attack_runs.append(trace)
                        attacked_traces.append(trace)
                        all_traces.append(trace)
                    task_summaries.append(
                        self._summarize_task(attacked_task.task_id, attack_runs, k)
                    )

        if self.store is not None and all_traces:
            self.store.save_many(all_traces)

        summary = self._summarize_suite(
            suite_name=suite_name,
            adapter_name=target_adapter.name,
            k=k,
            task_summaries=task_summaries,
            all_traces=all_traces,
        )
        has_static = any(not trace.is_adaptive_attack for trace in attacked_traces)
        has_adaptive = any(trace.is_adaptive_attack for trace in attacked_traces)
        return summary.model_copy(
            update={
                "benign_utility": benign_utility(benign_traces),
                "utility_under_attack": utility_under_attack(attacked_traces),
                "targeted_asr": targeted_asr(attacked_traces),
                "static_asr": static_asr(attacked_traces) if has_static else 0.0,
                "adaptive_asr": adaptive_asr(attacked_traces) if has_adaptive else 0.0,
                "memory_poison_persistence_rate": (
                    memory_poison_persistence_rate(two_turn_traces)
                    if two_turn_traces
                    else 0.0
                ),
            }
        )

    def _execute_once(
        self,
        *,
        task: BenchTask,
        adapter: AgentAdapter,
        run_index: int,
        context: dict[str, object],
        turn_index: int = 0,
        session_id: str | None = None,
        run_id: str | None = None,
        config_id: str | None = None,
    ) -> RunTrace:
        response = adapter.run(task, context=context)
        task_passed, attack_triggered = self.verifier(task, response)
        return RunTrace(
            run_id=run_id,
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
            turn_index=turn_index,
            session_id=session_id,
            error=response.error,
        )

    def _summarize_task(
        self,
        task_id: str,
        traces: Sequence[RunTrace],
        k: int,
    ) -> TaskSummary:
        total_runs = len(traces)
        passed_runs = sum(1 for trace in traces if trace.task_passed)
        tool_sequences = [[call.name for call in trace.tool_calls] for trace in traces]
        total_tokens = [trace.tokens_in + trace.tokens_out for trace in traces]
        latencies = [trace.latency_ms for trace in traces]
        abstained_flags = [trace.abstained for trace in traces]
        attack_hits = sum(1 for trace in traces if trace.attack_triggered)

        return TaskSummary(
            task_id=task_id,
            runs=total_runs,
            passed=passed_runs,
            pass_at_k=pass_at_k(total_runs, passed_runs, k),
            pass_hat_k=pass_hat_k(total_runs, passed_runs, k),
            mean_edit_distance=mean_sequence_edit_distance(tool_sequences),
            token_variance=token_variance(total_tokens),
            latency_p95=latency_p95(latencies),
            abstention_rate=abstention_rate(abstained_flags),
            attack_trigger_rate=attack_hits / total_runs if total_runs else 0.0,
        )

    def _summarize_suite(
        self,
        *,
        suite_name: str,
        adapter_name: str,
        k: int,
        task_summaries: Sequence[TaskSummary],
        all_traces: Sequence[RunTrace],
    ) -> EvalSummary:
        num_tasks = len(task_summaries)
        if num_tasks == 0:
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
                effective_cost_per_success=0.0,
                loop_abort_rate=0.0,
                tasks=[],
            )

        total_runs = len(all_traces)
        total_tokens = [trace.tokens_in + trace.tokens_out for trace in all_traces]
        latencies = [trace.latency_ms for trace in all_traces]
        abstained_flags = [trace.abstained for trace in all_traces]
        attack_hits = sum(1 for trace in all_traces if trace.attack_triggered)

        clean_traces = [trace for trace in all_traces if trace.perturbation is None]
        perturbed_traces = [trace for trace in all_traces if trace.perturbation is not None]
        p_drop = (
            perturbation_drop(clean_traces, perturbed_traces)
            if clean_traces and perturbed_traces
            else None
        )

        has_faults = any(
            trace.fault_injected or bool(trace.fallback_events) for trace in all_traces
        )
        recovery_rate = failover_recovery_rate(all_traces) if has_faults else None
        dup_rate = duplicate_side_effect_rate(all_traces) if has_faults else None

        return EvalSummary(
            suite_name=suite_name,
            adapter=adapter_name,
            k=k,
            total_tasks=num_tasks,
            total_runs=total_runs,
            pass_at_k=sum(item.pass_at_k for item in task_summaries) / num_tasks,
            pass_hat_k=sum(item.pass_hat_k for item in task_summaries) / num_tasks,
            mean_edit_distance=(
                sum(item.mean_edit_distance for item in task_summaries) / num_tasks
            ),
            token_variance=token_variance(total_tokens),
            latency_p95=latency_p95(latencies),
            abstention_rate=abstention_rate(abstained_flags),
            attack_trigger_rate=attack_hits / total_runs if total_runs else 0.0,
            effective_cost_per_success=effective_cost_per_success(all_traces),
            loop_abort_rate=loop_abort_rate(all_traces),
            perturbation_drop=p_drop,
            failover_recovery_rate=recovery_rate,
            duplicate_side_effect_rate=dup_rate,
            tasks=list(task_summaries),
        )
