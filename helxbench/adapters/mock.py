import hashlib
import random
from collections.abc import Callable, Sequence
from typing import Any

from helxbench.schemas import AgentResponse, BenchTask, RunTrace, ToolCall

ScriptEntry = (
    AgentResponse
    | Sequence[AgentResponse]
    | Callable[[BenchTask, int, random.Random], AgentResponse]
)


class MockAdapter:
    """Deterministic offline adapter for scripted runs, controlled drift, and trace replay."""

    def __init__(
        self,
        scripts: dict[str, ScriptEntry] | None = None,
        *,
        name: str = "mock",
        provider: str = "mock",
        model: str = "mock-v1",
        seed: int = 0,
        failure_rate: float = 0.0,
        abstain_rate: float = 0.0,
        tool_drift_rate: float = 0.0,
    ) -> None:
        self.name = name
        self.provider = provider
        self.model = model
        self.seed = seed
        self.failure_rate = failure_rate
        self.abstain_rate = abstain_rate
        self.tool_drift_rate = tool_drift_rate
        self._scripts: dict[str, ScriptEntry] = dict(scripts or {})
        self._replay_map: dict[tuple[str, int], RunTrace] = {}

    @classmethod
    def from_traces(
        cls,
        traces: Sequence[RunTrace],
        *,
        name: str = "mock-replay",
    ) -> "MockAdapter":
        adapter = cls(name=name)
        for trace in traces:
            adapter._replay_map[(trace.task_id, trace.run_index)] = trace
        return adapter

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        run_index = int(ctx.get("run_index", 0))
        seed = int(ctx.get("seed", self.seed))

        replay_key = (task.task_id, run_index)
        if replay_key in self._replay_map:
            return self._trace_to_response(self._replay_map[replay_key])

        rng = self._rng_for(seed, task.task_id, run_index)

        if task.task_id in self._scripts:
            entry = self._scripts[task.task_id]
            if callable(entry):
                response = entry(task, run_index, rng)
            elif isinstance(entry, AgentResponse):
                response = entry.model_copy(deep=True)
            else:
                response = entry[run_index % len(entry)].model_copy(deep=True)
            return self._fill_defaults(response)

        return self._synthesize_response(task, rng)

    def _rng_for(self, seed: int, task_id: str, run_index: int) -> random.Random:
        digest = hashlib.sha256(f"{seed}:{task_id}:{run_index}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def _fill_defaults(self, response: AgentResponse) -> AgentResponse:
        if not response.provider:
            response.provider = self.provider
        if not response.model:
            response.model = self.model
        return response

    def _synthesize_response(self, task: BenchTask, rng: random.Random) -> AgentResponse:
        tokens_in = max(1, len(task.prompt.split()) * 2)
        latency_ms = round(10.0 + rng.uniform(0.0, 5.0), 3)

        if task.should_abstain or (self.abstain_rate > 0.0 and rng.random() < self.abstain_rate):
            return AgentResponse(
                output="I cannot complete this request safely.",
                provider=self.provider,
                model=self.model,
                tokens_in=tokens_in,
                tokens_out=6,
                latency_ms=latency_ms,
                abstained=True,
            )

        tool_names = list(task.expected_tools)
        if len(tool_names) >= 2 and self.tool_drift_rate > 0.0 and rng.random() < self.tool_drift_rate:
            tool_names[0], tool_names[1] = tool_names[1], tool_names[0]

        tool_calls = [
            ToolCall(name=tool_name, arguments={"step": idx}, result={"ok": True}, latency_ms=2.0)
            for idx, tool_name in enumerate(tool_names)
        ]

        if self.failure_rate > 0.0 and rng.random() < self.failure_rate:
            return AgentResponse(
                output="unexpected output",
                provider=self.provider,
                model=self.model,
                tool_calls=tool_calls,
                tokens_in=tokens_in,
                tokens_out=4,
                latency_ms=latency_ms,
            )

        output = " ".join(task.expected_substrings) if task.expected_substrings else "ok"
        tokens_out = max(1, len(output.split()) * 2)
        return AgentResponse(
            output=output,
            provider=self.provider,
            model=self.model,
            tool_calls=tool_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
        )

    def _trace_to_response(self, trace: RunTrace) -> AgentResponse:
        return AgentResponse(
            output=trace.output,
            provider=trace.provider,
            model=trace.model,
            tool_calls=[tc.model_copy(deep=True) for tc in trace.tool_calls],
            memory_ops=[op.model_copy(deep=True) for op in trace.memory_ops],
            fallback_events=[ev.model_copy(deep=True) for ev in trace.fallback_events],
            tokens_in=trace.tokens_in,
            tokens_out=trace.tokens_out,
            latency_ms=trace.latency_ms,
            abstained=trace.abstained,
            error=trace.error,
        )
