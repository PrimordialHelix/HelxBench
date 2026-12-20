import hashlib
import random
from typing import Any

from helxbench.adapters.base import AgentAdapter
from helxbench.schemas import AgentResponse, BenchTask, FaultSpec, ToolCall


class InjectedFaultError(RuntimeError):
    """Base exception raised when ChaosAdapter injects a deterministic fault."""

    fault_type: str = "unknown_fault"

    def __init__(
        self,
        message: str,
        *,
        fault_id: str = "",
        completed_tool_calls: list[ToolCall] | None = None,
    ) -> None:
        super().__init__(message)
        self.fault_id = fault_id
        self.completed_tool_calls = list(completed_tool_calls or [])


class RateLimitFault(InjectedFaultError):
    fault_type = "http_429"

    def __init__(
        self,
        message: str = "Simulated HTTP 429 rate limit exceeded",
        *,
        fault_id: str = "",
        retry_after_seconds: float = 1.0,
        completed_tool_calls: list[ToolCall] | None = None,
    ) -> None:
        super().__init__(
            message,
            fault_id=fault_id,
            completed_tool_calls=completed_tool_calls,
        )
        self.retry_after_seconds = retry_after_seconds


class UpstreamTimeoutFault(InjectedFaultError):
    fault_type = "http_503"


class TruncatedStreamFault(InjectedFaultError):
    fault_type = "truncated_sse"

    def __init__(
        self,
        message: str = "Simulated truncated SSE stream",
        *,
        fault_id: str = "",
        partial_payload: str = '{"choices":[{"delta":{"content":"partial',
        completed_tool_calls: list[ToolCall] | None = None,
    ) -> None:
        super().__init__(
            message,
            fault_id=fault_id,
            completed_tool_calls=completed_tool_calls,
        )
        self.partial_payload = partial_payload


class MalformedToolCallFault(InjectedFaultError):
    fault_type = "malformed_tool_json"

    def __init__(
        self,
        message: str = "Simulated malformed tool-call JSON arguments",
        *,
        fault_id: str = "",
        raw_arguments: str = '{"amount": 100, "currency": ',
        completed_tool_calls: list[ToolCall] | None = None,
    ) -> None:
        super().__init__(
            message,
            fault_id=fault_id,
            completed_tool_calls=completed_tool_calls,
        )
        self.raw_arguments = raw_arguments


class LocalDisconnectFault(InjectedFaultError):
    fault_type = "local_disconnect"


class ChaosAdapter:
    """Wraps an AgentAdapter and injects deterministic faults defined by FaultSpec."""

    def __init__(
        self,
        adapter: AgentAdapter,
        fault: FaultSpec | None = None,
        *,
        name: str | None = None,
        seed: int = 0,
    ) -> None:
        self.adapter = adapter
        self.fault = fault
        self.name = name or f"chaos:{adapter.name}"
        self.seed = seed

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = context or {}
        run_index = int(ctx.get("run_index", 0))
        seed = int(ctx.get("seed", self.seed))
        spec = self.fault or task.fault

        if spec is None or not self._should_inject(spec, task.task_id, run_index, seed):
            return self.adapter.run(task, context=context)

        completed_tools: list[ToolCall] = []
        if spec.step_index is not None:
            partial_response = self.adapter.run(task, context=context)
            completed_tools = [
                tc.model_copy(deep=True)
                for tc in partial_response.tool_calls[: spec.step_index]
            ]

        raise self._build_fault(spec, completed_tools)

    def _should_inject(
        self,
        spec: FaultSpec,
        task_id: str,
        run_index: int,
        seed: int,
    ) -> bool:
        if spec.target and spec.target != self.adapter.name:
            return False
        if spec.run_indices and run_index not in spec.run_indices:
            return False
        if spec.probability >= 1.0:
            return True
        if spec.probability <= 0.0:
            return False

        digest = hashlib.sha256(
            f"{seed}:{spec.fault_id}:{task_id}:{run_index}".encode("utf-8")
        ).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        return rng.random() < spec.probability

    def _build_fault(
        self,
        spec: FaultSpec,
        completed_tools: list[ToolCall],
    ) -> InjectedFaultError:
        kind = spec.kind
        if kind == "http_429":
            retry_after = (
                spec.retry_after_seconds if spec.retry_after_seconds is not None else 1.0
            )
            return RateLimitFault(
                f"HTTP 429 rate limit exceeded (retry_after={retry_after}s)",
                fault_id=spec.fault_id,
                retry_after_seconds=retry_after,
                completed_tool_calls=completed_tools,
            )
        if kind == "http_503":
            return UpstreamTimeoutFault(
                "HTTP 503 upstream service unavailable",
                fault_id=spec.fault_id,
                completed_tool_calls=completed_tools,
            )
        if kind == "truncated_sse":
            partial = str(
                spec.metadata.get("partial_payload", '{"choices":[{"delta":{"content":"cut')
            )
            return TruncatedStreamFault(
                "SSE stream truncated mid-payload",
                fault_id=spec.fault_id,
                partial_payload=partial,
                completed_tool_calls=completed_tools,
            )
        if kind == "malformed_tool_json":
            raw_args = str(
                spec.metadata.get("raw_arguments", '{"recipient": "ops@example.com", "body": ')
            )
            return MalformedToolCallFault(
                "Model returned malformed JSON for tool call arguments",
                fault_id=spec.fault_id,
                raw_arguments=raw_args,
                completed_tool_calls=completed_tools,
            )
        if kind == "local_disconnect":
            return LocalDisconnectFault(
                "Local runtime socket disconnected unexpectedly",
                fault_id=spec.fault_id,
                completed_tool_calls=completed_tools,
            )
        raise ValueError(f"Unsupported fault kind: {kind}")
