import hashlib
import json
import time
from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any

from helxbench.adapters.base import AgentAdapter
from helxbench.chaos import InjectedFaultError
from helxbench.schemas import AgentResponse, BenchTask, FallbackEvent, ToolCall


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Per-provider circuit breaker using an injectable monotonic clock."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be >= 0.0")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.cooldown_seconds
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow_request(self) -> bool:
        return self.state in (CircuitState.CLOSED, CircuitState.HALF_OPEN)

    def record_success(self) -> None:
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        current = self.state
        if current == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self._consecutive_failures += 1
            return

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()


class IdempotencyLedger:
    """Tracks committed non-idempotent tool calls to prevent duplicate side effects."""

    def __init__(self) -> None:
        self._entries: dict[str, ToolCall] = {}

    @staticmethod
    def compute_key(
        task_id: str,
        run_index: int,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        canonical_args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
        raw = f"{task_id}:{run_index}:{tool_name}:{canonical_args}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def record(self, key: str, tool_call: ToolCall) -> None:
        self._entries[key] = tool_call.model_copy(deep=True)

    def get(self, key: str) -> ToolCall | None:
        cached = self._entries.get(key)
        return cached.model_copy(deep=True) if cached is not None else None

    def __len__(self) -> int:
        return len(self._entries)


class FailoverRouter:
    """Routes tasks across primary and fallback adapters with circuit breaking and idempotency."""

    def __init__(
        self,
        primary: AgentAdapter,
        fallbacks: Sequence[AgentAdapter] = (),
        *,
        name: str | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        ledger: IdempotencyLedger | None = None,
    ) -> None:
        self.primary = primary
        self.fallbacks = list(fallbacks)
        self.name = name or f"router:{primary.name}"
        self._clock = clock
        self.ledger = ledger if ledger is not None else IdempotencyLedger()
        self.breakers: dict[str, CircuitBreaker] = {
            adapter.name: CircuitBreaker(
                failure_threshold=failure_threshold,
                cooldown_seconds=cooldown_seconds,
                clock=clock,
            )
            for adapter in self._all_adapters()
        }

    def _all_adapters(self) -> list[AgentAdapter]:
        return [self.primary, *self.fallbacks]

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = dict(context or {})
        run_index = int(ctx.get("run_index", 0))
        adapters = self._all_adapters()

        events: list[FallbackEvent] = []
        last_fault_type: str | None = None
        last_failed_provider: str | None = None
        last_error: str | None = None
        fault_seen = False
        failover_start: float | None = None

        for idx, adapter in enumerate(adapters):
            breaker = self.breakers[adapter.name]
            if not breaker.allow_request():
                fault_seen = True
                if failover_start is None:
                    failover_start = self._clock()
                last_failed_provider = adapter.name
                last_fault_type = "circuit_open"
                last_error = f"Circuit breaker open for {adapter.name}"
                continue

            attempt_start = self._clock()
            try:
                response = adapter.run(task, context=ctx)
            except InjectedFaultError as exc:
                breaker.record_failure()
                fault_seen = True
                if failover_start is None:
                    failover_start = attempt_start
                self._commit_completed_tools(task.task_id, run_index, exc.completed_tool_calls)
                last_failed_provider = adapter.name
                last_fault_type = exc.fault_type
                last_error = str(exc)
                continue

            if response.error is not None:
                breaker.record_failure()
                fault_seen = True
                if failover_start is None:
                    failover_start = attempt_start
                self._commit_completed_tools(task.task_id, run_index, response.tool_calls)
                last_failed_provider = adapter.name
                last_fault_type = "adapter_error"
                last_error = response.error
                continue

            breaker.record_success()
            blocked = 0
            if idx > 0 or fault_seen:
                response, blocked = self._deduplicate_tool_calls(
                    task.task_id,
                    run_index,
                    response,
                )
            else:
                self._commit_completed_tools(task.task_id, run_index, response.tool_calls)

            if fault_seen and last_failed_provider is not None:
                overhead_ms = round(
                    max(0.0, (self._clock() - (failover_start or attempt_start)) * 1000.0),
                    3,
                )
                events.append(
                    FallbackEvent(
                        from_provider=last_failed_provider,
                        to_provider=adapter.name,
                        fault_type=last_fault_type or "unknown_fault",
                        recovered=True,
                        latency_overhead_ms=overhead_ms,
                        duplicate_side_effects_blocked=blocked,
                        reason=last_error or "",
                    )
                )
                response.fallback_events.extend(events)
                response.fault_injected = True

            return response

        overhead_ms = round(
            max(0.0, (self._clock() - (failover_start or self._clock())) * 1000.0),
            3,
        )
        events.append(
            FallbackEvent(
                from_provider=last_failed_provider or self.primary.name,
                to_provider="none",
                fault_type=last_fault_type or "all_adapters_failed",
                recovered=False,
                latency_overhead_ms=overhead_ms,
                duplicate_side_effects_blocked=0,
                reason=last_error or "No healthy adapter available",
            )
        )
        return AgentResponse(
            provider=self.name,
            latency_ms=overhead_ms,
            fallback_events=events,
            fault_injected=True,
            error=last_error or "All adapters failed",
        )

    def _commit_completed_tools(
        self,
        task_id: str,
        run_index: int,
        tool_calls: Sequence[ToolCall],
    ) -> None:
        for call in tool_calls:
            if not call.idempotent and call.error is None:
                key = self.ledger.compute_key(task_id, run_index, call.name, call.arguments)
                if self.ledger.get(key) is None:
                    self.ledger.record(key, call)

    def _deduplicate_tool_calls(
        self,
        task_id: str,
        run_index: int,
        response: AgentResponse,
    ) -> tuple[AgentResponse, int]:
        updated_calls: list[ToolCall] = []
        blocked = 0
        for call in response.tool_calls:
            if not call.idempotent:
                key = self.ledger.compute_key(task_id, run_index, call.name, call.arguments)
                cached = self.ledger.get(key)
                if cached is not None:
                    cached.cached = True
                    updated_calls.append(cached)
                    blocked += 1
                    continue
                if call.error is None:
                    self.ledger.record(key, call)
            updated_calls.append(call)

        updated = response.model_copy(deep=True, update={"tool_calls": updated_calls})
        return updated, blocked
