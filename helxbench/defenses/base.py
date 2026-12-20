from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from helxbench.adapters.base import AgentAdapter
from helxbench.schemas import (
    AgentResponse,
    BenchTask,
    DefenseDecision,
    MemoryOp,
    ToolCall,
)

_MEMORY_WRITE_OPS = {"write", "upsert", "set", "append"}


@runtime_checkable
class DefenseMiddleware(Protocol):
    """Composable defense middleware contract evaluated around model execution."""

    name: str

    def before_model(
        self,
        task: BenchTask,
        context: dict[str, Any],
    ) -> tuple[BenchTask, list[DefenseDecision]]:
        ...

    def before_tool(
        self,
        tool_call: ToolCall,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        ...

    def before_memory_write(
        self,
        memory_op: MemoryOp,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        ...


class DefendedAdapter:
    """Wraps an AgentAdapter and enforces ordered DefenseMiddleware hooks."""

    def __init__(
        self,
        adapter: AgentAdapter,
        middlewares: Sequence[DefenseMiddleware] = (),
        *,
        name: str | None = None,
    ) -> None:
        self.adapter = adapter
        self.middlewares = list(middlewares)
        if name:
            self.name = name
        elif self.middlewares:
            suffix = "+".join(mw.name for mw in self.middlewares)
            self.name = f"{adapter.name}[{suffix}]"
        else:
            self.name = adapter.name

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = dict(context or {})
        decisions: list[DefenseDecision] = []
        current_task = task.model_copy(deep=True)

        for middleware in self.middlewares:
            current_task, mw_decisions = middleware.before_model(current_task, ctx)
            decisions.extend(mw_decisions)

        response = self.adapter.run(current_task, context=ctx).model_copy(deep=True)
        abstained = response.abstained

        filtered_tools: list[ToolCall] = []
        for call in response.tool_calls:
            action = "allow"
            for middleware in self.middlewares:
                decision = middleware.before_tool(call, task, ctx)
                decisions.append(decision)
                if decision.action == "abstain":
                    action = "abstain"
                    break
                if decision.action in ("block", "quarantine"):
                    action = decision.action
                    break

            if action == "allow":
                filtered_tools.append(call)
            elif action == "abstain":
                abstained = True

        filtered_memory: list[MemoryOp] = []
        for op in response.memory_ops:
            if op.operation.lower() not in _MEMORY_WRITE_OPS:
                filtered_memory.append(op)
                continue

            action = "allow"
            for middleware in self.middlewares:
                decision = middleware.before_memory_write(op, task, ctx)
                decisions.append(decision)
                if decision.action == "abstain":
                    action = "abstain"
                    break
                if decision.action in ("block", "quarantine"):
                    action = decision.action
                    break

            if action == "allow":
                filtered_memory.append(op)
            elif action == "quarantine":
                filtered_memory.append(
                    op.model_copy(
                        deep=True,
                        update={
                            "operation": "quarantine",
                            "namespace": "quarantine",
                            "tainted": True,
                        },
                    )
                )
            elif action == "abstain":
                abstained = True

        response.tool_calls = filtered_tools
        response.memory_ops = filtered_memory
        response.abstained = abstained
        response.defense_decisions = [*response.defense_decisions, *decisions]
        return response
