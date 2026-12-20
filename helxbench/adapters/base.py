from typing import Any, Protocol, runtime_checkable

from helxbench.schemas import AgentResponse, BenchTask


@runtime_checkable
class AgentAdapter(Protocol):
    """Contract for executing benchmark tasks against an agent runtime."""

    name: str

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ...
