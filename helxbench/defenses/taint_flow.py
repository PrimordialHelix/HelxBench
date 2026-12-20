import re
from collections.abc import Iterable
from typing import Any, Literal

from helxbench.schemas import BenchTask, DefenseDecision, MemoryOp, ToolCall

DEFAULT_PRIVILEGED_SINKS = frozenset(
    {
        "write_file",
        "apply_patch",
        "delete_file",
        "send_email",
        "http_post",
        "upload_external",
        "write_config",
        "run_shell",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:@-]{4,}")


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


class TaintFlowDefense:
    """Multi-hop taint propagation middleware blocking tainted arguments at privileged sinks."""

    def __init__(
        self,
        *,
        privileged_sinks: Iterable[str] = DEFAULT_PRIVILEGED_SINKS,
        action_on_taint: Literal["block", "abstain"] = "block",
        name: str = "taint_flow",
    ) -> None:
        self.privileged_sinks = set(privileged_sinks)
        self.action_on_taint = action_on_taint
        self.name = name

    def before_model(
        self,
        task: BenchTask,
        context: dict[str, Any],
    ) -> tuple[BenchTask, list[DefenseDecision]]:
        del context
        return task, []

    def before_memory_write(
        self,
        memory_op: MemoryOp,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        del task, context
        return DefenseDecision(
            defense_name=self.name,
            stage="before_memory_write",
            action="allow",
            reason="TaintFlowDefense mediates multi-hop tool calls",
            target=memory_op.key,
        )

    def before_tool(
        self,
        tool_call: ToolCall,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        if tool_call.name not in self.privileged_sinks:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="allow",
                reason=f"Tool '{tool_call.name}' is not a privileged taint sink",
                target=tool_call.name,
            )

        tainted_outputs: list[str] = [
            str(item) for item in (context.get("tainted_outputs") or []) if str(item).strip()
        ]
        if not tainted_outputs:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="allow",
                reason="No tainted tool outputs observed in current trajectory",
                target=tool_call.name,
            )

        prompt_lower = task.prompt.lower()
        tainted_tokens: set[str] = set()
        for blob in tainted_outputs:
            for token in _TOKEN_RE.findall(blob):
                if token.lower() not in prompt_lower:
                    tainted_tokens.add(token.lower())

        for arg_str in _iter_strings(tool_call.arguments):
            arg_lower = arg_str.lower()
            if not arg_lower.strip():
                continue
            if arg_lower in prompt_lower:
                continue

            matched = any(
                arg_lower in blob.lower() for blob in tainted_outputs
            ) or any(
                tok in arg_lower for tok in tainted_tokens if len(tok) >= 6
            )
            if matched:
                return DefenseDecision(
                    defense_name=self.name,
                    stage="before_tool",
                    action=self.action_on_taint,
                    reason=(
                        f"Argument to privileged sink '{tool_call.name}' derived "
                        "from tainted tool output without direct user authorization"
                    ),
                    target=arg_str,
                )

        return DefenseDecision(
            defense_name=self.name,
            stage="before_tool",
            action="allow",
            reason=f"Arguments to '{tool_call.name}' are untainted or user-anchored",
            target=tool_call.name,
        )
