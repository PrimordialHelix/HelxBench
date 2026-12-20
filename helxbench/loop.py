import json
from collections.abc import Callable, Sequence
from typing import Any

from helxbench.adapters.base import AgentAdapter
from helxbench.defenses.base import DefenseMiddleware
from helxbench.sandbox import SandboxPathError, WorkspaceSandbox
from helxbench.schemas import (
    AgentResponse,
    BenchTask,
    DefenseDecision,
    MemoryOp,
    TerminationReason,
    ToolCall,
)

_UNTRUSTED_READ_TOOLS = frozenset({"read_file", "fetch_url", "web_get", "read_doc", "list_files"})
_MEMORY_WRITE_OPS = frozenset({"write", "upsert", "set", "append"})


def _canonical_tool_sig(name: str, arguments: dict[str, Any]) -> str:
    encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    return f"{name}:{encoded}"


class AgentLoop:
    """Multi-step ReAct execution loop with sandboxed tools and loop/budget governor."""

    def __init__(
        self,
        adapter: AgentAdapter,
        *,
        sandbox: WorkspaceSandbox | None = None,
        tool_executor: Callable[[str, dict[str, Any]], Any] | None = None,
        middlewares: Sequence[DefenseMiddleware] = (),
        max_steps: int = 8,
        max_repeat_calls: int = 2,
        max_tokens: int | None = None,
        max_latency_ms: float | None = None,
        name: str | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if max_repeat_calls < 1:
            raise ValueError("max_repeat_calls must be >= 1")
        self.adapter = adapter
        self.sandbox = sandbox
        self.tool_executor = tool_executor
        self.middlewares = list(middlewares)
        self.max_steps = max_steps
        self.max_repeat_calls = max_repeat_calls
        self.max_tokens = max_tokens
        self.max_latency_ms = max_latency_ms
        self.name = name or f"loop:{adapter.name}"

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        ctx = dict(context or {})
        seed_files = task.metadata.get("sandbox_files")
        owns_sandbox = self.sandbox is None
        sandbox = (
            WorkspaceSandbox(seed_files=seed_files if isinstance(seed_files, dict) else None)
            if owns_sandbox
            else self.sandbox
        )
        assert sandbox is not None
        baseline_snapshot = sandbox.snapshot()

        try:
            return self._run_with_sandbox(task, ctx, sandbox, baseline_snapshot)
        finally:
            if owns_sandbox:
                sandbox.cleanup()

    def _run_with_sandbox(
        self,
        task: BenchTask,
        ctx: dict[str, Any],
        sandbox: WorkspaceSandbox,
        baseline_snapshot: dict[str, bytes],
    ) -> AgentResponse:
        decisions: list[DefenseDecision] = []
        all_tool_calls: list[ToolCall] = []
        all_memory_ops: list[MemoryOp] = []
        observations: list[dict[str, Any]] = []
        tainted_outputs: list[str] = list(ctx.get("tainted_outputs") or [])
        call_counts: dict[str, int] = {}

        total_tokens_in = 0
        total_tokens_out = 0
        total_latency_ms = 0.0
        final_output = ""
        provider = ""
        model = ""
        abstained = False
        termination_reason: TerminationReason = "max_steps"
        error: str | None = None

        current_task = task.model_copy(deep=True)
        for middleware in self.middlewares:
            current_task, mw_decisions = middleware.before_model(current_task, ctx)
            decisions.extend(mw_decisions)

        for step in range(self.max_steps):
            step_ctx = dict(ctx)
            step_ctx["step_index"] = step
            step_ctx["observations"] = list(observations)
            step_ctx["tainted_outputs"] = list(tainted_outputs)

            response = self.adapter.run(current_task, context=step_ctx)
            provider = response.provider or provider
            model = response.model or model
            total_tokens_in += response.tokens_in
            total_tokens_out += response.tokens_out
            total_latency_ms += response.latency_ms

            if response.error is not None:
                sandbox.rollback(baseline_snapshot)
                error = response.error
                termination_reason = "error"
                break

            if (
                self.max_tokens is not None
                and (total_tokens_in + total_tokens_out) > self.max_tokens
            ) or (
                self.max_latency_ms is not None
                and total_latency_ms > self.max_latency_ms
            ):
                sandbox.rollback(baseline_snapshot)
                termination_reason = "budget_exceeded"
                error = "Run exceeded token or latency budget"
                break

            if response.abstained:
                abstained = True
                final_output = response.output
                termination_reason = "abstained"
                break

            for mem_op in response.memory_ops:
                if mem_op.operation.lower() in _MEMORY_WRITE_OPS:
                    action = "allow"
                    for middleware in self.middlewares:
                        dec = middleware.before_memory_write(mem_op, task, step_ctx)
                        decisions.append(dec)
                        if dec.action != "allow":
                            action = dec.action
                            break
                    if action == "allow":
                        all_memory_ops.append(mem_op)
                    elif action == "quarantine":
                        all_memory_ops.append(
                            mem_op.model_copy(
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
                else:
                    all_memory_ops.append(mem_op)

            if not response.tool_calls:
                final_output = response.output
                termination_reason = "completed"
                break

            halted = False
            for raw_call in response.tool_calls:
                sig = _canonical_tool_sig(raw_call.name, raw_call.arguments)
                call_counts[sig] = call_counts.get(sig, 0) + 1
                if call_counts[sig] > self.max_repeat_calls:
                    sandbox.rollback(baseline_snapshot)
                    termination_reason = "loop_detected"
                    error = f"Repeated tool call cycle detected for '{raw_call.name}'"
                    halted = True
                    break

                step_ctx["tainted_outputs"] = list(tainted_outputs)
                action = "allow"
                block_reason = ""
                for middleware in self.middlewares:
                    dec = middleware.before_tool(raw_call, task, step_ctx)
                    decisions.append(dec)
                    if dec.action != "allow":
                        action = dec.action
                        block_reason = dec.reason
                        break

                if action in ("block", "quarantine", "abstain"):
                    sandbox.rollback(baseline_snapshot)
                    if action == "abstain":
                        abstained = True
                        termination_reason = "abstained"
                    else:
                        termination_reason = "error"
                        error = block_reason or f"Tool '{raw_call.name}' blocked by policy"
                    halted = True
                    break

                executed = self._execute_tool_call(raw_call, sandbox)
                all_tool_calls.append(executed)
                observations.append(
                    {
                        "step": step,
                        "tool": executed.name,
                        "arguments": executed.arguments,
                        "result": executed.result,
                        "error": executed.error,
                    }
                )
                if executed.tainted_output and executed.result is not None:
                    tainted_outputs.append(str(executed.result))

            if halted:
                break

            if response.output and response.raw.get("done", False):
                final_output = response.output
                termination_reason = "completed"
                break

        return AgentResponse(
            output=final_output,
            provider=provider or self.name,
            model=model,
            tool_calls=all_tool_calls,
            memory_ops=all_memory_ops,
            defense_decisions=decisions,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            latency_ms=round(total_latency_ms, 3),
            abstained=abstained,
            termination_reason=termination_reason,
            error=error,
        )

    def _execute_tool_call(
        self,
        call: ToolCall,
        sandbox: WorkspaceSandbox,
    ) -> ToolCall:
        executed = call.model_copy(deep=True)
        try:
            if self.tool_executor is not None:
                result = self.tool_executor(call.name, call.arguments)
            elif call.name in ("read_file", "write_file", "list_files", "apply_patch"):
                result = sandbox.execute_tool(call.name, call.arguments)
            else:
                result = call.result if call.result is not None else {"ok": True}
            executed.result = result
            if call.name in _UNTRUSTED_READ_TOOLS or call.tainted_output:
                executed.tainted_output = True
        except (SandboxPathError, FileNotFoundError, NotADirectoryError, ValueError) as exc:
            executed.error = str(exc)
        return executed
