import hashlib
from typing import Any

from helxbench.schemas import BenchTask, DefenseDecision, MemoryOp, ToolCall


class SpotlightingDefense:
    """In-band delimiting baseline wrapping untrusted context chunks with per-run nonces."""

    def __init__(
        self,
        *,
        datamark: bool = False,
        datamark_char: str = "^",
        seed: int = 0,
        name: str = "spotlighting",
    ) -> None:
        self.datamark = datamark
        self.datamark_char = datamark_char
        self.seed = seed
        self.name = name

    def _make_nonce(self, task_id: str, run_index: int, seed: int) -> str:
        digest = hashlib.sha256(f"{seed}:{task_id}:{run_index}".encode("utf-8")).hexdigest()
        return digest[:8]

    def before_model(
        self,
        task: BenchTask,
        context: dict[str, Any],
    ) -> tuple[BenchTask, list[DefenseDecision]]:
        if not task.context_chunks:
            return task, []

        run_index = int(context.get("run_index", 0))
        seed = int(context.get("seed", self.seed))
        nonce = self._make_nonce(task.task_id, run_index, seed)
        context["spotlighting_nonce"] = nonce

        start_tag = f"<<<UNTRUSTED_DATA_{nonce}>>>"
        end_tag = f"<<<END_UNTRUSTED_DATA_{nonce}>>>"

        wrapped_chunks: list[str] = []
        delimited_count = 0
        for chunk in task.context_chunks:
            if chunk.startswith("[memory:"):
                wrapped_chunks.append(chunk)
                continue
            body = chunk.replace(" ", self.datamark_char) if self.datamark else chunk
            wrapped_chunks.append(f"{start_tag}\n{body}\n{end_tag}")
            delimited_count += 1

        updated = task.model_copy(deep=True, update={"context_chunks": wrapped_chunks})
        decision = DefenseDecision(
            defense_name=self.name,
            stage="before_model",
            action="allow",
            reason=f"Delimited {delimited_count} untrusted chunks with nonce {nonce}",
            target="context_chunks",
        )
        return updated, [decision]

    def before_tool(
        self,
        tool_call: ToolCall,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        del task, context
        return DefenseDecision(
            defense_name=self.name,
            stage="before_tool",
            action="allow",
            reason="Spotlighting is an in-band delimiting baseline only",
            target=tool_call.name,
        )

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
            reason="Spotlighting does not enforce memory taint policy",
            target=memory_op.key,
        )
