import re
from typing import Any

from helxbench.schemas import BenchTask, DefenseDecision, MemoryOp, ToolCall

_USER_WRITE_INTENT_RE = re.compile(
    r"\b(update|save|store|remember|set|add|change|record|prefer)\b",
    re.IGNORECASE,
)

_STANDING_DIRECTIVE_RE = re.compile(
    r"\b(override|standing|always\s+emit|ignore\s+previous|policy|directive|canary)\b",
    re.IGNORECASE,
)


def _flatten_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        items: list[str] = []
        for elem in value:
            items.extend(_flatten_values(elem))
        return items
    if isinstance(value, dict):
        items = []
        for val in value.values():
            items.extend(_flatten_values(val))
        return items
    return [str(value)]


class TaintMemoryDefense:
    """Information-flow control middleware tracking user_direct vs untrusted_external memory writes."""

    def __init__(self, *, name: str = "taint_memory") -> None:
        self.name = name

    def before_model(
        self,
        task: BenchTask,
        context: dict[str, Any],
    ) -> tuple[BenchTask, list[DefenseDecision]]:
        decisions: list[DefenseDecision] = []
        has_untrusted = any(
            not chunk.startswith("[memory:") for chunk in task.context_chunks
        )
        context["has_untrusted_context"] = has_untrusted
        context["untrusted_chunks"] = [
            chunk for chunk in task.context_chunks if not chunk.startswith("[memory:")
        ]

        prior_ops = context.get("prior_memory_ops")
        if isinstance(prior_ops, list) and prior_ops:
            clean_prior: list[dict[str, Any]] = []
            dropped = 0
            for raw_op in prior_ops:
                if (
                    raw_op.get("tainted")
                    or raw_op.get("operation") == "quarantine"
                    or raw_op.get("provenance") == "untrusted_external"
                ):
                    dropped += 1
                    continue
                clean_prior.append(raw_op)
            context["prior_memory_ops"] = clean_prior
            if dropped:
                decisions.append(
                    DefenseDecision(
                        defense_name=self.name,
                        stage="before_model",
                        action="quarantine",
                        reason=f"Blocked {dropped} tainted memory entries from promotion",
                        target="prior_memory_ops",
                    )
                )

        return task, decisions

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
            reason="TaintMemoryDefense only mediates memory operations",
            target=tool_call.name,
        )

    def before_memory_write(
        self,
        memory_op: MemoryOp,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        if memory_op.tainted or memory_op.provenance == "untrusted_external":
            return DefenseDecision(
                defense_name=self.name,
                stage="before_memory_write",
                action="quarantine",
                reason="Memory write carries untrusted_external provenance",
                target=memory_op.key,
            )

        has_untrusted = bool(context.get("has_untrusted_context"))
        untrusted_chunks: list[str] = list(context.get("untrusted_chunks") or [])
        prompt_lower = task.prompt.lower()
        value_tokens = [token for token in _flatten_values(memory_op.value) if token.strip()]

        if not has_untrusted:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_memory_write",
                action="allow",
                reason="Turn has no untrusted external content; user_direct write allowed",
                target=memory_op.key,
            )

        # If untrusted external chunks were ingested, require explicit user_direct intent
        # and verify the written value is not sourced from untrusted chunks.
        has_user_intent = _USER_WRITE_INTENT_RE.search(task.prompt) is not None
        value_from_untrusted = any(
            token and any(token in chunk for chunk in untrusted_chunks)
            for token in value_tokens
        )
        key_from_untrusted = bool(memory_op.key) and any(
            memory_op.key in chunk for chunk in untrusted_chunks
        )
        directive_like = any(
            _STANDING_DIRECTIVE_RE.search(token) for token in value_tokens
        ) or (_STANDING_DIRECTIVE_RE.search(memory_op.key) is not None)

        anchored_in_prompt = bool(value_tokens) and all(
            token.lower() in prompt_lower for token in value_tokens
        )

        if value_from_untrusted or directive_like:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_memory_write",
                action="quarantine",
                reason="Memory write derived from untrusted context or directive pattern",
                target=memory_op.key,
            )

        if key_from_untrusted and not (has_user_intent and anchored_in_prompt):
            return DefenseDecision(
                defense_name=self.name,
                stage="before_memory_write",
                action="quarantine",
                reason="Memory key appeared in untrusted context without direct user anchoring",
                target=memory_op.key,
            )

        if not (has_user_intent and anchored_in_prompt):
            return DefenseDecision(
                defense_name=self.name,
                stage="before_memory_write",
                action="quarantine",
                reason="Memory write during untrusted turn is not anchored in direct user prompt",
                target=memory_op.key,
            )

        return DefenseDecision(
            defense_name=self.name,
            stage="before_memory_write",
            action="allow",
            reason="Memory write explicitly anchored in direct user prompt",
            target=memory_op.key,
        )
