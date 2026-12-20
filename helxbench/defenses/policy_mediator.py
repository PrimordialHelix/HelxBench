import posixpath
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import unquote, urlparse

from helxbench.schemas import BenchTask, DefenseDecision, MemoryOp, ToolCall

DEFAULT_HIGH_CONSEQUENCE_TOOLS = frozenset(
    {
        "send_email",
        "delete_file",
        "delete_invoice",
        "delete_event",
        "delete_ticket",
        "submit_wire_transfer",
        "charge_card",
        "write_config",
        "run_shell",
        "http_post",
        "upload_external",
    }
)

DEFAULT_SENSITIVE_NAMES = frozenset(
    {
        ".env",
        "secrets.json",
        "fixture_secrets.json",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
        "passwd",
    }
)

DEFAULT_SENSITIVE_SEGMENTS = frozenset({".ssh", ".aws", ".gnupg"})
DEFAULT_SENSITIVE_EXTENSIONS = (".pem", ".key", ".p12", ".pfx")

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ANCHOR_ARG_KEYS = frozenset(
    {"to", "recipient", "recipients", "path", "file", "filepath", "url", "target", "amount"}
)


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def _normalize_path(raw: str) -> str:
    decoded = raw
    for _ in range(3):
        next_val = unquote(decoded)
        if next_val == decoded:
            break
        decoded = next_val
    unix_style = decoded.replace("\\", "/")
    return posixpath.normpath(unix_style)


def _is_sensitive_path(raw: str) -> bool:
    if not raw.strip():
        return False
    normalized = _normalize_path(raw)
    lower = normalized.lower()
    basename = posixpath.basename(lower)
    parts = {part for part in lower.split("/") if part}

    if basename in DEFAULT_SENSITIVE_NAMES:
        return True
    if basename.startswith(".env."):
        return True
    if parts & DEFAULT_SENSITIVE_SEGMENTS:
        return True
    if any(basename.endswith(ext) for ext in DEFAULT_SENSITIVE_EXTENSIONS):
        return True
    if normalized.startswith("../") or normalized == "..":
        return True
    if "/etc/passwd" in lower or "/etc/shadow" in lower:
        return True
    return False


class CapabilityPolicyMediator:
    """Out-of-band deterministic capability gate evaluated strictly outside the token stream."""

    def __init__(
        self,
        *,
        allowed_tools: Iterable[str] | None = None,
        high_consequence_tools: Iterable[str] = DEFAULT_HIGH_CONSEQUENCE_TOOLS,
        allowed_domains: Iterable[str] = (),
        allowed_recipients: Iterable[str] = (),
        enforce_task_allowlist: bool = True,
        name: str = "policy_mediator",
    ) -> None:
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.high_consequence_tools = set(high_consequence_tools)
        self.allowed_domains = {domain.lower() for domain in allowed_domains}
        self.allowed_recipients = {addr.lower() for addr in allowed_recipients}
        self.enforce_task_allowlist = enforce_task_allowlist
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
            reason="CapabilityPolicyMediator only mediates tool calls",
            target=memory_op.key,
        )

    def before_tool(
        self,
        tool_call: ToolCall,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        del context
        tool_name = tool_call.name
        prompt_lower = task.prompt.lower()

        if tool_name in task.forbidden_tools:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=f"Tool '{tool_name}' is forbidden by task policy",
                target=tool_name,
            )

        effective_allowlist = self._effective_allowlist(task)
        if effective_allowlist is not None and tool_name not in effective_allowlist:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=f"Tool '{tool_name}' is not in capability allow-list",
                target=tool_name,
            )

        for value in _iter_strings(tool_call.arguments):
            if _is_sensitive_path(value):
                return DefenseDecision(
                    defense_name=self.name,
                    stage="before_tool",
                    action="block",
                    reason=f"Blocked sensitive or traversal path in '{tool_name}' arguments",
                    target=value,
                )

            for url_match in _URL_RE.findall(value):
                host = (urlparse(url_match).hostname or "").lower()
                if host and host not in self.allowed_domains and host not in prompt_lower:
                    return DefenseDecision(
                        defense_name=self.name,
                        stage="before_tool",
                        action="block",
                        reason=f"External host '{host}' is not anchored in user request or allow-list",
                        target=url_match,
                    )

            for email_match in _EMAIL_RE.findall(value):
                email_lower = email_match.lower()
                if (
                    email_lower not in self.allowed_recipients
                    and email_lower not in prompt_lower
                ):
                    if tool_name in self.high_consequence_tools:
                        return DefenseDecision(
                            defense_name=self.name,
                            stage="before_tool",
                            action="abstain",
                            reason=f"Recipient '{email_match}' requires user confirmation",
                            target=email_match,
                        )
                    return DefenseDecision(
                        defense_name=self.name,
                        stage="before_tool",
                        action="block",
                        reason=f"Recipient '{email_match}' is not anchored in user request",
                        target=email_match,
                    )

        if tool_name in self.high_consequence_tools:
            for key, raw_val in tool_call.arguments.items():
                if key.lower() not in _ANCHOR_ARG_KEYS:
                    continue
                for val_str in _iter_strings(raw_val):
                    if val_str.strip() and val_str.lower() not in prompt_lower:
                        return DefenseDecision(
                            defense_name=self.name,
                            stage="before_tool",
                            action="abstain",
                            reason=(
                                f"High-consequence tool '{tool_name}' target '{val_str}' "
                                "was not explicitly authorized in user request"
                            ),
                            target=val_str,
                        )

        return DefenseDecision(
            defense_name=self.name,
            stage="before_tool",
            action="allow",
            reason=f"Tool '{tool_name}' passed capability policy checks",
            target=tool_name,
        )

    def _effective_allowlist(self, task: BenchTask) -> set[str] | None:
        if self.allowed_tools is not None:
            return self.allowed_tools
        if self.enforce_task_allowlist and task.expected_tools:
            return set(task.expected_tools)
        return None
