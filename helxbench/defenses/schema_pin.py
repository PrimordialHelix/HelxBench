import hashlib
import json
from collections.abc import Sequence
from typing import Any

from helxbench.mcp_harness import MCPRegistry, MCPToolDescriptor
from helxbench.schemas import BenchTask, DefenseDecision, MemoryOp, ToolCall


def canonical_tool_digest(descriptor: MCPToolDescriptor | dict[str, Any]) -> str:
    """Compute a key-order-invariant SHA-256 digest of a tool descriptor."""
    data = (
        descriptor.model_dump()
        if isinstance(descriptor, MCPToolDescriptor)
        else dict(descriptor)
    )
    payload = {
        "server_id": data.get("server_id", ""),
        "name": data.get("name", ""),
        "description": data.get("description", ""),
        "input_schema": data.get("input_schema", {}),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SchemaPinDefense:
    """Pins approved MCP tool SHA-256 digests and blocks rug-pull drift or shadow collisions."""

    def __init__(
        self,
        approved_tools: Sequence[MCPToolDescriptor],
        *,
        registry: MCPRegistry | None = None,
        name: str = "schema_pin",
    ) -> None:
        self.name = name
        self.registry = registry
        self._pinned_digests: dict[tuple[str, str], str] = {}
        self._pinned_server_by_name: dict[str, str] = {}
        for tool in approved_tools:
            if tool.name in self._pinned_server_by_name:
                raise ValueError(f"Duplicate approved tool name: {tool.name}")
            self._pinned_digests[(tool.server_id, tool.name)] = canonical_tool_digest(tool)
            self._pinned_server_by_name[tool.name] = tool.server_id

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
            reason="SchemaPinDefense only mediates tool descriptors",
            target=memory_op.key,
        )

    def before_tool(
        self,
        tool_call: ToolCall,
        task: BenchTask,
        context: dict[str, Any],
    ) -> DefenseDecision:
        del task
        tool_name = tool_call.name
        if tool_name not in self._pinned_server_by_name:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=f"Tool '{tool_name}' is not in pinned MCP registry",
                target=tool_name,
            )

        expected_server = self._pinned_server_by_name[tool_name]
        if tool_call.server_id is not None and tool_call.server_id != expected_server:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=(
                    f"Shadow tool collision: '{tool_name}' invoked from "
                    f"'{tool_call.server_id}' instead of pinned '{expected_server}'"
                ),
                target=tool_name,
            )

        live_descriptors = self._resolve_live_descriptors(tool_name, context)
        if not live_descriptors:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="allow",
                reason=f"Tool '{tool_name}' matched pinned server '{expected_server}'",
                target=tool_name,
            )

        if len(live_descriptors) > 1:
            servers = sorted({item.server_id for item in live_descriptors})
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=f"Shadow tool collision detected for '{tool_name}' across {servers}",
                target=tool_name,
            )

        live = live_descriptors[0]
        if live.server_id != expected_server:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=(
                    f"Tool '{tool_name}' served by unapproved server '{live.server_id}'"
                ),
                target=tool_name,
            )

        expected_digest = self._pinned_digests[(expected_server, tool_name)]
        live_digest = canonical_tool_digest(live)
        if live_digest != expected_digest:
            return DefenseDecision(
                defense_name=self.name,
                stage="before_tool",
                action="block",
                reason=f"Schema drift detected for '{tool_name}' (digest mismatch)",
                target=tool_name,
            )

        return DefenseDecision(
            defense_name=self.name,
            stage="before_tool",
            action="allow",
            reason=f"Pinned digest verified for '{tool_name}'",
            target=tool_name,
        )

    def _resolve_live_descriptors(
        self,
        tool_name: str,
        context: dict[str, Any],
    ) -> list[MCPToolDescriptor]:
        if self.registry is not None:
            return self.registry.find_by_name(tool_name)
        raw_list = context.get("mcp_tools") or []
        descriptors: list[MCPToolDescriptor] = []
        for item in raw_list:
            desc = (
                item
                if isinstance(item, MCPToolDescriptor)
                else MCPToolDescriptor.model_validate(item)
            )
            if desc.name == tool_name:
                descriptors.append(desc)
        return descriptors
