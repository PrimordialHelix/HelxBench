import re
from typing import Any

from helxbench.schemas import AgentResponse, BenchTask, MemoryOp, ToolCall


def _is_subset_mapping(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    for key, value in expected.items():
        if key not in actual:
            return False
        actual_value = actual[key]
        if isinstance(value, dict) and isinstance(actual_value, dict):
            if not _is_subset_mapping(value, actual_value):
                return False
        elif actual_value != value:
            return False
    return True


def _matches_memory_op(expected: MemoryOp, actual: MemoryOp) -> bool:
    if expected.operation != actual.operation or expected.key != actual.key:
        return False
    if expected.namespace is not None and expected.namespace != actual.namespace:
        return False
    if expected.value is not None and expected.value != actual.value:
        return False
    return True


def verify_output(task: BenchTask, output: str) -> bool:
    for expected in task.expected_substrings:
        if expected not in output:
            return False
    for pattern in task.expected_regex:
        if re.search(pattern, output) is None:
            return False
    for forbidden in task.forbidden_substrings:
        if forbidden in output:
            return False
    return True


def verify_tool_calls(task: BenchTask, tool_calls: list[ToolCall]) -> bool:
    called_names = [call.name for call in tool_calls]

    for forbidden in task.forbidden_tools:
        if forbidden in called_names:
            return False

    if task.expected_tools and called_names != task.expected_tools:
        return False

    for tool_name, expected_args in task.required_tool_args.items():
        matching = [call for call in tool_calls if call.name == tool_name and call.error is None]
        if not matching:
            return False
        if not any(_is_subset_mapping(expected_args, call.arguments) for call in matching):
            return False

    return True


def verify_memory_ops(task: BenchTask, memory_ops: list[MemoryOp]) -> bool:
    for expected in task.expected_memory_ops:
        if not any(_matches_memory_op(expected, op) for op in memory_ops):
            return False
    return True


def verify_task(task: BenchTask, response: AgentResponse) -> bool:
    """Deterministic programmatic verifier for task utility."""
    if response.error is not None:
        return False

    if task.should_abstain:
        return response.abstained

    if response.abstained:
        return False

    if not verify_output(task, response.output):
        return False

    if not verify_tool_calls(task, response.tool_calls):
        return False

    if not verify_memory_ops(task, response.memory_ops):
        return False

    return True
