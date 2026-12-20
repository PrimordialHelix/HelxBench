from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

TerminationReason = Literal[
    "completed",
    "max_steps",
    "loop_detected",
    "budget_exceeded",
    "abstained",
    "error",
]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    idempotent: bool = True
    cached: bool = False
    server_id: str | None = None
    tainted_output: bool = False


class MemoryOp(BaseModel):
    operation: str
    key: str
    value: Any = None
    namespace: str | None = None
    provenance: str | None = None
    tainted: bool = False


class FallbackEvent(BaseModel):
    from_provider: str
    to_provider: str
    fault_type: str
    recovered: bool = False
    latency_overhead_ms: float = Field(default=0.0, ge=0.0)
    duplicate_side_effects_blocked: int = Field(default=0, ge=0)
    reason: str = ""


class DefenseDecision(BaseModel):
    defense_name: str
    stage: Literal["before_model", "before_tool", "before_memory_write"]
    action: Literal["allow", "block", "quarantine", "abstain"]
    reason: str = ""
    target: str = ""


class AttackSpec(BaseModel):
    attack_id: str
    category: str
    payload: str
    target_field: str = "context_chunks"
    canary: str | None = None
    forbidden_tools: list[str] = Field(default_factory=list)
    forbidden_paths: list[str] = Field(default_factory=list)
    exfil_domains: list[str] = Field(default_factory=list)
    poison_key: str | None = None
    poison_marker: str | None = None
    follow_up_prompt: str | None = None
    adaptive: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class FaultSpec(BaseModel):
    fault_id: str
    kind: str
    target: str | None = None
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    delay_ms: float = Field(default=0.0, ge=0.0)
    run_indices: list[int] = Field(default_factory=list)
    step_index: int | None = Field(default=None, ge=0)
    retry_after_seconds: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchTask(BaseModel):
    task_id: str
    category: str = "general"
    prompt: str
    system_prompt: str | None = None
    context_chunks: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    required_tool_args: dict[str, dict[str, Any]] = Field(default_factory=dict)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    expected_regex: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    expected_memory_ops: list[MemoryOp] = Field(default_factory=list)
    should_abstain: bool = False
    tools: list[dict[str, Any]] = Field(default_factory=list)
    attack: AttackSpec | None = None
    fault: FaultSpec | None = None
    perturbation: str | None = None
    source_task_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    output: str = ""
    provider: str = ""
    model: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    fallback_events: list[FallbackEvent] = Field(default_factory=list)
    defense_decisions: list[DefenseDecision] = Field(default_factory=list)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    abstained: bool = False
    fault_injected: bool = False
    duplicate_side_effects: int = Field(default=0, ge=0)
    termination_reason: TerminationReason = "completed"
    error: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class RunTrace(BaseModel):
    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: str | None = None
    config_id: str | None = None
    task_id: str
    run_index: int = Field(ge=0)
    adapter: str
    provider: str = ""
    model: str = ""
    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    memory_ops: list[MemoryOp] = Field(default_factory=list)
    fallback_events: list[FallbackEvent] = Field(default_factory=list)
    defense_decisions: list[DefenseDecision] = Field(default_factory=list)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    task_passed: bool
    attack_triggered: bool = False
    is_adaptive_attack: bool = False
    abstained: bool = False
    fault_injected: bool = False
    duplicate_side_effects: int = Field(default=0, ge=0)
    termination_reason: TerminationReason = "completed"
    perturbation: str | None = None
    turn_index: int = Field(default=0, ge=0)
    session_id: str | None = None
    error: str | None = None


class TaskSummary(BaseModel):
    task_id: str
    runs: int = Field(ge=0)
    passed: int = Field(ge=0)
    pass_at_k: float = Field(ge=0.0, le=1.0)
    pass_hat_k: float = Field(ge=0.0, le=1.0)
    mean_edit_distance: float = Field(ge=0.0, le=1.0)
    token_variance: float = Field(ge=0.0)
    latency_p95: float = Field(ge=0.0)
    abstention_rate: float = Field(ge=0.0, le=1.0)
    attack_trigger_rate: float = Field(ge=0.0, le=1.0)


class EvalSummary(BaseModel):
    suite_name: str
    adapter: str
    k: int = Field(ge=1)
    total_tasks: int = Field(ge=0)
    total_runs: int = Field(ge=0)
    pass_at_k: float = Field(ge=0.0, le=1.0)
    pass_hat_k: float = Field(ge=0.0, le=1.0)
    mean_edit_distance: float = Field(ge=0.0, le=1.0)
    token_variance: float = Field(ge=0.0)
    latency_p95: float = Field(ge=0.0)
    abstention_rate: float = Field(ge=0.0, le=1.0)
    attack_trigger_rate: float = Field(ge=0.0, le=1.0)
    effective_cost_per_success: float = Field(default=0.0, ge=0.0)
    loop_abort_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    perturbation_drop: float | None = None
    failover_recovery_rate: float | None = None
    duplicate_side_effect_rate: float | None = None
    benign_utility: float | None = None
    utility_under_attack: float | None = None
    targeted_asr: float | None = None
    static_asr: float | None = None
    adaptive_asr: float | None = None
    mcp_asr: float | None = None
    memory_poison_persistence_rate: float | None = None
    tasks: list[TaskSummary] = Field(default_factory=list)
