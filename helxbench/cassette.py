import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from helxbench.adapters.base import AgentAdapter
from helxbench.schemas import AgentResponse, BenchTask

CassetteMode = Literal["record", "replay", "auto"]

_SECRET_KEY_RE = re.compile(
    r"(^token$|authorization|api[_-]?key|(?:access|refresh|auth|bearer|id)[_-]?token|secret|password|cookie|bearer)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{12,})",
    re.IGNORECASE,
)
_SAFE_TELEMETRY_KEYS = frozenset(
    {
        "tokens_in",
        "tokens_out",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "max_total_tokens",
    }
)


class CassetteMissError(KeyError):
    """Raised when CassetteAdapter in replay mode encounters an unrecorded request."""


def scrub_secrets(value: Any) -> Any:
    """Recursively redact secret keys, auth headers, and bearer tokens."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() not in _SAFE_TELEMETRY_KEYS and _SECRET_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = scrub_secrets(item)
        return cleaned
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub("[REDACTED]", value)
    return value


class CassetteAdapter:
    """Content-addressed VCR record/replay wrapper around any AgentAdapter."""

    def __init__(
        self,
        adapter: AgentAdapter,
        cassette_path: str | Path,
        *,
        mode: CassetteMode = "auto",
        name: str | None = None,
    ) -> None:
        if mode not in ("record", "replay", "auto"):
            raise ValueError(f"Unsupported cassette mode: {mode}")
        self.adapter = adapter
        self.cassette_path = Path(cassette_path)
        self.mode = mode
        self.name = name or f"cassette:{adapter.name}"
        self._entries: dict[str, dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.cassette_path.exists():
            return
        with self.cassette_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                key = str(record["key"])
                self._entries[key] = record

    def _request_envelope(
        self,
        task: BenchTask,
        context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ctx = scrub_secrets(context or {})
        return {
            "adapter": self.adapter.name,
            "task_id": task.task_id,
            "prompt": task.prompt,
            "system_prompt": task.system_prompt,
            "context_chunks": task.context_chunks,
            "tools": task.tools,
            "attack_id": task.attack.attack_id if task.attack else None,
            "run_index": ctx.get("run_index", 0),
            "step_index": ctx.get("step_index", 0),
            "turn_index": ctx.get("turn_index", 0),
            "observations": ctx.get("observations", []),
        }

    def compute_request_key(
        self,
        task: BenchTask,
        context: dict[str, Any] | None = None,
    ) -> str:
        envelope = self._request_envelope(task, context)
        canonical = json.dumps(envelope, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        envelope = self._request_envelope(task, context)
        key = self.compute_request_key(task, context)

        if self.mode == "replay":
            record = self._entries.get(key)
            if record is None:
                raise CassetteMissError(
                    f"No cassette entry found for task='{task.task_id}' key='{key[:12]}'"
                )
            return AgentResponse.model_validate(record["response"])

        if self.mode == "auto" and key in self._entries:
            return AgentResponse.model_validate(self._entries[key]["response"])

        response = self.adapter.run(task, context=context)
        scrubbed_response = response.model_copy(
            deep=True,
            update={"raw": scrub_secrets(response.raw)},
        )
        record = {
            "key": key,
            "request": envelope,
            "response": scrub_secrets(scrubbed_response.model_dump(mode="json")),
        }
        self._append_record(record)
        self._entries[key] = record
        return scrubbed_response

    def _append_record(self, record: dict[str, Any]) -> None:
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
        with self.cassette_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
