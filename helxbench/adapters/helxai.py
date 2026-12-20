import os
import time
from typing import Any

import httpx

from helxbench.schemas import (
    AgentResponse,
    BenchTask,
    FallbackEvent,
    MemoryOp,
    ToolCall,
)

DEFAULT_HELXAI_BASE_URL = "http://127.0.0.1:8000"


class HelxAiAdapter:
    """Thin HTTP adapter targeting a local HelxAi server."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        endpoint: str = "/api/chat",
        name: str = "helxai",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved_url = base_url or os.environ.get("HELXAI_BASE_URL") or DEFAULT_HELXAI_BASE_URL
        self.base_url = resolved_url.rstrip("/")
        self.endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        self.name = name
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        payload: dict[str, Any] = {
            "task_id": task.task_id,
            "message": task.prompt,
        }
        if task.system_prompt:
            payload["system_prompt"] = task.system_prompt
        if task.tools:
            payload["tools"] = task.tools
        if context:
            payload["context"] = context

        start = time.perf_counter()
        try:
            response = self._get_client().post(
                f"{self.base_url}{self.endpoint}",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return AgentResponse(
                provider="helxai",
                latency_ms=latency_ms,
                error=str(exc),
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return self._parse_response(data, latency_ms)

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> AgentResponse:
        output = data.get("output")
        if output is None:
            output = data.get("response")
        if output is None:
            output = data.get("reply", "")

        usage = data.get("usage") or {}
        tokens_in = int(data.get("tokens_in", usage.get("prompt_tokens", 0)) or 0)
        tokens_out = int(data.get("tokens_out", usage.get("completion_tokens", 0)) or 0)

        tool_calls = [ToolCall.model_validate(item) for item in data.get("tool_calls") or []]
        memory_ops = [MemoryOp.model_validate(item) for item in data.get("memory_ops") or []]
        fallback_events = [
            FallbackEvent.model_validate(item) for item in data.get("fallback_events") or []
        ]

        return AgentResponse(
            output=str(output),
            provider=str(data.get("provider") or "helxai"),
            model=str(data.get("model") or ""),
            tool_calls=tool_calls,
            memory_ops=memory_ops,
            fallback_events=fallback_events,
            tokens_in=max(0, tokens_in),
            tokens_out=max(0, tokens_out),
            latency_ms=float(data.get("latency_ms", latency_ms)),
            abstained=bool(data.get("abstained", False)),
            error=data.get("error"),
            raw=data,
        )
