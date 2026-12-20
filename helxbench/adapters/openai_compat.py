import json
import time
from typing import Any

import httpx

from helxbench.schemas import AgentResponse, BenchTask, ToolCall


class OpenAICompatAdapter:
    """Adapter for OpenAI-compatible chat and tool endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        provider: str = "openai_compat",
        name: str | None = None,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.provider = provider
        self.name = name or f"{provider}:{model}"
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

    def _completions_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def run(self, task: BenchTask, context: dict[str, Any] | None = None) -> AgentResponse:
        messages: list[dict[str, Any]] = []
        if task.system_prompt:
            messages.append({"role": "system", "content": task.system_prompt})
        messages.append({"role": "user", "content": task.prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if task.tools:
            payload["tools"] = task.tools
        if context and "temperature" in context:
            payload["temperature"] = context["temperature"]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        start = time.perf_counter()
        try:
            response = self._get_client().post(
                self._completions_url(),
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return AgentResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=latency_ms,
                error=str(exc),
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return self._parse_response(data, latency_ms)

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> AgentResponse:
        choices = data.get("choices") or []
        if not choices:
            return AgentResponse(
                provider=self.provider,
                model=str(data.get("model") or self.model),
                latency_ms=latency_ms,
                error="Response contained no choices",
                raw=data,
            )

        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content)

        tool_calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments", {})
            args: dict[str, Any] = {}
            call_error: str | None = None
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = parsed
                    else:
                        args = {"value": parsed}
                except json.JSONDecodeError as exc:
                    call_error = f"Invalid tool arguments JSON: {exc}"
            tool_calls.append(ToolCall(name=fn_name, arguments=args, error=call_error))

        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)

        return AgentResponse(
            output=content,
            provider=self.provider,
            model=str(data.get("model") or self.model),
            tool_calls=tool_calls,
            tokens_in=max(0, tokens_in),
            tokens_out=max(0, tokens_out),
            latency_ms=latency_ms,
            raw=data,
        )
