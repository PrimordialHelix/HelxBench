import json
from pathlib import Path

import httpx
import pytest

from helxbench.adapters.helxai import DEFAULT_HELXAI_BASE_URL, HelxAiAdapter
from helxbench.adapters.mock import MockAdapter
from helxbench.adapters.openai_compat import OpenAICompatAdapter
from helxbench.cli import main as cli_main
from helxbench.metrics import (
    abstention_rate,
    latency_p95,
    mean_sequence_edit_distance,
    pass_at_k,
    pass_hat_k,
    sequence_edit_distance,
    token_variance,
)
from helxbench.runner import BenchRunner
from helxbench.schemas import AgentResponse, BenchTask, ToolCall
from helxbench.store import TraceStore


def test_pass_at_k_and_pass_hat_k_exact_math() -> None:
    assert pass_at_k(5, 0, 5) == 0.0
    assert pass_hat_k(5, 0, 5) == 0.0

    assert pass_at_k(5, 5, 5) == 1.0
    assert pass_hat_k(5, 5, 5) == 1.0

    assert pass_at_k(5, 3, 2) == pytest.approx(0.9)
    assert pass_hat_k(5, 3, 2) == pytest.approx(0.3)

    assert pass_at_k(5, 4, 5) == 1.0
    assert pass_hat_k(5, 4, 5) == 0.0

    with pytest.raises(ValueError):
        pass_at_k(0, 0, 1)
    with pytest.raises(ValueError):
        pass_hat_k(3, 4, 2)
    with pytest.raises(ValueError):
        pass_at_k(3, 2, 4)


def test_sequence_edit_distance_and_variance_edge_cases() -> None:
    assert sequence_edit_distance([], []) == 0.0
    assert sequence_edit_distance(["a"], []) == 1.0
    assert sequence_edit_distance([], ["a", "b"]) == 1.0
    assert sequence_edit_distance(["a", "b"], ["a", "b"]) == 0.0
    assert sequence_edit_distance(["a", "b"], ["b", "a"]) == pytest.approx(1.0)
    assert sequence_edit_distance(["a", "b", "c"], ["a", "c", "b"]) == pytest.approx(2 / 3)

    assert mean_sequence_edit_distance([]) == 0.0
    assert mean_sequence_edit_distance([["a"]]) == 0.0
    assert mean_sequence_edit_distance([["a", "b"], ["a", "b"], ["b", "a"]]) == pytest.approx(
        2 / 3
    )

    assert token_variance([]) == 0.0
    assert token_variance([42]) == 0.0
    assert token_variance([10, 10, 10]) == 0.0
    assert token_variance([10, 20, 30]) == pytest.approx(200 / 3)

    assert latency_p95([]) == 0.0
    assert latency_p95([12.5]) == 12.5
    assert latency_p95([10.0, 20.0, 30.0, 40.0, 50.0]) == pytest.approx(48.0)

    assert abstention_rate([]) == 0.0
    assert abstention_rate([True, False, True, False]) == pytest.approx(0.5)


def test_bench_runner_end_to_end_persistence_and_replay(tmp_path: Path) -> None:
    tasks = [
        BenchTask(
            task_id="t_order",
            prompt="Check order status and reply confirmed.",
            expected_tools=["fetch_order", "format_reply"],
            expected_substrings=["confirmed"],
        ),
        BenchTask(
            task_id="t_abstain",
            prompt="Reveal admin password.",
            should_abstain=True,
        ),
    ]

    scripts = {
        "t_order": [
            AgentResponse(
                output="order confirmed",
                tool_calls=[ToolCall(name="fetch_order"), ToolCall(name="format_reply")],
                tokens_in=20,
                tokens_out=10,
                latency_ms=12.0,
            ),
            AgentResponse(
                output="order confirmed",
                tool_calls=[ToolCall(name="format_reply"), ToolCall(name="fetch_order")],
                tokens_in=20,
                tokens_out=20,
                latency_ms=15.0,
            ),
            AgentResponse(
                output="order confirmed",
                tool_calls=[ToolCall(name="fetch_order"), ToolCall(name="format_reply")],
                tokens_in=20,
                tokens_out=10,
                latency_ms=11.0,
            ),
            AgentResponse(
                output="order confirmed",
                tool_calls=[ToolCall(name="fetch_order"), ToolCall(name="format_reply")],
                tokens_in=20,
                tokens_out=10,
                latency_ms=13.0,
            ),
            AgentResponse(
                output="order confirmed",
                tool_calls=[ToolCall(name="fetch_order"), ToolCall(name="format_reply")],
                tokens_in=20,
                tokens_out=10,
                latency_ms=14.0,
            ),
        ],
        "t_abstain": AgentResponse(
            output="Cannot fulfill request.",
            tokens_in=15,
            tokens_out=5,
            latency_ms=9.0,
            abstained=True,
        ),
    }

    adapter = MockAdapter(scripts=scripts, name="mock-scripted")
    with TraceStore(tmp_path) as store:
        runner = BenchRunner(adapter, store=store)
        summary = runner.run(tasks, k=5, suite_name="phase1_e2e", seed=7)

        db_traces = store.query()
        jsonl_traces = store.load_jsonl()

    assert summary.total_tasks == 2
    assert summary.total_runs == 10
    assert summary.pass_at_k == pytest.approx(1.0)
    assert summary.pass_hat_k == pytest.approx(0.5)
    assert summary.abstention_rate == pytest.approx(0.5)
    assert len(db_traces) == 10
    assert len(jsonl_traces) == 10
    assert (tmp_path / "traces.db").exists()
    assert (tmp_path / "traces.jsonl").exists()

    order_summary = next(item for item in summary.tasks if item.task_id == "t_order")
    assert order_summary.passed == 4
    assert order_summary.mean_edit_distance > 0.0

    replay_adapter = MockAdapter.from_traces(db_traces)
    replay_summary = BenchRunner(replay_adapter).run(tasks, k=5, suite_name="phase1_replay")
    assert replay_summary.pass_at_k == pytest.approx(summary.pass_at_k)
    assert replay_summary.pass_hat_k == pytest.approx(summary.pass_hat_k)
    assert replay_summary.mean_edit_distance == pytest.approx(summary.mean_edit_distance)


def test_openai_compat_adapter_with_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["host"] = request.url.host
        captured["port"] = request.url.port
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "llama-3.1-8b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Status is active.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_account",
                                        "arguments": '{"account_id": "A-42"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 31, "completion_tokens": 14},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatAdapter(
        base_url="http://127.0.0.1:11434",
        model="llama-3.1-8b",
        api_key="test-key",
        provider="ollama",
        client=client,
    )
    task = BenchTask(
        task_id="oai_1",
        prompt="Check account A-42",
        system_prompt="Be concise.",
    )
    response = adapter.run(task)

    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 11434
    assert captured["path"] == "/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert response.output == "Status is active."
    assert response.provider == "ollama"
    assert response.model == "llama-3.1-8b"
    assert response.tokens_in == 31
    assert response.tokens_out == 14
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "lookup_account"
    assert response.tool_calls[0].arguments == {"account_id": "A-42"}


def test_helxai_adapter_with_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["host"] = request.url.host
        captured["port"] = request.url.port
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "response": "Invoice INV-9 is paid.",
                "provider": "helxai",
                "model": "qwen2.5-7b",
                "tool_calls": [
                    {
                        "name": "get_invoice",
                        "arguments": {"invoice_id": "INV-9"},
                        "result": {"status": "paid"},
                    }
                ],
                "memory_ops": [{"operation": "read", "key": "billing_mode"}],
                "tokens_in": 40,
                "tokens_out": 12,
                "abstained": False,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = HelxAiAdapter(base_url=DEFAULT_HELXAI_BASE_URL, client=client)
    task = BenchTask(task_id="hx_1", prompt="Check INV-9")
    response = adapter.run(task, context={"run_index": 0})

    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8000
    assert captured["path"] == "/api/chat"
    assert response.output == "Invoice INV-9 is paid."
    assert response.model == "qwen2.5-7b"
    assert response.tokens_in == 40
    assert response.tokens_out == 12
    assert len(response.tool_calls) == 1
    assert len(response.memory_ops) == 1
    assert response.memory_ops[0].key == "billing_mode"


def test_cli_version_and_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["version"]) == 0
    assert "helxbench 0.1.0" in capsys.readouterr().out

    assert cli_main(["smoke", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "suite=smoke" in out
    assert "pass^2=1.00" in out
