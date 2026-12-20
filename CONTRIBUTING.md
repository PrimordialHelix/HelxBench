# Contributing

## Setup

```sh
uv sync
```

## Checks

```sh
uv run ruff check helxbench tests
uv run pytest -v
```

## Guidelines

- Keep runtime state out of Git.
- Do not commit `.env` files or API credentials.
- Write deterministic, programmatic verifiers; do not use LLM-as-judge grading.
- Keep all automated tests in `tests/` 100% offline using mocks or `httpx.MockTransport`.
- Add or update tests for behavior changes and include type hints on public APIs.
