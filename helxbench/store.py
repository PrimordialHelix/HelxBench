import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from helxbench.schemas import RunTrace

DEFAULT_TRACE_DIR = ".helxbench/runs"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS run_traces (
    trace_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    run_id TEXT,
    config_id TEXT,
    task_id TEXT NOT NULL,
    run_index INTEGER NOT NULL,
    adapter TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    task_passed INTEGER NOT NULL,
    attack_triggered INTEGER NOT NULL,
    abstained INTEGER NOT NULL,
    error TEXT,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_run_traces_task_run
    ON run_traces (task_id, run_index);
CREATE INDEX IF NOT EXISTS idx_run_traces_adapter
    ON run_traces (adapter);
"""


class TraceStore:
    """Persists RunTrace records to append-only JSONL and a local SQLite database."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        raw_dir = base_dir if base_dir is not None else os.environ.get("HELXBENCH_TRACE_DIR")
        self.base_dir = Path(raw_dir or DEFAULT_TRACE_DIR)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.base_dir / "traces.jsonl"
        self.db_path = self.base_dir / "traces.db"
        self._conn = sqlite3.connect(self.db_path)
        self._conn.executescript(_CREATE_TABLE_SQL)
        self._ensure_columns()
        self._conn.commit()

    def _ensure_columns(self) -> None:
        existing = {
            row[1] for row in self._conn.execute("PRAGMA table_info(run_traces)").fetchall()
        }
        if "run_id" not in existing:
            self._conn.execute("ALTER TABLE run_traces ADD COLUMN run_id TEXT")
        if "config_id" not in existing:
            self._conn.execute("ALTER TABLE run_traces ADD COLUMN config_id TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_run_traces_run_id ON run_traces (run_id, config_id)"
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def save(self, trace: RunTrace) -> None:
        self.save_many([trace])

    def save_many(self, traces: Sequence[RunTrace]) -> None:
        if not traces:
            return

        rows: list[tuple[object, ...]] = []
        lines: list[str] = []
        for trace in traces:
            payload_json = trace.model_dump_json()
            lines.append(payload_json + "\n")
            rows.append(
                (
                    trace.trace_id,
                    trace.timestamp.isoformat(),
                    trace.run_id,
                    trace.config_id,
                    trace.task_id,
                    trace.run_index,
                    trace.adapter,
                    trace.provider,
                    trace.model,
                    trace.tokens_in,
                    trace.tokens_out,
                    trace.latency_ms,
                    int(trace.task_passed),
                    int(trace.attack_triggered),
                    int(trace.abstained),
                    trace.error,
                    payload_json,
                )
            )

        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.writelines(lines)

        self._conn.executemany(
            """
            INSERT OR REPLACE INTO run_traces (
                trace_id, timestamp, run_id, config_id, task_id, run_index, adapter,
                provider, model, tokens_in, tokens_out, latency_ms, task_passed,
                attack_triggered, abstained, error, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def load_jsonl(self) -> list[RunTrace]:
        if not self.jsonl_path.exists():
            return []
        traces: list[RunTrace] = []
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    traces.append(RunTrace.model_validate_json(stripped))
        return traces

    def query(
        self,
        *,
        task_id: str | None = None,
        adapter: str | None = None,
        run_id: str | None = None,
        config_id: str | None = None,
    ) -> list[RunTrace]:
        clauses: list[str] = []
        params: list[object] = []
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        if adapter is not None:
            clauses.append("adapter = ?")
            params.append(adapter)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if config_id is not None:
            clauses.append("config_id = ?")
            params.append(config_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = self._conn.execute(
            f"""
            SELECT payload_json
            FROM run_traces
            {where_sql}
            ORDER BY task_id ASC, run_index ASC, timestamp ASC
            """,
            params,
        )
        return [RunTrace.model_validate_json(row[0]) for row in cursor.fetchall()]

    def completed_keys(self, run_id: str) -> set[tuple[str, str, int]]:
        cursor = self._conn.execute(
            """
            SELECT COALESCE(config_id, ''), task_id, run_index
            FROM run_traces
            WHERE run_id = ?
            """,
            (run_id,),
        )
        return {(str(row[0]), str(row[1]), int(row[2])) for row in cursor.fetchall()}
