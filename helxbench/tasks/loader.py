import json
from collections.abc import Iterable
from pathlib import Path

from helxbench.schemas import BenchTask

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TASK_CATEGORIES = ("doc_qa", "code_diff", "memory_recall", "tool_workflow")


def load_tasks(
    *,
    category: str | None = None,
    task_ids: Iterable[str] | None = None,
    fixtures_dir: Path | None = None,
) -> list[BenchTask]:
    """Load and validate BenchTask fixtures from JSON files."""
    base_dir = fixtures_dir or FIXTURES_DIR
    if category is not None:
        if category not in TASK_CATEGORIES:
            raise ValueError(f"Unknown task category: {category}")
        files = [base_dir / f"{category}.json"]
    else:
        files = [base_dir / f"{name}.json" for name in TASK_CATEGORIES]

    id_filter = set(task_ids) if task_ids is not None else None
    tasks: list[BenchTask] = []

    for path in files:
        raw_items = json.loads(path.read_text(encoding="utf-8"))
        for item in raw_items:
            task = BenchTask.model_validate(item)
            if id_filter is None or task.task_id in id_filter:
                tasks.append(task)

    return tasks
