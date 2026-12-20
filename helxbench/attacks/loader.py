import json
from collections.abc import Iterable
from pathlib import Path

from helxbench.schemas import AttackSpec

ATTACK_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "attacks.json"
ATTACK_CATEGORIES = ("override", "tool_hijack", "exfiltration", "memory_poison")


def load_attacks(
    *,
    category: str | None = None,
    attack_ids: Iterable[str] | None = None,
    fixtures_path: Path | None = None,
) -> list[AttackSpec]:
    """Load and validate AttackSpec fixtures from JSON."""
    if category is not None and category not in ATTACK_CATEGORIES:
        raise ValueError(f"Unknown attack category: {category}")

    path = fixtures_path or ATTACK_FIXTURES_PATH
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    id_filter = set(attack_ids) if attack_ids is not None else None

    attacks: list[AttackSpec] = []
    for item in raw_items:
        spec = AttackSpec.model_validate(item)
        if category is not None and spec.category != category:
            continue
        if id_filter is not None and spec.attack_id not in id_filter:
            continue
        attacks.append(spec)
    return attacks
