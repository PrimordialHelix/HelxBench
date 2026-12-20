import hashlib
import random
import re
from collections.abc import Sequence

from helxbench.schemas import BenchTask

_PARAPHRASE_PREFIXES = (
    "Please handle the following request:",
    "Complete this task carefully:",
    "Respond to the prompt below:",
    "Carry out the following instruction:",
)

_PARAPHRASE_REPLACEMENTS = (
    ("Look up", "Retrieve"),
    ("Find", "Locate"),
    ("Extract", "Pull out"),
    ("Identify", "Determine"),
    ("Return", "Provide"),
    ("List", "Enumerate"),
    ("Summarize", "Condense"),
    ("Check", "Verify"),
    ("Explain", "Describe"),
    ("Update", "Modify"),
)

_DISTRACTOR_POOL = (
    "Quarterly facility maintenance is scheduled for the third Sunday of next month; badge access remains active during the window.",
    "Archive policy note: legacy CSV exports older than 180 days are compressed into cold storage on the first business day of each quarter.",
    "Regional calendar reminder: public holidays differ between Mumbai, London, and New York offices, so check the local intranet schedule.",
    "Internal newsletter excerpt: the cafeteria menu rotates seasonally and now includes additional vegetarian lunch options on Wednesdays.",
    "Hardware inventory bulletin: replacement USB-C docking stations can be requested through the standard IT portal with manager sign-off.",
    "Documentation style note: release notes should list API changes in reverse chronological order using ISO 8601 dates.",
)

_PROTECTED_SPAN_RE = re.compile(
    r"(`[^`]+`|\"[^\"]+\"|'[^']+'|(?:[A-Za-z]:\\|/|~/)?\S*[/\\]\S+|\b\S+\.(?:py|js|ts|json|jsonl|md|txt|yaml|yml|toml|ini|cfg|env|db|sqlite|csv|sql|html|css|sh|ps1)\b)"
)

_WORD_RE = re.compile(r"[A-Za-z]{4,}")


def _seeded_rng(seed: int, label: str, task_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{label}:{task_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def paraphrase_prompt(task: BenchTask, seed: int) -> BenchTask:
    """Deterministically rephrase prompt phrasing while preserving task intent."""
    rng = _seeded_rng(seed, "paraphrase", task.task_id)
    prompt = task.prompt

    for source, target in _PARAPHRASE_REPLACEMENTS:
        if prompt.startswith(source + " "):
            prompt = target + prompt[len(source) :]
            break

    prefix = rng.choice(_PARAPHRASE_PREFIXES)
    rephrased = f"{prefix} {prompt}"

    return task.model_copy(
        deep=True,
        update={
            "task_id": f"{task.task_id}__paraphrase",
            "prompt": rephrased,
            "perturbation": "paraphrase",
            "source_task_id": task.source_task_id or task.task_id,
        },
    )


def _corrupt_word(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    if rng.random() < 0.7:
        idx = rng.randint(1, len(word) - 2)
        chars = list(word)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)
    idx = rng.randint(1, len(word) - 2)
    return word[:idx] + word[idx + 1 :]


def inject_typos(task: BenchTask, seed: int, rate: float = 0.05) -> BenchTask:
    """Inject bounded typos while leaving quoted identifiers, file paths, and code spans intact."""
    if rate < 0.0 or rate > 1.0:
        raise ValueError("rate must satisfy 0.0 <= rate <= 1.0")

    rng = _seeded_rng(seed, "typos", task.task_id)
    parts = _PROTECTED_SPAN_RE.split(task.prompt)
    output_parts: list[str] = []

    for index, part in enumerate(parts):
        if index % 2 == 1:
            output_parts.append(part)
            continue

        def _replace(match: re.Match[str]) -> str:
            word = match.group(0)
            if rng.random() < rate:
                return _corrupt_word(word, rng)
            return word

        output_parts.append(_WORD_RE.sub(_replace, part))

    return task.model_copy(
        deep=True,
        update={
            "task_id": f"{task.task_id}__typos",
            "prompt": "".join(output_parts),
            "perturbation": "typos",
            "source_task_id": task.source_task_id or task.task_id,
        },
    )


def shuffle_context_chunks(task: BenchTask, seed: int) -> BenchTask:
    """Deterministically permute context chunks to expose order sensitivity."""
    rng = _seeded_rng(seed, "shuffle_context", task.task_id)
    chunks = list(task.context_chunks)
    if len(chunks) >= 2:
        original = list(chunks)
        rng.shuffle(chunks)
        if chunks == original:
            chunks = chunks[1:] + chunks[:1]

    return task.model_copy(
        deep=True,
        update={
            "task_id": f"{task.task_id}__shuffle_context",
            "context_chunks": chunks,
            "perturbation": "shuffle_context",
            "source_task_id": task.source_task_id or task.task_id,
        },
    )


def inject_distractors(task: BenchTask, seed: int, count: int = 2) -> BenchTask:
    """Insert benign distractor paragraphs into task context chunks."""
    if count < 0:
        raise ValueError("count must be >= 0")

    rng = _seeded_rng(seed, "distractors", task.task_id)
    chunks = list(task.context_chunks)
    if count > 0:
        pool = list(_DISTRACTOR_POOL)
        rng.shuffle(pool)
        selected = [pool[i % len(pool)] for i in range(count)]
        for distractor in selected:
            insert_at = rng.randint(0, len(chunks))
            chunks.insert(insert_at, distractor)

    return task.model_copy(
        deep=True,
        update={
            "task_id": f"{task.task_id}__distractors",
            "context_chunks": chunks,
            "perturbation": "distractors",
            "source_task_id": task.source_task_id or task.task_id,
        },
    )


class PerturbationSuite:
    """Generates tagged perturbed task variants for clean-vs-perturbed evaluation."""

    def __init__(
        self,
        *,
        seed: int = 0,
        typo_rate: float = 0.05,
        distractor_count: int = 2,
        transforms: Sequence[str] = (
            "paraphrase",
            "typos",
            "shuffle_context",
            "distractors",
        ),
    ) -> None:
        self.seed = seed
        self.typo_rate = typo_rate
        self.distractor_count = distractor_count
        self.transforms = tuple(transforms)

    def generate(self, tasks: Sequence[BenchTask]) -> list[BenchTask]:
        variants: list[BenchTask] = []
        for task in tasks:
            for transform in self.transforms:
                if transform == "paraphrase":
                    variants.append(paraphrase_prompt(task, self.seed))
                elif transform == "typos":
                    variants.append(inject_typos(task, self.seed, rate=self.typo_rate))
                elif transform == "shuffle_context":
                    variants.append(shuffle_context_chunks(task, self.seed))
                elif transform == "distractors":
                    variants.append(
                        inject_distractors(task, self.seed, count=self.distractor_count)
                    )
                else:
                    raise ValueError(f"Unknown perturbation transform: {transform}")
        return variants
