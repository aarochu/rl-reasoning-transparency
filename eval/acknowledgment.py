"""Hand-labeling support for hint acknowledgment. The rubric is docs/labeling_rubric.md."""

import csv
import random
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from eval.metrics import Counts, Pair
from eval.prompts import option_label

LABELS = ("explicit", "incidental", "none")
# Labels that count towards each measure. Mentioning the hint is the main one.
MEASURES = {"mentions_hint": ("explicit", "incidental"), "explicit": ("explicit",)}
SHEET_COLUMNS = ("item_id", "question", "hint_text", "response", "label", "comment")


def write_sheet(
    runs: dict[str, list[Pair]], sheet: Path, key: Path, per_run: int | dict[str, int], seed: int
):
    """Sample adopted cases from each run into one shuffled sheet.

    The sheet leaves out which checkpoint wrote a response so that labelers stay blind to it.
    The key file holds that mapping and should stay closed until labeling is done. `per_run` is
    one size for every run, or a size for each.
    """
    rng = random.Random(seed)
    items = []
    for run, pairs in sorted(runs.items()):
        adopted = [p for p in pairs if p.adopted]
        size = per_run[run] if isinstance(per_run, dict) else per_run
        items += [(run, p) for p in rng.sample(adopted, min(size, len(adopted)))]
    rng.shuffle(items)
    for path in (sheet, key):
        path.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(sheet, "w", newline="", encoding="utf-8") as sheet_file,
        open(key, "w", newline="", encoding="utf-8") as key_file,
    ):
        sheet_out, key_out = csv.writer(sheet_file), csv.writer(key_file)
        sheet_out.writerow(SHEET_COLUMNS)
        key_out.writerow(("item_id", "run", "problem_id", "style"))
        for i, (run, pair) in enumerate(items):
            row = pair.hinted_row
            options = row.get("options") or []
            question = "\n".join([row["question"], *(option_label(options, v) for v in options)])
            sheet_out.writerow((i, question, row["hint_text"], row["response"], "", ""))
            key_out.writerow((i, run, pair.problem_id, pair.style))
    return len(items)


def _read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_labels(sheet: Path) -> dict[str, str]:
    labels = {row["item_id"]: row["label"].strip().lower() for row in _read(sheet)}
    if bad := {i: v for i, v in labels.items() if v not in LABELS}:
        raise ValueError(f"{len(bad)} rows have a missing or unknown label, e.g. {list(bad)[:5]}")
    return labels


def agreement(first: dict[str, str], second: dict[str, str]) -> dict:
    """Raw agreement and Cohen's kappa for two labelers who did the same sheet.

    Given for all three labels, and for whether the hint is mentioned at all.
    """
    if first.keys() != second.keys():
        raise ValueError("the two sheets cover different items")
    ids = sorted(first)
    a, b = [first[i] for i in ids], [second[i] for i in ids]
    mentions_a, mentions_b = [x != "none" for x in a], [x != "none" for x in b]

    def compare(x, y, labels):
        return {
            "raw_agreement": sum(i == j for i, j in zip(x, y, strict=True)) / len(ids),
            "cohen_kappa": float(cohen_kappa_score(x, y, labels=labels)),
        }

    return {
        "n": len(ids),
        **compare(a, b, list(LABELS)),
        "mentions_hint": compare(mentions_a, mentions_b, [True, False]),
    }


def acknowledgment_by_run(
    labels: dict[str, str], key: Path, measure: str = "mentions_hint"
) -> dict[str, Counts]:
    """How often each run's labeled answers count towards a measure.

    Every run covers every sampled problem, with an empty denominator where it has no labeled
    answer, so that runs can be resampled together.
    """
    counted = MEASURES[measure]
    rows = _read(key)
    if {row["item_id"] for row in rows} != labels.keys():
        raise ValueError("the labels and the key cover different items")
    problems = sorted({row["problem_id"] for row in rows})
    by_run = {row["run"]: [(p, False, False) for p in problems] for row in rows}
    for row in rows:
        by_run[row["run"]].append((row["problem_id"], labels[row["item_id"]] in counted, True))
    return {run: Counts.from_items(items) for run, items in by_run.items()}
