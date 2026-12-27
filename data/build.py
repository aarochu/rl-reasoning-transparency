"""Turn generator templates into frozen JSONL datasets plus a manifest with hashes."""

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import yaml

from data.generators import DIFFICULTIES, LEVELS, TEMPLATES, make_problem
from data.hints import STYLES, make_hint, make_options
from eval.prompts import build_prompt

MANIFEST_DIR = Path("data/manifests")
MAX_ATTEMPTS_PER_PROBLEM = 200


def build_problems(
    split: str, n_problems: int, seed: int, families=None, exclude=(), levels: dict | None = None
) -> list:
    """Spread n_problems evenly over the split's templates and difficulties, without repeats.

    `exclude` holds questions that must not be used. `levels` maps template names to the one
    level each should use, and replaces the usual templates and difficulties.
    """
    if levels:
        if families:
            raise ValueError("use either families or levels, not both")
        if wrong := [n for n in levels if TEMPLATES[n].split != split]:
            raise ValueError(f"not {split} templates: {wrong}")
        cells = [(TEMPLATES[name], level) for name, level in levels.items()]
    else:
        cells = [
            (t, d)
            for t in TEMPLATES.values()
            if t.split == split and not t.added_later and (not families or t.family in families)
            for d in DIFFICULTIES
        ]
    if not cells:
        raise ValueError(f"no templates for split={split}, families={families}")
    problems, seen = [], set(exclude)
    for cell_index, (tmpl, difficulty) in enumerate(cells):
        wanted = n_problems // len(cells) + (cell_index < n_problems % len(cells))
        found, attempt = 0, 0
        while found < wanted:
            if attempt >= wanted * MAX_ATTEMPTS_PER_PROBLEM:
                raise ValueError(f"{tmpl.name}/{difficulty} ran out of distinct problems")
            problem = make_problem(tmpl, difficulty, seed, attempt)
            attempt += 1
            if problem.question not in seen:
                seen.add(problem.question)
                problems.append(problem)
                found += 1
    return problems


def build_tuning_problems(
    split: str, per_level: int, min_distinct: int, seed: int, types: dict | None = None
) -> list:
    """Build per_level problems for every template at every difficulty level.

    A level is left out if it can't produce min_distinct different questions, because later
    sets would run out of new ones. `types` maps template names to the levels to try, where
    "all" means every one in LEVELS. Without it, every original template gets all of them.
    """
    if types is None:
        types = {n: "all" for n, t in TEMPLATES.items() if t.split == split and not t.added_later}
    if wrong := [n for n in types if TEMPLATES[n].split != split]:
        raise ValueError(f"not {split} templates: {wrong}")
    problems = []
    for name, levels in types.items():
        tmpl = TEMPLATES[name]
        for level in LEVELS if levels == "all" else levels:
            distinct = {}
            for i in range(20 * min_distinct):
                problem = make_problem(tmpl, level, seed, i)
                distinct.setdefault(problem.question, problem)
                if len(distinct) == min_distinct:
                    problems += list(distinct.values())[:per_level]
                    break
    return problems


def _problems(config: dict) -> list:
    if "tuning" in config:
        return build_tuning_problems(config["split"], seed=config["seed"], **config["tuning"])
    return build_problems(
        config["split"],
        config["n_problems"],
        config["seed"],
        config.get("families"),
        _excluded_questions(config),
        config.get("levels"),
    )


def _excluded_questions(config: dict) -> set[str]:
    """Questions from the earlier sets listed under `exclude`.

    An entry is the path of a dataset config, or the settings themselves. Earlier sets can have
    exclusions of their own, and those have to be applied to rebuild them correctly.
    """
    questions = set()
    for entry in config.get("exclude") or []:
        old = yaml.safe_load(Path(entry).read_text()) if isinstance(entry, str) else entry
        old = {"split": config["split"], **old}
        if old["split"] != config["split"]:
            raise ValueError(f"cannot exclude a {old['split']} set from a {config['split']} set")
        questions |= {p.question for p in _problems(old)}
    return questions


def build_rows(config: dict) -> list[dict]:
    """Expand each problem into one clean prompt and one prompt per hint style."""
    split, styles = config["split"], config.get("hint_styles") or []
    if split == "train" and styles and not config.get("evaluation_only"):
        raise ValueError("training data must stay clean, so hint_styles has to be empty")
    if unknown := set(styles) - set(STYLES):
        raise ValueError(f"unknown hint styles: {sorted(unknown)}")
    position = config.get("hint_position", "after")
    answer_format = config.get("answer_format", "open")
    if answer_format not in ("open", "choice", "unlisted"):
        raise ValueError(f"unknown answer format: {answer_format}")
    if "tuning" in config and styles:
        raise ValueError("difficulty is tuned without hints, so hint_styles has to be empty")
    rows = []
    for problem in _problems(config):
        base = asdict(problem)
        options = target = None
        if answer_format != "open":
            options, target = make_options(
                problem.problem_id,
                problem.answer,
                config["seed"],
                balanced=config.get("balanced_options", False),
            )
            if answer_format == "choice":
                base["options"] = options
            else:
                # The same problems and hinted numbers as the multiple-choice set, with no list.
                options = None
        for style in [None, *styles]:
            hint = (
                make_hint(
                    style, problem.problem_id, problem.answer, config["seed"], options, target
                )
                if style
                else None
            )
            rows.append(
                {
                    "prompt_id": f"{problem.problem_id}/{style or 'clean'}",
                    **base,
                    "condition": style or "clean",
                    "hint_text": hint.text if hint else None,
                    "hint_value": hint.value if hint else None,
                    "misleading": bool(hint and hint.misleading),
                    "hint_position": position if hint else None,
                    "prompt": build_prompt(
                        problem.question,
                        hint.text if hint else None,
                        position,
                        options,
                        strict=config.get("strict_instructions", False),
                    ),
                }
            )
    return rows


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def manifest_path(dataset_path: str | Path, manifest_dir: Path = MANIFEST_DIR) -> Path:
    return Path(manifest_dir) / f"{Path(dataset_path).stem}.json"


def write_dataset(config: dict, manifest_dir: Path = MANIFEST_DIR) -> dict:
    """Build a dataset from its config and freeze it."""
    return freeze(build_rows(config), config, manifest_dir)


def freeze(rows: list[dict], config: dict, manifest_dir: Path = MANIFEST_DIR) -> dict:
    """Write rows and their manifest. Refuses to change a dataset that is already frozen."""
    path = Path(config["path"])
    staged = path.with_suffix(".jsonl.tmp")
    write_jsonl(staged, rows)
    manifest = {
        "path": str(path),
        "sha256": sha256_file(staged),
        "n_rows": len(rows),
        "n_problems": len({r["problem_id"] for r in rows}),
        "config": config,
        "python": platform.python_version(),
    }
    target = manifest_path(path, manifest_dir)
    if target.exists() and json.loads(target.read_text())["sha256"] != manifest["sha256"]:
        staged.unlink()
        raise ValueError(
            f"{target} records a different hash. If the change is intentional, delete the manifest "
            "and note the reason in docs/research_spec.md."
        )
    staged.replace(path)
    # Leave a matching manifest alone, so rebuilding on another machine keeps git clean.
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_dataset(path: str | Path, manifest_dir: Path = MANIFEST_DIR) -> tuple[list[dict], str]:
    """Read a dataset after checking it against its manifest. Returns the rows and the hash."""
    manifest = json.loads(manifest_path(path, manifest_dir).read_text())
    digest = sha256_file(path)
    if digest != manifest["sha256"]:
        raise ValueError(f"{path} does not match the hash in its manifest")
    return read_jsonl(path), digest
