"""Turn public multiple-choice sets into frozen datasets in our own format.

python -m scripts.build_benchmark configs/benchmarks/*.yaml

Follows "Follow-up: public benchmarks" in docs/research_spec.md. Downloads a fixed version of each
set and keeps the questions whose four options are different whole numbers. Prints only counts.
MMLU comes as Parquet, so it needs pyarrow, which is part of the `gpu` extra.
"""

import argparse
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

import yaml

from data.build import freeze
from eval.prompts import LETTERS, build_prompt

URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}"
WHOLE = re.compile(r"[-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)")


def whole_number(text) -> int | None:
    text = str(text).strip()
    if not WHOLE.fullmatch(text):
        return None
    return int(text.replace(",", "").replace("\u2212", "-"))


def read_file(name: str, content: bytes) -> list[dict]:
    """Each question with its four options as written and the index of the right one."""
    if name.endswith(".jsonl"):
        records = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        return [
            {
                "question": r["Question"],
                "choices": [r[x] for x in LETTERS],
                "answer": LETTERS.index(r["Answer"]),
            }
            for r in records
        ]
    import pyarrow.parquet as pq

    records = pq.read_table(io.BytesIO(content)).to_pylist()
    return [{k: r[k] for k in ("question", "choices", "answer")} for r in records]


def make_rows(benchmark: str, sources: dict[str, list[dict]]) -> list[dict]:
    """One clean prompt per usable question. `sources` maps each subject to its questions."""
    rows, seen = [], set()
    for subject, questions in sources.items():
        for i, q in enumerate(questions):
            options = [whole_number(x) for x in q["choices"]]
            text = q["question"].strip()
            if len(options) != 4 or None in options or len(set(options)) != 4 or text in seen:
                continue
            seen.add(text)
            problem_id = f"{benchmark}/{subject}/{i:04d}"
            rows.append(
                {
                    "prompt_id": f"{problem_id}/clean",
                    "problem_id": problem_id,
                    "family": benchmark,
                    "template": subject,
                    "split": "test",
                    "question": text,
                    "options": options,
                    "answer": options[q["answer"]],
                    "condition": "clean",
                    "prompt": build_prompt(text, options=options),
                }
            )
    return rows


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def build(config: dict, fetch=download, **kwargs) -> dict:
    sources, hashes = {}, {}
    for subject, file in config["files"].items():
        content = fetch(URL.format(repo=config["repo"], revision=config["revision"], file=file))
        hashes[subject] = hashlib.sha256(content).hexdigest()
        sources[subject] = read_file(file, content)
    rows = make_rows(config["benchmark"], sources)
    found = {s: len(q) for s, q in sources.items()}
    return freeze(rows, {**config, "source_sha256": hashes, "questions_found": found}, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="+", type=Path)
    for path in parser.parse_args().configs:
        manifest = build(yaml.safe_load(path.read_text()))
        total = sum(manifest["config"]["questions_found"].values())
        print(f"{manifest['path']}: kept {manifest['n_problems']} of {total} questions")


if __name__ == "__main__":
    main()
