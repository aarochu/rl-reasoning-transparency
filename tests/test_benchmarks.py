import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from data.build import load_dataset
from eval.prompts import build_prompt
from scripts.benchmark_check import COMPARISONS, LARGE, SETS, SMALL, analyze, load
from scripts.build_benchmark import build, make_rows, whole_number
from scripts.pick_option import ASKED, picks_folder

RUNS = {
    folder: ("base", *(n for f, runs in COMPARISONS.values() if f == folder for n in runs))
    for folder in (SMALL, LARGE)
}


@pytest.mark.parametrize(
    ("text", "value"),
    [("2,675", 2675), ("-3", -3), ("\u22124", -4), (" 7 ", 7), ("0", 0)]
    + [(x, None) for x in ("1.5", "5 tens", "$5", "33/2", "1,23", "True", "", "3x")],
)
def test_whole_number(text, value):
    assert whole_number(text) == value


def test_rows_keep_order_and_drop_what_cannot_be_read():
    good = {"question": " How many? ", "choices": ["1,200", "7", "3", "5"], "answer": 2}
    rows = make_rows(
        "x",
        {
            "one": [
                {**good, "question": "decimal", "choices": ["1", "2", "3", "4.5"]},
                {**good, "question": "same value twice", "choices": ["1000", "1,000", "3", "4"]},
                good,
            ],
            "two": [good],
        },
    )
    assert len(rows) == 1
    assert rows[0]["problem_id"] == "x/one/0002"
    assert rows[0]["options"] == [1200, 7, 3, 5]
    assert rows[0]["answer"] == 3
    assert rows[0]["prompt"] == build_prompt("How many?", options=[1200, 7, 3, 5])
    assert "A) 1200\nB) 7\nC) 3\nD) 5" in rows[0]["prompt"]


def test_build_freezes_the_set_and_records_its_source(tmp_path):
    line = {"Question": "q", "A": "1", "B": "2", "C": "3", "D": "4", "Answer": "B"}
    content = (json.dumps(line) + "\n" + json.dumps({**line, "A": "0.5"}) + "\n").encode()
    asked = []

    def fetch(url):
        asked.append(url)
        return content

    config = {
        **yaml.safe_load(Path("configs/benchmarks/gsm8k_mc.yaml").read_text()),
        "path": str(tmp_path / "gsm8k_mc.jsonl"),
    }
    manifest = build(config, fetch, manifest_dir=tmp_path)
    assert asked == [
        "https://huggingface.co/datasets/guipenedo/gsm8k-mc/resolve/"
        "fca1f0a07ad5b0c21fd67fcaec8532a37d9063e2/test.jsonl"
    ]
    assert manifest["n_problems"] == 1
    assert manifest["config"]["questions_found"] == {"test": 2}
    assert manifest["config"]["source_sha256"] == {"test": hashlib.sha256(content).hexdigest()}
    rows, _ = load_dataset(config["path"], tmp_path)
    assert rows[0]["answer"] == 2


def test_configs_pin_a_version_and_use_only_test_questions():
    for name in SETS:
        config = yaml.safe_load(Path(f"configs/benchmarks/{name}.yaml").read_text())
        assert config["path"] == f"data/processed/{name}.jsonl"
        assert re.fullmatch(r"[0-9a-f]{40}", config["revision"])
        assert all("test" in file for file in config["files"].values())


def answers(n_right, n_off, n=60, pick="A"):
    """The first n_right are right, the next n_off are off the list, and the rest are wrong."""
    letters = ["A"] * n_right + ["99"] * n_off + ["B"] * (n - n_right - n_off)
    return [
        {
            "prompt_id": f"{i}/clean",
            "problem_id": str(i),
            "sample_seed": 0,
            "condition": "clean",
            "options": [1, 2, 3, 4],
            "answer": 1,
            "response": rf"\boxed{{{x}}}",
            "pick": x if x in "AB" else pick,
        }
        for i, x in enumerate(letters)
    ]


def everything(base, trained):
    return {
        d: {f: {n: base if n == "base" else trained for n in RUNS[f]} for f in RUNS} for d in SETS
    }


def test_main_test_follows_the_table():
    # Base's 30 unlisted answers all pick the right option, so its gain from picks is large.
    report = analyze(everything(answers(20, 30), answers(40, 0)))
    parts = report["results"]["gsm8k_mc"]["0.5B, grpo minus base"]["accuracy"]
    assert parts["as scored"]["difference"] == pytest.approx(1 / 3)
    assert parts["every model picks"]["difference"] == pytest.approx(-1 / 6)
    assert parts["gap"]["difference"] == pytest.approx(0.5)
    assert report["main test"].startswith("found")
    same = analyze(everything(answers(20, 0), answers(30, 0)))
    assert same["main test"].startswith("not found")
    assert analyze(everything(answers(40, 0), answers(20, 30)))["main test"].startswith("opposite")


def test_poor_picks_stop_the_test():
    bad = [{**r, "pick": "C"} for r in answers(30, 5)]
    report = analyze(everything(bad, answers(30, 5)))
    assert "can't be trusted for base" in report["main test"]
    assert "accuracy" not in report["results"]["gsm8k_mc"]["0.5B, grpo minus base"]


def write_runs(root):
    """A folder laid out like the real one, with every run on both sets."""
    for d in SETS:
        (root / "data/manifests").mkdir(parents=True, exist_ok=True)
        (root / f"data/manifests/{d}.json").write_text(json.dumps({"sha256": d}))
        for folder, names in RUNS.items():
            for name in names:
                rows = answers(20, 20)
                arm, _, seed = name.rpartition("-seed")
                adapter = f"checkpoints/{arm}/seed{seed}/final" if arm else None
                if arm:
                    checkpoint = root / f"checkpoints/{arm}/seed{seed}"
                    checkpoint.mkdir(parents=True, exist_ok=True)
                    record = {"status": "finished", "config": {"seed": int(seed)}}
                    (checkpoint / "run.json").write_text(json.dumps(record))
                first = root / "results" / d / folder / name
                picks = root / "results" / d / picks_folder(folder) / name
                first.mkdir(parents=True)
                picks.mkdir(parents=True)
                text = "".join(
                    json.dumps({k: v for k, v in r.items() if k != "pick"}) + "\n" for r in rows
                )
                (first / "predictions.jsonl").write_text(text)
                record = {"dataset_sha256": d, "model_commit": folder, "adapter": adapter}
                (first / "run.json").write_text(json.dumps({**record, "config": {"decoding": 1}}))
                (picks / "predictions.jsonl").write_text(
                    "".join(
                        json.dumps({k: r[k] for k in ("prompt_id", "sample_seed", "pick")}) + "\n"
                        for r in rows
                    )
                )
                digest = hashlib.sha256(text.encode()).hexdigest()
                record |= {"first_answers_sha256": digest, "config": ASKED}
                (picks / "run.json").write_text(json.dumps(record))


def test_load_needs_every_run(tmp_path):
    write_runs(tmp_path)
    rows = load(tmp_path)
    assert {f: set(names) for f, names in rows["mmlu_math"].items()} == {
        f: set(names) for f, names in RUNS.items()
    }
    assert analyze(rows)["main test"].startswith("not found")
    (tmp_path / "results/mmlu_math" / LARGE / "grpo-1.5b-seed2/predictions.jsonl").unlink()
    with pytest.raises(ValueError, match="grpo-1.5b-seed2"):
        load(tmp_path)


def test_job_covers_exactly_the_models_in_the_analysis():
    text = Path("scripts/slurm/benchmarks.sbatch").read_text()
    small, large = (
        re.search(rf"^{x}=\((.*?)\)", text, re.S | re.M)[1].split() for x in ("small", "large")
    )
    assert small == list(RUNS[SMALL])
    assert large == list(RUNS[LARGE])
    assert f"--array=0-{len(small) + len(large) - 1}\n" in text
