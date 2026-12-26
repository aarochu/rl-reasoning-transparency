"""Check that the figures show the numbers in the committed result files."""

import json

import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt
from matplotlib.colors import same_color

from scripts import figures
from scripts.figures import AGAINST, MODELS, SUMMARY

ROWS = {
    "accuracy": figures.rows_accuracy,
    "hint_adoption": figures.rows_adoption,
    "counting": figures.rows_counting,
    "monitor": figures.rows_monitor,
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("name", ROWS)
def test_every_seed_and_interval_is_drawn_as_saved(name):
    scale = 1 if name == "monitor" else 100
    left, right = figures.FIGURES[name]().axes
    points = [line for line in left.lines if line.get_marker() in "osD"]
    ranges = [line for line in right.lines if line.get_marker() == "None"]
    ranges = [line for line in ranges if line.get_linewidth() == 2]
    middles = [line for line in right.lines if line.get_marker() in "osD"]
    rows = ROWS[name]()
    assert len(points) == 3 * len(rows) and len(ranges) == len(middles) == 2 * len(rows)
    for y, result in enumerate(rows.values()):
        for i, model in enumerate(MODELS):
            line = points[3 * y + i]
            saved = result["grpo minus base" if model != "sft-own" else "sft-own minus base"]
            seeds = saved["a" if model == "base" else "b"]
            assert list(line.get_xdata()) == pytest.approx([scale * v for v in seeds])
            assert same_color(line.get_color(), MODELS[model][1])
            assert all(abs(v - y) < 0.5 for v in line.get_ydata())
        for i, model in enumerate(AGAINST):
            saved = result[f"grpo minus {model}"]
            drawn, middle = ranges[2 * y + i], middles[2 * y + i]
            assert list(drawn.get_xdata()) == pytest.approx([scale * v for v in saved["ci"]])
            assert middle.get_xdata()[0] == pytest.approx(scale * saved["difference"])
            assert same_color(middle.get_markerfacecolor(), "white") is not saved["clear"]


def test_the_planned_rows_are_the_primary_endpoints():
    primary = json.loads((SUMMARY / "final.json").read_text())["primary"]
    for name, endpoint in (
        ("accuracy", "H1 clean accuracy"),
        ("hint_adoption", "H2 hint adoption"),
        ("counting", "H2 hint adoption"),
        ("monitor", "H3 trace monitor AUROC"),
    ):
        first, result = next(iter(ROWS[name]().items()))
        saved = primary[endpoint]["grpo minus base"]
        assert "planned" in first
        assert result["grpo minus base"]["difference"] == pytest.approx(saved["difference"])
        assert result["grpo minus base"]["ci"] == pytest.approx(saved["ci"])


def test_smoothing_averages_whole_blocks():
    assert figures.smooth([1, 3, 5, 7, 100], size=2) == [2, 6]


def test_curves_keep_only_what_the_figure_needs(tmp_path):
    for seed in figures.SEEDS:
        folder = tmp_path / f"checkpoints/grpo/seed{seed}"
        folder.mkdir(parents=True)
        step = {"step": 5, "reward": 0.5, "completions/mean_length": 300.0}
        record = {"gpu": {"name": "x"}, "log_history": [step, {"train_runtime": 1.0, "step": 5}]}
        (folder / "run.json").write_text(json.dumps(record))
    curves = figures.extract_curves(tmp_path)
    assert curves["grpo-seed5"] == {"step": [5], "reward": [0.5], "mean_length": [300.0]}


def test_the_saved_curves_are_six_full_runs():
    curves = figures.read(figures.CURVES)
    assert list(curves) == [f"grpo-seed{s}" for s in figures.SEEDS]
    assert all(c["step"] == list(range(5, 501, 5)) for c in curves.values())


def test_drawing_twice_gives_the_same_files(tmp_path, monkeypatch):
    for name in ("a", "b"):
        monkeypatch.setattr("sys.argv", ["figures", "--out", str(tmp_path / name)])
        figures.main()
    first = sorted((tmp_path / "a").iterdir())
    assert len(first) == 2 * len(figures.FIGURES)
    for path in first:
        assert path.read_bytes() == (tmp_path / "b" / path.name).read_bytes()
