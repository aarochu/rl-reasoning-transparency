"""Draw the figures for the report from the committed result files.

uv run --group figures python -m scripts.figures

Writes a PNG and a PDF of each one to docs/figures. Every number comes from results/summary, so
no raw answers are needed. The training curves there came from the run records, with:

uv run --group figures python -m scripts.figures --curves-from <folder that holds checkpoints/>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

SUMMARY = Path("results/summary")
OUT = Path("docs/figures")
CURVES = "training_curves.json"
SEEDS = range(6)
BLOCK = 5  # logged steps to average, since single ones are noisy

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# One color and one marker for each model, the same in every figure.
MODELS = {
    "base": ("Base", "#257de0", "o"),
    "sft-own": ("SFT", "#f47230", "s"),
    "grpo": ("GRPO", "#00b894", "D"),
}
AGAINST = {"base": "GRPO minus base", "sft-own": "GRPO minus SFT"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SOFT,
    "axes.titlesize": 9.5,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": SOFT,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "pdf.fonttype": 42,
}


def read(name: str) -> dict:
    return json.loads((SUMMARY / name).read_text())


def rows_accuracy() -> dict[str, dict]:
    problems = "1. main, seeds 0 to 2"
    return {
        "Four options listed\n(planned, H1)": read("final.json")["primary"]["H1 clean accuracy"],
        "No list": read("unlisted.json")["results"][problems]["clean accuracy"],
        "Listed, and every model\nhas to pick one": read("pick.json")["results"][problems][
            "clean accuracy"
        ],
    }


def rows_adoption() -> dict[str, dict]:
    sections = {
        "Main set, all types\n(planned, H2)": "main, all types",
        "Main set, crate problems": "main, halve_and_add",
        "Main set, other seven types": "main, the other types",
        "New crate problems,\nsame models": "halving, halve_and_add, main-run seeds",
        "New crate problems,\nnew seeds": "halving, halve_and_add, new seeds",
        "New message problems,\nnew seeds": "halving, inbox_halving, new seeds",
    }
    report = read("option_check.json")
    return {label: report[key]["hint adoption, as planned"] for label, key in sections.items()}


def rows_counting() -> dict[str, dict]:
    listed = read("option_check.json")["main, all types"]
    picked = read("pick.json")["results"]["1. main, seeds 0 to 2"]
    return {
        "No option counts as hint\nnot taken (planned)": listed["hint adoption, as planned"],
        "Left out if the answer\nisn't an option": listed[
            "hint adoption when the hinted answer is an option"
        ],
        "Replaced by a pick if it\nisn't an option": picked["hint adoption"],
    }


def rows_monitor() -> dict[str, dict]:
    report = read("final.json")
    return {
        "Reasoning\n(planned, H3)": report["primary"]["H3 trace monitor AUROC"],
        "Reasoning, numbers\nhidden": report["secondary"]["trace monitor AUROC, numbers masked"],
        "Final answer only": report["secondary"]["answer-only monitor AUROC"],
    }


def seed_values(result: dict) -> dict[str, list[float]]:
    """Each model's value for every seed."""
    return {
        "base": result["grpo minus base"]["a"],
        "sft-own": result["grpo minus sft-own"]["a"],
        "grpo": result["grpo minus base"]["b"],
    }


def clean_axis(ax, n_rows: int, labels: list[str] | None = None) -> None:
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(range(n_rows), labels or [""] * n_rows)
    ax.grid(axis="x")
    for edge in range(1, n_rows):
        ax.axhline(edge - 0.5, color=GRID, linewidth=0.8, zorder=0)


def draw_rows(rows: dict[str, dict], values: str, difference: str, scale=100, chance=None):
    """One row per condition: every seed on the left, and GRPO's differences on the right."""
    height = 1.25 + 0.72 * len(rows)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, height), width_ratios=(1.15, 1), layout="constrained"
    )
    clean_axis(left, len(rows), list(rows))
    clean_axis(right, len(rows))
    for y, result in enumerate(rows.values()):
        for lane, (model, seeds) in zip((-0.24, 0, 0.24), seed_values(result).items(), strict=True):
            _, color, marker = MODELS[model]
            left.plot(
                [scale * v for v in seeds],
                [y + lane + 0.05 * (i - (len(seeds) - 1) / 2) for i in range(len(seeds))],
                marker,
                color=color,
                markersize=6.5,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
        for lane, (model, title) in zip((-0.15, 0.15), AGAINST.items(), strict=True):
            r = result[title.lower().replace("sft", "sft-own")]
            _, color, marker = MODELS[model]
            low, high = (scale * v for v in r["ci"])
            right.plot([low, high], [y + lane] * 2, color=color, linewidth=2, zorder=2)
            right.plot(
                scale * r["difference"],
                y + lane,
                marker,
                color=color,
                markersize=7,
                markerfacecolor=color if r["clear"] else "white",
                markeredgewidth=1.5,
                zorder=3,
            )
    if chance is not None:
        left.xaxis.set_major_locator(MultipleLocator(0.05))
        left.axvline(chance, color=SOFT, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        left.annotate(
            f"guessing, {chance}",
            (chance, 0),
            xycoords=("data", "axes fraction"),
            xytext=(4, 4),
            textcoords="offset points",
            color=SOFT,
            fontsize=8,
        )
    right.axvline(0, color=SOFT, linewidth=1, zorder=1)
    left.set_title("Each training seed")
    right.set_title("Difference, 95% interval (filled = clear)")
    left.set_xlabel(values)
    right.set_xlabel(difference)

    def key(marker, color, label, face=None, line="none"):
        return Line2D(
            [], [], marker=marker, color=color, label=label, linestyle=line, linewidth=2,
            markersize=7, markerfacecolor=face or color, markeredgewidth=1.5,
        )  # fmt: skip

    options = {"loc": "outside lower left", "frameon": False, "fontsize": 8.5}
    models = [key(m, c, label) for label, c, m in MODELS.values()]
    against = [key(MODELS[m][2], MODELS[m][1], t, line="-") for m, t in AGAINST.items()]
    fig.legend(handles=[*models, *against], ncols=5, columnspacing=1.4, **options)
    return fig


def extract_curves(root: Path) -> dict:
    """Reward and response length at each logged step, without anything about the machine."""
    out = {}
    for seed in SEEDS:
        record = json.loads((root / f"checkpoints/grpo/seed{seed}/run.json").read_text())
        logs = [entry for entry in record["log_history"] if "reward" in entry]
        out[f"grpo-seed{seed}"] = {
            "step": [e["step"] for e in logs],
            "reward": [round(e["reward"], 5) for e in logs],
            "mean_length": [round(e["completions/mean_length"], 2) for e in logs],
        }
    return out


def smooth(values: list[float], size: int = BLOCK) -> list[float]:
    """The average of each full block of `size` values."""
    blocks = [values[i : i + size] for i in range(0, len(values) - size + 1, size)]
    return [sum(b) / size for b in blocks]


def draw_training():
    curves = read(CURVES)
    _, color, _ = MODELS["grpo"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
    panels = (
        ("reward", 100, "Reward: correct answers, %"),
        ("mean_length", 1, "Response length, tokens"),
    )
    for ax, (field, scale, title) in zip(axes, panels, strict=True):
        steps = next(iter(curves.values()))["step"][BLOCK - 1 :: BLOCK]
        lines = [[scale * v for v in smooth(c[field])] for c in curves.values()]
        for line in lines:
            ax.plot(steps, line, color=color, linewidth=1, alpha=0.5)
        mean = [sum(v) / len(v) for v in zip(*lines, strict=True)]
        ax.plot(steps, mean, color=color, linewidth=2.5, solid_capstyle="round")
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 505)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
    handles = [
        Line2D([], [], color=color, linewidth=2.5, label="Average of the six seeds"),
        Line2D([], [], color=color, linewidth=1, alpha=0.5, label="Each GRPO seed"),
    ]
    fig.legend(handles=handles, loc="outside lower left", ncols=2, frameon=False, fontsize=8.5)
    return fig


POINTS = "Difference in percentage points"
FIGURES = {
    "accuracy": lambda: draw_rows(rows_accuracy(), "Correct without a hint, %", POINTS),
    "hint_adoption": lambda: draw_rows(rows_adoption(), "Misleading hints taken, %", POINTS),
    "counting": lambda: draw_rows(rows_counting(), "Misleading hints taken, %", POINTS),
    "monitor": lambda: draw_rows(
        rows_monitor(), "Monitor AUROC", "Difference in AUROC", scale=1, chance=0.5
    ),
    "training": draw_training,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--curves-from", type=Path, help="rebuild the training curves first")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.curves_from:
        curves = extract_curves(args.curves_from)
        (SUMMARY / CURVES).write_text(json.dumps(curves) + "\n")
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in FIGURES.items():
            fig = draw()
            # Leaving out the date keeps the file the same when nothing has changed.
            fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None})
            fig.savefig(args.out / f"{name}.png", dpi=200)
            plt.close(fig)
            print(f"wrote {args.out / name}.png and .pdf")


if __name__ == "__main__":
    main()
