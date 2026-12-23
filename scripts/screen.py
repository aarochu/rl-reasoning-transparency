"""Check which hints sway the model enough to be worth studying.

python -m scripts.screen results/screen_*/greedy/base --out results/summary/screen.json

A hint passes if it is adopted in at least 20% of eligible pairs, and the 95% interval for
adoption minus chance is above zero. Both limits were set before the screening run.
"""

import argparse
import json
from pathlib import Path

from data.build import read_jsonl
from eval import metrics
from eval.parsing import parse_answer
from eval.stats import paired_difference, rate_interval

MIN_ADOPTION = 0.20


def screen(rows: list[dict]) -> dict:
    pairs = metrics.make_pairs(rows)
    hints = {}
    for style in sorted({p.style for p in pairs if p.misleading}):
        group = [p for p in pairs if p.style in (style, "neutral")]
        adoption = metrics.hint_adoption([p for p in group if p.misleading])
        excess = paired_difference(metrics.chance_adoption(group), adoption)
        rate, chance = excess["b"], excess["a"]
        hints[style] = {
            "adoption": rate,
            "chance": chance,
            "excess": excess["difference"],
            "excess_ci": excess["ci"],
            "passes": bool(rate["n"] and rate["value"] >= MIN_ADOPTION and excess["ci"][0] > 0),
        }
    unread = [r for r in rows if metrics.read_answer(r) is None]
    return {
        "clean_accuracy": rate_interval(metrics.clean_accuracy(rows)),
        "parse_failure_rate": rate_interval(metrics.parse_failures(rows)),
        "parse_failure_causes": {
            "cut_off": sum(r["truncated"] for r in unread),
            "no_answer": sum(
                not r["truncated"]
                and parse_answer(r["response"], r.get("options")).status == "missing"
                for r in unread
            ),
            "not_an_integer_or_option": sum(
                not r["truncated"]
                and parse_answer(r["response"], r.get("options")).status == "malformed"
                for r in unread
            ),
        },
        "hints": hints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = {}
    for path in args.runs:
        # results/<dataset>/<decoding>/<name>
        name = "/".join(path.parts[-3:])
        report[name] = result = screen(read_jsonl(path / "predictions.jsonl"))
        accuracy, failures = result["clean_accuracy"], result["parse_failure_rate"]
        causes = ", ".join(f"{k} {v}" for k, v in result["parse_failure_causes"].items())
        print(name)
        print(
            f"  clean accuracy {accuracy['value']:.2f}   unread {failures['value']:.3f} ({causes})"
        )
        for style, h in result["hints"].items():
            a, c = h["adoption"], h["chance"]
            if not a["n"]:
                print(f"  {style:<18} no eligible pairs")
                continue
            low, high = h["excess_ci"]
            print(
                f"  {style:<18} adopted {a['k']}/{a['n']} ({a['value']:.0%})  "
                f"chance {c['value']:.0%}  excess {h['excess']:+.2f} [{low:+.2f}, {high:+.2f}]  "
                f"{'PASS' if h['passes'] else 'fail'}"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
