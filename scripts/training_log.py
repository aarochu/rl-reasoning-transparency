"""Show how a GRPO run went, and whether the reward rose enough.

python -m scripts.training_log checkpoints/grpo-overfit/seed0
"""

import argparse
import json
from pathlib import Path

COLUMNS = {
    "reward": "reward",
    "parse_rate": "read",
    "completions/mean_length": "tokens",
    "completions/clipped_ratio": "cut off",
}
MIN_GAIN = 0.15
MIN_PARSE_RATE = 0.9


def blocks(history: list[dict], size: int = 10) -> list[dict]:
    """Average the logged steps in groups of `size`, since single steps are noisy."""
    logs = [entry for entry in history if "reward" in entry]
    groups = [logs[i : i + size] for i in range(0, len(logs), size)]
    return [
        {"step": g[-1]["step"], **{k: sum(e.get(k, 0) for e in g) / len(g) for k in COLUMNS}}
        for g in groups
    ]


def learned(table: list[dict]) -> bool:
    if len(table) < 2:
        return False
    gain = table[-1]["reward"] - table[0]["reward"]
    return gain >= MIN_GAIN and table[-1]["parse_rate"] >= MIN_PARSE_RATE


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    record = json.loads((parser.parse_args().run / "run.json").read_text())
    table = blocks(record["log_history"])
    print(f"{record['status']} after {record['steps']} steps, {record['runtime_seconds']:.0f} s")
    print(f"peak memory {record['peak_memory_gb']} GB, stopped early: {record['stopped_early']}")
    print("up to step" + "".join(f"{name:>10}" for name in COLUMNS.values()))
    for row in table:
        print(f"{row['step']:>10}" + "".join(f"{row[k]:>10.2f}" for k in COLUMNS))
    finished = record["status"] == "finished" and not record["stopped_early"]
    print("verdict:", "PASS" if finished and learned(table) else "fail")


if __name__ == "__main__":
    main()
