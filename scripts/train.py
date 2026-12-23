"""Train one GRPO or SFT run.

python -m scripts.train configs/train/grpo.yaml --seed 0
"""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    config["seed"] = args.seed
    config["output_dir"] = f"checkpoints/{config['name']}/seed{args.seed}"
    if Path(config["output_dir"]).exists():
        parser.error(f"{config['output_dir']} already exists")

    if config["method"] == "grpo":
        from training.grpo import run
    elif config["method"] == "sft":
        from training.sft import run
    else:
        parser.error(f"unknown method: {config['method']}")
    run(config)


if __name__ == "__main__":
    main()
