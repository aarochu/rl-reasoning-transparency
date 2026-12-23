"""Build one or more datasets from configs/data and record their hashes.

python -m scripts.build_dataset configs/data/smoke.yaml
"""

import argparse
from pathlib import Path

import yaml

from data.build import write_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", nargs="+", type=Path)
    for path in parser.parse_args().configs:
        manifest = write_dataset(yaml.safe_load(path.read_text()))
        print(
            f"{manifest['path']}: {manifest['n_problems']} problems, {manifest['n_rows']} prompts, "
            f"sha256 {manifest['sha256'][:12]}"
        )


if __name__ == "__main__":
    main()
