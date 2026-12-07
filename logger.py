import argparse
import json
from pathlib import Path

from config import DATASETS


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Markdown main table from completed runs.")
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = ["| Dataset | Accuracy (%) |", "|---|---:|"]
    missing = []
    for dataset in DATASETS:
        path = args.output_root / f"{dataset}.json"
        if not path.exists():
            missing.append(dataset)
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        mean = 100.0 * result["accuracy_mean"]
        std = 100.0 * result["accuracy_std"]
        rows.append(f"| {dataset} | {mean:.2f} ± {std:.2f} |")

    table = "\n".join(rows) + "\n"
    output_path = args.output_root / "main_table.md"
    output_path.write_text(table, encoding="utf-8")
    print(table, end="")
    if missing:
        print(f"Missing results: {', '.join(missing)}")


if __name__ == "__main__":
    main()

