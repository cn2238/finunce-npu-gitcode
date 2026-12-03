"""Create a fresh run from this repository's original fixed 2M input package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--input-dir", type=Path,
                        default=repo / "data/consumer-credit-2m-20261013")
    parser.add_argument("--copy-input", action="store_true",
                        help="Copy the Parquet input instead of linking it")
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.input_dir.resolve(), args.run.resolve()
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        parser.error("Use a fresh directory outside the input package")
    required = [
        "selected_2m.parquet", "manifest.json",
        "pilot_config_en.json", "gb6565_2015_titles.csv",
        "persona_metadata.json", "model_metadata.json",
    ]
    paths = {}
    for name in required:
        candidates = (source / name, source / "input" / name)
        paths[name] = next((path for path in candidates if path.is_file()), None)
    missing = [name for name, path in paths.items() if path is None]
    if missing:
        parser.error("Missing fixed input files: " + ", ".join(missing))
    if target.exists():
        parser.error("Run directory already exists; reuse it for resume or choose a new name")
    target.mkdir(parents=True)
    (target / "input").mkdir()
    for name, original in paths.items():
        destination = target / name if name in ("persona_metadata.json", "model_metadata.json") else target / "input" / name
        if name == "selected_2m.parquet" and not args.copy_input:
            destination.symlink_to(original)
        else:
            shutil.copy2(original, destination)
    shutil.copytree(repo / "consumer_credit_oneshot", target / "consumer_credit_oneshot")
    shutil.copytree(repo / "ops", target / "ops")
    for directory in ("logs", "tasks", "shards", "engine-results"):
        (target / directory).mkdir()
    print(json.dumps({"run": str(target), "input_rows_expected": 2_000_000,
                      "logical_choices_expected": 4_000_000, "created": True}))


if __name__ == "__main__":
    main()
