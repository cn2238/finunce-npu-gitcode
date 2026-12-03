"""Download the required rlcd-2 MLX model files, or reuse a complete local copy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_REPO = "ya9919/sharp-421m-mlx"
REQUIRED_FILES = (
    "model.safetensors", "mlx_config.json", "rl_agent_config.json",
    "encoder/config.json", "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json",
)
DOWNLOAD_FILES = REQUIRED_FILES + ("LICENSE", "NOTICE")


def validate_model(directory: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError("Missing model files: " + ", ".join(missing))
    config = json.loads((directory / "rl_agent_config.json").read_text(encoding="utf-8"))
    runtime = json.loads((directory / "mlx_config.json").read_text(encoding="utf-8"))
    if runtime.get("format") != "laya-mlx" or runtime.get("dtype") != "float16":
        raise ValueError("Use the FP16 laya-mlx deployment format")
    if config.get("temperature_by_options", {}).get("choice:2") != 1.1027063131332397:
        raise ValueError("Use the experiment's rlcd-2 / six-round checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "models/rlcd-2-mlx")
    parser.add_argument("--revision", default="main", help="HF named branch or tag")
    parser.add_argument("--local-only", action="store_true",
                        help="Use files already present without contacting Hugging Face")
    parser.add_argument("--refresh", action="store_true",
                        help="Download again even when a complete local copy is present")
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    present = all((directory / name).is_file() for name in REQUIRED_FILES)
    if args.local_only:
        validate_model(directory)
    elif not present or args.refresh:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=MODEL_REPO, revision=args.revision,
                          local_dir=directory, allow_patterns=list(DOWNLOAD_FILES),
                          max_workers=4)
        validate_model(directory)
    else:
        validate_model(directory)
    print(json.dumps({"model_dir": str(directory), "repository": MODEL_REPO,
                      "checkpoint": "rlcd-2", "required_files": len(REQUIRED_FILES),
                      "ready": True}))


if __name__ == "__main__":
    main()
