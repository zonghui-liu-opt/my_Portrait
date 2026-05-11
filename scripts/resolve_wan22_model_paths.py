#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DIT_PATTERNS = ("diffusion_pytorch_model*.safetensors",)
TEXT_ENCODER_NAMES = (
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_t5_umt5-xxl-enc-bf16.safetensors",
)
VAE_NAMES = ("Wan2.2_VAE.pth", "Wan2.2_VAE.safetensors")


def resolve_model_paths(checkpoint_dir: Path) -> list[Any]:
    root = checkpoint_dir.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Checkpoint path is not a directory: {root}")

    dit_files = _find_matches(root, DIT_PATTERNS)
    if not dit_files:
        raise FileNotFoundError(f"Missing diffusion_pytorch_model*.safetensors under {root}")

    text_encoder = _find_first_named_file(root, TEXT_ENCODER_NAMES, "models_t5_umt5-xxl-enc-bf16")
    vae = _find_first_named_file(root, VAE_NAMES, "Wan2.2_VAE")

    dit_entry: str | list[str] = str(dit_files[0]) if len(dit_files) == 1 else [str(path) for path in dit_files]
    return [dit_entry, str(text_encoder), str(vae)]


def _find_matches(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(path for path in root.glob(pattern) if path.is_file())
    if not matches:
        for pattern in patterns:
            matches.extend(path for path in root.rglob(pattern) if path.is_file())
    return sorted({path.resolve() for path in matches})


def _find_first_named_file(root: Path, names: tuple[str, ...], label: str) -> Path:
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct.resolve()
    for name in names:
        matches = sorted(path.resolve() for path in root.rglob(name) if path.is_file())
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Missing {label} file under {root}; checked: {', '.join(names)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resolve local Wan2.2-TI2V-5B files for DiffSynth --model_paths.")
    parser.add_argument("checkpoint_dir", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(resolve_model_paths(args.checkpoint_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
