#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.portrait_data import latent_geometry
from scripts.prepare_data import ffprobe_video


def load_metadata_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if path.suffix == ".json":
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError("JSON metadata must contain a list.")
        return rows
    if path.suffix == ".csv":
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported metadata format: {path.suffix}")


def validate_probe_against_row(row: dict[str, Any], probe: dict[str, Any]) -> list[str]:
    messages: list[str] = []
    expected_width = int(row["width"])
    expected_height = int(row["height"])
    expected_frames = int(row["num_frames"])
    expected_fps = float(row["fps"])
    if int(probe["width"]) != expected_width:
        messages.append(f"width expected {expected_width} got {probe['width']}")
    if int(probe["height"]) != expected_height:
        messages.append(f"height expected {expected_height} got {probe['height']}")
    if probe.get("frames") is not None and int(probe["frames"]) != expected_frames:
        messages.append(f"frames expected {expected_frames} got {probe['frames']}")
    if abs(float(probe["fps"]) - expected_fps) > 0.01:
        messages.append(f"fps expected {expected_fps:g} got {float(probe['fps']):.3f}")
    try:
        latent_geometry(expected_width, expected_height, expected_frames)
    except ValueError as exc:
        messages.append(str(exc))
    return messages


def verify_rows(rows: list[dict[str, Any]], base_dir: Path, preview_dir: Path, sample_count: int) -> dict[str, Any]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    resolution_counts: dict[str, int] = {}

    for index, row in enumerate(rows):
        resolution = str(row.get("resolution") or f"{row.get('width')}x{row.get('height')}")
        resolution_counts[resolution] = resolution_counts.get(resolution, 0) + 1
        video_path = (base_dir / row["video"]).resolve()
        image_path = (base_dir / row["image"]).resolve() if row.get("image") else None

        try:
            probe = ffprobe_video(video_path)
            messages = validate_probe_against_row(row, probe)
            if image_path is not None:
                messages.extend(validate_image(image_path, int(row["width"]), int(row["height"])))
            if messages:
                failures.append({"row": index, "video": str(video_path), "messages": messages})
            elif len(samples) < sample_count:
                preview_path = preview_dir / f"{Path(row['video']).stem}_preview.jpg"
                create_preview(video_path, preview_path, int(row["num_frames"]))
                samples.append({"row": index, "video": str(video_path), "preview": str(preview_path), "probe": probe})
        except Exception as exc:
            failures.append({"row": index, "video": str(video_path), "messages": [repr(exc)]})

    return {
        "total": len(rows),
        "resolution_counts": resolution_counts,
        "failures": failures,
        "preview_samples": samples,
    }


def validate_image(path: Path, width: int, height: int) -> list[str]:
    if not path.exists():
        return [f"image missing: {path}"]
    image = Image.open(path)
    if image.size != (width, height):
        return [f"image size expected {width}x{height} got {image.size[0]}x{image.size[1]}"]
    return []


def create_preview(video: Path, output: Path, num_frames: int) -> None:
    middle = max(0, num_frames // 2)
    last = max(0, num_frames - 1)
    vf = f"select='eq(n,0)+eq(n,{middle})+eq(n,{last})',scale=256:-1,tile=3x1"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-y",
            str(output),
        ],
        check=True,
    )


def run_model_checks(args: argparse.Namespace, rows: list[dict[str, Any]], base_dir: Path) -> dict[str, Any]:
    if not args.run_model_checks:
        return {"status": "skipped", "reason": "pass --run-model-checks on a CUDA machine with model files"}
    if not rows:
        return {"status": "skipped", "reason": "metadata is empty"}

    sys.path.insert(0, str(Path(args.diffsynth_root).resolve()))
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from diffsynth.utils.data import VideoData, save_video

    if args.device == "cuda" and not torch.cuda.is_available():
        return _model_check_unavailable("CUDA is not available", args.require_model_checks)

    model_root = Path(args.model_path).expanduser().resolve()
    vae_path = find_model_file(model_root, ["Wan2.2_VAE.pth", "Wan2.2_VAE.safetensors"])
    if vae_path is None:
        return _model_check_unavailable(f"Wan2.2 VAE not found under {model_root}", args.require_model_checks)

    row = rows[0]
    video_path = (base_dir / row["video"]).resolve()
    model_frames = _normalize_model_check_frames(args.model_check_frames)
    video = VideoData(str(video_path), height=int(row["height"]), width=int(row["width"]))
    frames = [video[i] for i in range(min(model_frames, len(video)))]

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[ModelConfig(path=str(vae_path))],
        tokenizer_config=None,
    )
    with torch.no_grad():
        tensor = pipe.preprocess_video(frames)
        latents = pipe.vae.encode(tensor, device=pipe.device, tiled=args.tiled)
        decoded = pipe.vae.decode(latents, device=pipe.device, tiled=args.tiled)
        decoded_video = pipe.vae_output_to_video(decoded)

    output_dir = Path(args.preview_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vae_output = output_dir / "vae_roundtrip.mp4"
    save_video(decoded_video, str(vae_output), fps=int(row["fps"]), quality=5)

    result: dict[str, Any] = {
        "status": "ok",
        "vae_path": str(vae_path),
        "vae_latent_shape": list(latents.shape),
        "vae_roundtrip": str(vae_output),
    }

    text_path = find_model_file(model_root, ["models_t5_umt5-xxl-enc-bf16.pth", "models_t5_umt5-xxl-enc-bf16.safetensors"])
    if text_path is None:
        result["t5_status"] = "skipped: text encoder file not found"
    elif args.tokenizer_path is None and not args.allow_tokenizer_download:
        result["t5_status"] = "skipped: pass --tokenizer-path or --allow-tokenizer-download"
    else:
        from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder

        tokenizer_config = (
            ModelConfig(path=str(Path(args.tokenizer_path).expanduser().resolve()))
            if args.tokenizer_path is not None
            else ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
        )
        text_pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=args.device,
            model_configs=[ModelConfig(path=str(text_path))],
            tokenizer_config=tokenizer_config,
        )
        embedder = WanVideoUnit_PromptEmbedder()
        with torch.no_grad():
            embedding = embedder.encode_prompt(text_pipe, row["prompt"])
        result["t5_status"] = "ok"
        result["t5_embedding_shape"] = list(embedding.shape)

    return result


def find_model_file(model_root: Path, names: list[str]) -> Path | None:
    for name in names:
        direct = model_root / name
        if direct.exists():
            return direct
        matches = sorted(model_root.rglob(name))
        if matches:
            return matches[0]
    return None


def _normalize_model_check_frames(value: int) -> int:
    frames = max(5, value)
    while (frames - 1) % 4 != 0:
        frames -= 1
    return frames


def _model_check_unavailable(reason: str, require: bool) -> dict[str, Any]:
    if require:
        raise RuntimeError(reason)
    return {"status": "skipped", "reason": reason}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify prepared DiffSynth portrait SFT data.")
    parser.add_argument("--metadata", default="data/processed/metadata.jsonl")
    parser.add_argument("--base-dir", default=None, help="Dataset base path. Defaults to metadata parent.")
    parser.add_argument("--preview-dir", default="data/processed/verify")
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--run-model-checks", action="store_true")
    parser.add_argument("--require-model-checks", action="store_true")
    parser.add_argument("--model-path", default="models/Wan2.2-TI2V-5B")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--allow-tokenizer-download", action="store_true")
    parser.add_argument("--diffsynth-root", default="DiffSynth-Studio")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-check-frames", type=int, default=9)
    parser.add_argument("--tiled", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metadata_path = Path(args.metadata).expanduser().resolve()
    base_dir = Path(args.base_dir).expanduser().resolve() if args.base_dir else metadata_path.parent
    rows = load_metadata_rows(metadata_path)
    structural = verify_rows(rows, base_dir, Path(args.preview_dir).expanduser().resolve(), args.sample_count)
    model_checks = run_model_checks(args, rows, base_dir)
    summary = {"structural": structural, "model_checks": model_checks}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if structural["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
