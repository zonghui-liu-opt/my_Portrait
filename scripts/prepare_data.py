#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.portrait_data import (
    DEFAULT_PREFIX,
    Bucket,
    BucketDecision,
    extract_caption,
    latent_geometry,
    resolve_path,
    select_bucket,
)


def parse_buckets(value: str) -> list[Bucket]:
    buckets: list[Bucket] = []
    for item in value.split(","):
        spec, _, name = item.strip().partition(":")
        width_text, sep, height_text = spec.lower().partition("x")
        if sep != "x":
            raise ValueError(f"Invalid bucket spec: {item}")
        width, height = int(width_text), int(height_text)
        latent_geometry(width, height, num_frames=73)
        buckets.append(Bucket(width=width, height=height, name=name or spec))
    return buckets


def build_metadata_row(
    processed_video: Path,
    processed_image: Path,
    output_dir: Path,
    caption: str,
    decision: BucketDecision,
    num_frames: int,
    fps: int,
    source_video: Path,
    source_image: Path | None,
    sample_id: str,
) -> dict[str, Any]:
    if decision.bucket is None:
        raise ValueError("Cannot build metadata for a rejected sample.")
    video_rel = processed_video.resolve().relative_to(output_dir.resolve()).as_posix()
    image_rel = processed_image.resolve().relative_to(output_dir.resolve()).as_posix()
    return {
        "video": video_rel,
        "image": image_rel,
        "prompt": caption,
        "caption": caption,
        "resolution": decision.bucket.resolution,
        "width": decision.bucket.width,
        "height": decision.bucket.height,
        "num_frames": num_frames,
        "fps": fps,
        "bucket": decision.bucket.name,
        "transform": decision.transform,
        "crop_ratio": round(decision.crop_ratio, 6),
        "pad_ratio": round(decision.pad_ratio, 6),
        "source_video": str(source_video),
        "source_image": "" if source_image is None else str(source_image),
        "id": sample_id,
    }


def load_records(metadata_path: Path | None, single_video: Path | None, single_image: Path | None, fallback_caption: str) -> list[dict[str, Any]]:
    if single_video is not None:
        return [{"video": str(single_video), "image": "" if single_image is None else str(single_image), "caption": fallback_caption, "id": 0}]
    if metadata_path is None:
        raise ValueError("Either --metadata or --single-video is required.")

    if metadata_path.suffix == ".json":
        records = json.loads(metadata_path.read_text())
    elif metadata_path.suffix == ".jsonl":
        records = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
    elif metadata_path.suffix == ".csv":
        with metadata_path.open(newline="") as f:
            records = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported metadata format: {metadata_path.suffix}")
    if not isinstance(records, list):
        raise ValueError("Metadata must contain a list of records.")
    return records


def ffprobe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-hide_banner",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found: {path}")
    stream = streams[0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_rate(stream.get("r_frame_rate", "0/1")),
        "duration": float(stream.get("duration") or 0.0),
        "frames": _parse_optional_int(stream.get("nb_frames")),
    }


def process_video(src: Path, dst: Path, decision: BucketDecision, num_frames: int, fps: int, overwrite: bool) -> None:
    if decision.bucket is None:
        raise ValueError("Cannot process video without a bucket.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return

    width, height = decision.bucket.width, decision.bucket.height
    base = ["ffmpeg", "-y" if overwrite else "-n", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    output = [
        "-frames:v",
        str(num_frames),
        "-r",
        str(fps),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    if decision.transform == "cover_crop":
        command = base + ["-vf", build_video_filter(decision, num_frames, fps)] + output
    elif decision.transform == "contain_pad_blur":
        graph = (
            f"[0:v]fps={fps},split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=24[bg];"
            f"[fgsrc]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,"
            f"tpad=stop_mode=clone:stop_duration=10,trim=end_frame={num_frames},setpts=N/({fps}*TB)[v]"
        )
        command = base + ["-filter_complex", graph, "-map", "[v]"] + output
    else:
        raise ValueError(f"Unsupported transform: {decision.transform}")
    subprocess.run(command, check=True)


def build_video_filter(decision: BucketDecision, num_frames: int, fps: int) -> str:
    if decision.bucket is None:
        raise ValueError("Cannot build video filter without a bucket.")
    width, height = decision.bucket.width, decision.bucket.height
    if decision.transform != "cover_crop":
        raise ValueError(f"Unsupported simple filter transform: {decision.transform}")
    return (
        f"fps={fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,"
        f"tpad=stop_mode=clone:stop_duration=10,"
        f"trim=end_frame={num_frames},setpts=N/({fps}*TB)"
    )


def process_image(src: Path | None, processed_video: Path, dst: Path, decision: BucketDecision, overwrite: bool) -> None:
    if decision.bucket is None:
        raise ValueError("Cannot process image without a bucket.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return
    if src is None or not src.exists():
        extract_first_frame(processed_video, dst, overwrite=overwrite)
        return

    image = Image.open(src).convert("RGB")
    size = (decision.bucket.width, decision.bucket.height)
    if decision.transform == "cover_crop":
        image = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    elif decision.transform == "contain_pad_blur":
        bg = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(size) // 28))
        fg = image.copy()
        fg.thumbnail(size, Image.Resampling.LANCZOS)
        image = bg
        image.paste(fg, ((size[0] - fg.width) // 2, (size[1] - fg.height) // 2))
    else:
        raise ValueError(f"Unsupported transform: {decision.transform}")
    image.save(dst)


def extract_first_frame(video: Path, dst: Path, overwrite: bool) -> None:
    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-frames:v",
        "1",
        str(dst),
    ]
    subprocess.run(command, check=True)


def write_metadata(rows: list[dict[str, Any]], output_dir: Path) -> None:
    jsonl_path = output_dir / "metadata.jsonl"
    csv_path = output_dir / "metadata.csv"
    with jsonl_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    metadata_path = None if args.metadata is None else Path(args.metadata).expanduser().resolve()
    single_video = None if args.single_video is None else Path(args.single_video).expanduser().resolve()
    single_image = None if args.single_image is None else Path(args.single_image).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    buckets = parse_buckets(args.buckets)
    records = load_records(metadata_path, single_video, single_image, args.fallback_caption)
    if args.limit is not None:
        records = records[: args.limit]

    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        source_video = resolve_path(str(record["video"]), metadata_path)
        source_image_text = str(record.get("image") or "")
        source_image = resolve_path(source_image_text, metadata_path) if source_image_text else None
        probe = ffprobe_video(source_video)
        decision = select_bucket(
            width=probe["width"],
            height=probe["height"],
            buckets=buckets,
            max_crop_ratio=args.max_crop_ratio,
            max_pad_ratio=args.max_pad_ratio,
        )
        sample_id = f"{int(record.get('id', index)):06d}" if str(record.get("id", index)).isdigit() else str(record.get("id", index))
        if not decision.keep or decision.bucket is None:
            rejected.append({"id": sample_id, "video": str(source_video), "reason": decision.reason})
            continue

        if probe["frames"] is not None and probe["frames"] < args.num_frames:
            rejected.append({"id": sample_id, "video": str(source_video), "reason": f"frames={probe['frames']} < num_frames={args.num_frames}"})
            continue

        caption = extract_caption(record, prefix=args.caption_prefix)
        video_out = output_dir / "video" / decision.bucket.resolution / f"{sample_id}.mp4"
        image_out = output_dir / "image" / decision.bucket.resolution / f"{sample_id}.png"
        if not args.dry_run:
            process_video(source_video, video_out, decision, args.num_frames, args.fps, overwrite=args.overwrite)
            process_image(source_image, video_out, image_out, decision, overwrite=args.overwrite)
        rows.append(
            build_metadata_row(
                processed_video=video_out,
                processed_image=image_out,
                output_dir=output_dir,
                caption=caption,
                decision=decision,
                num_frames=args.num_frames,
                fps=args.fps,
                source_video=source_video,
                source_image=source_image,
                sample_id=sample_id,
            )
        )

    summary = {
        "kept": len(rows),
        "rejected": len(rejected),
        "rows": rows,
        "rejected_items": rejected,
    }
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_metadata(rows, output_dir)
        (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in {"rows"}}, ensure_ascii=False, indent=2))
    return summary


def _parse_rate(value: str) -> float:
    numerator, _, denominator = value.partition("/")
    if not denominator:
        return float(numerator)
    return float(numerator) / float(denominator)


def _parse_optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare portrait LivePhoto SFT data for DiffSynth Wan2.2-TI2V-5B LoRA smoke runs.")
    parser.add_argument("--metadata", type=str, default=None, help="Input metadata .json/.jsonl/.csv.")
    parser.add_argument("--single-video", type=str, default=None, help="Process one video without a metadata file.")
    parser.add_argument("--single-image", type=str, default=None, help="Optional image for --single-video.")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output dataset directory.")
    parser.add_argument("--buckets", type=str, default="512x768:portrait,768x512:landscape")
    parser.add_argument("--num-frames", type=int, default=73)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--max-crop-ratio", type=float, default=0.18)
    parser.add_argument("--max-pad-ratio", type=float, default=0.25)
    parser.add_argument("--caption-prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument("--fallback-caption", type=str, default="人物自然轻微转头，眨眼，保持手机真实风人像质感。")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    prepare(build_parser().parse_args())


if __name__ == "__main__":
    main()
