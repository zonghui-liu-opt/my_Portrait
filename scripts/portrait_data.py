from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Bucket:
    width: int
    height: int
    name: str

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class BucketDecision:
    keep: bool
    bucket: Bucket | None
    transform: str
    crop_ratio: float
    pad_ratio: float
    reason: str


DEFAULT_PREFIX = "mobile portrait live photo style, "


def latent_geometry(width: int, height: int, num_frames: int) -> dict[str, int]:
    """Return Wan2.2 TI2V token geometry for a processed sample."""
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(
            f"width and height must be divisible by 32 for Wan VAE 16x + DiT 2x patchify; got {width}x{height}"
        )
    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"num_frames must satisfy (T - 1) % 4 == 0; got {num_frames}")

    latent_width = width // 16
    latent_height = height // 16
    token_width = latent_width // 2
    token_height = latent_height // 2
    latent_frames = (num_frames - 1) // 4 + 1
    tokens_per_frame = token_width * token_height
    return {
        "latent_width": latent_width,
        "latent_height": latent_height,
        "token_width": token_width,
        "token_height": token_height,
        "latent_frames": latent_frames,
        "tokens_per_frame": tokens_per_frame,
        "total_tokens": tokens_per_frame * latent_frames,
    }


def select_bucket(
    width: int,
    height: int,
    buckets: list[Bucket],
    max_crop_ratio: float,
    max_pad_ratio: float,
) -> BucketDecision:
    """Choose the least destructive bucket without non-uniform resize."""
    best: BucketDecision | None = None
    for bucket in buckets:
        crop_ratio = _cover_crop_ratio(width, height, bucket.width, bucket.height)
        pad_ratio = _contain_pad_ratio(width, height, bucket.width, bucket.height)

        if crop_ratio <= max_crop_ratio:
            decision = BucketDecision(
                keep=True,
                bucket=bucket,
                transform="cover_crop",
                crop_ratio=crop_ratio,
                pad_ratio=pad_ratio,
                reason=f"crop_ratio={crop_ratio:.4f} <= max_crop_ratio={max_crop_ratio:.4f}",
            )
            penalty = crop_ratio
        elif pad_ratio <= max_pad_ratio:
            decision = BucketDecision(
                keep=True,
                bucket=bucket,
                transform="contain_pad_blur",
                crop_ratio=crop_ratio,
                pad_ratio=pad_ratio,
                reason=f"pad_ratio={pad_ratio:.4f} <= max_pad_ratio={max_pad_ratio:.4f}",
            )
            penalty = max_crop_ratio + pad_ratio
        else:
            decision = BucketDecision(
                keep=False,
                bucket=bucket,
                transform="reject",
                crop_ratio=crop_ratio,
                pad_ratio=pad_ratio,
                reason=(
                    f"crop_ratio={crop_ratio:.4f} > max_crop_ratio={max_crop_ratio:.4f}; "
                    f"pad_ratio={pad_ratio:.4f} > max_pad_ratio={max_pad_ratio:.4f}"
                ),
            )
            penalty = 10.0 + min(crop_ratio, pad_ratio)

        if best is None or penalty < _decision_penalty(best, max_crop_ratio):
            best = decision

    if best is None:
        return BucketDecision(False, None, "reject", 1.0, 1.0, "no buckets configured")
    if best.keep:
        return best
    return BucketDecision(False, None, "reject", best.crop_ratio, best.pad_ratio, best.reason)


def extract_caption(record: dict[str, Any], prefix: str = DEFAULT_PREFIX) -> str:
    caption = str(record.get("caption") or "").strip()
    if not caption:
        for item in record.get("conversations", []):
            if item.get("from") == "infer" and str(item.get("value") or "").strip():
                caption = str(item["value"]).strip()
                break
    if not caption:
        for item in record.get("conversations", []):
            value = str(item.get("value") or "").strip()
            if value:
                caption = value
                break

    if prefix and caption and not caption.startswith(prefix):
        caption = prefix + caption
    return caption


def resolve_path(path: str, metadata_path: Path | None = None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    cwd_candidate = candidate.resolve()
    if cwd_candidate.exists() or metadata_path is None:
        return cwd_candidate
    return (metadata_path.parent / candidate).resolve()


def _cover_crop_ratio(src_w: int, src_h: int, dst_w: int, dst_h: int) -> float:
    scale = max(dst_w / src_w, dst_h / src_h)
    resized_area = (src_w * scale) * (src_h * scale)
    return max(0.0, 1.0 - (dst_w * dst_h) / resized_area)


def _contain_pad_ratio(src_w: int, src_h: int, dst_w: int, dst_h: int) -> float:
    scale = min(dst_w / src_w, dst_h / src_h)
    resized_area = (src_w * scale) * (src_h * scale)
    return max(0.0, 1.0 - resized_area / (dst_w * dst_h))


def _decision_penalty(decision: BucketDecision, max_crop_ratio: float) -> float:
    if not decision.keep:
        return 10.0 + min(decision.crop_ratio, decision.pad_ratio)
    if decision.transform == "cover_crop":
        return decision.crop_ratio
    return max_crop_ratio + decision.pad_ratio
