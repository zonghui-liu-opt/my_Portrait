import pytest
from pathlib import Path

from scripts.portrait_data import (
    Bucket,
    extract_caption,
    latent_geometry,
    resolve_path,
    select_bucket,
)


def test_latent_geometry_for_wan22_ti2v_portrait_bucket():
    geometry = latent_geometry(width=512, height=768, num_frames=73)

    assert geometry == {
        "latent_width": 32,
        "latent_height": 48,
        "token_width": 16,
        "token_height": 24,
        "latent_frames": 19,
        "tokens_per_frame": 384,
        "total_tokens": 7296,
    }


def test_latent_geometry_rejects_pixel_sizes_that_make_odd_patch_grid():
    with pytest.raises(ValueError, match="divisible by 32"):
        latent_geometry(width=720, height=544, num_frames=73)


def test_select_bucket_keeps_close_portrait_by_center_crop():
    decision = select_bucket(
        width=544,
        height=720,
        buckets=[Bucket(512, 768, "portrait"), Bucket(768, 512, "landscape")],
        max_crop_ratio=0.18,
        max_pad_ratio=0.25,
    )

    assert decision.keep is True
    assert decision.bucket == Bucket(512, 768, "portrait")
    assert decision.transform == "cover_crop"
    assert decision.crop_ratio < 0.18


def test_select_bucket_rejects_square_clip_for_two_bucket_smoke_plan():
    decision = select_bucket(
        width=624,
        height=624,
        buckets=[Bucket(512, 768, "portrait"), Bucket(768, 512, "landscape")],
        max_crop_ratio=0.18,
        max_pad_ratio=0.25,
    )

    assert decision.keep is False
    assert "pad_ratio" in decision.reason


def test_extract_caption_uses_infer_conversation_and_adds_prefix_once():
    record = {
        "conversations": [
            {"from": "gpt", "value": ""},
            {"from": "infer", "value": "人物轻微眨眼，头部缓慢左倾。"},
        ]
    }

    assert (
        extract_caption(record, prefix="mobile portrait live photo style, ")
        == "mobile portrait live photo style, 人物轻微眨眼，头部缓慢左倾。"
    )


def test_extract_caption_does_not_duplicate_existing_prefix():
    record = {"caption": "mobile portrait live photo style, 人物微笑。"}

    assert (
        extract_caption(record, prefix="mobile portrait live photo style, ")
        == "mobile portrait live photo style, 人物微笑。"
    )


def test_resolve_path_prefers_existing_project_relative_path(tmp_path, monkeypatch):
    project = tmp_path / "project"
    metadata_dir = project / "data" / "raw"
    video = project / "data" / "raw" / "clip.mp4"
    metadata = metadata_dir / "metadata.json"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"placeholder")
    metadata.write_text("[]")
    monkeypatch.chdir(project)

    assert resolve_path("data/raw/clip.mp4", metadata) == video.resolve()


def test_resolve_path_falls_back_to_metadata_relative_path(tmp_path, monkeypatch):
    project = tmp_path / "project"
    metadata_dir = project / "data" / "raw"
    video = metadata_dir / "clip.mp4"
    metadata = metadata_dir / "metadata.json"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"placeholder")
    metadata.write_text("[]")
    monkeypatch.chdir(project)

    assert resolve_path("clip.mp4", metadata) == video.resolve()
