from pathlib import Path

import json

from scripts.prepare_data import build_metadata_row, build_video_filter, load_records, parse_buckets
from scripts.portrait_data import Bucket, BucketDecision, extract_caption


def test_parse_buckets_from_cli_string():
    assert parse_buckets("512x768:portrait,768x512:landscape") == [
        Bucket(512, 768, "portrait"),
        Bucket(768, 512, "landscape"),
    ]


def test_build_metadata_row_includes_diffsynth_prompt_and_audit_fields():
    row = build_metadata_row(
        processed_video=Path("/tmp/project/data/processed/video/512x768/000001.mp4"),
        processed_image=Path("/tmp/project/data/processed/image/512x768/000001.png"),
        output_dir=Path("/tmp/project/data/processed"),
        caption="mobile portrait live photo style, 人物轻微眨眼。",
        decision=BucketDecision(
            keep=True,
            bucket=Bucket(512, 768, "portrait"),
            transform="cover_crop",
            crop_ratio=0.1,
            pad_ratio=0.0,
            reason="ok",
        ),
        num_frames=73,
        fps=24,
        source_video=Path("/raw/a.mp4"),
        source_image=Path("/raw/a.jpg"),
        sample_id="000001",
    )

    assert row["video"] == "video/512x768/000001.mp4"
    assert row["image"] == "image/512x768/000001.png"
    assert row["prompt"] == "mobile portrait live photo style, 人物轻微眨眼。"
    assert row["caption"] == row["prompt"]
    assert row["resolution"] == "512x768"
    assert row["transform"] == "cover_crop"
    assert row["source_video"] == "/raw/a.mp4"


def test_build_video_filter_pads_and_trims_to_exact_frame_count():
    decision = BucketDecision(
        keep=True,
        bucket=Bucket(768, 512, "landscape"),
        transform="cover_crop",
        crop_ratio=0.0,
        pad_ratio=0.0,
        reason="ok",
    )

    vf = build_video_filter(decision, num_frames=73, fps=24)

    assert "fps=24" in vf
    assert "tpad=stop_mode=clone:stop_duration=10" in vf
    assert "trim=end_frame=73" in vf
    assert "setpts=N/(24*TB)" in vf


def test_load_records_accepts_user_json_metadata_with_infer_caption(tmp_path):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            [
                {
                    "video": "/srv/workspace/data/video/0000_dp0.mp4",
                    "image": "/srv/workspace/data/大头照/02.jpg",
                    "id": 0,
                    "conversations": [
                        {"from": "gpt", "value": ""},
                        {"from": "infer", "value": "青年站于阳光洒落的林间，微风轻拂她的发丝与衣角。"},
                    ],
                }
            ],
            ensure_ascii=False,
        )
    )

    records = load_records(metadata, None, None, "fallback")

    assert records[0]["video"] == "/srv/workspace/data/video/0000_dp0.mp4"
    assert records[0]["image"] == "/srv/workspace/data/大头照/02.jpg"
    assert extract_caption(records[0], prefix="mobile portrait live photo style, ") == (
        "mobile portrait live photo style, 青年站于阳光洒落的林间，微风轻拂她的发丝与衣角。"
    )
