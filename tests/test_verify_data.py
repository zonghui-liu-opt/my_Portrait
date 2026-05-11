from scripts.verify_data import validate_probe_against_row


def test_validate_probe_against_row_accepts_matching_video():
    row = {"video": "video/512x768/a.mp4", "width": 512, "height": 768, "num_frames": 73, "fps": 24}
    probe = {"width": 512, "height": 768, "frames": 73, "fps": 24.0}

    messages = validate_probe_against_row(row, probe)

    assert messages == []


def test_validate_probe_against_row_reports_shape_and_frame_mismatch():
    row = {"video": "video/512x768/a.mp4", "width": 512, "height": 768, "num_frames": 73, "fps": 24}
    probe = {"width": 768, "height": 512, "frames": 49, "fps": 15.0}

    messages = validate_probe_against_row(row, probe)

    assert "width expected 512 got 768" in messages
    assert "height expected 768 got 512" in messages
    assert "frames expected 73 got 49" in messages
    assert "fps expected 24 got 15.000" in messages
