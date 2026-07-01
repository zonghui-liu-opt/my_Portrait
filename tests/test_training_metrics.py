from __future__ import annotations

import importlib.util
from pathlib import Path


def load_training_metrics_module():
    module_path = Path("DiffSynth-Studio/diffsynth/diffusion/training_metrics.py")
    spec = importlib.util.spec_from_file_location("training_metrics", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeFrame:
    def __init__(self, width: int, height: int):
        self.size = (width, height)


def test_infers_wan_video_tokens_from_runtime_batch():
    metrics = load_training_metrics_module()

    data = {"video": [FakeFrame(768, 512) for _ in range(73)]}

    assert metrics.infer_wan_video_tokens(data) == 7296


def test_metrics_accumulator_reports_loss_and_token_rates():
    metrics = load_training_metrics_module()
    accumulator = metrics.TrainingMetricsAccumulator(log_interval=1, start_time=100.0)

    record = accumulator.update(
        step=1,
        optimizer_step=1,
        epoch=0,
        epoch_step=1,
        loss=0.25,
        learning_rate=1e-4,
        samples=1,
        tokens=7200,
        now=104.0,
        extra={"gpu_allocated_gb": 12.5},
    )

    assert record["loss"] == 0.25
    assert record["loss_ema"] == 0.25
    assert record["tokens_per_second"] == 1800.0
    assert record["tokens_per_hour"] == 6_480_000.0
    assert record["tokens_per_day"] == 155_520_000.0
    assert record["gpu_allocated_gb"] == 12.5
    assert "loss=0.250000" in metrics.format_metrics_line(record)
    assert "tok/h=6.48M" in metrics.format_metrics_line(record)
