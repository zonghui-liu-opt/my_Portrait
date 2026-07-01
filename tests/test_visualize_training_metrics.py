from __future__ import annotations

import json
from pathlib import Path

from scripts.visualize_training_metrics import build_html_report, load_metric_records, write_csv


def test_load_metric_records_reads_jsonl_and_ignores_other_lines(tmp_path: Path):
    log_path = tmp_path / "train_metrics.jsonl"
    log_path.write_text(
        "\n".join(
            [
                "plain stdout line",
                json.dumps({"type": "train_metrics", "step": 1, "loss": 0.4, "tokens_per_hour": 10.0}),
                json.dumps({"type": "checkpoint", "step": 1}),
                json.dumps({"step": 2, "loss": 0.3, "tokens_per_hour": 20.0}),
            ]
        )
        + "\n"
    )

    records = load_metric_records([log_path])

    assert [record["step"] for record in records] == [1, 2]
    assert [record["loss"] for record in records] == [0.4, 0.3]


def test_write_csv_and_html_report_include_loss_and_throughput(tmp_path: Path):
    records = [
        {"step": 1, "loss": 0.4, "tokens_per_hour": 10.0, "tokens_per_day": 240.0},
        {"step": 2, "loss": 0.3, "tokens_per_hour": 20.0, "tokens_per_day": 480.0},
    ]
    csv_path = tmp_path / "metrics.csv"

    write_csv(records, csv_path)
    html = build_html_report(records, title="Portrait Training Metrics")

    assert "step,loss,tokens_per_hour,tokens_per_day" in csv_path.read_text()
    assert "Portrait Training Metrics" in html
    assert '"loss": [0.4, 0.3]' in html
    assert '"tokens_per_hour": [10.0, 20.0]' in html
