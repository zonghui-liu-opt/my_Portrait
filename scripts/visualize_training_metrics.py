from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any


CORE_COLUMNS = [
    "step",
    "loss",
    "tokens_per_hour",
    "tokens_per_day",
    "optimizer_step",
    "epoch",
    "epoch_step",
    "loss_ema",
    "learning_rate",
    "tokens_per_second",
    "elapsed_seconds",
    "total_tokens",
    "gpu_allocated_gb",
]


def load_metric_records(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("type") not in (None, "train_metrics"):
                    continue
                if "step" in record and "loss" in record:
                    records.append(record)
    return records


def write_csv(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_columns = sorted({key for record in records for key in record} - set(CORE_COLUMNS) - {"type"})
    columns = CORE_COLUMNS + extra_columns
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def build_html_report(records: list[dict[str, Any]], title: str = "Training Metrics") -> str:
    series = {
        "step": [_number(record.get("step")) for record in records],
        "loss": [_number(record.get("loss")) for record in records],
        "loss_ema": [_number(record.get("loss_ema")) for record in records],
        "tokens_per_hour": [_number(record.get("tokens_per_hour")) for record in records],
        "tokens_per_day": [_number(record.get("tokens_per_day")) for record in records],
    }
    loss_svg = _line_chart(records, "loss", "Loss", "#276ef1")
    throughput_svg = _line_chart(records, "tokens_per_hour", "Tokens per hour", "#148f5a")
    escaped_title = html.escape(title)
    series_json = json.dumps(series, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{escaped_title}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2933; }}
    h1 {{ font-size: 24px; margin: 0 0 20px; }}
    h2 {{ font-size: 16px; margin: 24px 0 8px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 24px; }}
    .panel {{ border: 1px solid #d9e2ec; border-radius: 6px; padding: 16px; }}
    svg {{ width: 100%; height: auto; display: block; }}
    pre {{ white-space: pre-wrap; background: #f5f7fa; padding: 12px; border-radius: 6px; overflow: auto; }}
  </style>
</head>
<body>
  <h1>{escaped_title}</h1>
  <div class="grid">
    <section class="panel"><h2>Loss</h2>{loss_svg}</section>
    <section class="panel"><h2>Throughput</h2>{throughput_svg}</section>
  </div>
  <h2>Embedded series</h2>
  <pre id="series">{html.escape(series_json)}</pre>
  <script type="application/json" id="metrics-series">{series_json}</script>
</body>
</html>
"""


def write_html(records: list[dict[str, Any]], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_html_report(records, title=title), encoding="utf-8")


def write_png_if_available(records: list[dict[str, Any]], output_path: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [_number(record.get("step")) for record in records]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(steps, [_number(record.get("loss")) for record in records], label="loss")
    axes[0].plot(steps, [_number(record.get("loss_ema")) for record in records], label="loss_ema")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, [_number(record.get("tokens_per_hour")) for record in records], label="tokens/hour")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("tokens/hour")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return True


def _line_chart(records: list[dict[str, Any]], key: str, label: str, color: str) -> str:
    values = [_number(record.get(key)) for record in records if record.get(key) is not None]
    steps = [_number(record.get("step")) for record in records if record.get(key) is not None]
    if not values or not steps:
        return '<p style="color:#6b7280">No data.</p>'

    width, height = 720, 260
    left, right, top, bottom = 58, 18, 16, 36
    plot_w = width - left - right
    plot_h = height - top - bottom
    min_x, max_x = min(steps), max(steps)
    min_y, max_y = min(values), max(values)
    if min_x == max_x:
        max_x += 1
    if min_y == max_y:
        max_y += 1

    points = []
    for step, value in zip(steps, values):
        x = left + (step - min_x) / (max_x - min_x) * plot_w
        y = top + (max_y - value) / (max_y - min_y) * plot_h
        points.append(f"{x:.2f},{y:.2f}")

    return f"""<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}">
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#9aa5b1" />
  <line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#9aa5b1" />
  <polyline fill="none" stroke="{color}" stroke-width="2.5" points="{' '.join(points)}" />
  <text x="{left}" y="{height - 8}" font-size="12" fill="#52606d">step {min_x:g} to {max_x:g}</text>
  <text x="{left}" y="12" font-size="12" fill="#52606d">{html.escape(label)} {min_y:g} to {max_y:g}</text>
</svg>"""


def _number(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize DiffSynth training metric JSONL logs.")
    parser.add_argument("logs", nargs="+", type=Path, help="One or more *.metrics.jsonl files.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training_metrics_report"))
    parser.add_argument("--title", default="Portrait Training Metrics")
    parser.add_argument("--no-png", action="store_true", help="Skip optional matplotlib PNG export.")
    args = parser.parse_args()

    records = load_metric_records(args.logs)
    if not records:
        raise SystemExit("No train_metrics records found.")

    csv_path = args.output_dir / "metrics.csv"
    html_path = args.output_dir / "metrics.html"
    png_path = args.output_dir / "metrics.png"
    write_csv(records, csv_path)
    write_html(records, html_path, args.title)
    wrote_png = False if args.no_png else write_png_if_available(records, png_path)

    print(f"records={len(records)}")
    print(f"csv={csv_path}")
    print(f"html={html_path}")
    if wrote_png:
        print(f"png={png_path}")
    elif not args.no_png:
        print("png=skipped (matplotlib is not installed)")


if __name__ == "__main__":
    main()
