# 训练指标日志与可视化

## 目标

给 DiffSynth Wan2.2 Portrait LoRA SFT 训练补齐可观测性：

- stdout 每个训练 step 打印 `loss`、`loss_ema`、`tok/s`、`tok/h`、`tok/day` 和 GPU 显存。
- 同步写入结构化 JSONL 指标日志，便于后续离线分析。
- 使用保存的 `*.metrics.jsonl` 生成 `metrics.csv` 和 `metrics.html` 可视化报告；如果环境有 `matplotlib`，可额外生成 `metrics.png`。

## 适用环境

- 本机 macOS：验证脚本语法、单元测试、JSONL 可视化，不运行 GPU 训练。
- 内网 B200：运行 `scripts/run_smoke_b200.sh`。
- A800/H20 调试机：运行 `scripts/run_debug_a800.sh` 或 `scripts/run_debug_h20.sh`。

## 前置条件

- 代码包含本阶段改动：
  - `DiffSynth-Studio/diffsynth/diffusion/training_metrics.py`
  - `DiffSynth-Studio/diffsynth/diffusion/logger.py`
  - `DiffSynth-Studio/diffsynth/diffusion/runner.py`
  - `DiffSynth-Studio/diffsynth/diffusion/parsers.py`
  - `scripts/visualize_training_metrics.py`
- GPU 训练环境已安装 DiffSynth 训练依赖、`accelerate`、`torch`。
- 启动脚本会自动执行 `export PYTHONPATH="${DIFFSYNTH_ROOT}:${PYTHONPATH:-}"`；如果手写 `accelerate launch`，需要手动设置该变量。
- B200 内网路径可访问：
  - `RAW_METADATA_PATH=/srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json`
  - `WAN22_CHECKPOINT_DIR=/srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B`

## 命令

本机验证：

```bash
pytest -q
python -m py_compile \
  DiffSynth-Studio/diffsynth/diffusion/logger.py \
  DiffSynth-Studio/diffsynth/diffusion/runner.py \
  DiffSynth-Studio/diffsynth/diffusion/parsers.py \
  DiffSynth-Studio/diffsynth/diffusion/training_metrics.py \
  scripts/visualize_training_metrics.py
bash -n scripts/run_smoke_b200.sh
bash -n scripts/run_debug_a800.sh
bash -n scripts/run_debug_h20.sh
```

B200 冒烟训练：

```bash
CUDA_VISIBLE_DEVICES=0 \
METRICS_LOG_INTERVAL=1 \
bash scripts/run_smoke_b200.sh
```

A800 调试训练：

```bash
METRICS_LOG_INTERVAL=1 \
bash scripts/run_debug_a800.sh
```

H20/AutoDL 调试训练：

```bash
METRICS_LOG_INTERVAL=1 \
NUM_FRAMES=17 \
DATASET_REPEAT=1 \
SAVE_STEPS=2 \
bash scripts/run_debug_h20.sh
```

训练完成后生成可视化报告：

```bash
python scripts/visualize_training_metrics.py \
  logs/smoke_rank32_*.metrics.jsonl \
  --output-dir outputs/smoke_rank32/metrics_report \
  --title "Wan2.2 Portrait LoRA Smoke Metrics"
```

如果没有 `matplotlib`，仍会生成 HTML/CSV；也可以显式跳过 PNG：

```bash
python scripts/visualize_training_metrics.py \
  logs/smoke_rank32_*.metrics.jsonl \
  --output-dir outputs/smoke_rank32/metrics_report \
  --no-png
```

## 期望输出

stdout 中每个记录 step 应出现类似行：

```text
[train] step=1 opt_step=1 loss=0.123456 loss_ema=0.123456 lr=1.000e-04 tok/s=12.34K tok/h=44.42M tok/day=1.07B gpu=72.50GB
```

同时生成：

```text
logs/smoke_rank32_<RUN_ID>.log
logs/smoke_rank32_<RUN_ID>.metrics.jsonl
outputs/smoke_rank32/metrics_report/metrics.csv
outputs/smoke_rank32/metrics_report/metrics.html
outputs/smoke_rank32/metrics_report/metrics.png  # 有 matplotlib 时
```

JSONL 每行是一个 `train_metrics` 对象，关键字段包括：

- `loss` / `loss_ema`
- `tokens_per_second`
- `tokens_per_hour`
- `tokens_per_day`
- `gpu_allocated_gb` / `gpu_reserved_gb`
- `step` / `optimizer_step` / `epoch_step`

## 本阶段验证记录

本机已执行：

```text
pytest -q
33 passed in 0.05s
```

本机已执行 `py_compile` 和三个 shell 脚本 `bash -n`，均返回 0。

AutoDL H20 已执行最小端到端训练：

```bash
CUDA_VISIBLE_DEVICES=0 \
RUN_ID=metrics_e2e_20260512_100839 \
OUTPUT_DIR=outputs/debug_h20_metrics_e2e \
NUM_FRAMES=17 \
DATASET_REPEAT=1 \
SAVE_STEPS=2 \
METRICS_LOG_INTERVAL=1 \
bash scripts/run_debug_h20.sh
```

远端输出包含 8 个训练 step 的 loss 与吞吐打印，并生成：

```text
logs/debug_h20_rank32_metrics_e2e_20260512_100839.metrics.jsonl
outputs/debug_h20_metrics_e2e/metrics_report/metrics.csv
outputs/debug_h20_metrics_e2e/metrics_report/metrics.html
```

该 JSONL 有 8 行，首行包含：

```text
"loss": 0.04421526566147804
"tokens": 1920
"tokens_per_hour": 2931857.2352832416
"tokens_per_day": 70364573.6467978
"gpu_allocated_gb": 21.739638805389404
```

## 失败排查

- 没有 `*.metrics.jsonl`：检查训练命令是否包含 `--metrics_log_path`，或脚本输出的 `METRICS_LOG_PATH=...` 是否可写。
- `tok/h` 或 `tok/day` 为 0：说明当前 batch 无法从 `data["video"]` 推断视频尺寸；缓存训练时传入 `--tokens_per_sample <N>`，例如 768×512、73 帧为 `7296`。
- stdout 没有 loss 行：确认使用的是本仓库的 `DiffSynth-Studio/diffsynth/diffusion/runner.py`，不是系统中另一个已安装 DiffSynth。
- `ModuleNotFoundError: No module named 'diffsynth'`：确认从项目根目录运行脚本，或手动设置 `PYTHONPATH=DiffSynth-Studio:$PYTHONPATH`。
- `ModuleNotFoundError: No module named 'librosa'`：纯视频训练不应触发音频算子；确认 `DiffSynth-Studio/examples/wanvideo/model_training/train.py` 已包含按 `data_file_keys` 延迟创建 `input_audio` operator 的改动。只有训练音频字段时才需要安装 `librosa`。
- 可视化脚本报 `No train_metrics records found`：确认输入是 `*.metrics.jsonl`，不是普通 `*.log`。
- PNG 没生成：安装 `matplotlib`，或使用 HTML 报告；这不影响训练日志。

## 下一步

- 在 B200/A800 上跑一次真实训练，确认 stdout 和 JSONL 均包含 loss 与吞吐。
- 将 `metrics.html`、训练 stdout 关键片段和 checkpoint 路径整理到对应实验报告目录。
- 后续正式训练可把 `METRICS_LOG_INTERVAL` 调大到 `5` 或 `10`，减少 stdout 噪声；JSONL 仍可用于曲线分析。
