# B200 CUDA0 Smoke Train Operation Guide

## 目标

在内网 B200 机器上使用 `cuda:0`、本地 Wan2.2-TI2V-5B checkpoint 和用户提供的 JSON metadata，先验证数据与模型加载链路，再启动 120 条样本的 LoRA 冒烟训练。

本阶段验证 pipeline 可用性，不评估最终生成效果。

## 适用环境

- 机器：内网 B200，当前只使用 `cuda:0`
- 代码目录：`SFT_Portrait`
- DiffSynth-Studio：`DiffSynth-Studio/`
- Wan2.2-TI2V-5B checkpoint：
  `/srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B`
- 原始 metadata JSON：
  `/srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json`

## 前置条件

- 已激活可运行 DiffSynth-Studio 的 Python 环境。
- `nvidia-smi` 能看到 `cuda:0`。
- `ffmpeg` 和 `ffprobe` 可用。
- checkpoint 目录下至少包含：
  - `diffusion_pytorch_model*.safetensors`
  - `models_t5_umt5-xxl-enc-bf16.pth` 或 `.safetensors`
  - `Wan2.2_VAE.pth` 或 `.safetensors`
- metadata JSON 是 list，每条至少包含 `video`、`image`、`id`、`conversations`；caption 优先读取 `conversations[].from == "infer"` 的 `value`。

## 命令

进入仓库根目录：

```bash
cd /path/to/SFT_Portrait
```

检查本地 checkpoint 解析结果：

```bash
python scripts/resolve_wan22_model_paths.py \
  /srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B
```

小样本测试 JSON metadata 读取、caption 提取、视频探测和 bucket 选择：

```bash
python scripts/prepare_data.py \
  --metadata /srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json \
  --output-dir data/processed_check \
  --limit 2 \
  --dry-run
```

正式生成 120 条冒烟训练数据：

```bash
python scripts/prepare_data.py \
  --metadata /srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json \
  --output-dir data/processed \
  --limit 120 \
  --overwrite
```

验证预处理后数据结构：

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --sample-count 3
```

在 B200 上执行 VAE roundtrip 模型检查：

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --sample-count 1 \
  --run-model-checks \
  --require-model-checks \
  --model-path /srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B \
  --device cuda \
  --tiled
```

如果 checkpoint 目录内有本地 tokenizer，再补充 T5 embedding 检查。脚本会自动查找 `google/umt5-xxl`、`umt5-xxl`、`tokenizer` 三个常见目录；手动检查时按实际目录传入 `--tokenizer-path`：

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --sample-count 1 \
  --run-model-checks \
  --require-model-checks \
  --model-path /srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B \
  --tokenizer-path /srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B/google/umt5-xxl \
  --device cuda \
  --tiled
```

启动 `cuda:0` 单卡冒烟训练：

```bash
bash scripts/run_smoke_b200.sh
```

如需重新从原始 JSON 生成训练数据，推荐显式指定新输出目录：

```bash
PROCESSED_DIR=data/processed_b200_retry bash scripts/run_smoke_b200.sh
```

## 期望输出

- `resolve_wan22_model_paths.py` 打印 JSON list，可直接作为 DiffSynth `--model_paths` 参数。
- `prepare_data.py --dry-run` 打印 JSON 摘要，`kept + rejected == 2`；如果 `kept == 0`，先看 `rejected_items`。
- 生成训练数据后应存在：
  - `data/processed/metadata.csv`
  - `data/processed/metadata.jsonl`
  - `data/processed/summary.json`
  - `data/processed/video/.../*.mp4`
  - `data/processed/image/.../*.png`
- `verify_data.py` 的 `structural.failures` 应为 `[]`。
- VAE 检查应输出 `model_checks.status: "ok"`，并生成 `data/processed/verify/vae_roundtrip.mp4`。
- 训练日志位于 `logs/smoke_rank32_*.log`，LoRA checkpoint 输出到 `outputs/smoke_rank32/`。

## 失败排查

- 找不到 `diffusion_pytorch_model*.safetensors`：确认 checkpoint 根目录是否正确；如果文件在更深层目录，脚本会递归查找，但文件名必须匹配。
- T5 tokenizer 被下载或报网络错误：设置 `WAN22_TOKENIZER_PATH=/path/to/google/umt5-xxl` 后再运行 `bash scripts/run_smoke_b200.sh`。
- `prepare_data.py` 全部 rejected：检查源视频尺寸是否不适合当前 `512x768,768x512` 双 bucket；先打开 `summary.json` 看 `crop_ratio` 或 `pad_ratio`。
- `ffprobe` 失败：确认 metadata 中 `video` 的绝对路径在 B200 上可访问。
- CUDA OOM：确认脚本输出中 `CUDA_VISIBLE_DEVICES=0`，并保持 `--use_gradient_checkpointing`；仍 OOM 时先把 `PREPARE_LIMIT=8` 跑通代码路径。
- 训练读取 raw JSON 报缺少 `prompt`：不要把原始 JSON 直接传给 DiffSynth 训练入口；应先用 `prepare_data.py` 生成 `data/processed/metadata.csv`。

## 下一步

冒烟训练完成后，检查最新日志中是否有 NaN、OOM、checkpoint 保存失败。通过后再整理 `outputs/smoke_rank32/` 中的 checkpoint，并用单独的评估/推理脚本抽 5 个训练集内 case 和 3 个集外 case 生成视频报告。

如果要从 120 条冒烟扩展到全量数据，换一个新的 `PROCESSED_DIR`，再用 `PREPARE_LIMIT="" bash scripts/run_smoke_b200.sh` 重新生成全量数据；随后根据样本数重估 `dataset_repeat` 和总步数。不要直接沿用 120 条样本的 `dataset_repeat=34`。
