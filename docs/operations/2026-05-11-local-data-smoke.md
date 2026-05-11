# Local Data Smoke Operation Guide

## 目标

在 Mac 本机不下载 Wan2.2-TI2V-5B 大模型权重的前提下，验证 Portrait LivePhoto SFT 的数据预处理、metadata 生成、结构检查和 DiffSynth-Studio 训练入口参数。

本阶段不验证训练效果，不运行 VAE/T5 模型检查，不启动 GPU 训练。

## 当前确认

- DiffSynth-Studio 已拉取到 `DiffSynth-Studio/`
- 当前检查 commit: `bf5faf6`
- 官方 Wan2.2-TI2V-5B LoRA 训练入口：
  `DiffSynth-Studio/examples/wanvideo/model_training/train.py`
- 官方 TI2V-5B LoRA 示例 target modules:
  `q,k,v,o,ffn.0,ffn.2`
- 当前 DiffSynth Wan scheduler 默认 shift:
  `5`
- 训练 loss:
  `FlowMatchSFTLoss`，target 为 `noise - sample`，不要改成 epsilon prediction。

## 本机样例预处理

使用 README 中指定的本机样例：

```bash
python scripts/prepare_data.py \
  --single-video /Users/zonghuiliu/Downloads/HQ-VSR/__jqamhpbE4_11_16to287.mp4 \
  --output-dir data/processed \
  --overwrite
```

期望输出：

```json
{
  "kept": 1,
  "rejected": 0,
  "rejected_items": []
}
```

生成文件：

- `data/processed/video/768x512/000000.mp4`
- `data/processed/image/768x512/000000.png`
- `data/processed/metadata.jsonl`
- `data/processed/metadata.csv`
- `data/processed/summary.json`

## 结构验证

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --sample-count 1
```

当前本机已验证结果：

- `total`: 1
- `resolution_counts`: `{"768x512": 1}`
- `failures`: `[]`
- 视频结构：`768x512`, `24fps`, `73 frames`
- 预览图：`data/processed/verify/000000_preview.jpg`
- 模型检查跳过：需要 CUDA + Wan2.2-TI2V-5B 权重

## 单元测试

```bash
pytest -q
```

当前已验证：

```text
10 passed
```

## 训练脚本语法检查

```bash
bash -n scripts/run_smoke_b200.sh
bash -n scripts/run_debug_a800.sh
```

当前已验证：两个脚本语法检查通过。

## A800/B200 下一步

在 GPU 环境安装依赖并准备数据后，先不要直接跑正式 1000 step。先执行模型级数据验证：

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --run-model-checks \
  --model-path models/Wan2.2-TI2V-5B \
  --device cuda
```

期望：

- VAE latent shape 被打印
- 生成 `data/processed/verify/vae_roundtrip.mp4`
- 如果提供 tokenizer 或允许下载 tokenizer，T5 embedding shape 被打印

然后再跑单卡 A800 debug：

```bash
scripts/run_debug_a800.sh
```

通过后再跑 B200 4 卡冒烟：

```bash
scripts/run_smoke_b200.sh
```

## 注意事项

- DiffSynth 当前训练脚本使用 CLI 参数，不读取 `configs/*.yaml`。YAML 只是实验记录。
- `metadata.csv` 是给 DiffSynth `train.py` 使用的主文件；`metadata.jsonl` 用于我们自己的审计和验证。
- `scripts/run_smoke_b200.sh` 使用动态分辨率，不传 `--height/--width`，依赖预处理后的双 bucket 数据。
- `scripts/run_debug_a800.sh` 降到 `480x832 / 49 frames`，只用于跑通代码路径。
- 如果后续确认 Wan2.2-TI2V-5B 官方训练 shift 不是 5，需要先修改训练入口或 scheduler，再重新跑 A800 debug，不要只看 loss 是否下降。
