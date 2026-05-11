# AutoDL H20 Debug Operation Guide

## 目标

在 AutoDL H20 机器上验证 Portrait LivePhoto LoRA SFT pipeline 的可运行性：

- 拉取/同步项目源码。
- 使用已上传的 `HQ-VSR.zip` 构造 8 条最小样本。
- 验证预处理后视频帧数、分辨率、首帧图和 metadata。
- 在 H20 CUDA 上加载 Wan2.2 VAE 做 roundtrip。
- 权重到齐后，用本地 `--model_paths` 启动 17 帧、单卡、8 样本 LoRA 最小训练。

本阶段是工程链路冒烟，不评估最终人像生成质量。

## 适用环境

- 机器：AutoDL H20
- GPU：NVIDIA H20，约 98GB 显存
- 远端工作目录：`/root/autodl-tmp/SFT_Portrait`
- Python 环境：`/root/autodl-tmp/venvs/wan-sft`
- DiffSynth-Studio：`/root/autodl-tmp/SFT_Portrait/DiffSynth-Studio`
- 测试数据：`/root/autodl-tmp/datasets/HQ-VSR.zip`

不要把 SSH 密码写入文档或 Git 仓库。

## 前置条件

系统依赖：

```bash
apt-get update
apt-get install -y python3 python3-venv python3-pip ffmpeg git git-lfs libgl1 libglib2.0-0
```

Python 和 PyTorch：

```bash
python3 -m venv /root/autodl-tmp/venvs/wan-sft
source /root/autodl-tmp/venvs/wan-sft/bin/activate
pip install -U pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install librosa soundfile
```

DiffSynth-Studio：

```bash
cd /root/autodl-tmp/SFT_Portrait
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
git checkout bf5faf6
cd ..
pip install -e DiffSynth-Studio
```

GPU 检查：

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))
print(torch.cuda.is_bf16_supported())
PY
```

本次实测 H20 输出为 CUDA 可用、设备 `NVIDIA H20`、capability `(9, 0)`、bf16 可用。

## AutoDL 下载加速

按 AutoDL 文档，下载 GitHub/Hugging Face 资源前执行：

```bash
source /etc/network_turbo
```

注意不要同时叠加多个代理策略。实测 `hf-mirror.com` 叠加 AutoDL 代理下载 Wan2.2 大文件时出现过 TLS handshake timeout；更稳妥的是 `source /etc/network_turbo` 后直接使用官方 Hugging Face endpoint。

## 数据准备

抽取 8 条 HQ-VSR 样本：

```bash
cd /root/autodl-tmp/SFT_Portrait
mkdir -p data/raw/hq_vsr_sample
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

zip_path = Path('/root/autodl-tmp/datasets/HQ-VSR.zip')
out_dir = Path('data/raw/hq_vsr_sample')
out_dir.mkdir(parents=True, exist_ok=True)
with ZipFile(zip_path) as zf:
    names = [n for n in zf.namelist() if n.lower().endswith('.mp4')][:8]
    for name in names:
        target = out_dir / Path(name).name
        if not target.exists():
            target.write_bytes(zf.read(name))
print(len(names), 'videos')
PY
```

生成测试 metadata：

```bash
python - <<'PY'
import json
from pathlib import Path

videos = sorted(Path('data/raw/hq_vsr_sample').glob('*.mp4'))
rows = [
    {
        'video': str(video),
        'image': '',
        'id': index,
        'caption': '人物保持手机真实风质感，自然轻微转头，眨眼，表情稳定。',
    }
    for index, video in enumerate(videos)
]
Path('data/raw/hq_vsr_sample_metadata.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))
print(len(rows))
PY
```

执行预处理：

```bash
python scripts/prepare_data.py \
  --metadata data/raw/hq_vsr_sample_metadata.json \
  --output-dir data/processed_h20_debug \
  --limit 8 \
  --overwrite
```

结构验证：

```bash
python scripts/verify_data.py \
  --metadata data/processed_h20_debug/metadata.jsonl \
  --base-dir data/processed_h20_debug \
  --preview-dir data/processed_h20_debug/verify \
  --sample-count 3
```

本次实测结果：8 条样本全部保留，均为 `768x512`、24fps、73 帧，`failures=[]`。

## Wan2.2 权重下载

`/root/autodl-tmp` 只有 50GB，完整 Wan2.2-TI2V-5B 权重加 Python 环境会非常接近满盘。建议：

- VAE、DiT 放在 `models/Wan2.2-TI2V-5B/`。
- T5 放在 `/root/wan22_spill/`，然后软链接回 checkpoint 目录。

实测 `hf download` 对大文件的 incomplete 缓存不如 `wget -c` 稳定；大文件推荐直接用 `wget -c` 访问 `hf-mirror.com`，不要 `source /etc/network_turbo`。

先下载 VAE、tokenizer 和配置：

```bash
cd /root/autodl-tmp/SFT_Portrait
source /root/autodl-tmp/venvs/wan-sft/bin/activate
unset HF_ENDPOINT

hf download Wan-AI/Wan2.2-TI2V-5B \
  Wan2.2_VAE.pth config.json configuration.json diffusion_pytorch_model.safetensors.index.json \
  google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json google/umt5-xxl/special_tokens_map.json \
  --local-dir models/Wan2.2-TI2V-5B
```

下载 T5 到 root 分区：

```bash
mkdir -p /root/wan22_spill
cd /root/wan22_spill
wget -c --tries=0 --timeout=30 --read-timeout=30 --progress=dot:giga \
  -O models_t5_umt5-xxl-enc-bf16.pth \
  https://hf-mirror.com/Wan-AI/Wan2.2-TI2V-5B/resolve/main/models_t5_umt5-xxl-enc-bf16.pth

cd /root/autodl-tmp/SFT_Portrait
ln -sf /root/wan22_spill/models_t5_umt5-xxl-enc-bf16.pth \
  models/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth
```

下载 DiT shards：

```bash
cd /root/autodl-tmp/SFT_Portrait/models/Wan2.2-TI2V-5B
for f in \
  diffusion_pytorch_model-00001-of-00003.safetensors \
  diffusion_pytorch_model-00002-of-00003.safetensors \
  diffusion_pytorch_model-00003-of-00003.safetensors; do
  wget -c --tries=0 --timeout=30 --read-timeout=30 --progress=dot:giga \
    -O "$f" \
    "https://hf-mirror.com/Wan-AI/Wan2.2-TI2V-5B/resolve/main/$f"
done
cd /root/autodl-tmp/SFT_Portrait
```

检查模型路径：

```bash
python scripts/resolve_wan22_model_paths.py models/Wan2.2-TI2V-5B
```

应输出一个 JSON list，第一项是 DiT shard list，第二项是 T5，第三项是 VAE。

## 模型检查

VAE CUDA roundtrip：

```bash
python scripts/verify_data.py \
  --metadata data/processed_h20_debug/metadata.jsonl \
  --base-dir data/processed_h20_debug \
  --preview-dir data/processed_h20_debug/verify_model \
  --sample-count 1 \
  --run-model-checks \
  --require-model-checks \
  --model-path models/Wan2.2-TI2V-5B \
  --device cuda \
  --model-check-frames 9 \
  --tiled
```

本次实测 VAE 检查通过，`vae_latent_shape` 为 `[1, 48, 3, 32, 48]`，输出视频为 `data/processed_h20_debug/verify_model/vae_roundtrip.mp4`。T5 检查会在 T5 文件下载完成后自动进入，否则显示 `text encoder file not found`。

## 最小训练

权重到齐后启动 8 样本、73 帧、单卡 LoRA 训练：

```bash
bash scripts/run_debug_h20.sh
```

可覆盖参数：

```bash
NUM_FRAMES=49 SAVE_STEPS=4 OUTPUT_DIR=outputs/debug_h20_rank32_f49 bash scripts/run_debug_h20.sh
```

脚本关键点：

- 使用 `scripts/resolve_wan22_model_paths.py` 生成 DiffSynth `--model_paths`，不使用 `--model_id_with_origin_paths`，避免训练阶段重复下载。
- 默认 `CUDA_VISIBLE_DEVICES=0`，`accelerate --num_processes 1`。
- 默认 `NUM_FRAMES=73`，已在 H20 上通过 8 样本冒烟训练；如需快速定位问题可临时降到 17 或 49。
- LoRA target modules 为 `q,k,v,o,ffn.0,ffn.2`，rank 32。

## Loss 与 Timestep 核查

当前 DiffSynth-Studio commit `bf5faf6` 中：

- Wan SFT 训练入口调用 `FlowMatchSFTLoss`。
- 没有切换 epsilon prediction。
- `FlowMatchScheduler.set_timesteps_wan()` 默认 `shift=5`。
- `FlowMatchSFTLoss` 当前用 `torch.randint()` 在 scheduler timesteps index 上采样，不是 logit-normal。

因此本阶段保持内置 flow matching loss，但需要在正式训练前决定是否 patch timestep sampling 为 logit-normal，或确认 Wan 官方 5B 训练就是 shift sampling 且 DiffSynth 的 `shift=5` 对齐。

## 期望输出

- `pytest -q` 通过。
- `verify_data.py` 结构验证 `failures=[]`。
- VAE 检查 `model_checks.status="ok"`。
- 最小训练日志写入 `logs/debug_h20_rank32_*.log`。
- LoRA checkpoint 写入 `outputs/debug_h20_rank32/`。

本次实测：

- `NUM_FRAMES=17` 通过，保存 `step-2/4/6/8.safetensors`。
- `NUM_FRAMES=49` 通过，保存 `step-4/8.safetensors`。
- `NUM_FRAMES=73` 通过，保存 `step-4/8.safetensors`。
- 每个 LoRA checkpoint 约 154MB。

## 失败排查

- 下载超时：不要重复同一个失败命令；小文件可用 `source /etc/network_turbo` + `hf download`，大文件优先用 `wget -c` 直连 `hf-mirror.com`。
- 磁盘不足：用 `df -h /root /root/autodl-tmp`，把 T5 放到 `/root/wan22_spill` 并软链接。
- `resolve_wan22_model_paths.py` 报缺文件：说明 DiT/T5/VAE 未全部到齐，先不要启动训练。
- `verify_data.py` 报帧数不足：确认使用了包含 `tpad=stop_mode=clone` 的新版 `prepare_data.py`，重新生成 `data/processed_h20_debug`。
- T5 tokenizer 下载失败：确认 `models/Wan2.2-TI2V-5B/google/umt5-xxl/` 下有 tokenizer 文件。
- CUDA OOM：先保持 `NUM_FRAMES=17`，再逐步提高到 49/73。

## 下一步

H20 上已经完成 73 帧训练链路冒烟。下一步应迁移到内网 B200：复用同一套 `prepare_data.py`、`verify_data.py`、`resolve_wan22_model_paths.py` 和 `run_smoke_b200.sh`，先跑 120 条样本，再根据正式数据量调整 `dataset_repeat`、总步数和保存间隔。
