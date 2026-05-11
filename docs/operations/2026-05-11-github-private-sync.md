# GitHub Private Sync Operation Guide

## 目标

把本项目实现代码上传到 GitHub private 仓库，供内网 B200 环境通过 GitHub 拉取。

本阶段只同步源码、配置、测试和操作文档，不同步模型权重、训练输出、处理后数据或 DiffSynth-Studio checkout。

## 仓库

- GitHub owner: `Zonghui-Liu0128`
- Repository: `SFT_Portrait`
- Visibility: `private`
- Remote URL: `https://github.com/Zonghui-Liu0128/SFT_Portrait.git`

## 上传范围

应包含：

- `AGENTS.md`
- `Wan2.2-TI2V-5B Portrait LivePhoto LoRA SFT — Pipeline 冒烟测试.md`
- `configs/`
- `scripts/`
- `tests/`
- `docs/operations/`
- `pytest.ini`
- `.gitignore`

不应包含：

- `DiffSynth-Studio/`
- `data/processed/`
- `data/raw/`
- `models/`
- `outputs/`
- `logs/`
- `__pycache__/`
- `.pytest_cache/`

这些排除项由 `.gitignore` 管理。

## 内网 B200 拉取

```bash
git clone https://github.com/Zonghui-Liu0128/SFT_Portrait.git
cd SFT_Portrait
```

如果内网不能直连 GitHub，需要先通过公司允许的镜像、跳板或离线 bundle 方式同步仓库。

## 内网首次准备

拉取项目后，先拉 DiffSynth-Studio：

```bash
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
git checkout bf5faf6
cd ..
```

然后按照 `docs/operations/2026-05-11-local-data-smoke.md` 和 README 中的 Section 1-4 继续准备环境、模型和数据。

## 验证命令

在源码仓库根目录执行：

```bash
pytest -q
bash -n scripts/run_debug_a800.sh
bash -n scripts/run_smoke_b200.sh
```

如果已经有 `data/processed/metadata.jsonl`，再执行：

```bash
python scripts/verify_data.py \
  --metadata data/processed/metadata.jsonl \
  --base-dir data/processed \
  --preview-dir data/processed/verify \
  --sample-count 3
```

## GPU 阶段提醒

- 模型权重不要提交到 GitHub；放在内网机器的 `models/Wan2.2-TI2V-5B/`。
- 真正训练前先运行 `scripts/verify_data.py --run-model-checks`。
- Loss 保持 DiffSynth-Studio 内置 `FlowMatchSFTLoss`，不要切换 epsilon prediction。
- 当前记录的 DiffSynth Wan shift 默认值为 `5`；正式训练前若拿到 Wan 官方配置，需要再次核对。
