# Wan2.2-TI2V-5B Portrait LivePhoto LoRA SFT — Pipeline 冒烟测试

> **目标读者**：本文档面向代码 Agent（GPT-5.5 / Codex）执行。所有命令、路径、超参数均为可直接使用或带明确 TODO 标记的形式。
>  **本阶段目标**：用 120 条 portrait 视频数据在 DiffSynth-Studio 上跑通 Wan2.2-TI2V-5B 的 LoRA (rank=32) 训练 pipeline，**验证可用性而非效果**。

------

## 0. 关键技术参数（先确认，再动手）

### 0.1 Wan2.2-TI2V-5B latent 几何

- **VAE 压缩率**：temporal 4×，spatial 16×16（即 `4x16x16`）
- **DiT patchify**：spatial 2×2（temporal 不 patchify，或按 config 确认）
- **总下采样**：spatial 32×，temporal 4×

### 0.2 当前数据的 latent shape 表

数据全部为 73 帧。Wan VAE 时序压缩公式：`T_lat = (T - 1) / 4 + 1 = (73-1)/4 + 1 = 19`

| 像素分辨率 (W×H) | VAE Latent (W×H, C=16) | DiT Token grid (W×H) | 单帧 token 数 | 19 帧总 token 数 | 样本数 |
| ---------------- | ---------------------- | -------------------- | ------------- | ---------------- | ------ |
| 512×768          | 32×48                  | 16×24                | 384           | 7296             | 50     |
| 768×512          | 48×32                  | 24×16                | 384           | 7296             | 17     |
| 720×544          | 45×34                  | ⚠ 非偶数             | —             | —                | 15     |
| 624×624          | 39×39                  | ⚠ 非偶数             | —             | —                | 8      |
| 544×720          | 34×45                  | ⚠ 非偶数             | —             | —                | 6      |
| 736×528          | 46×33                  | ⚠ 非偶数             | —             | —                | 4      |
| 688×560          | 43×35                  | ⚠ 非偶数             | —             | —                | 4      |
| 其它             | —                      | —                    | —             | —                | 16     |

⚠ **必须做的预处理**：DiT 需要 latent 的 H/W 都是偶数（因为 2× patchify）。**很多源分辨率不满足**。冒烟阶段最简单的做法是 **center-crop或在外圈padding黑边但仍尽可能保证有效数据的视频在中央**, 尽可能多地保留中间人像相关的分辨率

- [帮我想想] 如何进行数据预处理能尽可能多利用我的数据并且不要误导模型学坏了(例如resize就容易学坏了)

### 0.3 冒烟阶段的桶策略（简化版）

为了减少 bug 面，**冒烟阶段只用 2 个桶**：

- **Bucket A（竖屏，主力）**：512×768，使用 50（原生）+ 6（544×720 resize）+ 3（464×832 center-crop）+ 1（576×672 pad-then-crop）= **60 条**
- **Bucket B（横屏）**：768×512，使用 17（原生）+ 部分横屏数据 resize 到此 = **约 30–40 条**
- 剩余方形/非常规比例样本：**冒烟阶段直接丢弃**（约 10–20 条），等 Phase 1 再加回来

> Phase 1 起再启用多桶 sampler（建议 3 个桶：512×768 / 768×512 / 624×624）。

------

## 1. 环境准备

### 1.1 硬件假设

- 主环境：**4× B200（192GB HBM each）**
- 调试环境：AutoDL **1× A800 80GB**（用于跑通代码）,有需要的时候跟我说我会去租一个实例
- CUDA 12.4+，驱动 ≥ 550

### 1.2 软件依赖 (参考https://github.com/modelscope/DiffSynth-Studio)

```bash
# 创建 conda 环境
conda create -n wan-sft python=3.10 -y
conda activate wan-sft

# PyTorch（B200 需要 cu124 及以上）
pip install torch==2.4.* torchvision --index-url https://download.pytorch.org/whl/cu124

# DiffSynth-Studio
git clone https://github.com/modelscope/DiffSynth-Studio.git
cd DiffSynth-Studio
pip install -e .

# 训练相关
TODO

# 评估相关
TODO
```

### 1.3 下载 Wan2.2-TI2V-5B 权重

- [帮我想想] 本机是MacBook, 可以租用AutoDL A800, 应该如何进行测试比较贴近真实的内网B200环境, 不要下载无用的权重浪费时间和存储

```bash
# 使用 modelscope 下载（国内速度更快）
pip install modelscope
python -c "from modelscope import snapshot_download; \
           snapshot_download('Wan-AI/Wan2.2-TI2V-5B', \
           cache_dir='./models/Wan2.2-TI2V-5B')"
```

> **TODO[Agent]**：执行后请打印模型目录结构，确认包含：DiT 权重、VAE 权重、T5 text encoder、tokenizer、`config.json`。把 `config.json` 中 `patch_size`、`in_channels`、`num_layers` 三项贴回 README 供后续核对。

------

## 2. 数据准备

metadata.json文件内容如下:

`[

 {

  "video": "/path/to/dataset/人像分类/video/V23/大头照/0000_dp0.mp4",

  "image": "/path/to/dataset/人像分类/大头照/02.jpg",

  "match_ssim": 0.9463,

  "match_hamming": 2,

  "id": 0,

  "conversations": [

   {

​    "from": "gpt",

​    "value": ""

   },

   {

​    "from": "infer",

​    "value": "青年站于阳光洒落的林间，微风轻拂她的发丝与衣角，光影间树叶轻轻摇曳，营造出一种宁静、温暖的氛围。"

   }

  ]

 },

 ]`

- 其中value是含动作引导的prompt

### 2.2 预处理脚本 `scripts/prepare_data.py`

- 实现数据预处理(包括center crop和padding等)
- 生成metadata_prepare.jsonl文件

### 2.3 `metadata.jsonl` 格式

每行一个 JSON：

```json
{"video": "processed/512x768/0001.mp4", "image": "source_images/0001.png", "caption": "mobile portrait live photo style, 半身人像，年轻女性，黑色长直发，居家暖光，米色墙面背景。轻微眨眼两次，嘴角缓慢上扬形成微笑，头部向左轻倾。", "resolution": "512x768", "num_frames": 73, "fps": 24}
```

### 2.4 Caption 注入触发词 (option, 思考一下有没有必要)

所有 caption 前缀统一加：

```
mobile portrait live photo style, 
```

冒烟阶段不区分动静态强度，原 caption 直接拼接即可。

### 2.5 验证脚本 `scripts/verify_data.py`

跑完预处理后必须输出：

- 每个样本经过数据预处理后的分辨率
- 对其中1~3条数据进行测试:  VAE encode → decode → 保存对比 mp4，肉眼确认 VAE pipeline 正常
- 抽 1 条做 T5 encode，打印 embedding shape
- 注: 测试数据本地MacBook使用/Users/zonghuiliu/Downloads/HQ-VSR/__jqamhpbE4_11_16to287.mp4

------

## 3. 训练配置

### 3.1 LoRA 配置 [帮我想想是否合理]

```yaml
# configs/lora_smoke.yaml
lora:
  rank: 32
  alpha: 32                    # alpha/rank = 1，保守起步,之后再做消融实验
  dropout: 0.1                 # 小数据集偏大一点,
  target_modules:
    # DiT self-attention
    - "blocks.*.self_attn.q"
    - "blocks.*.self_attn.k"
    - "blocks.*.self_attn.v"
    - "blocks.*.self_attn.o"
    # DiT cross-attention (重要：prompt-following)
    - "blocks.*.cross_attn.q"
    - "blocks.*.cross_attn.k"
    - "blocks.*.cross_attn.v"
    - "blocks.*.cross_attn.o"
    # FFN [帮我想想]Claude说建议加：FFN 的 gate/up/down（或 fc1/fc2，取决于实现）。会增加 ~50% 参数，但对风格类微调收益明显。
    - "blocks.*.ffn.0"           # 或 ffn.fc1，依实际代码命名
    - "blocks.*.ffn.2"           # 或 ffn.fc2
  exclude_modules:
    - "*norm*"
    - "*embed*"
    - "patch_embedding*"
    - "head*"
    - "time_*"
```

> **TODO[Agent]**：实际 module 名需 `print(model)` 后核对再填。把最终采用的 module 名列表写回本 README 的"实施记录"章节。

### 3.2 训练超参 `configs/train_smoke.yaml` [帮我想想是否合理]

```yaml
model:
  pretrained_path: "./models/Wan2.2-TI2V-5B"
  dtype: bfloat16

data:
  metadata: "data/processed/metadata.jsonl"
  buckets:
    - {width: 512, height: 768, num_frames: 73}
    - {width: 768, height: 512, num_frames: 73}
  num_workers: 4

train:
  output_dir: "outputs/smoke_rank32"
  total_steps: 1000              # 冒烟测试足够
  save_every: 200
  log_every: 10
  
  per_gpu_batch_size: 1
  grad_accum_steps: 4            # effective batch = 1 * 4 * 4gpus = 16
  
  optimizer:
    type: AdamW
    lr: 1.0e-4
    betas: [0.9, 0.95]
    weight_decay: 0.01
    eps: 1.0e-8
  
  scheduler:
    type: constant_with_warmup
    warmup_steps: 100
  
  precision: bf16
  gradient_checkpointing: true
  
  # Flow matching 配置（务必与 Wan2.2-TI2V-5B 官方一致）
  flow_matching:
    loss: "FlowMatchSFTLoss"
    prediction_target: "noise - sample" # 不切回 epsilon prediction
    timestep_sampling: "wan_shift"
    shift: 5.0                          # 当前 DiffSynth Wan 默认值，来源见 10.3
    note: "DiffSynth 当前训练入口不暴露 logit-normal；先 follow 官方 Wan shifted scheduler。"
  
  # 首帧条件
  first_frame:
    enabled: true
    drop_prob: 0.0                       # 冒烟阶段不做 CFG dropout

ema:
  enabled: false                         # 冒烟阶段先关，省显存

logging:
  wandb_project: "wan22-portrait-lora"
  wandb_run_name: "smoke_rank32_120clips"
```

> **TODO[Agent]**：当前 DiffSynth 版本中 Wan scheduler 默认 `shift=5`。如果后续在 Wan 官方 repo / 模型配置中确认 5B SFT 训练应使用 `shift=3` 或 logit-normal，需要先改 DiffSynth scheduler/训练入口并做 A/B 冒烟，不要只看训练 loss。

### 3.3 Loss

冒烟阶段**只使用 DiffSynth-Studio 内置 `FlowMatchSFTLoss` 主 loss**，不加首帧重建/人脸加权等增强项，也**不切回 epsilon prediction**。这些是 Phase 1 之后才开启的优化。

------

## 4. 训练执行

### 4.1 单机 4 卡 B200 启动命令

```bash
# 已确认当前 DiffSynth-Studio 入口：
#   DiffSynth-Studio/examples/wanvideo/model_training/train.py
# 本项目提供可执行包装：
#   scripts/run_smoke_b200.sh

accelerate launch \
  --num_processes 4 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  DiffSynth-Studio/examples/wanvideo/model_training/train.py \
  --dataset_base_path data/processed \
  --dataset_metadata_path data/processed/metadata.csv \
  --data_file_keys video \
  --num_frames 73 \
  --dataset_repeat 34 \
  --dataset_num_workers 4 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --num_epochs 1 \
  --save_steps 200 \
  --gradient_accumulation_steps 4 \
  --use_gradient_checkpointing \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "outputs/smoke_rank32" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "input_image" \
  2>&1 | tee logs/smoke_rank32_$(date +%Y%m%d_%H%M%S).log
```

### 4.2 A800 调试启动命令（降配）

```bash
# 单卡 A800 80GB，缩小到 480×832 / 49 frame，仅用于跑通
accelerate launch \
  --num_processes 1 \
  --mixed_precision bf16 \
  DiffSynth-Studio/examples/wanvideo/model_training/train.py \
  --dataset_base_path data/processed \
  --dataset_metadata_path data/processed/metadata.csv \
  --data_file_keys video \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 1 \
  --dataset_num_workers 2 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --num_epochs 1 \
  --save_steps 50 \
  --gradient_accumulation_steps 2 \
  --use_gradient_checkpointing \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "outputs/debug_a800_rank32" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "input_image"
```

需另准备 `configs/train_smoke_debug.yaml`：把分辨率改 480×832、num_frames=49、total_steps=100、grad_accum_steps=2。

### 4.3 显存预估（B200 / bf16 / rank=32 / GC=on）

| 配置                     | 单卡显存（粗估） |
| ------------------------ | ---------------- |
| 512×768, 73 frames, bs=1 | ≈ 55–70 GB       |
| 768×512, 73 frames, bs=1 | ≈ 55–70 GB       |

实际跑前 50 步后用 `nvidia-smi` 监控并回填本表。

------

## 5. 推理与验证脚本

### 5.1 `scripts/infer_lora.py`

输入：一张静图 + 一段 prompt + LoRA ckpt → 输出 73 帧 mp4。

要点：

- 加载 base Wan2.2-TI2V-5B
- 加载 LoRA 权重（PEFT 格式）
- 推理时 LoRA scale 默认 1.0，提供 CLI 参数可调（0.0 / 0.5 / 1.0 三档对比）
- 采样步数 30，CFG scale 5.0（按 Wan 官方推荐）
- **shift 值必须与训练一致**

### 5.2 冒烟阶段验收清单

训练完成（1000 步）后，跑 `scripts/infer_lora.py` 对 5 张训练集内静图 + 3 张训练集外静图各生成 1 个视频，肉眼检查：

| 检查项           | 通过标准                                            |
| ---------------- | --------------------------------------------------- |
| Pipeline 跑通    | ✅ 训练无 NaN，无 OOM，checkpoint 保存正常           |
| Loss 单调下降    | ✅ 1000 步内从初始值下降 ≥ 30%                       |
| 推理可加载 LoRA  | ✅ 无 key mismatch 警告，能输出 mp4                  |
| 训练集内首帧保真 | ✅ 生成视频第 1 帧与输入静图视觉一致（不要求像素级） |
| 时序连续         | ✅ 无明显跳帧/闪烁/帧丢失                            |
| 风格匹配         | ✅ 输出视频整体符合"手机真实风"                      |

**注意**：冒烟阶段**不要求**泛化能力（120 条数据训不出泛化），训练集外样本可能效果差，这是正常的。

------

## 6. 评估（轻量版，冒烟阶段）

不做完整自动评估，仅跑：

```bash
python scripts/eval_smoke.py \
  --ckpt outputs/smoke_rank32/checkpoint-1000 \
  --eval_set data/eval_smoke/ \
  --output_dir outputs/smoke_rank32/eval
```

输出：

- 每个生成视频的 **首帧 ID similarity**（ArcFace, vs 输入静图）
- 每个生成视频的 **首末帧 ID similarity**
- 每个生成视频的 **光流均值**（RAFT 或 opencv farneback 简化版）

期望：ID similarity ≥ 0.85（首帧 vs 输入），≥ 0.70（首末帧）。光流均值落在合理区间（非 0、非爆炸）。

------

## 7. 目录结构总览

```
project/
├── README.md                           # 本文档
├── configs/
│   ├── lora_smoke.yaml
│   ├── train_smoke.yaml
│   └── train_smoke_debug.yaml         # A800 用
├── scripts/
│   ├── prepare_data.py
│   ├── verify_data.py
│   ├── infer_lora.py
│   └── eval_smoke.py
├── data/
│   ├── raw/                           # 原始 120 mp4
│   ├── source_images/
│   ├── captions/
│   └── processed/                     # prepare_data.py 输出
├── models/
│   └── Wan2.2-TI2V-5B/
├── outputs/
│   └── smoke_rank32/
├── logs/
└── DiffSynth-Studio/                  # git clone 的训练框架
```

------

## 8. 实施步骤（Agent 执行顺序）

请按以下顺序执行，每完成一步在末尾"实施记录"章节打勾并贴出关键输出：

1. **[ ]** 建环境（Section 1.2）：Mac 本机只做脚本/数据结构测试；CUDA 训练环境待 A800/B200 执行
2. **[ ]** 下模型（Section 1.3）+ 打印 config.json 关键字段
3. **[ ]** `print(model)` 后核对 LoRA target_modules 名称，修正 `lora_smoke.yaml`：已按 DiffSynth 官方 TI2V-5B LoRA 示例先填 `q,k,v,o,ffn.0,ffn.2`，待 GPU 载模后打印 trainable 参数复核
4. **[x]** 核对 DiffSynth 当前 Wan shift 值，修正 `train_smoke.yaml`：见 10.3；官方 Wan 原始训练 config 仍需 GPU 阶段二次核对
5. **[x]** 实现并运行 `scripts/prepare_data.py`
6. **[ ]** 运行 `scripts/verify_data.py`，确认 VAE 编解码回放正常：本机结构检查已通过；VAE/T5 检查待 CUDA + 权重
7. **[ ]** A800 上跑 100 步 debug 训练（Section 4.2），确认无 bug
8. **[ ]** B200 4 卡跑 1000 步正式冒烟训练（Section 4.1）
9. **[ ]** 跑推理 + 评估，回填 Section 5.2 验收清单
10. **[ ]** 把 loss 曲线、5 个训练集内 case + 3 个集外 case 的生成视频整理到 `outputs/smoke_rank32/report/`

------

## 9. 常见坑（Agent 遇到时查这里）

| 现象                      | 可能原因                                      | 处理                                                         |
| ------------------------- | --------------------------------------------- | ------------------------------------------------------------ |
| Loss 第一步就 NaN         | fp16 而非 bf16 / shift 值错                   | 检查 dtype，核对 shift                                       |
| Loss 一直不降             | LoRA target_modules 名称错误，没被注入        | `print([n for n,p in model.named_parameters() if p.requires_grad])` 检查 |
| OOM                       | gradient_checkpointing 没开 / batch>1         | 开 GC，bs=1                                                  |
| 推理首帧与输入静图差异大  | first_frame conditioning 注入方式与训练不一致 | 对齐 `infer_lora.py` 与训练脚本的 first frame 注入代码       |
| 推理结果几乎不动          | shift 不一致 / 数据普遍静态                   | 核对推理 shift；检查数据光流分布                             |
| LoRA 加载 key mismatch    | PEFT 保存/加载格式不匹配                      | 统一用 `peft.PeftModel.from_pretrained`                      |
| DataLoader 卡死           | num_workers 太大 + decord 冲突                | num_workers 降到 2                                           |
| 多 bucket 下 collate 报错 | 不同 bucket 张量 shape 不一致                 | 使用 bucket-aware sampler，同 batch 内必须同 bucket          |

------

## 10. 实施记录（Agent 边做边填）

### 10.1 模型 config 关键字段

```
patch_size: TODO
in_channels: TODO
num_layers: TODO
num_heads: TODO
hidden_size: TODO
```

### 10.2 实际采用的 LoRA target_modules（修正后）

```
q,k,v,o,ffn.0,ffn.2

来源：
- DiffSynth-Studio/examples/wanvideo/model_training/lora/Wan2.2-TI2V-5B.sh
- configs/lora_smoke.yaml

说明：
- 当前 DiffSynth 通过 PEFT `target_modules` 名称匹配注入 LoRA，不使用 `blocks.*.self_attn.q` 这类完整 glob。
- `alpha` 未暴露 CLI 参数；DiffSynth `add_lora_to_model()` 中 `lora_alpha=None` 时等于 rank。
- LoRA dropout 当前训练入口未暴露，冒烟阶段不额外改框架。
```

### 10.3 官方 shift 值

```
当前 DiffSynth-Studio Wan 默认 shift: 5

来源：
- DiffSynth-Studio/diffsynth/pipelines/wan_video.py: WanVideoPipeline 使用 FlowMatchScheduler("Wan")
- DiffSynth-Studio/diffsynth/diffusion/training_module.py: switch_pipe_to_training_mode() 调用 pipe.scheduler.set_timesteps(1000, training=True)，未显式传 shift
- DiffSynth-Studio/diffsynth/diffusion/flow_match.py: set_timesteps_wan(..., shift=None) 内部默认 `shift = 5 if shift is None else shift`
- DiffSynth-Studio/diffsynth/diffusion/loss.py: FlowMatchSFTLoss 使用 scheduler.add_noise / training_target；target = noise - sample，不是 epsilon prediction

风险记录：
- 这里确认的是 DiffSynth 当前实现与示例，不是 Wan 官方训练配置文件本体。正式 A800/B200 训练前如拿到官方 config，应再次核对 5B 的 shift 是否为 3 或 5。
```

### 10.4 训练资源使用记录

```
B200 单卡显存峰值：TODO GB
单步耗时：TODO s
1000 步总耗时：TODO h
```

### 10.5 冒烟测试结论

```
本机 Mac 结构冒烟：
- DiffSynth-Studio 已拉取，commit bf5faf6（2026-05-09）
- 已实现 scripts/prepare_data.py / scripts/verify_data.py
- 本机样例 /Users/zonghuiliu/Downloads/HQ-VSR/__jqamhpbE4_11_16to287.mp4 已处理为 data/processed/video/768x512/000000.mp4
- 输出视频 ffprobe: 768x512, 24fps, 73 frames
- metadata: data/processed/metadata.jsonl 和 data/processed/metadata.csv 已生成；CSV 给 DiffSynth train.py 使用
- verify_data 结构检查通过，预览图输出到 data/processed/verify/000000_preview.jpg
- VAE encode/decode 与 T5 encode 未在 Mac 执行：需要 CUDA + Wan2.2-TI2V-5B 权重
- A800/B200 训练尚未执行
```

------

## 11. 下阶段预告（不在本文档范围）

冒烟通过后，Phase 1 会扩展：

- 数据扩充到 800–1500 条（A14B 生成 + 过滤 pipeline）
- 加入首帧重建 loss、人脸区域加权 loss
- LoRA rank 消融（16/32/64）
- 建立完整离线评估集

------

**END OF README**

> 提醒 Agent：本文档中所有 `TODO` 标记必须显式回填，不要静默跳过。每完成一个 Section 8 的步骤都要在 PR / commit message 中明确引用本 README 的章节编号。
