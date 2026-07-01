# Findings

## 已知环境

- 本地目录：`/Users/zonghuiliu/Documents/Codex/VideoGen/SFT_Portrait`
- H20 远端工作目录：`/root/autodl-tmp/SFT_Portrait`
- H20 数据：`/root/autodl-tmp/datasets/HQ-VSR.zip`
- H20 GPU：NVIDIA H20，约 98GB 显存，CUDA 可用，bf16 可用。
- DiffSynth-Studio 远端 checkout：`bf5faf6`。

## 已验证修复

- `resolve_path()` 需要优先解析项目根目录相对路径，否则 metadata 位于 `data/raw` 时会错误拼成 `data/raw/data/raw/...`。
- `prepare_data.py` 的视频滤镜需要对短片段 clone 最后一帧并 trim 到固定帧数，否则重采样后会出现 70/71 帧，训练 metadata 虽写 73 帧但实际视频不一致。

## 风险

- Wan2.2-TI2V-5B 关键文件约 30GB，H20 机器 `/root/autodl-tmp` 空间紧张，下载源和缓存路径需要控制。
- DiffSynth 训练脚本若使用 `--model_id_with_origin_paths` 可能触发重复下载；H20 脚本应优先使用本地 `--model_paths`。
- GitHub 发布应创建新 private 仓库，不能误把旧 `SFT_Portrait` 仓库当作最终目标。
- H20 使用 `hf-mirror.com` 叠加 AutoDL 代理时出现 TLS handshake timeout；更稳妥的路径是按 AutoDL 文档只 `source /etc/network_turbo` 后访问官方 Hugging Face。

## 代码核查

- DiffSynth `WanTrainingModule` 的 SFT 任务调用 `FlowMatchSFTLoss`，没有 epsilon prediction 分支。
- `FlowMatchSFTLoss` 当前使用 `torch.randint()` 在 scheduler timesteps 上均匀采样 timestep id。
- DiffSynth `FlowMatchScheduler.set_timesteps_wan()` 默认 `shift=5`，与用户提示中 5B 常见 shift 3/5 的范围一致；当前版本不是 logit-normal 采样。
- DiffSynth `ModelConfig.path` 支持 `str | list[str]`，本地 `--model_paths` 可以用 list 聚合 DiT sharded safetensors。

## H20 验证结果

- 结构验证通过：8 条 HQ-VSR 样本均被处理为 `768x512`、24fps、73 帧。
- VAE CUDA roundtrip 通过：`Wan2.2_VAE.pth` 加载为 `wan_video_vae`，9 帧输入得到 latent shape `[1, 48, 3, 32, 48]`，输出 `vae_roundtrip.mp4`。
- T5 embedding 检查通过：shape `[1, 512, 4096]`。
- DiT/T5/VAE 全量本地路径加载通过，H20 LoRA 训练在 17/49/73 帧都跑完 8/8 iteration，并保存 LoRA checkpoint。
