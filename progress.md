# Progress

## 2026-05-11

- 已恢复任务摘要：本地已有数据准备、结构验证、B200 单卡脚本、模型路径解析脚本和测试。
- 本轮先检查本地变更和 H20 远端状态，再决定是否继续下载完整模型或采用更小的模型检查/训练验证路径。
- H20 上 ModelScope 下载仍在运行但很慢，`models/` 约 3.3GB，仅包含少量临时分片；已停止残留 Python 下载进程。
- H20 `/root/autodl-tmp` 约 50GB，总剩余约 32GB；完整 Wan2.2-TI2V-5B 关键文件下载非常接近空间上限，需要清理临时分片并控制缓存路径。
- 已清理 H20 上不完整模型分片，`/root/autodl-tmp` 可用空间恢复到约 36GB。
- 已同步最新脚本/测试/文档到 H20；远端 `pytest -q` 结果为 `18 passed in 0.03s`。
- 已在 H20 对 `data/processed_h20_debug/metadata.jsonl` 运行结构验证：8 条样本均为 `768x512`、24fps、73 帧，`failures=[]`。
- HF 镜像下载 8 个文件时在 7/8 后 TLS handshake timeout，但已得到完整 `Wan2.2_VAE.pth`。
- 已在 H20 上运行 CUDA VAE roundtrip 模型检查，结果 `model_checks.status=ok`，latent shape `[1,48,3,32,48]`；T5 因 text encoder 文件未下载而跳过。
- 新增 `scripts/run_debug_h20.sh`，用于 H20 上 8 样本、73 帧、单卡 LoRA 最小训练；默认通过 `/root/wan22_spill` 软链接 T5，使用本地 `--model_paths`。
- 用 `wget -c` 从 `hf-mirror.com` 完整下载 T5 和 3 个 DiT shard；`hf download` 大文件路径不稳定且会清理 incomplete。
- H20 T5 embedding 检查通过，shape `[1,512,4096]`。
- H20 LoRA 训练通过：17 帧、49 帧、73 帧都完成 8/8 iteration；73 帧输出 `outputs/debug_h20_rank32_f73/step-4.safetensors` 和 `step-8.safetensors`。
- 本地验证通过：`pytest -q` 为 19 passed，三个 shell 脚本 `bash -n` 均通过。
- 已创建新的 GitHub private 仓库 `Zonghui-Liu0128/Wan22-Portrait-LivePhoto-SFT-H20`，提交 `7360074 add h20 portrait smoke pipeline` 已推送到 `main`。
