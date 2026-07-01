# Portrait SFT H20 Debug Plan

## 目标

在 AutoDL H20 上完成 Portrait LivePhoto LoRA SFT pipeline 的端到端冒烟验证，并把通过验证的源码、测试和操作文档发布到新的 GitHub private 仓库。数据、模型、训练输出和 DiffSynth-Studio checkout 不提交。

## 阶段

| 阶段 | 状态 | 内容 |
| --- | --- | --- |
| 1 | complete | 恢复本地与 H20 远端状态，确认模型下载、磁盘和 GPU 状态 |
| 2 | complete | 同步最新本地代码到 H20，重新运行单元测试和数据结构验证 |
| 3 | complete | 在 H20 上做模型检查或最小训练验证，记录限制和结果 |
| 4 | complete | 写入 `docs/operations/` H20 操作指导 |
| 5 | complete | 本地验证、创建新的 GitHub private 仓库、提交并推送 |

## 约束

- 每完成可复用阶段必须写操作文档。
- Loss 保持 DiffSynth-Studio 内置 flow matching；不切 epsilon prediction。
- Timestep 采样优先与 DiffSynth/Wan 官方默认对齐，重点核查 shift/logit-normal 行为。
- 不提交 `data/`、`models/`、`outputs/`、`logs/`、`DiffSynth-Studio/`。
- 不在文档或最终回复中泄露 SSH 密码。
