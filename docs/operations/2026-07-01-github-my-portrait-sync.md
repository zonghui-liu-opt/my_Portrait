# 2026-07-01 GitHub my_Portrait 同步操作

## 目标

在 GitHub 账号 `zonghui-liu-opt` 下创建公开仓库 `my_Portrait`，并将当前本地 `SFT_Portrait` 项目代码同步到该仓库，便于后续在内网 B200/A800 环境拉取、复现、训练和验证。

## 适用环境

- 本机 macOS 开发环境：`/Users/zonghuiliu/Documents/Codex/VideoGen/SFT_Portrait`
- GitHub CLI：已登录 `zonghui-liu-opt`
- 目标 GitHub 仓库：`https://github.com/zonghui-liu-opt/my_Portrait`
- 后续内网 B200/A800 环境：可通过 Git 拉取该仓库后执行项目训练、冒烟和指标可视化脚本

## 前置条件

1. 本地目录是 Git 仓库，且当前分支为 `main`。
2. GitHub CLI 可用：

   ```bash
   gh --version
   ```

3. GitHub CLI 已登录目标账号并具备 `repo` 权限：

   ```bash
   gh auth status
   ```

4. 推送前确认工作区状态：

   ```bash
   git status --short --branch
   git remote -v
   ```

5. 推送前检查是否包含明显大文件或常见敏感凭据：

   ```bash
   find . -path ./.git -prune -o -type f -size +50M -print
   rg -n "(ghp_|gho_|github_pat_|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY)" -S .
   ```

## 命令

创建公开仓库：

```bash
gh repo create zonghui-liu-opt/my_Portrait --public --description "Portrait SFT project" --confirm
```

新增独立远程，避免覆盖已有 `origin` 和 `h20`：

```bash
git remote add my_Portrait https://github.com/zonghui-liu-opt/my_Portrait.git
git remote -v
```

提交当前本地代码和操作文档：

```bash
git add -A
git commit -m "sync portrait project to my_Portrait"
```

本机可执行验证：

```bash
python -m pytest tests/test_run_smoke_b200.py tests/test_diffsynth_training_entry.py tests/test_training_metrics.py tests/test_training_metrics_cli.py tests/test_visualize_training_metrics.py
```

推送到新仓库：

```bash
git push my_Portrait main:main
gh repo view zonghui-liu-opt/my_Portrait --json nameWithOwner,visibility,defaultBranchRef,url
```

内网 B200/A800 拉取验证：

```bash
git clone https://github.com/zonghui-liu-opt/my_Portrait.git
cd my_Portrait
git status --short --branch
```

## 期望输出

- `gh auth status` 显示已登录 `zonghui-liu-opt`，并包含 `repo` scope。
- `gh repo create` 返回 `https://github.com/zonghui-liu-opt/my_Portrait`。
- `git remote -v` 包含：

  ```text
  my_Portrait  https://github.com/zonghui-liu-opt/my_Portrait.git (fetch)
  my_Portrait  https://github.com/zonghui-liu-opt/my_Portrait.git (push)
  ```

- `pytest` 相关测试通过；如果缺少本机依赖，需要记录缺失依赖并在内网 GPU 环境补跑。
- `git push` 成功后，新仓库 `main` 分支包含当前本地提交。
- `gh repo view` 显示仓库为 `PUBLIC`，默认分支为 `main`。

## 失败排查

- `gh auth status` 未登录或账号不正确：执行 `gh auth login`，选择 GitHub.com 和 HTTPS，确认登录账号为 `zonghui-liu-opt`。
- `gh repo create` 提示仓库已存在：执行 `gh repo view zonghui-liu-opt/my_Portrait` 确认仓库地址；如果目标正确，可直接添加远程并推送。
- `git remote add my_Portrait` 提示远程已存在：执行 `git remote get-url my_Portrait`；若地址不一致，先人工确认是否更新远程。
- `git push` 提示 non-fast-forward：说明远程已有提交；先执行 `git fetch my_Portrait` 并检查差异，不要直接强推。
- `pytest` 失败且涉及 GPU、模型权重或 DiffSynth 外部检出：本机记录失败原因，待 B200/A800 环境补跑对应训练或冒烟命令。
- 发现超过 50MB 的文件或敏感凭据匹配：停止提交，先更新 `.gitignore` 或清理文件，再重新检查。

## 下一步

1. 在内网 B200/A800 机器克隆 `zonghui-liu-opt/my_Portrait`。
2. 按已有 `docs/operations/` 文档执行 B200/A800 冒烟训练和 H20/A800 调试流程。
3. 如新增训练、验证、数据处理或指标可视化阶段，继续在 `docs/operations/` 下新增对应日期和阶段名的操作文档。
