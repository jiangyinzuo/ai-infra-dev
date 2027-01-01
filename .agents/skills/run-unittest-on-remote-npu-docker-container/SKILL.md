---
name: run-unittest-on-remote-npu-docker-container
description: 用远程 NPU Docker 容器同步 worktree、确认/安装 vllm-ascend 并运行单元测试。
---

远程服务器为公共机器，Docker 容器为私有环境；远程登录和命令执行统一使用 `ssh2`（封装了目标路由和环境变量，用户固定为 `jiangyinzuo`）。

顶层统一 CLI `python3 ~/ai-infra-dev` 覆盖全部同步与容器管理操作，必要时可加 `--help` 查看子命令：
- `repo-update`（仓库同步与 worktree 离线同步）
- `containers` / `images`（容器与镜像管理）
- `vllm-ascend` / `vllm-dev`（安装与单机服务）

## 执行步骤

### 1. 准备本地改动并确认 `ai-infra-dev` 同步

远程命令会校验本机与远端 `ai-infra-dev` 是否处于同一 commit；若提示 commit 不一致，先将 `ai-infra-dev` 推到 `origin`，再执行：
```bash
python3 ~/ai-infra-dev repo-update dev-env --host <hostname>
```

### 2. 同步 worktree 到远端服务器
`--worktree` 只填 `code/vllm-ascend-workspace/` 下的**目录名**（如 `vllm-ascend-p-dcp-d-hisparse-v2`）：
- **远端尚无该 worktree**（首次同步）：
```bash
python3 ~/ai-infra-dev repo-update vllm-ascend-worktree --host <hostname> --worktree <worktree_name>
```
- **远端已存在该 worktree**：
- 交互式终端（会展示最近 5 条 commit 并等待 `[y/N]` 确认，备份旧 HEAD 后覆盖）：
```bash
python3 ~/ai-infra-dev repo-update vllm-ascend-worktree --host <hostname> --worktree <worktree_name> --force
```
- 非交互式 / Agent 执行（`--force` 无 TTY 会自动取消，改用 `--replace-head`，传入远端与本机的 40 位完整 SHA）：
```bash
ssh2 jiangyinzuo@<hostname> "git -C /home/jiangyinzuo/ai-infra-dev/code/vllm-ascend-workspace/<worktree_name> rev-parse HEAD"
python3 ~/ai-infra-dev repo-update vllm-ascend-worktree \
  --host <hostname> --worktree <worktree_name> \
  --replace-head <REMOTE_SHA> <LOCAL_SHA>
```

### 3. 查找（或创建）目标 Docker 容器
所有测试都在容器内执行。先查看属于自己的容器：
```bash
python3 ~/ai-infra-dev containers ls --host <hostname>
```
若仅需只读查看且 `ai-infra-dev` 尚未同步，可直接通过 `ssh2` 查询：
```bash
ssh2 jiangyinzuo@<hostname> "python3 /home/jiangyinzuo/ai-infra-dev containers ls"
```

若没有可用容器，用以下子命令管理容器或镜像：
- `python3 ~/ai-infra-dev containers create --host <hostname>`（创建容器）
- `python3 ~/ai-infra-dev containers recover-and-start --host <hostname>`（恢复并启动已有容器）
- `python3 ~/ai-infra-dev images`（管理镜像）

### 4. 检查并在需要时安装 `vllm-ascend`（及测试依赖）
先检查容器内当前导入的 `vllm_ascend` 路径和 `pytest` 是否就绪：
```bash
ssh2 jiangyinzuo@<hostname> "docker exec <container> python3 -c 'import vllm_ascend, pytest; print(vllm_ascend.__file__, pytest.__version__)'"
```
- **如果 `vllm_ascend.__file__` 已指向 `/home/jiangyinzuo/ai-infra-dev/code/vllm-ascend-workspace/<worktree_name>/...`**：无需重装，直接跳到第 5 步。
- **如果未指向目标 worktree（或新容器未安装）**：执行安装（此处 `--worktree` 填**容器内完整路径**；纯 Python 单元测试不需 `--compile-ops`，涉及 C++/AscendC 算子变动或首次构建时再加 `--compile-ops`）：
```bash
python3 ~/ai-infra-dev vllm-ascend install \
  --host <hostname> \
  --container <container> \
  --worktree /home/jiangyinzuo/ai-infra-dev/code/vllm-ascend-workspace/<worktree_name>
```
- **如果容器缺少 `pytest` 等测试依赖**：
```bash
python3 ~/ai-infra-dev vllm-dev install --host <hostname> --container <container>
```

### 5. 在容器内运行单元测试
CPU 单元测试需设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`（避免触发 NPU 设备初始化）：
```bash
ssh2 jiangyinzuo@<hostname> "docker exec -w /home/jiangyinzuo/ai-infra-dev/code/vllm-ascend-workspace/<worktree_name> <container> env TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv <test_path>"
```
（例如 `<test_path>` 可填 `tests/ut/kv_offload/mooncake_v2/test_pull_worker.py` 等单个或多个测试文件。）
