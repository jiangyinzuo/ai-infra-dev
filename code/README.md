## 更新 vLLM 与 vLLM-Ascend 源码

从任意目录执行，需 Python 3.9 或更高版本和 Git：

```bash
python3 ~/ai-infra-dev/code/dev repo-update all
```

只更新 `vllm-ascend-workspace/vllm-ascend` 时，将 `all` 换成 `vllm-ascend`。

有 `--host` 时更新目标服务器。服务器须已有 `~/ai-infra-dev` Git 仓库。默认从本机推送缓存的 `origin/main` 和该提交可达的 annotated tag。`all` 还会传输 Ascend 指定的 vLLM 提交并对齐远端 worktree。加 `--pull-from-github` 时由目标服务器从 GitHub 更新。

```bash
python3 ~/ai-infra-dev/code/dev repo-update all --host suzhou-a3-130
python3 ~/ai-infra-dev/code/dev repo-update vllm-ascend --host suzhou-a3-130 --pull-from-github
```

以下路径相对本 README 所在的 `code/` 目录：

| 路径 | 操作 |
|---|---|
| `vllm-workspace/vllm` | 首次克隆 vLLM，后续仅 fast-forward 更新 `main` |
| `vllm-ascend-workspace/vllm-ascend` | 首次克隆 vLLM-Ascend，后续仅 fast-forward 更新 `main` |
| `vllm-ascend-workspace/vllm` | 创建或对齐 vLLM worktree，保持 detached HEAD，版本取自 `vllm-ascend-workspace/vllm-ascend/.github/vllm-main-verified.commit` |

拉取、推送和 worktree 对齐命令会在执行前打印。

GitHub 拉取模式要求已有主仓库位于 `main`，且 `origin` 指向 GitHub 官方仓库。更新沿用已有 SSH 或 HTTPS 地址，可通过 Git `insteadOf` 重写为镜像。推送模式以本机缓存的 `origin/main` 为来源。目标工作树必须在主线上，且 Git 能安全地快进更新。`all` 管理的 vLLM worktree 必须干净并保持 detached HEAD。

