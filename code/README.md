## 更新 vLLM 与 vLLM-Ascend 源码

从任意目录执行，需 Python 3.9 或更高版本和 Git：

```bash
python3 ~/ai-infra-dev/code/dev repo update all
```

只更新 `vllm-ascend-workspace/vllm-ascend` 时，将 `all` 换成 `vllm-ascend`。

以下路径相对本 README 所在的 `code/` 目录：

| 路径 | 操作 |
|---|---|
| `vllm-workspace/vllm` | 首次克隆 vLLM，后续仅 fast-forward 更新 `main` |
| `vllm-ascend-workspace/vllm-ascend` | 首次克隆 vLLM-Ascend，后续仅 fast-forward 更新 `main` |
| `vllm-ascend-workspace/vllm` | 创建或对齐 vLLM worktree，保持 detached HEAD，版本取自 `vllm-ascend-workspace/vllm-ascend/.github/vllm-main-verified.commit` |

每条 Git 命令在执行前打印，包含检查、拉取和 worktree 对齐命令。

已有主仓库必须位于 `main`，且 `origin` 指向 GitHub 官方仓库。更新沿用已有 SSH 或 HTTPS 地址，可通过 Git `insteadOf` 重写为镜像。所有受管理仓库和 worktree 必须无本地修改，包括未跟踪文件。失败可能保留已完成的更新，修复原因后可重新运行。

