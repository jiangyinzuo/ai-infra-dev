# AI Infra Dev

统一 CLI 入口（宿主机与运维命令兼容 Python 3.9+，实验/服务命令需 Python 3.11+）：

```bash
python3 ~/ai-infra-dev -h
```

## `ssh2` 与 Shell 补全

[scripts/ssh2](scripts/ssh2) 通过 WSL `/usr/bin/ssh` 连接托管主机并按分组透传会话环境变量。将 `~/ai-infra-dev/scripts` 加入 `PATH` 并加载 [completion.bash](completion.bash) 后即可直接使用：

```bash
export PATH="$HOME/ai-infra-dev/scripts:$PATH"
source ~/ai-infra-dev/completion.bash

ssh2 suzhou-a3-130
ssh2 hidevlab-1
```

## 测试与检查

WSL 控制端依赖（系统 Python，无需 venv）：`sudo apt install python3-httpx python3-argcomplete python3-yaml python3-rich python3-prometheus-client python3-pytest`，DuckDB 账本依赖：`pip install --break-system-packages duckdb`。

```bash
python3 -m pytest ai_infra_dev/tests -q
uvx ruff check ai_infra_dev
```

ai-infra-dev 自身代码行数统计：`scc --no-ignore .`
