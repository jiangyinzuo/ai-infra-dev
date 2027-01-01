# AI Infra Dev

统一 CLI 入口（宿主机命令兼容 Python 3.9+，实验/服务命令需 Python 3.11+）：

```bash
python3 ~/ai-infra-dev -h
```

本仓库命令行工具的 bash completion：

```bash
source ~/ai-infra-dev/completion.bash
```

运行单元测试：

```bash
uv run --with pytest --with pyyaml python -m pytest ai_infra_dev/tests -q
```

代码格式检查：

```bash
uvx ruff check ai_infra_dev
```

ai-infra-dev 自身代码行数统计：`scc --no-ignore .`
