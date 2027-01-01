# `ai_infra_dev/configs/` 配置入口说明

全仓 Pkl 配置统一收口在本目录，按子命令与组件平级组织：

| 命令 | 唯一入口目录 | 说明 |
| --- | --- | --- |
| `python3 ~/ai-infra-dev experiment run/inspect --config` | `ai_infra_dev/configs/experiment/manifests/` | 双机 P/D 与单机实验清单（含 `a5-hidevlab/`、`a5-lianqiuhu/`、`a3/`）；通过 `--worktree` 指定工作树、通过 `--group` 多选对比组 |
| `python3 ~/ai-infra-dev vllm serve --config` | `ai_infra_dev/configs/vllm/` | NVIDIA GPU 单机（`single/`）与本机 P/D（`pd/`）服务配方 |
| `python3 ~/ai-infra-dev vllm-ascend serve --config` | `ai_infra_dev/configs/vllm-ascend/` | Ascend NPU 单机（`single/`）与本机 P/D（`pd-hisparse/tiny-glm53/`）服务配方 |
| `python3 ~/ai-infra-dev aisbench run --plan` | `ai_infra_dev/configs/aisbench/default-plan.pkl` | 独立 AISBench 测评计划（`perf` + `accuracy`） |

其他文件（`serve-schema.pkl`、`memcache.pkl`、`aisbench/plan-schema.pkl`、`experiment/schema.pkl`、`experiment/{platforms,groups,sites}/`、`vllm-ascend/pd-hisparse/{profiles,connectors,dcp,kvoffload,pcp-dcp-kvoffload,baseline}.pkl`）均为复用积木，不是直接运行入口。

双机 P/D 调度统一使用 `mindie-motor-coord`；`example-proxy` 有性能和功能问题，禁止使用。

轻量 `vllm serve` / `vllm-ascend serve` 详细用法见 [serve-README.md](serve-README.md)。
