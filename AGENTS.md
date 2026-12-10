# AI Infra Dev

vLLM-Ascend, vLLM等大模型推理引擎的个人开发环境。

两个重要脚本：
```bash
python3 ssh/container-dev
python3 code/dev/
```

## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

双机 P/D 的 `experiment run --config MANIFEST` 会创建单个实验目录，检查并准备容器、同步当前已提交的 `ai-infra-dev` 和选定源码、准备 AISBench 输入、校验 runtime，随后启动服务并运行测评。控制端工作区须干净（含未跟踪文件），远端容器中的 `$HOME/ai-infra-dev` 必须与实验记录的 HEAD 一致。AISBench 的 config 和 preparer 必须位于 `ai-infra-dev` 仓库；运行时直接读取该提交，不复制代码快照。运行目录保留解析后的部署清单、提交记录、runtime 证据、输入数据和结果。部署清单用 `vllm_ascend_worktree` 选择源码，选定的 vLLM-Ascend 和 vLLM Core worktree 在两端 runtime 目录中独立保存。NPU 暂时不可用时，可用 `--npu-not-ready` 完成准备并在启动服务前停止，随后用 `experiment run --runtime-dir PATH` 在同一干净工作区、同一 commit 下继续。新实验的 Python runtime、生成的配置、日志、数据缓存和测评结果统一放在 `~/ai-infra-dev-runtime-data/` 下，已有工作区和历史产物的位置不变。

我们假设容器可以随时删除，宿主机的$HOME目录会给容器共享，因此不用担心容器删除后产生的数据丢失，详见 `~/ai-infra-dev/ssh/container-dev/containers/commands/create.py`
