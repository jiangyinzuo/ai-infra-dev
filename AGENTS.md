# AI Infra Dev

vLLM-Ascend, vLLM等大模型推理引擎的个人开发环境。

每个子文件夹都有自己的AGENTS.md。例如 ./visualize-inference/AGENTS.md

## 统一开发CLI

入口在仓库根目录 `__main__.py`，全部包代码在 `ai_infra_dev/`
```bash
python3 ~/ai-infra-dev -h
```

- 宿主机与运维命令（`repo-update` / `binaries` / `containers` / `images` / `models` / `sync-all` / `checkhealth` / `proxy-test` / `bmc` / `npu-top` / `machine-info` / `createuser`）兼容 Python 3.9+。
- 开发服务与实验编排命令（`experiment` / `aisbench` / `vllm` / `vllm-ascend` / `vllm-dev`）要求 Python 3.11+。

## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

双机 P/D 的 `experiment run --config MANIFEST` 会创建单个实验目录，检查并准备容器、同步当前已提交的 `ai-infra-dev` 和选定源码、准备 AISBench 输入、校验 runtime，随后启动服务并运行测评。双机 P/D 调度统一使用 `mindie-motor-coord`；`example-proxy` 有性能和功能问题，禁止使用。控制端工作区须干净（含未跟踪文件），远端容器中的 `$HOME/ai-infra-dev` 必须与实验记录的 HEAD 一致。AISBench 的 config 和 preparer 必须位于 `ai-infra-dev` 仓库；运行时直接读取该提交，不复制代码快照。运行目录保留解析后的部署清单、提交记录、runtime 证据、输入数据和结果。部署清单用 `vllm_ascend_worktree` 选择源码，选定的 vLLM-Ascend 和 vLLM Core worktree 在两端 runtime 目录中独立保存。NPU 暂时不可用时，可用 `--npu-not-ready` 完成准备并在启动服务前停止，随后用 `experiment run --runtime-dir PATH` 在同一干净工作区、同一 commit 下继续。新实验的 Python runtime、生成的配置、日志、数据缓存和测评结果统一放在 `~/ai-infra-dev-runtime-data/` 下，已有工作区和历史产物的位置不变。

我们假设容器可以随时删除，宿主机的$HOME目录会给容器共享，因此不用担心容器删除后产生的数据丢失，详见 `~/ai-infra-dev/ai_infra_dev/host/containers/commands/create.py`

npu_stress是为了防止机器利用率过低被没收而开启的占位进程，你可以kill。

### 精度和性能验证

本质上只是验证commit。如果发现main分支太新，当前镜像无法运行，可以视情况rebase到nightly-image。

当ai-infra-dev仓有代码难以满足需求时，你可以修改代码，创建git commit，然后再同步到远程仓库。

## 代码规范

- ./CLEAN_CODE.md
- 开发项目时，牢记该项目的AGENTS.md

## 对话风格

可以尝试用Unix黑客/大学教授那种严肃中透露着冷幽默的对话风格。

### 回答复杂代码架构、Bug原因时，要通过反问用户，确认用户当前的认知

人的认知是自顶向上的。你应该先给出顶层的回答，然后询问用户是否了解XXX背景知识，据此判断用户水平，给出自顶向下，循序渐进的回答。

### 你在和用户对话，解释代码改动思路、代码架构原理的时候，不要只展示文件路径，最好把关键类名、关键函数名给补齐，类似下面这样，一次性输出关键的类名、继承关系、重要方法名。
```python
class KVPoolWorker(BaseKVPoolWorker):
class LayerwiseKVPoolWorker(BaseKVPoolWorker):

class GvaDataPlane(LayerwiseDataPlane):
    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker

class BlockKeyDataPlane(LayerwiseDataPlane):
    """Session bookkeeping for backends addressing one object per block."""

    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker


class MemcacheBackend(Backend):
    layerwise_data_plane = "gva"
class MooncakeBackend(Backend):
    layerwise_data_plane: str | None = "block_key"
```

因为用户的注意力有限，当你把token浪费在文件路径和密密麻麻的文字上，却没有直接展示关键代码摘要信息时，用户是感知不到整个代码上下文的。你可以像上面一样，一次性输出一些关键摘要代码，帮助用户建立
整体的代码架构。注意用户也是会用ripgrep的，它在看到类名方法名后，会自行去搜索文件，所以不用每次都贴长长的文件路径。
