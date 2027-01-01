# 使用 `experiment run` 部署服务并运行 AISBench

机器资源有限，通常需要在 NPU 可用前准备容器和运行环境。`experiment run` 把准备、部署和测评放在一个流程中，并在一个 runtime 目录保存配置和结果。NPU 尚不可用时使用 `--npu-not-ready`：准备结束后命令会打印 `--runtime-dir` 继续方式。

在控制端安装 `pkl`。部署清单中的 `runtime_dir` 指定运行根目录；控制端和远端容器分别按自己的 `HOME` 展开 `~/`。运行记录保存 `ai-infra-dev` commit；运行前和组间检查本地工作区干净且提交匹配，不复制整仓脚本快照。选定的 vLLM 工作树仍按 commit 放入各角色的 runtime。

## sync ai-infra-dev, vllm-ascend（主仓和worktree）

同步ai-infra-dev仓和vllm-ascend仓
```bash
python3 ssh/container-dev sync-all --host lianqiuhu-a5-128
python3 ssh/container-dev sync-all --host lianqiuhu-a5-129
```

## 准备模型和镜像

通常模型都保存在共享存储盘，无需额外下载。下载镜像时，需要小心系统盘满了。

## 创建容器

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev images ls --host <机器>
```

```bash
python3 ssh/container-dev containers ls --host lianqiuhu-a5-128
python3 ssh/container-dev containers ls --host lianqiuhu-a5-129
```

## 上传commit的worktree

```bash
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-pd-baseline
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-pd-baseline
```

## 工作树和运行时

清单通过 `vllm_ascend_worktree` 和可选的 `vllm_worktree` 选择源码。`experiment run` 要求本地 `ai-infra-dev` 工作区干净，记录控制仓库 HEAD，并核对远端 `~/ai-infra-dev` 的 HEAD。所选 vLLM 工作树按提交固定到 `<runtime_dir>/<run-id>/<role>/sources`，对应 Python runtime 安装在同一运行目录。暂停后通过 `--runtime-dir` 继续时，控制仓库工作区和提交号必须与记录相同。

## 准备 AISBench 数据
`experiment run` 会检查所选 AISBench 配置和数据；配置声明了 tokenizer 准备器时，会在需要时生成缺失的输入。需要外部 GPQA 源文件时，先在 D 容器中显式生成 CSV：

```bash
./scripts/ssh2 -T jiangyinzuo@lianqiuhu-a5-129 'docker exec -i jiangyinzuo-glm53-a5-r223 bash -s' <<'REMOTE'
set -e
dataset_cache="$HOME/ai-infra-dev-runtime-data/glm53-hisparse-pd/aisbench-inputs"
mkdir -p "$dataset_cache/ais_bench/datasets/gpqa"
cd "$HOME/ai-infra-dev"
python3 code/dev aisbench prepare \
  --preparer code/dev/aisbench/gpqa/preparer.py \
  --source /mnt/share/datasets/gpqa_diamond/train.jsonl \
  --output "$dataset_cache/ais_bench/datasets/gpqa/gpqa_diamond.csv"
REMOTE
```
## 一条命令准备并运行

在控制端运行一次 `run`。运行前按团队安排确认机器和 NPU 可用；脚本不申请机器租约。以下清单使用 A5 节点；小桥岭 A3 24、25 号节点使用 `deployment-xiaoqiaoling-a3-24-25.pkl`。

```bash
python3 code/dev experiment run --config code/dev/experiment/deployment-a5-128-129.pkl
```

如果 NPU 暂不可用，可先完成环境准备并暂停：

```bash
python3 code/dev experiment run --config code/dev/experiment/deployment-a5-128-129.pkl --npu-not-ready
```

屏幕会打印同一 runtime 的 `experiment run --runtime-dir ...` 继续命令。该目录包含解析后的部署清单、提交记录、runtime 证据和测评结果；继续时不需要重新运行 Pkl 或复制整仓代码。AISBench 结果和原生日志都保存在这个运行目录下。

```bash
read -r -p 'RUN_DIR: ' RUN_DIR
python3 code/dev experiment status "$RUN_DIR"
python3 code/dev experiment return-time "$RUN_DIR"
```

直接运行 `python3 code/dev experiment status` 可列出本机登记且正在运行的实验组，包括交互式启动的实验。若由 systemd 用户服务启动，`experiment status --unit 服务名` 会从运行目录的 `run-source.json` 查找该服务最近登记的实验，结束后仍可查询。系统服务加 `--system`。服务的标准输出可以写入 journal 或重定向到文件。

在 `return-time "$RUN_DIR"` 后加 `--at "$RETURN_AT"` 可调整归还时间，`RETURN_AT` 使用带时区的 ISO 8601 时间。继续准备后暂停的同一实验使用 `run --runtime-dir "$RUN_DIR"`；从旧实验复用 GPQA 预测时，在新 `run --config ...` 命令后加 `--reuse "$RUN_DIR" --group 组名 --stage 阶段名`。

使用 A5 精度清单时，默认依次执行 `p-dcp-d` 和 `p-dcp-d-hisparse`；单跑后者用 `--group p-dcp-d-hisparse`。
## 在同一部署组中运行多项测评

`benchmark.tasks` 中每项执行一次 `ais_bench`。`config` 是原生 Python 配置的位置参数，相对路径按清单目录解析。`aisbench_args` 中每个字符串都是一个原生命令行参数，含空格的值写成一个字符串。省略的选项沿用 AISBench 自身的配置与默认值。

```pkl
benchmark {
  tasks = new {
    new {
      name = "short"
      config = "../aisbench/perf/config.py"
      aisbench_args { "--mode"; "perf"; "--batch-size"; "32"; "--num-prompts"; "64" }
    }
    new {
      name = "long"
      config = "../aisbench/perf/config.py"
      aisbench_args { "--mode"; "perf"; "--batch-size"; "32"; "--num-prompts"; "320" }
    }
  }
}
```

`experiment inspect --config MANIFEST` 会连接远端主机与 OBS，按工作树自动匹配镜像、计算容器名、执行宿主机与容器只读预检，并显示全局步骤和命令。`--stage perf-long-c32` 可单跑第二项，`--step N` 可从指定步骤开始。`experiment` 提供部署端点和每阶段的 `--work-dir`。GPQA 续跑从 Decode 上解析的 Python 配置获取数据文件路径。默认计划沿用 `perf-cNN` 和 `accuracy` 两种阶段名。性能汇总 CSV 用 `group`、`task` 和 `concurrency` 标识一行结果。

## 只启动服务并记录加载时间

```bash
python3 code/dev experiment run --config code/dev/experiment/deployment-a5-perf-128-129.pkl \
  --group dcp-2 --startup-only
```

`--startup-only` 会准备 runtime、启动服务、记录启动耗时并回收服务。若只需持续运行服务，可传 `--serve-only`；按 Ctrl+C 或到归还时间会回收服务。

每组的 `startup.json` 保存各服务从启动到健康检查成功的耗时、复用标记和带 rank 的原生权重加载日志。并行启动时分别探测 P 和 D。分析 checkpoint 时查看 `load_samples` 中的 `checkpoint_weights`，整组的 `elapsed_seconds` 还包括设备检查、模型初始化和 Proxy 就绪等步骤。

单机部署在清单中定义 `server` 和 `groups[组名].server`。以 29 号机的 GLM-5.3 TP16 为例，以下命令会在 `/health` 成功后立即回收服务，保留计时和日志。

```bash
python3 code/dev experiment run --config code/dev/experiment/deployment-xiaoqiaoling-a3-29-startup.pkl \
  --startup-only
```
