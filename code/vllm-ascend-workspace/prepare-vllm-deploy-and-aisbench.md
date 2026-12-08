# 预先准备vLLM-Ascend服务部署和AISBench运行的环境

我们的机器资源有限，通常需要提前预约，且预约时长有限。为了充分利用宝贵的NPU使用时间，我们可以在正式测试前提前把环境准备好。

在控制端安装 `pkl`。部署清单中的 `runtime_dir` 指定实验根目录，例如 A5 清单使用 `~/ai-infra-dev-runtime-data/glm53-hisparse-pd`。控制端和每个远端容器分别按自己的 `HOME` 展开 `~/`。远端和 `run --prepared` 均可直接使用准备好的快照。

## sync ai-infra-dev, vllm-ascend（主仓和worktree）

同步ai-infra-dev仓和vllm-ascend仓
```bash
python3 ssh/container-dev/devtools/ sync-all --host lianqiuhu-a5-128
python3 ssh/container-dev/devtools/ sync-all --host lianqiuhu-a5-129
```

## 准备模型和镜像

通常模型都保存在共享存储盘，无需额外下载。下载镜像时，需要小心系统盘满了。

## 创建容器

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev/devtools/ images ls --host <机器>
```

```bash
python3 ./ssh/container-dev/devtools/ containers ls --host lianqiuhu-a5-128
python3 ./ssh/container-dev/devtools/ containers ls --host lianqiuhu-a5-129
```

## 上传commit的worktree

```bash
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-pd-baseline
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-pd-baseline
```

## 准备工作树的 Python 环境

清单通过 `vllm_ascend_worktree` 和可选的 `vllm_worktree` 选择源码。`experiment prepare` 固定所选工作树的提交，为每个角色在 `<runtime_dir>/prepared/<prepare-id>/<role>/ai-infra-dev` 保存快照，并在同级的 `runtimes/` 下安装对应的 Python 环境。切换工作树或提交后，重新执行 `prepare`，再用它打印的新目录启动实验。

## 准备 AISBench 数据

`experiment prepare` 在 D 容器中为所选性能任务生成缺失或为空的合成样本。它使用清单指定的任务配置和 tokenizer，按该任务解析出的数据路径写入缓存。各组共用准备好的样本。

需要 GPQA 测评时，在 D 容器中用原始数据生成 CSV。

```bash
./ssh/ssh2 -T jiangyinzuo@lianqiuhu-a5-129 'docker exec -i jiangyinzuo-glm53-a5-r223 bash -s' <<'REMOTE'
set -e
dataset_cache="$HOME/ai-infra-dev-runtime-data/glm53-hisparse-pd/aisbench-inputs"
cd "$HOME/ai-infra-dev"
python3 code/dev aisbench prepare code/dev/aisbench/gpqa/config.py \
  --source /mnt/share/datasets/gpqa_diamond/train.jsonl \
  --output "$dataset_cache/ais_bench/datasets/gpqa/gpqa_diamond.csv"
REMOTE
```

## 固化部署清单

在控制端执行 `prepare`。例如，以下清单使用上面的 A5 节点。使用小桥岭 A3 的 24、25 号节点时，改用 `code/dev/experiment/deployment-xiaoqiaoling-a3-24-25.pkl`。

```bash
python3 code/dev experiment prepare --config code/dev/experiment/deployment-a5-128-129.pkl
```

`prepare` 就绪时会打印本地目录 `<runtime_dir>/prepared/<prepare-id>`。同一次准备可用于多次运行。

对于 A5 性能池化实验，`prepare` 根据 `memcache_meta_service.ports` 和 `local_service` 生成 `mmc-meta.conf` 与 `mmc-local.conf`，随快照分发。只有 MetaService 所在节点使用池化时监听回环地址。有跨机客户端时，使用 MetaService 节点的数据网 IPv4。`local_service.dram_size_gib` 是每个 vLLM worker 的 DRAM 池容量，`local_service.protocol` 按站点配置。

已有容器内配置时，可以设置 `memcache_meta_service.config` 和使用池化节点的 `MMC_LOCAL_CONFIG_PATH`。切换到自动生成配置后，重新执行 `prepare` 并使用新快照。

# 正式运行

由 agent 通过 MindIE 工具为两台机器申请 NPU 租约并在窗口内持有；脚本只负责部署、测评和到点回收。

在控制端把 `prepare` 打印的目录粘贴给 `PREPARED_DIR`，再启动实验。

```bash
read -r -p 'PREPARED_DIR: ' PREPARED_DIR
python3 code/dev experiment run --prepared "$PREPARED_DIR"
```

每次 `run` 都会打印新的本地运行目录 `<runtime_dir>/runs/<run-id>`。测评容器中的 AISBench 原始结果在 `<runtime_dir>/results/<run-id>`，不同运行默认共用 `<runtime_dir>/aisbench-inputs`。在控制端另开终端，粘贴本次运行目录即可查询状态或归还时间。

```bash
read -r -p 'RUN_DIR: ' RUN_DIR
python3 code/dev experiment status "$RUN_DIR"
python3 code/dev experiment return-time "$RUN_DIR"
```

直接运行 `python3 code/dev experiment status` 可列出本机登记且正在运行的实验组，包括交互式启动的实验。若由 systemd 用户服务启动，`experiment status --unit 服务名` 会从运行目录的 `run-source.json` 查找该服务最近登记的实验，结束后仍可查询。系统服务加 `--system`。服务的标准输出可以写入 journal 或重定向到文件。

在 `return-time "$RUN_DIR"` 后加 `--at "$RETURN_AT"` 可调整归还时间，`RETURN_AT` 使用带时区的 ISO 8601 时间。续跑 GPQA 时，在 `run --prepared "$PREPARED_DIR"` 后加 `--reuse "$RUN_DIR" --group 组名 --stage 阶段名`，从指定的旧运行中读取已归档的预测。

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

`run --dry-run` 显示全局步骤和命令。`--stage perf-long-c32` 可单跑第二项，`--step N` 可从指定步骤开始。`experiment` 提供部署端点和每阶段的 `--work-dir`。GPQA 续跑从 Decode 上解析的 Python 配置获取数据文件路径。默认计划沿用 `perf-cNN` 和 `accuracy` 两种阶段名。性能汇总 CSV 用 `group`、`task` 和 `concurrency` 标识一行结果。

## 只启动服务并记录加载时间

```bash
python3 code/dev experiment prepare --config code/dev/experiment/deployment-a5-perf-128-129.pkl \
  --group dcp-2 --serve-only
read -r -p 'PREPARED_DIR: ' PREPARED_DIR
python3 code/dev experiment run --prepared "$PREPARED_DIR"
```

`prepare --serve-only` 和 `benchmark { tasks = new {} }` 都会生成仅部署的快照。已有带测评计划的新快照也可以在 `run` 时传 `--serve-only --group NAME`。服务就绪后继续运行，按 Ctrl+C 或到归还时间会回收服务。

每组的 `startup.json` 保存各服务从启动到健康检查成功的耗时、复用标记和带 rank 的原生权重加载日志。并行启动时分别探测 P 和 D。分析 checkpoint 时查看 `load_samples` 中的 `checkpoint_weights`，整组的 `elapsed_seconds` 还包括设备检查、模型初始化和 Proxy 就绪等步骤。

单机部署在清单中定义 `server` 和 `groups[组名].server`。以 29 号机的 GLM-5.3 TP16 为例，以下命令会在 `/health` 成功后立即回收服务，保留计时和日志。每次 `prepare` 与 `run` 各用一个新目录。

```bash
python3 code/dev experiment prepare --config code/dev/experiment/deployment-xiaoqiaoling-a3-29-startup.pkl
read -r -p 'PREPARED_DIR: ' PREPARED_DIR
python3 code/dev experiment run --prepared "$PREPARED_DIR" --startup-only
```
