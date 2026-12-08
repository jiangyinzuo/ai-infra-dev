# 预先准备vLLM-Ascend服务部署和AISBench运行的环境

我们的机器资源有限，通常需要提前预约，且预约时长有限。为了充分利用宝贵的NPU使用时间，我们可以在正式测试前提前把环境准备好。

在控制端安装 `pkl`，再用 `.pkl` 部署清单执行 `prepare`。远端和 `run --prepared` 不需要安装 `pkl`。
```bash
python3 code/dev/ experiment prepare --config ./code/dev/experiment/deployment-xiaoqiaoling-a3-24-25.pkl
```

## sync ai-infra-dev, vllm-ascend（主仓和worktree）

同步ai-infra-dev仓和vllm-ascend仓
```bash
python3 ssh/container-dev/devtools/cli.py sync-all --host lianqiuhu-a5-128
python3 ssh/container-dev/devtools/cli.py sync-all --host lianqiuhu-a5-129
```

## 准备模型和镜像

通常模型都保存在共享存储盘，无需额外下载。下载镜像时，需要小心系统盘满了。

## 创建容器

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev/devtools/cli.py  images ls --host <机器>
```

```bash
./ssh/container-dev/devtools/cli.py containers ls --host lianqiuhu-a5-128
./ssh/container-dev/devtools/cli.py containers ls --host lianqiuhu-a5-129
```

## 上传commit的worktree

```bash
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-p-dcp-d-hisparse-v2
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-128 --worktree vllm-ascend-pd-baseline
python3 code/dev/ repo-update vllm-ascend-worktree --host lianqiuhu-a5-129 --worktree vllm-ascend-pd-baseline
```

## 从 workspace 工作树重建 runtime

`runtime-*` 是 editable 安装，切换工作树后必须重建指向，否则仍导入旧的 `~/vllm-ascend-worktrees`。

```bash
for host in lianqiuhu-a5-128 lianqiuhu-a5-129; do
  ./ssh/ssh2 -T "jiangyinzuo@$host" 'docker exec -i jiangyinzuo-bindfs-dev2 bash -s' <<'REMOTE'
set -e
ws="$HOME/ai-infra-dev/code/vllm-ascend-workspace"
export VLLM_TARGET_DEVICE=empty COMPILE_CUSTOM_KERNELS=0
for pair in "runtime-b55f6b05f331 vllm-ascend-pd-baseline" "runtime-7b441e700e45 vllm-ascend-p-dcp-d-hisparse-v2"; do
  set -- $pair
  rt="$HOME/trace-python-log/glm53-hisparse-pd/$1"
  "$rt/bin/python" -m pip install -e "$ws/$2" --no-deps --no-build-isolation
  "$rt/bin/python" -m pip install -e "$ws/vllm" --no-deps --no-build-isolation
  "$rt/bin/python" -c "import importlib.util as u; print('$2 ->', u.find_spec('vllm_ascend').origin)"
done
REMOTE
done
```

## 准备 AISBench 数据

在 D 容器内生成合成性能样本和 GPQA CSV。`aisbench prepare` 读取指定 Python 配置的 `prepare(source, output)`。合成样本数、输入长度、共享前缀和随机种子在 `aisbench/perf/config.py` 中设定。`--model` 指定当地的 tokenizer 目录，`--source` 可指定待转换的原始数据文件。两组实验共用同一份准备结果。

```bash
./ssh/ssh2 -T jiangyinzuo@lianqiuhu-a5-129 'docker exec -i jiangyinzuo-bindfs-dev2 bash -s' <<'REMOTE'
set -e
dataset_cache="$HOME/trace-python-log/glm53-hisparse-pd/aisbench-inputs"
cd "$HOME/ai-infra-dev"
python3 code/dev aisbench prepare code/dev/aisbench/perf/config.py \
  --model /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4 \
  --output "$dataset_cache/synthetic.jsonl"
python3 code/dev aisbench prepare code/dev/aisbench/gpqa/config.py \
  --source /mnt/share/datasets/gpqa_diamond/train.jsonl \
  --output "$dataset_cache/ais_bench/datasets/gpqa/gpqa_diamond.csv"
REMOTE
```

# 正式运行

由 agent 通过 MindIE 工具为两台机器申请 NPU 租约并在窗口内持有；脚本只负责部署、测评和到点回收。

把 `PREPARED_DIR` 设为 `prepare` 打印的 `【prepare 就绪】` 目录。

```bash
python3 code/dev experiment run \
  --prepared "$PREPARED_DIR" --output "$PREPARED_DIR/run"
```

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
  --group dcp-2 --serve-only --output "$HOME/ai-infra-dev-runtime-data/startup-dcp2"
python3 code/dev experiment run --prepared "$HOME/ai-infra-dev-runtime-data/startup-dcp2" \
  --output "$HOME/ai-infra-dev-runtime-data/startup-dcp2/run"
```

`prepare --serve-only` 和 `benchmark { tasks = new {} }` 都会生成仅部署的快照。已有带测评计划的新快照也可以在 `run` 时传 `--serve-only --group NAME`。服务就绪后继续运行，按 Ctrl+C 或到归还时间会回收服务。

每组的 `startup.json` 保存各服务从启动到健康检查成功的耗时、复用标记和带 rank 的原生权重加载日志。并行启动时分别探测 P 和 D。分析 checkpoint 时查看 `load_samples` 中的 `checkpoint_weights`，整组的 `elapsed_seconds` 还包括设备检查、模型初始化和 Proxy 就绪等步骤。

单机部署在清单中定义 `server` 和 `groups[组名].server`。以 29 号机的 GLM-5.3 TP16 为例，以下命令会在 `/health` 成功后立即回收服务，保留计时和日志。每次 `prepare` 与 `run` 各用一个新目录。

```bash
job="$HOME/ai-infra-dev-runtime-data/glm53-startup-$(date +%Y%m%d-%H%M%S)"
python3 code/dev experiment prepare --config code/dev/experiment/deployment-xiaoqiaoling-a3-29-startup.pkl --output "$job"
python3 code/dev experiment run --prepared "$job" --startup-only --output "$job/run"
```
