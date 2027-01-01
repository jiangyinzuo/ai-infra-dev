## 运行 P/D 实验

在干净的 `ai-infra-dev` 工作区中，用同一份清单预览和运行实验。以下命令在仓库根目录执行。

```bash
config=code/dev/configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl
tree=vllm-ascend-push-p-dcp-pcp-kvoffload-d-hisparse
python3 code/dev experiment inspect --config "$config" --worktree "$tree"
python3 code/dev experiment run --config "$config" --worktree "$tree"
```

`--worktree` 接受 `code/vllm-ascend-workspace/` 下的目录名，在自动选择镜像之前指定本次实验使用的 `vllm_ascend_worktree`。内置 P/D 清单不写死工作树，运行时通过 `--worktree` 指定（支持 bash 补全）。

多组对比清单（如 `configs/manifests/a5-hidevlab/perf.pkl`、`accuracy.pkl` 和 `a5-lianqiuhu/perf-*.pkl`）内置单 DCP（`dcp-2/4/8`）、单 KVOffload（`kvoffload`）与 PCP+DCP+KVOffload（`pcp2-dcp4-kvoffload`）积木，可用 `--group` 重复指定或逗号分隔自由挑选 1~N 组对比：

```bash
python3 code/dev experiment run \
  --config code/dev/configs/experiment/manifests/a5-hidevlab/perf.pkl \
  --worktree "$tree" \
  --group kvoffload --group dcp-4 --group pcp2-dcp4-kvoffload
```

新 P/D 实验默认用 `mindie-motor-coord`，在 D 容器内通过 `python3 -m coord` 启动。调度器沿用 `proxy.port`，需要能通过 HTTP 访问 P 和 D。镜像缺少 Motor 启动入口时，预检会报错。可显式切换到源码中的示例调度器。

```bash
python3 code/dev experiment run --config "$config" --worktree "$tree" --coordinator example-proxy
```

`run` 和 `inspect` 的 `--coordinator` 覆盖清单顶层的 `coordinator`。旧清单只配置了自定义 `proxy.command` 时，该组继续使用 `example-proxy`。

每组日志位于实验目录下的 `<组名>/mindie-motor-coord.log` 或 `<组名>/example-proxy.log`。实际选择保存在 `deployment.yaml` 中。`--runtime-dir` 续跑和 `--evidence` 回看都沿用已保存的选择。

### 选择 NPU

上面的 tiny GLM 清单为 P、D 分别设置了 `devices = 1`，并开启了 `skip-npu-util-check`。两端各自通过宿主机的 `npu-smi info -m` 查询设备映射，按可见顺序选第一张卡。允许与其他进程共卡，vLLM 启动时仍会检查剩余 HBM。

其他清单默认关闭 `skip-npu-util-check`。自动选卡时只选健康、利用率为零且没有可见进程的空闲卡。任一端空闲卡不足时，整组停止启动。`--npu-not-ready` 暂停后，续跑时才选卡。

正整数表示自动选择的设备数，须匹配该角色的并行规模。要固定 Runtime ID，可写 `devices = new { 0 }`。`--allow-low-activity-processes` 仅放宽固定卡的进程检查。实际选中的 ID 会显示在终端，并写入 `<组名>/launch.json` 中的 `ASCEND_RT_VISIBLE_DEVICES` 和各端的 `<角色>-devices.log`。

### 观察准备进度

`experiment run` 会先检查两台宿主机。检查通过后，P、D 并行拉取缺失的镜像、创建或恢复容器。网络探测、源码同步与固化、runtime 安装与编译、启动前的预检和 NPU 占用检查也分别在两端并行。每个阶段都要求两端通过，才会进入下一阶段。`parallel_start` 只控制后端服务的启动顺序。调度器等两个后端的健康检查都通过后再启动。

控制端安装了 `rich>=13` 时，交互终端为 P、D 各显示一个日志窗口。窗口标题区显示角色、主机、当前任务、耗时和日志文件的绝对路径，长路径会换行。窗口均分终端的可用高度，滚动展示各自日志的末尾。完整输出写入各自的日志。重定向输出、通过 systemd 运行或未安装 Rich 时，终端打印阶段摘要。失败时会展示该节点的日志路径和本次运行末尾最多 30 行。

以下路径相对于终端打印的实验目录，`<角色>` 为 `prefill` 或 `decode`。单机部署使用 `server`。

| 阶段 | 日志 |
| --- | --- |
| Ansible 宿主机检查 | `host-prepare.log` |
| 拉取镜像、创建或恢复容器 | `<角色>-container-prepare.log`，直接复用运行中的容器时跳过 |
| 同步、固化源码 | `<角色>-source-prepare.log` 和 `<角色>-source-freeze.log` |
| 准备 runtime、编译扩展 | `setup-logs/<组名>/<角色>-prepare.log` |
| 预检、检查 NPU | `<组名>/<角色>-preflight.log` 和 `<组名>/<角色>-devices.log` |
| 后端服务 | `<组名>/<角色>.log` |

可在另一个终端用 `tail -f` 查看任一日志。实验组的日志路径也会出现在 `python3 code/dev experiment status <实验目录>` 的 `log_paths` 中。

### 测试服务

启动后从 D 机向调度器发送一次短请求。下面使用该清单的示例地址，实际地址以本次 `deployment.yaml` 中的 `decode.address` 和 `proxy.port` 为准。

```bash
python3 scripts/test-llm-api.py --ssh 'scripts/ssh2 -T jiangyinzuo@hidevlab-4-52' \
  --base-url http://172.27.5.152:18300 --model tiny-glm-5.3
```

tiny-random 使用随机权重。验证时看响应的 `choices` 和生成 token 数，再对照 P、D 日志确认两端都处理了请求。生成内容不代表模型精度。

## 更新 vLLM 与 vLLM-Ascend 源码

从任意目录执行，需 Python 3.9 或更高版本和 Git：

```bash
python3 ~/ai-infra-dev/code/dev repo-update all
```

只更新 `vllm-ascend-workspace/vllm-ascend` 时，将 `all` 换成 `vllm-ascend`。

有 `--host` 时更新目标服务器。服务器须已有 `~/ai-infra-dev` Git 仓库。默认从本机推送缓存的 `origin/main` 和该提交可达的 annotated tag。`all` 还会传输 Ascend 指定的 vLLM 提交并对齐远端 worktree，同时在 `vllm-ascend` 中创建或更新指向最新日构建镜像提交的 `nightly-image` 分支。加 `--pull-from-github` 时由目标服务器从 GitHub 更新。

```bash
python3 ~/ai-infra-dev/code/dev repo-update all --host suzhou-a3-130
python3 ~/ai-infra-dev/code/dev repo-update vllm-ascend --host suzhou-a3-130 --pull-from-github
```

以下路径相对本 README 所在的 `code/` 目录：

| 路径 | 操作 |
|---|---|
| `vllm-workspace/vllm` | 首次克隆 vLLM，后续仅 fast-forward 更新 `main` |
| `vllm-ascend-workspace/vllm-ascend` | 首次克隆 vLLM-Ascend，后续仅 fast-forward 更新 `main`；`all` 同时创建或更新 `nightly-image` 分支指向最新日构建镜像的源码提交 |
| `vllm-ascend-workspace/vllm` | 创建或对齐 vLLM worktree，保持 detached HEAD，版本取自 `vllm-ascend-workspace/vllm-ascend/.github/vllm-main-verified.commit` |

拉取、推送和 worktree 对齐命令会在执行前打印。

GitHub 拉取模式要求已有主仓库位于 `main`，且 `origin` 指向 GitHub 官方仓库。更新沿用已有 SSH 或 HTTPS 地址，可通过 Git `insteadOf` 重写为镜像。推送模式以本机缓存的 `origin/main` 为来源。目标工作树必须在主线上，且 Git 能安全地快进更新。`all` 管理的 vLLM worktree 必须干净并保持 detached HEAD。

