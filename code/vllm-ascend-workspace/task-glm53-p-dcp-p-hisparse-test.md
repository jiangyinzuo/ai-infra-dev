# 任务

## 背景

我正在开发vllm-ascend的A3和A5 NPU、GLM5.3上P节点开DCP，D节点开HiSparse，现在需要在A3或A5双机上，端到端测试精度和性能。
现有的一些测试结果参考 /mnt/d/hisparse性能表格.xlsx，我们的测试要尽量和现有的对齐。

## 任务列表

### AISBench精度测试(A3, A5)

参数配置gpqa, temperature=1, top_p=0.95, 输出64K

### AISBench性能测试(A5)

详见 ./code/dev/multi_machine_pd_experiment/ 

## 时间

### A3, A5

机器是公共服务器，我们预约的使用时间为A5: 凌晨0点-9点 （以WSL上的当地时间为准）。
这个时间段内，如果有正在使用昇腾NPU卡的进程，你可以Kill掉。正式使用NPU，启动进程运行测试的时间段为
A5: 凌晨0点-9点，A3: 0点到6点

在此之前，我们可以仅使用CPU，或者快速轻度使用空闲的NPU来做预先准备。

## 机器和Docker容器名

2台A5机器：见deployment-a5-128-129.yaml
2台A3机器：见deployment-a3-team1-133-135.yaml

A5容器的镜像：harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend   nightly-ci-main-a5-openeuler-cann9.3.0_20261128161700-20261130-r210
A3容器的镜像：harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend   nightly-ci-main-a3-cann9.3.0_20261128161700-20261130-r210

**预检项**：容器是否已经创建、容器内是否包含ais_bench命令行工具

## vLLM-Ascend部署方式（实验组 vs. 对照组）

双机共16卡PD分离，

对照组（PD分离，P节点开启DCP，D节点开启HiSparse）

实验组：P节点开启DCP，D节点开启HiSparse

- 代码commit（A3和A5都一样）
    - worktree: vllm-ascend-pd-baseline, commit: b55f6b05f
    - worktree: vllm-ascend-p-dcp-d-hisparse-v2, commit: 7b441e700

运行实验前记得安装vllm-ascend，安装方式：
```bash
python3 code/dev/ vllm-ascend install --host lianqiuhu-a5-128 --worktree 对应worktree
python3 code/dev/ vllm-ascend install --host lianqiuhu-a5-129 --worktree 对应worktree
```
**预检项**：vllm-ascend两组实验代码的worktree是否已经存在。在容器内尝试安装实验组和对照组，是否都能安装成功。

### 模型

两台机器上都有 /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4

**无需占用NPU的预检项：模型存在**

模型的显存占用估计如下(A5)：

| 容量项 | 单卡 | 8 卡合计 |
|---|---:|---:|
| 标称 HBM | 96 GiB | 768 GiB |
| 104 个主权重分片，按 8 卡均摊 | 48.73 GiB | 389.81 GiB |
| `--gpu-memory-utilization 0.9` 下总容量 | 86.40 GiB | 691.20 GiB |
| 扣除权重估算后的余量 | 37.67 GiB | 301.39 GiB |


这 37.67 GiB/卡 还要分给 HCCL、激活、算子工作区、 KV cache等。

备注：可以通过以下命令启发式查找一台远程服务器下的模型目录
```bash
python3 ssh/container-dev/devtools/cli.py  models discovery --host <机器>
```

## 其它事项

正式使用NPU前，用wall广播消息。

如果测试期间发生了意外，例如
- 测试结果发生精度不一致：你可以尝试定位问题并临场修复后重新运行实验组的测试
- 其它导致实验中断的原因：你可以尝试恢复实验
- ai-infra-dev仓的代码发生了修改，导致两边commit不一致，无法执行一些命令：创建commit，然后执行

```bash
python3 ssh/container-dev/devtools/cli.py git-repo update
```
如果执行期间发生DEVTOOLS_HTTP_PROXY相关报错，可以尝试将替换DEVTOOLS_HTTP_PROXY环境变量，尝试proxysg/proxyjp，端口号8888/8080的组合
