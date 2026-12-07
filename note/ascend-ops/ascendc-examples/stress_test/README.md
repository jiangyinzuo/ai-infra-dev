# AscendC 全卡压测

前台常驻运行。每个进程可见的 NPU 使用一个 Host 线程和一个计算 stream，每个 Cube 核对应一个 block。kernel 把 FP16 操作数载入片上缓存后执行连续矩阵乘累加，启动时逐核校验输出，再分块申请并清零 HBM，直到 ACL 报告的已用量接近总量的 80%。这个比例包含设备上的既有占用，ACL 的总量扣除了系统预留，`npu-smi` 显示的比例可能略有差异。

## 编译和运行

```bash
source /usr/local/Ascend/cann/set_env.sh
./build.sh
./build/npu_stress
```

默认编译 `dav-3510`（Ascend 950PR/950DT）。Atlas A2/A3 使用 `CMAKE_ASC_ARCHITECTURES=dav-2201 ./build.sh`。如果 CANN 装在 `ascend-toolkit` 目录下，加载对应的 `set_env.sh`。要覆盖整机，请在能看到全部设备的环境运行，并确认 `npu-smi info -l` 的设备数和程序打印的数量一致。

另开终端运行 `watch -n 1 npu-smi info` 查看整机负载，或者用 `npu-smi info -t usages -i 0` 查看 950DT 第 0 张卡的 `Aicore Usage Rate` 和 `HBM Usage Rate`。程序没有运行时限。`Ctrl-C` 或 `kill -TERM <PID>` 会让各卡跑完已提交的任务，释放 stream 和 HBM 后退出。如果任一卡初始化或计算失败，程序报错并停止所有卡。

## 周期休息

```bash
./build/npu_stress --cycle 45 5
```

两个参数分别为每轮满载和休息的秒数，均为正整数。程序等全部可见 NPU 预热和 HBM 分配完成后，一起满载 45 秒、休息 5 秒，再重复。休息时暂停提交计算，保留已分配的 HBM，仍可用 `Ctrl-C` 或 `kill -TERM <PID>` 停止。省略 `--cycle` 时持续满载。

需要断开 SSH 后继续跑时，用 `nohup` 启动并保留日志：

```bash
nohup ./build/npu_stress > npu_stress.log 2>&1 &
```
