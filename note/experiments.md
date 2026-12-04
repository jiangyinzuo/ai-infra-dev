Decode图模式

P节点利用率低，D节点利用率高，是不是因为prompt输入长度低、少，而且是批量benchmark导致的？
P节点会短暂地升到100~140 CPU利用率，可能就是一批新请求来了，在prefill?

126机器
 358924 root      20   0 7450.4g   3.2g 824248 S   4.5   0.2   5:12.39 VLLM::Worker_DP
 358929 root      20   0 7450.2g   3.2g 823900 S   4.5   0.2   5:09.10 VLLM::Worker_DP
 358931 root      20   0 7450.3g   3.2g 823736 S   4.5   0.2   5:10.41 VLLM::Worker_DP
 358932 root      20   0 6426.2g   3.2g 823612 S   4.5   0.2   4:56.51 VLLM::Worker_DP
 358943 root      20   0 7450.5g   3.3g 824352 S   4.5   0.2   5:03.57 VLLM::Worker_DP
 358923 root      20   0 6938.3g   3.2g 822588 S   4.2   0.2   5:03.74 VLLM::Worker_DP
 358933 root      20   0 7450.2g   3.2g 822824 S   4.2   0.2   5:24.47 VLLM::Worker_DP
 358942 root      20   0 5914.3g   3.2g 823716 S   4.2   0.2   4:59.76 VLLM::Worker_DP

127机器
   4244 root      20   0 7580.4g   3.7g 923920 R 293.7   0.2  55:49.23 VLLM::Worker_DP
   4245 root      20   0 7580.2g   3.7g 922804 R 292.4   0.2  55:56.51 VLLM::Worker_DP
   4242 root      20   0 7580.5g   3.7g 924052 R 291.4   0.2  56:19.35 VLLM::Worker_DP
   4240 root      20   0 5532.5g   3.7g 922840 R 291.0   0.2  55:29.93 VLLM::Worker_DP
   4243 root      20   0 7581.7g   3.7g 924588 S 243.5   0.2  47:07.44 VLLM::Worker_DP
   4238 root      20   0 5534.3g   3.7g 924676 S 239.9   0.2  46:38.76 VLLM::Worker_DP
   4239 root      20   0 7582.4g   3.7g 924472 R 238.9   0.2  46:24.78 VLLM::Worker_DP
   4241 root      20   0 7582.5g   3.7g 924564 S 238.9   0.2  47:08.99 VLLM::Worker_DP
   4038 root      20   0 7175.5g   2.5g 837780 R 100.0   0.2  19:01.37 VLLM::EngineCor
   4096 root      20   0 7175.5g   2.5g 837976 R 100.0   0.2  19:02.69 VLLM::EngineCor
   4154 root      20   0 7175.5g   2.5g 837888 R 100.0   0.2  19:02.49 VLLM::EngineCor
   3987 root      20   0 6663.6g   2.5g 838132 R  99.7   0.2  19:02.76 VLLM::EngineCor

两边都有 EngineCore，不是 P 没有。

 刚才只读查看到：

 ┌──────┬─────────────┬───────────────────────────────────────────────────────────┐
 │ 节点 │ 角色        │ EngineCore                                                │
 ├──────┼─────────────┼───────────────────────────────────────────────────────────┤
 │ 126  │ P / Prefill │ EngineCore_DP0 到 EngineCore_DP3，PID 1982/2003/2026/2049 │
 ├──────┼─────────────┼───────────────────────────────────────────────────────────┤
 │ 127  │ D / Decode  │ EngineCore_DP0 到 EngineCore_DP3，PID 3987/4038/4096/4154 │
 └──────┴─────────────┴───────────────────────────────────────────────────────────┘

```
[lianqiuhu-a5-126] jiangyinzuo@141-61-133-126:~$ ps -eo pid,ppid,pcpu,comm,args | grep 'VLLM'
 306578  306505  0.0 docker          docker exec --user root -i jiangyinzuo-glm53-gpqa bash -lc exec env AI_INFRA_PD_SERVICE_ID=d2af123cfd2d710f3d7b50f776671044b8d4007a0e227ac355b0ac59d889db4c python3 /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/remote_process.py 172.27.18.126 18100 1796374207.0 dfb4db12578bb5b2f29f4e4ad3e103f53b70430af20bda4b4770e4baa0ccb510 'TRITON_CACHE_DIR PROMETHEUS_MULTIPROC_DIR' env NO_PROXY=127.0.0.1,localhost,172.27.18.126,172.27.18.127 no_proxy=127.0.0.1,localhost,172.27.18.126,172.27.18.127 VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=400 HCCL_SOCKET_IFNAME=data0.3001 GLOO_SOCKET_IFNAME=data0.3001 TP_SOCKET_IFNAME=data0.3001 'ASCEND_LOCAL_COMM_RES={"version":"1.3"}' VLLM_HOST_IP=172.27.18.126 HCCL_IF_IP=172.27.18.126 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash -c 'set -e source /usr/local/Ascend/ascend-toolkit/set_env.sh source "/usr/local/Ascend/cann-${CANN_VERSION}/share/info/ascendnpu-ir/bin/set_env.sh" source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"  exec "$@"' vllm /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/runtime-7b441e700e45/bin/python -m vllm.entrypoints.cli.main serve /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4 --served-model-name glm --host 172.27.18.126 --port 18100 --data-parallel-address 172.27.18.126 --data-parallel-rpc-port 19550 --kv-transfer-config '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_connector_extra_config": {"transfer_backend": "memfabric"}, "kv_port": 23600}' --config /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/vllm-ascend/pd-hisparse/p-dcp-d-hisparse/prefill.yaml
 306886   96500  0.0 python3         python3 /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/remote_process.py 172.27.18.126 18100 1796374207.0 dfb4db12578bb5b2f29f4e4ad3e103f53b70430af20bda4b4770e4baa0ccb510 TRITON_CACHE_DIR PROMETHEUS_MULTIPROC_DIR env NO_PROXY=127.0.0.1,localhost,172.27.18.126,172.27.18.127 no_proxy=127.0.0.1,localhost,172.27.18.126,172.27.18.127 VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=400 HCCL_SOCKET_IFNAME=data0.3001 GLOO_SOCKET_IFNAME=data0.3001 TP_SOCKET_IFNAME=data0.3001 ASCEND_LOCAL_COMM_RES={"version":"1.3"} VLLM_HOST_IP=172.27.18.126 HCCL_IF_IP=172.27.18.126 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash -c set -e source /usr/local/Ascend/ascend-toolkit/set_env.sh source "/usr/local/Ascend/cann-${CANN_VERSION}/share/info/ascendnpu-ir/bin/set_env.sh" source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"  exec "$@" vllm /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/runtime-7b441e700e45/bin/python -m vllm.entrypoints.cli.main serve /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4 --served-model-name glm --host 172.27.18.126
--port 18100 --data-parallel-address 172.27.18.126 --data-parallel-rpc-port 19550 --kv-transfer-config {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_connector_extra_config": {"transfer_backend": "memfabric"}, "kv_port": 23600} --config /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/vllm-ascend/pd-hisparse/p-dcp-d-hisparse/prefill.yaml
 322315  307404  0.3 VLLM::DPCoordin VLLM::DPCoordinator
 326099  307404  4.3 VLLM::EngineCor VLLM::EngineCore_DP0
 330576  307404  4.3 VLLM::EngineCor VLLM::EngineCore_DP1
 334993  307404  4.3 VLLM::EngineCor VLLM::EngineCore_DP2
 342475  307404  4.3 VLLM::EngineCor VLLM::EngineCore_DP3
 358923  330576 13.0 VLLM::Worker_DP VLLM::Worker_DP1_TP0_DCP0_EP2
 358924  342475 13.4 VLLM::Worker_DP VLLM::Worker_DP3_TP0_DCP0_EP6
 358929  334993 13.1 VLLM::Worker_DP VLLM::Worker_DP2_TP1_DCP1_EP5
 358931  334993 13.3 VLLM::Worker_DP VLLM::Worker_DP2_TP0_DCP0_EP4
 358932  330576 12.6 VLLM::Worker_DP VLLM::Worker_DP1_TP1_DCP1_EP3
 358933  342475 13.5 VLLM::Worker_DP VLLM::Worker_DP3_TP1_DCP1_EP7
 358942  326099 12.6 VLLM::Worker_DP VLLM::Worker_DP0_TP1_DCP1_EP1
 358943  326099 13.0 VLLM::Worker_DP VLLM::Worker_DP0_TP0_DCP0_EP0
2762222 2755144  0.0 grep            grep --color=auto VLLM
```

```
[lianqiuhu-a5-127] root@141-61-133-127:~# ps -eo pid,ppid,pcpu,comm,args | grep 'VLLM'
   3125       0  0.0 python3         python3 /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/remote_process.py 172.27.18.127 18200 1796374207.0 01309db5068a08107a9ceb8c001ac73e169e833f08f6bebcb6685019aa13b9c6 TRITON_CACHE_DIR PROMETHEUS_MULTIPROC_DIR env NO_PROXY=127.0.0.1,localhost,172.27.18.126,172.27.18.127 no_proxy=127.0.0.1,localhost,172.27.18.126,172.27.18.127 VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=400 HCCL_SOCKET_IFNAME=data0.3001 GLOO_SOCKET_IFNAME=data0.3001 TP_SOCKET_IFNAME=data0.3001 ASCEND_LOCAL_COMM_RES={"version":"1.3"} VLLM_HOST_IP=172.27.18.127 HCCL_IF_IP=172.27.18.127 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash -c set -e source /usr/local/Ascend/ascend-toolkit/set_env.sh source "/usr/local/Ascend/cann-${CANN_VERSION}/share/info/ascendnpu-ir/bin/set_env.sh" source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"  exec "$@" vllm /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/runtime-7b441e700e45/bin/python -m vllm.entrypoints.cli.main serve /mnt/share/weights/GLM-5.3-w4a4c8-mxfp4 --served-model-name glm --host 172.27.18.127 --port 18200 --data-parallel-address 172.27.18.127 --data-parallel-rpc-port 19551 --kv-transfer-config {"kv_connector": "MultiConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"connectors": [{"kv_connector": "HiSparseConnector", "kv_role": "kv_consumer", "kv_connector_extra_config": {"host_pool_gib": 64, "transfer_backend": "memfabric"}, "kv_port": 23700}, {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "kv_connector_extra_config": {"transfer_backend": "memfabric"}, "kv_port": 23700}]}, "kv_port": 23700} --config /home/jiangyinzuo/trace-python-log/glm53-hisparse-pd/driver-126-127/code/dev/multi_machine_pd_experiment/vllm-ascend/pd-hisparse/p-dcp-d-hisparse/decode.yaml
   3936    3257  0.3 VLLM::DPCoordin VLLM::DPCoordinator
   3987    3257 73.0 VLLM::EngineCor VLLM::EngineCore_DP0
   4038    3257 73.3 VLLM::EngineCor VLLM::EngineCore_DP1
   4096    3257 73.7 VLLM::EngineCor VLLM::EngineCore_DP2
   4154    3257 74.0 VLLM::EngineCor VLLM::EngineCore_DP3
   4238    4154  180 VLLM::Worker_DP VLLM::Worker_DP3_TP0_EP6
   4239    4038  179 VLLM::Worker_DP VLLM::Worker_DP1_TP0_EP2
   4240    4038  215 VLLM::Worker_DP VLLM::Worker_DP1_TP1_EP3
   4241    3987  181 VLLM::Worker_DP VLLM::Worker_DP0_TP0_EP0
   4242    3987  218 VLLM::Worker_DP VLLM::Worker_DP0_TP1_EP1
   4243    4096  182 VLLM::Worker_DP VLLM::Worker_DP2_TP0_EP4
   4244    4154  217 VLLM::Worker_DP VLLM::Worker_DP3_TP1_EP7
   4245    4096  217 VLLM::Worker_DP VLLM::Worker_DP2_TP1_EP5
  21079    6868  0.0 grep            grep --color=auto VLLM
```

命中？
"'HiSparse hot-buffer hits': (\d+), 'HiSparse hot-buffer misses': (\d+), 'HiSparse host-to-device bytes': (\d+), 'HiSparse host KV cache usage %': ([\d.]+)"

698 (EngineCore_DP0 pid=3987) INFO 12-04 05:08:47 [layout.py:437] HiSparse HMA: 64.0 GiB host source (10492 blocks), 19.2 GiB shared GPU indexer/resident/hot pool (57697 blocks).
699 (EngineCore_DP0 pid=3987) INFO 12-04 05:08:47 [layout.py:437] HiSparse HMA: 64.0 GiB host source (10492 blocks), 19.2 GiB shared GPU indexer/resident/hot pool (57698 blocks).
719 (EngineCore_DP2 pid=4096) INFO 12-04 05:08:48 [layout.py:437] HiSparse HMA: 64.0 GiB host source (10492 blocks), 19.2 GiB shared GPU indexer/resident/hot pool (57698 blocks).
721 (EngineCore_DP2 pid=4096) INFO 12-04 05:08:48 [layout.py:437] HiSparse HMA: 64.0 GiB host source (10492 blocks), 19.2 GiB shared GPU indexer/resident/hot pool (57697 blocks).


 如果要临时中止，在 WSL 用启动实验的同一用户停止 systemd 单元：

```bash
systemctl --user stop glm53-gpqa-126-127-125137.service
```

 这会让编排器走正常清理流程，结束 AISBench，回收 Proxy、D 和 P，并尝试归档已落盘的预测。直接杀容器里的 worker 或用 kill -9 容易跳过归档。停完可以用下面的命令核对日志：

```bash
journalctl --user -u glm53-gpqa-126-127-125137.service -n 40 --no-pager
```

 之后想接着跑剩下的题，AISBench 原生 --reuse 20261204_051137 可以在原测评目录里复用已保存的成功预测。编排入口的 --step 14 粒度是整条 GPQA 测评，用新输出目录执行会从第 1 道重新跑。等待归档结束后再续跑。本次运行目录
 (/home/j00958433/trace-python-log/glm53-hisparse-pd/20261204-125137-126-127-gpqa)
