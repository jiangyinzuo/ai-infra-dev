## MemFabric的通信方式

| 配置值 | 通信方式 | 适用场景 |
|---|---|---|---|
| sdma | SDMA 设备间搬运 | 默认值；A3 系列、HCCS 场景 |
| device_rdma | Device RDMA/RoCE | A2 RoCE 等 RDMA 场景，也可用于部分 A3 配置 |
| device_urma | Device URMA/UB | Ascend 950PR、950DT 等 UB 场景 |

```mermaid
flowchart LR
    A["MemFabric DEVICE_URMA"]
    B["HCOMM 创建端点、注册内存、提交URMA Read"]
    C["UB 承载数据，本次使用UBC_CTP"]
    D["直连：两张 NPU通过卡间链路通信"]
    E["CLOS：流量经 UB交换网络转发"]

    A --> B
    B --> C
    C --> D
    C --> E
```

## Memfabric的GVA （Global Virtual Address）软件统一编址


