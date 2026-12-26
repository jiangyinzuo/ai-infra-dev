# 池化

KV Cache 池化（KV Pooling），本质是把原本绑死在单卡 NPU HBM、单个 vLLM 实例内部的 KVCache，
抽离出来放到一个跨卡/跨机/多级介质（DRAM、SSD 等）的共享存储池里统一管理和复用。

池化的好处：
- 跨实例复用前缀
- 突破单卡HBM容量瓶颈
- 存算解耦

## MemCache基本概念

**MetaService**: MemCache（memcache_hybrid）的中心元数据服务（控制面），

通常作为独立进程启动（配置文件 mmc-meta.conf，对应 Mooncake Store 里的 mooncake_master，或分布式存储里的 NameNode）。

作用：
- 不存实际KV字节数据，存元数据。
- Key 索引与状态：维护 key -> (所在节点/介质, GVA 地址, 大小, 是否已 commit) 的全局映射
- 空间分配与淘汰（Eviction）
- 租约管理（Lease）
- 集群归属

**LocalService**：数据面，配置文件mmc-local.conf

LocalService的两种部署模式
- Embedded模式（默认，A2 / 950 可用）：不是独立进程，直接内嵌在每个 vLLM worker进程里
- Standalone 存算分离模式（A3 强制要求）
    - 在每个节点上先独立启动一个 provider 进程
    - vLLM worker 进程内部仍会初始化一个 dram.size = 0GB、hbm.size = 0GB 的轻量 LocalService，作为纯客户端去读写远端 provider 的内存

作用：
- 贡献本地DRAM/HBM/SSD空间，执行实际的 GVA 拷贝（SDMA / URMA / RDMA）

## 池化可以跨哪些东西？

在 MemCache / MemFabric 的视角里，底层的“跨”首先指的是跨物理机 / 跨 MemCache 存储进程

所有接入同一个 MetaService 的机器把各自贡献的 DRAM/HBM 聚合成一个统一 KV 池（物理上可以是同机多卡、超节点内多机 HCCS/UB，或跨机 RDMA），

GVA是这个池子里的统一虚拟地址。

具体地，池化可以：

- 跨vLLM实例
- 跨P/D节点
- 跨TP/DP/PCP/PP Rank
    - TP共池：MLA去重，节省容量
    - DP共池：跨副本前缀共享（命中率收益高）
    - PP共池：确认所有pp stage的对应key都已经commit可读，才算这个block命中

### KV池化 vs. P2P（点对点）直传 vs. 组合用法

- KV池化：Prefill 写共享池、Decode 从池里读，Proxy编排操作顺序（Decode通过Proxy知道Prefill已经写完了）
- 点对点直传：PD直接互传
    - Pull
    - Push ZMQ Do
- 组合用法：Prefill侧KV Pool（AscendStore），做前缀复用 + layerwise offload；P->D P2P直传（Push）

## 池化有哪些方式？

- 粒度：整请求批量存取（bulk） vs 逐层流水线（layerwise，use_layerwise=true）；
- 数据平面：GVA 平面（MemCache） vs Block-Key 平面（Mooncake Store）；
- 加载方式：同步 load vs 异步 load_async；
- 角色（kv_role）：kv_producer（只写/复用）、kv_consumer（只读）、kv_both（既读又写）。

## 池化流程

```python
class LayerwiseKVPoolWorker(BaseKVPoolWorker):
    def _process_save_for_layer_batch(
        self,
        requests: list[ReqMeta],
        layer_id: int,
        group_id: int = 0,
        layer_idx_in_group: int = 0,
    ) -> None:
        if not self._is_layerwise_save_owner(group_id):
            return
        block_size = get_group_block_size(self.grouped_block_size, group_id)
        request_block_ranges = []
        for request in requests:
            if request.can_save is None or not request.can_save:
                continue
```

## 池化的两个Plane

- "block_key"：目前只有 MooncakeBackend（其子类 MooncakeMemfabricBackend 显式覆写为 None，不走 layerwise）。
    - self.use_block_key_layerwise #27202 中
- "gva"：目前只有 MemcacheBackend。
