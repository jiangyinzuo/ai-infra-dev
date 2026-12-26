[API文档](https://ascend-memcache.readthedocs.io/zh-cn/latest/developer_guide/design_documents/GVA%E7%9B%B4%E6%8E%A5%E8%AF%BB%E5%86%99%E5%8A%9F%E8%83%BD%E8%AE%BE%E8%AE%A1%E6%96%87%E6%A1%A3/#3523-batch_copy_layers)

## MemCache配置文件

ock.mmc.local_service.protocol 可以设为分层协议，

`device_sdma:device_rdma`代表同超节点内走SDMA，跨超节点内走RDMA

## MemCache层的抽象

MmcMemBlob
```cpp
class MmcMemBlob final : public MmcReferable {
    const uint32_t rank_;              /* rank id of the blob located */
    const uint64_t gva_;               /* global virtual address */
    const uint64_t size_;              /* data size of the blob */
    const uint64_t allocSize_;         /* actual allocated size (aligned, may differ from size_) */
    const enum MediaType mediaType_;   /* media type where blob located */
    BlobState state_{BlobState::NONE}; /* state of the blob */
    uint32_t flags_{0};                /* bit 0: rewarm flag */
    MmcMetaLeaseManager metaLeaseManager_;
    static const StateTransTable stateTransTable_;
    /* (rank, media) 反向索引内嵌双向链字段：由 MmcRankBlobIndex 在 Attach/Unhook 中维护，
     * 仅当 InRankBlobIndex() 为真时有效；非 const：挂入/摘除在 blob 生命周期内切换 */
    /* owning meta kept alive by a strong ref while linked；读写均须持有对应 loc 锁 */
    MmcMemObjMeta *rankBlobOwner_{nullptr};
    MmcMemBlob *rankBlobPrev_{nullptr}; /* prev blob in the embedded doubly-linked list */
    MmcMemBlob *rankBlobNext_{nullptr}; /* next blob in the embedded doubly-linked list */
```

Blob状态机
```cpp
/**
 state machine:
NONE -----> ALLOCATED -----------
                |               |
                |               |
                |               |
            READABLE -----> REMOVING -----> NONE
*/
enum BlobState : uint8_t {
    ALLOCATED,
    READABLE,
    REMOVING,
    NONE,
};
```


```cpp
class MmcMemObjMeta : public MmcReferable {
    Result UpdateBlobsState(const std::string &key, const MmcBlobFilterPtr &filter, uint64_t operateId,
                            BlobActionResult actRet);
```

## Python Binding

```cpp
void BindObjectStore(py::module_ &m, const ReplicateConfig &defaultConfig)
{
    auto store = py::class_<MmcacheStore>(m, "DistributedObjectStore");
    BindStoreLifecycle(store);
    BindStoreBuffers(store);
    BindStoreBatchGetInto(store);
    BindStoreGetIntoLayers(store);
    BindStoreBatchGetIntoLayers(store);
    BindStoreLocalIdAndPutFrom(store, defaultConfig);
    BindStoreBatchPutFrom(store, defaultConfig);
    BindStorePutFromLayers(store, defaultConfig);
    BindStoreBatchPutFromLayers(store, defaultConfig);
    BindStoreAllocationAndCopy(store, defaultConfig);
    BindStoreArrayCopyLayers(store);
    BindStoreListCopyLayers(store);
    BindStoreWriteAndPut(store, defaultConfig);
    BindStoreGet(store);
}
```

### 示例

```python
import torch
import torch_npu
from memcache_hybrid import DistributedObjectStore

L2G, G2L = 0, 1
MB = 1024 * 1024
keys = ["blk_0", "blk_1"]

store = DistributedObjectStore()
store.init(device_id=0)

# 本地 3 层 HBM buffer（每层 2 个 block，每块 1 MiB）
src = [torch.randn(2, MB // 2, dtype=torch.bfloat16, device="npu:0") for _ in range(3)]
dst = [torch.empty_like(t) for t in src]
for t in src + dst:
    store.register_buffer(t.data_ptr(), t.numel() * t.element_size())

# ================= 1. 写：分配 -> 逐层 copy -> 提交可见 =================
# 每个 key 分配 3 MiB，拿到两个起始 GVA（此时对象处于 ALLOCATED，读不到）
gvas = store.batch_alloc(keys, [3 * MB, 3 * MB], media=1, leaseTtlMs=5000)

# 逐层写到 gva + layer * 1MiB
for layer in range(3):
    store.batch_copy(
        [gvas[0] + layer * MB, gvas[1] + layer * MB],         # 目标 GVA
        [src[layer][0].data_ptr(), src[layer][1].data_ptr()], # 源 HBM 地址
        [MB, MB],
        direct=L2G,
    )

# 3 层全写完，显式提交（ALLOCATED -> READABLE，从此外部可查可读）
store.batch_write_finish(keys, [0, 0])


# ================= 2. 读：查 GVA -> 加租约 -> 逐层 copy -> 放租约 =================
infos = store.batch_get_key_info(keys)
read_gvas = [infos[0].gva_list()[0], infos[1].gva_list()[0]]

# 加 1 次读租约，保护下面 3 层的读取不被驱逐
store.batch_add_lease(keys, leaseTtlMs=5000)

for layer in range(3):
    store.batch_copy(
        [read_gvas[0] + layer * MB, read_gvas[1] + layer * MB], # 源 GVA
        [dst[layer][0].data_ptr(), dst[layer][1].data_ptr()],   # 目标 HBM 地址
        [MB, MB],
        direct=G2L,
    )

# 读完释放租约
store.batch_remove_lease(keys)
```

## 具名的batch_alloc

batch_alloc 是具名的分配，需要传入key标识，不像匿名malloc。后续API用key来标识。

具名的好处：幂等性，去重

## 只保证单个key/GVA提交的原子性
批量提交（用户自行保证的）写入完成的keys，把对应 blob 从 ALLOCATED 翻转为 READABLE
- 只保证每个key翻转状态的原子性，不保证整个batch的原子性
- 批量为了减少RPC开销
`results = store.batch_write_finish(keys, res)`

## vLLM-Ascend侧保证多GVA的原子性

不对写做限制，读的时候需要所有KV都commit了，否则就（部分）重算。
