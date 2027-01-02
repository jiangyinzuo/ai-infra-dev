# HiSparse如何支持一个新模型

1. PD混部基本功能；
2. PD分离

## PD混部基本功能

参考PR
- [Kimi-K3.1 适配](https://github.com/vllm-project/vllm-ascend/pull/23038)
- [Kimi-K3.1 C8 Indexer 页打包降 PAD](https://github.com/vllm-project/vllm-ascend/pull/28665)
- [GLM-5.3-Flash 适配](https://github.com/vllm-project/vllm-ascend/pull/23263)
- [Qwen3.8-Flash-Next 适配](https://github.com/vllm-project/vllm-ascend/pull/23980)
- [GLM-5.4 适配](https://github.com/vllm-project/vllm-ascend/pull/28358)

### CPU静态元数据：改配置校验

- feature_validation.py: `def _validate_hisparse_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:`
- 特殊模型的校验，例如models/glm54/config.py: `def validate_glm54_config(vllm_config):`

### CPU静态元数据：在模型层声明SparseCacheRole

#### SparseCacheRole枚举

vllm启动时，vLLM Core 的 _partition_hisparse_specs 按 cache_role 把模型所有层分成三类：
- SparseCacheRole.SPARSE → 稀疏主 KV
    - Host
    - Resident, Hot (NPU)
- SparseCacheRole.INDEXER → 索引层
    - 留在 NPU 统一池，用来做 Top-K 检索，不卸载到 Host。
- None → 普通层（regular_groups）
    - 如 KDA、Tail Ring、独立滑窗，走常规分组，不进 HiSparse 卸载链路。

#### 适配get_kv_cache_config
##### 复用 MLA（如 GLM-5.3 / GLM-5.3-Flash / Kimi-K3.1），不需要改

vllm/vllm:vllm/model_executor/layers/attention/mla_attention.py:1822
```python
class MLAAttention(nn.Module, AttentionLayerBase):
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
```

C8在这里。

vllm/vllm-ascend:vllm_ascend/attention/mla_v1.py:325-326
```python
class AscendMLAAttention(MLAAttention):
    def get_kv_cache_config(self, vllm_config: VllmConfig):
    def _get_hisparse_kv_cache_spec(self, spec: MLAAttentionSpec, hisparse_cache: Any) -> MLAAttentionSpec:
        """Publish Core's row-packed source spec and index-group leadership."""
        head_size = spec.head_size
        dtype = spec.dtype
        if getattr(self.impl, "enable_sparse_sfa_c8", False):
```

##### 自定义非 MLA 稀疏注意力（如 Qwen3.8-Flash-Next的QSA）

TODO: 能否把一些定义重构到上游vLLM？

非 MLA 层 Core 不会自动识别，需要自己在 get_kv_cache_config() 里显式写cache_role=SparseCacheRole.SPARSE

##### 独立 Indexer 层（声明 SparseCacheRole.INDEXER）

GLM-5.3-Flash 的 KPool 索引层

vllm/vllm-ascend:vllm_ascend/models/glm5next/kv_cache.py:64
```python
class Glm5NextIndexerCache(nn.Module, AttentionLayerBase):
    def get_kv_cache_spec(self, vllm_config: VllmConfig | None) -> KVCacheSpec:
            cache_role=SparseCacheRole.INDEXER if use_hisparse else None,
```

##### 不卸载到 Host 的辅助状态层（cache_role=None）

像 KPool Tail Ring、KDA/Mamba、独立滑动窗口这些应该留在 NPU 统一池、绝不能卸载到 Host 的层，只需做到：
- 不设 cache_role（默认None）
- 返回各自的 Manager（如 CircularBufferManager / MambaManager / SlidingWindowManager）。

GLM-5.3-Flash

vllm/vllm-ascend:vllm_ascend/models/glm5next/kv_cache.py:138
```python
class Glm5NextTailCache(nn.Module, AttentionLayerBase):
```

### CPU静态元数据：继承HiSparseLayout

#### HiSparseLayout

HiSparseLayout及其子类的作用：KVCache分组、规划Layout。

vllm/vllm-ascend:vllm_ascend/hisparse/layout.py:63-63
```python
class HiSparseLayout:                         # 基类：resolve_specs / finalize_specs / make_groups / adapt_groups
class Glm54HiSparseLayout(HiSparseLayout):    # 滑窗 + 双 bank 窗口留存对齐
class HybridSFAHiSparseLayout(HiSparseLayout):# SFA + KDA/Mamba 混合装箱（_HiSparseMambaGroup）
class PooledSFAHiSparseLayout(HiSparseLayout):# KPool + Tail Ring 等池化稀疏布局

```

HiSparseLayout及其子类，
决定：
- KVCacheGroup
    - HiSparseLayout.make_groups产出最终的`list[KVCacheGroup]`
- KVCacheSpec物理块/步长布局（Slab 步长、对齐、页打包）
    - HiSparseLayout.resolve_specs产出KVCacheSpec

不决定：
- 张量轴序布局（KVCacheLayout，如 BLHNC / BLNHC / NHD）：不决定，只读取

HiSparse的HotPage、ResidentPage等是从`HiSparseLayout.resolve_specs`定义的
```
  󰌗 HiSparseHotPageSpec
    󰌗 HiSparsePageSpec
      󰌗 KVCacheSpec
        󰌗 object
```

**NOTE:** 注意Layout规划，减少内部碎片。参考[Kimi-K3.1优化Layout](https://github.com/vllm-project/vllm-ascend/pull/28665)

### NPU Worker初始化：绑定KVCache Views

源头是这个函数
```python
class AscendHiSparseBackend(HiSparseBackend):
    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
```

但有很多方法加入到了binding.py。这个文件的抽象可能不是很好，未来可以重构。

vllm_ascend/hisparse/binding.py

### Attention桥接

### 底层算子适配

## PD分离

参考PR
- [GLM-5.3-Flash 适配](https://github.com/vllm-project/vllm-ascend/pull/28991)
- [Qwen3.8-Flash-Next 适配](https://github.com/vllm-project/vllm-ascend/pull/23998)
- [Qwen3.8-Flash-Next TP不对等 适配](https://github.com/vllm-project/vllm-ascend/pull/27370)
- [GLM-5.4 适配](https://github.com/vllm-project/vllm-ascend/pull/28254)

假设新模型的PD混部基本功能已经适配完成

### 1. 新增_HiSparseCacheKind

vllm/vllm-ascend:vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py
```python
class _HiSparseCacheKind(Enum):
    SFA = auto() # Sparse MLA + SFA
    QSA = auto() # Qwen QSA
    POOLED = auto() # KPool 池化压缩 Indexer, GLM-5.3 flash
```
