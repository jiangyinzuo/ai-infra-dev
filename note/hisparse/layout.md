vllm_ascend/hisparse/layout.py定义了很多HiSparseLayout

vllm/vllm-ascend:vllm_ascend/hisparse/layout.py:63-63
```python
class HiSparseLayout:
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

