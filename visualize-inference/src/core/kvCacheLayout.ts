/**
 * Exact port of `vllm/v1/kv_cache_layout.py` (RFC #42082) and vLLM / vLLM-Ascend layout gating rules.
 * Logical 5D shape is always [L, B, H, N, C].
 */

export type KVCacheLayoutName = 'LBNHC' | 'LBHNC' | 'LHBNC' | 'BLHNC' | 'BLNHC' | 'BHLNC'
type LogicalAxisId = 'L' | 'B' | 'H' | 'N' | 'C'

export interface KVCacheLayoutSpec {
  name: KVCacheLayoutName
  /** Physical memory order from outermost (largest stride) to innermost (contiguous 1 B). */
  physicalAxes: readonly [LogicalAxisId, LogicalAxisId, LogicalAxisId, LogicalAxisId, LogicalAxisId]
  /** 4D per-layer cache view physical axis order (L removed). */
  layerViewAxes: readonly [LogicalAxisId, LogicalAxisId, LogicalAxisId, LogicalAxisId]
  isLayerCompact: boolean
  isBlockContiguous: boolean
  isBlockCompact: boolean
  isBlockOutermost: boolean
  innerOrderTag: 'NHD' | 'HND' | 'Head-Split'
  brief: string
}

export const ALL_KV_CACHE_LAYOUTS: readonly KVCacheLayoutSpec[] = [
  {
    name: 'LBNHC',
    physicalAxes: ['L', 'B', 'N', 'H', 'C'],
    layerViewAxes: ['B', 'N', 'H', 'C'],
    isLayerCompact: true,
    isBlockContiguous: false,
    isBlockCompact: true,
    isBlockOutermost: false,
    innerOrderTag: 'NHD',
    brief: '按层连续 + 块内 Token 优先（NHD）；Ascend 非 HiSparse 及 HiSparse Host 源池默认',
  },
  {
    name: 'LBHNC',
    physicalAxes: ['L', 'B', 'H', 'N', 'C'],
    layerViewAxes: ['B', 'H', 'N', 'C'],
    isLayerCompact: true,
    isBlockContiguous: true,
    isBlockCompact: true,
    isBlockOutermost: false,
    innerOrderTag: 'HND',
    brief: '按层连续 + 块内 Head 优先（HND）；逻辑 [L,B,H,N,C] 恒等排布',
  },
  {
    name: 'LHBNC',
    physicalAxes: ['L', 'H', 'B', 'N', 'C'],
    layerViewAxes: ['H', 'B', 'N', 'C'],
    isLayerCompact: true,
    isBlockContiguous: false,
    isBlockCompact: false,
    isBlockOutermost: false,
    innerOrderTag: 'Head-Split',
    brief: '按层连续但 H 插在 B 外层；单页按头拆散，仅单一同构 HNC 组可用',
  },
  {
    name: 'BLHNC',
    physicalAxes: ['B', 'L', 'H', 'N', 'C'],
    layerViewAxes: ['B', 'H', 'N', 'C'],
    isLayerCompact: false,
    isBlockContiguous: true,
    isBlockCompact: true,
    isBlockOutermost: true,
    innerOrderTag: 'HND',
    brief: '按块（Slab）最外层 + HND；HiSparse 设备统一池与异构混部默认布局',
  },
  {
    name: 'BLNHC',
    physicalAxes: ['B', 'L', 'N', 'H', 'C'],
    layerViewAxes: ['B', 'N', 'H', 'C'],
    isLayerCompact: false,
    isBlockContiguous: false,
    isBlockCompact: true,
    isBlockOutermost: true,
    innerOrderTag: 'NHD',
    brief: '按块（Slab）最外层 + NHD；当 H=1（MLA/C8 Indexer）时与 BLHNC 字节等价',
  },
  {
    name: 'BHLNC',
    physicalAxes: ['B', 'H', 'L', 'N', 'C'],
    layerViewAxes: ['B', 'H', 'N', 'C'],
    isLayerCompact: false,
    isBlockContiguous: false,
    isBlockCompact: false,
    isBlockOutermost: true,
    innerOrderTag: 'Head-Split',
    brief: '按块最外层但 H 夹在 B 与 L 间；页内跨头不连续，仅单一同构组可用',
  },
]

const LAYOUT_BY_NAME = new Map<KVCacheLayoutName, KVCacheLayoutSpec>(ALL_KV_CACHE_LAYOUTS.map(l => [l.name, l]))

export function getKVCacheLayoutSpec(name: KVCacheLayoutName): KVCacheLayoutSpec {
  return LAYOUT_BY_NAME.get(name) ?? ALL_KV_CACHE_LAYOUTS[0]
}

export interface ModeLayoutPolicy {
  defaultLayout: KVCacheLayoutName
  allowedLayouts: readonly KVCacheLayoutName[]
  /** HiSparse Host pool always uses LBNHC (`vllm/v1/hisparse/layout.py:522`). */
  hostFixedLayout: KVCacheLayoutName | null
  disabledReason: (layout: KVCacheLayoutSpec) => string | null
}

/**
 * Exact layout eligibility per KvManager mode grounded in:
 * - `vllm/v1/core/kv_cache_planning.py::filter_kv_cache_layouts` (mixed HNC -> requires is_block_compact)
 * - `vllm/v1/hisparse/layout.py::_build_hisparse_kv_cache_tensors` (HiSparse -> requires is_block_outermost)
 * - `vllm_ascend/hisparse/layout.py::_can_pack_indexer` (requires is_block_outermost && is_block_compact)
 * - `vllm_ascend/attention/indexer_kpool.py::_SUPPORTED_KV_CACHE_LAYOUTS` (LBNHC, LBHNC, BLHNC)
 */
export function getModeLayoutPolicy(mode: string, mainKvFormat?: string | null): ModeLayoutPolicy {
  if (mode === 'paged') {
    if (mainKvFormat === 'int8_c8' || mainKvFormat === 'c8_mxfp') {
      const allowed: readonly KVCacheLayoutName[] = ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC']
      const fmtLabel = mainKvFormat === 'c8_mxfp' ? 'C8_MXFP' : 'QFA INT8'
      return {
        defaultLayout: 'LBHNC',
        allowedLayouts: allowed,
        hostFixedLayout: null,
        disabledReason: spec =>
          allowed.includes(spec.name)
            ? null
            : `${spec.name} 非 block_compact（H 轴拆散单页连续性），${fmtLabel} PA_NZ packet 须按单块连续步长切分视图（create_cache_component_views），不支持按头拆块`,
      }
    }
    return {
      defaultLayout: 'LBNHC',
      allowedLayouts: ['LBNHC', 'LBHNC', 'LHBNC', 'BLHNC', 'BLNHC', 'BHLNC'],
      hostFixedLayout: null,
      disabledReason: () => null,
    }
  }
  if (mode === 'glm53') {
    const allowed: readonly KVCacheLayoutName[] = ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC']
    return {
      defaultLayout: 'LBNHC',
      allowedLayouts: allowed,
      hostFixedLayout: null,
      disabledReason: spec =>
        allowed.includes(spec.name)
          ? null
          : `${spec.name} 非 block_compact（H 维度拆散单页连续性），GLM-5.3 含 MLA + Indexer 异构 HNC 形状，被 filter_kv_cache_layouts 过滤`,
    }
  }
  if (mode === 'kimi_k31') {
    const allowed: readonly KVCacheLayoutName[] = ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC']
    return {
      defaultLayout: 'BLHNC',
      allowedLayouts: allowed,
      hostFixedLayout: null,
      disabledReason: spec =>
        allowed.includes(spec.name)
          ? null
          : `${spec.name} 非 block_compact（H 维度拆散单页连续性），Kimi K3.1 含 MLA + Indexer + KDA 异构 HNC 形状，被 filter_kv_cache_layouts 过滤`,
    }
  }
  if (mode === 'glm53_flash') {
    const allowed: readonly KVCacheLayoutName[] = ['LBNHC', 'LBHNC', 'BLHNC']
    return {
      defaultLayout: 'LBNHC',
      allowedLayouts: allowed,
      hostFixedLayout: null,
      disabledReason: spec => {
        if (allowed.includes(spec.name)) return null
        if (!spec.isBlockCompact) {
          return `${spec.name} 非 block_compact，无法支撑 GLM-5.3-Flash 异构 HNC 混部（filter_kv_cache_layouts）`
        }
        return `indexer_kpool.py 仅支持 (LBNHC, LBHNC, BLHNC)，不包含 ${spec.name}`
      },
    }
  }
  if (mode === 'hisparse') {
    const allowed: readonly KVCacheLayoutName[] = ['BLHNC']
    return {
      defaultLayout: 'BLHNC',
      allowedLayouts: allowed,
      hostFixedLayout: 'LBNHC',
      disabledReason: spec => {
        if (allowed.includes(spec.name)) return null
        if (!spec.isBlockOutermost) {
          return `HiSparse 设备池要求 is_block_outermost=True（vllm/v1/hisparse/layout.py），${spec.name} 为按层最外层`
        }
        if (!spec.isBlockCompact) {
          return `HiSparse 混部要求 is_block_compact=True，${spec.name} 按头拆散层`
        }
        return `Pooled KPool Indexer 在 HiSparse 设备池固定使用 BLHNC（indexer_kpool.py ∩ block_outermost）`
      },
    }
  }
  // glm53_c8_hisparse & kimi_k31_hisparse: HiSparse device pool requires block_outermost && block_compact
  const allowed: readonly KVCacheLayoutName[] = ['BLHNC', 'BLNHC']
  return {
    defaultLayout: 'BLHNC',
    allowedLayouts: allowed,
    hostFixedLayout: 'LBNHC',
    disabledReason: spec => {
      if (allowed.includes(spec.name)) return null
      if (!spec.isBlockOutermost) {
        return `HiSparse 设备池要求 is_block_outermost=True（vllm/v1/hisparse/layout.py），${spec.name} 无法按块跨组共享 Slab`
      }
      return `HiSparse 打包与异构混部要求 is_block_compact=True，${spec.name} 的 H 维度插在 B 与 L 之间导致单页不连续`
    },
  }
}

export interface LayoutAxisDetail {
  axis: LogicalAxisId
  name: string
  size: number
  sizeLabel: string
  /** Optional multi-line breakdown for heterogeneous multi-spec axes (e.g. C for MLA + Indexer). */
  sizeLines?: string[]
  strideBytes: number
  color: string
  /** Optional multi-view breakdown shown on hover (e.g. BLNHC Slab holding MLA + Indexer). */
  detailTip?: string
}

const AXIS_META: Record<LogicalAxisId, { name: string; color: string }> = {
  B: { name: 'num_blocks (Slab)', color: '#b26219' },
  L: { name: 'num_layers', color: '#2d62c6' },
  H: { name: 'num_kv_heads', color: '#6d3fb3' },
  N: { name: 'block_size / states', color: '#008368' },
  C: { name: 'content_bytes', color: '#334155' },
}

/**
 * Compute exact per-axis byte strides from innermost (C = 1 B) to outermost
 * for a given 5D layout permutation and concrete group dimensions.
 */
export function computeLayoutAxisDetails(
  layout: KVCacheLayoutSpec,
  dims: {
    L: number
    B: number
    H: number
    N: number
    C: number
    /** Shared pool slab stride (used as B stride when block-outermost and > L*H*N*C). */
    sharedSlabStrideBytes: number
  },
): {
  axes: LayoutAxisDetail[]
  layerStrideBytes: number
  blockStrideBytes: number
  headStrideBytes: number
  tokenStrideBytes: number
} {
  const sizes: Record<LogicalAxisId, number> = {
    L: Math.max(1, dims.L),
    B: Math.max(1, dims.B),
    H: Math.max(1, dims.H),
    N: Math.max(1, dims.N),
    C: Math.max(1, dims.C),
  }
  const sizeLabels: Record<LogicalAxisId, string> = {
    L: `${sizes.L} 层`,
    B: `${sizes.B} 块`,
    H: `${sizes.H} 头`,
    N: `${sizes.N} tokens`,
    C: `${sizes.C} B`,
  }

  // Walk right-to-left (innermost to outermost) to compute exact physical strides
  const strides: Record<LogicalAxisId, number> = { L: 0, B: 0, H: 0, N: 0, C: 1 }
  let running = 1
  for (let i = layout.physicalAxes.length - 1; i >= 0; i--) {
    const axis = layout.physicalAxes[i]
    if (axis === 'B' && layout.isBlockOutermost) {
      running = Math.max(running, dims.sharedSlabStrideBytes)
    }
    strides[axis] = running
    running *= sizes[axis]
  }

  const axes: LayoutAxisDetail[] = layout.physicalAxes.map(axis => ({
    axis,
    name: AXIS_META[axis].name,
    size: sizes[axis],
    sizeLabel: sizeLabels[axis],
    strideBytes: strides[axis],
    color: AXIS_META[axis].color,
  }))

  return {
    axes,
    layerStrideBytes: strides.L,
    blockStrideBytes: strides.B,
    headStrideBytes: strides.H,
    tokenStrideBytes: strides.N,
  }
}
