import {
  ALL_KV_CACHE_LAYOUTS,
  computeLayoutAxisDetails,
  getKVCacheLayoutSpec,
  getModeLayoutPolicy,
  type KVCacheLayoutName,
  type KVCacheLayoutSpec,
  type LayoutAxisDetail,
} from '../../core/kvCacheLayout.ts'
import { evaluateKvConstraints, type KvConstraintItem } from './kvConstraints.ts'
import {
  buildPackingChoices,
  buildPartsForKind,
  classifyRegionKind,
  describeContentBytesFormula,
  describeSpecViewStrides,
  resolveCacheMode,
  resolveStaticScaleAndNote,
  type ComponentPackingId,
  type SpecViewDetail,
} from './kvFormatSpecs.ts'
import { formatByteSize, type KvManagerSnapshot } from './kvManagerModel.ts'

interface SlabByteSegment {
  id: string
  /** Associated `SpecViewDetail.id` when clickable (null for PAD / Null / Free). */
  specId: string | null
  label: string
  detail: string
  bytes: number
  color: string
  isPad: boolean
  /** True for the concrete single-layer row that serves as the byte-conserved Stage 1 -> Stage 2 zoom anchor. */
  isZoomAnchor: boolean
  /** True for a collapsed multi-layer tail row (`其余 L-1 层`), keeping total Slab bytes strictly conserved. */
  isCollapsedTail: boolean
  layers: number | null
  contentBytes: number | null
  offsetBytes: number | null
}

interface KernelBlockItem {
  kernelBlockId: number
  subIndex: number
  parentPageSlot: number | null
  logicalBlockIndex: number | null
  tokenSpanLabel: string
  /** Bytes of 1 single-layer kernel page for the active Spec view. */
  layerKernelBytes: number
  shared: boolean
}

interface LayoutChoiceItem {
  spec: KVCacheLayoutSpec
  allowed: boolean
  active: boolean
  disabledReason: string | null
}

export interface MemoryAnatomyView {
  /** Active 5D physical KV cache layout (`vllm/v1/kv_cache_layout.py`). */
  activeLayout: KVCacheLayoutSpec
  /** True inner axis order inside one kernel block (PA_NZ forces H-outer even under LBNHC/BLNHC). */
  effectiveInnerOrderTag: 'HND' | 'NHD' | 'Head-Split'
  /** True when active PA_NZ packet overrides an outer NHD pool layout (`del layout` in runtime view builder). */
  isPaNzOverridesInnerOrder: boolean
  /** Real vLLM-Ascend format / geometry / layout constraints & violations for current configuration. */
  constraints: KvConstraintItem[]
  layoutChoices: LayoutChoiceItem[]
  layoutAxes: LayoutAxisDetail[]
  layoutLayerStrideBytes: number
  layoutBlockStrideBytes: number
  layoutHeadCount: number
  layoutTokenSlots: number
  layoutContentBytes: number
  layoutLayerCount: number
  stageLayerStart: number
  kvHeadStart: number
  /** Independent `KVCacheTensor` views inside this group (e.g. MLA + Indexer in GLM-5.3). */
  specViews: SpecViewDetail[]
  activeSpecId: string | null
  activeSpecView: SpecViewDetail | null
  /** True when Column 3's active Layer splits into contiguous component planes (`contiguous_cache_components = True`). */
  isSplitComponentPlanes: boolean
  /** True when 1 page is block-compact and can be optically zoomed into ComponentZoomBox (false for LHBNC / BHLNC). */
  canInspectComponents: boolean
  /** Selected physical block ID (auto-falls back to first active/shared block when none clicked). */
  inspectedBlockId: number
  inspectedBlockState: 'null' | 'shared' | 'active' | 'cached_free' | 'free'
  inspectedGroupId: string | null
  inspectedGroupColor: string
  inspectedBlockHash: string | null
  inspectedBlockHashFull: string | null
  isPackedSlab: boolean
  packedPagesCount: number
  /** Whether `create_kv_cache_views` allows splitting 1 manager block into >1 kernel blocks (`LB*` compact only). */
  canSplitSubBlocks: boolean
  subBlockLockReason: string | null
  /** Candidate `kernel_block_size` values that evenly divide the group's logical `block_size`. */
  supportedKernelBlockSizes: number[]
  effectiveKernelBlockSize: number
  groupLogicalBlockSize: number
  /** Sub-blocks per logical page (`groupLogicalBlockSize / effectiveKernelBlockSize`). */
  subBlocksPerLogicalPage: number
  strideBytes: number
  /** Linear byte segments inside this single physical slab (layers / collapsed tails / PAD). */
  slabSegments: SlabByteSegment[]
  /** Concrete Kernel Blocks exposed to Attention / Indexer kernels from this physical slab. */
  kernelBlocks: KernelBlockItem[]
  /** Canonical vLLM `KVCacheTensor` address equation for this slab. */
  addressFormula: string
  /** Concrete numeric substitution of the address equation. */
  addressNumeric: string
  /** Queue statistics & live Slab buckets for `FreeKVCacheBlockQueue` (O(1) doubly-linked list). */
  freeQueueSummary: {
    totalSlots: number
    nullCount: number
    pinnedCount: number
    cachedEvictableCount: number
    cleanFreeCount: number
    evictHeadBlockId: number | null
    lruTailBlockId: number | null
    hasPackedSlabs: boolean
    pinnedBlocks: { blockId: number; refCount: number; state: 'active' | 'shared'; groupColor: string }[]
    cleanFreeIds: number[]
    cachedFreeBlocks: { blockId: number; blockHash: string; groupColor: string }[]
  }
}

/** Return valid kernel_block_size choices (powers of 2 >= 16 dividing `logicalBlockSize`). */
export function getSupportedKernelBlockSizes(logicalBlockSize: number): number[] {
  const candidates = [logicalBlockSize, 128, 64, 32, 16]
  const valid = new Set<number>()
  for (const bs of candidates) {
    if (bs >= 16 && bs <= logicalBlockSize && logicalBlockSize % bs === 0) {
      valid.add(bs)
    }
  }
  if (valid.size === 0) valid.add(logicalBlockSize)
  return [...valid].sort((a, b) => b - a)
}

type DeviceCol = KvManagerSnapshot['deviceColumns'][number]
type DeviceRegion = DeviceCol['regions'][number]
type PhysBlk = KvManagerSnapshot['physicalBlocks'][number]

function resolveRegionSlotGeometry(
  region: DeviceRegion,
  snap: KvManagerSnapshot,
  groupLogicalBlockSize: number,
  effectiveKernelBlockSize: number,
  subBlocksPerLogicalPage: number,
): { heads: number; fullN: number; kernelN: number } {
  const isGqa = region.id === 'full-attn' || region.id === 'gqa'
  const isKda = region.id.startsWith('kda-state')
  const isTail = region.id === 'kpool-tail'
  const isFlashKpool = region.id === 'flash-kpool'
  const isHiSparseKpool = snap.mode === 'hisparse' && region.id === 'indexer'

  const heads = isGqa ? snap.gqaKvHeads : isKda ? snap.localQHeads : 1
  if (isKda) return { heads, fullN: 1, kernelN: 1 }
  if (isTail) {
    const slots = 2 * snap.csaCompressRatio
    return { heads, fullN: slots, kernelN: slots }
  }
  if (isFlashKpool) {
    const fullN = snap.compressedRowsPerBlock ?? Math.max(1, Math.ceil(groupLogicalBlockSize / snap.csaCompressRatio))
    return { heads, fullN, kernelN: Math.max(1, Math.round(fullN / subBlocksPerLogicalPage)) }
  }
  if (isHiSparseKpool) {
    const fullN = snap.compressedRowsPerBlock ?? groupLogicalBlockSize
    return { heads, fullN, kernelN: Math.max(1, Math.round(fullN / subBlocksPerLogicalPage)) }
  }
  if (region.id === 'glm53-indexer' && snap.workerSlice.parallel.dcpSize > 1) {
    const rep = snap.workerSlice.parallel.dcpSize
    return { heads, fullN: groupLogicalBlockSize * rep, kernelN: effectiveKernelBlockSize * rep }
  }
  return { heads, fullN: groupLogicalBlockSize, kernelN: effectiveKernelBlockSize }
}

function buildSpecViews(args: {
  snap: KvManagerSnapshot
  inspectedCol: DeviceCol | null
  activeLayout: KVCacheLayoutSpec
  groupLogicalBlockSize: number
  effectiveKernelBlockSize: number
  subBlocksPerLogicalPage: number
  strideBytes: number
  requestedPacking: ComponentPackingId | null
}): SpecViewDetail[] {
  const {
    snap,
    inspectedCol,
    activeLayout,
    groupLogicalBlockSize,
    effectiveKernelBlockSize,
    subBlocksPerLogicalPage,
    strideBytes,
    requestedPacking,
  } = args
  if (!inspectedCol) return []

  const isHiSparseMode =
    snap.mode === 'glm53_c8_hisparse' || snap.mode === 'hisparse' || snap.mode === 'kimi_k31_hisparse'
  const isPackedIndexer = inspectedCol.id === 'indexer' && inspectedCol.regions.length > 1
  const packedPageStride = isPackedIndexer ? Math.round(strideBytes / inspectedCol.regions.length) : strideBytes
  const numBlocks = snap.physicalBlocks.length
  const views: SpecViewDetail[] = []
  let byteOffset = 0

  for (const region of inspectedCol.regions) {
    const { heads, fullN, kernelN } = resolveRegionSlotGeometry(
      region,
      snap,
      groupLogicalBlockSize,
      effectiveKernelBlockSize,
      subBlocksPerLogicalPage,
    )
    const contentBytes = Math.max(1, Math.round(region.layerBytes / Math.max(1, heads * fullN)))
    const kernelPageBytes = Math.max(1, Math.round(region.layerBytes / subBlocksPerLogicalPage))
    const layerStrideBytes = activeLayout.isBlockOutermost ? region.layerBytes : numBlocks * region.layerBytes
    const blockStrideBytes = activeLayout.isBlockOutermost
      ? isPackedIndexer
        ? packedPageStride
        : strideBytes
      : kernelPageBytes

    const kind = classifyRegionKind(region, contentBytes, snap)
    const { parts, scaleAlignmentBytes } = buildPartsForKind({ kind, heads, tokenSlots: kernelN, contentBytes, snap })
    const { choices, activePacking } = buildPackingChoices({
      kind,
      mode: snap.mode,
      regionId: region.id,
      layout: activeLayout,
      isHiSparseMode,
      hasPad: inspectedCol.padBytes > 0,
      requestedPacking,
    })
    const { formula, numeric } = describeSpecViewStrides({
      label: region.label,
      activePacking,
      parts,
      blockCount: numBlocks * subBlocksPerLogicalPage,
      tokenSlots: kernelN,
      layerStrideBytes,
      blockStrideBytes,
      offsetBytes: byteOffset,
      scaleAlignmentBytes,
    })
    const { inline: contentFormulaInline, tip: contentFormulaTip } = describeContentBytesFormula({
      kind,
      contentBytes,
      snap,
    })
    const { cacheMode, cacheModeTip } = resolveCacheMode(kind, activeLayout)
    const { staticWeightScale, packingNote } = resolveStaticScaleAndNote(kind, heads, snap)

    const cTrue = choices[0]
    const cFalseAllowed = choices[1].allowed || choices[2].allowed
    const cFalseReason = cFalseAllowed ? null : (choices[1].disabledReason ?? choices[2].disabledReason)

    views.push({
      id: region.id,
      label: region.label,
      color: region.color,
      layers: region.layers,
      heads,
      tokenSlots: kernelN,
      contentBytes,
      pageBytes: kernelPageBytes,
      regionBytes: region.regionBytes,
      offsetBytes: byteOffset,
      layerStrideBytes,
      blockStrideBytes,
      hasMultipleParts: parts.length > 1,
      parts,
      intraBlockChoices: choices.slice(1),
      activePacking,
      contiguousComponents: activePacking === 'block_planar',
      canSetContiguousTrue: cTrue.allowed,
      contiguousTrueReason: cTrue.disabledReason,
      canSetContiguousFalse: cFalseAllowed,
      contiguousFalseReason: cFalseReason,
      scaleAlignmentBytes,
      subBlocksPerLogicalPage,
      viewFormula: formula,
      viewNumeric: numeric,
      cacheMode,
      cacheModeTip,
      contentFormulaInline,
      contentFormulaTip,
      staticWeightScale,
      packingNote,
    })

    byteOffset += isPackedIndexer
      ? packedPageStride
      : region.layers * (activeLayout.isBlockOutermost ? region.layerBytes : layerStrideBytes)
  }

  return views
}

function appendRegionSegments(
  segments: SlabByteSegment[],
  region: DeviceRegion,
  sv: SpecViewDetail | undefined,
  singleRegionSlab: boolean,
): void {
  const baseOffset = sv?.offsetBytes ?? 0
  const contentBytes = sv?.contentBytes ?? null

  if (singleRegionSlab && region.layers <= 4) {
    for (let i = 0; i < region.layers; i++) {
      segments.push({
        id: `${region.id}-l${i}`,
        specId: region.id,
        label: `layer ${i}`,
        detail: `${region.label} layer ${i}：${formatByteSize(region.layerBytes)}`,
        bytes: region.layerBytes,
        color: region.color,
        isPad: false,
        isZoomAnchor: i === 0,
        isCollapsedTail: false,
        layers: 1,
        contentBytes,
        offsetBytes: baseOffset + i * region.layerBytes,
      })
    }
    return
  }

  // Always expose concrete single-layer `layer 0` as the Stage 1 -> Stage 2 byte-conserved zoom anchor,
  // followed by a collapsed tail row for remaining layers so total Slab bytes stay exact.
  segments.push({
    id: `${region.id}-l0`,
    specId: region.id,
    label: singleRegionSlab ? `${region.label}, layer 0` : `${region.label}, layer 0`,
    detail:
      `${region.label} 单层（layer 0）：${formatByteSize(region.layerBytes)}` +
      (sv ? `\n独立 KVCacheTensor 视图：C = ${sv.contentBytes} B, offset = ${formatByteSize(baseOffset)}` : ''),
    bytes: region.layerBytes,
    color: region.color,
    isPad: false,
    isZoomAnchor: true,
    isCollapsedTail: false,
    layers: 1,
    contentBytes,
    offsetBytes: baseOffset,
  })

  if (region.layers > 1) {
    const restLayers = region.layers - 1
    const restBytes = region.regionBytes - region.layerBytes
    segments.push({
      id: `${region.id}-rest`,
      specId: region.id,
      label: `其余 ${restLayers} 层（layer 1–${region.layers - 1}）`,
      detail: `${region.label} 其余 ${restLayers} 层 × ${formatByteSize(region.layerBytes)} = ${formatByteSize(restBytes)}`,
      bytes: restBytes,
      color: region.color,
      isPad: false,
      isZoomAnchor: false,
      isCollapsedTail: true,
      layers: restLayers,
      contentBytes: null,
      offsetBytes: baseOffset + region.layerBytes,
    })
  }
}

function buildSlabSegments(
  inspected: PhysBlk,
  inspectedCol: DeviceCol | null,
  specViews: SpecViewDetail[],
  strideBytes: number,
): SlabByteSegment[] {
  if (inspectedCol === null) {
    return [
      {
        id: inspected.state === 'null' ? 'null-slab' : 'free-slab',
        specId: null,
        label:
          inspected.state === 'null'
            ? 'Null Block #0（全0，不存元数据）'
            : '空闲物理 Block（可分给任意 KVCacheGroup）',
        detail:
          inspected.state === 'null'
            ? `全 0x00（${formatByteSize(strideBytes)}）：推理时给空位读 0 防越界；warmup / graph capture 时把假请求 KV 写进这里，跑完清 0`
            : `容量 ${formatByteSize(strideBytes)}，BLHNC 统一池按 block_id 互斥归属`,
        bytes: strideBytes,
        color: '#94a3b8',
        isPad: false,
        isZoomAnchor: false,
        isCollapsedTail: false,
        layers: null,
        contentBytes: null,
        offsetBytes: 0,
      },
    ]
  }

  const viewById = new Map(specViews.map(v => [v.id, v]))
  const segments: SlabByteSegment[] = []
  const singleRegion = inspectedCol.regions.length === 1
  for (const region of inspectedCol.regions) {
    appendRegionSegments(segments, region, viewById.get(region.id), singleRegion)
  }

  if (inspectedCol.padBytes > 0) {
    segments.push({
      id: 'slab-pad',
      specId: null,
      label: `PAD (${inspectedCol.padPercent.toFixed(1)}%)`,
      detail: `共享步长尾部对齐空隙：${formatByteSize(inspectedCol.padBytes)}`,
      bytes: inspectedCol.padBytes,
      color: '#be123c',
      isPad: true,
      isZoomAnchor: false,
      isCollapsedTail: false,
      layers: null,
      contentBytes: null,
      offsetBytes: inspectedCol.payloadBytes,
    })
  }
  return segments
}

function findMatchedLogical(snap: KvManagerSnapshot, blockId: number): { logicalIndex: number; shared: boolean } | null {
  for (const req of snap.requests) {
    for (const entries of Object.values(req.tables)) {
      const found = entries.find(e => e.physicalBlockId === blockId)
      if (found) return { logicalIndex: found.logicalIndex, shared: found.sharedPrefix }
    }
  }
  return null
}

function buildKernelBlocks(args: {
  snap: KvManagerSnapshot
  inspected: PhysBlk
  isPackedSlab: boolean
  packedPagesCount: number
  isRecurrentO1: boolean
  groupLogicalBlockSize: number
  effectiveKernelBlockSize: number
  subBlocksPerLogicalPage: number
  layerKernelBytes: number
}): KernelBlockItem[] {
  const {
    snap,
    inspected,
    isPackedSlab,
    packedPagesCount,
    isRecurrentO1,
    groupLogicalBlockSize,
    effectiveKernelBlockSize,
    subBlocksPerLogicalPage,
    layerKernelBytes,
  } = args
  const items: KernelBlockItem[] = []

  if (isPackedSlab && inspected.packedPages) {
    for (const page of inspected.packedPages) {
      const packedPageId = inspected.blockId * packedPagesCount + page.slotIndex
      for (let s = 0; s < subBlocksPerLogicalPage; s++) {
        const tokStart = page.logicalIndex * groupLogicalBlockSize + s * effectiveKernelBlockSize
        items.push({
          kernelBlockId: packedPageId * subBlocksPerLogicalPage + s,
          subIndex: s,
          parentPageSlot: page.slotIndex,
          logicalBlockIndex: page.logicalIndex,
          tokenSpanLabel: `token ${tokStart}–${tokStart + effectiveKernelBlockSize - 1}`,
          layerKernelBytes,
          shared: page.shared,
        })
      }
    }
    return items
  }

  const matched = findMatchedLogical(snap, inspected.blockId)
  const baseLogicalIdx = matched?.logicalIndex ?? 0
  const isShared = matched?.shared ?? inspected.state === 'shared'
  for (let s = 0; s < subBlocksPerLogicalPage; s++) {
    const tokStart = baseLogicalIdx * groupLogicalBlockSize + s * effectiveKernelBlockSize
    let tokenSpanLabel = `token ${tokStart}–${tokStart + effectiveKernelBlockSize - 1}`
    if (isRecurrentO1) tokenSpanLabel = 'O(1) 定长状态页'
    else if (inspected.state === 'null') tokenSpanLabel = '全0页'
    else if (inspected.state === 'free') tokenSpanLabel = '未绑定 Token'
    items.push({
      kernelBlockId: inspected.blockId * subBlocksPerLogicalPage + s,
      subIndex: s,
      parentPageSlot: null,
      logicalBlockIndex: matched?.logicalIndex ?? null,
      tokenSpanLabel,
      layerKernelBytes,
      shared: isShared,
    })
  }
  return items
}

function shortSpecAxisTag(v: SpecViewDetail): string {
  if (v.id.includes('indexer') || v.id === 'flash-kpool') return 'Indexer'
  if (v.id.includes('mla')) return 'MLA'
  return v.label
}

function formatNSlotsLabel(v: SpecViewDetail, mode: KvManagerSnapshot['mode']): string {
  if (v.id.startsWith('kda-state')) return `${v.tokenSlots} state`
  if (v.id === 'flash-kpool' || (mode === 'hisparse' && v.id === 'indexer')) {
    return `${v.tokenSlots} states`
  }
  return `${v.tokenSlots} tokens`
}

function buildMultiSpecLayoutAxes(
  baseAxes: LayoutAxisDetail[],
  specViews: SpecViewDetail[],
  mode: KvManagerSnapshot['mode'],
  strideBytes: number,
  isPackedSlab: boolean,
): LayoutAxisDetail[] {
  const uniqueN = [...new Set(specViews.map(v => formatNSlotsLabel(v, mode)))]
  const uniqueH = [...new Set(specViews.map(v => v.heads))]
  const uniqueC = [...new Set(specViews.map(v => v.contentBytes))]
  const viewsBreakdown = specViews
    .map(
      v =>
        `• ${v.label}: L=${v.layers} 层, N=${formatNSlotsLabel(v, mode)}, H=${v.heads} 头, C=${v.contentBytes} B, offset=${formatByteSize(v.offsetBytes)}, layer_stride=${formatByteSize(v.layerStrideBytes)}`,
    )
    .join('\n')

  return baseAxes.map(ax => {
    if (ax.axis === 'B') {
      return {
        ...ax,
        detailTip: isPackedSlab
          ? `B (packed pages): ${specViews.length} 页/Slab, page_stride = ${formatByteSize(Math.round(strideBytes / specViews.length))}\n${viewsBreakdown}`
          : `B (num_blocks), ${ax.sizeLabel}\n共享 block_stride = ${formatByteSize(strideBytes)}（${specViews.length} 个 KVCacheTensor 视图共享同一 Block 步长）\n${viewsBreakdown}`,
      }
    }
    if (ax.axis === 'L') {
      return {
        ...ax,
        sizeLabel: isPackedSlab
          ? `${specViews[0].layers}层 × ${specViews.length}页`
          : specViews.map(v => `${v.layers}层${shortSpecAxisTag(v)}`).join(' + '),
        detailTip: isPackedSlab
          ? `L (每个打包原生页包含 ${specViews[0].layers} 层，Slab 内共装 ${specViews.length} 页)\n${viewsBreakdown}`
          : `L (多视图独立层数，不拼成单一矩形张量)\n${viewsBreakdown}`,
      }
    }
    if (ax.axis === 'N' && uniqueN.length > 1) {
      const sizeLines = specViews.map(v => `${shortSpecAxisTag(v)}: ${formatNSlotsLabel(v, mode)}`)
      return {
        ...ax,
        sizeLabel: sizeLines.join('\n'),
        sizeLines,
        detailTip: `N (多视图各自页长)\n${viewsBreakdown}`,
      }
    }
    if (ax.axis === 'H' && uniqueH.length > 1) {
      return { ...ax, sizeLabel: `${uniqueH.join('/')} 头`, detailTip: `H (多视图各自头数)\n${viewsBreakdown}` }
    }
    if (ax.axis === 'C') {
      const cFormulas = specViews.map(v => `• ${v.label} (${v.contentBytes} B):\n${v.contentFormulaTip}`).join('\n')
      if (uniqueC.length > 1) {
        const sizeLines = specViews.map(
          v => `${shortSpecAxisTag(v)}: ${v.contentFormulaInline.replace(/\s+/g, '')}`,
        )
        return {
          ...ax,
          sizeLabel: sizeLines.join('\n'),
          sizeLines,
          detailTip: `C (独立 KVCacheTensor 视图行宽计算)\n${cFormulas}`,
        }
      }
      return {
        ...ax,
        sizeLabel: specViews[0].contentFormulaInline,
        detailTip: `C (独立 KVCacheTensor 视图行宽计算)\n${cFormulas}`,
      }
    }
    return ax
  })
}

function resolveKernelBlockPolicy(args: {
  snap: KvManagerSnapshot
  activeLayout: KVCacheLayoutSpec
  isRecurrentO1: boolean
  groupLogicalBlockSize: number
  requestedKernelBlockSize: number | null
}): {
  canSplitSubBlocks: boolean
  subBlockLockReason: string | null
  supportedKernelBlockSizes: number[]
  effectiveKernelBlockSize: number
  subBlocksPerLogicalPage: number
} {
  const { snap, activeLayout, isRecurrentO1, groupLogicalBlockSize, requestedKernelBlockSize } = args
  const isMxfpMode = snap.mode === 'paged' && snap.mainKvFormat === 'c8_mxfp'
  const isInt8QfaMode = snap.mode === 'paged' && snap.mainKvFormat === 'int8_c8'
  const canSplitSubBlocks = !isRecurrentO1 && activeLayout.isLayerCompact && activeLayout.isBlockCompact

  let supportedKernelBlockSizes: number[]
  let subBlockLockReason: string | null = null

  if (isRecurrentO1) {
    supportedKernelBlockSizes = [groupLogicalBlockSize]
    subBlockLockReason = 'O(1) 递推状态（KDA / Tail）按单状态块存储，不支持按 Token 拆分子块'
  } else if (!activeLayout.isLayerCompact) {
    supportedKernelBlockSizes = [groupLogicalBlockSize]
    subBlockLockReason = `${activeLayout.name} 为跨层交错排布（block_stride ≠ page_size），create_kv_cache_views 禁止拆分子块，须 1:1`
  } else if (!activeLayout.isBlockCompact) {
    supportedKernelBlockSizes = [groupLogicalBlockSize]
    subBlockLockReason = `${activeLayout.name} 将 H 拆出块外（is_block_compact=False），不支持拆分子块`
  } else if (isMxfpMode) {
    if (groupLogicalBlockSize >= 512 && groupLogicalBlockSize % 512 === 0) {
      supportedKernelBlockSizes = [512]
      subBlockLockReason =
        'AscendC8MXFPAttentionBackend.get_supported_kernel_block_sizes() 固定为 512 tokens（每个 512-token Kernel Block 为一个 PA_NZ packet）'
    } else {
      supportedKernelBlockSizes = [groupLogicalBlockSize]
      subBlockLockReason = 'C8_MXFP 算子固定要求 kernel_block_size = 512 tokens，请将 block_size 设为 512 的倍数'
    }
  } else if (isInt8QfaMode) {
    if (groupLogicalBlockSize >= 128 && groupLogicalBlockSize % 128 === 0) {
      supportedKernelBlockSizes = [128]
      subBlockLockReason =
        'AscendAttentionBackend.get_supported_kernel_block_sizes() 固定为 128 tokens（QFA INT8 PA_NZ packet）'
    } else {
      supportedKernelBlockSizes = [groupLogicalBlockSize]
      subBlockLockReason = 'QFA INT8 算子固定要求 kernel_block_size = 128 tokens，请将 block_size 设为 128 的倍数'
    }
  } else {
    supportedKernelBlockSizes = getSupportedKernelBlockSizes(groupLogicalBlockSize)
  }

  const effectiveKernelBlockSize =
    requestedKernelBlockSize !== null && supportedKernelBlockSizes.includes(requestedKernelBlockSize)
      ? requestedKernelBlockSize
      : supportedKernelBlockSizes[0]
  const subBlocksPerLogicalPage = canSplitSubBlocks
    ? Math.max(1, Math.round(groupLogicalBlockSize / effectiveKernelBlockSize))
    : 1

  return {
    canSplitSubBlocks,
    subBlockLockReason,
    supportedKernelBlockSizes,
    effectiveKernelBlockSize,
    subBlocksPerLogicalPage,
  }
}

function buildAddressSummary(args: {
  activeLayout: KVCacheLayoutSpec
  specViews: SpecViewDetail[]
  activeSpecView: SpecViewDetail | null
  inspectedBlockId: number
  blockCount: number
  layerStrideBytes: number
  blockStrideBytes: number
}): { addressFormula: string; addressNumeric: string } {
  const { activeLayout, specViews, activeSpecView, inspectedBlockId, blockCount, layerStrideBytes, blockStrideBytes } =
    args
  if (activeLayout.isBlockOutermost) {
    const addressFormula = `addr(layer l, block b) = aligned_base + offset + b × block_stride + l × layer_stride  [${activeLayout.name}]`
    const addressNumeric =
      specViews.length > 1
        ? specViews
            .map(
              v =>
                `${v.label}: offset=${formatByteSize(v.offsetBytes)}, layer_stride=${formatByteSize(v.layerStrideBytes)}, block_stride=${formatByteSize(v.blockStrideBytes)}`,
            )
            .join('\n')
        : `Block #${inspectedBlockId}: base + ${inspectedBlockId} × ${formatByteSize(blockStrideBytes)} = base + ${formatByteSize(inspectedBlockId * blockStrideBytes)}（layer_stride = ${formatByteSize(layerStrideBytes)}）`
    return { addressFormula, addressNumeric }
  }
  return {
    addressFormula: `addr(layer l, block b) = base + offset + l × layer_stride + b × block_stride  [${activeLayout.name}]`,
    addressNumeric: `${activeSpecView?.label ?? 'Layer'} offset=${formatByteSize(activeSpecView?.offsetBytes ?? 0)}, Block #${inspectedBlockId}: + l × ${formatByteSize(layerStrideBytes)} + ${inspectedBlockId} × ${formatByteSize(blockStrideBytes)}（单层连续跨 ${blockCount} 块）`,
  }
}

function pickInspectedBlock(snap: KvManagerSnapshot, selectedPhysId: number | null, primaryCol: DeviceCol | undefined): PhysBlk {
  if (selectedPhysId !== null) {
    const exact = snap.physicalBlocks.find(b => b.blockId === selectedPhysId)
    if (exact) return exact
  }
  const primarySharedPhysId = primaryCol ? (snap.requests[0]?.tables[primaryCol.id]?.[0]?.physicalBlockId ?? null) : null
  if (primarySharedPhysId !== null) {
    const shared = snap.physicalBlocks.find(b => b.blockId === primarySharedPhysId)
    if (shared) return shared
  }
  return snap.physicalBlocks.find(b => b.state === 'shared' || b.state === 'active') ?? snap.physicalBlocks[0]
}

function buildFreeQueueSummary(snap: KvManagerSnapshot): MemoryAnatomyView['freeQueueSummary'] {
  const byId = new Map(snap.physicalBlocks.map(b => [b.blockId, b]))
  const pinnedBlocks: MemoryAnatomyView['freeQueueSummary']['pinnedBlocks'] = []
  let nullCount = 0
  let hasPackedSlabs = false
  for (const b of snap.physicalBlocks) {
    if (b.state === 'null') nullCount += 1
    if ((b.packedPages?.length ?? 0) > 1) hasPackedSlabs = true
    if (b.state === 'shared' || b.state === 'active') {
      pinnedBlocks.push({ blockId: b.blockId, refCount: b.refCount, state: b.state, groupColor: b.color })
    }
  }
  const cleanFreeIds: number[] = []
  const cachedFreeBlocks: MemoryAnatomyView['freeQueueSummary']['cachedFreeBlocks'] = []
  for (const id of snap.freeQueueIds) {
    const blk = byId.get(id)
    if (!blk) continue
    if (blk.state === 'cached_free') {
      cachedFreeBlocks.push({ blockId: blk.blockId, blockHash: blk.blockHash ?? '0x…', groupColor: blk.color })
    } else if (blk.state === 'free') {
      cleanFreeIds.push(blk.blockId)
    }
  }
  return {
    totalSlots: snap.physicalBlocks.length,
    nullCount,
    pinnedCount: pinnedBlocks.length,
    cachedEvictableCount: cachedFreeBlocks.length,
    cleanFreeCount: cleanFreeIds.length,
    evictHeadBlockId: snap.freeQueueIds[0] ?? null,
    lruTailBlockId: snap.freeQueueIds[snap.freeQueueIds.length - 1] ?? null,
    hasPackedSlabs,
    pinnedBlocks,
    cleanFreeIds,
    cachedFreeBlocks,
  }
}

function decorateSingleSpecLayoutAxes(args: {
  axes: LayoutAxisDetail[]
  mode: KvManagerSnapshot['mode']
  activeLayout: KVCacheLayoutSpec
  activeSpecView: SpecViewDetail | null
  isPaNzView: boolean
  isPaNzOverridesInnerOrder: boolean
}): LayoutAxisDetail[] {
  const { axes, mode, activeLayout, activeSpecView, isPaNzView, isPaNzOverridesInnerOrder } = args
  return axes.map(ax => {
    if (ax.axis === 'C' && activeSpecView) {
      return {
        ...ax,
        sizeLabel: activeSpecView.contentFormulaInline,
        detailTip: `C (content_bytes), stride = 1 B\n${activeSpecView.contentFormulaTip}`,
      }
    }
    const nextSizeLabel =
      ax.axis === 'N' && activeSpecView ? formatNSlotsLabel(activeSpecView, mode) : ax.sizeLabel
    if (isPaNzView && (ax.axis === 'H' || ax.axis === 'N')) {
      const overrideNote = isPaNzOverridesInnerOrder
        ? `\n外层池配置为 ${activeLayout.name}（NHD），但 PA_NZ 在 get_runtime_shapes_and_dtypes 中执行 del layout，块内物理固定为 H 外层 [H, D/32, N, 32]`
        : '\nPA_NZ packet 块内物理固定为 H 外层 [H, D/32, N, 32]'
      return {
        ...ax,
        sizeLabel: nextSizeLabel,
        detailTip: `${ax.axis} (${ax.name}), ${nextSizeLabel}\nstride = ${formatByteSize(ax.strideBytes)}${overrideNote}`,
      }
    }
    if (nextSizeLabel !== ax.sizeLabel) {
      return { ...ax, sizeLabel: nextSizeLabel }
    }
    return ax
  })
}

function resolveDims5D(args: {
  snap: KvManagerSnapshot
  activeSpecView: SpecViewDetail | null
  subBlocksPerLogicalPage: number
  effectiveKernelBlockSize: number
  groupLogicalBlockSize: number
  strideBytes: number
}): { L: number; B: number; H: number; N: number; C: number } {
  const { snap, activeSpecView, subBlocksPerLogicalPage, effectiveKernelBlockSize, groupLogicalBlockSize, strideBytes } =
    args
  const blockCount = snap.physicalBlocks.length * subBlocksPerLogicalPage
  if (activeSpecView) {
    return {
      L: activeSpecView.layers,
      B: blockCount,
      H: activeSpecView.heads,
      N: activeSpecView.tokenSlots,
      C: activeSpecView.contentBytes,
    }
  }
  const fallbackHeads = snap.mode === 'paged' ? snap.gqaKvHeads : 1
  return {
    L: snap.attnLayers,
    B: blockCount,
    H: fallbackHeads,
    N: effectiveKernelBlockSize,
    C: Math.max(1, Math.round(strideBytes / Math.max(1, snap.attnLayers * fallbackHeads * groupLogicalBlockSize))),
  }
}

export function buildMemoryAnatomyView(
  snap: KvManagerSnapshot,
  selectedPhysId: number | null,
  requestedKernelBlockSize: number | null = null,
  requestedLayout: KVCacheLayoutName | null = null,
  selectedSpecId: string | null = null,
  requestedPacking: ComponentPackingId | null = null,
): MemoryAnatomyView {
  const layoutPolicy = getModeLayoutPolicy(snap.mode, snap.mainKvFormat)
  const resolvedLayoutName =
    requestedLayout !== null && layoutPolicy.allowedLayouts.includes(requestedLayout)
      ? requestedLayout
      : layoutPolicy.defaultLayout
  const activeLayout = getKVCacheLayoutSpec(resolvedLayoutName)
  const layoutChoices: LayoutChoiceItem[] = ALL_KV_CACHE_LAYOUTS.map(spec => ({
    spec,
    allowed: layoutPolicy.allowedLayouts.includes(spec.name),
    active: spec.name === activeLayout.name,
    disabledReason: layoutPolicy.disabledReason(spec),
  }))

  const colById = new Map(snap.deviceColumns.map(c => [c.id, c]))
  const primaryCol = snap.deviceColumns.find(c => !c.isTailGroup)
  const inspected = pickInspectedBlock(snap, selectedPhysId, primaryCol)
  const inspectedCol = inspected.groupId ? (colById.get(inspected.groupId) ?? null) : null
  const isPackedSlab = (inspected.packedPages?.length ?? 0) > 1
  const packedPagesCount = inspected.packedPages?.length ?? 1

  const isKpoolMergedIndexer = snap.mode === 'hisparse' && inspected.groupId === 'indexer'
  const isRecurrentO1 =
    inspected.groupId !== null && (inspected.groupId.startsWith('kda-state') || inspected.groupId === 'kpool-tail')
  const groupLogicalBlockSize = isKpoolMergedIndexer ? snap.indexerBlockSize : snap.blockSize

  const kbPolicy = resolveKernelBlockPolicy({
    snap,
    activeLayout,
    isRecurrentO1,
    groupLogicalBlockSize,
    requestedKernelBlockSize,
  })

  const strideBytes = snap.strideBytes
  const specViews = buildSpecViews({
    snap,
    inspectedCol: inspectedCol ?? primaryCol ?? null,
    activeLayout,
    groupLogicalBlockSize,
    effectiveKernelBlockSize: kbPolicy.effectiveKernelBlockSize,
    subBlocksPerLogicalPage: kbPolicy.subBlocksPerLogicalPage,
    strideBytes,
    requestedPacking,
  })
  const activeSpecView =
    (selectedSpecId !== null ? specViews.find(v => v.id === selectedSpecId) : null) ?? specViews[0] ?? null
  const activeSpecId = activeSpecView?.id ?? null
  const isSplitComponentPlanes =
    activeLayout.isLayerCompact &&
    Boolean(activeSpecView?.hasMultipleParts && activeSpecView.contiguousComponents)

  const slabSegments = buildSlabSegments(inspected, inspectedCol, specViews, strideBytes)
  const layerKernelBytes = activeSpecView?.pageBytes ?? Math.max(1, Math.round(strideBytes / Math.max(1, snap.attnLayers)))
  const kernelBlocks = buildKernelBlocks({
    snap,
    inspected,
    isPackedSlab,
    packedPagesCount,
    isRecurrentO1,
    groupLogicalBlockSize,
    effectiveKernelBlockSize: kbPolicy.effectiveKernelBlockSize,
    subBlocksPerLogicalPage: kbPolicy.subBlocksPerLogicalPage,
    layerKernelBytes,
  })

  const dims5D = resolveDims5D({
    snap,
    activeSpecView,
    subBlocksPerLogicalPage: kbPolicy.subBlocksPerLogicalPage,
    effectiveKernelBlockSize: kbPolicy.effectiveKernelBlockSize,
    groupLogicalBlockSize,
    strideBytes,
  })

  const isPaNzView = activeSpecView?.cacheMode === 'PA_NZ'
  const effectiveInnerOrderTag: 'HND' | 'NHD' | 'Head-Split' = isPaNzView ? 'HND' : activeLayout.innerOrderTag
  const isPaNzOverridesInnerOrder = isPaNzView && activeLayout.innerOrderTag === 'NHD'
  const axisLayoutSpec = isPaNzOverridesInnerOrder
    ? getKVCacheLayoutSpec(activeLayout.isBlockOutermost ? 'BLHNC' : 'LBHNC')
    : activeLayout

  const axisResult = computeLayoutAxisDetails(axisLayoutSpec, { ...dims5D, sharedSlabStrideBytes: strideBytes })
  const layoutAxes =
    activeLayout.isBlockOutermost && specViews.length > 1
      ? buildMultiSpecLayoutAxes(axisResult.axes, specViews, snap.mode, strideBytes, isPackedSlab)
      : decorateSingleSpecLayoutAxes({
          axes: axisResult.axes,
          mode: snap.mode,
          activeLayout,
          activeSpecView,
          isPaNzView,
          isPaNzOverridesInnerOrder,
        })

  const constraints = evaluateKvConstraints({
    snap,
    activeLayout,
    groupLogicalBlockSize,
    activeSpecView,
  })

  const { addressFormula, addressNumeric } = buildAddressSummary({
    activeLayout,
    specViews,
    activeSpecView,
    inspectedBlockId: inspected.blockId,
    blockCount: dims5D.B,
    layerStrideBytes: axisResult.layerStrideBytes,
    blockStrideBytes: axisResult.blockStrideBytes,
  })

  return {
    activeLayout,
    effectiveInnerOrderTag,
    isPaNzOverridesInnerOrder,
    constraints,
    layoutChoices,
    layoutAxes,
    layoutLayerStrideBytes: axisResult.layerStrideBytes,
    layoutBlockStrideBytes: axisResult.blockStrideBytes,
    layoutHeadCount: dims5D.H,
    layoutTokenSlots: dims5D.N,
    layoutContentBytes: dims5D.C,
    layoutLayerCount: dims5D.L,
    stageLayerStart: snap.workerSlice.stageLayerStart,
    kvHeadStart: snap.workerSlice.kvHeadStart,
    specViews,
    activeSpecId,
    activeSpecView,
    isSplitComponentPlanes,
    canInspectComponents: activeLayout.isBlockCompact,
    inspectedBlockId: inspected.blockId,
    inspectedBlockState: inspected.state,
    inspectedGroupId: inspected.groupId,
    inspectedGroupColor: inspectedCol?.color ?? '#64748b',
    inspectedBlockHash: inspected.blockHash,
    inspectedBlockHashFull: inspected.blockHashFull,
    isPackedSlab,
    packedPagesCount,
    canSplitSubBlocks: kbPolicy.canSplitSubBlocks,
    subBlockLockReason: kbPolicy.subBlockLockReason,
    supportedKernelBlockSizes: kbPolicy.supportedKernelBlockSizes,
    effectiveKernelBlockSize: kbPolicy.effectiveKernelBlockSize,
    groupLogicalBlockSize,
    subBlocksPerLogicalPage: kbPolicy.subBlocksPerLogicalPage,
    strideBytes,
    slabSegments,
    kernelBlocks,
    addressFormula,
    addressNumeric,
    freeQueueSummary: buildFreeQueueSummary(snap),
  }
}
