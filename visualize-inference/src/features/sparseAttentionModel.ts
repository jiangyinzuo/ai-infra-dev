import { limits, type Config } from '../core/layout.ts'
import { formatBytes } from './attentionArch.ts'

export type SparseArchId = 'dsa_sfa' | 'kpool' | 'csa_qli' | 'csa2_qsli'
export type DsaRepresentativeModel = 'glm53' | 'deepseek_v32'

export const SPARSE_ARCH_ORDER: readonly SparseArchId[] = ['dsa_sfa', 'kpool', 'csa_qli', 'csa2_qsli']

const INDEX_HEAD_DIM = 128
const INDEXER_FP8_ROW_BYTES = 132 // index_head_dim × 1 B (FP8 Key) + 4 B (FP32 scale)
const INDEXER_BF16_ROW_BYTES = 256 // index_head_dim × 2 B (BF16 Key, scale_dim = 0)
const CSA2_MXFP4_IDX_ROW_BYTES = 68 // index_head_dim / 2 B (MXFP4 Key) + (index_head_dim / 32) × 1 B (UE8M0 scale)

/** Ground-truth production model layer counts verified from vLLM / vLLM-Ascend configs & tests. */
export const DEEPSEEK_V32_LAYERS = 61
export const GLM53_LAYERS = 78
export const GLM53_FLASH_TOTAL_LAYERS = 45 // 3:1 hybrid: 11 Sparse MLA + KPool (layer % 4 === 3) + 34 KDA linear
export const DEEPSEEK_V4_FLASH_TOTAL_LAYERS = 40 // [0, 1] pure SWA + 19 C4 (QLI) + 19 C128
export const DEEPSEEK_V41_FLASH_TOTAL_LAYERS = 40 // [0, 1] pure SWA + [2,8,14,20] kv_source + [24,28,32,36] QSLI

/** Real GLM-5.2 / GLM-5.3 IndexShare schedule (vllm_ascend/utils.py:should_reuse_topk). */
export const GLM_INDEX_TOPK_FREQ = 4
export const GLM_INDEX_SKIP_TOPK_OFFSET = 2

export function glmShouldReuseTopK(
  layerId: number,
  freq = GLM_INDEX_TOPK_FREQ,
  offset = GLM_INDEX_SKIP_TOPK_OFFSET,
): boolean {
  return Math.max(layerId - offset + 1, 0) % freq !== 0
}

export function glmIndexLeaderLayerIds(
  totalLayers: number,
  freq = GLM_INDEX_TOPK_FREQ,
  offset = GLM_INDEX_SKIP_TOPK_OFFSET,
): number[] {
  const n = Math.max(1, totalLayers)
  const ids: number[] = []
  for (let layerId = 0; layerId < n; layerId++) {
    if (!glmShouldReuseTopK(layerId, freq, offset)) ids.push(layerId)
  }
  return ids
}

/** Real GLM-5.3-Flash 3:1 hybrid topology (vllm-ascend/tests/e2e/.../glm53flash_assets/config.json: layer % 4 === 3). */
export function glm53FlashKPoolLayerIds(totalLayers = GLM53_FLASH_TOTAL_LAYERS): number[] {
  const ids: number[] = []
  for (let i = 0; i < totalLayers; i++) {
    if (i % 4 === 3) ids.push(i)
  }
  return ids
}

/** Real DeepSeek-V4-Flash 40-layer topology ([0, 1] pure SWA + alternating C4 QLI & C128). */
export interface DeepseekV4FlashTopology {
  pureSwaLayerIds: number[]
  c4QliLayerIds: number[]
  c128LayerIds: number[]
}

export function deepseekV4FlashTopology(totalLayers = DEEPSEEK_V4_FLASH_TOTAL_LAYERS): DeepseekV4FlashTopology {
  const pureSwaLayerIds: number[] = []
  const c4QliLayerIds: number[] = []
  const c128LayerIds: number[] = []
  for (let i = 0; i < totalLayers; i++) {
    if (i < 2) pureSwaLayerIds.push(i)
    else if (i % 2 === 0) c4QliLayerIds.push(i)
    else c128LayerIds.push(i)
  }
  return { pureSwaLayerIds, c4QliLayerIds, c128LayerIds }
}

/** Real DeepSeek-V4.1-Flash topology rule (vllm/tests/models/test_deepseek_v41_pipeline.py:flash_sharing_config). */
export const DSV41_FLASH_PURE_SWA_LAYERS = 2
export const DSV41_FLASH_QLI_GROUP_STRIDE = 6
export const DSV41_FLASH_QSLI_GROUP_STRIDE = 4

export interface DeepseekV41FlashTopology {
  pureSwaLayerIds: number[]
  kvSourceLayerIds: number[]
  qsliLayerIds: number[]
  indexSourceLayerIds: number[]
  candidateSourceLayer: number | null
}

export function deepseekV41FlashTopology(totalLayers = DEEPSEEK_V41_FLASH_TOTAL_LAYERS): DeepseekV41FlashTopology {
  const n = Math.max(1, Math.round(totalLayers))
  if (n <= DSV41_FLASH_PURE_SWA_LAYERS) {
    return {
      pureSwaLayerIds: Array.from({ length: n }, (_, i) => i),
      kvSourceLayerIds: [],
      qsliLayerIds: [],
      indexSourceLayerIds: [],
      candidateSourceLayer: null,
    }
  }
  const pureSwaLayerIds = Array.from({ length: DSV41_FLASH_PURE_SWA_LAYERS }, (_, i) => i)
  const start = DSV41_FLASH_PURE_SWA_LAYERS
  const halfLong = Math.floor((n - start) / 2)
  const numPreGroups = Math.floor(halfLong / DSV41_FLASH_QLI_GROUP_STRIDE)

  const kvSourceLayerIds: number[] = []
  for (let g = 0; g <= numPreGroups; g++) {
    const id = start + g * DSV41_FLASH_QLI_GROUP_STRIDE
    if (id < n) kvSourceLayerIds.push(id)
  }

  const lastKvSource = kvSourceLayerIds[kvSourceLayerIds.length - 1]
  const qsliLayerIds: number[] = []
  for (let id = lastKvSource + DSV41_FLASH_QSLI_GROUP_STRIDE; id < n; id += DSV41_FLASH_QSLI_GROUP_STRIDE) {
    qsliLayerIds.push(id)
  }

  return {
    pureSwaLayerIds,
    kvSourceLayerIds,
    qsliLayerIds,
    indexSourceLayerIds: [...kvSourceLayerIds, ...qsliLayerIds],
    candidateSourceLayer: qsliLayerIds.length > 0 ? lastKvSource : null,
  }
}

export interface SparseArchMeta {
  id: SparseArchId
  shortName: string
  zhName: string
  representatives: string
  accentColor: string
  mainKvSummary: string
  indexerSummary: string
  tailOrWindow: string
  crossLayerSharing: string
}

export const SPARSE_ARCH_META: Record<SparseArchId, SparseArchMeta> = {
  dsa_sfa: {
    id: 'dsa_sfa',
    shortName: 'DSA / SFA',
    zhName: '逐 Token 稀疏索引',
    representatives: 'GLM-5.3（78 层），DeepSeek-V3.2（61 层）',
    accentColor: '#2d62c6',
    mainKvSummary: '逐 Token（不压缩）',
    indexerSummary: '逐 Token 全扫',
    tailOrWindow: '无',
    crossLayerSharing: 'GLM-5.3 固定 1:3（21 领队），DeepSeek-V3.2 全独立（61 层）',
  },
  kpool: {
    id: 'kpool',
    shortName: 'KPool + Tail Ring',
    zhName: 'NoPE 池化索引 + 尾部凑整环',
    representatives: 'GLM-5.3-Flash（45 层 = 11 Sparse MLA + 34 KDA）',
    accentColor: '#008368',
    mainKvSummary: 'NoPE MLA 逐 Token（不压缩），选 1 池展开 r 行',
    indexerSummary: 'NoPE 非重叠 1×d 池化，1/r 长度全扫',
    tailOrWindow: 'FP32 tail_cache 凑整环（< r 个 Token）',
    crossLayerSharing: '11 层 Sparse MLA 各自独立，与 34 层 KDA 按 3:1 混排',
  },
  csa_qli: {
    id: 'csa_qli',
    shortName: 'CSA（QLI）',
    zhName: 'Main KV 与索引同步压缩（单级全扫）',
    representatives: 'DeepSeek-V4-Flash（40 层 = 2 SWA + 19 C4 + 19 C128）',
    accentColor: '#c97a00',
    mainKvSummary: 'C4 层同步压缩 1/r，C128 层 128× 压缩，1:1 读取',
    indexerSummary: '仅 19 层 C4 持 QLI（重叠 coff=2 + 后置 RMSNorm/RoPE/H）',
    tailOrWindow: 'Main Tail 必读 + 每层 SWA（真实 128）',
    crossLayerSharing: '19 层 C4 独立单级全扫，2 层纯 SWA，19 层 C128 无 Indexer',
  },
  csa2_qsli: {
    id: 'csa2_qsli',
    shortName: 'CSA2（QLI → QSLI）',
    zhName: '跨层二级筛选 + 共享源 KVCache',
    representatives: 'DeepSeek-V4.1-Flash（40 层）',
    accentColor: '#7c3aed',
    mainKvSummary: '3 层 C2 压缩源（层 2,8,14）+ 1 层 C1 源（层 20）共享 Long KV + 全 40 层 FP8 SWA',
    indexerSummary: '层 20 QLI 全扫按 Block 粗筛，层 24,28,32,36 QSLI 跳读精排',
    tailOrWindow: '每层独立 FP8 SWA 窗口（真实 128，必读）',
    crossLayerSharing: '2 纯 SWA + 3 C2 源（2,8,14）+ 1 C1 粗筛源（20）+ 4 QSLI（24,28,32,36）+ 30 跟随',
  },
}

export type SparseLayerRole =
  | 'leader'
  | 'follower'
  | 'independent'
  | 'kda_linear'
  | 'c128_dense'
  | 'swa_only'
  | 'qli_source'
  | 'candidate_source'
  | 'qsli_refine'

export type SparseMatrixCellState =
  | 'selected'
  | 'reused'
  | 'candidate'
  | 'pruned'
  | 'skipped'
  | 'none'
  | 'tail'
  | 'tail_empty'
  | 'swa'

export interface SparseLayerColumn {
  index: number
  label: string
  subLabel: string
  span: number
  kind: 'token' | 'slot' | 'tail' | 'tail_empty' | 'swa'
  poolIndex?: number
  poolEnd?: boolean
  blockIndex?: number
  blockSelected?: boolean
  tokenIndices: number[]
}

export interface SparseSlotHeaderCell {
  index: number
  label: string
  span: number
  kind: 'slot' | 'tail' | 'tail_empty' | 'swa'
  pruned?: boolean
}

export interface SparseTokenHeaderCell {
  index: number
  label: string
  subLabel: string
  kind: 'token' | 'tail' | 'tail_empty' | 'swa'
  pruned?: boolean
}

export interface SparseCoarseBlockHeader {
  blockIndex: number
  spanUnits: number
  selected: boolean
  slotIndices: number[]
}

export interface SparseLayerRowData {
  layerIndex: number
  role: SparseLayerRole
  roleBadge: string
  /** Effective compression ratio on this specific layer (`0` pure SWA, `1` uncompressed, `2`/`4` compressed, `128` C128). */
  compressRatio?: number
  /** True only when this layer's index source runs Stage-2 candidate block filtering (`indexSourceLayer > candidateSourceLayer`). */
  usesCandidateFilter?: boolean
  kvSourceLayer: number | null
  indexSourceLayer: number | null
  ownsK: boolean
  isNewGroupStart: boolean
  cells: SparseMatrixCellState[]
  selectedIndices: number[]
  summaryLine: string
}

export interface SparseAllLayersMatrix {
  id: SparseArchId
  modelName: string
  totalLayers: number
  activeIndexerLayers: number
  defaultLayerIndex: number
  totalGridUnits: number
  tokenHeaders: SparseTokenHeaderCell[]
  slotHeaders?: SparseSlotHeaderCell[]
  slotHeaderCornerLabel?: string
  columns: SparseLayerColumn[]
  coarseBlocks?: SparseCoarseBlockHeader[]
  tailUnitSpan?: number
  selectedBlockIds?: number[]
  totalCandidateBlocks?: number
  candidateSourceLayer: number | null
  kvSourceLayerIds: number[]
  indexSourceLayerIds: number[]
  rows: SparseLayerRowData[]
  shapeSummary: string
}

export interface SparseAllLayersBundle {
  dsaModel: DsaRepresentativeModel
  tokens: number
  compressRatio: number
  topK: number
  dsaTotalLayers: number
  dsaIndexerLayers: number
  kpoolTotalLayers: number
  kpoolActiveLayers: number
  csaTotalLayers: number
  csaQliLayers: number
  csa2TotalLayers: number
  csa2PureSwaLayers: number
  csa2IndexerLayers: number
  kvSourceLayers: number
  qsliLayers: number
  candidateTopKBlocks: number
  candidateBlockSize: number
  slidingWindow: number
  tokenChars: string[]
  matrices: Record<SparseArchId, SparseAllLayersMatrix>
}

export interface SparseRealScaleParams {
  dsaModel: DsaRepresentativeModel
  contextLen: number
  dsaTotalLayers: number
  dsaIndexerLayers: number
  kpoolTotalLayers: number
  kpoolActiveLayers: number
  csaTotalLayers: number
  csaQliLayers: number
  csa2TotalLayers: number
  csa2PureSwaLayers: number
  csa2IndexerLayers: number
  kvSourceLayers: number
  qsliLayers: number
  csa2FollowerLayers: number
  layersPerIndexGroup: number
  compressRatio: number
  indexTopK: number
  candidateTopKBlocks: number
  candidateBlockSize: number
  candidateStates: number
  dtype: 'bf16' | 'fp8'
}

export interface SparseLayerShareSlot {
  layerIndex: number
  role: 'leader' | 'follower' | 'qli_source' | 'coarse' | 'refine' | 'independent' | 'swa_only'
  label: string
  detail: string
}

export interface SparseRealScaleChartItem {
  key: 'deepseek_v32' | 'glm53' | 'kpool' | 'csa_qli' | 'csa2_qsli'
  archId: SparseArchId
  accentColor: string
  modelLabel: string
  totalIndexerBytes: number
  decodeIndexScanBytes: number
  memoryFormulaSymbolic: string
  memoryFormulaNumeric: string
  memoryTooltip: string
  scanFormulaSymbolic: string
  scanFormulaNumeric: string
  scanTooltip: string
}

export interface SparseRealScaleItem {
  id: SparseArchId
  modelLabel: string
  totalIndexerBytes: number
  decodeIndexScanBytes: number
  memoryFormulaSymbolic: string
  memoryFormulaNumeric: string
  memoryTooltip: string
  scanFormulaSymbolic: string
  scanFormulaNumeric: string
  scanTooltip: string
  layerShareTitle: string | null
  layerShareSlots: SparseLayerShareSlot[]
  layerShareSummary: string | null
  layerShareTooltip: string | null
}

export interface SparseRealScaleSnapshot {
  params: SparseRealScaleParams
  chartItems: SparseRealScaleChartItem[]
  items: Record<SparseArchId, SparseRealScaleItem>
}

/** High-quality SplitMix32 PRNG (avoids LCG low-bit modulo bias). */
function makeSplitMix32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x9e3779b9) >>> 0
    let t = a ^ (a >>> 16)
    t = Math.imul(t, 0x21f0aaad) >>> 0
    t = t ^ (t >>> 15)
    t = Math.imul(t, 0x735a2d97) >>> 0
    return (t ^ (t >>> 15)) >>> 0
  }
}

/** Deterministically pick `k` well-scattered indices across `[0, count)` using SplitMix32 Fisher-Yates. */
function pickScatteredIndices(count: number, k: number, seed: number): Set<number> {
  if (count <= 0 || k <= 0) return new Set()
  const budget = Math.max(1, Math.min(count, k))
  if (budget >= count) return new Set(Array.from({ length: count }, (_, i) => i))

  const pool = Array.from({ length: count }, (_, i) => i)
  const nextRand = makeSplitMix32((seed ^ Math.imul(count, 0x85ebca6b) ^ Math.imul(budget, 0xc2b2ae35)) >>> 0)
  for (let i = count - 1; i > 0; i--) {
    const j = nextRand() % (i + 1)
    const tmp = pool[i]
    pool[i] = pool[j]
    pool[j] = tmp
  }
  return new Set(pool.slice(0, budget))
}

/** Deterministically pick `k` elements from a given candidate pool. */
function pickFromPool(candidates: number[], k: number, seed: number): Set<number> {
  if (candidates.length === 0 || k <= 0) return new Set()
  const budget = Math.max(1, Math.min(candidates.length, k))
  if (budget >= candidates.length) return new Set(candidates)
  const pickedOffsets = pickScatteredIndices(candidates.length, budget, seed)
  const result = new Set<number>()
  for (const offset of pickedOffsets) result.add(candidates[offset])
  return result
}

/** Pick `k` elements from `candidates`, naturally varying across layers while covering all blocks including Block 0. */
function pickDistinctFromPool(candidates: number[], k: number, avoid: Set<number>, seed: number): Set<number> {
  if (candidates.length === 0 || k <= 0) return new Set()
  const budget = Math.max(1, Math.min(candidates.length, k))
  if (budget >= candidates.length) return new Set(candidates)
  const picked = pickFromPool(candidates, budget, seed)
  // If identical to previous QSLI layer by coincidence, re-draw with a perturbed seed
  if (picked.size === avoid.size && Array.from(picked).every(idx => avoid.has(idx))) {
    return pickFromPool(candidates, budget, seed + 1013)
  }
  return picked
}

function latestSourceAtOrBefore(layerIdx: number, sortedSources: number[]): number | null {
  let latest: number | null = null
  for (const s of sortedSources) {
    if (s <= layerIdx) latest = s
    else break
  }
  return latest
}

/** Build full real-layer-count matrices for all 4 sparse attention architectures. */
export function buildSparseAllLayersBundle(
  config: Config,
  characters: string[],
  customCsa2CandidateBlocks?: number[],
  dsaModel: DsaRepresentativeModel = 'glm53',
): SparseAllLayersBundle {
  const tokens = Math.max(2, config.tokens)
  const r = Math.max(2, Math.min(4, Math.round(config.csaCompressRatio || 4)))
  const topK = Math.max(1, Math.min(Math.min(tokens, limits.csaTopK), Math.round(config.csaTopK || 4)))
  const candidateTopKBlocks = Math.max(
    1,
    Math.min(limits.csaCandidateTopKBlocks, Math.round(Number.isFinite(config.csaCandidateTopKBlocks) ? config.csaCandidateTopKBlocks : 3)),
  )
  const candidateBlockSize = Math.max(
    1,
    Math.min(limits.csaCandidateBlockSize, Math.round(Number.isFinite(config.csaCandidateBlockSize) ? config.csaCandidateBlockSize : 2)),
  )
  const slidingWindow = Math.max(
    0,
    Math.min(limits.csaSlidingWindow, Math.round(Number.isFinite(config.csaSlidingWindow) ? config.csaSlidingWindow : 4)),
  )

  const tokenChars = Array.from({ length: tokens }, (_, i) => characters[i] ?? `t${i}`)
  const compressedCount = Math.floor(tokens / r)
  const tailCount = tokens % r

  // ---------------------------------------------------------------------------
  // 1) DSA / SFA: GLM-5.3 (78L, fixed 1:3 IndexShare) OR DeepSeek-V3.2 (61L, all independent)
  // ---------------------------------------------------------------------------
  const dsaTotalLayers = dsaModel === 'glm53' ? GLM53_LAYERS : DEEPSEEK_V32_LAYERS
  const dsaModelName = dsaModel === 'glm53' ? 'GLM-5.3' : 'DeepSeek-V3.2'
  const dsaLeaderIds =
    dsaModel === 'glm53'
      ? glmIndexLeaderLayerIds(dsaTotalLayers)
      : Array.from({ length: dsaTotalLayers }, (_, i) => i)
  const dsaIndexerLayers = dsaLeaderIds.length
  const dsaLeaderSet = new Set(dsaLeaderIds)
  const dsaAllIndependent = dsaIndexerLayers === dsaTotalLayers

  const dsaCols: SparseLayerColumn[] = tokenChars.map((ch, idx) => ({
    index: idx,
    label: `${idx}`,
    subLabel: ch,
    span: 1,
    kind: 'token',
    tokenIndices: [idx],
  }))
  const dsaTokenHeaders: SparseTokenHeaderCell[] = tokenChars.map((ch, idx) => ({
    index: idx,
    label: `${idx}`,
    subLabel: ch,
    kind: 'token',
  }))

  const dsaLeaderSelections = new Map<number, Set<number>>()
  for (const leader of dsaLeaderIds) {
    dsaLeaderSelections.set(leader, pickScatteredIndices(tokens, topK, 101 + leader * 37))
  }

  const dsaRows: SparseLayerRowData[] = Array.from({ length: dsaTotalLayers }, (_, layerIdx) => {
    const isLeader = dsaLeaderSet.has(layerIdx)
    const src = latestSourceAtOrBefore(layerIdx, dsaLeaderIds) ?? 0
    const sel = dsaLeaderSelections.get(src) ?? new Set<number>()
    const selectedIndices = Array.from(sel).sort((a, b) => a - b)
    const role: SparseLayerRole = dsaAllIndependent ? 'independent' : isLeader ? 'leader' : 'follower'
    const roleBadge = dsaAllIndependent ? '独立 Indexer' : isLeader ? '领队' : `复用层 ${src}`
    const cells: SparseMatrixCellState[] = dsaCols.map(col =>
      sel.has(col.index) ? (role === 'follower' ? 'reused' : 'selected') : 'skipped',
    )
    const summaryLine =
      role === 'follower'
        ? `${dsaModelName} 层 ${layerIdx}（跟随）：无 Indexer，直接复用领队层 ${src} 的 Top-${selectedIndices.length}（0 扫描）`
        : `${dsaModelName} 层 ${layerIdx}（${dsaAllIndependent ? '独立' : '领队'}）：全扫 ${tokens} 行 k_cache → 产出 Top-${selectedIndices.length}，读取 Main KV`
    return {
      layerIndex: layerIdx,
      role,
      roleBadge,
      kvSourceLayer: layerIdx,
      indexSourceLayer: src,
      ownsK: isLeader,
      isNewGroupStart: isLeader && layerIdx > 0 && !dsaAllIndependent,
      cells,
      selectedIndices,
      summaryLine,
    }
  })

  // ---------------------------------------------------------------------------
  // 2) KPool + Tail Ring (GLM-5.3-Flash: 45L = 11 Sparse MLA+KPool + 34 KDA)
  // ---------------------------------------------------------------------------
  const kpoolTotalLayers = GLM53_FLASH_TOTAL_LAYERS
  const kpoolLayerIds = glm53FlashKPoolLayerIds(kpoolTotalLayers)
  const kpoolLayerSet = new Set(kpoolLayerIds)

  const kpoolSlotHeaders: SparseSlotHeaderCell[] = [
    ...Array.from({ length: compressedCount }, (_, slot) => ({
      index: slot,
      label: `Pool ${slot}`,
      span: r,
      kind: 'slot' as const,
    })),
    ...Array.from({ length: r }, (_, k) => ({
      index: compressedCount + k,
      label: `Ring ${k}`,
      span: 1,
      kind: k < tailCount ? ('tail' as const) : ('tail_empty' as const),
    })),
  ]
  const kpoolCols: SparseLayerColumn[] = [
    ...Array.from({ length: compressedCount * r }, (_, tokIdx) => {
      const poolIndex = Math.floor(tokIdx / r)
      return {
        index: tokIdx,
        label: `Main KV ${tokIdx}`,
        subLabel: `${tokenChars[tokIdx]}，Pool ${poolIndex}`,
        span: 1,
        kind: 'token' as const,
        poolIndex,
        poolEnd: (tokIdx + 1) % r === 0,
        tokenIndices: [tokIdx],
      }
    }),
    ...Array.from({ length: r }, (_, k) => {
      const filled = k < tailCount
      const tokIdx = compressedCount * r + k
      return {
        index: compressedCount * r + k,
        label: `Ring ${k}`,
        subLabel: filled ? `${tokIdx}${tokenChars[tokIdx]}` : '空',
        span: 1,
        kind: filled ? ('tail' as const) : ('tail_empty' as const),
        tokenIndices: filled ? [tokIdx] : [],
      }
    }),
  ]
  const kpoolTokenHeaders: SparseTokenHeaderCell[] = [
    ...Array.from({ length: compressedCount * r }, (_, idx) => ({
      index: idx,
      label: `${idx}`,
      subLabel: tokenChars[idx],
      kind: 'token' as const,
    })),
    ...Array.from({ length: r }, (_, k) => {
      const filled = k < tailCount
      const tokIdx = compressedCount * r + k
      return {
        index: compressedCount * r + k,
        label: filled ? `${tokIdx}` : '空',
        subLabel: filled ? tokenChars[tokIdx] : 'Ring',
        kind: filled ? ('tail' as const) : ('tail_empty' as const),
      }
    }),
  ]

  const kpoolRows: SparseLayerRowData[] = Array.from({ length: kpoolTotalLayers }, (_, layerIdx) => {
    if (!kpoolLayerSet.has(layerIdx)) {
      return {
        layerIndex: layerIdx,
        role: 'kda_linear',
        roleBadge: 'KDA 线性层',
        kvSourceLayer: null,
        indexSourceLayer: null,
        ownsK: false,
        isNewGroupStart: false,
        cells: kpoolCols.map(() => 'none'),
        selectedIndices: [],
        summaryLine: `GLM-5.3-Flash 层 ${layerIdx}（KDA 线性注意力，3:1 混合）：无 Indexer 与逐 Token Main KV，维护固定大小递归态 + 卷积态`,
      }
    }
    const selPools = pickScatteredIndices(compressedCount, Math.min(Math.max(1, compressedCount), topK), 211 + layerIdx * 43)
    const selectedIndices = Array.from(selPools).sort((a, b) => a - b)
    const cells: SparseMatrixCellState[] = kpoolCols.map(col => {
      if (col.kind === 'tail') return 'tail'
      if (col.kind === 'tail_empty') return 'tail_empty'
      return col.poolIndex !== undefined && selPools.has(col.poolIndex) ? 'selected' : 'skipped'
    })
    return {
      layerIndex: layerIdx,
      role: 'independent',
      roleBadge: 'Sparse MLA + KPool',
      kvSourceLayer: layerIdx,
      indexSourceLayer: layerIdx,
      ownsK: true,
      isNewGroupStart: true,
      cells,
      selectedIndices,
      summaryLine: `GLM-5.3-Flash 层 ${layerIdx}（Sparse MLA + KPool）：Indexer 扫 ${compressedCount} Pool 选 ${selectedIndices.length} 个 → 展开读 ${selectedIndices.length}×${r}=${selectedIndices.length * r} 行未压缩 Main KV${tailCount > 0 ? ` + ${tailCount} 行 Tail 必读` : ''}`,
    }
  })

  // ---------------------------------------------------------------------------
  // 3) CSA (QLI) — DeepSeek-V4-Flash (40L = 2 pure SWA + 19 C4 QLI + 19 C128)
  // ---------------------------------------------------------------------------
  const csaTotalLayers = DEEPSEEK_V4_FLASH_TOTAL_LAYERS
  const v4Topo = deepseekV4FlashTopology(csaTotalLayers)
  const v4SwaSet = new Set(v4Topo.pureSwaLayerIds)
  const v4C4Set = new Set(v4Topo.c4QliLayerIds)

  const csaTailCols: SparseLayerColumn[] =
    tailCount > 0
      ? Array.from({ length: tailCount }, (_, k) => {
          const tokIdx = compressedCount * r + k
          return {
            index: compressedCount + k,
            label: `Tail ${k}`,
            subLabel: `${tokIdx}${tokenChars[tokIdx]}`,
            span: 1,
            kind: 'tail' as const,
            tokenIndices: [tokIdx],
          }
        })
      : [
          {
            index: compressedCount,
            label: 'Tail',
            subLabel: '空',
            span: 1,
            kind: 'tail_empty' as const,
            tokenIndices: [],
          },
        ]

  const csaCols: SparseLayerColumn[] = [
    ...Array.from({ length: compressedCount }, (_, slot) => {
      const start = slot * r
      const end = start + r - 1
      return {
        index: slot,
        label: `State ${slot}`,
        subLabel: `${start}–${end}`,
        span: r,
        kind: 'slot' as const,
        tokenIndices: Array.from({ length: r }, (_, k) => start + k),
      }
    }),
    ...csaTailCols,
  ]
  const csaTokenHeaders: SparseTokenHeaderCell[] = [
    ...Array.from({ length: compressedCount * r }, (_, idx) => ({
      index: idx,
      label: `${idx}`,
      subLabel: tokenChars[idx],
      kind: 'token' as const,
    })),
    ...(tailCount > 0
      ? Array.from({ length: tailCount }, (_, k) => {
          const tokIdx = compressedCount * r + k
          return {
            index: tokIdx,
            label: `${tokIdx}`,
            subLabel: tokenChars[tokIdx],
            kind: 'tail' as const,
          }
        })
      : [
          {
            index: compressedCount * r,
            label: '空',
            subLabel: 'Tail',
            kind: 'tail_empty' as const,
          },
        ]),
  ]

  const csaSwaCount = Math.min(tokens, slidingWindow)
  const c128States = Math.floor(tokens / 128)
  const c128Tail = tokens % 128

  const csaRows: SparseLayerRowData[] = Array.from({ length: csaTotalLayers }, (_, layerIdx) => {
    if (v4SwaSet.has(layerIdx)) {
      return {
        layerIndex: layerIdx,
        role: 'swa_only',
        roleBadge: '纯 SWA',
        compressRatio: 0,
        kvSourceLayer: null,
        indexSourceLayer: null,
        ownsK: false,
        isNewGroupStart: false,
        cells: csaCols.map(() => 'none'),
        selectedIndices: [],
        summaryLine: `DeepSeek-V4-Flash 层 ${layerIdx}（纯 SWA，compress_ratio=0）：无 QLI Indexer 与压缩 Main KV，仅读本层 ${csaSwaCount} 行 Local SWA`,
      }
    }
    if (!v4C4Set.has(layerIdx)) {
      const c128Selected = Array.from({ length: c128States }, (_, idx) => idx)
      return {
        layerIndex: layerIdx,
        role: 'c128_dense',
        roleBadge: c128States > 0 ? `C128（${c128States} 行直读）` : `C128（凑整 ${c128Tail}/128）`,
        compressRatio: 128,
        kvSourceLayer: layerIdx,
        indexSourceLayer: null,
        ownsK: false,
        isNewGroupStart: false,
        cells: csaCols.map(() => 'none'),
        selectedIndices: c128Selected,
        summaryLine:
          c128States > 0
            ? `DeepSeek-V4-Flash 层 ${layerIdx}（C128，compress_ratio=128，无 Indexer）：已压出 ${c128States} 行 C128 Main KV（每 128 Token → 1 行，全部直读）${c128Tail > 0 ? ` + ${c128Tail}/128 在 state_cache 凑整` : ''} + ${csaSwaCount} 行 Local SWA`
            : `DeepSeek-V4-Flash 层 ${layerIdx}（C128，compress_ratio=128，无 Indexer）：当前 num_tokens=${tokens} < 128，state_cache 凑整中（${c128Tail}/128），仅读 ${csaSwaCount} 行 Local SWA（调至 ≥128 可生成 C128 Main KV）`,
      }
    }
    const sel = pickScatteredIndices(compressedCount, Math.min(Math.max(1, compressedCount), topK), 307 + layerIdx * 53)
    const selectedIndices = Array.from(sel).sort((a, b) => a - b)
    const cells: SparseMatrixCellState[] = csaCols.map(col => {
      if (col.kind === 'tail') return 'tail'
      if (col.kind === 'tail_empty') return 'tail_empty'
      return sel.has(col.index) ? 'selected' : 'skipped'
    })
    return {
      layerIndex: layerIdx,
      role: 'independent',
      roleBadge: 'C4 QLI',
      compressRatio: r,
      kvSourceLayer: layerIdx,
      indexSourceLayer: layerIdx,
      ownsK: true,
      isNewGroupStart: false,
      cells,
      selectedIndices,
      summaryLine: `DeepSeek-V4-Flash 层 ${layerIdx}（C4 独立 QLI）：全扫 ${compressedCount} 行 k_cache → 1:1 选 Top-${selectedIndices.length} 压缩 Main KV${tailCount > 0 ? ` + ${tailCount} 行 Main Tail` : ''}${csaSwaCount > 0 ? ` + ${csaSwaCount} 行 Local SWA` : ''}`,
    }
  })

  // ---------------------------------------------------------------------------
  // 4) CSA2 (DeepSeek-V4.1-Flash: 40L exact topology & per-layer compress_ratios!)
  //    compress_ratios = [0, 0] + [2] * 18 + [1] * 20
  //    - [0, 1]      : pure SWA (compress_ratio = 0)
  //    - [2 .. 19]   : C2 compressed QLI (compress_ratio = 2, kv_sources = [2, 8, 14])
  //    - [20 .. 39]  : C1 uncompressed (compress_ratio = 1, candidate_source = 20, QSLI = [24, 28, 32, 36])
  //    - uses_candidate_filter = (index_source > 20) => True ONLY for layers 24..39!
  // ---------------------------------------------------------------------------
  const csa2TotalLayers = DEEPSEEK_V41_FLASH_TOTAL_LAYERS
  const v41Topo = deepseekV41FlashTopology(csa2TotalLayers)
  const csa2PureSwaSet = new Set(v41Topo.pureSwaLayerIds)
  const csa2IndexSourceIds = v41Topo.indexSourceLayerIds
  const csa2KvSourceIds = v41Topo.kvSourceLayerIds
  const csa2KvSourceSet = new Set(csa2KvSourceIds)
  const csa2QsliIds = v41Topo.qsliLayerIds
  const csa2QsliSet = new Set(csa2QsliIds)
  const hasQsliStage = csa2QsliIds.length > 0
  const candidateSourceLayer = v41Topo.candidateSourceLayer

  // Layers 2..19 use C2 compression (2:1); Layers 20..39 use C1 (1:1, uncompressed per-token)!
  const csa2C2Ratio = 2
  const csa2C2Count = Math.floor(tokens / csa2C2Ratio)
  const csa2C1Count = tokens

  const numCandidateBlocks = csa2C1Count > 0 ? Math.ceil(csa2C1Count / candidateBlockSize) : 0
  const effectiveBlockBudget = numCandidateBlocks > 0 ? Math.min(numCandidateBlocks, candidateTopKBlocks) : 0
  // SplitMix32 seed 25 cleanly includes Block 0 across common counts (e.g. 8->3: [0, 2, 6], 4->3: [0, 1, 2])
  const selectedBlockSet = hasQsliStage
    ? customCsa2CandidateBlocks && customCsa2CandidateBlocks.length > 0
      ? new Set(customCsa2CandidateBlocks.filter(b => b >= 0 && b < numCandidateBlocks))
      : pickScatteredIndices(numCandidateBlocks, effectiveBlockBudget, 25)
    : new Set(Array.from({ length: numCandidateBlocks }, (_, i) => i))

  const selectedBlockIds = Array.from(selectedBlockSet).sort((a, b) => a - b)
  const candidateSlotIndices: number[] = []
  for (let slot = 0; slot < csa2C1Count; slot++) {
    if (selectedBlockSet.has(Math.floor(slot / candidateBlockSize))) {
      candidateSlotIndices.push(slot)
    }
  }
  const candidateSlotSet = new Set(candidateSlotIndices)

  const coarseBlocks: SparseCoarseBlockHeader[] = Array.from({ length: numCandidateBlocks }, (_, blockIndex) => {
    const start = blockIndex * candidateBlockSize
    const end = Math.min(csa2C1Count, start + candidateBlockSize)
    const slotIndices = Array.from({ length: end - start }, (_, k) => start + k)
    return {
      blockIndex,
      spanUnits: slotIndices.length,
      selected: selectedBlockSet.has(blockIndex),
      slotIndices,
    }
  })

  const swaCount = Math.min(tokens, slidingWindow)
  const csa2Cols: SparseLayerColumn[] = [
    ...Array.from({ length: csa2C1Count }, (_, idx) => {
      const blockIndex = Math.floor(idx / candidateBlockSize)
      return {
        index: idx,
        label: `Key ${idx}`,
        subLabel: tokenChars[idx],
        span: 1,
        kind: 'slot' as const,
        blockIndex,
        blockSelected: selectedBlockSet.has(blockIndex),
        tokenIndices: [idx],
      }
    }),
    ...Array.from({ length: swaCount }, (_, k) => {
      const tokIdx = tokens - swaCount + k
      return {
        index: csa2C1Count + k,
        label: 'SWA',
        subLabel: `${tokIdx}${tokenChars[tokIdx]}`,
        span: 1,
        kind: 'swa' as const,
        tokenIndices: [tokIdx],
      }
    }),
  ]
  const csa2TokenHeaders: SparseTokenHeaderCell[] = [
    ...Array.from({ length: csa2C1Count }, (_, idx) => {
      const blockIndex = Math.floor(idx / candidateBlockSize)
      return {
        index: idx,
        label: `${idx}`,
        subLabel: tokenChars[idx],
        kind: 'token' as const,
        pruned: hasQsliStage && !selectedBlockSet.has(blockIndex),
      }
    }),
    ...Array.from({ length: swaCount }, (_, k) => {
      const tokIdx = tokens - swaCount + k
      return {
        index: tokens + k,
        label: `${tokIdx}`,
        subLabel: tokenChars[tokIdx],
        kind: 'swa' as const,
      }
    }),
  ]

  const csa2SourceSelections = new Map<number, Set<number>>()
  let prevQsliSelection = new Set<number>()
  for (const srcLayer of csa2IndexSourceIds) {
    if (hasQsliStage && srcLayer === candidateSourceLayer) {
      // Layer 20 (C1, compress_ratio=1): full-scans all blocks, outputs candidates & its own Top-K
      const picked = pickFromPool(
        candidateSlotIndices,
        Math.min(candidateSlotIndices.length, topK),
        409 + srcLayer * 29,
      )
      csa2SourceSelections.set(srcLayer, picked)
      prevQsliSelection = picked
    } else if (csa2QsliSet.has(srcLayer)) {
      // Layers 24, 28, 32, 36 (C1 QSLI): refine strictly inside Layer 20's candidate blocks
      const picked = pickDistinctFromPool(
        candidateSlotIndices,
        Math.min(candidateSlotIndices.length, topK),
        prevQsliSelection,
        617 + srcLayer * 47,
      )
      csa2SourceSelections.set(srcLayer, picked)
      prevQsliSelection = picked
    } else {
      // Layers 2, 8, 14 (C2, compress_ratio=2): full-scan C2 compressed states (0 .. csa2C2Count - 1)
      csa2SourceSelections.set(
        srcLayer,
        pickScatteredIndices(csa2C2Count, Math.min(Math.max(1, csa2C2Count), topK), 503 + srcLayer * 31),
      )
    }
  }

  const csa2Rows: SparseLayerRowData[] = Array.from({ length: csa2TotalLayers }, (_, layerIdx) => {
    if (csa2PureSwaSet.has(layerIdx)) {
      const cells: SparseMatrixCellState[] = csa2Cols.map(col => (col.kind === 'swa' ? 'swa' : 'none'))
      return {
        layerIndex: layerIdx,
        role: 'swa_only',
        roleBadge: '纯 SWA (r=0)',
        compressRatio: 0,
        usesCandidateFilter: false,
        kvSourceLayer: null,
        indexSourceLayer: null,
        ownsK: false,
        isNewGroupStart: false,
        cells,
        selectedIndices: [],
        summaryLine: `DeepSeek-V4.1-Flash 层 ${layerIdx}（纯 SWA，compress_ratio=0）：无 Long KV 与 Indexer，仅读本层 ${swaCount} 行 FP8 SWA`,
      }
    }

    const kvSrc = latestSourceAtOrBefore(layerIdx, csa2KvSourceIds)
    const idxSrc = latestSourceAtOrBefore(layerIdx, csa2IndexSourceIds)
    const sel = idxSrc !== null ? csa2SourceSelections.get(idxSrc) ?? new Set<number>() : new Set<number>()
    const selectedIndices = Array.from(sel).sort((a, b) => a - b)

    const isKvSrc = csa2KvSourceSet.has(layerIdx)
    const isCandSrc = hasQsliStage && layerIdx === candidateSourceLayer
    const isQsli = csa2QsliSet.has(layerIdx)
    const layerRatio = candidateSourceLayer !== null && layerIdx >= candidateSourceLayer ? 1 : csa2C2Ratio
    // Exact vllm_ascend/models/deepseek_v41/model.py:775 rule:
    // uses_candidate_filter = index_source is not None and index_source > candidate_source
    const usesCandidateFilter =
      hasQsliStage && candidateSourceLayer !== null && idxSrc !== null && idxSrc > candidateSourceLayer

    const role: SparseLayerRole = isCandSrc
      ? 'candidate_source'
      : isKvSrc
        ? 'qli_source'
        : isQsli
          ? 'qsli_refine'
          : 'follower'

    const roleBadge =
      role === 'candidate_source'
        ? 'C1 粗筛源（产出候选 Block）'
        : role === 'qli_source'
          ? 'C2 QLI 源 (r=2)'
          : role === 'qsli_refine'
            ? `QSLI 精排（复用层 ${candidateSourceLayer} 候选）`
            : `复用层 ${idxSrc} Top-K (r=${layerRatio})`

    const cells: SparseMatrixCellState[] = csa2Cols.map(col => {
      if (col.kind === 'swa') return 'swa'
      if (usesCandidateFilter) {
        if (!candidateSlotSet.has(col.index)) return 'pruned'
        if (sel.has(col.index)) return role === 'follower' ? 'reused' : 'selected'
        return 'candidate'
      }
      if (layerRatio === 2) {
        const c2Idx = Math.floor(col.index / 2)
        if (c2Idx >= csa2C2Count) return 'tail'
        return sel.has(c2Idx) ? (role === 'follower' ? 'reused' : 'selected') : 'skipped'
      }
      if (sel.has(col.index)) return role === 'follower' ? 'reused' : 'selected'
      return 'skipped'
    })

    const prunedKeys = csa2C1Count - candidateSlotIndices.length
    const summaryLine =
      role === 'candidate_source'
        ? `DeepSeek-V4.1-Flash 层 ${layerIdx}（C1 粗筛源，compress_ratio=1，owns_k=True）：全扫全部 ${numCandidateBlocks} Block（无跳读）→ 产出 Top-${selectedIndices.length} 与候选 [${selectedBlockIds.map(b => `Block ${b}`).join(', ')}]，供层 24,28,32,36 精排`
        : role === 'qli_source'
          ? `DeepSeek-V4.1-Flash 层 ${layerIdx}（C2 QLI 源，compress_ratio=2，owns_k=True）：持自有 2:1 压缩 k_cache 与 long_kv_cache，全扫 ${csa2C2Count} State → Top-${selectedIndices.length} + ${swaCount} SWA`
          : role === 'qsli_refine'
            ? `DeepSeek-V4.1-Flash 层 ${layerIdx}（QSLI 精排，compress_ratio=1，owns_k=False）：复用层 ${candidateSourceLayer} 候选 Block [${selectedBlockIds.map(b => `Block ${b}`).join(', ')}] 与 k_cache，独立 wq_b 仅扫 ${candidateSlotIndices.length} Key（淘汰 ${prunedKeys} Key）→ 独立 Top-${selectedIndices.length} + ${swaCount} SWA`
            : `DeepSeek-V4.1-Flash 层 ${layerIdx}（跟随，compress_ratio=${layerRatio}，indexer=None）：复用层 ${idxSrc} Top-${selectedIndices.length}（0 扫描），共读层 ${kvSrc} long_kv_cache + ${swaCount} SWA`

    return {
      layerIndex: layerIdx,
      role,
      roleBadge,
      compressRatio: layerRatio,
      usesCandidateFilter,
      kvSourceLayer: kvSrc,
      indexSourceLayer: idxSrc,
      ownsK: isKvSrc,
      isNewGroupStart: isKvSrc || isQsli,
      cells,
      selectedIndices,
      summaryLine,
    }
  })

  return {
    dsaModel,
    tokens,
    compressRatio: r,
    topK,
    dsaTotalLayers,
    dsaIndexerLayers,
    kpoolTotalLayers,
    kpoolActiveLayers: kpoolLayerIds.length,
    csaTotalLayers,
    csaQliLayers: v4Topo.c4QliLayerIds.length,
    csa2TotalLayers,
    csa2PureSwaLayers: v41Topo.pureSwaLayerIds.length,
    csa2IndexerLayers: csa2IndexSourceIds.length,
    kvSourceLayers: csa2KvSourceIds.length,
    qsliLayers: csa2QsliIds.length,
    candidateTopKBlocks,
    candidateBlockSize,
    slidingWindow,
    tokenChars,
    matrices: {
      dsa_sfa: {
        id: 'dsa_sfa',
        modelName: dsaModelName,
        totalLayers: dsaTotalLayers,
        activeIndexerLayers: dsaIndexerLayers,
        defaultLayerIndex: 0,
        totalGridUnits: tokens,
        tokenHeaders: dsaTokenHeaders,
        columns: dsaCols,
        candidateSourceLayer: null,
        kvSourceLayerIds: dsaLeaderIds,
        indexSourceLayerIds: dsaLeaderIds,
        rows: dsaRows,
        shapeSummary:
          dsaModel === 'glm53'
            ? `GLM-5.3（78 层）：固定 1:3 IndexShare，${dsaIndexerLayers} 领队 + ${dsaTotalLayers - dsaIndexerLayers} 跟随`
            : `DeepSeek-V3.2（61 层）：无 IndexShare，全部 61 层独立算 Top-K`,
      },
      kpool: {
        id: 'kpool',
        modelName: 'GLM-5.3-Flash',
        totalLayers: kpoolTotalLayers,
        activeIndexerLayers: kpoolLayerIds.length,
        defaultLayerIndex: kpoolLayerIds[0] ?? 0,
        totalGridUnits: compressedCount * r + r,
        tokenHeaders: kpoolTokenHeaders,
        slotHeaders: kpoolSlotHeaders,
        slotHeaderCornerLabel: 'KPool Key',
        columns: kpoolCols,
        candidateSourceLayer: null,
        kvSourceLayerIds: kpoolLayerIds,
        indexSourceLayerIds: kpoolLayerIds,
        rows: kpoolRows,
        shapeSummary: `GLM-5.3-Flash（45 层 = ${kpoolLayerIds.length} Sparse MLA + ${kpoolTotalLayers - kpoolLayerIds.length} KDA）：Indexer 压为 ${compressedCount} Pool，Main KV 不压缩`,
      },
      csa_qli: {
        id: 'csa_qli',
        modelName: 'DeepSeek-V4-Flash',
        totalLayers: csaTotalLayers,
        activeIndexerLayers: v4Topo.c4QliLayerIds.length,
        defaultLayerIndex: v4Topo.c4QliLayerIds[0] ?? 0,
        totalGridUnits: compressedCount * r + (tailCount > 0 ? tailCount : 1),
        tokenHeaders: csaTokenHeaders,
        slotHeaders: csaCols.map(c => ({
          index: c.index,
          label: c.label,
          span: c.span,
          kind: c.kind as 'slot' | 'tail' | 'tail_empty',
        })),
        slotHeaderCornerLabel: 'State (Main KV + Index)',
        columns: csaCols,
        candidateSourceLayer: null,
        kvSourceLayerIds: v4Topo.c4QliLayerIds,
        indexSourceLayerIds: v4Topo.c4QliLayerIds,
        rows: csaRows,
        shapeSummary: `DeepSeek-V4-Flash（40 层 = 2 纯 SWA + ${v4Topo.c4QliLayerIds.length} C4 QLI + ${v4Topo.c128LayerIds.length} C128）：C4 层同步压为 ${compressedCount} 行（1/${r}）`,
      },
      csa2_qsli: {
        id: 'csa2_qsli',
        modelName: 'DeepSeek-V4.1-Flash',
        totalLayers: csa2TotalLayers,
        activeIndexerLayers: csa2IndexSourceIds.length,
        defaultLayerIndex: csa2QsliIds[0] ?? candidateSourceLayer ?? 2,
        totalGridUnits: csa2C1Count + swaCount,
        tokenHeaders: csa2TokenHeaders,
        slotHeaders: csa2Cols.map(c => ({
          index: c.index,
          label: c.label,
          span: c.span,
          kind: c.kind as 'slot' | 'tail' | 'swa',
          pruned: c.kind === 'slot' && hasQsliStage && !c.blockSelected,
        })),
        slotHeaderCornerLabel: 'Long KV + Index',
        columns: csa2Cols,
        coarseBlocks,
        tailUnitSpan: 0,
        selectedBlockIds,
        totalCandidateBlocks: numCandidateBlocks,
        candidateSourceLayer,
        kvSourceLayerIds: csa2KvSourceIds,
        indexSourceLayerIds: csa2IndexSourceIds,
        rows: csa2Rows,
        shapeSummary: `DeepSeek-V4.1-Flash（40 层）：2 纯 SWA + 3 C2 源 + 1 C1 粗筛源（层 20 保留 ${selectedBlockIds.length}/${numCandidateBlocks} Block）+ 4 QSLI + 30 跟随`,
      },
    },
  }
}

/** Build real LLM-scale NPU Indexer memory & Decode index scan using EACH model's own real layer count. */
export function buildSparseRealScaleMetrics(
  config: Config,
  rawIndexTopK = 2048,
  dsaModel: DsaRepresentativeModel = 'glm53',
): SparseRealScaleSnapshot {
  const contextLen = Math.max(
    64,
    Math.min(2097152, Math.round(Number.isFinite(config.realContextLen) ? config.realContextLen : 32768)),
  )
  const r = Math.max(2, Math.min(4, Math.round(Number.isFinite(config.csaCompressRatio) ? config.csaCompressRatio : 4)))
  const indexTopK = Math.max(64, Math.min(65536, Math.round(Number.isFinite(rawIndexTopK) ? rawIndexTopK : 2048)))
  const candidateTopKBlocks = Math.max(
    1,
    Math.min(65536, Math.round(Number.isFinite(config.realCandidateTopKBlocks) ? config.realCandidateTopKBlocks : 2048)),
  )
  const candidateBlockSize = Math.max(
    1,
    Math.min(64, Math.round(Number.isFinite(config.realCandidateBlockSize) ? config.realCandidateBlockSize : 8)),
  )
  const dtype: 'bf16' | 'fp8' = config.realKvDtype === 'fp8' ? 'fp8' : 'bf16'
  const b = dtype === 'fp8' ? 1 : 2

  const indexRowBytes = dtype === 'fp8' ? INDEXER_FP8_ROW_BYTES : INDEXER_BF16_ROW_BYTES
  const indexRowDesc =
    dtype === 'fp8'
      ? `index_row_bytes = index_head_dim × 1 B + 4 B = ${INDEX_HEAD_DIM} + 4 = 132 B（FP8 Key + FP32 scale）`
      : `index_row_bytes = index_head_dim × 2 B = ${INDEX_HEAD_DIM} × 2 = 256 B（BF16 Key）`

  // Real per-model layer counts
  const dsaTotalLayers = dsaModel === 'glm53' ? GLM53_LAYERS : DEEPSEEK_V32_LAYERS
  const dsaLeaderIds =
    dsaModel === 'glm53'
      ? glmIndexLeaderLayerIds(dsaTotalLayers)
      : Array.from({ length: dsaTotalLayers }, (_, i) => i)
  const dsaIndexerLayers = dsaLeaderIds.length
  const dsaFollowerLayers = dsaTotalLayers - dsaIndexerLayers

  const kpoolTotalLayers = GLM53_FLASH_TOTAL_LAYERS
  const kpoolActiveLayers = glm53FlashKPoolLayerIds(kpoolTotalLayers).length // 11

  const csaTotalLayers = DEEPSEEK_V4_FLASH_TOTAL_LAYERS
  const v4Topo = deepseekV4FlashTopology(csaTotalLayers)
  const csaQliLayers = v4Topo.c4QliLayerIds.length // 19

  const csa2TotalLayers = DEEPSEEK_V41_FLASH_TOTAL_LAYERS
  const v41Topo = deepseekV41FlashTopology(csa2TotalLayers)
  const csa2PureSwaLayers = v41Topo.pureSwaLayerIds.length // 2
  const kvSourceLayers = v41Topo.kvSourceLayerIds.length // 4
  const qsliLayers = v41Topo.qsliLayerIds.length // 4
  const csa2IndexerLayers = v41Topo.indexSourceLayerIds.length // 8
  const csa2FollowerLayers = csa2TotalLayers - csa2PureSwaLayers - csa2IndexerLayers // 30

  // DeepSeek-V3.2 (61 independent layers) and GLM-5.3 (78 layers, 21 leaders) are both computed explicitly for direct bar comparison
  const dsv32TotalBytes = DEEPSEEK_V32_LAYERS * contextLen * indexRowBytes
  const glm53LeaderIds = glmIndexLeaderLayerIds(GLM53_LAYERS)
  const glm53IndexerLayers = glm53LeaderIds.length // 21
  const glm53FollowerLayers = GLM53_LAYERS - glm53IndexerLayers // 57
  const glm53TotalBytes = glm53IndexerLayers * contextLen * indexRowBytes

  const compressedStates = Math.floor(contextLen / r)
  const tailTokens = contextLen % r

  const formatIdList = (ids: number[]) =>
    ids.length <= 10 ? `[${ids.join(', ')}]` : `[${ids.slice(0, 8).join(', ')}, ..., ${ids[ids.length - 1]}]`

  // 1) DSA / SFA (GLM-5.3 78L w/ 1:3 IndexShare OR DeepSeek-V3.2 61L independent)
  const dsaTotalBytes = dsaModel === 'glm53' ? glm53TotalBytes : dsv32TotalBytes
  const dsaScanBytes = dsaTotalBytes
  const dsaShareSlots: SparseLayerShareSlot[] =
    dsaModel === 'glm53'
      ? [
          {
            layerIndex: 0,
            role: 'leader',
            label: `领队层（${dsaIndexerLayers} / 78 层）`,
            detail: `持 Indexer 与 k_cache（前 ${GLM_INDEX_SKIP_TOPK_OFFSET} 层均为领队，之后每 ${GLM_INDEX_TOPK_FREQ} 层 1 领队）`,
          },
          {
            layerIndex: 1,
            role: 'follower',
            label: `跟随层（${dsaFollowerLayers} / 78 层）`,
            detail: `无 Indexer，固定 1 领队 : ${GLM_INDEX_TOPK_FREQ - 1} 复用（0 扫描）`,
          },
        ]
      : [
          {
            layerIndex: 0,
            role: 'independent',
            label: `全部 ${DEEPSEEK_V32_LAYERS} 层独立`,
            detail: 'DeepSeek-V3.2 无跨层 IndexShare，每层持有自有 k_cache 并自算 Top-K',
          },
        ]

  // 2) KPool + Tail Ring (GLM-5.3-Flash: 11 KPool layers out of 45)
  const kpoolRowBytes = INDEXER_FP8_ROW_BYTES
  const tailRingPerLayerBytes = 2 * r * INDEX_HEAD_DIM * 4
  const kpoolTotalBytes = kpoolActiveLayers * (compressedStates * kpoolRowBytes + tailRingPerLayerBytes)
  const kpoolScanBytes = kpoolActiveLayers * (compressedStates * kpoolRowBytes + tailTokens * 2 * INDEX_HEAD_DIM * 4)

  // 3) CSA (QLI) — DeepSeek-V4-Flash: 19 C4 QLI layers out of 40
  const csaQliRowBytes = INDEX_HEAD_DIM * b
  const csaTotalBytes = csaQliLayers * compressedStates * csaQliRowBytes
  const csaScanBytes = csaTotalBytes

  // 4) CSA2 — DeepSeek-V4.1-Flash: exact compress_ratios = [0,0] + [2]*18 + [1]*20
  //    3 C2 kv_source layers [2, 8, 14] (ratio=2) + 1 C1 candidate_source layer [20] (ratio=1) + 4 QSLI [24, 28, 32, 36]
  const csa2C2SourceCount = 3
  const csa2C1SourceCount = 1
  const csa2C2States = Math.floor(contextLen / 2)
  const csa2C1States = contextLen
  const candidateStates = Math.min(csa2C1States, candidateTopKBlocks * candidateBlockSize)
  const csa2TotalBytes = (csa2C2SourceCount * csa2C2States + csa2C1SourceCount * csa2C1States) * CSA2_MXFP4_IDX_ROW_BYTES
  const csa2ScanBytes =
    (csa2C2SourceCount * csa2C2States + csa2C1SourceCount * csa2C1States + qsliLayers * candidateStates) *
    CSA2_MXFP4_IDX_ROW_BYTES

  const csa2ShareSlots: SparseLayerShareSlot[] = [
    {
      layerIndex: 0,
      role: 'swa_only',
      label: `纯 SWA（${csa2PureSwaLayers} 层）`,
      detail: '层 0, 1（r=0，无 Long KV 与 Indexer）',
    },
    {
      layerIndex: 1,
      role: 'qli_source',
      label: 'C2 QLI 源（3 层）',
      detail: '层 2, 8, 14（r=2 压缩，owns_k=True）',
    },
    {
      layerIndex: 2,
      role: 'coarse',
      label: 'C1 粗筛源（1 层）',
      detail: '层 20（r=1 不压缩，全扫产出 candidates）',
    },
    {
      layerIndex: 3,
      role: 'refine',
      label: `QSLI 精排（${qsliLayers} 层）`,
      detail: '层 24, 28, 32, 36（owns_k=False，跳读层 20）',
    },
    {
      layerIndex: 4,
      role: 'follower',
      label: `跟随层（${csa2FollowerLayers} 层）`,
      detail: 'indexer=None，直接复用前序源 Top-K（0 扫描）',
    },
  ]

  const dsv32ChartItem: SparseRealScaleChartItem = {
    key: 'deepseek_v32',
    archId: 'dsa_sfa',
    accentColor: '#475569',
    modelLabel: 'DeepSeek-V3.2（61L 全独立）',
    totalIndexerBytes: dsv32TotalBytes,
    decodeIndexScanBytes: dsv32TotalBytes,
    memoryFormulaSymbolic: `num_indexer_layers × num_tokens × index_row_bytes`,
    memoryFormulaNumeric: `= ${DEEPSEEK_V32_LAYERS} × ${contextLen} × ${indexRowBytes} B = ${formatBytes(dsv32TotalBytes)}`,
    memoryTooltip:
      `DeepSeek-V3.2（61 层，无跨层 IndexShare）：\n` +
      `num_indexer_layers = ${DEEPSEEK_V32_LAYERS}\n${indexRowDesc}`,
    scanFormulaSymbolic: `num_indexer_layers × num_tokens × index_row_bytes`,
    scanFormulaNumeric: `= ${DEEPSEEK_V32_LAYERS} × ${contextLen} × ${indexRowBytes} B = ${formatBytes(dsv32TotalBytes)}`,
    scanTooltip: `DeepSeek-V3.2 全部 61 层在 Decode 独立扫描 ${contextLen} 行 k_cache 产出 Top-${indexTopK}`,
  }

  const glm53ChartItem: SparseRealScaleChartItem = {
    key: 'glm53',
    archId: 'dsa_sfa',
    accentColor: SPARSE_ARCH_META.dsa_sfa.accentColor,
    modelLabel: 'GLM-5.3（78L / 21 领队）',
    totalIndexerBytes: glm53TotalBytes,
    decodeIndexScanBytes: glm53TotalBytes,
    memoryFormulaSymbolic: `num_indexer_layers × num_tokens × index_row_bytes`,
    memoryFormulaNumeric: `= ${glm53IndexerLayers} × ${contextLen} × ${indexRowBytes} B = ${formatBytes(glm53TotalBytes)}`,
    memoryTooltip:
      `GLM-5.3（78 层，固定 1:3 IndexShare，freq=${GLM_INDEX_TOPK_FREQ}，offset=${GLM_INDEX_SKIP_TOPK_OFFSET}）：\n` +
      `num_indexer_layers = 1 + ⌈(78 − 1) / 4⌉ = ${glm53IndexerLayers}\n${indexRowDesc}`,
    scanFormulaSymbolic: `num_indexer_layers × num_tokens × index_row_bytes`,
    scanFormulaNumeric: `= ${glm53IndexerLayers} × ${contextLen} × ${indexRowBytes} B = ${formatBytes(glm53TotalBytes)}`,
    scanTooltip: `GLM-5.3 仅 ${glm53IndexerLayers} 个领队层在 Decode 扫描 ${contextLen} 行 k_cache，其余 ${glm53FollowerLayers} 层复用 Top-${indexTopK}`,
  }

  const kpoolItem: SparseRealScaleItem = {
    id: 'kpool',
    modelLabel: 'GLM-5.3-Flash（45L / 11 KPool）',
    totalIndexerBytes: kpoolTotalBytes,
    decodeIndexScanBytes: kpoolScanBytes,
    memoryFormulaSymbolic: `num_kpool_layers × (⌊num_tokens / tokens_per_state⌋ × 132 B + 2 × tokens_per_state × index_head_dim × 4 B)`,
    memoryFormulaNumeric: `= ${kpoolActiveLayers} × (⌊${contextLen} / ${r}⌋ × 132 + 2 × ${r} × ${INDEX_HEAD_DIM} × 4) B = ${formatBytes(kpoolTotalBytes)}`,
    memoryTooltip:
      `GLM-5.3-Flash（45 层 = 11 层 Sparse MLA + KPool，34 层 KDA 线性层无 Indexer）：\n` +
      `num_kpool_layers = ${kpoolActiveLayers}（层 ${formatIdList(glm53FlashKPoolLayerIds())}）\n` +
      `132 B = 128 B (FP8 Pool Key) + 4 B (FP32 scale)，tail_cache = ${formatBytes(tailRingPerLayerBytes)} / 层`,
    scanFormulaSymbolic:
      tailTokens > 0
        ? `num_kpool_layers × (⌊num_tokens / tokens_per_state⌋ × 132 B + tail_tokens × 2 × index_head_dim × 4 B)`
        : `num_kpool_layers × ⌊num_tokens / tokens_per_state⌋ × 132 B`,
    scanFormulaNumeric:
      tailTokens > 0
        ? `= ${kpoolActiveLayers} × (${compressedStates} × 132 + ${tailTokens} × 2 × ${INDEX_HEAD_DIM} × 4) B = ${formatBytes(kpoolScanBytes)}`
        : `= ${kpoolActiveLayers} × ${compressedStates} × 132 B = ${formatBytes(kpoolScanBytes)}`,
    scanTooltip: `仅 ${kpoolActiveLayers} 层 Sparse MLA 在 Decode 扫描 ⌊${contextLen} / ${r}⌋ = ${compressedStates} 个 Pool${tailTokens > 0 ? ` + ${tailTokens} 行 Tail` : ''}`,
    layerShareTitle: null,
    layerShareSlots: [],
    layerShareSummary: null,
    layerShareTooltip: null,
  }

  const csaQliItem: SparseRealScaleItem = {
    id: 'csa_qli',
    modelLabel: 'DeepSeek-V4-Flash（40L / 19 C4）',
    totalIndexerBytes: csaTotalBytes,
    decodeIndexScanBytes: csaScanBytes,
    memoryFormulaSymbolic: `num_c4_qli_layers × ⌊num_tokens / tokens_per_state⌋ × index_head_dim × dtype_size`,
    memoryFormulaNumeric: `= ${csaQliLayers} × ⌊${contextLen} / ${r}⌋ × ${INDEX_HEAD_DIM} × ${b} B = ${formatBytes(csaTotalBytes)}`,
    memoryTooltip:
      `DeepSeek-V4-Flash（40 层 = 2 纯 SWA + 19 C4 QLI + 19 C128）：\n` +
      `仅 num_c4_qli_layers = ${csaQliLayers} 层（偶数层 2..38）持有 QLI Indexer\n` +
      `index_head_dim = ${INDEX_HEAD_DIM}，dtype_size = ${b} B（${dtype.toUpperCase()}）`,
    scanFormulaSymbolic: `num_c4_qli_layers × ⌊num_tokens / tokens_per_state⌋ × index_head_dim × dtype_size`,
    scanFormulaNumeric: `= ${csaQliLayers} × ${compressedStates} × ${INDEX_HEAD_DIM} × ${b} B = ${formatBytes(csaScanBytes)}`,
    scanTooltip: `${csaQliLayers} 层 C4 在 Decode 各自扫描 ${compressedStates} 行 k_cache，1:1 选 Top-${indexTopK} 压缩 Main KV`,
    layerShareTitle: null,
    layerShareSlots: [],
    layerShareSummary: null,
    layerShareTooltip: null,
  }

  const csa2Item: SparseRealScaleItem = {
    id: 'csa2_qsli',
    modelLabel: 'DeepSeek-V4.1-Flash（40L / 4源+4精排）',
    totalIndexerBytes: csa2TotalBytes,
    decodeIndexScanBytes: csa2ScanBytes,
    memoryFormulaSymbolic: `(3 × ⌊num_tokens / 2⌋ + 1 × num_tokens) × 68 B`,
    memoryFormulaNumeric: `= (3 × ${csa2C2States} + 1 × ${csa2C1States}) × 68 B = ${formatBytes(csa2TotalBytes)}`,
    memoryTooltip:
      `DeepSeek-V4.1-Flash 真实 compress_ratios = [0,0] + [2]×18 + [1]×20：\n` +
      `68 B = 64 B (MXFP4 Key) + 4 B (UE8M0 scale)\n` +
      `3 个 C2 kv_source（层 2, 8, 14，r=2）各存 ⌊num_tokens / 2⌋ = ${csa2C2States} 行\n` +
      `1 个 C1 candidate_source（层 20，r=1 不压缩）存 ${csa2C1States} 行，供层 20..39 共读`,
    scanFormulaSymbolic: `(3 × ⌊num_tokens / 2⌋ + 1 × num_tokens + 4 × candidate_states) × 68 B`,
    scanFormulaNumeric: `= (3 × ${csa2C2States} + 1 × ${csa2C1States} + 4 × ${candidateStates}) × 68 B = ${formatBytes(csa2ScanBytes)}`,
    scanTooltip:
      `DeepSeek-V4.1-Flash（40 层）扫描拆分：\n` +
      `纯 SWA = 2 层（层 0, 1，0 Long KV 扫描）\n` +
      `C2 QLI 源 = 3 层（层 2, 8, 14，各扫描 ${csa2C2States} 行）\n` +
      `C1 粗筛源 = 1 层（层 20，扫描 ${csa2C1States} 行并产出 candidates）\n` +
      `QSLI 精排 = 4 层（层 24, 28, 32, 36，只读 candidate_states = min(${csa2C1States}, ${candidateTopKBlocks} × ${candidateBlockSize}) = ${candidateStates}）\n` +
      `跟随 = 30 层（0 扫描）`,
    layerShareTitle: '跨层角色排布（DeepSeek-V4.1-Flash 40 层，色块与下方层号条一一对应）',
    layerShareSlots: csa2ShareSlots,
    layerShareSummary: '2 纯 SWA + 3 C2 源（2,8,14）+ 1 C1 粗筛源（20）+ 4 QSLI（24,28,32,36）+ 30 跟随',
    layerShareTooltip:
      `DeepSeek-V4.1-Flash 真实 40 层配置（vllm/tests/models/test_deepseek_v41_pipeline.py）：\n` +
      `compress_ratios = [0, 0] + [2]*18 + [1]*20\n` +
      `纯 SWA = [0, 1]，C2 kv_source = [2, 8, 14]，C1 candidate_source = 20，QSLI = [24, 28, 32, 36]`,
  }

  const activeDsaChart = dsaModel === 'glm53' ? glm53ChartItem : dsv32ChartItem

  return {
    params: {
      dsaModel,
      contextLen,
      dsaTotalLayers,
      dsaIndexerLayers,
      kpoolTotalLayers,
      kpoolActiveLayers,
      csaTotalLayers,
      csaQliLayers,
      csa2TotalLayers,
      csa2PureSwaLayers,
      csa2IndexerLayers,
      kvSourceLayers,
      qsliLayers,
      csa2FollowerLayers,
      layersPerIndexGroup: GLM_INDEX_TOPK_FREQ,
      compressRatio: r,
      indexTopK,
      candidateTopKBlocks,
      candidateBlockSize,
      candidateStates,
      dtype,
    },
    chartItems: [
      dsv32ChartItem,
      glm53ChartItem,
      {
        key: 'kpool',
        archId: 'kpool',
        accentColor: SPARSE_ARCH_META.kpool.accentColor,
        modelLabel: kpoolItem.modelLabel,
        totalIndexerBytes: kpoolItem.totalIndexerBytes,
        decodeIndexScanBytes: kpoolItem.decodeIndexScanBytes,
        memoryFormulaSymbolic: kpoolItem.memoryFormulaSymbolic,
        memoryFormulaNumeric: kpoolItem.memoryFormulaNumeric,
        memoryTooltip: kpoolItem.memoryTooltip,
        scanFormulaSymbolic: kpoolItem.scanFormulaSymbolic,
        scanFormulaNumeric: kpoolItem.scanFormulaNumeric,
        scanTooltip: kpoolItem.scanTooltip,
      },
      {
        key: 'csa_qli',
        archId: 'csa_qli',
        accentColor: SPARSE_ARCH_META.csa_qli.accentColor,
        modelLabel: csaQliItem.modelLabel,
        totalIndexerBytes: csaQliItem.totalIndexerBytes,
        decodeIndexScanBytes: csaQliItem.decodeIndexScanBytes,
        memoryFormulaSymbolic: csaQliItem.memoryFormulaSymbolic,
        memoryFormulaNumeric: csaQliItem.memoryFormulaNumeric,
        memoryTooltip: csaQliItem.memoryTooltip,
        scanFormulaSymbolic: csaQliItem.scanFormulaSymbolic,
        scanFormulaNumeric: csaQliItem.scanFormulaNumeric,
        scanTooltip: csaQliItem.scanTooltip,
      },
      {
        key: 'csa2_qsli',
        archId: 'csa2_qsli',
        accentColor: SPARSE_ARCH_META.csa2_qsli.accentColor,
        modelLabel: csa2Item.modelLabel,
        totalIndexerBytes: csa2Item.totalIndexerBytes,
        decodeIndexScanBytes: csa2Item.decodeIndexScanBytes,
        memoryFormulaSymbolic: csa2Item.memoryFormulaSymbolic,
        memoryFormulaNumeric: csa2Item.memoryFormulaNumeric,
        memoryTooltip: csa2Item.memoryTooltip,
        scanFormulaSymbolic: csa2Item.scanFormulaSymbolic,
        scanFormulaNumeric: csa2Item.scanFormulaNumeric,
        scanTooltip: csa2Item.scanTooltip,
      },
    ],
    items: {
      dsa_sfa: {
        id: 'dsa_sfa',
        modelLabel: activeDsaChart.modelLabel,
        totalIndexerBytes: dsaTotalBytes,
        decodeIndexScanBytes: dsaScanBytes,
        memoryFormulaSymbolic: activeDsaChart.memoryFormulaSymbolic,
        memoryFormulaNumeric: activeDsaChart.memoryFormulaNumeric,
        memoryTooltip: activeDsaChart.memoryTooltip,
        scanFormulaSymbolic: activeDsaChart.scanFormulaSymbolic,
        scanFormulaNumeric: activeDsaChart.scanFormulaNumeric,
        scanTooltip: activeDsaChart.scanTooltip,
        layerShareTitle:
          dsaModel === 'glm53' ? 'IndexShare 跨层共享（GLM-5.3 78 层，固定 1:3）' : '无跨层共享（DeepSeek-V3.2 61 层）',
        layerShareSlots: dsaShareSlots,
        layerShareSummary:
          dsaModel === 'glm53'
            ? `index_topk_freq=4，offset=2 → num_indexer_layers = 1 + ⌈77 / 4⌉ = 21`
            : `num_hidden_layers = 61，全部独立持 k_cache`,
        layerShareTooltip:
          dsaModel === 'glm53'
            ? `should_reuse_topk(layer_id) = max(layer_id − 1, 0) mod 4 ≠ 0\n领队层号 = ${formatIdList(dsaLeaderIds)}`
            : `DeepSeek-V3.2（61 层）全部独立计算 Indexer Top-K，无领队/跟随之分`,
      },
      kpool: kpoolItem,
      csa_qli: csaQliItem,
      csa2_qsli: csa2Item,
    },
  }
}
