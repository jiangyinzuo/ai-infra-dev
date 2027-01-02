import type {
  HisparseProfile,
  IndexerKvFormat,
  IndexerPackMode,
  KvManagerMode,
  MainKvFormat,
} from './kvModelRegistry.ts'
import type { KvWorkerSliceView } from './kvParallelism.ts'

/** One homogeneous spec region packed inside a physical KVCacheGroup block. */
export interface KvGroupRegion {
  id: string
  label: string
  color: string
  layers: number
  layerBytes: number
  regionBytes: number
  layerFormulaSymbolic: string
  layerFormulaNumeric: string
  layerFormulaTooltip: string
}

export interface KvGroupColumn {
  id: string
  shortLabel: string
  label: string
  color: string
  /** Number of identical KVCacheGroups sharing this physical block layout. */
  groupCount: number
  /** Total layer slots packed inside one physical block of this group. */
  layersPerGroup: number
  /** Primary per-layer byte size (used by homogeneous columns & tests). */
  layerBytes: number
  /** Ordered spec regions packed contiguously inside one block (1 for homogeneous, 2 for UniformType MLA+Indexer). */
  regions: KvGroupRegion[]
  packFormulaNumeric: string | null
  blocksFormulaNumeric: string
  blocksFormulaTooltip: string | null
  padFormulaNumeric: string
  payloadBytes: number
  padBytes: number
  padPercent: number
  /** Real blocks per request allocated across all `groupCount` groups of this layout. */
  blocksPerRequest: number
  /** Sample blocks shown in the schematic BlockPool diagram (Diagram 1). */
  samplePoolBlocks: number
  isTailGroup: boolean
  hostResident: boolean
}

export interface LogicalBlockEntry {
  reqId: string
  groupId: string
  logicalIndex: number
  tokenStart: number
  tokenEnd: number
  physicalBlockId: number
  /** Sub-page slot index inside a packed physical slab (PR #28665 IndexerManager), or null when 1 page/slab. */
  packedSlotIndex: number | null
  sharedPrefix: boolean
  blockHash: string | null
  blockHashFull: string | null
  hostBlockId: number | null
}

export interface PackedSlabPageSlot {
  slotIndex: number
  logicalIndex: number
  refCount: number
  shared: boolean
  blockHash: string
  blockHashFull: string
}

export interface ManagedRequest {
  id: string
  label: string
  tokens: number
  tokensTooltip: string
  totalLogicalBlocks: number
  omittedMiddleBlocks: number
  /** Per-group block tables for displayed sample blocks: groupId -> entries */
  tables: Record<string, LogicalBlockEntry[]>
}

export interface PhysicalBlockSlot {
  blockId: number
  state: 'null' | 'shared' | 'active' | 'cached_free' | 'free'
  groupId: string | null
  color: string
  refCount: number
  owners: string[]
  blockHash: string | null
  blockHashFull: string | null
  /** Non-empty when multiple native logical Indexer pages are packed inside one physical slab (PR #28665). */
  packedPages?: PackedSlabPageSlot[]
}

export interface IndexerPackingVariant {
  id: IndexerPackMode
  title: string
  managerLabel: string
  pagesPerSlab: number
  nativePageBytes: number
  payloadBytes: number
  padBytes: number
  padPercent: number
  utilizationPercent: number
  blocksPerRequest: number
  totalDeviceBlocksPerReq: number
  totalDeviceBytesPerReq: number
  totalPadBytesPerReq: number
  totalPadPercent: number
  packFormulaNumeric: string
  padFormulaNumeric: string
  blocksFormulaNumeric: string
}

export interface IndexerPackingComparison {
  prNumber: number
  prUrl: string
  prTitle: string
  activeMode: IndexerPackMode
  maxFeasiblePagesPerSlab: number
  indexerAlignBytes: number
  deviceAlignmentBytes: number
  strideBytes: number
  indexerLayers: number
  indexerLayerBytes: number
  indexerRowBytes: number
  blockSize: number
  profileLabel: string
  baseline: IndexerPackingVariant
  packed: IndexerPackingVariant
  savedIndexerBlocksPerReq: number
  savedDeviceBytesPerReq: number
  deviceKvReductionPercent: number
}

export interface HostBlockSlot {
  blockId: number
  state: 'null' | 'shared' | 'active' | 'free'
  refCount: number
  owners: string[]
  blockHash: string | null
}

type KvLayoutCategoryId = 'gqa' | 'mla' | 'mla_indexer' | 'hisparse' | 'kda'

export interface KvLayoutSection {
  id: KvLayoutCategoryId
  title: string
  accentColor: string
  columns: KvGroupColumn[]
  hostColumn?: KvGroupColumn | null
  hostFormula?: string | null
}

export interface KvManagerSnapshot {
  mode: KvManagerMode
  hisparseProfile: HisparseProfile
  mainKvFormat: MainKvFormat
  indexerFormat: IndexerKvFormat | null
  contextLen: number
  blockSize: number
  indexerBlockSize: number
  qHeads: number
  localQHeads: number
  tpSize: number
  gqaKvHeads: number
  headDim: number
  attnLayers: number
  indexerLayers: number
  kdaLayers: number
  dtype: 'bf16' | 'fp8'
  csaCompressRatio: number
  totalLogicalBlocks: number
  compressedRowsPerBlock: number | null
  strideBytes: number
  logicalBlocksFormula: string
  numStatesFormula: string | null
  numStatesTooltip: string | null
  indexerMergeFormula: string | null
  indexerMergeTooltip: string | null
  strideFormulaSymbolic: string
  strideFormulaNumeric: string
  layersPerGroupFormula: string | null
  layersPerGroupTooltip: string | null
  padFormula: string
  hostFormula: string | null
  hostFormulaTooltip: string | null
  totalDeviceBlocksTooltip: string
  totalPadTooltip: string
  deviceColumns: KvGroupColumn[]
  hostColumn: KvGroupColumn | null
  layoutSections: KvLayoutSection[]
  requests: ManagedRequest[]
  physicalBlocks: PhysicalBlockSlot[]
  hostBlocks: HostBlockSlot[]
  freeQueueIds: number[]
  /** Real per-request HBM blocks & byte totals across ALL real layers and full `contextLen`. */
  totalDeviceBlocksPerReq: number
  totalDeviceBytesPerReq: number
  totalPadBytesPerReq: number
  padPercent: number
  /** Present in `kimi_k31_hisparse` mode to drive PR #28665 before/after comparison UI. */
  indexerPackingComparison: IndexerPackingComparison | null
  /** Per-worker 5D slice derived from global TP / PCP / DCP / PP parallel topology. */
  workerSlice: KvWorkerSliceView
}

export interface ModeBuildContext {
  mode: KvManagerMode
  hisparseProfile: HisparseProfile
  indexerPackMode: IndexerPackMode
  mainKvFormat: MainKvFormat
  indexerFormat: IndexerKvFormat | null
  dtype: 'bf16' | 'fp8'
  contextLen: number
  blockSize: number
  logicalBlockSize: number
  qHeads: number
  tpSize: number
  localQHeads: number
  gqaKvHeads: number
  headDim: number
  attnLayers: number
  indexerLayers: number
  kdaLayers: number
  r: number
  totalLogicalBlocksA: number
  totalLogicalBlocksB: number
  reqBTokens: number
  baseCompressedRows: number
  gqaLayerBytes: number
  gqaFormulaSymbolic: string
  gqaFormulaNumeric: string
  gqaFormulaTooltip: string
  kdaLayerBytes: number
  kdaFormulaSymbolic: string
  kdaFormulaNumeric: string
  kdaFormulaTooltip: string
  tailLayerBytes: number
  tailFormulaSymbolic: string
  tailFormulaNumeric: string
  tailFormulaTooltip: string
}

export interface ModePlanResult {
  numStatesFormula: string | null
  numStatesTooltip: string | null
  indexerMergeFormula: string | null
  indexerMergeTooltip: string | null
  indexerBlockSize: number
  compressedRowsPerBlock: number | null
  strideBytes: number
  strideFormulaSymbolic: string
  strideFormulaNumeric: string
  layersPerGroupFormula: string | null
  layersPerGroupTooltip: string | null
  padFormula: string
  hostFormula: string | null
  hostFormulaTooltip: string | null
  deviceColumns: KvGroupColumn[]
  hostColumn: KvGroupColumn | null
  indexerPackingComparison: IndexerPackingComparison | null
  packedIndexerPagesPerSlab: number
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a))
  let y = Math.abs(Math.round(b))
  while (y !== 0) {
    const t = x % y
    x = y
    y = t
  }
  return x || 1
}

export function lcm(a: number, b: number): number {
  return Math.round((Math.abs(a) / gcd(a, b)) * Math.abs(b))
}

export function roundUp(value: number, alignment: number): number {
  if (alignment <= 1) return value
  return Math.ceil(value / alignment) * alignment
}

/** Exact port of `vllm_ascend/hisparse/layout.py::_blocks_per_slab`. */
export function computeBlocksPerSlab(stride: number, pageBytes: number, alignment: number): number {
  if (pageBytes <= 0 || alignment <= 0) return 1
  const maxN = Math.max(1, Math.floor(stride / pageBytes))
  for (let n = maxN; n >= 1; n--) {
    if (stride % (n * alignment) === 0) return n
  }
  return 1
}

export function formatMixRatio(kdaLayers: number, attnLayers: number): string {
  if (kdaLayers <= 0 || attnLayers <= 0) return ''
  if (kdaLayers % attnLayers === 0) return `${kdaLayers / attnLayers}:1`
  const rounded = Math.round(kdaLayers / attnLayers)
  return rounded >= 1 ? `${kdaLayers}:${attnLayers}（约 ${rounded}:1）` : `${kdaLayers}:${attnLayers}`
}

export function formatSeqBlocksFormulaNumeric(
  contextLen: number,
  blockSize: number,
  logicalBlockSize: number,
  totalLogicalBlocks: number,
): string {
  const dcpSize = Math.max(1, Math.round(logicalBlockSize / blockSize))
  if (dcpSize > 1) {
    return `blocks_per_request = ⌈num_tokens / (block_size × dcp_size)⌉ = ⌈${contextLen} / (${blockSize} × ${dcpSize})⌉ = ${totalLogicalBlocks}`
  }
  return `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocks}`
}

export function formatByteSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(bytes % 1024 === 0 ? 0 : 1)} KiB`
  return `${Math.round(bytes)} B`
}

/** Format bytes in exact KiB (zero rounding error across aligned pool equations). */
export function formatExactBytes(bytes: number): string {
  if (bytes < 1024) return `${Math.round(bytes)} B`
  if (bytes % 1024 === 0) return `${bytes / 1024} KiB`
  if ((bytes * 2) % 1024 === 0) return `${(bytes / 1024).toFixed(1)} KiB`
  if ((bytes * 4) % 1024 === 0) return `${(bytes / 1024).toFixed(2)} KiB`
  if ((bytes * 8) % 1024 === 0) return `${(bytes / 1024).toFixed(3)} KiB`
  return `${(bytes / 1024).toFixed(2)} KiB`
}

export function formatExactWithMiB(bytes: number): string {
  const exact = formatExactBytes(bytes)
  if (bytes >= 1024 ** 2) return `${exact} (${formatByteSize(bytes)})`
  return exact
}
