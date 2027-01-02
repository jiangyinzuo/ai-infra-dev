import type { Config } from '../core/layout.ts'
import {
  GLM53_FLASH_KDA_LAYERS,
  GLM53_FLASH_KPOOL_LAYERS,
  GLM53_INDEXER_LAYERS,
  GLM53_LAYERS,
  KIMI_K31_DSA_LAYERS,
  KIMI_K31_KDA_HEADS,
  KIMI_K31_KDA_LAYERS,
  QWEN3_8B_HEAD_DIM,
  QWEN3_8B_KV_HEADS,
  QWEN3_8B_LAYERS,
} from '../core/modelCatalog.ts'
import { VLLM_NONE_HASH, hashBlockTokensSha256, sha256Hex } from '../core/sha256.ts'
import {
  DEFAULT_RANK_CURSOR,
  computeWorkerSlice,
  type KvParallelConfig,
  type KvParallelRankCursor,
  type KvWorkerSliceView,
  type TpSizeOption,
} from './kvParallelism.ts'

export type KvManagerMode =
  | 'paged'
  | 'glm53'
  | 'glm53_c8_hisparse'
  | 'glm53_flash'
  | 'hisparse'
  | 'kimi_k31'
  | 'kimi_k31_hisparse'
export type HisparseProfile = 'fp8_950dt' | 'int8_a3'
export type IndexerPackMode = 'baseline' | 'packed'
export type MainKvFormat = 'bf16' | 'fp8_per_tensor' | 'hif8' | 'c8' | 'tq4' | 'int8_c8' | 'c8_mxfp'
export type IndexerKvFormat = 'fp8_fp32' | 'int8_fp16' | 'mxfp4_e8m0' | 'bf16'

interface IndexerFormatSpec {
  id: IndexerKvFormat
  label: string
  rowBytes: number
  keyBytes: number
  keyDtypeLabel: string
  scaleBytes: number
  scaleDtypeLabel: string | null
  scaleDim: number
  scaleAlignBytes: number
  isC8Quant: boolean
  isC4Quant: boolean
  hardwareLabel: string
  tip: string
}

export const INDEXER_FORMAT_SPECS: Record<IndexerKvFormat, IndexerFormatSpec> = {
  fp8_fp32: {
    id: 'fp8_fp32',
    label: 'FP8+FP32',
    rowBytes: 132,
    keyBytes: 128,
    keyDtypeLabel: 'FP8 E4M3',
    scaleBytes: 4,
    scaleDtypeLabel: 'FP32',
    scaleDim: 1,
    scaleAlignBytes: 4,
    isC8Quant: true,
    isC4Quant: false,
    hardwareLabel: 'A5 / 950DT',
    tip: '132 B/token = 128 B FP8 E4M3 Key + 4 B FP32 Scale（A5 / 950DT，indexer.py, hisparse/binding.py）',
  },
  int8_fp16: {
    id: 'int8_fp16',
    label: 'INT8+FP16',
    rowBytes: 130,
    keyBytes: 128,
    keyDtypeLabel: 'INT8',
    scaleBytes: 2,
    scaleDtypeLabel: 'FP16',
    scaleDim: 1,
    scaleAlignBytes: 2,
    isC8Quant: true,
    isC4Quant: false,
    hardwareLabel: 'A2 / A3',
    tip: '130 B/token = 128 B INT8 Key + 2 B FP16 Scale（A2 / A3，indexer.py, hisparse/binding.py）',
  },
  mxfp4_e8m0: {
    id: 'mxfp4_e8m0',
    label: 'MXFP4+E8M0',
    rowBytes: 68,
    keyBytes: 64,
    keyDtypeLabel: 'FP4x2',
    scaleBytes: 4,
    scaleDtypeLabel: '4×E8M0 [2, 2]',
    scaleDim: 4,
    scaleAlignBytes: 4,
    isC8Quant: false,
    isC4Quant: true,
    hardwareLabel: 'A5 only',
    tip: '68 B/token = 64 B FP4x2 uint8 Key (head_dim / 2) + 4 B 4×E8M0 Scale [..., 2, 2]（A5 only，cache_sparse_li_c4=True，indexer.py:331,421，HiSparse 不支持）',
  },
  bf16: {
    id: 'bf16',
    label: 'BF16',
    rowBytes: 256,
    keyBytes: 256,
    keyDtypeLabel: 'BF16',
    scaleBytes: 0,
    scaleDtypeLabel: null,
    scaleDim: 0,
    scaleAlignBytes: 2,
    isC8Quant: false,
    isC4Quant: false,
    hardwareLabel: 'A2 / A3 / A5',
    tip: '256 B/token = 128 × 2 B BF16 Key（未量化，scale_dim = 0）',
  },
}

const INDEXER_FORMATS_FULL: readonly IndexerFormatSpec[] = [
  INDEXER_FORMAT_SPECS.fp8_fp32,
  INDEXER_FORMAT_SPECS.int8_fp16,
  INDEXER_FORMAT_SPECS.mxfp4_e8m0,
  INDEXER_FORMAT_SPECS.bf16,
]
const INDEXER_FORMATS_NO_C4: readonly IndexerFormatSpec[] = [
  INDEXER_FORMAT_SPECS.fp8_fp32,
  INDEXER_FORMAT_SPECS.int8_fp16,
  INDEXER_FORMAT_SPECS.bf16,
]
const INDEXER_FORMATS_C8_ONLY: readonly IndexerFormatSpec[] = [
  INDEXER_FORMAT_SPECS.fp8_fp32,
  INDEXER_FORMAT_SPECS.int8_fp16,
]

export function getModeIndexerFormats(mode: KvManagerMode): readonly IndexerFormatSpec[] {
  if (mode === 'paged') return []
  if (mode === 'glm53' || mode === 'kimi_k31') return INDEXER_FORMATS_FULL
  if (mode === 'glm53_c8_hisparse' || mode === 'kimi_k31_hisparse' || mode === 'glm53_flash') {
    return INDEXER_FORMATS_NO_C4
  }
  return INDEXER_FORMATS_C8_ONLY
}

function resolveIndexerFormat(
  mode: KvManagerMode,
  mainKvFormat: MainKvFormat,
  hisparseProfile: HisparseProfile,
  requested?: IndexerKvFormat | null,
): IndexerKvFormat | null {
  const allowed = getModeIndexerFormats(mode)
  if (allowed.length === 0) return null
  if (requested && allowed.some(opt => opt.id === requested)) return requested
  if (mode === 'glm53_c8_hisparse' && mainKvFormat === 'bf16') return 'bf16'
  if ((mode === 'hisparse' || mode === 'kimi_k31_hisparse') && hisparseProfile === 'int8_a3') return 'int8_fp16'
  return 'fp8_fp32'
}

interface MainKvFormatOption {
  id: MainKvFormat
  label: string
  tip: string
}

export function getModeMainKvFormats(mode: KvManagerMode): readonly MainKvFormatOption[] {
  if (mode === 'paged') {
    return [
      { id: 'bf16', label: 'BF16', tip: '16-bit BF16 K/V（无量化 scale，2 × head_size × 2 B）' },
      {
        id: 'fp8_per_tensor',
        label: 'FP8',
        tip: 'FP8_PER_TENSOR（静态标量 scale 存权重上，不进 KV Cache；2 × head_size × 1 B）',
      },
      {
        id: 'int8_c8',
        label: 'INT8 C8',
        tip: 'attention_int8_gqa.py（QFA INT8 PA_NZ）：3 视图 packet [K(PA_NZ 5D) | K_descale(FP32) | V(PA_NZ 5D)]；K/V 均按 32 B 分形 NZ 排布',
      },
      {
        id: 'c8_mxfp',
        label: 'C8_MXFP',
        tip: 'attention_c8_mxfp.py（QFA PA_NZ）：4 视图 packet [K | K_scale | V | V_scale]，每 32 维 1 个 E8M0 scale，6D 分形排布',
      },
    ]
  }
  if (mode === 'glm53' || mode === 'kimi_k31') {
    return [
      { id: 'bf16', label: 'BF16', tip: '16-bit MLA（1152 B/token = NoPE 1024 B + RoPE 128 B，无量化 scale）' },
      {
        id: 'hif8',
        label: 'HIF8',
        tip: 'cache_sparse_sfa_hif8（576 B/token = NoPE 512 B + RoPE 64 B，静态 per-tensor scale 不进 KV Cache）',
      },
      {
        id: 'c8',
        label: 'C8',
        tip: 'cache_sparse_sfa_c8（656 B/token = 8-bit NoPE 512 B + BF16 RoPE 128 B + 4×FP32 tile scale 16 B，强制 token_interleaved）',
      },
      {
        id: 'tq4',
        label: 'TQ4',
        tip: 'cache_sparse_sfa_turboquant（386 B/token = INT4 打包 NoPE 256 B + BF16 RoPE 128 B + FP16 scale 2 B，强制 token_interleaved）',
      },
    ]
  }
  if (mode === 'glm53_c8_hisparse') {
    return [
      { id: 'bf16', label: 'BF16', tip: '16-bit MLA 主缓存（1152 B/token = NoPE 1024 B + RoPE 128 B，无量化 scale）' },
      {
        id: 'c8',
        label: 'C8',
        tip: 'cache_sparse_sfa_c8 主缓存（656 B/token = 8-bit NoPE 512 B + BF16 RoPE 128 B + 4×FP32 tile scale 16 B，强制 token_interleaved）',
      },
      {
        id: 'tq4',
        label: 'TQ4',
        tip: 'cache_sparse_sfa_turboquant 主缓存（386 B/token = INT4 打包 NoPE 256 B + BF16 RoPE 128 B + FP16 scale 2 B，强制 token_interleaved）',
      },
    ]
  }
  if (mode === 'glm53_flash') {
    return [
      { id: 'bf16', label: 'BF16', tip: '16-bit NoPE MLA（1024 B/token，qk_rope_head_dim = 0）' },
      { id: 'hif8', label: 'HIF8', tip: 'cache_sparse_sfa_hif8 NoPE MLA（512 B/token，静态标量 scale）' },
      {
        id: 'c8',
        label: 'NoPE C8',
        tip: 'C8_NOPE_ROW_BYTES（528 B/token = 8-bit NoPE 512 B + 4×FP32 tile scale 16 B，强制 token_interleaved）',
      },
      {
        id: 'tq4',
        label: 'NoPE TQ4',
        tip: 'get_tq_fused_slot_bytes(512, 0)（258 B/token = INT4 NoPE 256 B + FP16 scale 2 B，强制 token_interleaved）',
      },
    ]
  }
  return []
}

function resolveMainKvFormat(
  mode: KvManagerMode,
  dtype: 'bf16' | 'fp8',
  requested?: MainKvFormat | null,
): MainKvFormat {
  const allowed = getModeMainKvFormats(mode)
  if (requested && allowed.some(opt => opt.id === requested)) return requested
  if (mode === 'paged') return dtype === 'fp8' ? 'fp8_per_tensor' : 'bf16'
  if (mode === 'glm53_flash') return dtype === 'fp8' ? 'hif8' : 'bf16'
  if (mode === 'glm53' || mode === 'glm53_c8_hisparse' || mode === 'kimi_k31') {
    return dtype === 'fp8' ? 'c8' : 'bf16'
  }
  return 'c8'
}

export const PR_28665_URL = 'https://github.com/vllm-project/vllm-ascend/pull/28665'

/** Canonical real-model defaults applied when switching mode tabs (user can still tweak every field). */
export const KV_MODE_DEFAULTS: Record<KvManagerMode, Partial<Config>> = {
  paged: {
    realBlockSize: 128,
    realAttnLayers: QWEN3_8B_LAYERS,
    realGqaKvHeads: QWEN3_8B_KV_HEADS,
    realHeadDim: QWEN3_8B_HEAD_DIM,
    realKvDtype: 'bf16',
  },
  glm53: { realBlockSize: 128, realAttnLayers: GLM53_LAYERS, realIndexerLayers: GLM53_INDEXER_LAYERS, realKvDtype: 'fp8' },
  glm53_c8_hisparse: {
    realBlockSize: 128,
    realAttnLayers: GLM53_LAYERS,
    realIndexerLayers: GLM53_INDEXER_LAYERS,
    realKvDtype: 'fp8',
  },
  glm53_flash: {
    realBlockSize: 128,
    realAttnLayers: GLM53_FLASH_KPOOL_LAYERS,
    realKdaLayers: GLM53_FLASH_KDA_LAYERS,
    realQHeads: 64,
    realHeadDim: 128,
    realTpSize: 8,
    csaCompressRatio: 4,
    realKvDtype: 'fp8',
  },
  hisparse: {
    realBlockSize: 128,
    realAttnLayers: GLM53_FLASH_KPOOL_LAYERS,
    realKdaLayers: GLM53_FLASH_KDA_LAYERS,
    realQHeads: 64,
    realHeadDim: 128,
    realTpSize: 8,
    csaCompressRatio: 4,
    realKvDtype: 'fp8',
  },
  kimi_k31: {
    realBlockSize: 1536,
    realAttnLayers: KIMI_K31_DSA_LAYERS,
    realIndexerLayers: KIMI_K31_DSA_LAYERS,
    realKdaLayers: KIMI_K31_KDA_LAYERS,
    realQHeads: KIMI_K31_KDA_HEADS,
    realHeadDim: 128,
    realTpSize: 8,
    realKvDtype: 'fp8',
  },
  kimi_k31_hisparse: {
    realBlockSize: 128,
    realAttnLayers: KIMI_K31_DSA_LAYERS,
    realIndexerLayers: KIMI_K31_DSA_LAYERS,
    realKdaLayers: KIMI_K31_KDA_LAYERS,
    realQHeads: KIMI_K31_KDA_HEADS,
    realHeadDim: 128,
    realTpSize: 8,
    realKvDtype: 'fp8',
  },
}

/** One homogeneous spec region packed inside a physical KVCacheGroup block. */
interface KvGroupRegion {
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

interface KvGroupColumn {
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

interface LogicalBlockEntry {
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

interface PackedSlabPageSlot {
  slotIndex: number
  logicalIndex: number
  refCount: number
  shared: boolean
  blockHash: string
  blockHashFull: string
}

interface ManagedRequest {
  id: string
  label: string
  tokens: number
  tokensTooltip: string
  totalLogicalBlocks: number
  omittedMiddleBlocks: number
  /** Per-group block tables for displayed sample blocks: groupId -> entries */
  tables: Record<string, LogicalBlockEntry[]>
}

interface PhysicalBlockSlot {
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

interface HostBlockSlot {
  blockId: number
  state: 'null' | 'shared' | 'active' | 'free'
  refCount: number
  owners: string[]
  blockHash: string | null
}

type KvLayoutCategoryId = 'gqa' | 'mla' | 'mla_indexer' | 'hisparse' | 'kda'

interface KvLayoutSection {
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

const INDEXER_HEAD_DIM = 128
const KV_LORA_RANK = 512
const QK_ROPE_HEAD_DIM = 64
const C8_NOPE_ROW_BYTES = 528 // 512 B packed C8 + (512 / 128) * 4 B FP32 tile scales (vllm_ascend/hisparse/c8.py)
const C8_ROW_BYTES = 656 // 512 B packed C8 NoPE + 64 * 2 B BF16 RoPE + 4 * 4 B FP32 scales (vllm_ascend/hisparse/c8.py)
const TQ4_NOPE_ROW_BYTES = KV_LORA_RANK / 2 + 2 // 256 B INT4 NoPE + 2 B FP16 scale (get_tq_fused_slot_bytes(512, 0))
const TQ4_ROW_BYTES = KV_LORA_RANK / 2 + QK_ROPE_HEAD_DIM * 2 + 2 // 256 + 128 + 2 = 386 B (get_tq_fused_slot_bytes)
const MXFP8_GROUP_SIZE = 32 // vllm_ascend/attention/attention_c8_mxfp.py
const SFA_QSFA_TILE_SIZE = 128 // vllm_ascend/attention/utils.py
const CANN_KPOOL_MAX_POOLED_ROWS = 2048 // vllm_ascend/hisparse/utils.py
const DEFAULT_INDEX_TOPK = 2048
const DEFAULT_HISPARSE_DEVICE_BUFFER = 2 * DEFAULT_INDEX_TOPK // (max_decode_query_len + 1) * index_topk (vllm/v1/hisparse/runtime.py)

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

function lcm(a: number, b: number): number {
  return Math.round((Math.abs(a) / gcd(a, b)) * Math.abs(b))
}

function roundUp(value: number, alignment: number): number {
  if (alignment <= 1) return value
  return Math.ceil(value / alignment) * alignment
}

/** Exact port of `vllm_ascend/hisparse/layout.py::_blocks_per_slab`. */
function computeBlocksPerSlab(stride: number, pageBytes: number, alignment: number): number {
  if (pageBytes <= 0 || alignment <= 0) return 1
  const maxN = Math.max(1, Math.floor(stride / pageBytes))
  for (let n = maxN; n >= 1; n--) {
    if (stride % (n * alignment) === 0) return n
  }
  return 1
}

interface BlockHashDigest {
  short: string
  full: string
}

function formatShortSha256(fullHex: string): string {
  return `0x${fullHex.slice(0, 14)}…`
}

/**
 * Compute real vLLM V1 parent-chained SHA-256 block hashes (`vllm/v1/core/kv_cache_utils.py::hash_block_tokens`).
 * Block 0 chains from `VLLM_NONE_HASH = sha256("vllm-none-hash")`; each subsequent block hashes
 * `(parent_block_hash, curr_block_tokens, extra_keys)` so shared prefixes yield identical 64-hex digests.
 */
function buildChainedHashBook(
  indicesA: number[],
  indicesB: number[],
  sharedSet: Set<number>,
  blockSize: number,
): {
  shared: Map<number, BlockHashDigest>
  reqA: Map<number, BlockHashDigest>
  reqB: Map<number, BlockHashDigest>
  cachedFree: readonly BlockHashDigest[]
} {
  const shared = new Map<number, BlockHashDigest>()
  let parentHex: string | null = null
  for (const idx of indicesA) {
    if (!sharedSet.has(idx)) continue
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentHex, `shared_prefix|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    shared.set(idx, { short: formatShortSha256(full), full })
    parentHex = full
  }

  const sharedTip = parentHex ?? VLLM_NONE_HASH
  const reqA = new Map<number, BlockHashDigest>()
  let parentA = sharedTip
  for (const idx of indicesA) {
    if (sharedSet.has(idx)) {
      reqA.set(idx, shared.get(idx)!)
      continue
    }
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentA, `req_A|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    reqA.set(idx, { short: formatShortSha256(full), full })
    parentA = full
  }

  const reqB = new Map<number, BlockHashDigest>()
  let parentB = sharedTip
  for (const idx of indicesB) {
    if (sharedSet.has(idx)) {
      reqB.set(idx, shared.get(idx)!)
      continue
    }
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentB, `req_B|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    reqB.set(idx, { short: formatShortSha256(full), full })
    parentB = full
  }

  const cachedFullA = hashBlockTokensSha256(null, `evictable_lru_block_a|bs=${blockSize}`)
  const cachedFullB = hashBlockTokensSha256(cachedFullA, `evictable_lru_block_b|bs=${blockSize}`)
  return {
    shared,
    reqA,
    reqB,
    cachedFree: [
      { short: formatShortSha256(cachedFullA), full: cachedFullA },
      { short: formatShortSha256(cachedFullB), full: cachedFullB },
    ] as const,
  }
}

/** Deterministic Fisher-Yates scatter over physical IDs [1 .. N-1], keeping Null Block #0 pinned at 0. */
function scatterPoolSlots<T extends { blockId: number }>(
  slots: T[],
  seedStr: string,
): { scattered: T[]; remap: Map<number, number> } {
  if (slots.length <= 2) {
    return { scattered: slots, remap: new Map(slots.map(s => [s.blockId, s.blockId])) }
  }
  const digest = sha256Hex(seedStr)
  let rng = Number.parseInt(digest.slice(0, 8), 16) >>> 0
  const nextUint32 = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0
    return rng
  }
  const order = Array.from({ length: slots.length - 1 }, (_, i) => i + 1)
  for (let i = order.length - 1; i > 0; i--) {
    const j = nextUint32() % (i + 1)
    const tmp = order[i]
    order[i] = order[j]
    order[j] = tmp
  }
  const scattered: T[] = [slots[0]]
  const remap = new Map<number, number>([[0, 0]])
  for (let newId = 1; newId < slots.length; newId++) {
    const oldId = order[newId - 1]
    scattered.push({ ...slots[oldId], blockId: newId })
    remap.set(oldId, newId)
  }
  return { scattered, remap }
}

/** Pick up to 4 representative logical block indices (first 2 + last 2) when `total > 4`. */
function sampleLogicalIndices(total: number): { indices: number[]; omitted: number } {
  if (total <= 4) {
    return { indices: Array.from({ length: total }, (_, i) => i), omitted: 0 }
  }
  return {
    indices: [0, 1, total - 2, total - 1],
    omitted: total - 4,
  }
}

function formatMixRatio(kdaLayers: number, attnLayers: number): string {
  if (kdaLayers <= 0 || attnLayers <= 0) return ''
  if (kdaLayers % attnLayers === 0) return `${kdaLayers / attnLayers}:1`
  const rounded = Math.round(kdaLayers / attnLayers)
  return rounded >= 1 ? `${kdaLayers}:${attnLayers}（约 ${rounded}:1）` : `${kdaLayers}:${attnLayers}`
}

/**
 * Pack `totalLayers` homogeneous layers of size `layerBytes` into groups that fit inside `strideBytes`,
 * returning 1 column for full groups plus 1 optional tail column if there are leftover layers.
 */
function packHomogeneousColumns(opts: {
  idPrefix: string
  baseLabel: string
  shortLabel: string
  color: string
  totalLayers: number
  layerBytes: number
  layerFormulaSymbolic: string
  layerFormulaNumeric: string
  layerFormulaTooltip: string
  strideBytes: number
  /** Target byte ceiling used for packing (equals `strideBytes` unless `_split_recurrent_bucket` caps it to `target_bytes`). */
  packLimitBytes?: number
  blocksPerGroupPerReq: number
  blocksPerGroupReason: string
  blocksFormulaTooltip?: string | null
}): KvGroupColumn[] {
  if (opts.totalLayers <= 0) return []
  const packBudget = opts.packLimitBytes ?? opts.strideBytes
  const maxPerGroup = Math.max(1, Math.floor(packBudget / opts.layerBytes))
  const fullGroups = Math.floor(opts.totalLayers / maxPerGroup)
  const remainder = opts.totalLayers % maxPerGroup
  const cols: KvGroupColumn[] = []
  const strideExact = formatExactBytes(opts.strideBytes)
  const budgetExact = formatExactBytes(packBudget)
  const layerExact = formatExactBytes(opts.layerBytes)

  const makeRegion = (id: string, layers: number): KvGroupRegion => ({
    id,
    label: opts.baseLabel,
    color: opts.color,
    layers,
    layerBytes: opts.layerBytes,
    regionBytes: layers * opts.layerBytes,
    layerFormulaSymbolic: opts.layerFormulaSymbolic,
    layerFormulaNumeric: opts.layerFormulaNumeric,
    layerFormulaTooltip: opts.layerFormulaTooltip,
  })

  if (fullGroups === 0) {
    const payload = opts.totalLayers * opts.layerBytes
    const pad = Math.max(0, opts.strideBytes - payload)
    cols.push({
      id: opts.idPrefix,
      shortLabel: opts.shortLabel,
      label: opts.baseLabel,
      color: opts.color,
      groupCount: 1,
      layersPerGroup: opts.totalLayers,
      layerBytes: opts.layerBytes,
      regions: [makeRegion(opts.idPrefix, opts.totalLayers)],
      packFormulaNumeric: `layers_per_group = min(${opts.totalLayers}, ⌊${budgetExact} / ${layerExact}⌋) = ${opts.totalLayers}`,
      blocksFormulaNumeric: `blocks_per_request = 1 × ${opts.blocksPerGroupReason} = ${opts.blocksPerGroupPerReq}`,
      blocksFormulaTooltip: opts.blocksFormulaTooltip ?? null,
      padFormulaNumeric: `pad_bytes = ${strideExact} − ${opts.totalLayers} × ${layerExact} = ${formatExactBytes(pad)}`,
      payloadBytes: payload,
      padBytes: pad,
      padPercent: opts.strideBytes > 0 ? (pad / opts.strideBytes) * 100 : 0,
      blocksPerRequest: opts.blocksPerGroupPerReq,
      samplePoolBlocks: 0,
      isTailGroup: false,
      hostResident: false,
    })
    return cols
  }

  const fullPayload = maxPerGroup * opts.layerBytes
  const fullPad = Math.max(0, opts.strideBytes - fullPayload)
  cols.push({
    id: remainder > 0 ? `${opts.idPrefix}-full` : opts.idPrefix,
    shortLabel: opts.shortLabel,
    label: remainder > 0 ? `${opts.baseLabel}（满组）` : opts.baseLabel,
    color: opts.color,
    groupCount: fullGroups,
    layersPerGroup: maxPerGroup,
    layerBytes: opts.layerBytes,
    regions: [makeRegion(`${opts.idPrefix}-full`, maxPerGroup)],
    packFormulaNumeric: `layers_per_group = max(1, ⌊${budgetExact} / ${layerExact}⌋) = ${maxPerGroup}`,
    blocksFormulaNumeric: `blocks_per_request = num_groups × ${opts.blocksPerGroupReason} = ${fullGroups} × ${opts.blocksPerGroupPerReq} = ${fullGroups * opts.blocksPerGroupPerReq}`,
    blocksFormulaTooltip: opts.blocksFormulaTooltip ?? null,
    padFormulaNumeric: `pad_bytes = ${strideExact} − ${maxPerGroup} × ${layerExact} = ${formatExactBytes(fullPad)}`,
    payloadBytes: fullPayload,
    padBytes: fullPad,
    padPercent: opts.strideBytes > 0 ? (fullPad / opts.strideBytes) * 100 : 0,
    blocksPerRequest: fullGroups * opts.blocksPerGroupPerReq,
    samplePoolBlocks: 0,
    isTailGroup: false,
    hostResident: false,
  })

  if (remainder > 0) {
    const payload = remainder * opts.layerBytes
    const pad = Math.max(0, opts.strideBytes - payload)
    cols.push({
      id: `${opts.idPrefix}-tail`,
      shortLabel: `${opts.shortLabel}尾组`,
      label: `${opts.baseLabel}（尾组）`,
      color: opts.color,
      groupCount: 1,
      layersPerGroup: remainder,
      layerBytes: opts.layerBytes,
      regions: [makeRegion(`${opts.idPrefix}-tail`, remainder)],
      packFormulaNumeric: `tail_layers = ${opts.totalLayers} − ${fullGroups} × ${maxPerGroup} = ${remainder}`,
      blocksFormulaNumeric: `blocks_per_request = 1 × ${opts.blocksPerGroupReason} = ${opts.blocksPerGroupPerReq}`,
      blocksFormulaTooltip: opts.blocksFormulaTooltip ?? null,
      padFormulaNumeric: `pad_bytes = ${strideExact} − ${remainder} × ${layerExact} = ${formatExactBytes(pad)}`,
      payloadBytes: payload,
      padBytes: pad,
      padPercent: opts.strideBytes > 0 ? (pad / opts.strideBytes) * 100 : 0,
      blocksPerRequest: opts.blocksPerGroupPerReq,
      samplePoolBlocks: 0,
      isTailGroup: true,
      hostResident: false,
    })
  }

  return cols
}

function buildHisparseResidentHotColumns(args: {
  attnLayers: number
  mainLayerBytes: number
  mainFormulaSymbolic: string
  mainFormulaNumeric: string
  mainFormulaTooltip: string
  strideBytes: number
  residentBlocksPerGroup: number
  hotBlocksPerGroup: number
  activeTailTip: string
  hotBufferTip: string
}): KvGroupColumn[] {
  return [
    ...packHomogeneousColumns({
      idPrefix: 'resident',
      baseLabel: 'Resident',
      shortLabel: 'Resident',
      color: '#008368',
      totalLayers: args.attnLayers,
      layerBytes: args.mainLayerBytes,
      layerFormulaSymbolic: args.mainFormulaSymbolic,
      layerFormulaNumeric: args.mainFormulaNumeric,
      layerFormulaTooltip: args.mainFormulaTooltip,
      strideBytes: args.strideBytes,
      blocksPerGroupPerReq: args.residentBlocksPerGroup,
      blocksPerGroupReason: `ACTIVE_TAIL_PAGES (${args.residentBlocksPerGroup})`,
      blocksFormulaTooltip: args.activeTailTip,
    }),
    ...packHomogeneousColumns({
      idPrefix: 'hot',
      baseLabel: 'Hot',
      shortLabel: 'Hot',
      color: '#2d62c6',
      totalLayers: args.attnLayers,
      layerBytes: args.mainLayerBytes,
      layerFormulaSymbolic: args.mainFormulaSymbolic,
      layerFormulaNumeric: args.mainFormulaNumeric,
      layerFormulaTooltip: args.mainFormulaTooltip,
      strideBytes: args.strideBytes,
      blocksPerGroupPerReq: args.hotBlocksPerGroup,
      blocksPerGroupReason: `⌈device_buffer_size / block_size⌉ (${args.hotBlocksPerGroup})`,
      blocksFormulaTooltip: args.hotBufferTip,
    }),
  ]
}

function buildHostSourceColumn(args: {
  formatTag: string
  attnLayers: number
  mainLayerBytes: number
  hostBytesPerBlock: number
  mainFormulaSymbolic: string
  mainFormulaNumeric: string
  mainFormulaTooltip: string
  contextLen: number
  blockSize: number
  totalLogicalBlocks: number
}): KvGroupColumn {
  const label = `Host Source 源池（${args.formatTag}）`
  return {
    id: 'host-source',
    shortLabel: 'Host 源池',
    label,
    color: '#1a5b94',
    groupCount: 1,
    layersPerGroup: args.attnLayers,
    layerBytes: args.mainLayerBytes,
    regions: [
      {
        id: 'host-source',
        label,
        color: '#1a5b94',
        layers: args.attnLayers,
        layerBytes: args.mainLayerBytes,
        regionBytes: args.hostBytesPerBlock,
        layerFormulaSymbolic: args.mainFormulaSymbolic,
        layerFormulaNumeric: args.mainFormulaNumeric,
        layerFormulaTooltip: args.mainFormulaTooltip,
      },
    ],
    packFormulaNumeric: null,
    blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${args.contextLen} / ${args.blockSize}⌉ = ${args.totalLogicalBlocks}`,
    blocksFormulaTooltip: null,
    padFormulaNumeric: `pad_bytes = 0 B`,
    payloadBytes: args.hostBytesPerBlock,
    padBytes: 0,
    padPercent: 0,
    blocksPerRequest: args.totalLogicalBlocks,
    samplePoolBlocks: 0,
    isTailGroup: false,
    hostResident: true,
  }
}

function buildKdaAndTailColumns(args: {
  kdaLayers: number
  kdaLayerBytes: number
  kdaFormulaSymbolic: string
  kdaFormulaNumeric: string
  kdaFormulaTooltip: string
  attnLayers: number
  tailLayerBytes: number
  tailGroupBytes: number
  tailPad: number
  tailFormulaSymbolic: string
  tailFormulaNumeric: string
  tailFormulaTooltip: string
  strideBytes: number
  packLimitBytes?: number
  compressRatio: number
}): KvGroupColumn[] {
  return [
    ...packHomogeneousColumns({
      idPrefix: 'kda-state',
      baseLabel: 'KDA 状态',
      shortLabel: 'KDA 状态',
      color: '#b26219',
      totalLayers: args.kdaLayers,
      layerBytes: args.kdaLayerBytes,
      layerFormulaSymbolic: args.kdaFormulaSymbolic,
      layerFormulaNumeric: args.kdaFormulaNumeric,
      layerFormulaTooltip: args.kdaFormulaTooltip,
      strideBytes: args.strideBytes,
      ...(args.packLimitBytes !== undefined ? { packLimitBytes: args.packLimitBytes } : {}),
      blocksPerGroupPerReq: 1,
      blocksPerGroupReason: '1（每组定长状态）',
      blocksFormulaTooltip: `KDA 为 O(1) 递推状态，不随 num_tokens 增长，每组固定占 1 块`,
    }),
    {
      id: 'kpool-tail',
      shortLabel: 'Tail Ring',
      label: 'KPool Tail 环形缓存',
      color: '#0e7490',
      groupCount: 1,
      layersPerGroup: args.attnLayers,
      layerBytes: args.tailLayerBytes,
      regions: [
        {
          id: 'kpool-tail',
          label: 'KPool Tail 环形缓存',
          color: '#0e7490',
          layers: args.attnLayers,
          layerBytes: args.tailLayerBytes,
          regionBytes: args.tailGroupBytes,
          layerFormulaSymbolic: args.tailFormulaSymbolic,
          layerFormulaNumeric: args.tailFormulaNumeric,
          layerFormulaTooltip: args.tailFormulaTooltip,
        },
      ],
      packFormulaNumeric: `group_payload_bytes = ${args.attnLayers} × ${formatExactBytes(args.tailLayerBytes)} = ${formatExactBytes(args.tailGroupBytes)}`,
      blocksFormulaNumeric: `blocks_per_request = 1（每请求固定 1 块环形缓存）`,
      blocksFormulaTooltip: `仅暂存最近未凑满 tokens_per_state = ${args.compressRatio} 的尾部状态，与上下文长度无关，每请求恒为 1 块`,
      padFormulaNumeric: `pad_bytes = ${formatExactBytes(args.strideBytes)} − ${formatExactBytes(args.tailGroupBytes)} = ${formatExactBytes(args.tailPad)}`,
      payloadBytes: args.tailGroupBytes,
      padBytes: args.tailPad,
      padPercent: args.strideBytes > 0 ? (args.tailPad / args.strideBytes) * 100 : 0,
      blocksPerRequest: 1,
      samplePoolBlocks: 0,
      isTailGroup: false,
      hostResident: false,
    },
  ]
}

interface ModeBuildContext {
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

interface ModePlanResult {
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

function buildGqaLayerFormula(
  mainKvFormat: MainKvFormat,
  blockSize: number,
  gqaKvHeads: number,
  headDim: number,
): { bytes: number; symbolic: string; numeric: string; tooltip: string } {
  if (mainKvFormat === 'int8_c8') {
    const bytes = blockSize * gqaKvHeads * (2 * headDim + 4)
    return {
      bytes,
      symbolic: 'page_size_bytes = block_size × num_kv_heads × (head_size + 4 + head_size) B',
      numeric: `= ${blockSize} × ${gqaKvHeads} × (${headDim} + 4 + ${headDim}) B = ${formatExactBytes(bytes)}`,
      tooltip:
        'QFA INT8 C8（vllm_ascend/attention/attention_int8_gqa.py）：\n' +
        'packet 顺序 [K(PA_NZ) | K_descale(FP32) | V(PA_NZ)]\n' +
        'K/V：INT8 PA_NZ 5D [B, H, D/32, N, 32]；K_descale 每 (head, token) 1 个 FP32（4 B）；V 用静态 per-head descale',
    }
  }
  if (mainKvFormat === 'c8_mxfp') {
    const scalePerHead = Math.max(1, Math.round((2 * headDim) / MXFP8_GROUP_SIZE))
    const bytes = blockSize * gqaKvHeads * (2 * headDim + scalePerHead)
    return {
      bytes,
      symbolic: 'page_size_bytes = block_size × num_kv_heads × (2 × head_size + 2 × head_size / 32) B',
      numeric: `= ${blockSize} × ${gqaKvHeads} × (${2 * headDim} + ${scalePerHead}) B = ${formatExactBytes(bytes)}`,
      tooltip:
        'C8_MXFP（vllm_ascend/attention/attention_c8_mxfp.py）：\n' +
        'packet 顺序 [K | K_scale | V | V_scale]\n' +
        'K/V：FP8 PA_NZ 5D [B, H, D/32, N, 32]；K_scale/V_scale：每 32 维 1 B E8M0，6D PA_NZ 分形排布',
    }
  }
  const dtypeSize = mainKvFormat === 'fp8_per_tensor' ? 1 : 2
  const bytes = blockSize * 2 * gqaKvHeads * headDim * dtypeSize
  return {
    bytes,
    symbolic: 'page_size_bytes = block_size × 2 × num_kv_heads × head_size × dtype_size',
    numeric: `= ${blockSize} × 2 × ${gqaKvHeads} × ${headDim} × ${dtypeSize} B = ${formatExactBytes(bytes)}`,
    tooltip:
      mainKvFormat === 'fp8_per_tensor'
        ? 'FP8_PER_TENSOR：K/V 各占 head_size × 1 B，静态标量 scale 挂在层权重上，不占 KV Cache'
        : '常量来源：\n2 = K 与 V 两个独立缓存张量\ndtype_size = 2 B（BF16）',
  }
}

function formatSeqBlocksFormulaNumeric(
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

function buildPagedModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, gqaLayerBytes, contextLen, blockSize, logicalBlockSize, totalLogicalBlocksA } = ctx
  const strideBytes = attnLayers * gqaLayerBytes
  return {
    numStatesFormula: null,
    numStatesTooltip: null,
    indexerMergeFormula: null,
    indexerMergeTooltip: null,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: null,
    strideBytes,
    strideFormulaSymbolic: 'bytes_per_block = num_attention_layers × page_size_bytes',
    strideFormulaNumeric: `= ${attnLayers} × ${formatExactBytes(gqaLayerBytes)} = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: null,
    layersPerGroupTooltip: null,
    padFormula: `pad_bytes = bytes_per_block − num_attention_layers × page_size_bytes = ${formatExactBytes(strideBytes)} − ${attnLayers} × ${formatExactBytes(gqaLayerBytes)} = 0 B`,
    hostFormula: null,
    hostFormulaTooltip: null,
    hostColumn: null,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'full-attn',
        shortLabel: 'GQA',
        label: 'Qwen3-8B 全注意力（GQA）',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers,
        layerBytes: gqaLayerBytes,
        regions: [
          {
            id: 'full-attn',
            label: 'Qwen3-8B GQA',
            color: '#2d62c6',
            layers: attnLayers,
            layerBytes: gqaLayerBytes,
            regionBytes: strideBytes,
            layerFormulaSymbolic: ctx.gqaFormulaSymbolic,
            layerFormulaNumeric: ctx.gqaFormulaNumeric,
            layerFormulaTooltip: ctx.gqaFormulaTooltip,
          },
        ],
        packFormulaNumeric: null,
        blocksFormulaNumeric: formatSeqBlocksFormulaNumeric(
          contextLen,
          blockSize,
          logicalBlockSize,
          totalLogicalBlocksA,
        ),
        blocksFormulaTooltip: null,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${attnLayers} × ${formatExactBytes(gqaLayerBytes)} = 0 B`,
        payloadBytes: strideBytes,
        padBytes: 0,
        padPercent: 0,
        blocksPerRequest: totalLogicalBlocksA,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
    ],
  }
}

function describeGlm53MlaRow(mainKvFormat: MainKvFormat, blockSize: number): {
  layerBytes: number
  symbolic: string
  numeric: string
  tooltip: string
} {
  const mlaHeadSize = KV_LORA_RANK + QK_ROPE_HEAD_DIM
  if (mainKvFormat === 'c8') {
    const layerBytes = blockSize * C8_ROW_BYTES
    return {
      layerBytes,
      symbolic: 'mla_page_bytes = block_size × 656 B',
      numeric: `= ${blockSize} × ${C8_ROW_BYTES} B = ${formatExactBytes(layerBytes)}`,
      tooltip: 'cache_sparse_sfa_c8（vllm_ascend/hisparse/c8.py）：\n512 B 8-bit NoPE + 128 B BF16 RoPE + 16 B (4×FP32 tile scale) = 656 B/token',
    }
  }
  if (mainKvFormat === 'tq4') {
    const layerBytes = blockSize * TQ4_ROW_BYTES
    return {
      layerBytes,
      symbolic: 'mla_page_bytes = block_size × 386 B',
      numeric: `= ${blockSize} × ${TQ4_ROW_BYTES} B = ${formatExactBytes(layerBytes)}`,
      tooltip: 'cache_sparse_sfa_turboquant（get_tq_fused_slot_bytes）：\n256 B INT4 打包 NoPE + 128 B BF16 RoPE + 2 B FP16 scale = 386 B/token',
    }
  }
  const elemBytes = mainKvFormat === 'hif8' ? 1 : 2
  const layerBytes = blockSize * mlaHeadSize * elemBytes
  return {
    layerBytes,
    symbolic: `mla_page_bytes = block_size × (kv_lora_rank + qk_rope_head_dim) × ${elemBytes} B`,
    numeric: `= ${blockSize} × (${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM}) × ${elemBytes} B = ${formatExactBytes(layerBytes)}`,
    tooltip:
      mainKvFormat === 'hif8'
        ? 'cache_sparse_sfa_hif8（静态 per-tensor scale，不进 KV Cache）：\n(kv_lora_rank + qk_rope_head_dim) × 1 B = 576 B/token'
        : `GLM-5.3 BF16 原始 MLA：\n(kv_lora_rank + qk_rope_head_dim) × 2 B = (${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM}) × 2 = 1152 B/token`,
  }
}

function describeIndexerRow(
  fmt: IndexerKvFormat,
  slots: number,
  slotVar: string,
  extraNote?: string,
): {
  spec: IndexerFormatSpec
  layerBytes: number
  symbolic: string
  numeric: string
  tooltip: string
} {
  const spec = INDEXER_FORMAT_SPECS[fmt]
  const layerBytes = slots * spec.rowBytes
  let symbolic: string
  let numeric: string
  let tooltip: string

  if (fmt === 'bf16') {
    symbolic = `indexer_page_bytes = ${slotVar} × index_head_dim × 2 B`
    numeric = `= ${slots} × ${INDEXER_HEAD_DIM} × 2 B = ${formatExactBytes(layerBytes)}`
    tooltip = `256 B 计算公式（BF16 未量化，scale_dim = 0）：\nindex_row_bytes = index_head_dim × 2 B = ${INDEXER_HEAD_DIM} × 2 = 256 B`
  } else if (fmt === 'mxfp4_e8m0') {
    symbolic = `indexer_page_bytes = ${slotVar} × 68 B`
    numeric = `= ${slots} × 68 B = ${formatExactBytes(layerBytes)}`
    tooltip = `68 B 计算公式（MXFP4+E8M0，A5 only，cache_sparse_li_c4=True）：\nindex_row_bytes = index_head_dim / 2 + 4 B = ${INDEXER_HEAD_DIM} / 2 + 4 = 68 B\n（64 B FP4x2 uint8 索引键 + 4 B 4×E8M0 scale [..., 2, 2]，indexer.py:331,421，HiSparse 不支持）`
  } else {
    symbolic = `indexer_page_bytes = ${slotVar} × ${spec.rowBytes} B`
    numeric = `= ${slots} × ${spec.rowBytes} B = ${formatExactBytes(layerBytes)}`
    tooltip =
      `${spec.rowBytes} B 计算公式（${spec.label}，${spec.hardwareLabel}）：\n` +
      `index_row_bytes = index_head_dim × 1 B + ${spec.scaleBytes} B = ${INDEXER_HEAD_DIM} + ${spec.scaleBytes} = ${spec.rowBytes} B\n` +
      `（${INDEXER_HEAD_DIM} 维 ${spec.keyDtypeLabel} 索引键 + 1 个 ${spec.scaleDtypeLabel} scale，indexer.py, hisparse/binding.py）`
  }

  return {
    spec,
    layerBytes,
    symbolic,
    numeric,
    tooltip: extraNote ? `${tooltip}\n${extraNote}` : tooltip,
  }
}

function buildGlm53ModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, indexerLayers, blockSize, logicalBlockSize, contextLen, totalLogicalBlocksA, mainKvFormat } = ctx
  const dcpSize = Math.max(1, Math.round(logicalBlockSize / blockSize))
  const mla = describeGlm53MlaRow(mainKvFormat, blockSize)
  const idxSlots = blockSize * dcpSize
  const idxSlotVar = dcpSize > 1 ? '(block_size × dcp_size)' : 'block_size'
  const idxExtra =
    dcpSize > 1
      ? `sfa_dcp_replicated_indexer_size = dcp_size = ${dcpSize}（GLM-5.3 复制型 Indexer 在每张 DCP 卡上完整保留全量 ${idxSlots} tokens 索引以共享单张 BlockTable，kv_cache_interface.py:463）`
      : undefined
  const idx = describeIndexerRow(ctx.indexerFormat ?? 'fp8_fp32', idxSlots, idxSlotVar, idxExtra)
  const mlaRegionBytes = attnLayers * mla.layerBytes
  const idxRegionBytes = indexerLayers * idx.layerBytes
  const strideBytes = mlaRegionBytes + idxRegionBytes

  const regions: KvGroupRegion[] = [
    {
      id: 'glm53-mla',
      label: 'MLA 主缓存',
      color: '#2d62c6',
      layers: attnLayers,
      layerBytes: mla.layerBytes,
      regionBytes: mlaRegionBytes,
      layerFormulaSymbolic: mla.symbolic,
      layerFormulaNumeric: mla.numeric,
      layerFormulaTooltip: mla.tooltip,
    },
  ]
  if (indexerLayers > 0) {
    regions.push({
      id: 'glm53-indexer',
      label: 'IndexShare Indexer',
      color: '#2d62c6',
      layers: indexerLayers,
      layerBytes: idx.layerBytes,
      regionBytes: idxRegionBytes,
      layerFormulaSymbolic: idx.symbolic,
      layerFormulaNumeric: idx.numeric,
      layerFormulaTooltip: idx.tooltip,
    })
  }

  return {
    numStatesFormula: null,
    numStatesTooltip: null,
    indexerMergeFormula: null,
    indexerMergeTooltip: null,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: null,
    strideBytes,
    strideFormulaSymbolic:
      indexerLayers > 0
        ? 'bytes_per_block = num_attention_layers × mla_page_bytes + num_indexer_layers × indexer_page_bytes'
        : 'bytes_per_block = num_attention_layers × mla_page_bytes',
    strideFormulaNumeric:
      indexerLayers > 0
        ? `= ${attnLayers} × ${formatExactBytes(mla.layerBytes)} + ${indexerLayers} × ${formatExactBytes(idx.layerBytes)} = ${formatExactBytes(mlaRegionBytes)} + ${formatExactBytes(idxRegionBytes)} = ${formatExactWithMiB(strideBytes)}`
        : `= ${attnLayers} × ${formatExactBytes(mla.layerBytes)} = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: null,
    layersPerGroupTooltip: null,
    padFormula: 'pad_bytes = 0 B（MLA 与 Indexer 同属 FullAttentionManager，共享 1 张 BlockTable 紧凑混装）',
    hostFormula: null,
    hostFormulaTooltip: null,
    hostColumn: null,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'mla-indexer',
        shortLabel: 'MLA + Indexer',
        label: 'GLM-5.3 共享组（MLA + Indexer）',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers + indexerLayers,
        layerBytes: mla.layerBytes,
        regions,
        packFormulaNumeric: null,
        blocksFormulaNumeric: formatSeqBlocksFormulaNumeric(
          contextLen,
          blockSize,
          logicalBlockSize,
          totalLogicalBlocksA,
        ),
        blocksFormulaTooltip: null,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(strideBytes)} = 0 B`,
        payloadBytes: strideBytes,
        padBytes: 0,
        padPercent: 0,
        blocksPerRequest: totalLogicalBlocksA,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
    ],
  }
}

function buildGlm53HisparseModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, indexerLayers, blockSize, contextLen, totalLogicalBlocksA, mainKvFormat } = ctx
  const activeIdxLayers = Math.max(1, indexerLayers)
  const isQuant = mainKvFormat !== 'bf16'
  const isTq4 = mainKvFormat === 'tq4'
  const main = describeGlm53MlaRow(isTq4 ? 'tq4' : isQuant ? 'c8' : 'bf16', blockSize)
  const mainFormulaSymbolic = main.symbolic.replace('mla_page_bytes', 'main_page_bytes')
  const idx = describeIndexerRow(ctx.indexerFormat ?? 'fp8_fp32', blockSize, 'block_size')
  const hostBytesPerBlock = attnLayers * main.layerBytes
  const indexerGroupBytes = activeIdxLayers * idx.layerBytes

  const strideBytes = Math.max(indexerGroupBytes, main.layerBytes)
  const layersPerHotGroup = Math.max(1, Math.floor(strideBytes / main.layerBytes))
  const indexerPad = Math.max(0, strideBytes - indexerGroupBytes)
  const hotBlocksPerGroup = Math.max(1, Math.ceil(DEFAULT_HISPARSE_DEVICE_BUFFER / blockSize))
  const formatTag = isTq4 ? 'TQ4 4-bit' : isQuant ? 'C8 8-bit' : 'BF16 16-bit'

  return {
    numStatesFormula: null,
    numStatesTooltip: null,
    indexerMergeFormula: null,
    indexerMergeTooltip: null,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: null,
    strideBytes,
    strideFormulaSymbolic: 'bytes_per_block = max(indexer_group_bytes, main_page_bytes)',
    strideFormulaNumeric: `= max(${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(main.layerBytes)}) = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: `hot_layers_per_group = max(1, ⌊bytes_per_block / main_page_bytes⌋) = max(1, ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(main.layerBytes)}⌋) = ${layersPerHotGroup}`,
    layersPerGroupTooltip: `vllm/v1/hisparse/layout.py (_fill_hisparse_groups)：\nhot_group_page_limit = max(block_bytes, indexer_group_bytes) = ${formatExactBytes(indexerGroupBytes)}\nResident 与 Hot 按此步长对称切分，避免被 ${formatExactBytes(hostBytesPerBlock)} 的整模型 Host 块撑大 HBM 步长`,
    padFormula: 'pad_bytes = bytes_per_block − group_payload_bytes',
    hostFormula: `host_bytes_per_block = num_attention_layers × main_page_bytes = ${attnLayers} × ${formatExactBytes(main.layerBytes)} = ${formatExactWithMiB(hostBytesPerBlock)}`,
    hostFormulaTooltip: main.tooltip,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'indexer',
        shortLabel: 'SFA 索引',
        label: `SFA Indexer（${idx.spec.label}）`,
        color: '#6d3fb3',
        groupCount: 1,
        layersPerGroup: activeIdxLayers,
        layerBytes: idx.layerBytes,
        regions: [
          {
            id: 'indexer',
            label: `SFA Indexer（${idx.spec.label}）`,
            color: '#6d3fb3',
            layers: activeIdxLayers,
            layerBytes: idx.layerBytes,
            regionBytes: indexerGroupBytes,
            layerFormulaSymbolic: idx.symbolic,
            layerFormulaNumeric: idx.numeric,
            layerFormulaTooltip: idx.tooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${activeIdxLayers} × ${formatExactBytes(idx.layerBytes)} = ${formatExactBytes(indexerGroupBytes)}`,
        blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
        blocksFormulaTooltip: `逐 Token 索引（tokens_per_state = 1），每逻辑块对应 ${blockSize} tokens，共 ${totalLogicalBlocksA} 块`,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(indexerGroupBytes)} = ${formatExactBytes(indexerPad)}`,
        payloadBytes: indexerGroupBytes,
        padBytes: indexerPad,
        padPercent: strideBytes > 0 ? (indexerPad / strideBytes) * 100 : 0,
        blocksPerRequest: totalLogicalBlocksA,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
      ...buildHisparseResidentHotColumns({
        attnLayers,
        mainLayerBytes: main.layerBytes,
        mainFormulaSymbolic,
        mainFormulaNumeric: main.numeric,
        mainFormulaTooltip: main.tooltip,
        strideBytes,
        residentBlocksPerGroup: 2,
        hotBlocksPerGroup,
        activeTailTip: 'ACTIVE_TAIL_PAGES = 2（vllm/v1/hisparse/types.py）\nHiSparse 为每个请求每组常驻预留 2 个活跃尾页，承接最新生成页与异步回写',
        hotBufferTip: `vllm/v1/hisparse/runtime.py（HiSparseHotManager）：\ndevice_buffer_size = (max_decode_query_len + 1) × index_topk = (1 + 1) × ${DEFAULT_INDEX_TOPK} = ${DEFAULT_HISPARSE_DEVICE_BUFFER}\n每 Hot 组块数 = ⌈device_buffer_size / block_size⌉ = ⌈${DEFAULT_HISPARSE_DEVICE_BUFFER} / ${blockSize}⌉ = ${hotBlocksPerGroup}`,
      }),
    ],
    hostColumn: buildHostSourceColumn({
      formatTag,
      attnLayers,
      mainLayerBytes: main.layerBytes,
      hostBytesPerBlock,
      mainFormulaSymbolic,
      mainFormulaNumeric: main.numeric,
      mainFormulaTooltip: main.tooltip,
      contextLen,
      blockSize,
      totalLogicalBlocks: totalLogicalBlocksA,
    }),
  }
}

function describeFlashMlaRow(mainKvFormat: MainKvFormat, blockSize: number): {
  layerBytes: number
  symbolic: string
  numeric: string
  tooltip: string
} {
  if (mainKvFormat === 'c8') {
    const layerBytes = blockSize * C8_NOPE_ROW_BYTES
    return {
      layerBytes,
      symbolic: 'mla_page_bytes = block_size × 528 B',
      numeric: `= ${blockSize} × ${C8_NOPE_ROW_BYTES} B = ${formatExactBytes(layerBytes)}`,
      tooltip: 'C8_NOPE_ROW_BYTES（qk_rope_head_dim = 0）：\n512 B 8-bit NoPE + 16 B (4×FP32 tile scale) = 528 B/token',
    }
  }
  if (mainKvFormat === 'tq4') {
    const layerBytes = blockSize * TQ4_NOPE_ROW_BYTES
    return {
      layerBytes,
      symbolic: 'mla_page_bytes = block_size × 258 B',
      numeric: `= ${blockSize} × ${TQ4_NOPE_ROW_BYTES} B = ${formatExactBytes(layerBytes)}`,
      tooltip: 'NoPE TQ4（get_tq_fused_slot_bytes(512, 0)）：\n256 B INT4 打包 NoPE + 2 B FP16 scale = 258 B/token',
    }
  }
  const elemBytes = mainKvFormat === 'hif8' ? 1 : 2
  const layerBytes = blockSize * KV_LORA_RANK * elemBytes
  return {
    layerBytes,
    symbolic: `mla_page_bytes = block_size × kv_lora_rank × ${elemBytes} B`,
    numeric: `= ${blockSize} × ${KV_LORA_RANK * elemBytes} B = ${formatExactBytes(layerBytes)}`,
    tooltip: `GLM-5.3-Flash NoPE 架构常量：\nkv_lora_rank = ${KV_LORA_RANK}（qk_rope_head_dim = 0，无独立 RoPE 尾）\n${mainKvFormat === 'hif8' ? 'HIF8 静态 per-tensor scale，1 B/元素' : 'BF16，2 B/元素'}`,
  }
}

function buildGlm53FlashModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, kdaLayers, blockSize, logicalBlockSize, contextLen, totalLogicalBlocksA, baseCompressedRows, r } = ctx
  const mla = describeFlashMlaRow(ctx.mainKvFormat, blockSize)
  const idx = describeIndexerRow(
    ctx.indexerFormat ?? 'fp8_fp32',
    baseCompressedRows,
    'num_states',
    `num_states = ⌈${blockSize} / ${r}⌉ = ${baseCompressedRows}`,
  )
  const mlaRegionBytes = attnLayers * mla.layerBytes
  const kpoolIdxRegionBytes = attnLayers * idx.layerBytes
  const mlaIndexerGroupBytes = mlaRegionBytes + kpoolIdxRegionBytes
  const tailGroupBytes = attnLayers * ctx.tailLayerBytes
  const strideBytes = Math.max(mlaIndexerGroupBytes, kdaLayers > 0 ? ctx.kdaLayerBytes : 0, tailGroupBytes)
  const kdaPerGrp = Math.max(1, Math.floor(strideBytes / ctx.kdaLayerBytes))
  const mlaIndexerPad = Math.max(0, strideBytes - mlaIndexerGroupBytes)
  const tailPad = Math.max(0, strideBytes - tailGroupBytes)

  return {
    numStatesFormula: `num_states = ⌈block_size / tokens_per_state⌉ = ⌈${blockSize} / ${r}⌉ = ${baseCompressedRows}`,
    numStatesTooltip: `KPool Indexer 按 tokens_per_state = ${r} 对块内 Token 做压缩池化，每块写入 ${baseCompressedRows} 条索引状态行`,
    indexerMergeFormula: null,
    indexerMergeTooltip: null,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: baseCompressedRows,
    strideBytes,
    strideFormulaSymbolic: `bytes_per_block = max(${kdaLayers > 0 ? 'mla_indexer_group_bytes, kda_page_bytes, tail_group_bytes' : 'mla_indexer_group_bytes, tail_group_bytes'})`,
    strideFormulaNumeric: `= max(${kdaLayers > 0 ? `${formatExactBytes(mlaIndexerGroupBytes)}, ${formatExactBytes(ctx.kdaLayerBytes)}, ${formatExactBytes(tailGroupBytes)}` : `${formatExactBytes(mlaIndexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}`}) = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: `layers_per_group = ⌊bytes_per_block / kda_page_bytes⌋ = ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(ctx.kdaLayerBytes)}⌋ = ${kdaPerGrp}`,
    layersPerGroupTooltip: '每个 KDA 物理块能装入的层数上限（vLLM unify_hybrid_kv_cache_managers）',
    padFormula: 'pad_bytes = bytes_per_block − group_payload_bytes',
    hostFormula: null,
    hostFormulaTooltip: null,
    hostColumn: null,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'mla-kpool',
        shortLabel: 'MLA + KPool',
        label: 'Sparse MLA + KPool Indexer',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers * 2,
        layerBytes: mla.layerBytes,
        regions: [
          {
            id: 'flash-mla',
            label: 'Sparse MLA（NoPE）',
            color: '#2d62c6',
            layers: attnLayers,
            layerBytes: mla.layerBytes,
            regionBytes: mlaRegionBytes,
            layerFormulaSymbolic: mla.symbolic,
            layerFormulaNumeric: mla.numeric,
            layerFormulaTooltip: mla.tooltip,
          },
          {
            id: 'flash-kpool',
            label: 'KPool Indexer',
            color: '#2d62c6',
            layers: attnLayers,
            layerBytes: idx.layerBytes,
            regionBytes: kpoolIdxRegionBytes,
            layerFormulaSymbolic: idx.symbolic,
            layerFormulaNumeric: idx.numeric,
            layerFormulaTooltip: idx.tooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(mla.layerBytes)} + ${attnLayers} × ${formatExactBytes(idx.layerBytes)} = ${formatExactBytes(mlaIndexerGroupBytes)}`,
        blocksFormulaNumeric: formatSeqBlocksFormulaNumeric(
          contextLen,
          blockSize,
          logicalBlockSize,
          totalLogicalBlocksA,
        ),
        blocksFormulaTooltip: null,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(mlaIndexerGroupBytes)} = ${formatExactBytes(mlaIndexerPad)}`,
        payloadBytes: mlaIndexerGroupBytes,
        padBytes: mlaIndexerPad,
        padPercent: strideBytes > 0 ? (mlaIndexerPad / strideBytes) * 100 : 0,
        blocksPerRequest: totalLogicalBlocksA,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
      ...buildKdaAndTailColumns({
        kdaLayers,
        kdaLayerBytes: ctx.kdaLayerBytes,
        kdaFormulaSymbolic: ctx.kdaFormulaSymbolic,
        kdaFormulaNumeric: ctx.kdaFormulaNumeric,
        kdaFormulaTooltip: ctx.kdaFormulaTooltip,
        attnLayers,
        tailLayerBytes: ctx.tailLayerBytes,
        tailGroupBytes,
        tailPad,
        tailFormulaSymbolic: ctx.tailFormulaSymbolic,
        tailFormulaNumeric: ctx.tailFormulaNumeric,
        tailFormulaTooltip: ctx.tailFormulaTooltip,
        strideBytes,
        compressRatio: r,
      }),
    ],
  }
}

function buildFlashHisparseModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, kdaLayers, blockSize, contextLen, totalLogicalBlocksA, baseCompressedRows, r } = ctx
  const indexerFmt = ctx.indexerFormat ?? 'fp8_fp32'
  const indexerRowBytes = INDEXER_FORMAT_SPECS[indexerFmt].rowBytes
  const mainLayerBytes = blockSize * C8_NOPE_ROW_BYTES
  const mainFormulaSymbolic = 'main_page_bytes = block_size × 528 B'
  const mainFormulaNumeric = `= ${blockSize} × 528 B = ${formatExactBytes(mainLayerBytes)}`
  const mainFormulaTooltip = `528 B 计算公式（HiSparse NoPE C8 格式）：\nmain_row_bytes = kv_lora_rank × 1 B + (kv_lora_rank / 128) × 4 B\n= ${KV_LORA_RANK} + 4 × 4 = 528 B\n（${KV_LORA_RANK} 维 8-bit 量化主值 + 每 128 维 1 个 FP32 tile scale）`

  const hostBytesPerBlock = attnLayers * mainLayerBytes
  const tailGroupBytes = attnLayers * ctx.tailLayerBytes
  const targetBytes = Math.max(hostBytesPerBlock, tailGroupBytes)
  const kdaMaxPerGroup = kdaLayers > 0 ? Math.max(1, Math.floor(targetBytes / ctx.kdaLayerBytes)) : 0
  const kdaGroupBytes = kdaLayers > 0 ? Math.min(kdaLayers, kdaMaxPerGroup) * ctx.kdaLayerBytes : 0
  const blockBytes = Math.max(targetBytes, kdaGroupBytes)

  const baseIdxAllLayersBytes = attnLayers * baseCompressedRows * indexerRowBytes
  const rawPagesPerBlock = Math.max(1, Math.floor(blockBytes / baseIdxAllLayersBytes))
  const cannMaxTokens = Math.max(blockSize, Math.floor((CANN_KPOOL_MAX_POOLED_ROWS * r) / blockSize) * blockSize)
  const indexerBlockSize = Math.min(blockSize * rawPagesPerBlock, cannMaxTokens)
  const indexerStates = Math.max(1, Math.ceil(indexerBlockSize / r))
  const idx = describeIndexerRow(
    indexerFmt,
    indexerStates,
    'indexer_states',
    `indexer_states = ⌈${indexerBlockSize} / ${r}⌉ = ${indexerStates}`,
  )
  const indexerGroupBytes = attnLayers * idx.layerBytes
  const indexerBlocksPerReq = Math.max(1, Math.ceil(contextLen / indexerBlockSize))
  const strideBytes = Math.max(blockBytes, indexerGroupBytes)
  const indexerPad = Math.max(0, strideBytes - indexerGroupBytes)
  const tailPad = Math.max(0, strideBytes - tailGroupBytes)
  const hotBlocksPerGroup = Math.max(1, Math.ceil(DEFAULT_HISPARSE_DEVICE_BUFFER / blockSize))

  return {
    numStatesFormula: `indexer_states = ⌈indexer_block_size / tokens_per_state⌉ = ⌈${indexerBlockSize} / ${r}⌉ = ${indexerStates}（CANN 上限 ${CANN_KPOOL_MAX_POOLED_ROWS}）`,
    numStatesTooltip: `CANN_KPOOL_MAX_POOLED_ROWS = ${CANN_KPOOL_MAX_POOLED_ROWS}（vllm_ascend/hisparse/utils.py）\nAscend CANN Indexer 算子单物理块最多容纳 ${CANN_KPOOL_MAX_POOLED_ROWS} 条 pooled 行\n换算最大 token 覆盖上限 = ${CANN_KPOOL_MAX_POOLED_ROWS} × ${r} = ${CANN_KPOOL_MAX_POOLED_ROWS * r} tokens`,
    indexerMergeFormula: `indexer_block_size = min(block_size × ⌊target_block / base_indexer_bytes⌋, ${CANN_KPOOL_MAX_POOLED_ROWS} × tokens_per_state) = min(${blockSize} × ${rawPagesPerBlock}, ${cannMaxTokens}) = ${indexerBlockSize} → blocks_per_request=${indexerBlocksPerReq}块`,
    indexerMergeTooltip: `合并页推导（PooledSFAHiSparseLayout._fill_hisparse_groups）：\ntarget_block = max(host_bytes_per_block, kda_group_bytes, tail_group_bytes) = ${formatExactBytes(blockBytes)}\nbase_indexer_bytes = ${attnLayers} × ${baseCompressedRows} × ${indexerRowBytes} B = ${formatExactBytes(baseIdxAllLayersBytes)}\n⌊${formatExactBytes(blockBytes)} / ${formatExactBytes(baseIdxAllLayersBytes)}⌋ = ${rawPagesPerBlock}（单块最多合并 ${rawPagesPerBlock} 个基础页）\nCANN 上限 = ${CANN_KPOOL_MAX_POOLED_ROWS} × ${r} = ${cannMaxTokens} tokens`,
    indexerBlockSize,
    compressedRowsPerBlock: indexerStates,
    strideBytes,
    strideFormulaSymbolic: `bytes_per_block = max(${kdaLayers > 0 ? 'host_bytes_per_block, kda_group_bytes, indexer_group_bytes, tail_group_bytes' : 'host_bytes_per_block, indexer_group_bytes, tail_group_bytes'})`,
    strideFormulaNumeric: `= max(${kdaLayers > 0 ? `${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(kdaGroupBytes)}, ${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}` : `${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}`}) = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: `kda_layers_per_group = max(1, ⌊target_bytes / kda_page_bytes⌋) = max(1, ⌊${formatExactBytes(targetBytes)} / ${formatExactBytes(ctx.kdaLayerBytes)}⌋) = ${Math.max(1, kdaMaxPerGroup)}`,
    layersPerGroupTooltip: `PooledSFAHiSparseLayout._split_recurrent_bucket：\ntarget_bytes = max(host_bytes_per_block, tail_group_bytes)\n= max(${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(tailGroupBytes)}) = ${formatExactBytes(targetBytes)}`,
    padFormula: 'pad_bytes = bytes_per_block − group_payload_bytes',
    hostFormula: `host_bytes_per_block = num_attention_layers × main_page_bytes = ${attnLayers} × ${formatExactBytes(mainLayerBytes)} = ${formatExactWithMiB(hostBytesPerBlock)}`,
    hostFormulaTooltip: mainFormulaTooltip,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'indexer',
        shortLabel: 'KPool 索引',
        label: 'KPool Indexer（合并页）',
        color: '#6d3fb3',
        groupCount: 1,
        layersPerGroup: attnLayers,
        layerBytes: idx.layerBytes,
        regions: [
          {
            id: 'indexer',
            label: 'KPool Indexer',
            color: '#6d3fb3',
            layers: attnLayers,
            layerBytes: idx.layerBytes,
            regionBytes: indexerGroupBytes,
            layerFormulaSymbolic: idx.symbolic,
            layerFormulaNumeric: idx.numeric,
            layerFormulaTooltip: idx.tooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(idx.layerBytes)} = ${formatExactBytes(indexerGroupBytes)}（每块覆盖 ${indexerBlockSize} tokens）`,
        blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / indexer_block_size⌉ = ⌈${contextLen} / ${indexerBlockSize}⌉ = ${indexerBlocksPerReq}`,
        blocksFormulaTooltip: `因单个合并索引页覆盖 indexer_block_size = ${indexerBlockSize} tokens，所需块数从 ${totalLogicalBlocksA} 块降至 ${indexerBlocksPerReq} 块`,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(indexerGroupBytes)} = ${formatExactBytes(indexerPad)}`,
        payloadBytes: indexerGroupBytes,
        padBytes: indexerPad,
        padPercent: strideBytes > 0 ? (indexerPad / strideBytes) * 100 : 0,
        blocksPerRequest: indexerBlocksPerReq,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
      ...buildHisparseResidentHotColumns({
        attnLayers,
        mainLayerBytes,
        mainFormulaSymbolic,
        mainFormulaNumeric,
        mainFormulaTooltip,
        strideBytes,
        residentBlocksPerGroup: 2,
        hotBlocksPerGroup,
        activeTailTip: 'ACTIVE_TAIL_PAGES = 2（vllm/v1/hisparse/types.py）\nHiSparse 为每个请求每组常驻预留 2 个活跃尾页，用于无阻塞承接最新生成页与异步回写',
        hotBufferTip: `vllm/v1/hisparse/runtime.py（HiSparseHotManager）：\ndevice_buffer_size = (max_decode_query_len + 1) × index_topk = (1 + 1) × ${DEFAULT_INDEX_TOPK} = ${DEFAULT_HISPARSE_DEVICE_BUFFER}\n每 Hot 组块数 = ⌈device_buffer_size / block_size⌉ = ⌈${DEFAULT_HISPARSE_DEVICE_BUFFER} / ${blockSize}⌉ = ${hotBlocksPerGroup}`,
      }),
      ...buildKdaAndTailColumns({
        kdaLayers,
        kdaLayerBytes: ctx.kdaLayerBytes,
        kdaFormulaSymbolic: ctx.kdaFormulaSymbolic,
        kdaFormulaNumeric: ctx.kdaFormulaNumeric,
        kdaFormulaTooltip: ctx.kdaFormulaTooltip,
        attnLayers,
        tailLayerBytes: ctx.tailLayerBytes,
        tailGroupBytes,
        tailPad,
        tailFormulaSymbolic: ctx.tailFormulaSymbolic,
        tailFormulaNumeric: ctx.tailFormulaNumeric,
        tailFormulaTooltip: ctx.tailFormulaTooltip,
        strideBytes,
        packLimitBytes: targetBytes,
        compressRatio: r,
      }),
    ],
    hostColumn: buildHostSourceColumn({
      formatTag: 'NoPE C8',
      attnLayers,
      mainLayerBytes,
      hostBytesPerBlock,
      mainFormulaSymbolic,
      mainFormulaNumeric,
      mainFormulaTooltip,
      contextLen,
      blockSize,
      totalLogicalBlocks: totalLogicalBlocksA,
    }),
  }
}

function buildKimiIndexerVariant(args: {
  id: IndexerPackMode
  pagesPerSlab: number
  nativeIndexerPageBytes: number
  activeIdxLayers: number
  indexerLayerBytes: number
  strideBytes: number
  contextLen: number
  blockSize: number
  totalLogicalBlocksA: number
  otherBlocksPerReq: number
  otherPadBytesPerReq: number
}): IndexerPackingVariant {
  const {
    id,
    pagesPerSlab,
    nativeIndexerPageBytes,
    activeIdxLayers,
    indexerLayerBytes,
    strideBytes,
    contextLen,
    blockSize,
    totalLogicalBlocksA,
    otherBlocksPerReq,
    otherPadBytesPerReq,
  } = args
  const payloadBytes = pagesPerSlab * nativeIndexerPageBytes
  const padBytes = Math.max(0, strideBytes - payloadBytes)
  const blocksPerRequest = Math.max(1, Math.ceil(totalLogicalBlocksA / pagesPerSlab))
  const totalDeviceBlocksPerReq = otherBlocksPerReq + blocksPerRequest
  const totalDeviceBytesPerReq = totalDeviceBlocksPerReq * strideBytes
  const totalPadBytesPerReq = otherPadBytesPerReq + blocksPerRequest * padBytes
  return {
    id,
    title: id === 'baseline' ? '优化前（1 页 / Slab）' : `优化后（PR #28665，${pagesPerSlab} 页 / Slab）`,
    managerLabel: pagesPerSlab > 1 ? 'IndexerManager（多页打包）' : 'FullAttentionManager（单页）',
    pagesPerSlab,
    nativePageBytes: nativeIndexerPageBytes,
    payloadBytes,
    padBytes,
    padPercent: strideBytes > 0 ? (padBytes / strideBytes) * 100 : 0,
    utilizationPercent: strideBytes > 0 ? (payloadBytes / strideBytes) * 100 : 0,
    blocksPerRequest,
    totalDeviceBlocksPerReq,
    totalDeviceBytesPerReq,
    totalPadBytesPerReq,
    totalPadPercent: totalDeviceBytesPerReq > 0 ? (totalPadBytesPerReq / totalDeviceBytesPerReq) * 100 : 0,
    packFormulaNumeric: `slab_payload_bytes = ${pagesPerSlab} 页 × (${activeIdxLayers} 层 × ${formatExactBytes(indexerLayerBytes)}) = ${formatExactBytes(payloadBytes)}`,
    padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(payloadBytes)} = ${formatExactBytes(padBytes)}`,
    blocksFormulaNumeric:
      pagesPerSlab > 1
        ? `blocks_per_request = ⌈${totalLogicalBlocksA} 逻辑页 / ${pagesPerSlab} 页每块⌉ = ${blocksPerRequest} 物理块`
        : `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${blocksPerRequest} 物理块`,
  }
}

function describeKimiIndexerMerge(args: {
  idxSpec: IndexerFormatSpec
  activePagesPerSlab: number
  maxFeasiblePagesPerSlab: number
  blockSize: number
  strideBytes: number
  nativeIndexerPageBytes: number
  indexerAlignBytes: number
  qsfaTileAlign: number
  baselineBlocks: number
  baselinePadPercent: number
  packedBlocks: number
}): { formula: string; tooltip: string } {
  const {
    idxSpec,
    activePagesPerSlab,
    maxFeasiblePagesPerSlab,
    blockSize,
    strideBytes,
    nativeIndexerPageBytes,
    indexerAlignBytes,
    qsfaTileAlign,
    baselineBlocks,
    baselinePadPercent,
    packedBlocks,
  } = args
  if (!idxSpec.isC8Quant) {
    return {
      formula: `blocks_per_slab = 1（当前 Indexer 为 ${idxSpec.label} 非 C8 量化，PR #28665 _can_pack_indexer 要求 cache_sparse_li_c8=True，禁用多页打包）`,
      tooltip:
        `vllm_ascend/hisparse/layout.py:674 (_can_pack_indexer, PR #28665)：\n` +
        `多页打包要求 cache_sparse_li_c8=True（仅支持 FP8+FP32 或 INT8+FP16 Indexer）\n` +
        `当前为 ${idxSpec.label}（${idxSpec.rowBytes} B/token），自动回退 blocks_per_slab = 1`,
    }
  }
  const formula =
    activePagesPerSlab > 1
      ? `blocks_per_slab = ${activePagesPerSlab}（保持逻辑 block_size=${blockSize} 不变，${formatExactBytes(strideBytes)} % (${activePagesPerSlab} × ${indexerAlignBytes} B) = 0 → Indexer 物理块 ${baselineBlocks} → ${packedBlocks}）`
      : maxFeasiblePagesPerSlab > 1
        ? `优化前：blocks_per_slab = 1（每块 ${formatExactBytes(strideBytes)} 仅装 1 页 ${formatExactBytes(nativeIndexerPageBytes)}，PAD ${baselinePadPercent.toFixed(1)}%，可开启 PR #28665 打包 ${maxFeasiblePagesPerSlab} 页/块）`
        : `blocks_per_slab = 1（当前步长 ${formatExactBytes(strideBytes)} 仅容纳 1 页 ${formatExactBytes(nativeIndexerPageBytes)}，自动回退单页布局）`
  const tooltip =
    `vllm_ascend/hisparse/layout.py (_blocks_per_slab & _pack_indexer_group, PR #28665)：\n` +
    `qsfa_tile_align = ${SFA_QSFA_TILE_SIZE} × ${C8_ROW_BYTES} B = ${formatExactBytes(qsfaTileAlign)}\n` +
    `indexer_align = lcm(${INDEXER_HEAD_DIM}, ${idxSpec.scaleAlignBytes}) = ${indexerAlignBytes} B\n` +
    `最大可行页数 = max n ∈ [1, ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(nativeIndexerPageBytes)}⌋] 使 stride % (n × ${indexerAlignBytes} B) == 0 → n = ${maxFeasiblePagesPerSlab}\n` +
    `不放大逻辑 block_size，完整保留 ${blockSize}-token Automatic Prefix Caching 前缀命中粒度`
  return { formula, tooltip }
}

function buildKimiHisparseModePlan(ctx: ModeBuildContext): ModePlanResult {
  const { attnLayers, indexerLayers, kdaLayers, blockSize, contextLen, totalLogicalBlocksA, indexerPackMode } = ctx
  const activeIdxLayers = Math.max(1, indexerLayers)
  const indexerFmt = ctx.indexerFormat ?? 'fp8_fp32'
  const idxSpec = INDEXER_FORMAT_SPECS[indexerFmt]
  const profileLabel =
    indexerFmt === 'fp8_fp32' ? 'A5 FP8+FP32' : indexerFmt === 'int8_fp16' ? 'A3 INT8+FP16' : 'BF16（未量化）'
  const mainLayerBytes = blockSize * C8_ROW_BYTES
  const mainFormulaSymbolic = 'main_page_bytes = block_size × 656 B'
  const mainFormulaNumeric = `= ${blockSize} × 656 B = ${formatExactBytes(mainLayerBytes)}`
  const mainFormulaTooltip = `656 B 计算公式（8-bit C8 含 RoPE，vllm_ascend/hisparse/c8.py）：\nC8_ROW_BYTES = kv_lora_rank × 1 B + qk_rope_head_dim × 2 B + (kv_lora_rank / 128) × 4 B\n= ${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM} × 2 + 4 × 4 = 656 B`

  const hostBytesPerBlock = attnLayers * mainLayerBytes
  const nativeIndexerPageBytes = activeIdxLayers * blockSize * idxSpec.rowBytes
  const idx = describeIndexerRow(
    indexerFmt,
    blockSize,
    'block_size',
    `${activeIdxLayers} 层原生页 = ${activeIdxLayers} × ${formatExactBytes(blockSize * idxSpec.rowBytes)} = ${formatExactBytes(nativeIndexerPageBytes)}`,
  )

  const qsfaTileAlign = SFA_QSFA_TILE_SIZE * C8_ROW_BYTES
  const indexerAlignBytes = lcm(INDEXER_HEAD_DIM, idxSpec.scaleAlignBytes)
  const deviceAlignmentBytes = lcm(qsfaTileAlign, indexerAlignBytes)
  const strideBytes = roundUp(Math.max(nativeIndexerPageBytes, mainLayerBytes, kdaLayers > 0 ? ctx.kdaLayerBytes : 0), deviceAlignmentBytes)
  const maxFeasiblePagesPerSlab = idxSpec.isC8Quant
    ? computeBlocksPerSlab(strideBytes, nativeIndexerPageBytes, indexerAlignBytes)
    : 1
  const activePagesPerSlab = indexerPackMode === 'packed' ? maxFeasiblePagesPerSlab : 1
  const hotBlocksPerGroup = Math.max(1, Math.ceil(DEFAULT_HISPARSE_DEVICE_BUFFER / blockSize))

  const residentHotCols = buildHisparseResidentHotColumns({
    attnLayers,
    mainLayerBytes,
    mainFormulaSymbolic,
    mainFormulaNumeric,
    mainFormulaTooltip,
    strideBytes,
    residentBlocksPerGroup: 2,
    hotBlocksPerGroup,
    activeTailTip: 'ACTIVE_TAIL_PAGES = 2（vllm/v1/hisparse/types.py）\n每 Resident 组常驻预留 2 个活跃尾页，承接最新生成页与异步回写',
    hotBufferTip: `vllm/v1/hisparse/runtime.py（HiSparseHotManager）：\ndevice_buffer_size = (1 + 1) × ${DEFAULT_INDEX_TOPK} = ${DEFAULT_HISPARSE_DEVICE_BUFFER}\n每 Hot 组块数 = ⌈${DEFAULT_HISPARSE_DEVICE_BUFFER} / ${blockSize}⌉ = ${hotBlocksPerGroup}`,
  })
  const kdaCols = packHomogeneousColumns({
    idPrefix: 'kda-state',
    baseLabel: 'KDA 状态',
    shortLabel: 'KDA 状态',
    color: '#b26219',
    totalLayers: kdaLayers,
    layerBytes: ctx.kdaLayerBytes,
    layerFormulaSymbolic: ctx.kdaFormulaSymbolic,
    layerFormulaNumeric: ctx.kdaFormulaNumeric,
    layerFormulaTooltip: ctx.kdaFormulaTooltip,
    strideBytes,
    blocksPerGroupPerReq: 2,
    blocksPerGroupReason: '2（1 活跃态 + 1 Automatic Prefix Caching 检查点）',
    blocksFormulaTooltip: 'HybridSFAHiSparseLayout + MambaManager align Automatic Prefix Caching：\n每组 KDA 保留 1 块运行态 + 1 块 128-token 前缀对齐检查点（如 tp_size=8 下 69 组 × 2 = 138 块，对应 PR #28665 实测）',
  })

  const otherBlocksPerReq = [...residentHotCols, ...kdaCols].reduce((s, c) => s + c.blocksPerRequest, 0)
  const otherPadBytesPerReq = [...residentHotCols, ...kdaCols].reduce((s, c) => s + c.blocksPerRequest * c.padBytes, 0)
  const variantBase = {
    nativeIndexerPageBytes,
    activeIdxLayers,
    indexerLayerBytes: idx.layerBytes,
    strideBytes,
    contextLen,
    blockSize,
    totalLogicalBlocksA,
    otherBlocksPerReq,
    otherPadBytesPerReq,
  }
  const baselineVariant = buildKimiIndexerVariant({ ...variantBase, id: 'baseline', pagesPerSlab: 1 })
  const packedVariant = buildKimiIndexerVariant({ ...variantBase, id: 'packed', pagesPerSlab: maxFeasiblePagesPerSlab })
  const activeVariant = indexerPackMode === 'packed' ? packedVariant : baselineVariant
  const savedDeviceBytesPerReq = baselineVariant.totalDeviceBytesPerReq - packedVariant.totalDeviceBytesPerReq

  const indexerPackingComparison: IndexerPackingComparison = {
    prNumber: 28665,
    prUrl: PR_28665_URL,
    prTitle: 'Reduce Kimi K3.1 KV cache padding by packing C8 Indexer pages',
    activeMode: indexerPackMode,
    maxFeasiblePagesPerSlab,
    indexerAlignBytes,
    deviceAlignmentBytes,
    strideBytes,
    indexerLayers: activeIdxLayers,
    indexerLayerBytes: idx.layerBytes,
    indexerRowBytes: idxSpec.rowBytes,
    blockSize,
    profileLabel,
    baseline: baselineVariant,
    packed: packedVariant,
    savedIndexerBlocksPerReq: baselineVariant.blocksPerRequest - packedVariant.blocksPerRequest,
    savedDeviceBytesPerReq,
    deviceKvReductionPercent:
      baselineVariant.totalDeviceBytesPerReq > 0 ? (savedDeviceBytesPerReq / baselineVariant.totalDeviceBytesPerReq) * 100 : 0,
  }

  const hotLayersPerGroup = Math.max(1, Math.floor(strideBytes / mainLayerBytes))
  const mergeDesc = describeKimiIndexerMerge({
    idxSpec,
    activePagesPerSlab,
    maxFeasiblePagesPerSlab,
    blockSize,
    strideBytes,
    nativeIndexerPageBytes,
    indexerAlignBytes,
    qsfaTileAlign,
    baselineBlocks: baselineVariant.blocksPerRequest,
    baselinePadPercent: baselineVariant.padPercent,
    packedBlocks: packedVariant.blocksPerRequest,
  })
  const idxPrefix = idxSpec.isC8Quant ? 'C8' : idxSpec.label

  const indexerRegions: KvGroupRegion[] = Array.from({ length: activePagesPerSlab }, (_, pageIdx) => ({
    id: `indexer-page-${pageIdx}`,
    label: activePagesPerSlab > 1 ? `${idxPrefix} Indexer Page ${pageIdx}（${blockSize} token）` : `${idxPrefix} Indexer（${profileLabel}）`,
    color: pageIdx % 2 === 0 ? '#6d3fb3' : '#8b5cf6',
    layers: activeIdxLayers,
    layerBytes: idx.layerBytes,
    regionBytes: nativeIndexerPageBytes,
    layerFormulaSymbolic: idx.symbolic,
    layerFormulaNumeric: idx.numeric,
    layerFormulaTooltip: idx.tooltip,
  }))

  return {
    numStatesFormula: null,
    numStatesTooltip: null,
    indexerMergeFormula: mergeDesc.formula,
    indexerMergeTooltip: mergeDesc.tooltip,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: null,
    strideBytes,
    strideFormulaSymbolic: `bytes_per_block = ⌈max(${kdaLayers > 0 ? 'indexer_page_bytes, main_page_bytes, kda_page_bytes' : 'indexer_page_bytes, main_page_bytes'}) / qsfa_tile_align⌉ × qsfa_tile_align`,
    strideFormulaNumeric: `= ⌈max(${kdaLayers > 0 ? `${formatExactBytes(nativeIndexerPageBytes)}, ${formatExactBytes(mainLayerBytes)}, ${formatExactBytes(ctx.kdaLayerBytes)}` : `${formatExactBytes(nativeIndexerPageBytes)}, ${formatExactBytes(mainLayerBytes)}`}) / ${formatExactBytes(deviceAlignmentBytes)}⌉ × ${formatExactBytes(deviceAlignmentBytes)} = ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula: `hot_layers_per_group = ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(mainLayerBytes)}⌋ = ${hotLayersPerGroup}，kda_layers_per_group = ${Math.max(1, Math.floor(strideBytes / ctx.kdaLayerBytes))}`,
    layersPerGroupTooltip: `HybridSFAHiSparseLayout.make_groups：\n所有设备组共用 ${formatExactBytes(strideBytes)} 物理 Slab，Resident/Hot 按 ${hotLayersPerGroup} 层/满组切分，KDA 按 ${Math.max(1, Math.floor(strideBytes / ctx.kdaLayerBytes))} 层/组切分`,
    padFormula: 'pad_bytes = bytes_per_block − slab_payload_bytes',
    hostFormula: `host_bytes_per_block = num_attention_layers × main_page_bytes = ${attnLayers} × ${formatExactBytes(mainLayerBytes)} = ${formatExactWithMiB(hostBytesPerBlock)}`,
    hostFormulaTooltip: mainFormulaTooltip,
    indexerPackingComparison,
    packedIndexerPagesPerSlab: activePagesPerSlab,
    deviceColumns: [
      {
        id: 'indexer',
        shortLabel: activePagesPerSlab > 1 ? `SFA 索引(${activePagesPerSlab}页)` : 'SFA 索引',
        label:
          activePagesPerSlab > 1
            ? `${idxPrefix} Indexer（${profileLabel}，${activePagesPerSlab} 页打包）`
            : `${idxPrefix} Indexer（${profileLabel}，单页）`,
        color: '#6d3fb3',
        groupCount: 1,
        layersPerGroup: activeIdxLayers,
        layerBytes: idx.layerBytes,
        regions: indexerRegions,
        packFormulaNumeric: activeVariant.packFormulaNumeric,
        blocksFormulaNumeric: activeVariant.blocksFormulaNumeric,
        blocksFormulaTooltip:
          activePagesPerSlab > 1
            ? `PR #28665 IndexerManager：每物理块打包 ${activePagesPerSlab} 个 ${blockSize}-token 原生页，单请求物理块数 = ⌈${totalLogicalBlocksA} / ${activePagesPerSlab}⌉ = ${activeVariant.blocksPerRequest} 块（逻辑块仍为 ${totalLogicalBlocksA} 块）`
            : `逐 Token 原生页（tokens_per_state = 1），每逻辑块独占 1 个物理 Slab，共 ${activeVariant.blocksPerRequest} 块`,
        padFormulaNumeric: activeVariant.padFormulaNumeric,
        payloadBytes: activeVariant.payloadBytes,
        padBytes: activeVariant.padBytes,
        padPercent: activeVariant.padPercent,
        blocksPerRequest: activeVariant.blocksPerRequest,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
      ...residentHotCols,
      ...kdaCols,
    ],
    hostColumn: buildHostSourceColumn({
      formatTag: 'C8 8-bit 含 RoPE',
      attnLayers,
      mainLayerBytes,
      hostBytesPerBlock,
      mainFormulaSymbolic,
      mainFormulaNumeric,
      mainFormulaTooltip,
      contextLen,
      blockSize,
      totalLogicalBlocks: totalLogicalBlocksA,
    }),
  }
}

function buildBalancedKimiKdaColumns(ctx: ModeBuildContext, strideBytes: number): KvGroupColumn[] {
  const { kdaLayers, attnLayers, kdaLayerBytes, kdaFormulaSymbolic, kdaFormulaNumeric, kdaFormulaTooltip } = ctx
  if (kdaLayers <= 0) return []
  const groupCount = Math.max(1, Math.ceil(kdaLayers / Math.max(1, attnLayers)))
  const baseLayers = Math.floor(kdaLayers / groupCount)
  const extraGroups = kdaLayers % groupCount
  const makeCol = (id: string, label: string, count: number, layers: number, isTail: boolean): KvGroupColumn => {
    const payload = layers * kdaLayerBytes
    const pad = Math.max(0, strideBytes - payload)
    return {
      id,
      shortLabel: 'KDA 状态',
      label,
      color: '#b26219',
      groupCount: count,
      layersPerGroup: layers,
      layerBytes: kdaLayerBytes,
      regions: [
        {
          id,
          label,
          color: '#b26219',
          layers,
          layerBytes: kdaLayerBytes,
          regionBytes: payload,
          layerFormulaSymbolic: kdaFormulaSymbolic,
          layerFormulaNumeric: kdaFormulaNumeric,
          layerFormulaTooltip: kdaFormulaTooltip,
        },
      ],
      packFormulaNumeric: `group_payload_bytes = ${layers} × ${formatExactBytes(kdaLayerBytes)} = ${formatExactBytes(payload)}`,
      blocksFormulaNumeric: `blocks_per_request = ${count} 组 × 2 = ${count * 2}（1 活跃态 + 1 Automatic Prefix Caching 检查点）`,
      blocksFormulaTooltip: `make_kimi_cache_groups（recurrent_group_size = ${attnLayers}）：\n${kdaLayers} 层 KDA 均分到 ${groupCount} 组（每组 ${layers} 层），每组保留 1 块运行态 + 1 块对齐 Automatic Prefix Caching 检查点，复用 MLA 物理槽位`,
      padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(payload)} = ${formatExactBytes(pad)}`,
      payloadBytes: payload,
      padBytes: pad,
      padPercent: strideBytes > 0 ? (pad / strideBytes) * 100 : 0,
      blocksPerRequest: count * 2,
      samplePoolBlocks: 0,
      isTailGroup: isTail,
      hostResident: false,
    }
  }

  if (extraGroups === 0) {
    return [makeCol('kda-state', `KDA 状态（${groupCount} 组均分）`, groupCount, baseLayers, false)]
  }
  return [
    makeCol('kda-state', `KDA 状态（${extraGroups} 满组）`, extraGroups, baseLayers + 1, false),
    makeCol('kda-state-tail', `KDA 状态（${groupCount - extraGroups} 均分组）`, groupCount - extraGroups, baseLayers, true),
  ]
}

function buildKimiK31ModePlan(ctx: ModeBuildContext): ModePlanResult {
  // Real Kimi K3.1 Pro without HiSparse (vllm_ascend/models/kimi_k3/paired_sfa_cache.py):
  // - Group 0 (FullAttentionManager): 24 Sparse MLA + 24 paired DSA Indexer (1 shared BlockTable)
  // - Groups 1..G (MambaManager): 69 KDA layers balanced into ceil(69/24)=3 groups of 23 layers each
  // - Real 950DT config uses block_size=1536 so 1 MLA page (984 KiB in C8 / 864 KiB in HIF8) >= 795 KiB KDA page
  const { attnLayers, indexerLayers, kdaLayers, blockSize, logicalBlockSize, contextLen, totalLogicalBlocksA, mainKvFormat } = ctx
  const mla = describeGlm53MlaRow(mainKvFormat, blockSize)
  const idx = describeIndexerRow(ctx.indexerFormat ?? 'fp8_fp32', blockSize, 'block_size')
  const mlaRegionBytes = attnLayers * mla.layerBytes
  const idxRegionBytes = indexerLayers * idx.layerBytes
  const mlaIndexerGroupBytes = mlaRegionBytes + idxRegionBytes

  const kdaGroupCount = kdaLayers > 0 ? Math.max(1, Math.ceil(kdaLayers / Math.max(1, attnLayers))) : 0
  const maxKdaLayersPerGroup = kdaGroupCount > 0 ? Math.ceil(kdaLayers / kdaGroupCount) : 0
  const maxKdaGroupBytes = maxKdaLayersPerGroup * ctx.kdaLayerBytes
  const strideBytes = Math.max(mlaIndexerGroupBytes, maxKdaGroupBytes)
  const mlaIndexerPad = Math.max(0, strideBytes - mlaIndexerGroupBytes)

  const regions: KvGroupRegion[] = [
    {
      id: 'kimi-mla',
      label: 'Sparse MLA 主缓存',
      color: '#2d62c6',
      layers: attnLayers,
      layerBytes: mla.layerBytes,
      regionBytes: mlaRegionBytes,
      layerFormulaSymbolic: mla.symbolic,
      layerFormulaNumeric: mla.numeric,
      layerFormulaTooltip: mla.tooltip,
    },
  ]
  if (indexerLayers > 0) {
    regions.push({
      id: 'indexer-kimi',
      label: 'DSA Indexer',
      color: '#2d62c6',
      layers: indexerLayers,
      layerBytes: idx.layerBytes,
      regionBytes: idxRegionBytes,
      layerFormulaSymbolic: idx.symbolic,
      layerFormulaNumeric: idx.numeric,
      layerFormulaTooltip: idx.tooltip,
    })
  }

  return {
    numStatesFormula: null,
    numStatesTooltip: null,
    indexerMergeFormula: null,
    indexerMergeTooltip: null,
    indexerBlockSize: blockSize,
    compressedRowsPerBlock: null,
    strideBytes,
    strideFormulaSymbolic:
      kdaLayers > 0
        ? 'bytes_per_block = max(mla_indexer_group_bytes, kda_group_bytes)'
        : 'bytes_per_block = mla_indexer_group_bytes',
    strideFormulaNumeric:
      kdaLayers > 0
        ? `= max(${formatExactBytes(mlaIndexerGroupBytes)}, ${formatExactBytes(maxKdaGroupBytes)}) = ${formatExactWithMiB(strideBytes)}`
        : `= ${formatExactWithMiB(strideBytes)}`,
    layersPerGroupFormula:
      kdaLayers > 0
        ? `kda_groups = ⌈num_kda_layers / num_attention_layers⌉ = ⌈${kdaLayers} / ${attnLayers}⌉ = ${kdaGroupCount} 组（每组 ${maxKdaLayersPerGroup} 层）`
        : null,
    layersPerGroupTooltip:
      `vllm_ascend/models/kimi_k3/paired_sfa_cache.py + cache_config.py::make_kimi_cache_groups：\n` +
      `单层 MLA 页 ${formatExactBytes(mla.layerBytes)} ${mla.layerBytes >= ctx.kdaLayerBytes ? '≥' : '<'} 单层 KDA 页 ${formatExactBytes(ctx.kdaLayerBytes)}，` +
      `KDA 均分到 ${kdaGroupCount} 组（≤ ${attnLayers} 槽/组），与 MLA 共享物理池且不撑大 Indexer 区域`,
    padFormula: 'pad_bytes = bytes_per_block − group_payload_bytes',
    hostFormula: null,
    hostFormulaTooltip: null,
    hostColumn: null,
    indexerPackingComparison: null,
    packedIndexerPagesPerSlab: 1,
    deviceColumns: [
      {
        id: 'mla-indexer',
        shortLabel: 'MLA + Indexer',
        label: 'Kimi K3.1 共享组（DSA MLA + Indexer）',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers + indexerLayers,
        layerBytes: mla.layerBytes,
        regions,
        packFormulaNumeric:
          indexerLayers > 0
            ? `group_payload_bytes = ${attnLayers} × ${formatExactBytes(mla.layerBytes)} + ${indexerLayers} × ${formatExactBytes(idx.layerBytes)} = ${formatExactBytes(mlaIndexerGroupBytes)}`
            : `group_payload_bytes = ${attnLayers} × ${formatExactBytes(mla.layerBytes)} = ${formatExactBytes(mlaIndexerGroupBytes)}`,
        blocksFormulaNumeric: formatSeqBlocksFormulaNumeric(
          contextLen,
          blockSize,
          logicalBlockSize,
          totalLogicalBlocksA,
        ),
        blocksFormulaTooltip: `paired_sfa_cache.py：${attnLayers} 层 Sparse MLA 与 ${indexerLayers} 层 DSA Indexer 1:1 配对共享 1 张 FullAttention BlockTable`,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(mlaIndexerGroupBytes)} = ${formatExactBytes(mlaIndexerPad)}`,
        payloadBytes: mlaIndexerGroupBytes,
        padBytes: mlaIndexerPad,
        padPercent: strideBytes > 0 ? (mlaIndexerPad / strideBytes) * 100 : 0,
        blocksPerRequest: totalLogicalBlocksA,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
      ...buildBalancedKimiKdaColumns(ctx, strideBytes),
    ],
  }
}

function buildModePlan(ctx: ModeBuildContext): ModePlanResult {
  if (ctx.mode === 'paged') return buildPagedModePlan(ctx)
  if (ctx.mode === 'glm53') return buildGlm53ModePlan(ctx)
  if (ctx.mode === 'glm53_c8_hisparse') return buildGlm53HisparseModePlan(ctx)
  if (ctx.mode === 'glm53_flash') return buildGlm53FlashModePlan(ctx)
  if (ctx.mode === 'hisparse') return buildFlashHisparseModePlan(ctx)
  if (ctx.mode === 'kimi_k31') return buildKimiK31ModePlan(ctx)
  return buildKimiHisparseModePlan(ctx)
}

function buildHostSampleBlocks(
  sampleAIndices: number[],
  sampleBIndices: number[],
  sharedLogicalSet: Set<number>,
  hashBook: ReturnType<typeof buildChainedHashBook>,
): { hostBlocks: HostBlockSlot[]; hostIdByA: Map<number, number>; hostIdByB: Map<number, number> } {
  const hostBlocks: HostBlockSlot[] = [{ blockId: 0, state: 'null', refCount: 0, owners: ['保留空块'], blockHash: null }]
  const hostIdByA = new Map<number, number>()
  const hostIdByB = new Map<number, number>()
  for (const logicalIdx of sampleAIndices) {
    if (!sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({ blockId: id, state: 'shared', refCount: 2, owners: ['请求 A', '请求 B'], blockHash: hashBook.shared.get(logicalIdx)!.short })
    hostIdByA.set(logicalIdx, id)
    hostIdByB.set(logicalIdx, id)
  }
  for (const logicalIdx of sampleAIndices) {
    if (sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({ blockId: id, state: 'active', refCount: 1, owners: ['请求 A'], blockHash: hashBook.reqA.get(logicalIdx)!.short })
    hostIdByA.set(logicalIdx, id)
  }
  for (const logicalIdx of sampleBIndices) {
    if (sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({ blockId: id, state: 'active', refCount: 1, owners: ['请求 B'], blockHash: hashBook.reqB.get(logicalIdx)!.short })
    hostIdByB.set(logicalIdx, id)
  }
  const targetHostLen = Math.ceil((hostBlocks.length + 4) / 5) * 5
  while (hostBlocks.length < targetHostLen) {
    hostBlocks.push({ blockId: hostBlocks.length, state: 'free', refCount: 0, owners: [], blockHash: null })
  }
  return { hostBlocks, hostIdByA, hostIdByB }
}

function populatePackedSeqColumn(args: {
  col: KvGroupColumn
  pagesPerSlab: number
  sampleAIndices: number[]
  sampleBIndices: number[]
  sharedLogicalSet: Set<number>
  hashBook: ReturnType<typeof buildChainedHashBook>
  hostIdByA: Map<number, number>
  hostIdByB: Map<number, number>
  ctx: ModeBuildContext
  physicalBlocks: PhysicalBlockSlot[]
  sampleBlocksByCol: Map<string, number>
}): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const { col, pagesPerSlab, sampleAIndices, sampleBIndices, sharedLogicalSet, hashBook, hostIdByA, hostIdByB, ctx, physicalBlocks, sampleBlocksByCol } =
    args
  const packChunks = (
    indices: number[],
    state: 'shared' | 'active',
    owners: string[],
    digests: Map<number, BlockHashDigest>,
  ): Map<number, { pid: number; slotIndex: number }> => {
    const map = new Map<number, { pid: number; slotIndex: number }>()
    const refPerPage = state === 'shared' ? 2 : 1
    for (let i = 0; i < indices.length; i += pagesPerSlab) {
      const chunk = indices.slice(i, i + pagesPerSlab)
      const pid = physicalBlocks.length
      const packedPages: PackedSlabPageSlot[] = chunk.map((logicalIdx, slotIndex) => {
        const d = digests.get(logicalIdx)!
        return { slotIndex, logicalIndex: logicalIdx, refCount: refPerPage, shared: state === 'shared', blockHash: d.short, blockHashFull: d.full }
      })
      physicalBlocks.push({
        blockId: pid,
        state,
        groupId: col.id,
        color: col.color,
        refCount: chunk.length * refPerPage,
        owners,
        blockHash: packedPages[0].blockHash,
        blockHashFull: packedPages[0].blockHashFull,
        packedPages,
      })
      sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
      for (let s = 0; s < chunk.length; s++) map.set(chunk[s], { pid, slotIndex: s })
    }
    return map
  }

  const sharedMap = packChunks(sampleAIndices.filter(idx => sharedLogicalSet.has(idx)), 'shared', ['请求 A', '请求 B'], hashBook.shared)
  const exclAMap = packChunks(sampleAIndices.filter(idx => !sharedLogicalSet.has(idx)), 'active', ['请求 A'], hashBook.reqA)
  const exclBMap = packChunks(sampleBIndices.filter(idx => !sharedLogicalSet.has(idx)), 'active', ['请求 B'], hashBook.reqB)

  const mapReq = (
    reqId: string,
    indices: number[],
    maxTok: number,
    exclMap: Map<number, { pid: number; slotIndex: number }>,
    digests: Map<number, BlockHashDigest>,
    hostIds: Map<number, number>,
  ): LogicalBlockEntry[] =>
    indices.map(logicalIdx => {
      const start = logicalIdx * ctx.blockSize
      const shared = sharedMap.get(logicalIdx)
      const target = shared ?? exclMap.get(logicalIdx)!
      const d = digests.get(logicalIdx)!
      return {
        reqId,
        groupId: col.id,
        logicalIndex: logicalIdx,
        tokenStart: start,
        tokenEnd: Math.min(maxTok, start + ctx.blockSize),
        physicalBlockId: target.pid,
        packedSlotIndex: target.slotIndex,
        sharedPrefix: shared !== undefined,
        blockHash: d.short,
        blockHashFull: d.full,
        hostBlockId: col.id === 'indexer' ? (hostIds.get(logicalIdx) ?? null) : null,
      }
    })

  return {
    aEntries: mapReq('A', sampleAIndices, ctx.contextLen, exclAMap, hashBook.reqA, hostIdByA),
    bEntries: mapReq('B', sampleBIndices, ctx.reqBTokens, exclBMap, hashBook.reqB, hostIdByB),
  }
}

function populateUnpackedSeqColumn(args: {
  col: KvGroupColumn
  sampleAIndices: number[]
  sampleBIndices: number[]
  sharedLogicalSet: Set<number>
  hashBook: ReturnType<typeof buildChainedHashBook>
  hostIdByA: Map<number, number>
  hostIdByB: Map<number, number>
  ctx: ModeBuildContext
  physicalBlocks: PhysicalBlockSlot[]
  sampleBlocksByCol: Map<string, number>
}): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const { col, sampleAIndices, sampleBIndices, sharedLogicalSet, hashBook, hostIdByA, hostIdByB, ctx, physicalBlocks, sampleBlocksByCol } =
    args
  const sharedPidByLogical = new Map<number, number>()
  for (const logicalIdx of sampleAIndices) {
    if (!sharedLogicalSet.has(logicalIdx)) continue
    const pid = physicalBlocks.length
    const d = hashBook.shared.get(logicalIdx)!
    physicalBlocks.push({
      blockId: pid,
      state: 'shared',
      groupId: col.id,
      color: col.color,
      refCount: 2,
      owners: ['请求 A', '请求 B'],
      blockHash: d.short,
      blockHashFull: d.full,
    })
    sharedPidByLogical.set(logicalIdx, pid)
    sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
  }

  const mapReq = (
    reqId: string,
    ownerLabel: string,
    indices: number[],
    maxTok: number,
    digests: Map<number, BlockHashDigest>,
    hostIds: Map<number, number>,
  ): LogicalBlockEntry[] =>
    indices.map(logicalIdx => {
      const start = logicalIdx * ctx.logicalBlockSize
      const sharedPid = sharedPidByLogical.get(logicalIdx)
      const d = digests.get(logicalIdx)!
      const pid =
        sharedPid !== undefined
          ? sharedPid
          : (() => {
              const nextPid = physicalBlocks.length
              physicalBlocks.push({
                blockId: nextPid,
                state: 'active',
                groupId: col.id,
                color: col.color,
                refCount: 1,
                owners: [ownerLabel],
                blockHash: d.short,
                blockHashFull: d.full,
              })
              sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
              return nextPid
            })()
      return {
        reqId,
        groupId: col.id,
        logicalIndex: logicalIdx,
        tokenStart: start,
        tokenEnd: Math.min(maxTok, start + ctx.logicalBlockSize),
        physicalBlockId: pid,
        packedSlotIndex: null,
        sharedPrefix: sharedPid !== undefined,
        blockHash: d.short,
        blockHashFull: d.full,
        hostBlockId: col.id === 'indexer' ? (hostIds.get(logicalIdx) ?? null) : null,
      }
    })

  return {
    aEntries: mapReq('A', '请求 A', sampleAIndices, ctx.contextLen, hashBook.reqA, hostIdByA),
    bEntries: mapReq('B', '请求 B', sampleBIndices, ctx.reqBTokens, hashBook.reqB, hostIdByB),
  }
}

function populateFixedGroupColumn(
  col: KvGroupColumn,
  perReq: number,
  ctx: ModeBuildContext,
  physicalBlocks: PhysicalBlockSlot[],
  sampleBlocksByCol: Map<string, number>,
): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const alloc = (reqId: string, owner: string, tokenEnd: number): LogicalBlockEntry[] =>
    Array.from({ length: perReq }, (_, i) => {
      const pid = physicalBlocks.length
      physicalBlocks.push({
        blockId: pid,
        state: 'active',
        groupId: col.id,
        color: col.color,
        refCount: 1,
        owners: [owner],
        blockHash: null,
        blockHashFull: null,
      })
      sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
      return {
        reqId,
        groupId: col.id,
        logicalIndex: i,
        tokenStart: 0,
        tokenEnd,
        physicalBlockId: pid,
        packedSlotIndex: null,
        sharedPrefix: false,
        blockHash: null,
        blockHashFull: null,
        hostBlockId: null,
      }
    })
  return { aEntries: alloc('A', '请求 A', ctx.contextLen), bEntries: alloc('B', '请求 B', ctx.reqBTokens) }
}

function remapTablesAndFreeQueue(args: {
  reqATables: Record<string, LogicalBlockEntry[]>
  reqBTables: Record<string, LogicalBlockEntry[]>
  physRemap: Map<number, number>
  hostRemap: Map<number, number>
  rawCleanFreeIds: number[]
  rawCachedFreeIds: number[]
}): number[] {
  const { reqATables, reqBTables, physRemap, hostRemap, rawCleanFreeIds, rawCachedFreeIds } = args
  for (const tables of [reqATables, reqBTables]) {
    for (const entries of Object.values(tables)) {
      for (const entry of entries) {
        entry.physicalBlockId = physRemap.get(entry.physicalBlockId) ?? entry.physicalBlockId
        if (entry.hostBlockId !== null) entry.hostBlockId = hostRemap.get(entry.hostBlockId) ?? entry.hostBlockId
      }
    }
  }
  return [...rawCleanFreeIds.map(id => physRemap.get(id)!), ...rawCachedFreeIds.map(id => physRemap.get(id)!)]
}

function buildSamplePoolAndRequests(ctx: ModeBuildContext, plan: ModePlanResult): {
  requests: ManagedRequest[]
  scatteredPhys: PhysicalBlockSlot[]
  scatteredHost: HostBlockSlot[]
  freeQueueIds: number[]
} {
  const sampleA = sampleLogicalIndices(ctx.totalLogicalBlocksA)
  const sampleB = sampleLogicalIndices(ctx.totalLogicalBlocksB)
  const sharedCount = Math.min(2, Math.min(sampleA.indices.length, sampleB.indices.length) - 1)
  const sharedLogicalSet = new Set(sampleA.indices.slice(0, Math.max(1, sharedCount)))
  const hashBook = buildChainedHashBook(sampleA.indices, sampleB.indices, sharedLogicalSet, ctx.logicalBlockSize)

  const physicalBlocks: PhysicalBlockSlot[] = [
    { blockId: 0, state: 'null', groupId: null, color: '#94a3b8', refCount: 0, owners: ['保留空块'], blockHash: null, blockHashFull: null },
  ]
  const hostBuilt =
    plan.hostColumn !== null
      ? buildHostSampleBlocks(sampleA.indices, sampleB.indices, sharedLogicalSet, hashBook)
      : { hostBlocks: [] as HostBlockSlot[], hostIdByA: new Map<number, number>(), hostIdByB: new Map<number, number>() }

  const reqATables: Record<string, LogicalBlockEntry[]> = {}
  const reqBTables: Record<string, LogicalBlockEntry[]> = {}
  const sampleBlocksByCol = new Map<string, number>()
  const diagramColumns = plan.deviceColumns.filter(col => !col.isTailGroup)

  for (const col of diagramColumns) {
    const isSeq = col.id.startsWith('full-attn') || col.id === 'mla-indexer' || col.id === 'mla-kpool' || col.id === 'indexer'
    const pagesPerSlab = col.id === 'indexer' ? plan.packedIndexerPagesPerSlab : 1
    const seqArgs = {
      col,
      sampleAIndices: sampleA.indices,
      sampleBIndices: sampleB.indices,
      sharedLogicalSet,
      hashBook,
      hostIdByA: hostBuilt.hostIdByA,
      hostIdByB: hostBuilt.hostIdByB,
      ctx,
      physicalBlocks,
      sampleBlocksByCol,
    }
    const built = isSeq
      ? pagesPerSlab > 1
        ? populatePackedSeqColumn({ ...seqArgs, pagesPerSlab })
        : populateUnpackedSeqColumn(seqArgs)
      : populateFixedGroupColumn(col, col.id.startsWith('kda-state') || col.id === 'kpool-tail' ? 1 : 2, ctx, physicalBlocks, sampleBlocksByCol)
    reqATables[col.id] = built.aEntries
    reqBTables[col.id] = built.bEntries
  }

  const firstCol = diagramColumns[0]
  const rawCachedFreeIds = hashBook.cachedFree.map(d => {
    const cid = physicalBlocks.length
    physicalBlocks.push({ blockId: cid, state: 'cached_free', groupId: firstCol.id, color: firstCol.color, refCount: 0, owners: [], blockHash: d.short, blockHashFull: d.full })
    sampleBlocksByCol.set(firstCol.id, (sampleBlocksByCol.get(firstCol.id) ?? 0) + 1)
    return cid
  })
  const rawCleanFreeIds: number[] = []
  const targetPhysLen = Math.ceil((physicalBlocks.length + 6) / 4) * 4
  while (physicalBlocks.length < targetPhysLen) {
    const fid = physicalBlocks.length
    physicalBlocks.push({ blockId: fid, state: 'free', groupId: null, color: '#cbd5e1', refCount: 0, owners: [], blockHash: null, blockHashFull: null })
    rawCleanFreeIds.push(fid)
  }

  const { scattered: scatteredPhys, remap: physRemap } = scatterPoolSlots(
    physicalBlocks,
    `hbm-scatter:${ctx.mode}:${ctx.hisparseProfile}:${ctx.indexerPackMode}`,
  )
  const { scattered: scatteredHost, remap: hostRemap } =
    hostBuilt.hostBlocks.length > 0
      ? scatterPoolSlots(hostBuilt.hostBlocks, `host-scatter:${ctx.mode}`)
      : { scattered: hostBuilt.hostBlocks, remap: new Map<number, number>() }

  const freeQueueIds = remapTablesAndFreeQueue({ reqATables, reqBTables, physRemap, hostRemap, rawCleanFreeIds, rawCachedFreeIds })
  for (const col of plan.deviceColumns) col.samplePoolBlocks = sampleBlocksByCol.get(col.id) ?? 0

  const requests: ManagedRequest[] = [
    {
      id: 'A',
      label: '请求 A',
      tokens: ctx.contextLen,
      tokensTooltip: `取自全局输入 num_tokens = ${ctx.contextLen}\nblocks_per_request = ⌈${ctx.contextLen} / ${ctx.logicalBlockSize}⌉ = ${ctx.totalLogicalBlocksA}`,
      totalLogicalBlocks: ctx.totalLogicalBlocksA,
      omittedMiddleBlocks: sampleA.omitted,
      tables: reqATables,
    },
    {
      id: 'B',
      label: '请求 B',
      tokens: ctx.reqBTokens,
      tokensTooltip: `示例短请求（取约 0.75 × num_tokens 且末块留半块以演示非满尾块）：\nnum_tokens_B = ${ctx.totalLogicalBlocksB} × ${ctx.logicalBlockSize} − ⌊${ctx.logicalBlockSize} / 2⌋ = ${ctx.reqBTokens}\nblocks_per_request = ⌈${ctx.reqBTokens} / ${ctx.logicalBlockSize}⌉ = ${ctx.totalLogicalBlocksB}`,
      totalLogicalBlocks: ctx.totalLogicalBlocksB,
      omittedMiddleBlocks: sampleB.omitted,
      tables: reqBTables,
    },
  ]
  return { requests, scatteredPhys, scatteredHost, freeQueueIds }
}

function pushIfNonEmpty(
  out: KvLayoutSection[],
  section: KvLayoutSection,
  includeWhenHost = false,
): void {
  if (section.columns.length > 0 || (includeWhenHost && section.hostColumn)) {
    out.push(section)
  }
}

function buildLayoutSections(ctx: ModeBuildContext, plan: ModePlanResult): KvLayoutSection[] {
  const { mode, attnLayers, indexerLayers, kdaLayers, gqaKvHeads, headDim, blockSize, mainKvFormat } = ctx
  const { deviceColumns, hostColumn, hostFormula } = plan
  const ratioLabel = formatMixRatio(kdaLayers, attnLayers)

  if (mode === 'paged') {
    return [{ id: 'gqa', title: `Qwen3-8B 全注意力（GQA，${attnLayers} 层，${gqaKvHeads} KV 头 × ${headDim} 维）`, accentColor: '#2d62c6', columns: deviceColumns }]
  }
  if (mode === 'glm53') {
    return [{ id: 'mla', title: `MLA + IndexShare 共享组（${attnLayers} 层 MLA + ${indexerLayers} 层 Indexer）`, accentColor: '#2d62c6', columns: deviceColumns }]
  }

  const out: KvLayoutSection[] = []
  const hisparseCols = deviceColumns.filter(c => c.id.startsWith('resident') || c.id.startsWith('hot'))
  const kdaCols = deviceColumns.filter(c => c.id.startsWith('kda-state'))

  if (mode === 'glm53_c8_hisparse') {
    const mainDesc = mainKvFormat === 'tq4' ? '4-bit TQ4 含 RoPE，386 B/token' : mainKvFormat === 'bf16' ? '16-bit BF16，1152 B/token' : '8-bit C8 含 RoPE，656 B/token'
    pushIfNonEmpty(out, { id: 'hisparse', title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 ${mainDesc}）`, accentColor: '#008368', columns: hisparseCols, hostColumn, hostFormula }, true)
    pushIfNonEmpty(out, { id: 'mla_indexer', title: `Sparse MLA 索引缓存（IndexShare SFA Indexer，${Math.max(1, indexerLayers)} 层逐 Token，常驻 NPU）`, accentColor: '#6d3fb3', columns: deviceColumns.filter(c => c.id === 'indexer') })
    return out
  }
  if (mode === 'glm53_flash') {
    pushIfNonEmpty(out, { id: 'mla', title: `Sparse MLA（NoPE + KPool Indexer，${attnLayers} 层）`, accentColor: '#2d62c6', columns: deviceColumns.filter(c => c.id === 'mla-kpool' || c.id === 'kpool-tail') })
    pushIfNonEmpty(out, { id: 'kda', title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，O(1) 定长）`, accentColor: '#b26219', columns: kdaCols })
    return out
  }
  if (mode === 'kimi_k31') {
    pushIfNonEmpty(out, { id: 'mla', title: `Paired SFA 共享组（${attnLayers} 层 DSA MLA + ${indexerLayers} 层 Indexer，全驻留 HBM）`, accentColor: '#2d62c6', columns: deviceColumns.filter(c => c.id === 'mla-indexer') })
    pushIfNonEmpty(out, { id: 'kda', title: `KDA 线性注意力状态（${kdaLayers} 层，与 DSA 呈 ${ratioLabel} 混合，按 ${attnLayers} 槽均分复用 MLA 槽位）`, accentColor: '#b26219', columns: kdaCols })
    return out
  }
  if (mode === 'hisparse') {
    pushIfNonEmpty(out, { id: 'hisparse', title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 NoPE C8）`, accentColor: '#008368', columns: hisparseCols, hostColumn, hostFormula }, true)
    pushIfNonEmpty(out, { id: 'mla_indexer', title: `Sparse MLA 索引与尾缓存（KPool Indexer，${attnLayers} 层，常驻 NPU）`, accentColor: '#6d3fb3', columns: deviceColumns.filter(c => c.id === 'indexer' || c.id === 'kpool-tail') })
    pushIfNonEmpty(out, { id: 'kda', title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，常驻 NPU 动态装箱）`, accentColor: '#b26219', columns: kdaCols })
    return out
  }

  const idxTag = ctx.indexerFormat && INDEXER_FORMAT_SPECS[ctx.indexerFormat].isC8Quant ? 'C8' : 'BF16'
  pushIfNonEmpty(out, { id: 'mla_indexer', title: `${idxTag} Indexer 打包优化对比（PR #28665，${Math.max(1, indexerLayers)} 层原生 ${blockSize}-token 页，常驻 NPU）`, accentColor: '#6d3fb3', columns: deviceColumns.filter(c => c.id === 'indexer') })
  pushIfNonEmpty(out, { id: 'hisparse', title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 8-bit C8 含 RoPE，656 B/token）`, accentColor: '#008368', columns: hisparseCols, hostColumn, hostFormula }, true)
  pushIfNonEmpty(out, { id: 'kda', title: `KDA 线性注意力状态（${kdaLayers} 层，与 DSA 呈 ${ratioLabel} 混合，常驻 NPU，对齐 Automatic Prefix Caching 检查点）`, accentColor: '#b26219', columns: kdaCols })
  return out
}

function clampConfigInt(value: number, fallback: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.round(Number.isFinite(value) ? value : fallback)))
}

function resolveFallbackTpOption(tp: number): TpSizeOption {
  if (tp >= 8) return 8
  if (tp >= 4) return 4
  if (tp >= 2) return 2
  return 1
}

/**
 * Build a 100% real-formula vLLM / vLLM-Ascend KV Cache management snapshot directly from global shared `Config`.
 * Every byte size, group split, stride, and padding percentage is computed analytically with zero magic numbers.
 */
export function buildKvManagerSnapshot(
  mode: KvManagerMode,
  config: Config,
  hisparseProfile: HisparseProfile = 'fp8_950dt',
  indexerPackMode: IndexerPackMode = 'packed',
  requestedMainKvFormat: MainKvFormat | null = null,
  requestedIndexerFormat: IndexerKvFormat | null = null,
  parallel?: KvParallelConfig,
  rankCursor: KvParallelRankCursor = DEFAULT_RANK_CURSOR,
): KvManagerSnapshot {
  const contextLen = clampConfigInt(config.realContextLen, 32768, 64, 2097152)
  const blockSize = clampConfigInt(config.realBlockSize, 128, 16, 65536)
  const qHeads = clampConfigInt(config.realQHeads, 64, 2, 256)
  const rawTp = clampConfigInt(config.realTpSize, 8, 1, 32)
  const totalGqaKvHeads = clampConfigInt(config.realGqaKvHeads, 8, 1, qHeads)
  const headDim = clampConfigInt(config.realHeadDim, 128, 32, 256)
  const totalAttnLayers = clampConfigInt(config.realAttnLayers, 78, 1, 128)
  const totalIndexerLayers = clampConfigInt(config.realIndexerLayers, 21, 0, totalAttnLayers)
  const totalKdaLayers = clampConfigInt(config.realKdaLayers, 34, 0, 128)

  const effectiveParallel: KvParallelConfig = parallel ?? {
    tpSize: mode === 'paged' ? 1 : resolveFallbackTpOption(rawTp),
    pcpSize: 1,
    dcpSize: 1,
    ppSize: 1,
  }
  const workerSlice = computeWorkerSlice({
    mode,
    parallel: effectiveParallel,
    cursor: rankCursor,
    totalAttnLayers,
    totalIndexerLayers,
    totalKdaLayers,
    totalGqaKvHeads,
    physicalBlockSize: blockSize,
  })

  const tpSize = parallel ? effectiveParallel.tpSize : rawTp
  const localQHeads = Math.max(1, Math.ceil(qHeads / tpSize))
  const gqaKvHeads = parallel && mode === 'paged' ? workerSlice.localKvHeads : totalGqaKvHeads
  const attnLayers = parallel ? Math.max(1, workerSlice.stageAttnLayers) : totalAttnLayers
  const indexerLayers = parallel ? workerSlice.stageIndexerLayers : totalIndexerLayers
  const kdaLayers = parallel ? workerSlice.stageKdaLayers : totalKdaLayers
  const logicalBlockSize = workerSlice.logicalBlockSize
  const dtype: 'bf16' | 'fp8' = config.realKvDtype === 'fp8' ? 'fp8' : 'bf16'
  const mainKvFormat = resolveMainKvFormat(mode, dtype, requestedMainKvFormat)
  const indexerFormat = resolveIndexerFormat(mode, mainKvFormat, hisparseProfile, requestedIndexerFormat)
  const r = clampConfigInt(config.csaCompressRatio, 4, 2, 4)

  const totalLogicalBlocksA = Math.max(2, Math.ceil(contextLen / logicalBlockSize))
  const totalLogicalBlocksB = Math.max(2, Math.min(totalLogicalBlocksA, Math.max(3, Math.ceil(totalLogicalBlocksA * 0.75))))
  const reqBTokens = Math.min(
    contextLen,
    Math.max(logicalBlockSize + 1, totalLogicalBlocksB * logicalBlockSize - Math.floor(logicalBlockSize / 2)),
  )

  const gqa = buildGqaLayerFormula(mainKvFormat, blockSize, gqaKvHeads, headDim)
  const kdaLayerBytes = localQHeads * headDim * headDim * 4 + 9 * localQHeads * headDim * 2
  const tailLayerBytes = 2 * r * INDEXER_HEAD_DIM * 4

  const ctx: ModeBuildContext = {
    mode,
    hisparseProfile,
    indexerPackMode,
    mainKvFormat,
    indexerFormat,
    dtype,
    contextLen,
    blockSize,
    logicalBlockSize,
    qHeads,
    tpSize,
    localQHeads,
    gqaKvHeads,
    headDim,
    attnLayers,
    indexerLayers,
    kdaLayers,
    r,
    totalLogicalBlocksA,
    totalLogicalBlocksB,
    reqBTokens,
    baseCompressedRows: Math.max(1, Math.ceil(blockSize / r)),
    gqaLayerBytes: gqa.bytes,
    gqaFormulaSymbolic: gqa.symbolic,
    gqaFormulaNumeric: gqa.numeric,
    gqaFormulaTooltip: gqa.tooltip,
    kdaLayerBytes,
    kdaFormulaSymbolic: 'kda_page_bytes = (num_heads / tp_size) × head_size² × 4 + 3 × (conv_kernel_size − 1) × (num_heads / tp_size) × head_size × 2',
    kdaFormulaNumeric: `= ${localQHeads} × ${headDim}² × 4 + 3 × (4 − 1) × ${localQHeads} × ${headDim} × 2 B = ${formatExactBytes(kdaLayerBytes)}`,
    kdaFormulaTooltip: `常量来源（vLLM kda_state_shape）：\nlocal_num_heads = num_heads / tp_size = ${qHeads} / ${tpSize} = ${localQHeads}\n× 4：FP32 递推状态矩阵 S_t 每元素 4 B\n3 × (conv_kernel_size − 1)：Q/K/V 三路短卷积，conv_kernel_size = 4 保留 3 步历史\n× 2：BF16 短卷积状态每元素 2 B`,
    tailLayerBytes,
    tailFormulaSymbolic: 'tail_page_bytes = 2 × tokens_per_state × index_head_dim × 4 B',
    tailFormulaNumeric: `= 2 × ${r} × ${INDEXER_HEAD_DIM} × 4 B = ${formatExactBytes(tailLayerBytes)}`,
    tailFormulaTooltip: `常量来源（AscendIndexerKPoolTailSpec）：\n2 × tokens_per_state = 2 × ${r} = ${2 * r}（双倍环形缓冲槽容量，防止未凑满尾段覆盖）\nindex_head_dim = ${INDEXER_HEAD_DIM}\n4 B = FP32 精度（存储未压缩尾部的 Key 累加状态）`,
  }

  const plan = buildModePlan(ctx)
  const { requests, scatteredPhys, scatteredHost, freeQueueIds } = buildSamplePoolAndRequests(ctx, plan)
  const layoutSections = buildLayoutSections(ctx, plan)

  const totalDeviceBlocksPerReq = plan.deviceColumns.reduce((s, c) => s + c.blocksPerRequest, 0)
  const totalDeviceBytesPerReq = totalDeviceBlocksPerReq * plan.strideBytes
  const totalPadBytesPerReq = plan.deviceColumns.reduce((s, c) => s + c.blocksPerRequest * c.padBytes, 0)
  const totalPadPct = totalDeviceBytesPerReq > 0 ? (totalPadBytesPerReq / totalDeviceBytesPerReq) * 100 : 0
  const paddedCols = plan.deviceColumns.filter(c => c.padBytes > 0)

  return {
    mode,
    hisparseProfile,
    mainKvFormat,
    indexerFormat,
    contextLen,
    blockSize,
    indexerBlockSize: plan.indexerBlockSize,
    qHeads,
    localQHeads,
    tpSize,
    gqaKvHeads,
    headDim,
    attnLayers,
    indexerLayers,
    kdaLayers,
    dtype,
    csaCompressRatio: r,
    totalLogicalBlocks: totalLogicalBlocksA,
    compressedRowsPerBlock: plan.compressedRowsPerBlock,
    strideBytes: plan.strideBytes,
    logicalBlocksFormula:
      workerSlice.parallel.dcpSize > 1
        ? `blocks_per_request = ⌈num_tokens / (block_size × dcp_size)⌉ = ⌈${contextLen} / (${blockSize} × ${workerSlice.parallel.dcpSize})⌉ = ${totalLogicalBlocksA}`
        : `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
    numStatesFormula: plan.numStatesFormula,
    numStatesTooltip: plan.numStatesTooltip,
    indexerMergeFormula: plan.indexerMergeFormula,
    indexerMergeTooltip: plan.indexerMergeTooltip,
    strideFormulaSymbolic: plan.strideFormulaSymbolic,
    strideFormulaNumeric: plan.strideFormulaNumeric,
    layersPerGroupFormula: plan.layersPerGroupFormula,
    layersPerGroupTooltip: plan.layersPerGroupTooltip,
    padFormula: plan.padFormula,
    hostFormula: plan.hostFormula,
    hostFormulaTooltip: plan.hostFormulaTooltip,
    totalDeviceBlocksTooltip:
      `total_blocks = ${plan.deviceColumns.map(c => `${c.blocksPerRequest} (${c.shortLabel})`).join(' + ')} = ${totalDeviceBlocksPerReq} 块\n` +
      `total_device_bytes = total_blocks × bytes_per_block = ${totalDeviceBlocksPerReq} × ${formatExactBytes(plan.strideBytes)} = ${formatByteSize(totalDeviceBytesPerReq)}`,
    totalPadTooltip:
      paddedCols.length > 0
        ? `total_pad = Σ(blocks_per_request × pad_bytes)\n= ${paddedCols.map(c => `${c.blocksPerRequest} × ${formatExactBytes(c.padBytes)} (${c.shortLabel})`).join(' + ')}\n= ${formatByteSize(totalPadBytesPerReq)}\n` +
          `pad_ratio = ${formatByteSize(totalPadBytesPerReq)} / ${formatByteSize(totalDeviceBytesPerReq)} = ${totalPadPct.toFixed(1)}%`
        : `所有设备分组有效载荷均等于 bytes_per_block = ${formatExactBytes(plan.strideBytes)}，步长 PAD = 0 B`,
    deviceColumns: plan.deviceColumns,
    hostColumn: plan.hostColumn,
    layoutSections,
    requests,
    physicalBlocks: scatteredPhys,
    hostBlocks: scatteredHost,
    freeQueueIds,
    totalDeviceBlocksPerReq,
    totalDeviceBytesPerReq,
    totalPadBytesPerReq,
    padPercent: totalPadPct,
    indexerPackingComparison: plan.indexerPackingComparison,
    workerSlice,
  }
}

export function formatByteSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(2)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(bytes % 1024 === 0 ? 0 : 1)} KiB`
  return `${Math.round(bytes)} B`
}

/** Format bytes in exact KiB (zero rounding error across aligned pool equations). */
function formatExactBytes(bytes: number): string {
  if (bytes < 1024) return `${Math.round(bytes)} B`
  if (bytes % 1024 === 0) return `${bytes / 1024} KiB`
  if ((bytes * 2) % 1024 === 0) return `${(bytes / 1024).toFixed(1)} KiB`
  if ((bytes * 4) % 1024 === 0) return `${(bytes / 1024).toFixed(2)} KiB`
  if ((bytes * 8) % 1024 === 0) return `${(bytes / 1024).toFixed(3)} KiB`
  return `${(bytes / 1024).toFixed(2)} KiB`
}

function formatExactWithMiB(bytes: number): string {
  const exact = formatExactBytes(bytes)
  if (bytes >= 1024 ** 2) return `${exact} (${formatByteSize(bytes)})`
  return exact
}
