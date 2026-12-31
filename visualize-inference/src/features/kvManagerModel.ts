import type { Config } from '../core/layout.ts'

export type KvManagerMode = 'paged' | 'glm53' | 'glm53_c8_hisparse' | 'glm53_flash' | 'hisparse'
export type HisparseProfile = 'fp8_950dt' | 'int8_a3'

/** Canonical real-model defaults applied when switching mode tabs (user can still tweak every field). */
export const KV_MODE_DEFAULTS: Record<KvManagerMode, Partial<Config>> = {
  paged: { realAttnLayers: 32, realGqaKvHeads: 8, realHeadDim: 128, realKvDtype: 'bf16' },
  glm53: { realAttnLayers: 78, realIndexerLayers: 21, realKvDtype: 'fp8' },
  glm53_c8_hisparse: { realAttnLayers: 78, realIndexerLayers: 21, realKvDtype: 'fp8' },
  glm53_flash: {
    realAttnLayers: 11,
    realKdaLayers: 34,
    realQHeads: 64,
    realHeadDim: 128,
    realTpSize: 8,
    csaCompressRatio: 4,
    realKvDtype: 'fp8',
  },
  hisparse: {
    realAttnLayers: 11,
    realKdaLayers: 34,
    realQHeads: 64,
    realHeadDim: 128,
    realTpSize: 8,
    csaCompressRatio: 4,
    realKvDtype: 'fp8',
  },
}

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
  sharedPrefix: boolean
  blockHash: string | null
  hostBlockId: number | null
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
}

export interface HostBlockSlot {
  blockId: number
  state: 'null' | 'shared' | 'active' | 'free'
  refCount: number
  owners: string[]
  blockHash: string | null
}

export type KvLayoutCategoryId = 'gqa' | 'mla' | 'mla_indexer' | 'hisparse' | 'kda'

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
}

const INDEXER_HEAD_DIM = 128
const INDEXER_FP8_ROW_BYTES = 132 // 128 B FP8 key + 4 B FP32 scale (950DT)
const INDEXER_INT8_ROW_BYTES = 130 // 128 B INT8 key + 2 B FP16 scale (A3)
const KV_LORA_RANK = 512
const QK_ROPE_HEAD_DIM = 64
const C8_NOPE_ROW_BYTES = 528 // 512 B packed C8 + (512 / 128) * 4 B FP32 tile scales (vllm_ascend/hisparse/c8.py)
const C8_ROW_BYTES = 656 // 512 B packed C8 NoPE + 64 * 2 B BF16 RoPE + 4 * 4 B FP32 scales (vllm_ascend/hisparse/c8.py)
const CANN_KPOOL_MAX_POOLED_ROWS = 2048 // vllm_ascend/hisparse/utils.py
const DEFAULT_INDEX_TOPK = 2048
const DEFAULT_HISPARSE_DEVICE_BUFFER = 2 * DEFAULT_INDEX_TOPK // (max_decode_query_len + 1) * index_topk (vllm/v1/hisparse/runtime.py)

function makeHash(idx: number): string {
  return `Hash 0x${(idx & 0xff).toString(16).toUpperCase().padStart(2, '0')}`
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

/**
 * Build a 100% real-formula vLLM / vLLM-Ascend KV Cache management snapshot directly from global shared `Config`.
 * Every byte size, group split, stride, and padding percentage is computed analytically with zero magic numbers.
 */
export function buildKvManagerSnapshot(
  mode: KvManagerMode,
  config: Config,
  hisparseProfile: HisparseProfile = 'fp8_950dt',
): KvManagerSnapshot {
  const contextLen = Math.max(64, Math.min(2097152, Math.round(Number.isFinite(config.realContextLen) ? config.realContextLen : 32768)))
  const blockSize = Math.max(16, Math.min(65536, Math.round(Number.isFinite(config.realBlockSize) ? config.realBlockSize : 128)))
  const qHeads = Math.max(2, Math.min(256, Math.round(Number.isFinite(config.realQHeads) ? config.realQHeads : 64)))
  const tpSize = Math.max(1, Math.min(32, Math.round(Number.isFinite(config.realTpSize) ? config.realTpSize : 8)))
  const localQHeads = Math.max(1, Math.ceil(qHeads / tpSize))
  const gqaKvHeads = Math.max(1, Math.min(qHeads, Math.round(Number.isFinite(config.realGqaKvHeads) ? config.realGqaKvHeads : 8)))
  const headDim = Math.max(32, Math.min(256, Math.round(Number.isFinite(config.realHeadDim) ? config.realHeadDim : 128)))
  const attnLayers = Math.max(1, Math.min(128, Math.round(Number.isFinite(config.realAttnLayers) ? config.realAttnLayers : 78)))
  const indexerLayers = Math.max(0, Math.min(attnLayers, Math.round(Number.isFinite(config.realIndexerLayers) ? config.realIndexerLayers : 21)))
  const kdaLayers = Math.max(0, Math.min(128, Math.round(Number.isFinite(config.realKdaLayers) ? config.realKdaLayers : 34)))
  const dtype: 'bf16' | 'fp8' = config.realKvDtype === 'fp8' ? 'fp8' : 'bf16'
  const b = dtype === 'fp8' ? 1 : 2
  const r = Math.max(2, Math.min(4, Math.round(Number.isFinite(config.csaCompressRatio) ? config.csaCompressRatio : 4)))

  const totalLogicalBlocksA = Math.max(2, Math.ceil(contextLen / blockSize))
  const totalLogicalBlocksB = Math.max(2, Math.min(totalLogicalBlocksA, Math.max(3, Math.ceil(totalLogicalBlocksA * 0.75))))
  const reqBTokens = Math.min(contextLen, Math.max(blockSize + 1, totalLogicalBlocksB * blockSize - Math.floor(blockSize / 2)))

  // Shared per-layer formulas (canonical vLLM / vLLM-Ascend variable names + mathematical operators + numeric substitution)
  const gqaLayerBytes = blockSize * 2 * gqaKvHeads * headDim * b
  const gqaFormulaSymbolic = `page_size_bytes = block_size × 2 × num_kv_heads × head_size × dtype_size`
  const gqaFormulaNumeric = `= ${blockSize} × 2 × ${gqaKvHeads} × ${headDim} × ${b} B = ${formatExactBytes(gqaLayerBytes)}`
  const gqaFormulaTooltip = `常量来源：\n2 = K 与 V 两个独立缓存张量\ndtype_size = ${b} B（${dtype.toUpperCase()}）`

  // KDA fixed O(1) state sharded across tp_size (vllm/model_executor/layers/mamba/mamba_utils.py: kda_state_shape)
  const kdaLayerBytes = localQHeads * headDim * headDim * 4 + 9 * localQHeads * headDim * 2
  const kdaFormulaSymbolic = `kda_page_bytes = (num_heads / tp_size) × head_size² × 4 + 3 × (conv_kernel_size − 1) × (num_heads / tp_size) × head_size × 2`
  const kdaFormulaNumeric = `= ${localQHeads} × ${headDim}² × 4 + 3 × (4 − 1) × ${localQHeads} × ${headDim} × 2 B = ${formatExactBytes(kdaLayerBytes)}`
  const kdaFormulaTooltip = `常量来源（vLLM kda_state_shape）：\nlocal_num_heads = num_heads / tp_size = ${qHeads} / ${tpSize} = ${localQHeads}\n× 4：FP32 递推状态矩阵 S_t 每元素 4 B\n3 × (conv_kernel_size − 1)：Q/K/V 三路短卷积，conv_kernel_size = 4 保留 3 步历史\n× 2：BF16 短卷积状态每元素 2 B`

  // AscendIndexerKPoolTailSpec (vllm_ascend/core/kv_cache_interface.py:585): FP32 [ring_capacity, 2 * head_size]
  const tailLayerBytes = 2 * r * INDEXER_HEAD_DIM * 4
  const tailFormulaSymbolic = `tail_page_bytes = 2 × tokens_per_state × index_head_dim × 4 B`
  const tailFormulaNumeric = `= 2 × ${r} × ${INDEXER_HEAD_DIM} × 4 B = ${formatExactBytes(tailLayerBytes)}`
  const tailFormulaTooltip = `常量来源（AscendIndexerKPoolTailSpec）：\n2 × tokens_per_state = 2 × ${r} = ${2 * r}（双倍环形缓冲槽容量，防止未凑满尾段覆盖）\nindex_head_dim = ${INDEXER_HEAD_DIM}\n4 B = FP32 精度（存储未压缩尾部的 Key 累加状态）`

  const baseCompressedRows = Math.max(1, Math.ceil(blockSize / r))

  const logicalBlocksFormula = `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`
  let numStatesFormula: string | null = null
  let numStatesTooltip: string | null = null
  let indexerMergeFormula: string | null = null
  let indexerMergeTooltip: string | null = null
  let indexerBlockSize = blockSize
  let compressedRowsPerBlock: number | null = null

  let strideBytes: number
  let strideFormulaSymbolic: string
  let strideFormulaNumeric: string
  let layersPerGroupFormula: string | null = null
  let layersPerGroupTooltip: string | null = null
  let padFormula: string
  let hostFormula: string | null = null
  let hostFormulaTooltip: string | null = null
  let deviceColumns: KvGroupColumn[]
  let hostColumn: KvGroupColumn | null = null

  if (mode === 'paged') {
    // Mode 1: Classic single-group PagedAttention (GQA)
    strideBytes = attnLayers * gqaLayerBytes
    strideFormulaSymbolic = `bytes_per_block = num_attention_layers × page_size_bytes`
    strideFormulaNumeric = `= ${attnLayers} × ${formatExactBytes(gqaLayerBytes)} = ${formatExactWithMiB(strideBytes)}`
    padFormula = `pad_bytes = bytes_per_block − num_attention_layers × page_size_bytes = ${formatExactBytes(strideBytes)} − ${attnLayers} × ${formatExactBytes(gqaLayerBytes)} = 0 B`
    deviceColumns = [
      {
        id: 'full-attn',
        shortLabel: '全注意力',
        label: '全注意力（GQA）',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers,
        layerBytes: gqaLayerBytes,
        regions: [
          {
            id: 'full-attn',
            label: '全注意力（GQA）',
            color: '#2d62c6',
            layers: attnLayers,
            layerBytes: gqaLayerBytes,
            regionBytes: strideBytes,
            layerFormulaSymbolic: gqaFormulaSymbolic,
            layerFormulaNumeric: gqaFormulaNumeric,
            layerFormulaTooltip: gqaFormulaTooltip,
          },
        ],
        packFormulaNumeric: null,
        blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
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
    ]
  } else if (mode === 'glm53') {
    // Mode 2: Real GLM-5.3 (GlmMoeDsaForCausalLM: 78 MLA + 21 IndexShare Indexer, 1 shared BlockTable)
    const mlaHeadSize = KV_LORA_RANK + QK_ROPE_HEAD_DIM
    const mlaLayerBytes = blockSize * mlaHeadSize * b
    const mlaFormulaSymbolic = `mla_page_bytes = block_size × (kv_lora_rank + qk_rope_head_dim) × dtype_size`
    const mlaFormulaNumeric = `= ${blockSize} × (${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM}) × ${b} B = ${formatExactBytes(mlaLayerBytes)}`
    const mlaFormulaTooltip = `GLM-5.3 架构常量：\nkv_lora_rank = ${KV_LORA_RANK}（低秩潜向量维度）\nqk_rope_head_dim = ${QK_ROPE_HEAD_DIM}（解耦 RoPE 维度）\ndtype_size = ${b} B（${dtype.toUpperCase()}）`

    const idxLayerBytes = blockSize * INDEXER_FP8_ROW_BYTES
    const idxFormulaSymbolic = `indexer_page_bytes = block_size × 132 B`
    const idxFormulaNumeric = `= ${blockSize} × 132 B = ${formatExactBytes(idxLayerBytes)}`
    const idxFormulaTooltip = `132 B 计算公式：\nindex_row_bytes = index_head_dim × 1 B + 4 B = ${INDEXER_HEAD_DIM} + 4 = 132 B\n（${INDEXER_HEAD_DIM} 维 FP8 索引键 + 1 个 FP32 量化 scale）`

    const mlaRegionBytes = attnLayers * mlaLayerBytes
    const idxRegionBytes = indexerLayers * idxLayerBytes
    strideBytes = mlaRegionBytes + idxRegionBytes

    strideFormulaSymbolic =
      indexerLayers > 0
        ? `bytes_per_block = num_attention_layers × mla_page_bytes + num_indexer_layers × indexer_page_bytes`
        : `bytes_per_block = num_attention_layers × mla_page_bytes`
    strideFormulaNumeric =
      indexerLayers > 0
        ? `= ${attnLayers} × ${formatExactBytes(mlaLayerBytes)} + ${indexerLayers} × ${formatExactBytes(idxLayerBytes)} = ${formatExactBytes(mlaRegionBytes)} + ${formatExactBytes(idxRegionBytes)} = ${formatExactWithMiB(strideBytes)}`
        : `= ${attnLayers} × ${formatExactBytes(mlaLayerBytes)} = ${formatExactWithMiB(strideBytes)}`
    padFormula = `pad_bytes = 0 B（MLA 与 Indexer 同属 FullAttentionManager，共享 1 张 BlockTable 紧凑混装）`

    const regions: KvGroupRegion[] = [
      {
        id: 'glm53-mla',
        label: 'MLA 主缓存',
        color: '#2d62c6',
        layers: attnLayers,
        layerBytes: mlaLayerBytes,
        regionBytes: mlaRegionBytes,
        layerFormulaSymbolic: mlaFormulaSymbolic,
        layerFormulaNumeric: mlaFormulaNumeric,
        layerFormulaTooltip: mlaFormulaTooltip,
      },
    ]
    if (indexerLayers > 0) {
      regions.push({
        id: 'glm53-indexer',
        label: 'IndexShare Indexer',
        color: '#6d3fb3',
        layers: indexerLayers,
        layerBytes: idxLayerBytes,
        regionBytes: idxRegionBytes,
        layerFormulaSymbolic: idxFormulaSymbolic,
        layerFormulaNumeric: idxFormulaNumeric,
        layerFormulaTooltip: idxFormulaTooltip,
      })
    }

    deviceColumns = [
      {
        id: 'mla-indexer',
        shortLabel: 'MLA + Indexer',
        label: 'GLM-5.3 共享组（MLA + Indexer）',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers + indexerLayers,
        layerBytes: mlaLayerBytes,
        regions,
        packFormulaNumeric: null,
        blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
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
    ]
  } else if (mode === 'glm53_c8_hisparse') {
    // Mode 3: Real GLM-5.3 + HiSparse (16-bit BF16 or 8-bit C8 with RoPE)
    // - 16-bit (BF16): main = (512 + 64) * 2 B = 1152 B/token (144 KiB/layer), SFA Indexer = 128 * 2 B = 256 B/token (32 KiB/layer)
    // - 8-bit (C8):    main = 512 + 64 * 2 + 4 * 4 = 656 B/token (82 KiB/layer, vllm_ascend/hisparse/c8.py),
    //                  SFA Indexer = 128 + 4 = 132 B/token (16.5 KiB/layer, FP8 key + FP32 scale; A3 INT8 is 128 + 2 = 130 B)
    const activeIdxLayers = Math.max(1, indexerLayers)
    const isC8 = dtype === 'fp8'
    const mainRowBytes = isC8 ? C8_ROW_BYTES : (KV_LORA_RANK + QK_ROPE_HEAD_DIM) * 2
    const indexerRowBytes = isC8 ? INDEXER_FP8_ROW_BYTES : INDEXER_HEAD_DIM * 2

    const mainLayerBytes = blockSize * mainRowBytes
    const mainFormulaSymbolic = isC8
      ? `main_page_bytes = block_size × 656 B`
      : `main_page_bytes = block_size × (kv_lora_rank + qk_rope_head_dim) × 2 B`
    const mainFormulaNumeric = isC8
      ? `= ${blockSize} × 656 B = ${formatExactBytes(mainLayerBytes)}`
      : `= ${blockSize} × (${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM}) × 2 B = ${formatExactBytes(mainLayerBytes)}`
    const mainFormulaTooltip = isC8
      ? `656 B 计算公式（8-bit C8 含 RoPE，vllm_ascend/hisparse/c8.py）：\n` +
        `C8_ROW_BYTES = kv_lora_rank × 1 B + qk_rope_head_dim × 2 B + (kv_lora_rank / 128) × 4 B\n` +
        `= ${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM} × 2 + 4 × 4 = 656 B\n` +
        `（${KV_LORA_RANK} 维 8-bit 量化 NoPE + ${QK_ROPE_HEAD_DIM} 维 BF16 RoPE 不量化 + 每 128 维 1 个 FP32 tile scale）`
      : `16-bit BF16 原始 MLA 行宽：\n` +
        `main_row_bytes = (kv_lora_rank + qk_rope_head_dim) × 2 B = (${KV_LORA_RANK} + ${QK_ROPE_HEAD_DIM}) × 2 = 1152 B\n` +
        `（NoPE 与 RoPE 均保持 BF16，无量化 scale）`

    const hostBytesPerBlock = attnLayers * mainLayerBytes
    const indexerLayerBytes = blockSize * indexerRowBytes
    const indexerGroupBytes = activeIdxLayers * indexerLayerBytes
    const indexerFormulaSymbolic = isC8
      ? `indexer_page_bytes = block_size × 132 B`
      : `indexer_page_bytes = block_size × index_head_dim × 2 B`
    const indexerFormulaNumeric = isC8
      ? `= ${blockSize} × 132 B = ${formatExactBytes(indexerLayerBytes)}`
      : `= ${blockSize} × ${INDEXER_HEAD_DIM} × 2 B = ${formatExactBytes(indexerLayerBytes)}`
    const indexerFormulaTooltip = isC8
      ? `132 B 计算公式（8-bit C8，AscendSFAIndexerCacheSpec）：\n` +
        `index_row_bytes = index_head_dim × 1 B + 4 B = ${INDEXER_HEAD_DIM} + 4 = 132 B\n` +
        `（950DT FP8 索引键 + 1 个 FP32 scale；若为 A3 INT8 + FP16 scale 则为 130 B）`
      : `16-bit BF16 未量化索引键（AscendSFAIndexerCacheSpec，scale_dim = 0）：\n` +
        `index_row_bytes = index_head_dim × 2 B = ${INDEXER_HEAD_DIM} × 2 = 256 B`

    // Core _fill_hisparse_groups: with no regular_groups, hot_group_page_limit = max(0, indexer_group_bytes)
    // If indexer_group_bytes < 1 main page (e.g. user drops num_indexer_layers to 1), stride floors at mainLayerBytes.
    strideBytes = Math.max(indexerGroupBytes, mainLayerBytes)
    const layersPerHotGroup = Math.max(1, Math.floor(strideBytes / mainLayerBytes))
    const indexerPad = Math.max(0, strideBytes - indexerGroupBytes)

    strideFormulaSymbolic = `bytes_per_block = max(indexer_group_bytes, main_page_bytes)`
    strideFormulaNumeric = `= max(${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(mainLayerBytes)}) = ${formatExactWithMiB(strideBytes)}`
    layersPerGroupFormula = `hot_layers_per_group = max(1, ⌊bytes_per_block / main_page_bytes⌋) = max(1, ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(mainLayerBytes)}⌋) = ${layersPerHotGroup}`
    layersPerGroupTooltip = `vllm/v1/hisparse/layout.py (_fill_hisparse_groups)：\nhot_group_page_limit = max(block_bytes, indexer_group_bytes) = ${formatExactBytes(indexerGroupBytes)}\nResident 与 Hot 按此步长对称切分，避免被 ${formatExactBytes(hostBytesPerBlock)} 的整模型 Host 块撑大 HBM 步长`
    padFormula = `pad_bytes = bytes_per_block − group_payload_bytes`
    hostFormula = `host_bytes_per_block = num_attention_layers × main_page_bytes = ${attnLayers} × ${formatExactBytes(mainLayerBytes)} = ${formatExactWithMiB(hostBytesPerBlock)}`
    hostFormulaTooltip = mainFormulaTooltip

    const residentBlocksPerGroup = 2 // ACTIVE_TAIL_PAGES = 2
    const activeTailTip = `ACTIVE_TAIL_PAGES = 2（vllm/v1/hisparse/types.py）\nHiSparse 为每个请求每组常驻预留 2 个活跃尾页，承接最新生成页与异步回写`
    const hotBlocksPerGroup = Math.max(1, Math.ceil(DEFAULT_HISPARSE_DEVICE_BUFFER / blockSize))
    const hotBufferTip = `vllm/v1/hisparse/runtime.py（HiSparseHotManager）：\ndevice_buffer_size = (max_decode_query_len + 1) × index_topk = (1 + 1) × ${DEFAULT_INDEX_TOPK} = ${DEFAULT_HISPARSE_DEVICE_BUFFER}\n每 Hot 组块数 = ⌈device_buffer_size / block_size⌉ = ⌈${DEFAULT_HISPARSE_DEVICE_BUFFER} / ${blockSize}⌉ = ${hotBlocksPerGroup}`

    const formatTag = isC8 ? 'C8 8-bit' : 'BF16 16-bit'

    deviceColumns = [
      {
        id: 'indexer',
        shortLabel: 'SFA 索引',
        label: `SFA Indexer（${formatTag}）`,
        color: '#6d3fb3',
        groupCount: 1,
        layersPerGroup: activeIdxLayers,
        layerBytes: indexerLayerBytes,
        regions: [
          {
            id: 'indexer',
            label: `SFA Indexer（${formatTag}）`,
            color: '#6d3fb3',
            layers: activeIdxLayers,
            layerBytes: indexerLayerBytes,
            regionBytes: indexerGroupBytes,
            layerFormulaSymbolic: indexerFormulaSymbolic,
            layerFormulaNumeric: indexerFormulaNumeric,
            layerFormulaTooltip: indexerFormulaTooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${activeIdxLayers} × ${formatExactBytes(indexerLayerBytes)} = ${formatExactBytes(indexerGroupBytes)}`,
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
      ...packHomogeneousColumns({
        idPrefix: 'resident',
        baseLabel: 'Resident',
        shortLabel: 'Resident',
        color: '#008368',
        totalLayers: attnLayers,
        layerBytes: mainLayerBytes,
        layerFormulaSymbolic: mainFormulaSymbolic,
        layerFormulaNumeric: mainFormulaNumeric,
        layerFormulaTooltip: mainFormulaTooltip,
        strideBytes,
        blocksPerGroupPerReq: residentBlocksPerGroup,
        blocksPerGroupReason: `ACTIVE_TAIL_PAGES (${residentBlocksPerGroup})`,
        blocksFormulaTooltip: activeTailTip,
      }),
      ...packHomogeneousColumns({
        idPrefix: 'hot',
        baseLabel: 'Hot',
        shortLabel: 'Hot',
        color: '#2d62c6',
        totalLayers: attnLayers,
        layerBytes: mainLayerBytes,
        layerFormulaSymbolic: mainFormulaSymbolic,
        layerFormulaNumeric: mainFormulaNumeric,
        layerFormulaTooltip: mainFormulaTooltip,
        strideBytes,
        blocksPerGroupPerReq: hotBlocksPerGroup,
        blocksPerGroupReason: `⌈device_buffer_size / block_size⌉ (${hotBlocksPerGroup})`,
        blocksFormulaTooltip: hotBufferTip,
      }),
    ]

    hostColumn = {
      id: 'host-source',
      shortLabel: 'Host 源池',
      label: `Host Source 源池（${formatTag}）`,
      color: '#1a5b94',
      groupCount: 1,
      layersPerGroup: attnLayers,
      layerBytes: mainLayerBytes,
      regions: [
        {
          id: 'host-source',
          label: `Host Source 源池（${formatTag}）`,
          color: '#1a5b94',
          layers: attnLayers,
          layerBytes: mainLayerBytes,
          regionBytes: hostBytesPerBlock,
          layerFormulaSymbolic: mainFormulaSymbolic,
          layerFormulaNumeric: mainFormulaNumeric,
          layerFormulaTooltip: mainFormulaTooltip,
        },
      ],
      packFormulaNumeric: null,
      blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
      blocksFormulaTooltip: null,
      padFormulaNumeric: `pad_bytes = 0 B`,
      payloadBytes: hostBytesPerBlock,
      padBytes: 0,
      padPercent: 0,
      blocksPerRequest: totalLogicalBlocksA,
      samplePoolBlocks: 0,
      isTailGroup: false,
      hostResident: true,
    }
  } else if (mode === 'glm53_flash') {
    // Mode 4: Real GLM-5.3-Flash (Glm5Next, HiSparse OFF — all groups resident on HBM)
    compressedRowsPerBlock = baseCompressedRows
    numStatesFormula = `num_states = ⌈block_size / tokens_per_state⌉ = ⌈${blockSize} / ${r}⌉ = ${baseCompressedRows}`
    numStatesTooltip = `KPool Indexer 按 tokens_per_state = ${r} 对块内 Token 做压缩池化，每块写入 ${baseCompressedRows} 条索引状态行`

    const mlaLayerBytes = blockSize * KV_LORA_RANK * b
    const mlaFormulaSymbolic = `mla_page_bytes = block_size × kv_lora_rank × dtype_size`
    const mlaFormulaNumeric = `= ${blockSize} × ${KV_LORA_RANK} × ${b} B = ${formatExactBytes(mlaLayerBytes)}`
    const mlaFormulaTooltip = `GLM-5.3-Flash NoPE 架构常量：\nkv_lora_rank = ${KV_LORA_RANK}（qk_rope_head_dim = 0，无独立 RoPE 尾）\ndtype_size = ${b} B（${dtype.toUpperCase()}）`

    const kpoolIdxLayerBytes = baseCompressedRows * INDEXER_FP8_ROW_BYTES
    const kpoolIdxFormulaSymbolic = `indexer_page_bytes = num_states × 132 B`
    const kpoolIdxFormulaNumeric = `= ${baseCompressedRows} × 132 B = ${formatExactBytes(kpoolIdxLayerBytes)}`
    const kpoolIdxFormulaTooltip = `132 B 计算公式：\nindex_row_bytes = index_head_dim × 1 B + 4 B = ${INDEXER_HEAD_DIM} + 4 = 132 B\n（${INDEXER_HEAD_DIM} 维 FP8 索引键 + 1 个 FP32 量化 scale）\nnum_states = ⌈${blockSize} / ${r}⌉ = ${baseCompressedRows}`

    const mlaRegionBytes = attnLayers * mlaLayerBytes
    const kpoolIdxRegionBytes = attnLayers * kpoolIdxLayerBytes
    const mlaIndexerGroupBytes = mlaRegionBytes + kpoolIdxRegionBytes
    const tailGroupBytes = attnLayers * tailLayerBytes

    // Exact vLLM _get_kv_cache_bytes_per_block: max across all device groups
    strideBytes = Math.max(mlaIndexerGroupBytes, kdaLayers > 0 ? kdaLayerBytes : 0, tailGroupBytes)
    const maxSym = kdaLayers > 0
      ? 'mla_indexer_group_bytes, kda_page_bytes, tail_group_bytes'
      : 'mla_indexer_group_bytes, tail_group_bytes'
    const maxNum = kdaLayers > 0
      ? `${formatExactBytes(mlaIndexerGroupBytes)}, ${formatExactBytes(kdaLayerBytes)}, ${formatExactBytes(tailGroupBytes)}`
      : `${formatExactBytes(mlaIndexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}`
    strideFormulaSymbolic = `bytes_per_block = max(${maxSym})`
    strideFormulaNumeric = `= max(${maxNum}) = ${formatExactWithMiB(strideBytes)}`
    const kdaPerGrp = Math.max(1, Math.floor(strideBytes / kdaLayerBytes))
    layersPerGroupFormula = `layers_per_group = ⌊bytes_per_block / kda_page_bytes⌋ = ⌊${formatExactBytes(strideBytes)} / ${formatExactBytes(kdaLayerBytes)}⌋ = ${kdaPerGrp}`
    layersPerGroupTooltip = `每个 KDA 物理块能装入的层数上限（vLLM unify_hybrid_kv_cache_managers）`
    padFormula = `pad_bytes = bytes_per_block − group_payload_bytes`

    const mlaIndexerPad = Math.max(0, strideBytes - mlaIndexerGroupBytes)
    const tailPad = Math.max(0, strideBytes - tailGroupBytes)

    deviceColumns = [
      {
        id: 'mla-kpool',
        shortLabel: 'MLA + KPool',
        label: 'Sparse MLA + KPool Indexer',
        color: '#2d62c6',
        groupCount: 1,
        layersPerGroup: attnLayers * 2,
        layerBytes: mlaLayerBytes,
        regions: [
          {
            id: 'flash-mla',
            label: 'Sparse MLA（NoPE）',
            color: '#2d62c6',
            layers: attnLayers,
            layerBytes: mlaLayerBytes,
            regionBytes: mlaRegionBytes,
            layerFormulaSymbolic: mlaFormulaSymbolic,
            layerFormulaNumeric: mlaFormulaNumeric,
            layerFormulaTooltip: mlaFormulaTooltip,
          },
          {
            id: 'flash-kpool',
            label: 'KPool Indexer',
            color: '#6d3fb3',
            layers: attnLayers,
            layerBytes: kpoolIdxLayerBytes,
            regionBytes: kpoolIdxRegionBytes,
            layerFormulaSymbolic: kpoolIdxFormulaSymbolic,
            layerFormulaNumeric: kpoolIdxFormulaNumeric,
            layerFormulaTooltip: kpoolIdxFormulaTooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(mlaLayerBytes)} + ${attnLayers} × ${formatExactBytes(kpoolIdxLayerBytes)} = ${formatExactBytes(mlaIndexerGroupBytes)}`,
        blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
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
      ...packHomogeneousColumns({
        idPrefix: 'kda-state',
        baseLabel: 'KDA 状态',
        shortLabel: 'KDA 状态',
        color: '#b26219',
        totalLayers: kdaLayers,
        layerBytes: kdaLayerBytes,
        layerFormulaSymbolic: kdaFormulaSymbolic,
        layerFormulaNumeric: kdaFormulaNumeric,
        layerFormulaTooltip: kdaFormulaTooltip,
        strideBytes,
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
        layersPerGroup: attnLayers,
        layerBytes: tailLayerBytes,
        regions: [
          {
            id: 'kpool-tail',
            label: 'KPool Tail 环形缓存',
            color: '#0e7490',
            layers: attnLayers,
            layerBytes: tailLayerBytes,
            regionBytes: tailGroupBytes,
            layerFormulaSymbolic: tailFormulaSymbolic,
            layerFormulaNumeric: tailFormulaNumeric,
            layerFormulaTooltip: tailFormulaTooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(tailLayerBytes)} = ${formatExactBytes(tailGroupBytes)}`,
        blocksFormulaNumeric: `blocks_per_request = 1（每请求固定 1 块环形缓存）`,
        blocksFormulaTooltip: `仅暂存最近未凑满 tokens_per_state = ${r} 的尾部状态，与上下文长度无关，每请求恒为 1 块`,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(tailGroupBytes)} = ${formatExactBytes(tailPad)}`,
        payloadBytes: tailGroupBytes,
        padBytes: tailPad,
        padPercent: strideBytes > 0 ? (tailPad / strideBytes) * 100 : 0,
        blocksPerRequest: 1,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
    ]
  } else {
    // Mode 4: Real GLM-5.3-Flash + HiSparse (vllm_ascend/hisparse/layout.py: PooledSFAHiSparseLayout, PR #23263)
    // - Host Source DRAM pool: 11 Sparse MLA layers in packed NoPE C8 (528 B/token = 512 B + 4x4 B FP32 scales)
    // - HBM unified pool: KPool Indexer (auto-merged up to CANN 2048-row ceiling) + Resident + Hot + Dynamic KDA + KPool Tail Ring
    const indexerRowBytes = hisparseProfile === 'int8_a3' ? INDEXER_INT8_ROW_BYTES : INDEXER_FP8_ROW_BYTES
    const mainLayerBytes = blockSize * C8_NOPE_ROW_BYTES
    const mainFormulaSymbolic = `main_page_bytes = block_size × 528 B`
    const mainFormulaNumeric = `= ${blockSize} × 528 B = ${formatExactBytes(mainLayerBytes)}`
    const mainFormulaTooltip = `528 B 计算公式（HiSparse NoPE C8 格式）：\nmain_row_bytes = kv_lora_rank × 1 B + (kv_lora_rank / 128) × 4 B\n= ${KV_LORA_RANK} + 4 × 4 = 528 B\n（${KV_LORA_RANK} 维 8-bit 量化主值 + 每 128 维 1 个 FP32 tile scale）`

    const hostBytesPerBlock = attnLayers * mainLayerBytes
    const tailGroupBytes = attnLayers * tailLayerBytes

    // Step 1: PooledSFAHiSparseLayout._split_recurrent_bucket packs KDA up to target_bytes = max(host_page_bytes, tail_group_bytes)
    const targetBytes = Math.max(hostBytesPerBlock, tailGroupBytes)
    const kdaMaxPerGroup = kdaLayers > 0 ? Math.max(1, Math.floor(targetBytes / kdaLayerBytes)) : 0
    const kdaGroupBytes = kdaLayers > 0 ? Math.min(kdaLayers, kdaMaxPerGroup) * kdaLayerBytes : 0
    const blockBytes = Math.max(targetBytes, kdaGroupBytes)

    // Step 2: _fill_hisparse_groups enlarges indexer_block_size to fill block_bytes, capped by CANN 2048 pooled rows
    const baseIdxAllLayersBytes = attnLayers * baseCompressedRows * indexerRowBytes
    const rawPagesPerBlock = Math.max(1, Math.floor(blockBytes / baseIdxAllLayersBytes))
    const cannMaxTokens = Math.max(
      blockSize,
      Math.floor((CANN_KPOOL_MAX_POOLED_ROWS * r) / blockSize) * blockSize,
    )
    indexerBlockSize = Math.min(blockSize * rawPagesPerBlock, cannMaxTokens)
    const indexerStates = Math.max(1, Math.ceil(indexerBlockSize / r))
    compressedRowsPerBlock = indexerStates

    const indexerLayerBytes = indexerStates * indexerRowBytes
    const indexerGroupBytes = attnLayers * indexerLayerBytes
    const indexerBlocksPerReq = Math.max(1, Math.ceil(contextLen / indexerBlockSize))

    strideBytes = Math.max(blockBytes, indexerGroupBytes)

    numStatesFormula = `indexer_states = ⌈indexer_block_size / tokens_per_state⌉ = ⌈${indexerBlockSize} / ${r}⌉ = ${indexerStates}（CANN 上限 ${CANN_KPOOL_MAX_POOLED_ROWS}）`
    numStatesTooltip = `CANN_KPOOL_MAX_POOLED_ROWS = ${CANN_KPOOL_MAX_POOLED_ROWS}（vllm_ascend/hisparse/utils.py）\nAscend CANN Indexer 算子单物理块最多容纳 ${CANN_KPOOL_MAX_POOLED_ROWS} 条 pooled 行\n换算最大 token 覆盖上限 = ${CANN_KPOOL_MAX_POOLED_ROWS} × ${r} = ${CANN_KPOOL_MAX_POOLED_ROWS * r} tokens`
    indexerMergeFormula = `indexer_block_size = min(block_size × ⌊target_block / base_indexer_bytes⌋, ${CANN_KPOOL_MAX_POOLED_ROWS} × tokens_per_state) = min(${blockSize} × ${rawPagesPerBlock}, ${cannMaxTokens}) = ${indexerBlockSize} → blocks_per_request=${indexerBlocksPerReq}块`
    indexerMergeTooltip = `合并页推导（PooledSFAHiSparseLayout._fill_hisparse_groups）：\ntarget_block = max(host_bytes_per_block, kda_group_bytes, tail_group_bytes) = ${formatExactBytes(blockBytes)}\nbase_indexer_bytes = ${attnLayers} × ${baseCompressedRows} × ${indexerRowBytes} B = ${formatExactBytes(baseIdxAllLayersBytes)}\n⌊${formatExactBytes(blockBytes)} / ${formatExactBytes(baseIdxAllLayersBytes)}⌋ = ${rawPagesPerBlock}（单块最多合并 ${rawPagesPerBlock} 个基础页）\nCANN 上限 = ${CANN_KPOOL_MAX_POOLED_ROWS} × ${r} = ${cannMaxTokens} tokens`

    const strideSymTerms = kdaLayers > 0
      ? 'host_bytes_per_block, kda_group_bytes, indexer_group_bytes, tail_group_bytes'
      : 'host_bytes_per_block, indexer_group_bytes, tail_group_bytes'
    const strideNumTerms = kdaLayers > 0
      ? `${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(kdaGroupBytes)}, ${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}`
      : `${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(indexerGroupBytes)}, ${formatExactBytes(tailGroupBytes)}`
    strideFormulaSymbolic = `bytes_per_block = max(${strideSymTerms})`
    strideFormulaNumeric = `= max(${strideNumTerms}) = ${formatExactWithMiB(strideBytes)}`
    layersPerGroupFormula = `kda_layers_per_group = max(1, ⌊target_bytes / kda_page_bytes⌋) = max(1, ⌊${formatExactBytes(targetBytes)} / ${formatExactBytes(kdaLayerBytes)}⌋) = ${Math.max(1, kdaMaxPerGroup)}`
    layersPerGroupTooltip = `PooledSFAHiSparseLayout._split_recurrent_bucket：\ntarget_bytes = max(host_bytes_per_block, tail_group_bytes)\n= max(${formatExactBytes(hostBytesPerBlock)}, ${formatExactBytes(tailGroupBytes)}) = ${formatExactBytes(targetBytes)}`
    padFormula = `pad_bytes = bytes_per_block − group_payload_bytes`
    hostFormula = `host_bytes_per_block = num_attention_layers × main_page_bytes = ${attnLayers} × ${formatExactBytes(mainLayerBytes)} = ${formatExactWithMiB(hostBytesPerBlock)}`
    hostFormulaTooltip = mainFormulaTooltip

    const indexerFormulaSymbolic = `indexer_page_bytes = indexer_states × ${indexerRowBytes} B`
    const indexerFormulaNumeric = `= ${indexerStates} × ${indexerRowBytes} B = ${formatExactBytes(indexerLayerBytes)}`
    const indexerFormulaTooltip =
      hisparseProfile === 'int8_a3'
        ? `130 B 计算公式（A3 INT8）：\nindex_row_bytes = index_head_dim × 1 B + 2 B = ${INDEXER_HEAD_DIM} + 2 = 130 B\n（${INDEXER_HEAD_DIM} 维 INT8 索引键 + 1 个 FP16 scale）\nindexer_states = ⌈${indexerBlockSize} / ${r}⌉ = ${indexerStates}`
        : `132 B 计算公式（950DT FP8）：\nindex_row_bytes = index_head_dim × 1 B + 4 B = ${INDEXER_HEAD_DIM} + 4 = 132 B\n（${INDEXER_HEAD_DIM} 维 FP8 索引键 + 1 个 FP32 scale）\nindexer_states = ⌈${indexerBlockSize} / ${r}⌉ = ${indexerStates}`
    const indexerPad = Math.max(0, strideBytes - indexerGroupBytes)
    const tailPad = Math.max(0, strideBytes - tailGroupBytes)
    const residentBlocksPerGroup = 2 // ACTIVE_TAIL_PAGES = 2
    const activeTailTip = `ACTIVE_TAIL_PAGES = 2（vllm/v1/hisparse/types.py）\nHiSparse 为每个请求每组常驻预留 2 个活跃尾页，用于无阻塞承接最新生成页与异步回写`
    const hotBlocksPerGroup = Math.max(1, Math.ceil(DEFAULT_HISPARSE_DEVICE_BUFFER / blockSize))
    const hotBufferTip = `vllm/v1/hisparse/runtime.py（HiSparseHotManager）：\ndevice_buffer_size = (max_decode_query_len + 1) × index_topk = (1 + 1) × ${DEFAULT_INDEX_TOPK} = ${DEFAULT_HISPARSE_DEVICE_BUFFER}\n每 Hot 组块数 = ⌈device_buffer_size / block_size⌉ = ⌈${DEFAULT_HISPARSE_DEVICE_BUFFER} / ${blockSize}⌉ = ${hotBlocksPerGroup}`

    deviceColumns = [
      {
        id: 'indexer',
        shortLabel: 'KPool 索引',
        label: 'KPool Indexer（合并页）',
        color: '#6d3fb3',
        groupCount: 1,
        layersPerGroup: attnLayers,
        layerBytes: indexerLayerBytes,
        regions: [
          {
            id: 'indexer',
            label: 'KPool Indexer',
            color: '#6d3fb3',
            layers: attnLayers,
            layerBytes: indexerLayerBytes,
            regionBytes: indexerGroupBytes,
            layerFormulaSymbolic: indexerFormulaSymbolic,
            layerFormulaNumeric: indexerFormulaNumeric,
            layerFormulaTooltip: indexerFormulaTooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(indexerLayerBytes)} = ${formatExactBytes(indexerGroupBytes)}（每块覆盖 ${indexerBlockSize} tokens）`,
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
      ...packHomogeneousColumns({
        idPrefix: 'resident',
        baseLabel: 'Resident',
        shortLabel: 'Resident',
        color: '#008368',
        totalLayers: attnLayers,
        layerBytes: mainLayerBytes,
        layerFormulaSymbolic: mainFormulaSymbolic,
        layerFormulaNumeric: mainFormulaNumeric,
        layerFormulaTooltip: mainFormulaTooltip,
        strideBytes,
        blocksPerGroupPerReq: residentBlocksPerGroup,
        blocksPerGroupReason: `ACTIVE_TAIL_PAGES (${residentBlocksPerGroup})`,
        blocksFormulaTooltip: activeTailTip,
      }),
      ...packHomogeneousColumns({
        idPrefix: 'hot',
        baseLabel: 'Hot',
        shortLabel: 'Hot',
        color: '#2d62c6',
        totalLayers: attnLayers,
        layerBytes: mainLayerBytes,
        layerFormulaSymbolic: mainFormulaSymbolic,
        layerFormulaNumeric: mainFormulaNumeric,
        layerFormulaTooltip: mainFormulaTooltip,
        strideBytes,
        blocksPerGroupPerReq: hotBlocksPerGroup,
        blocksPerGroupReason: `⌈device_buffer_size / block_size⌉ (${hotBlocksPerGroup})`,
        blocksFormulaTooltip: hotBufferTip,
      }),
      ...packHomogeneousColumns({
        idPrefix: 'kda-state',
        baseLabel: 'KDA 状态',
        shortLabel: 'KDA 状态',
        color: '#b26219',
        totalLayers: kdaLayers,
        layerBytes: kdaLayerBytes,
        layerFormulaSymbolic: kdaFormulaSymbolic,
        layerFormulaNumeric: kdaFormulaNumeric,
        layerFormulaTooltip: kdaFormulaTooltip,
        strideBytes,
        packLimitBytes: targetBytes,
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
        layersPerGroup: attnLayers,
        layerBytes: tailLayerBytes,
        regions: [
          {
            id: 'kpool-tail',
            label: 'KPool Tail 环形缓存',
            color: '#0e7490',
            layers: attnLayers,
            layerBytes: tailLayerBytes,
            regionBytes: tailGroupBytes,
            layerFormulaSymbolic: tailFormulaSymbolic,
            layerFormulaNumeric: tailFormulaNumeric,
            layerFormulaTooltip: tailFormulaTooltip,
          },
        ],
        packFormulaNumeric: `group_payload_bytes = ${attnLayers} × ${formatExactBytes(tailLayerBytes)} = ${formatExactBytes(tailGroupBytes)}`,
        blocksFormulaNumeric: `blocks_per_request = 1（每请求固定 1 块环形缓存）`,
        blocksFormulaTooltip: `仅暂存最近未凑满 tokens_per_state = ${r} 的尾部状态，与上下文长度无关，每请求恒为 1 块`,
        padFormulaNumeric: `pad_bytes = ${formatExactBytes(strideBytes)} − ${formatExactBytes(tailGroupBytes)} = ${formatExactBytes(tailPad)}`,
        payloadBytes: tailGroupBytes,
        padBytes: tailPad,
        padPercent: strideBytes > 0 ? (tailPad / strideBytes) * 100 : 0,
        blocksPerRequest: 1,
        samplePoolBlocks: 0,
        isTailGroup: false,
        hostResident: false,
      },
    ]

    hostColumn = {
      id: 'host-source',
      shortLabel: 'Host 源池',
      label: 'Host Source 源池（NoPE C8）',
      color: '#1a5b94',
      groupCount: 1,
      layersPerGroup: attnLayers,
      layerBytes: mainLayerBytes,
      regions: [
        {
          id: 'host-source',
          label: 'Host Source 源池（NoPE C8）',
          color: '#1a5b94',
          layers: attnLayers,
          layerBytes: mainLayerBytes,
          regionBytes: hostBytesPerBlock,
          layerFormulaSymbolic: mainFormulaSymbolic,
          layerFormulaNumeric: mainFormulaNumeric,
          layerFormulaTooltip: mainFormulaTooltip,
        },
      ],
      packFormulaNumeric: null,
      blocksFormulaNumeric: `blocks_per_request = ⌈num_tokens / block_size⌉ = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
      blocksFormulaTooltip: null,
      padFormulaNumeric: `pad_bytes = 0 B`,
      payloadBytes: hostBytesPerBlock,
      padBytes: 0,
      padPercent: 0,
      blocksPerRequest: totalLogicalBlocksA,
      samplePoolBlocks: 0,
      isTailGroup: false,
      hostResident: true,
    }
  }

  // Build Diagram 1 schematic BlockPool & per-request BlockTables for representative logical blocks
  const sampleA = sampleLogicalIndices(totalLogicalBlocksA)
  const sampleB = sampleLogicalIndices(totalLogicalBlocksB)
  const sharedCount = Math.min(2, Math.min(sampleA.indices.length, sampleB.indices.length) - 1)
  const sharedLogicalSet = new Set(sampleA.indices.slice(0, Math.max(1, sharedCount)))

  const physicalBlocks: PhysicalBlockSlot[] = [
    {
      blockId: 0,
      state: 'null',
      groupId: null,
      color: '#94a3b8',
      refCount: 0,
      owners: ['保留空块'],
      blockHash: null,
    },
  ]

  const hostBlocks: HostBlockSlot[] = []
  const hostIdByA = new Map<number, number>()
  const hostIdByB = new Map<number, number>()

  if (hostColumn !== null) {
    hostBlocks.push({ blockId: 0, state: 'null', refCount: 0, owners: ['保留空块'], blockHash: null })
    for (const logicalIdx of sampleA.indices) {
      if (!sharedLogicalSet.has(logicalIdx)) continue
      const id = hostBlocks.length
      hostBlocks.push({
        blockId: id,
        state: 'shared',
        refCount: 2,
        owners: ['请求 A', '请求 B'],
        blockHash: makeHash(logicalIdx),
      })
      hostIdByA.set(logicalIdx, id)
      hostIdByB.set(logicalIdx, id)
    }
    for (const logicalIdx of sampleA.indices) {
      if (sharedLogicalSet.has(logicalIdx)) continue
      const id = hostBlocks.length
      hostBlocks.push({
        blockId: id,
        state: 'active',
        refCount: 1,
        owners: ['请求 A'],
        blockHash: makeHash(16 + logicalIdx),
      })
      hostIdByA.set(logicalIdx, id)
    }
    for (const logicalIdx of sampleB.indices) {
      if (sharedLogicalSet.has(logicalIdx)) continue
      const id = hostBlocks.length
      hostBlocks.push({
        blockId: id,
        state: 'active',
        refCount: 1,
        owners: ['请求 B'],
        blockHash: makeHash(48 + logicalIdx),
      })
      hostIdByB.set(logicalIdx, id)
    }
    for (let f = 0; f < 2; f++) {
      hostBlocks.push({ blockId: hostBlocks.length, state: 'free', refCount: 0, owners: [], blockHash: null })
    }
  }

  const reqATables: Record<string, LogicalBlockEntry[]> = {}
  const reqBTables: Record<string, LogicalBlockEntry[]> = {}
  const sampleBlocksByCol = new Map<string, number>()

  const diagramColumns = deviceColumns.filter(col => !col.isTailGroup)

  for (const col of diagramColumns) {
    const aEntries: LogicalBlockEntry[] = []
    const bEntries: LogicalBlockEntry[] = []
    const isSequenceCol =
      col.id.startsWith('full-attn') ||
      col.id === 'mla-indexer' ||
      col.id === 'mla-kpool' ||
      col.id === 'indexer'
    const isSingleBlockCol = col.id.startsWith('kda-state') || col.id === 'kpool-tail'

    if (isSequenceCol) {
      const sharedPhysByLogical = new Map<number, number>()
      for (const logicalIdx of sampleA.indices) {
        if (!sharedLogicalSet.has(logicalIdx)) continue
        const pid = physicalBlocks.length
        const hash = makeHash(logicalIdx)
        physicalBlocks.push({
          blockId: pid,
          state: 'shared',
          groupId: col.id,
          color: col.color,
          refCount: 2,
          owners: ['请求 A', '请求 B'],
          blockHash: hash,
        })
        sharedPhysByLogical.set(logicalIdx, pid)
        sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
      }

      for (const logicalIdx of sampleA.indices) {
        const start = logicalIdx * blockSize
        const end = Math.min(contextLen, start + blockSize)
        const sharedPid = sharedPhysByLogical.get(logicalIdx)
        if (sharedPid !== undefined) {
          aEntries.push({
            reqId: 'A',
            groupId: col.id,
            logicalIndex: logicalIdx,
            tokenStart: start,
            tokenEnd: end,
            physicalBlockId: sharedPid,
            sharedPrefix: true,
            blockHash: makeHash(logicalIdx),
            hostBlockId: col.id === 'indexer' ? (hostIdByA.get(logicalIdx) ?? null) : null,
          })
        } else {
          const pid = physicalBlocks.length
          const hash = makeHash(16 + logicalIdx)
          physicalBlocks.push({
            blockId: pid,
            state: 'active',
            groupId: col.id,
            color: col.color,
            refCount: 1,
            owners: ['请求 A'],
            blockHash: hash,
          })
          sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
          aEntries.push({
            reqId: 'A',
            groupId: col.id,
            logicalIndex: logicalIdx,
            tokenStart: start,
            tokenEnd: end,
            physicalBlockId: pid,
            sharedPrefix: false,
            blockHash: hash,
            hostBlockId: col.id === 'indexer' ? (hostIdByA.get(logicalIdx) ?? null) : null,
          })
        }
      }

      for (const logicalIdx of sampleB.indices) {
        const start = logicalIdx * blockSize
        const end = Math.min(reqBTokens, start + blockSize)
        const sharedPid = sharedPhysByLogical.get(logicalIdx)
        if (sharedPid !== undefined) {
          bEntries.push({
            reqId: 'B',
            groupId: col.id,
            logicalIndex: logicalIdx,
            tokenStart: start,
            tokenEnd: end,
            physicalBlockId: sharedPid,
            sharedPrefix: true,
            blockHash: makeHash(logicalIdx),
            hostBlockId: col.id === 'indexer' ? (hostIdByB.get(logicalIdx) ?? null) : null,
          })
        } else {
          const pid = physicalBlocks.length
          const hash = makeHash(48 + logicalIdx)
          physicalBlocks.push({
            blockId: pid,
            state: 'active',
            groupId: col.id,
            color: col.color,
            refCount: 1,
            owners: ['请求 B'],
            blockHash: hash,
          })
          sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
          bEntries.push({
            reqId: 'B',
            groupId: col.id,
            logicalIndex: logicalIdx,
            tokenStart: start,
            tokenEnd: end,
            physicalBlockId: pid,
            sharedPrefix: false,
            blockHash: hash,
            hostBlockId: col.id === 'indexer' ? (hostIdByB.get(logicalIdx) ?? null) : null,
          })
        }
      }
    } else {
      const perReq = isSingleBlockCol ? 1 : 2
      for (let i = 0; i < perReq; i++) {
        const pidA = physicalBlocks.length
        physicalBlocks.push({
          blockId: pidA,
          state: 'active',
          groupId: col.id,
          color: col.color,
          refCount: 1,
          owners: ['请求 A'],
          blockHash: null,
        })
        sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
        aEntries.push({
          reqId: 'A',
          groupId: col.id,
          logicalIndex: i,
          tokenStart: 0,
          tokenEnd: contextLen,
          physicalBlockId: pidA,
          sharedPrefix: false,
          blockHash: null,
          hostBlockId: null,
        })
      }
      for (let i = 0; i < perReq; i++) {
        const pidB = physicalBlocks.length
        physicalBlocks.push({
          blockId: pidB,
          state: 'active',
          groupId: col.id,
          color: col.color,
          refCount: 1,
          owners: ['请求 B'],
          blockHash: null,
        })
        sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
        bEntries.push({
          reqId: 'B',
          groupId: col.id,
          logicalIndex: i,
          tokenStart: 0,
          tokenEnd: reqBTokens,
          physicalBlockId: pidB,
          sharedPrefix: false,
          blockHash: null,
          hostBlockId: null,
        })
      }
    }

    reqATables[col.id] = aEntries
    reqBTables[col.id] = bEntries
  }

  // 1 evictable cached block (refCount=0) + 3 clean free blocks in LRU Free Queue
  const firstCol = diagramColumns[0]
  const cachedFreeId = physicalBlocks.length
  physicalBlocks.push({
    blockId: cachedFreeId,
    state: 'cached_free',
    groupId: firstCol.id,
    color: firstCol.color,
    refCount: 0,
    owners: [],
    blockHash: makeHash(0x99),
  })
  sampleBlocksByCol.set(firstCol.id, (sampleBlocksByCol.get(firstCol.id) ?? 0) + 1)

  const freeQueueIds: number[] = []
  for (let f = 0; f < 3; f++) {
    const fid = physicalBlocks.length
    physicalBlocks.push({
      blockId: fid,
      state: 'free',
      groupId: null,
      color: '#cbd5e1',
      refCount: 0,
      owners: [],
      blockHash: null,
    })
    freeQueueIds.push(fid)
  }
  freeQueueIds.push(cachedFreeId)

  for (const col of deviceColumns) {
    col.samplePoolBlocks = sampleBlocksByCol.get(col.id) ?? 0
  }

  const totalDeviceBlocksPerReq = deviceColumns.reduce((s, c) => s + c.blocksPerRequest, 0)
  const totalDeviceBytesPerReq = totalDeviceBlocksPerReq * strideBytes
  const totalPadBytesPerReq = deviceColumns.reduce((s, c) => s + c.blocksPerRequest * c.padBytes, 0)
  const totalPadPct = totalDeviceBytesPerReq > 0 ? (totalPadBytesPerReq / totalDeviceBytesPerReq) * 100 : 0

  const blockTerms = deviceColumns.map(c => `${c.blocksPerRequest} (${c.shortLabel})`).join(' + ')
  const totalDeviceBlocksTooltip =
    `total_blocks = ${blockTerms} = ${totalDeviceBlocksPerReq} 块\n` +
    `total_device_bytes = total_blocks × bytes_per_block = ${totalDeviceBlocksPerReq} × ${formatExactBytes(strideBytes)} = ${formatByteSize(totalDeviceBytesPerReq)}`

  const paddedCols = deviceColumns.filter(c => c.padBytes > 0)
  const totalPadTooltip =
    paddedCols.length > 0
      ? `total_pad = Σ(blocks_per_request × pad_bytes)\n= ${paddedCols
          .map(c => `${c.blocksPerRequest} × ${formatExactBytes(c.padBytes)} (${c.shortLabel})`)
          .join(' + ')}\n= ${formatByteSize(totalPadBytesPerReq)}\n` +
        `pad_ratio = ${formatByteSize(totalPadBytesPerReq)} / ${formatByteSize(totalDeviceBytesPerReq)} = ${totalPadPct.toFixed(1)}%`
      : `所有设备分组有效载荷均等于 bytes_per_block = ${formatExactBytes(strideBytes)}，步长 PAD = 0 B`

  const layoutSections: KvLayoutSection[] = []
  const ratioLabel = formatMixRatio(kdaLayers, attnLayers)
  if (mode === 'paged') {
    layoutSections.push({
      id: 'gqa',
      title: `GQA 全注意力（${attnLayers} 层）`,
      accentColor: '#2d62c6',
      columns: deviceColumns,
    })
  } else if (mode === 'glm53') {
    layoutSections.push({
      id: 'mla',
      title: `MLA + IndexShare 共享组（${attnLayers} 层 MLA + ${indexerLayers} 层 Indexer）`,
      accentColor: '#2d62c6',
      columns: deviceColumns,
    })
  } else if (mode === 'glm53_c8_hisparse') {
    const activeIdxLayers = Math.max(1, indexerLayers)
    const isC8 = dtype === 'fp8'
    const hisparseCols = deviceColumns.filter(c => c.id.startsWith('resident') || c.id.startsWith('hot'))
    const idxCols = deviceColumns.filter(c => c.id === 'indexer')
    if (hisparseCols.length > 0 || hostColumn) {
      layoutSections.push({
        id: 'hisparse',
        title: isC8
          ? `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 8-bit C8 含 RoPE，656 B/token）`
          : `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 16-bit BF16，1152 B/token）`,
        accentColor: '#008368',
        columns: hisparseCols,
        hostColumn,
        hostFormula,
      })
    }
    if (idxCols.length > 0) {
      layoutSections.push({
        id: 'mla_indexer',
        title: `Sparse MLA 索引缓存（IndexShare SFA Indexer，${activeIdxLayers} 层逐 Token，常驻 NPU）`,
        accentColor: '#6d3fb3',
        columns: idxCols,
      })
    }
  } else if (mode === 'glm53_flash') {
    const mlaCols = deviceColumns.filter(c => c.id === 'mla-kpool' || c.id === 'kpool-tail')
    const kdaCols = deviceColumns.filter(c => c.id.startsWith('kda-state'))
    if (mlaCols.length > 0) {
      layoutSections.push({
        id: 'mla',
        title: `Sparse MLA（NoPE + KPool Indexer，${attnLayers} 层）`,
        accentColor: '#2d62c6',
        columns: mlaCols,
      })
    }
    if (kdaCols.length > 0) {
      layoutSections.push({
        id: 'kda',
        title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，O(1) 定长）`,
        accentColor: '#b26219',
        columns: kdaCols,
      })
    }
  } else {
    const hisparseCols = deviceColumns.filter(c => c.id.startsWith('resident') || c.id.startsWith('hot'))
    const idxCols = deviceColumns.filter(c => c.id === 'indexer' || c.id === 'kpool-tail')
    const kdaCols = deviceColumns.filter(c => c.id.startsWith('kda-state'))
    if (hisparseCols.length > 0 || hostColumn) {
      layoutSections.push({
        id: 'hisparse',
        title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 NoPE C8）`,
        accentColor: '#008368',
        columns: hisparseCols,
        hostColumn,
        hostFormula,
      })
    }
    if (idxCols.length > 0) {
      layoutSections.push({
        id: 'mla_indexer',
        title: `Sparse MLA 索引与尾缓存（KPool Indexer，${attnLayers} 层，常驻 NPU）`,
        accentColor: '#6d3fb3',
        columns: idxCols,
      })
    }
    if (kdaCols.length > 0) {
      layoutSections.push({
        id: 'kda',
        title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，常驻 NPU 动态装箱）`,
        accentColor: '#b26219',
        columns: kdaCols,
      })
    }
  }

  const requests: ManagedRequest[] = [
    {
      id: 'A',
      label: '请求 A',
      tokens: contextLen,
      tokensTooltip: `取自全局输入 num_tokens = ${contextLen}\nblocks_per_request = ⌈${contextLen} / ${blockSize}⌉ = ${totalLogicalBlocksA}`,
      totalLogicalBlocks: totalLogicalBlocksA,
      omittedMiddleBlocks: sampleA.omitted,
      tables: reqATables,
    },
    {
      id: 'B',
      label: '请求 B',
      tokens: reqBTokens,
      tokensTooltip: `示例短请求（取约 0.75 × num_tokens 且末块留半块以演示非满尾块）：\nnum_tokens_B = ${totalLogicalBlocksB} × ${blockSize} − ⌊${blockSize} / 2⌋ = ${reqBTokens}\nblocks_per_request = ⌈${reqBTokens} / ${blockSize}⌉ = ${totalLogicalBlocksB}`,
      totalLogicalBlocks: totalLogicalBlocksB,
      omittedMiddleBlocks: sampleB.omitted,
      tables: reqBTables,
    },
  ]

  return {
    mode,
    hisparseProfile,
    contextLen,
    blockSize,
    indexerBlockSize,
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
    compressedRowsPerBlock,
    strideBytes,
    logicalBlocksFormula,
    numStatesFormula,
    numStatesTooltip,
    indexerMergeFormula,
    indexerMergeTooltip,
    strideFormulaSymbolic,
    strideFormulaNumeric,
    layersPerGroupFormula,
    layersPerGroupTooltip,
    padFormula,
    hostFormula,
    hostFormulaTooltip,
    totalDeviceBlocksTooltip,
    totalPadTooltip,
    deviceColumns,
    hostColumn,
    layoutSections,
    requests,
    physicalBlocks,
    hostBlocks,
    freeQueueIds,
    totalDeviceBlocksPerReq,
    totalDeviceBytesPerReq,
    totalPadBytesPerReq,
    padPercent: totalPadPct,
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
