import type { KVCacheLayoutSpec } from '../core/kvCacheLayout.ts'
import {
  INDEXER_FORMAT_SPECS,
  formatByteSize,
  type KvManagerMode,
  type KvManagerSnapshot,
} from './kvManagerModel.ts'
import { QUANT_FLASH_MLA_SUPPORTED_Q_HEADS } from './kvParallelism.ts'

export type ComponentPackingId = 'block_planar' | 'page_local' | 'token_interleaved'

export interface ComponentPart {
  id: string
  label: string
  dtypeLabel: string
  /** Optional short badge shown inside page_local cells (e.g. `PA_NZ 5D`, `PA_NZ 6D`). */
  subBadge?: string
  /** Bytes per (head, token/state) slot. */
  rowBytes: number
  /** Bytes inside one kernel page (heads * tokenSlots * rowBytes). */
  pageBytes: number
  color: string
  tip: string
}

export interface ComponentPackingChoice {
  id: ComponentPackingId
  label: string
  codeTag: string
  allowed: boolean
  active: boolean
  disabledReason: string | null
  tip: string
}

export interface StaticWeightScaleSpec {
  scopeLabel: string
  items: { label: string; bytesLabel: string }[]
  tip: string
}

export interface KvConstraintFixPatch {
  realBlockSize?: number
  realHeadDim?: number
  realGqaKvHeads?: number
  realQHeads?: number
}

export interface KvConstraintItem {
  id: string
  severity: 'warning' | 'info'
  label: string
  detail: string
  sourceRef: string
  fix?: {
    buttonLabel: string
    patch: KvConstraintFixPatch
  }
}

export interface SpecViewDetail {
  id: string
  label: string
  color: string
  layers: number
  heads: number
  tokenSlots: number
  contentBytes: number
  /** Bytes of 1 single-layer kernel page (`heads * tokenSlots * contentBytes`). */
  pageBytes: number
  /** Bytes of all `layers` in 1 logical block (`layers * fullPageBytes`). */
  regionBytes: number
  /** Byte offset of this `KVCacheTensor` view inside the Slab (BL*) or HBM pool (LB*). */
  offsetBytes: number
  layerStrideBytes: number
  blockStrideBytes: number
  /** Whether this view contains multiple distinct byte components (e.g. Key + Scale, NoPE + RoPE). */
  hasMultipleParts: boolean
  parts: ComponentPart[]
  /** Intra-Kernel-Block continuous packing options (`page_local`, `token_interleaved`) when `contiguous_cache_components = False`. */
  intraBlockChoices: ComponentPackingChoice[]
  activePacking: ComponentPackingId
  contiguousComponents: boolean
  canSetContiguousTrue: boolean
  contiguousTrueReason: string | null
  canSetContiguousFalse: boolean
  contiguousFalseReason: string | null
  /** Alignment requirement for the 2nd component's offset (e.g. 4 B for FP32 scale, 2 B for FP16). */
  scaleAlignmentBytes: number
  /** Number of consecutive kernel pages per logical manager block (`block_size / kernel_block_size`). */
  subBlocksPerLogicalPage: number
  viewFormula: string
  viewNumeric: string
  /** Ascend attention kernel cache layout contract (`PA_NZ` fractal vs `PA_BSND`/`PA_BNSD` ND). */
  cacheMode: 'PA_NZ' | 'PA_BSND' | 'PA_BNSD' | 'ND'
  cacheModeTip: string
  /** Compact inline byte-sum breakdown for the 5D axis chip (e.g. `512+128+16=656 B`). */
  contentFormulaInline: string
  /** Full symbolic + substituted derivation of `C (content_bytes)` for hover tooltips. */
  contentFormulaTip: string
  /** Optional static scale stored on layer weights outside KV Cache (HIF8 / FP8 per-tensor / INT8 V descale). */
  staticWeightScale: StaticWeightScaleSpec | null
  /** Optional concise 1-line note explaining why dynamic-scale MLA rows stay fused instead of splitting planes. */
  packingNote: string | null
}

type SpecComponentKind =
  | 'indexer_quant'
  | 'indexer_c4'
  | 'indexer_bf16'
  | 'c8_main_rope'
  | 'c8_main_nope'
  | 'tq4_main_rope'
  | 'tq4_main_nope'
  | 'mla_hif8'
  | 'mla_nope_rope'
  | 'mla_nope_only'
  | 'gqa_kv'
  | 'gqa_int8_c8'
  | 'gqa_c8_mxfp'
  | 'kda_state'
  | 'tail_ring'

type DeviceRegion = KvManagerSnapshot['deviceColumns'][number]['regions'][number]

export function classifyRegionKind(
  region: DeviceRegion,
  contentBytes: number,
  snap: KvManagerSnapshot,
): SpecComponentKind {
  if (region.id === 'full-attn' || region.id === 'gqa') {
    if (snap.mainKvFormat === 'int8_c8') return 'gqa_int8_c8'
    if (snap.mainKvFormat === 'c8_mxfp') return 'gqa_c8_mxfp'
    return 'gqa_kv'
  }
  if (region.id.startsWith('kda-state')) return 'kda_state'
  if (region.id === 'kpool-tail') return 'tail_ring'
  if (region.id === 'glm53-indexer' || region.id === 'flash-kpool' || region.id.startsWith('indexer')) {
    if (snap.indexerFormat === 'bf16' || contentBytes === 256) return 'indexer_bf16'
    if (snap.indexerFormat === 'mxfp4_e8m0' || contentBytes === 68) return 'indexer_c4'
    return 'indexer_quant'
  }
  if (contentBytes === 386) return 'tq4_main_rope'
  if (contentBytes === 258) return 'tq4_main_nope'
  if (contentBytes === 656) return 'c8_main_rope'
  if (contentBytes === 528) return 'c8_main_nope'
  if (region.id === 'flash-mla') return 'mla_nope_only'
  if (snap.mainKvFormat === 'hif8') return 'mla_hif8'
  return 'mla_nope_rope'
}

function buildMlaParts(
  kind: 'c8_main_rope' | 'c8_main_nope' | 'tq4_main_rope' | 'tq4_main_nope' | 'mla_hif8' | 'mla_nope_rope',
  slots: number,
  contentBytes: number,
): { parts: ComponentPart[]; scaleAlignmentBytes: number } {
  if (kind === 'c8_main_rope' || kind === 'c8_main_nope') {
    const parts: ComponentPart[] = [
      {
        id: 'nope',
        label: 'NoPE',
        dtypeLabel: '8-bit (512 B)',
        rowBytes: 512,
        pageBytes: slots * 512,
        color: '#2d62c6',
        tip: 'kv_lora_rank = 512 维 8-bit 量化潜向量（INT8 / FP8 E4M3），每 token 512 B（4 × 128-dim tile）',
      },
    ]
    if (kind === 'c8_main_rope') {
      parts.push({
        id: 'rope',
        label: 'RoPE',
        dtypeLabel: 'BF16 (128 B)',
        rowBytes: 128,
        pageBytes: slots * 128,
        color: '#2d62c6',
        tip: 'qk_rope_head_dim = 64 维 BF16 解耦 RoPE（不量化），每 token 64 × 2 = 128 B',
      })
    }
    parts.push({
      id: 'scale',
      label: '4×Scale',
      dtypeLabel: 'FP32 (16 B)',
      rowBytes: 16,
      pageBytes: slots * 16,
      color: '#2d62c6',
      tip: '每 128 维 NoPE 对应 1 个 FP32 tile scale：512 / 128 = 4 个 FP32 = 16 B（vllm_ascend/hisparse/c8.py::pack_c8_components）',
    })
    return { parts, scaleAlignmentBytes: 4 }
  }

  if (kind === 'tq4_main_rope' || kind === 'tq4_main_nope') {
    const parts: ComponentPart[] = [
      {
        id: 'nope',
        label: 'NoPE',
        dtypeLabel: 'INT4 (256 B)',
        rowBytes: 256,
        pageBytes: slots * 256,
        color: '#2d62c6',
        tip: 'TurboQuant 4-bit（vllm_ascend/attention/utils.py::get_tq_fused_slot_bytes）：\nkv_lora_rank = 512 维 INT4 打包（每字节 2 个 4-bit 值），每 token 仅占 256 B',
      },
    ]
    if (kind === 'tq4_main_rope') {
      parts.push({
        id: 'rope',
        label: 'RoPE',
        dtypeLabel: 'BF16 (128 B)',
        rowBytes: 128,
        pageBytes: slots * 128,
        color: '#2d62c6',
        tip: 'qk_rope_head_dim = 64 维 BF16 解耦 RoPE（不量化），每 token 64 × 2 = 128 B',
      })
    }
    parts.push({
      id: 'scale',
      label: 'Scale',
      dtypeLabel: 'FP16 (2 B)',
      rowBytes: 2,
      pageBytes: slots * 2,
      color: '#2d62c6',
      tip: `TurboQuant 每 token 1 个 FP16 scale（2 B），紧接行尾构成 ${kind === 'tq4_main_rope' ? 386 : 258} B 致密行`,
    })
    return { parts, scaleAlignmentBytes: 2 }
  }

  if (kind === 'mla_hif8') {
    return {
      scaleAlignmentBytes: 1,
      parts: [
        {
          id: 'nope',
          label: 'NoPE',
          dtypeLabel: 'HIF8 (512 B)',
          rowBytes: 512,
          pageBytes: slots * 512,
          color: '#2d62c6',
          tip: 'cache_sparse_sfa_hif8：kv_lora_rank = 512 × 1 B = 512 B（HIF8 量化，静态 per-tensor scale 存权重上，不进 KV Cache）',
        },
        {
          id: 'rope',
          label: 'RoPE',
          dtypeLabel: 'HIF8 (64 B)',
          rowBytes: 64,
          pageBytes: slots * 64,
          color: '#2d62c6',
          tip: 'cache_sparse_sfa_hif8：qk_rope_head_dim = 64 × 1 B = 64 B（静态 per-tensor scale，不进 KV Cache）',
        },
      ],
    }
  }

  const dtypeSize = contentBytes >= 1152 ? 2 : 1
  const dtypeName = dtypeSize === 2 ? 'BF16' : 'FP8'
  const nopeRow = 512 * dtypeSize
  const ropeRow = Math.max(1, contentBytes - nopeRow)
  return {
    scaleAlignmentBytes: dtypeSize,
    parts: [
      {
        id: 'nope',
        label: 'NoPE',
        dtypeLabel: `${dtypeName} (${nopeRow} B)`,
        rowBytes: nopeRow,
        pageBytes: slots * nopeRow,
        color: '#2d62c6',
        tip: `kv_lora_rank = 512 × ${dtypeSize} B = ${nopeRow} B（低秩潜向量，MLA 主体）`,
      },
      {
        id: 'rope',
        label: 'RoPE',
        dtypeLabel: `${dtypeName} (${ropeRow} B)`,
        rowBytes: ropeRow,
        pageBytes: slots * ropeRow,
        color: '#2d62c6',
        tip: `qk_rope_head_dim = 64 × ${dtypeSize} B = ${ropeRow} B（解耦位置编码尾）`,
      },
    ],
  }
}

function buildGqaParts(
  kind: 'gqa_kv' | 'gqa_int8_c8' | 'gqa_c8_mxfp',
  heads: number,
  tokenSlots: number,
  contentBytes: number,
  snap: KvManagerSnapshot,
): { parts: ComponentPart[]; scaleAlignmentBytes: number } {
  const slots = Math.max(1, heads * tokenSlots)
  const headDim = snap.headDim

  if (kind === 'gqa_int8_c8') {
    const nzCount = Math.max(1, Math.floor(headDim / 32))
    return {
      scaleAlignmentBytes: 4,
      parts: [
        {
          id: 'k_nz',
          label: 'K',
          dtypeLabel: `INT8 (${headDim} B)`,
          subBadge: 'PA_NZ 5D',
          rowBytes: headDim,
          pageBytes: slots * headDim,
          color: '#2d62c6',
          tip: `attention_int8_gqa.py（QFA INT8 PA_NZ）：\nK Cache 5D 分形 [B, H=${heads}, D/32=${nzCount}, N=${tokenSlots}, 32]（INT8），点此放大看 ND → PA_NZ 排布`,
        },
        {
          id: 'k_scale',
          label: 'K_descale',
          dtypeLabel: 'FP32 (4 B)',
          subBadge: 'ND 4D',
          rowBytes: 4,
          pageBytes: slots * 4,
          color: '#2d62c6',
          tip: `动态 K_descale [B, H=${heads}, N=${tokenSlots}, 1]：每 (head, token) 1 个 FP32（4 B），位于 packet 中段 [K | K_descale | V]`,
        },
        {
          id: 'v_nz',
          label: 'V',
          dtypeLabel: `INT8 (${headDim} B)`,
          subBadge: 'PA_NZ 5D',
          rowBytes: headDim,
          pageBytes: slots * headDim,
          color: '#2d62c6',
          tip: `attention_int8_gqa.py（QFA INT8 PA_NZ）：\nV Cache 5D 分形 [B, H=${heads}, D/32=${nzCount}, N=${tokenSlots}, 32]（INT8，使用静态 per-head descale），点此放大看 ND → PA_NZ 排布`,
        },
      ],
    }
  }

  if (kind === 'gqa_c8_mxfp') {
    const scaleRow = Math.max(1, Math.round(headDim / 32))
    const nzCount = Math.max(1, Math.floor(headDim / 32))
    return {
      scaleAlignmentBytes: 1,
      parts: [
        {
          id: 'k_mxfp',
          label: 'K',
          dtypeLabel: `FP8 (${headDim} B)`,
          subBadge: 'PA_NZ 5D',
          rowBytes: headDim,
          pageBytes: slots * headDim,
          color: '#2d62c6',
          tip: `attention_c8_mxfp.py（QFA PA_NZ）：\nK Cache 5D 分形 [B, H=${heads}, D/32=${nzCount}, N=${tokenSlots}, 32]（FP8 E4M3），点此放大看 NZ 切块`,
        },
        {
          id: 'k_scale_mxfp',
          label: 'K_scale',
          dtypeLabel: `E8M0 (${scaleRow} B)`,
          subBadge: 'PA_NZ 6D',
          rowBytes: scaleRow,
          pageBytes: slots * scaleRow,
          color: '#2d62c6',
          tip: `K_scale 6D PA_NZ [B, H=${heads}, N/16=${Math.max(1, Math.floor(tokenSlots / 16))}, D/64=${Math.max(1, Math.floor(headDim / 64))}, 16, 2]：\n沿 head_dim 每 32 维 1 个 E8M0（1 B），末尾 2 为奇偶 32 维配对`,
        },
        {
          id: 'v_mxfp',
          label: 'V',
          dtypeLabel: `FP8 (${headDim} B)`,
          subBadge: 'PA_NZ 5D',
          rowBytes: headDim,
          pageBytes: slots * headDim,
          color: '#2d62c6',
          tip: `V Cache 5D 分形 [B, H=${heads}, D/32=${nzCount}, N=${tokenSlots}, 32]（FP8 E4M3），点此放大看 NZ 切块`,
        },
        {
          id: 'v_scale_mxfp',
          label: 'V_scale',
          dtypeLabel: `E8M0 (${scaleRow} B)`,
          subBadge: 'PA_NZ 6D',
          rowBytes: scaleRow,
          pageBytes: slots * scaleRow,
          color: '#2d62c6',
          tip:
            `V_scale 6D PA_NZ [B, H=${heads}, D/16=${Math.max(1, Math.floor(headDim / 16))}, N/64=${Math.max(1, Math.floor(tokenSlots / 64))}, 16, 2]：\n` +
            '由层权重静态 per-channel E8M0（layer.v_cache_scale）经 MXFPVScale.bind 广播预填进第 4 段 KV Cache，沿 token 维每 32 token 配对奇偶 E8M0',
        },
      ],
    }
  }

  const half = Math.max(1, Math.round(contentBytes / 2))
  const isFp8 = snap.mainKvFormat === 'fp8_per_tensor'
  const dtypeName = isFp8 ? 'FP8' : 'BF16'
  const staticScaleNote = isFp8 ? '（FP8_PER_TENSOR 静态标量 scale 存权重上，不进 KV Cache）' : ''
  return {
    scaleAlignmentBytes: isFp8 ? 1 : 2,
    parts: [
      {
        id: 'k',
        label: 'Key',
        dtypeLabel: `${dtypeName} (${half} B)`,
        rowBytes: half,
        pageBytes: slots * half,
        color: '#2d62c6',
        tip: `K Cache：head_size × dtype_size = ${half} B，整页 ${heads} 头 × ${tokenSlots} 槽 = ${formatByteSize(slots * half)}${staticScaleNote}`,
      },
      {
        id: 'v',
        label: 'Value',
        dtypeLabel: `${dtypeName} (${contentBytes - half} B)`,
        rowBytes: contentBytes - half,
        pageBytes: slots * (contentBytes - half),
        color: '#2d62c6',
        tip: `V Cache：head_size × dtype_size = ${contentBytes - half} B，整页 ${heads} 头 × ${tokenSlots} 槽 = ${formatByteSize(slots * (contentBytes - half))}${staticScaleNote}`,
      },
    ],
  }
}

function buildSingleComponentPart(
  kind: 'indexer_bf16' | 'mla_nope_only' | 'tail_ring',
  slots: number,
  contentBytes: number,
  snap: KvManagerSnapshot,
): { parts: ComponentPart[]; scaleAlignmentBytes: number } {
  const isHif8Nope = kind === 'mla_nope_only' && snap.mainKvFormat === 'hif8'
  const dtypeLabel =
    kind === 'tail_ring'
      ? `FP32 (${contentBytes} B)`
      : kind === 'indexer_bf16'
        ? `BF16 (${contentBytes} B)`
        : isHif8Nope
          ? `HIF8 (${contentBytes} B)`
          : `${snap.dtype.toUpperCase()} (${contentBytes} B)`
  const label = kind === 'tail_ring' ? 'Tail Ring' : kind === 'indexer_bf16' ? 'Key（未量化）' : 'NoPE Latent'
  const scaleAlignmentBytes =
    kind === 'indexer_bf16' ? INDEXER_FORMAT_SPECS.bf16.scaleAlignBytes : isHif8Nope ? 1 : 4
  return {
    scaleAlignmentBytes,
    parts: [
      {
        id: 'single',
        label,
        dtypeLabel,
        rowBytes: contentBytes,
        pageBytes: slots * contentBytes,
        color: kind === 'tail_ring' ? '#0e7490' : '#2d62c6',
        tip: isHif8Nope
          ? `cache_sparse_sfa_hif8 NoPE MLA（静态 per-tensor scale 存权重上，scale_dim = 0），每 token 连续占 ${contentBytes} B`
          : `单组件张量（无独立量化 scale，scale_dim = 0），每槽连续占 ${contentBytes} B`,
      },
    ],
  }
}

function buildIndexerQuantParts(
  kind: 'indexer_quant' | 'indexer_c4',
  slots: number,
  contentBytes: number,
  snap: KvManagerSnapshot,
): { parts: ComponentPart[]; scaleAlignmentBytes: number } {
  if (kind === 'indexer_c4') {
    const spec = INDEXER_FORMAT_SPECS.mxfp4_e8m0
    return {
      scaleAlignmentBytes: spec.scaleAlignBytes,
      parts: [
        {
          id: 'key',
          label: 'Key',
          dtypeLabel: 'FP4x2 (64 B)',
          rowBytes: spec.keyBytes,
          pageBytes: slots * spec.keyBytes,
          color: '#2d62c6',
          tip:
            `索引键（cache_sparse_li_c4=True，indexer.py:331,421）：\n` +
            `index_head_dim = 128 按 FP4x2 uint8 打包为 head_dim / 2 = 64 B/token，整页共 ${formatByteSize(slots * spec.keyBytes)}；仅 A5 硬件支持，HiSparse 不支持 C4`,
        },
        {
          id: 'scale',
          label: 'Scale',
          dtypeLabel: '4×E8M0 [2, 2] (4 B)',
          rowBytes: spec.scaleBytes,
          pageBytes: slots * spec.scaleBytes,
          color: '#2d62c6',
          tip:
            `量化 Scale（indexer.py:331 & attn_utils.py:1657）：\n` +
            `每 token 4×E8M0 共 4 B（每 32 维 1 个 E8M0，重排为 [..., 2, 2]），整页共 ${formatByteSize(slots * spec.scaleBytes)}；cache_sparse_li_c4=True 仅 A5 支持，HiSparse (hisparse/binding.py:289) 不支持 C4`,
        },
      ],
    }
  }

  const isInt8 = snap.indexerFormat === 'int8_fp16' || contentBytes === INDEXER_FORMAT_SPECS.int8_fp16.rowBytes
  const spec = isInt8 ? INDEXER_FORMAT_SPECS.int8_fp16 : INDEXER_FORMAT_SPECS.fp8_fp32
  return {
    scaleAlignmentBytes: spec.scaleAlignBytes,
    parts: [
      {
        id: 'key',
        label: 'Key',
        dtypeLabel: `${spec.keyDtypeLabel} (${spec.keyBytes} B)`,
        rowBytes: spec.keyBytes,
        pageBytes: slots * spec.keyBytes,
        color: '#2d62c6',
        tip: `索引键：index_head_dim = 128，每 token 占 ${spec.keyBytes} B（${spec.keyDtypeLabel}），整页共 ${formatByteSize(slots * spec.keyBytes)}`,
      },
      {
        id: 'scale',
        label: 'Scale',
        dtypeLabel: `${spec.scaleDtypeLabel} (${spec.scaleBytes} B)`,
        rowBytes: spec.scaleBytes,
        pageBytes: slots * spec.scaleBytes,
        color: '#2d62c6',
        tip:
          `量化 Scale：每 token 1 个 ${spec.scaleDtypeLabel}（${spec.scaleBytes} B），整页共 ${formatByteSize(slots * spec.scaleBytes)}\n` +
          'vllm_ascend Indexer 合法格式（indexer.py, hisparse/binding.py）：\n' +
          '• A5 / 950DT FP8+FP32: 128 B Key + 4 B FP32 Scale (132 B)\n' +
          '• A2 / A3 INT8+FP16: 128 B Key + 2 B FP16 Scale (130 B)\n' +
          '• A5 MXFP4+E8M0: 64 B FP4x2 Key + 4 B 4×E8M0 Scale (68 B，非 HiSparse)',
      },
    ],
  }
}

export function buildPartsForKind(args: {
  kind: SpecComponentKind
  heads: number
  tokenSlots: number
  contentBytes: number
  snap: KvManagerSnapshot
}): { parts: ComponentPart[]; scaleAlignmentBytes: number } {
  const { kind, heads, tokenSlots, contentBytes, snap } = args
  const slots = Math.max(1, heads * tokenSlots)

  if (kind === 'indexer_quant' || kind === 'indexer_c4') {
    return buildIndexerQuantParts(kind, slots, contentBytes, snap)
  }

  if (
    kind === 'c8_main_rope' ||
    kind === 'c8_main_nope' ||
    kind === 'tq4_main_rope' ||
    kind === 'tq4_main_nope' ||
    kind === 'mla_hif8' ||
    kind === 'mla_nope_rope'
  ) {
    return buildMlaParts(kind, slots, contentBytes)
  }

  if (kind === 'gqa_kv' || kind === 'gqa_int8_c8' || kind === 'gqa_c8_mxfp') {
    return buildGqaParts(kind, heads, tokenSlots, contentBytes, snap)
  }

  if (kind === 'kda_state') {
    const d = snap.headDim
    const recurrentRow = Math.min(contentBytes, d * d * 4)
    const convRow = Math.max(0, contentBytes - recurrentRow)
    const parts: ComponentPart[] = [
      {
        id: 'recurrent',
        label: 'recurrent_state',
        dtypeLabel: `FP32 (${formatByteSize(recurrentRow)})`,
        rowBytes: recurrentRow,
        pageBytes: heads * recurrentRow,
        color: '#b26219',
        tip: `FP32 线性注意力递推状态矩阵 S_t（每头 ${formatByteSize(recurrentRow)}，共 ${heads} 本地头）`,
      },
    ]
    if (convRow > 0) {
      parts.push({
        id: 'conv',
        label: 'conv_state',
        dtypeLabel: `BF16 (${formatByteSize(convRow)})`,
        rowBytes: convRow,
        pageBytes: heads * convRow,
        color: '#0e7490',
        tip: `BF16 Q/K/V 三路短卷积窗口历史（conv_kernel_size - 1 = 3 步，每头 ${formatByteSize(convRow)}）`,
      })
    }
    return { parts, scaleAlignmentBytes: 4 }
  }

  return buildSingleComponentPart(kind, slots, contentBytes, snap)
}

function getBlockPlanarDisableReason(
  kind: SpecComponentKind,
  layout: KVCacheLayoutSpec,
  isHiSparseMode: boolean,
  hasPad: boolean,
  mode: KvManagerMode,
  regionId: string,
): string | null {
  if (kind === 'tq4_main_rope' || kind === 'tq4_main_nope') {
    return 'TurboQuant 4-bit 主缓存须按 Token 打包成 386 B / 258 B 密排行（get_tq_fused_slot_bytes），不拆跨块平面'
  }
  if (kind === 'c8_main_rope' || kind === 'c8_main_nope') {
    return 'C8 主缓存须按 Token 打包成 656 B / 528 B 密排行（c8_storage_view），不拆跨块平面'
  }
  if (kind === 'gqa_int8_c8') {
    return 'attention_int8_gqa.py::AscendQFA3Int8Impl 按单页 packet [K(PA_NZ) | K_descale(FP32) | V(PA_NZ)] 共享 block_stride，requires_contiguous_pa_kv_cache 排除了 QFA INT8，不使用跨块连续平面'
  }
  if (kind === 'gqa_c8_mxfp') {
    return 'attention_c8_mxfp.py::mxfp_paged_cache_views 按单页 packet [K | K_scale | V | V_scale] 共享 block_stride，不使用跨块连续平面'
  }
  if (kind === 'kda_state') {
    return 'MambaSpec / KDA 按每物理块内分段保存 (recurrent_state, conv_state)，不使用跨块平面'
  }
  if (regionId === 'flash-kpool') {
    return 'AscendIndexerKPoolBackend (indexer_kpool.py) 不支持 contiguous_cache_components=True，KPool Indexer 始终按单页 page_local 分段存放 (Key, Scale)'
  }
  if (mode === 'kimi_k31') {
    return 'paired_sfa_cache.py:139-144 将 Kimi K3.1 的 MLA 与 Indexer 均强制设为 contiguous_cache_components=False，不使用跨块连续平面'
  }
  if (isHiSparseMode) {
    return 'HiSparse 设备池采用 BL* 共享 Slab 与 _quantized_indexer_views，禁止跨块连续平面'
  }
  if (!layout.isLayerCompact) {
    return `${layout.name} 为 B 最外层（块间夹着其他层），无法形成跨块连续平面，attn_utils.py::_can_use_unified_kv_cache 禁止 contiguous_cache_components=True`
  }
  if (!layout.isBlockCompact) {
    return `${layout.name} 非 block_compact，不支持跨块连续组件平面`
  }
  if (hasPad) {
    return '当前组含尾部 Padding（block_stride ≠ page_size_bytes），create_kv_cache_runtime_views 禁止跨块平面'
  }
  return null
}

function getPageLocalDisableReason(kind: SpecComponentKind, layout: KVCacheLayoutSpec): string | null {
  if (kind === 'tq4_main_rope' || kind === 'tq4_main_nope') {
    return 'TurboQuant 4-bit 主缓存按单 Token 打包 [NoPE INT4 | RoPE BF16 | FP16 Scale] 连续行（get_tq_fused_slot_bytes）'
  }
  if (kind === 'c8_main_rope' || kind === 'c8_main_nope') {
    return 'C8 主缓存须按单 Token 整行搬运（Top-K 稀疏 Gather + Host→NPU 回填），须用逐 Token 打包（pack_c8_components）'
  }
  if (!layout.isBlockCompact) {
    return `${layout.name} 将 H 拆出块外（is_block_compact=False），无法在单页内连续分段`
  }
  return null
}

function getTokenInterleavedDisableReason(kind: SpecComponentKind): string | null {
  if (kind === 'indexer_quant' || kind === 'indexer_c4') {
    return 'Ascend npu_lightning_indexer 与 store_indexer_key_scale 接收分离的 (key, key_scale) 视图，不支持逐 Token 交错 [K0 S0 | K1 S1]'
  }
  if (kind === 'kda_state') {
    return 'KDA 状态为整矩阵 recurrent_state 与短卷积 conv_state，不按 Token 交错'
  }
  if (kind === 'gqa_c8_mxfp') {
    return 'C8_MXFP QFA 算子接收页内 4 段 PA_NZ packet [K | K_scale | V | V_scale]，不按 Token 交错'
  }
  if (kind === 'gqa_int8_c8') {
    return 'Ascend QFA INT8 算子接收分离的 (K PA_NZ, K_descale, V PA_NZ) 视图，不按 Token 交错'
  }
  if (kind === 'gqa_kv') {
    return 'Ascend PagedAttention 算子接收独立的 (key_cache, value_cache) 张量，不按 Token 交错'
  }
  return null
}

function resolvePackingMetadata(kind: SpecComponentKind): {
  pageLocalCodeTag: string
  pageLocalTip: string
  tokenCodeTag: string
  tokenTip: string
} {
  const isC8Main = kind === 'c8_main_rope' || kind === 'c8_main_nope'
  const isTq4Main = kind === 'tq4_main_rope' || kind === 'tq4_main_nope'
  const pageLocalCodeTag =
    kind === 'gqa_c8_mxfp'
      ? 'mxfp_paged_cache_views (PA_NZ)'
      : kind === 'gqa_int8_c8'
        ? 'qfa_int8_packet_shapes_and_dtypes (PA_NZ)'
        : 'contiguous_cache_components=False'
  const pageLocalTip =
    kind === 'gqa_c8_mxfp'
      ? 'attention_c8_mxfp.py::mxfp_paged_cache_views：\n单个 Kernel Block 内按 packet 顺序连续存放 [K | K_scale | V | V_scale] 4 段，各段内部使用 5D / 6D PA_NZ 分形排布'
      : kind === 'gqa_int8_c8'
        ? 'attention_int8_gqa.py::qfa_int8_packet_shapes_and_dtypes：\n单个 Kernel Block 内按 packet 顺序连续存放 [K(PA_NZ 5D) | K_descale(FP32) | V(PA_NZ 5D)] 3 段'
        : 'create_cache_component_views() / _quantized_indexer_views()：\n一个 Kernel Block 即一个 subpage，页内顺序连续存放各组件；通过 torch.as_strided 按 block_stride 跳步，兼容 BLHNC / BLNHC 与 HiSparse'
  const tokenCodeTag = isTq4Main
    ? 'get_tq_fused_slot_bytes'
    : isC8Main
      ? 'pack_c8_components'
      : 'mla_cache_layout="token_interleaved"'
  const tokenTip = isTq4Main
    ? 'vllm_ascend/attention/utils.py::get_tq_fused_slot_bytes：\n单 Token 焊成连续行 [NoPE INT4 (256 B) | RoPE BF16 (128 B) | FP16 Scale (2 B)]，1 次连续搬运读写'
    : isC8Main
      ? 'vllm_ascend/hisparse/c8.py::pack_c8_components：\n单 Token 焊成连续行 [NoPE | RoPE | 4×FP32 Scale]，稀疏 Gather 与 Host→NPU 回填 1 次连续 DMA 搬完'
      : 'mla_cache_layout="token_interleaved"（FlashMLA / Kimi）：\n每个 Token 紧贴存 [NoPE | RoPE]，单 Token 连续读写'
  return { pageLocalCodeTag, pageLocalTip, tokenCodeTag, tokenTip }
}

function pickDefaultPacking(
  kind: SpecComponentKind,
  blockPlanarAllowed: boolean,
  pageLocalAllowed: boolean,
): ComponentPackingId {
  if (kind === 'c8_main_rope' || kind === 'c8_main_nope' || kind === 'tq4_main_rope' || kind === 'tq4_main_nope') {
    return 'token_interleaved'
  }
  if (kind === 'gqa_c8_mxfp' || kind === 'gqa_int8_c8' || kind === 'kda_state') return 'page_local'
  if (blockPlanarAllowed) return 'block_planar'
  return pageLocalAllowed ? 'page_local' : 'token_interleaved'
}

export function buildPackingChoices(args: {
  kind: SpecComponentKind
  mode: KvManagerMode
  regionId: string
  layout: KVCacheLayoutSpec
  isHiSparseMode: boolean
  hasPad: boolean
  requestedPacking: ComponentPackingId | null
}): { choices: ComponentPackingChoice[]; activePacking: ComponentPackingId } {
  const { kind, mode, regionId, layout, isHiSparseMode, hasPad, requestedPacking } = args
  const isOpaqueRowPacked =
    kind === 'c8_main_rope' || kind === 'c8_main_nope' || kind === 'tq4_main_rope' || kind === 'tq4_main_nope'

  const blockPlanarReason = getBlockPlanarDisableReason(kind, layout, isHiSparseMode, hasPad, mode, regionId)
  const pageLocalReason = getPageLocalDisableReason(kind, layout)
  const tokenInterleavedReason = getTokenInterleavedDisableReason(kind)

  const blockPlanarAllowed = blockPlanarReason === null
  const pageLocalAllowed = pageLocalReason === null
  const tokenInterleavedAllowed =
    layout.isBlockCompact && (isOpaqueRowPacked || kind === 'mla_nope_rope' || kind === 'mla_hif8')

  const allowedSet = new Set<ComponentPackingId>()
  if (blockPlanarAllowed) allowedSet.add('block_planar')
  if (pageLocalAllowed) allowedSet.add('page_local')
  if (tokenInterleavedAllowed) allowedSet.add('token_interleaved')

  const activePacking =
    requestedPacking !== null && allowedSet.has(requestedPacking)
      ? requestedPacking
      : pickDefaultPacking(kind, blockPlanarAllowed, pageLocalAllowed)

  const { pageLocalCodeTag, pageLocalTip, tokenCodeTag, tokenTip } = resolvePackingMetadata(kind)
  const choices: ComponentPackingChoice[] = [
    {
      id: 'block_planar',
      label: 'contiguous_components',
      codeTag: 'contiguous_cache_components=True',
      allowed: blockPlanarAllowed,
      active: activePacking === 'block_planar',
      disabledReason: blockPlanarReason,
      tip:
        'create_contiguous_cache_component_views() / _allocate_sparse_c8_indexer_tensors()：\n' +
        '同层所有块的各组件分居独立连续平面，单个 Kernel Block 的组件在物理地址上不相邻；可合并 HCCL / Mooncake 注册，仅 L 外层无 Padding 可用',
    },
    {
      id: 'page_local',
      label: 'page_local',
      codeTag: pageLocalCodeTag,
      allowed: pageLocalAllowed,
      active: activePacking === 'page_local',
      disabledReason: pageLocalReason,
      tip: pageLocalTip,
    },
    {
      id: 'token_interleaved',
      label: 'token_interleaved',
      codeTag: tokenCodeTag,
      allowed: tokenInterleavedAllowed,
      active: activePacking === 'token_interleaved',
      disabledReason: tokenInterleavedReason ?? (layout.isBlockCompact ? null : `${layout.name} 非 block_compact`),
      tip: tokenTip,
    },
  ]

  return { choices, activePacking }
}

const STATIC_CONTENT_FORMULAS: Partial<Record<SpecComponentKind, { inline: string; tip: string }>> = {
  c8_main_rope: {
    inline: '512+128+16=656 B',
    tip:
      'C = kv_lora_rank × 1 + qk_rope_head_dim × 2 + (kv_lora_rank / 128) × 4\n' +
      '  = 512 × 1 + 64 × 2 + 4 × 4\n' +
      '  = 512 (8-bit NoPE) + 128 (BF16 RoPE) + 16 (4×FP32 Scale) = 656 B',
  },
  c8_main_nope: {
    inline: '512+16=528 B',
    tip:
      'C = kv_lora_rank × 1 + (kv_lora_rank / 128) × 4\n' +
      '  = 512 × 1 + 4 × 4\n' +
      '  = 512 (8-bit NoPE) + 16 (4×FP32 Scale) = 528 B',
  },
  tq4_main_rope: {
    inline: '256+128+2=386 B',
    tip:
      'C = kv_lora_rank / 2 + qk_rope_head_dim × 2 + 2\n' +
      '  = 512 / 2 + 64 × 2 + 2\n' +
      '  = 256 (INT4 NoPE) + 128 (BF16 RoPE) + 2 (FP16 Scale) = 386 B',
  },
  tq4_main_nope: {
    inline: '256+2=258 B',
    tip:
      'C = kv_lora_rank / 2 + 2\n' +
      '  = 512 / 2 + 2\n' +
      '  = 256 (INT4 NoPE) + 2 (FP16 Scale) = 258 B',
  },
  mla_hif8: {
    inline: '512+64=576 B',
    tip:
      'C = kv_lora_rank × 1 + qk_rope_head_dim × 1\n' +
      '  = 512 × 1 + 64 × 1\n' +
      '  = 512 (HIF8 NoPE) + 64 (HIF8 RoPE) = 576 B',
  },
  indexer_c4: {
    inline: '64+4=68 B',
    tip:
      'C = index_head_dim / 2 (FP4x2 uint8 Key) + 4 (4×E8M0 Scale [..., 2, 2])\n' +
      '  = 128 / 2 + 4\n' +
      '  = 64 (FP4x2 Key) + 4 (4×E8M0 Scale) = 68 B',
  },
  indexer_bf16: {
    inline: '128×2=256 B',
    tip: 'C = index_head_dim × 2 = 128 × 2 = 256 B (BF16 Key, scale_dim = 0)',
  },
  tail_ring: {
    inline: '128×4=512 B',
    tip: 'C = index_head_dim × 4 (FP32) = 128 × 4 = 512 B',
  },
}

function describeGqaOrKdaContentFormula(
  kind: 'gqa_int8_c8' | 'gqa_c8_mxfp' | 'gqa_kv' | 'kda_state',
  contentBytes: number,
  snap: KvManagerSnapshot,
): { inline: string; tip: string } {
  const d = snap.headDim
  if (kind === 'gqa_int8_c8') {
    return {
      inline: `${d}+4+${d}=${contentBytes} B`,
      tip:
        `C = head_size × 1 (INT8 K, PA_NZ) + 4 (FP32 K_descale) + head_size × 1 (INT8 V, PA_NZ)\n` +
        `  = ${d} + 4 + ${d} = ${contentBytes} B`,
    }
  }
  if (kind === 'gqa_c8_mxfp') {
    const s = Math.max(1, Math.round(d / 32))
    return {
      inline: `${d}+${s}+${d}+${s}=${contentBytes} B`,
      tip:
        `C = head_size (FP8 K) + head_size / 32 (E8M0 K_scale) + head_size (FP8 V) + head_size / 32 (E8M0 V_scale)\n` +
        `  = ${d} + ${s} + ${d} + ${s} = ${contentBytes} B`,
    }
  }
  if (kind === 'gqa_kv') {
    const dtypeSize = snap.mainKvFormat === 'fp8_per_tensor' ? 1 : 2
    const dtypeName = dtypeSize === 1 ? 'FP8' : 'BF16'
    const half = d * dtypeSize
    return {
      inline: `${half}+${half}=${contentBytes} B`,
      tip:
        `C = head_size × ${dtypeSize} (Key) + head_size × ${dtypeSize} (Value)\n` +
        `  = ${d} × ${dtypeSize} + ${d} × ${dtypeSize} = ${half} + ${half} = ${contentBytes} B (${dtypeName})`,
    }
  }
  const rec = d * d * 4
  const conv = 9 * d * 2
  return {
    inline: `${formatByteSize(rec)}+${formatByteSize(conv)}=${formatByteSize(contentBytes)}`,
    tip:
      `C = head_size² × 4 (FP32 recurrent_state) + 3 × (conv_kernel_size − 1) × head_size × 2 (BF16 conv_state)\n` +
      `  = ${d}² × 4 + 3 × 3 × ${d} × 2 = ${rec} + ${conv} = ${contentBytes} B (${formatByteSize(contentBytes)})`,
  }
}

export function describeContentBytesFormula(args: {
  kind: SpecComponentKind
  contentBytes: number
  snap: KvManagerSnapshot
}): { inline: string; tip: string } {
  const { kind, contentBytes, snap } = args
  const staticEntry = STATIC_CONTENT_FORMULAS[kind]
  if (staticEntry) return staticEntry

  if (kind === 'mla_nope_rope') {
    const dtypeSize = contentBytes >= 1152 ? 2 : 1
    const dtypeName = dtypeSize === 2 ? 'BF16' : 'FP8'
    const nope = 512 * dtypeSize
    const rope = Math.max(1, contentBytes - nope)
    return {
      inline: `${nope}+${rope}=${contentBytes} B`,
      tip:
        `C = kv_lora_rank × ${dtypeSize} + qk_rope_head_dim × ${dtypeSize}\n` +
        `  = 512 × ${dtypeSize} + 64 × ${dtypeSize}\n` +
        `  = ${nope} (${dtypeName} NoPE) + ${rope} (${dtypeName} RoPE) = ${contentBytes} B`,
    }
  }
  if (kind === 'mla_nope_only') {
    const dtypeSize = snap.mainKvFormat === 'hif8' || contentBytes === 512 ? 1 : 2
    const dtypeName = snap.mainKvFormat === 'hif8' ? 'HIF8' : dtypeSize === 2 ? 'BF16' : 'FP8'
    return {
      inline: `512×${dtypeSize}=${contentBytes} B`,
      tip: `C = kv_lora_rank × ${dtypeSize} = 512 × ${dtypeSize} = ${contentBytes} B (${dtypeName} NoPE, qk_rope_head_dim = 0)`,
    }
  }
  if (kind === 'indexer_quant') {
    const isInt8 = snap.indexerFormat === 'int8_fp16' || contentBytes === INDEXER_FORMAT_SPECS.int8_fp16.rowBytes
    const spec = isInt8 ? INDEXER_FORMAT_SPECS.int8_fp16 : INDEXER_FORMAT_SPECS.fp8_fp32
    return {
      inline: `${spec.keyBytes}+${spec.scaleBytes}=${spec.rowBytes} B`,
      tip:
        `C = index_head_dim × 1 + scale_bytes\n` +
        `  = ${spec.keyBytes} × 1 + ${spec.scaleBytes}\n` +
        `  = ${spec.keyBytes} (${spec.keyDtypeLabel} Key) + ${spec.scaleBytes} (${spec.scaleDtypeLabel} Scale) = ${spec.rowBytes} B`,
    }
  }
  return describeGqaOrKdaContentFormula(
    kind as 'gqa_int8_c8' | 'gqa_c8_mxfp' | 'gqa_kv' | 'kda_state',
    contentBytes,
    snap,
  )
}

export function resolveCacheMode(
  kind: SpecComponentKind,
  layout: KVCacheLayoutSpec,
): { cacheMode: SpecViewDetail['cacheMode']; cacheModeTip: string } {
  if (kind === 'gqa_int8_c8' || kind === 'gqa_c8_mxfp') {
    return {
      cacheMode: 'PA_NZ',
      cacheModeTip:
        'Ascend Cube 分形格式 PA_NZ（layout_kv="PA_NZ"）：\n' +
        '块内物理固定按 H 外层排布（get_runtime_shapes_and_dtypes 忽略外层 LBNHC / BLNHC 的 NHD 轴序）：\n' +
        '• K / V 5D 视图 [B, H, D/32, N, 32]：沿 head_dim 按 Cube 通道宽 C0 = 32 B 切块，每块连续存整条 [N, 32]，天然对齐 16×32 B Cube 搬运\n' +
        '• C8_MXFP Scale 6D 视图：K_scale [B, H, N/16, D/64, 16, 2] 与 V_scale [B, H, D/16, N/64, 16, 2]\n' +
        '点击下方 K / V 可放大对比 Logical ND 与 Physical PA_NZ。',
    }
  }
  if (kind === 'kda_state' || kind === 'tail_ring') {
    return {
      cacheMode: 'ND',
      cacheModeTip: '标准行优先 ND 连续张量（非分形 NZ，O(1) 状态或环形缓存直接按维顺序存放）',
    }
  }
  if (layout.innerOrderTag === 'HND') {
    return {
      cacheMode: 'PA_BNSD',
      cacheModeTip:
        'Ascend 标准 ND 格式 PA_BNSD（Head 优先）：\n每页内按 [H, N, D] 行优先存放，每个 token 的全部 D 维连续，不做 Cube 32 B 分形切块（非 NZ）。',
    }
  }
  return {
    cacheMode: 'PA_BSND',
    cacheModeTip:
      'Ascend 标准 ND 格式 PA_BSND（Token 优先）：\n每页内按 [N, H, D] 行优先存放，每个 token 的全部 D 维连续，不做 Cube 32 B 分形切块（非 NZ）。',
  }
}

export function resolveStaticScaleAndNote(
  kind: SpecComponentKind,
  heads: number,
  snap: KvManagerSnapshot,
): { staticWeightScale: StaticWeightScaleSpec | null; packingNote: string | null } {
  if (kind === 'mla_hif8' || (kind === 'mla_nope_only' && snap.mainKvFormat === 'hif8')) {
    return {
      staticWeightScale: {
        scopeLabel: 'Layer 权重（不占 KV Cache，per-tensor）',
        items: [{ label: 'kv_scale', bytesLabel: 'FP32, 4 B' }],
        tip: 'cache_sparse_sfa_hif8（quant_kscale）：\n整层共享 1 个静态 FP32 标量 scale，存在模型层权重上，不进入 KV Cache BlockPool',
      },
      packingNote: null,
    }
  }
  if (kind === 'gqa_kv' && snap.mainKvFormat === 'fp8_per_tensor') {
    return {
      staticWeightScale: {
        scopeLabel: 'Layer 权重（不占 KV Cache，per-tensor）',
        items: [
          { label: 'k_scale', bytesLabel: 'FP32, 4 B' },
          { label: 'v_scale', bytesLabel: 'FP32, 4 B' },
        ],
        tip: 'FP8_PER_TENSOR（layer._k_scale / layer._v_scale）：\n整层 K、V 各用 1 个静态 FP32 标量 scale，存在模型层权重上，不进入 KV Cache BlockPool',
      },
      packingNote: null,
    }
  }
  if (kind === 'gqa_int8_c8') {
    return {
      staticWeightScale: {
        scopeLabel: `Layer 权重（不占 KV Cache，per-head ${heads} 头）`,
        items: [{ label: 'v_cache_scale', bytesLabel: `FP32, ${heads * 4} B` }],
        tip: `attention_int8_gqa.py（layer.v_cache_scale）：\nK_descale 动态存在 KV Cache 内，而 V 使用静态 per-head descale（${heads} × 4 B = ${heads * 4} B）挂在层权重上`,
      },
      packingNote: null,
    }
  }
  if (kind === 'c8_main_rope' || kind === 'c8_main_nope') {
    return {
      staticWeightScale: null,
      packingNote: '不拆平面：Top-K 稀疏 Gather / Host 回填按 token 整行搬运，16 B Scale 拆出去会碎成额外小访存',
    }
  }
  if (kind === 'tq4_main_rope' || kind === 'tq4_main_nope') {
    return {
      staticWeightScale: null,
      packingNote: '不拆平面：Top-K 稀疏 Gather / Host 回填按 token 整行搬运，2 B Scale 拆出去会碎成额外小访存',
    }
  }
  return { staticWeightScale: null, packingNote: null }
}

export function describeSpecViewStrides(args: {
  label: string
  activePacking: ComponentPackingId
  parts: ComponentPart[]
  blockCount: number
  tokenSlots: number
  layerStrideBytes: number
  blockStrideBytes: number
  offsetBytes: number
  scaleAlignmentBytes: number
}): { formula: string; numeric: string } {
  const {
    label,
    activePacking,
    parts,
    blockCount,
    tokenSlots,
    layerStrideBytes,
    blockStrideBytes,
    offsetBytes,
    scaleAlignmentBytes,
  } = args

  if (parts.length <= 1) {
    return {
      formula: `${label} 单组件视图：storage_offset = ${formatByteSize(offsetBytes)}, block_stride = ${formatByteSize(blockStrideBytes)}`,
      numeric: `layer_stride = ${formatByteSize(layerStrideBytes)}, page_bytes = ${formatByteSize(parts[0]?.pageBytes ?? 0)}`,
    }
  }
  if (activePacking === 'block_planar') {
    let cumBytes = 0
    const planeDescs = parts.map(p => {
      const start = cumBytes
      cumBytes += blockCount * p.pageBytes
      return `${p.label} [+${formatByteSize(start)}..+${formatByteSize(cumBytes)}]`
    })
    return {
      formula: `create_contiguous_cache_component_views (align ${scaleAlignmentBytes} B): ${planeDescs.join(', ')}`,
      numeric: `${parts.map(p => `${p.label}_block_stride=${formatByteSize(p.pageBytes)}`).join(', ')}（连续无间隙）`,
    }
  }
  if (activePacking === 'page_local') {
    let cumBytes = 0
    const partOffsets = parts.map(p => {
      const desc = `${p.label} +${formatByteSize(cumBytes)}`
      cumBytes += p.pageBytes
      return desc
    })
    return {
      formula: `torch.as_strided (页内分段, align ${scaleAlignmentBytes} B): ${partOffsets.join(' | ')}`,
      numeric: `block_stride = ${formatByteSize(blockStrideBytes)}（单页 ${tokenSlots} 槽：${parts.map(p => formatByteSize(p.pageBytes)).join(' + ')}）`,
    }
  }
  const rowTotal = parts.reduce((sum, p) => sum + p.rowBytes, 0)
  return {
    formula: `逐 Token 行宽 = ${parts.map(p => `${p.label}(${p.rowBytes} B)`).join(' + ')} = ${rowTotal} B`,
    numeric: `单页 ${tokenSlots} 槽 × ${rowTotal} B = ${formatByteSize(tokenSlots * rowTotal)}, block_stride = ${formatByteSize(blockStrideBytes)}`,
  }
}

function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0
}

function nearestPowerOfTwo(n: number, min: number, max: number): number {
  const clamped = Math.max(min, Math.min(max, Math.round(n)))
  let best = min
  let bestDist = Infinity
  for (let p = 1; p <= max; p *= 2) {
    if (p < min) continue
    const d = Math.abs(p - clamped)
    if (d <= bestDist) {
      bestDist = d
      best = p
    }
  }
  return best
}

export function buildPagedFormatAlignmentPatch(args: {
  prevFormat: string
  nextFormat: string
  blockSize: number
  headDim: number
  gqaKvHeads: number
  maxHeadDim: number
  maxKvHeads: number
}): KvConstraintFixPatch {
  const { prevFormat, nextFormat, blockSize, headDim, gqaKvHeads, maxHeadDim, maxKvHeads } = args
  const patch: KvConstraintFixPatch = {}
  if (nextFormat === 'c8_mxfp') {
    if (blockSize < 512 || blockSize % 512 !== 0) patch.realBlockSize = 512
    if (headDim % 64 !== 0) patch.realHeadDim = Math.min(maxHeadDim, Math.max(64, Math.ceil(headDim / 64) * 64))
    return patch
  }
  if (nextFormat === 'int8_c8') {
    if (prevFormat === 'c8_mxfp' && blockSize === 512) {
      patch.realBlockSize = 128
    } else if (blockSize < 128 || blockSize % 128 !== 0) {
      patch.realBlockSize = Math.max(128, Math.ceil(blockSize / 128) * 128)
    }
    if (headDim % 32 !== 0 || !isPowerOfTwo(headDim / 32)) {
      patch.realHeadDim = nearestPowerOfTwo(Math.max(1, Math.round(headDim / 32)), 1, 8) * 32
    }
    if (!isPowerOfTwo(gqaKvHeads)) {
      patch.realGqaKvHeads = nearestPowerOfTwo(gqaKvHeads, 1, maxKvHeads)
    }
    return patch
  }
  if (prevFormat === 'c8_mxfp' && blockSize === 512) {
    patch.realBlockSize = 128
  }
  return patch
}

function evaluateC8MxfpConstraints(
  snap: KvManagerSnapshot,
  activeLayout: KVCacheLayoutSpec,
  groupLogicalBlockSize: number,
): KvConstraintItem[] {
  const items: KvConstraintItem[] = []
  if (groupLogicalBlockSize < 512 || groupLogicalBlockSize % 512 !== 0) {
    const nextBs = Math.max(512, Math.ceil(groupLogicalBlockSize / 512) * 512)
    items.push({
      id: 'mxfp-block-size',
      severity: 'warning',
      label: `block_size=${groupLogicalBlockSize} 须为 512 的倍数`,
      detail:
        'AscendC8MXFPAttentionBackend.get_supported_kernel_block_sizes() 固定返回 [512]：每个 PA_NZ packet 为 512 tokens，manager block_size 须为 512 的正整数倍（如 512、1024）',
      sourceRef: 'attention_c8_mxfp.py::get_supported_kernel_block_sizes',
      fix: { buttonLabel: `对齐 block_size=${nextBs}`, patch: { realBlockSize: nextBs } },
    })
  } else if (activeLayout.isBlockOutermost && groupLogicalBlockSize !== 512) {
    items.push({
      id: 'mxfp-bl-block-size',
      severity: 'warning',
      label: `${activeLayout.name} 下 block_size 须为 512`,
      detail: `${activeLayout.name} 为 B 最外层（无法把单页拆成多个 512-token Kernel Block），C8_MXFP 需令 block_size = kernel_block_size = 512`,
      sourceRef: 'attn_utils.py::create_kv_cache_runtime_views',
      fix: { buttonLabel: '设为 block_size=512', patch: { realBlockSize: 512 } },
    })
  }
  if (snap.headDim % 64 !== 0) {
    const nextDim = Math.min(256, Math.max(64, Math.ceil(snap.headDim / 64) * 64))
    items.push({
      id: 'mxfp-head-dim',
      severity: 'warning',
      label: `head_size=${snap.headDim} 须为 64 的倍数`,
      detail:
        'validate_mxfp_k_scale_head_dim 要求 head_size % 64 == 0（K_scale 6D PA_NZ 按 D/64 存放奇偶 32 维 E8M0 scale）',
      sourceRef: 'attention_c8_mxfp.py::validate_mxfp_k_scale_head_dim',
      fix: { buttonLabel: `对齐 head_size=${nextDim}`, patch: { realHeadDim: nextDim } },
    })
  }
  if (activeLayout.innerOrderTag === 'NHD') {
    items.push({
      id: 'mxfp-override-nhd',
      severity: 'info',
      label: `PA_NZ 忽略 ${activeLayout.name} 的 NHD 轴序`,
      detail: `get_runtime_shapes_and_dtypes 内部执行 del layout：外层池保留 ${activeLayout.name} 的 L/B 嵌套，但单个 packet 内部物理固定为 H 外层 5D / 6D PA_NZ`,
      sourceRef: 'attention_c8_mxfp.py::get_runtime_shapes_and_dtypes',
    })
  }
  items.push({
    id: 'mxfp-kernel-512',
    severity: 'info',
    label: 'kernel_block_size=512, V_scale 经 MXFPVScale.bind 预填',
    detail:
      'C8_MXFP 锁定 512-token packet 且禁用 contiguous_cache_components；第 4 段 V_scale 由静态层权重 v_cache_scale 经 MXFPVScale.bind 广播预填，跨组复用后按需重填',
    sourceRef: 'attention_c8_mxfp.py / mxfp_v_scale.py',
  })
  return items
}

function evaluateInt8QfaConstraints(
  snap: KvManagerSnapshot,
  activeLayout: KVCacheLayoutSpec,
  groupLogicalBlockSize: number,
): KvConstraintItem[] {
  const items: KvConstraintItem[] = []
  const numFrags = snap.headDim / 32
  if (snap.headDim % 32 !== 0 || !isPowerOfTwo(numFrags)) {
    const nextDim = nearestPowerOfTwo(Math.max(1, Math.round(snap.headDim / 32)), 1, 8) * 32
    items.push({
      id: 'int8-head-dim',
      severity: 'warning',
      label: `head_size=${snap.headDim} 须为 32×2^k`,
      detail:
        'qfa_int8_cache_spec 要求 head_size % 32 == 0 且 head_size // 32 为 2 的幂（Triton qfa_kv_scatter 的 tl.arange 约束，合法值 32, 64, 128, 256）',
      sourceRef: 'attention_int8_gqa.py::qfa_int8_cache_spec',
      fix: { buttonLabel: `对齐 head_size=${nextDim}`, patch: { realHeadDim: nextDim } },
    })
  }
  if (!isPowerOfTwo(snap.gqaKvHeads)) {
    const nextHeads = nearestPowerOfTwo(snap.gqaKvHeads, 1, 64)
    items.push({
      id: 'int8-kv-heads',
      severity: 'warning',
      label: `num_kv_heads=${snap.gqaKvHeads} 须为 2 的幂`,
      detail:
        'qfa_int8_cache_spec 要求 num_kv_heads 为 2 的幂（Triton qfa_kv_scatter 的 tl.arange 约束，如 1, 2, 4, 8, 16, 32, 64）',
      sourceRef: 'attention_int8_gqa.py::qfa_int8_cache_spec',
      fix: { buttonLabel: `对齐 num_kv_heads=${nextHeads}`, patch: { realGqaKvHeads: nextHeads } },
    })
  }
  if (groupLogicalBlockSize < 128 || groupLogicalBlockSize % 128 !== 0) {
    const nextBs = Math.max(128, Math.ceil(groupLogicalBlockSize / 128) * 128)
    items.push({
      id: 'int8-block-size',
      severity: 'warning',
      label: `block_size=${groupLogicalBlockSize} 须为 128 的倍数`,
      detail: 'AscendAttentionBackend.get_supported_kernel_block_sizes() 返回 [128]，manager block_size 须为 128 的正整数倍',
      sourceRef: 'attention_v1.py::get_supported_kernel_block_sizes',
      fix: { buttonLabel: `对齐 block_size=${nextBs}`, patch: { realBlockSize: nextBs } },
    })
  }
  if (activeLayout.innerOrderTag === 'NHD') {
    items.push({
      id: 'int8-override-nhd',
      severity: 'info',
      label: `PA_NZ 忽略 ${activeLayout.name} 的 NHD 轴序`,
      detail:
        'AscendAttentionBackend.get_runtime_shapes_and_dtypes 对 QFA INT8 固定返回 H 外层 packet [K(PA_NZ 5D) | K_descale(FP32, 固定 HND) | V(PA_NZ 5D)]',
      sourceRef: 'attention_v1.py::get_runtime_shapes_and_dtypes',
    })
  }
  items.push({
    id: 'int8-packet-contract',
    severity: 'info',
    label: '页内 3 段 packet，K_descale 固定 HND，不拆跨块平面',
    detail:
      'requires_contiguous_pa_kv_cache 排除了 AscendQFA3Int8Impl；K / V 为 5D PA_NZ，K_descale 固定 4D HND [B, H, N, 1]，V 使用层权重静态 per-head v_cache_scale',
    sourceRef: 'attention_int8_gqa.py / attention/utils.py',
  })
  return items
}

const FUSED_MLA_ROW_BYTES = new Set([656, 528, 386, 258])

function appendParallelAndMlaConstraints(items: KvConstraintItem[], snap: KvManagerSnapshot): void {
  const ws = snap.workerSlice
  if (
    snap.mode !== 'paged' &&
    snap.mainKvFormat !== 'bf16' &&
    !QUANT_FLASH_MLA_SUPPORTED_Q_HEADS.has(snap.localQHeads)
  ) {
    const candidates = Array.from(QUANT_FLASH_MLA_SUPPORTED_Q_HEADS)
      .map(lh => lh * snap.tpSize)
      .filter(qh => qh >= 2 && qh <= 256 && qh % 2 === 0)
    const nextQHeads =
      candidates.sort((a, b) => Math.abs(a - snap.qHeads) - Math.abs(b - snap.qHeads))[0] ?? 64
    items.push({
      id: 'quant-flashmla-q-heads',
      severity: 'warning',
      label: `local_q_heads=${snap.localQHeads} 不在 QuantFlashMLA 支持列表`,
      detail: `QuantFlashMLAConfig 要求 num_heads / tp_size = ${snap.qHeads} / ${snap.tpSize} = ${snap.localQHeads} ∈ {1,2,4,6,8,12,16,24,32,48,64,96,128}`,
      sourceRef: 'vllm_ascend/attention/flashmla.py:198',
      fix: { buttonLabel: `对齐 num_heads=${nextQHeads}`, patch: { realQHeads: nextQHeads } },
    })
  }
  if (ws.worldSize > 1 || ws.parallel.dcpSize > 1) {
    items.push({
      id: 'spmd-lockstep-blockpool',
      severity: 'info',
      label: `1 份 CPU BlockPool 锁步寻址 ${ws.worldSize} 张 NPU 独立 HBM（非跨卡共享物理显存）`,
      detail:
        'EngineCore 仅维护 1 个逻辑 BlockPool 分配 block_id；每张 NPU Worker 各自独立分配本地 kv_caches[0..num_blocks-1]，用同一 block_id 读写各自负责的层(PP) / 头(TP) / token分片(DCP)',
      sourceRef: 'vllm/v1/engine/core.py::plan_kv_cache',
    })
  }
  if (
    ws.parallel.dcpSize > 1 &&
    ws.parallel.pcpSize === 1 &&
    (snap.mode === 'glm53' || snap.mode === 'glm53_flash' || snap.mode === 'kimi_k31')
  ) {
    items.push({
      id: 'sfa-dcp-eq-tp',
      severity: 'info',
      label: `SFA 无 PCP 时锁定 dcp_size == tp_size=${ws.parallel.tpSize}`,
      detail: 'vllm-ascend SFA 在 pcp_size=1 时开启 DCP 要求占满整个 TP 组（dcp_size == tp_size），不允许取 TP 的真因子',
      sourceRef: 'vllm_ascend/feature_validation.py:154',
    })
  }
  if (ws.parallel.dcpSize > 1 && snap.mode === 'glm53' && snap.indexerLayers > 0) {
    items.push({
      id: 'glm53-replicated-indexer-dcp',
      severity: 'info',
      label: `GLM-5.3 开启 DCP 时：MLA 存本地 ${snap.blockSize} tokens，Indexer 复制存全量 ${snap.blockSize * ws.parallel.dcpSize} tokens`,
      detail:
        'sfa_dcp_replicated_indexer_size = dcp_size：Indexer 设 dcp_sharded=True 以与 MLA 共享单张 BlockTable，同时每卡物理页放大 ×dcp_size 存全量索引',
      sourceRef: 'vllm_ascend/core/kv_cache_interface.py:463',
    })
  }
  if (snap.mode === 'glm53_c8_hisparse' || snap.mode === 'hisparse' || snap.mode === 'kimi_k31_hisparse') {
    items.push({
      id: 'hisparse-pp1-dcp1',
      severity: 'info',
      label: 'HiSparse 锁定 PP=1, DCP=1；Host 源池与设备池拥有独立 BlockPool ID 空间',
      detail:
        'VllmConfig 禁止 HiSparse 开启 PP>1 或 DCP>1；HiSparseCoordinator 绑定独立 Host BlockPool (0..M-1) 与 Device BlockPool (0..N-1)',
      sourceRef: 'vllm/config/vllm.py:2237 & hisparse/coordinator.py:129',
    })
  }
  if (ws.parallel.dcpSize > 1 && (snap.mode === 'glm53_flash' || snap.mode === 'kimi_k31') && snap.kdaLayers > 0) {
    items.push({
      id: 'hybrid-mamba-dcp1',
      severity: 'info',
      label: `混合架构开启 DCP 时：MLA 按 ×${ws.parallel.dcpSize} 切 N，KDA 状态组固定 dcp_world_size=1`,
      detail:
        '上游 MambaManager 禁止 DCP>1；vllm-ascend 在 Coordinator 中对 MambaSpec 单独覆写 dcp_world_size=1，仅 MLA 组按 dcp_size 扩块切分',
      sourceRef: 'patch_kv_cache_coordinator.py:189',
    })
  }
  if (ws.parallel.dcpSize > 1 && snap.mode === 'kimi_k31') {
    items.push({
      id: 'kimi-sharded-qli-c8',
      severity: 'info',
      label: 'Kimi K3.1 分片 Indexer 开启 DCP 时锁定原生 C8 QLI（禁用 BF16 / MXFP4）',
      detail: 'Sharded Kimi Indexer 的跨卡 distributed_topk 要求原生 C8 QLI 路径（FP8+FP32 或 INT8+FP16）',
      sourceRef: 'vllm_ascend/attention/indexer.py:1241',
    })
  }
}

export function evaluateKvConstraints(args: {
  snap: KvManagerSnapshot
  activeLayout: KVCacheLayoutSpec
  groupLogicalBlockSize: number
  activeSpecView: SpecViewDetail | null
}): KvConstraintItem[] {
  const { snap, activeLayout, groupLogicalBlockSize, activeSpecView } = args
  if (snap.mode === 'paged' && snap.mainKvFormat === 'c8_mxfp') {
    const items = evaluateC8MxfpConstraints(snap, activeLayout, groupLogicalBlockSize)
    appendParallelAndMlaConstraints(items, snap)
    return items
  }
  if (snap.mode === 'paged' && snap.mainKvFormat === 'int8_c8') {
    const items = evaluateInt8QfaConstraints(snap, activeLayout, groupLogicalBlockSize)
    appendParallelAndMlaConstraints(items, snap)
    return items
  }
  const items: KvConstraintItem[] = []
  appendParallelAndMlaConstraints(items, snap)
  if (activeSpecView && FUSED_MLA_ROW_BYTES.has(activeSpecView.contentBytes)) {
    items.push({
      id: 'mla-fused-row',
      severity: 'info',
      label: '动态量化行锁定 token_interleaved，禁用跨块平面',
      detail:
        'C8 (656 / 528 B) 与 TQ4 (386 / 258 B) 将 NoPE, RoPE, Scale 焊成单 token 连续行，支持稀疏 Gather 与 Host→NPU 单次连续搬运',
      sourceRef: 'hisparse/c8.py / attention/utils.py',
    })
  }
  if (snap.indexerFormat === 'mxfp4_e8m0') {
    items.push({
      id: 'indexer-c4-a5-only',
      severity: 'info',
      label: 'MXFP4 Indexer 仅支持 A5，Scale 重排 [..., 2, 2]，HiSparse 禁用 C4',
      detail:
        'cache_sparse_li_c4=True 将 128 维 Key 打包为 64 B FP4x2 (uint8)，附带 4×E8M0 Scale [..., 2, 2]（共 68 B/token）；仅 A5 硬件支持，HiSparse 在 hisparse/binding.py:289 显式拒绝 C4 Indexer',
      sourceRef: 'indexer.py:331,421 / attn_utils.py:1657 / hisparse/binding.py:289',
    })
  }
  if (snap.mode === 'kimi_k31_hisparse' && snap.indexerFormat === 'bf16') {
    items.push({
      id: 'kimi-hisparse-bf16-no-pack',
      severity: 'info',
      label: 'BF16 Indexer 禁用 PR #28665 多页打包（回退 1 页 / Slab）',
      detail:
        '_can_pack_indexer 要求 cache_sparse_li_c8=True（仅 FP8+FP32 或 INT8+FP16 可多页打包）；切换为 BF16 未量化 Indexer 后固定为 1 页 / Slab',
      sourceRef: 'vllm_ascend/hisparse/layout.py:674',
    })
  }
  return items
}
