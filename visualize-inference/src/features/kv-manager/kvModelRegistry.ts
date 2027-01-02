import type { Config } from '../../core/layout.ts'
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
} from '../../core/modelCatalog.ts'

export type BaseKvModel = 'paged' | 'glm53' | 'glm53_flash' | 'kimi_k31'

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

export interface IndexerFormatSpec {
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

export interface MainKvFormatOption {
  id: MainKvFormat
  label: string
  tip: string
}

export interface PdSideModes {
  pMode: KvManagerMode
  dMode: KvManagerMode
  supportsHiSparse: boolean
  supportsDcp: boolean
  supportsTpSplit: boolean
  dcpIndexerMode: 'replicated' | 'sharded' | null
}

/**
 * Declarative architectural traits of a base model family.
 * Adding a future model to `KV_BASE_MODELS` + `KV_MODE_PROFILES` automatically wires
 * format selectors, TP/PCP/DCP/PP slice math, PD side resolution, and constraint checks.
 */
export interface KvBaseModelSpec {
  id: BaseKvModel
  label: string
  attentionFamily: 'gqa' | 'sfa'
  ropeHeadDim: 0 | 64
  supportsHiSparse: boolean
  hisparseMode: KvManagerMode | null
  supportsDcp: boolean
  supportsTpSplit: boolean
  dcpIndexerMode: 'replicated' | 'sharded' | null
  hasTransferableKda: boolean
  usesKda: boolean
  usesKpoolRatio: boolean
  usesIndexerCount: boolean
}

export interface KvModeProfile {
  mode: KvManagerMode
  baseModel: BaseKvModel
  isHiSparse: boolean
  mainFormats: readonly MainKvFormatOption[]
  indexerFormats: readonly IndexerFormatSpec[]
  defaultMainFormat: (dtype: 'bf16' | 'fp8') => MainKvFormat
  defaults: Partial<Config>
}

export const PR_28665_URL = 'https://github.com/vllm-project/vllm-ascend/pull/28665'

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

const GQA_MAIN_FORMATS: readonly MainKvFormatOption[] = [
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

const ROPE_MLA_MAIN_FORMATS: readonly MainKvFormatOption[] = [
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

const ROPE_MLA_HISPARSE_MAIN_FORMATS: readonly MainKvFormatOption[] = [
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

const NOPE_MLA_MAIN_FORMATS: readonly MainKvFormatOption[] = [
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

export const KV_BASE_MODELS: readonly KvBaseModelSpec[] = [
  {
    id: 'paged',
    label: 'Qwen3-8B (GQA)',
    attentionFamily: 'gqa',
    ropeHeadDim: 64,
    supportsHiSparse: false,
    hisparseMode: null,
    supportsDcp: false,
    supportsTpSplit: true,
    dcpIndexerMode: null,
    hasTransferableKda: false,
    usesKda: false,
    usesKpoolRatio: false,
    usesIndexerCount: false,
  },
  {
    id: 'glm53',
    label: 'GLM-5.3',
    attentionFamily: 'sfa',
    ropeHeadDim: 64,
    supportsHiSparse: true,
    hisparseMode: 'glm53_c8_hisparse',
    supportsDcp: true,
    supportsTpSplit: false,
    dcpIndexerMode: 'replicated',
    hasTransferableKda: false,
    usesKda: false,
    usesKpoolRatio: false,
    usesIndexerCount: true,
  },
  {
    id: 'glm53_flash',
    label: 'GLM-5.3-Flash',
    attentionFamily: 'sfa',
    ropeHeadDim: 0,
    supportsHiSparse: true,
    hisparseMode: 'hisparse',
    supportsDcp: true,
    supportsTpSplit: false,
    dcpIndexerMode: 'sharded',
    hasTransferableKda: false,
    usesKda: true,
    usesKpoolRatio: true,
    usesIndexerCount: false,
  },
  {
    id: 'kimi_k31',
    label: 'Kimi K3.1',
    attentionFamily: 'sfa',
    ropeHeadDim: 64,
    supportsHiSparse: true,
    hisparseMode: 'kimi_k31_hisparse',
    supportsDcp: true,
    supportsTpSplit: false,
    dcpIndexerMode: 'sharded',
    hasTransferableKda: true,
    usesKda: true,
    usesKpoolRatio: false,
    usesIndexerCount: true,
  },
]

const KV_BASE_MODEL_BY_ID: Record<BaseKvModel, KvBaseModelSpec> = {
  paged: KV_BASE_MODELS[0],
  glm53: KV_BASE_MODELS[1],
  glm53_flash: KV_BASE_MODELS[2],
  kimi_k31: KV_BASE_MODELS[3],
}

const KV_MODE_PROFILES: Record<KvManagerMode, KvModeProfile> = {
  paged: {
    mode: 'paged',
    baseModel: 'paged',
    isHiSparse: false,
    mainFormats: GQA_MAIN_FORMATS,
    indexerFormats: [],
    defaultMainFormat: dtype => (dtype === 'fp8' ? 'fp8_per_tensor' : 'bf16'),
    defaults: {
      realBlockSize: 128,
      realAttnLayers: QWEN3_8B_LAYERS,
      realGqaKvHeads: QWEN3_8B_KV_HEADS,
      realHeadDim: QWEN3_8B_HEAD_DIM,
      realKvDtype: 'bf16',
    },
  },
  glm53: {
    mode: 'glm53',
    baseModel: 'glm53',
    isHiSparse: false,
    mainFormats: ROPE_MLA_MAIN_FORMATS,
    indexerFormats: INDEXER_FORMATS_FULL,
    defaultMainFormat: dtype => (dtype === 'fp8' ? 'c8' : 'bf16'),
    defaults: {
      realBlockSize: 128,
      realAttnLayers: GLM53_LAYERS,
      realIndexerLayers: GLM53_INDEXER_LAYERS,
      realKvDtype: 'fp8',
    },
  },
  glm53_c8_hisparse: {
    mode: 'glm53_c8_hisparse',
    baseModel: 'glm53',
    isHiSparse: true,
    mainFormats: ROPE_MLA_HISPARSE_MAIN_FORMATS,
    indexerFormats: INDEXER_FORMATS_NO_C4,
    defaultMainFormat: dtype => (dtype === 'fp8' ? 'c8' : 'bf16'),
    defaults: {
      realBlockSize: 128,
      realAttnLayers: GLM53_LAYERS,
      realIndexerLayers: GLM53_INDEXER_LAYERS,
      realKvDtype: 'fp8',
    },
  },
  glm53_flash: {
    mode: 'glm53_flash',
    baseModel: 'glm53_flash',
    isHiSparse: false,
    mainFormats: NOPE_MLA_MAIN_FORMATS,
    indexerFormats: INDEXER_FORMATS_NO_C4,
    defaultMainFormat: dtype => (dtype === 'fp8' ? 'hif8' : 'bf16'),
    defaults: {
      realBlockSize: 128,
      realAttnLayers: GLM53_FLASH_KPOOL_LAYERS,
      realKdaLayers: GLM53_FLASH_KDA_LAYERS,
      realQHeads: 64,
      realHeadDim: 128,
      realTpSize: 8,
      csaCompressRatio: 4,
      realKvDtype: 'fp8',
    },
  },
  hisparse: {
    mode: 'hisparse',
    baseModel: 'glm53_flash',
    isHiSparse: true,
    mainFormats: [],
    indexerFormats: INDEXER_FORMATS_C8_ONLY,
    defaultMainFormat: () => 'c8',
    defaults: {
      realBlockSize: 128,
      realAttnLayers: GLM53_FLASH_KPOOL_LAYERS,
      realKdaLayers: GLM53_FLASH_KDA_LAYERS,
      realQHeads: 64,
      realHeadDim: 128,
      realTpSize: 8,
      csaCompressRatio: 4,
      realKvDtype: 'fp8',
    },
  },
  kimi_k31: {
    mode: 'kimi_k31',
    baseModel: 'kimi_k31',
    isHiSparse: false,
    mainFormats: ROPE_MLA_MAIN_FORMATS,
    indexerFormats: INDEXER_FORMATS_FULL,
    defaultMainFormat: dtype => (dtype === 'fp8' ? 'c8' : 'bf16'),
    defaults: {
      realBlockSize: 1536,
      realAttnLayers: KIMI_K31_DSA_LAYERS,
      realIndexerLayers: KIMI_K31_DSA_LAYERS,
      realKdaLayers: KIMI_K31_KDA_LAYERS,
      realQHeads: KIMI_K31_KDA_HEADS,
      realHeadDim: 128,
      realTpSize: 8,
      realKvDtype: 'fp8',
    },
  },
  kimi_k31_hisparse: {
    mode: 'kimi_k31_hisparse',
    baseModel: 'kimi_k31',
    isHiSparse: true,
    mainFormats: [],
    indexerFormats: INDEXER_FORMATS_NO_C4,
    defaultMainFormat: () => 'c8',
    defaults: {
      realBlockSize: 128,
      realAttnLayers: KIMI_K31_DSA_LAYERS,
      realIndexerLayers: KIMI_K31_DSA_LAYERS,
      realKdaLayers: KIMI_K31_KDA_LAYERS,
      realQHeads: KIMI_K31_KDA_HEADS,
      realHeadDim: 128,
      realTpSize: 8,
      realKvDtype: 'fp8',
    },
  },
}

/** Canonical real-model defaults applied when switching mode tabs (user can still tweak every field). */
export const KV_MODE_DEFAULTS: Record<KvManagerMode, Partial<Config>> = {
  paged: KV_MODE_PROFILES.paged.defaults,
  glm53: KV_MODE_PROFILES.glm53.defaults,
  glm53_c8_hisparse: KV_MODE_PROFILES.glm53_c8_hisparse.defaults,
  glm53_flash: KV_MODE_PROFILES.glm53_flash.defaults,
  hisparse: KV_MODE_PROFILES.hisparse.defaults,
  kimi_k31: KV_MODE_PROFILES.kimi_k31.defaults,
  kimi_k31_hisparse: KV_MODE_PROFILES.kimi_k31_hisparse.defaults,
}

export function getBaseModelSpec(baseModel: BaseKvModel): KvBaseModelSpec {
  return KV_BASE_MODEL_BY_ID[baseModel]
}

export function getModeProfile(mode: KvManagerMode): KvModeProfile {
  return KV_MODE_PROFILES[mode]
}

export function getModeBaseModelSpec(mode: KvManagerMode): KvBaseModelSpec {
  return KV_BASE_MODEL_BY_ID[KV_MODE_PROFILES[mode].baseModel]
}

export function resolveModeFromBaseModel(baseModel: BaseKvModel, hisparseEnabled: boolean): KvManagerMode {
  const spec = KV_BASE_MODEL_BY_ID[baseModel]
  if (!hisparseEnabled || !spec.supportsHiSparse || !spec.hisparseMode) return baseModel
  return spec.hisparseMode
}

export function resolvePdSideModes(mode: KvManagerMode, dHiSparse: boolean): PdSideModes {
  const baseSpec = getModeBaseModelSpec(mode)
  const pMode: KvManagerMode = baseSpec.id
  const dMode: KvManagerMode =
    dHiSparse && baseSpec.supportsHiSparse && baseSpec.hisparseMode ? baseSpec.hisparseMode : baseSpec.id
  return {
    pMode,
    dMode,
    supportsHiSparse: baseSpec.supportsHiSparse,
    supportsDcp: baseSpec.supportsDcp,
    supportsTpSplit: baseSpec.supportsTpSplit,
    dcpIndexerMode: baseSpec.dcpIndexerMode,
  }
}

export function getModeMainKvFormats(mode: KvManagerMode): readonly MainKvFormatOption[] {
  return KV_MODE_PROFILES[mode].mainFormats
}

export function getModeIndexerFormats(mode: KvManagerMode): readonly IndexerFormatSpec[] {
  return KV_MODE_PROFILES[mode].indexerFormats
}

export function resolveMainKvFormat(
  mode: KvManagerMode,
  dtype: 'bf16' | 'fp8',
  requested?: MainKvFormat | null,
): MainKvFormat {
  const profile = KV_MODE_PROFILES[mode]
  if (requested && profile.mainFormats.some(opt => opt.id === requested)) return requested
  return profile.defaultMainFormat(dtype)
}

export function resolveIndexerFormat(
  mode: KvManagerMode,
  mainKvFormat: MainKvFormat,
  hisparseProfile: HisparseProfile,
  requested?: IndexerKvFormat | null,
): IndexerKvFormat | null {
  const allowed = KV_MODE_PROFILES[mode].indexerFormats
  if (allowed.length === 0) return null
  if (requested && allowed.some(opt => opt.id === requested)) return requested
  if (mode === 'glm53_c8_hisparse' && mainKvFormat === 'bf16') return 'bf16'
  if ((mode === 'hisparse' || mode === 'kimi_k31_hisparse') && hisparseProfile === 'int8_a3') return 'int8_fp16'
  return 'fp8_fp32'
}
