import type { KVCacheLayoutSpec } from '../../core/kvCacheLayout.ts'
import type { SpecViewDetail } from './kvFormatSpecs.ts'
import type { KvManagerSnapshot } from './kvManagerModel.ts'
import {
  getBaseModelSpec,
  getModeBaseModelSpec,
  getModeProfile,
  resolveModeFromBaseModel,
  type BaseKvModel,
  type IndexerKvFormat,
  type KvBaseModelSpec,
  type KvManagerMode,
  type KvModeProfile,
  type MainKvFormat,
} from './kvModelRegistry.ts'
import {
  DCP_SIZE_OPTIONS,
  PCP_SIZE_OPTIONS,
  PP_SIZE_OPTIONS,
  TP_SIZE_OPTIONS,
  type DcpSizeOption,
  type KvParallelConfig,
  type PcpSizeOption,
  type PpSizeOption,
  type TpSizeOption,
} from './kvParallelism.ts'

/** QuantFlashMLAConfig.SUPPORTED_Q_HEADS (vllm_ascend/attention/flashmla.py:190). */
const QUANT_FLASH_MLA_SUPPORTED_Q_HEADS: ReadonlySet<number> = new Set([
  1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128,
])

export interface ParallelUiConstraints {
  tpDisabled: Partial<Record<TpSizeOption, string>>
  pcpDisabled: Partial<Record<PcpSizeOption, string>>
  dcpDisabled: Partial<Record<DcpSizeOption, string>>
  ppDisabled: Partial<Record<PpSizeOption, string>>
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

interface MainFormatGateContext {
  profile: KvModeProfile
  baseSpec: KvBaseModelSpec
  dcpSize: number
}

interface MainFormatGateRule {
  id: string
  format: MainKvFormat
  sourceRef: string
  when: (ctx: MainFormatGateContext) => boolean
  reason: (ctx: MainFormatGateContext) => string
}

/**
 * Declarative `main_kv_format` compatibility gates from `vllm-ascend`.
 * When a future PR lifts a restriction (e.g. HIF8 + DCP or TQ4 + HiSparse),
 * removing or adjusting that single entry unlocks all UI buttons automatically.
 */
const MAIN_FORMAT_GATE_RULES: readonly MainFormatGateRule[] = [
  {
    id: 'hif8-requires-nope',
    format: 'hif8',
    sourceRef: 'sfa_v1.py:1255',
    when: ({ profile, baseSpec }) =>
      !profile.isHiSparse && baseSpec.attentionFamily === 'sfa' && baseSpec.ropeHeadDim !== 0,
    reason: ({ baseSpec }) =>
      `HIF8 稀疏 MLA 要求 NoPE (qk_rope_head_dim=0)，当前模型 qk_rope_head_dim=${baseSpec.ropeHeadDim}（sfa_v1.py:1255）`,
  },
  {
    id: 'hif8-forbids-dcp',
    format: 'hif8',
    sourceRef: 'hif8_c8.py:30',
    when: ({ profile, baseSpec, dcpSize }) =>
      !profile.isHiSparse && baseSpec.attentionFamily === 'sfa' && baseSpec.ropeHeadDim === 0 && dcpSize > 1,
    reason: ({ dcpSize }) => `dcp_size=${dcpSize}>1 时不支持 HIF8（--kv-cache-dtype hif8 暂不支持 DCP，hif8_c8.py:30）`,
  },
  {
    id: 'tq4-requires-rope64',
    format: 'tq4',
    sourceRef: 'turboquant/config.py:52',
    when: ({ profile, baseSpec }) =>
      !profile.isHiSparse && baseSpec.attentionFamily === 'sfa' && baseSpec.ropeHeadDim !== 64,
    reason: ({ baseSpec }) =>
      `TurboQuant TQ4 要求 qk_rope_head_dim=64，${baseSpec.label} 为 NoPE qk_rope_head_dim=${baseSpec.ropeHeadDim}（turboquant/config.py:52）`,
  },
  {
    id: 'hisparse-forbids-tq4',
    format: 'tq4',
    sourceRef: 'sfa_hisparse.py:252',
    when: ({ profile }) => profile.isHiSparse,
    reason: () => 'Ascend HiSparse 不支持 TurboQuant TQ4（sfa_hisparse.py:252）',
  },
]

export function resolveModeMainFormatDisabled(
  mode: KvManagerMode,
  dcpSize: number,
): Partial<Record<MainKvFormat, string>> {
  const ctx: MainFormatGateContext = {
    profile: getModeProfile(mode),
    baseSpec: getModeBaseModelSpec(mode),
    dcpSize,
  }
  const out: Partial<Record<MainKvFormat, string>> = {}
  for (const rule of MAIN_FORMAT_GATE_RULES) {
    if (!out[rule.format] && rule.when(ctx)) {
      out[rule.format] = rule.reason(ctx)
    }
  }
  return out
}

export function sanitizeModeMainFormat(
  mode: KvManagerMode,
  requested: MainKvFormat | null,
  dcpSize: number,
): MainKvFormat | null {
  if (!requested) return null
  const disabled = resolveModeMainFormatDisabled(mode, dcpSize)
  return disabled[requested] ? 'c8' : requested
}

function requiresNativeC8ShardedQli(mode: KvManagerMode): boolean {
  const profile = getModeProfile(mode)
  const baseSpec = getModeBaseModelSpec(mode)
  return !profile.isHiSparse && baseSpec.dcpIndexerMode === 'sharded' && !baseSpec.usesKpoolRatio
}

export function resolveDcpIndexerFormatDisabled(
  mode: KvManagerMode,
  dcpSize: number,
): Partial<Record<IndexerKvFormat, string>> {
  if (!requiresNativeC8ShardedQli(mode) || dcpSize <= 1) return {}
  const baseSpec = getModeBaseModelSpec(mode)
  const reason = `${baseSpec.label} 开启 dcp_size=${dcpSize} 时分片 Indexer 仅支持原生 C8 QLI（FP8+FP32 / INT8+FP16），不支持 MXFP4+E8M0 与 BF16（indexer.py:1241）`
  return { mxfp4_e8m0: reason, bf16: reason }
}

/**
 * Bidirectional mutual-exclusion reasons when toggling global `HiSparse` or `PD 分离`.
 */
export function resolveExtraHiSparseDisabledReason(args: {
  baseModel: BaseKvModel
  hisparseEnabled: boolean
  pdEnabled: boolean
  colocParallel: KvParallelConfig
  dParallel: KvParallelConfig
  mainKvFormat: MainKvFormat
  indexerFormat: IndexerKvFormat | null
}): string | null {
  const { baseModel, hisparseEnabled, pdEnabled, colocParallel, dParallel, mainKvFormat, indexerFormat } = args
  if (hisparseEnabled) return null
  const baseSpec = getBaseModelSpec(baseModel)
  if (pdEnabled && baseSpec.hasTransferableKda) {
    return `${baseSpec.label} 在 PD 分离下不支持 HiSparse：MemFabric SFA HiSparse PD 不支持在 Indexer 后附带 KDA Mamba 状态传输组（hisparse_pd.py:1379）`
  }
  if (!pdEnabled && colocParallel.dcpSize > 1) {
    return `当前 dcp_size=${colocParallel.dcpSize}>1，HiSparse 不支持 DCP（vllm/config/vllm.py:2240 & sfa_hisparse.py:261；请先将 dcp_size 设为 1）`
  }
  if (!pdEnabled && colocParallel.ppSize > 1) {
    return `当前 pp_size=${colocParallel.ppSize}>1，HiSparse 不支持流水线并行（vllm/config/vllm.py:2237；请先将 pp_size 设为 1）`
  }
  if (pdEnabled && dParallel.dcpSize > 1) {
    return `D 端当前 dcp_size=${dParallel.dcpSize}>1，HiSparse 不支持 DCP（sfa_hisparse.py:261；请先将 D 端 dcp_size 设为 1）`
  }
  if (pdEnabled && dParallel.ppSize > 1) {
    return `D 端当前 pp_size=${dParallel.ppSize}>1，HiSparse 不支持流水线并行（vllm/config/vllm.py:2237；请先将 D 端 pp_size 设为 1）`
  }
  if (mainKvFormat === 'tq4') {
    return '当前主缓存为 TQ4，Ascend HiSparse 不支持 TurboQuant（sfa_hisparse.py:252；请先切换为 C8 或 BF16）'
  }
  if (mainKvFormat === 'hif8') {
    return '当前主缓存为 HIF8，Ascend NoPE HiSparse 要求原生 C8（sfa_hisparse.py:254；请先切换为 C8）'
  }
  if (indexerFormat === 'mxfp4_e8m0') {
    return '当前 Indexer 为 MXFP4+E8M0，HiSparse 不支持 C4 Indexer（hisparse/binding.py:325）'
  }
  return null
}

export function resolveEffectiveHiSparseFlags(
  baseModel: BaseKvModel,
  hisparseEnabled: boolean,
  pdEnabled: boolean,
): { effectiveHiSparse: boolean; dHiSparseActive: boolean; mode: KvManagerMode; pdDisabledReason: string | null } {
  const baseSpec = getBaseModelSpec(baseModel)
  const pdBlocked = pdEnabled && baseSpec.hasTransferableKda
  const effectiveHiSparse = hisparseEnabled && !pdBlocked
  const dHiSparseActive = effectiveHiSparse && baseSpec.supportsHiSparse
  const pdDisabledReason =
    !pdEnabled && baseSpec.hasTransferableKda && hisparseEnabled
      ? `${baseSpec.label} 开启 HiSparse 时不支持 PD 分离：MemFabric SFA HiSparse PD 不支持在 Indexer 后附带 KDA Mamba 状态传输组（hisparse_pd.py:1379；请先关闭 HiSparse）`
      : null
  return {
    effectiveHiSparse,
    dHiSparseActive,
    mode: resolveModeFromBaseModel(baseModel, effectiveHiSparse),
    pdDisabledReason,
  }
}

function isNonHisparseSfa(mode: KvManagerMode): boolean {
  const profile = getModeProfile(mode)
  const baseSpec = getModeBaseModelSpec(mode)
  return !profile.isHiSparse && baseSpec.attentionFamily === 'sfa'
}

function resolveModeDcpForbidReason(
  mode: KvManagerMode,
  activeMainKvFormat: MainKvFormat | null,
  activeIndexerFormat: IndexerKvFormat | null,
  externalForbidReason: string | null,
): string | null {
  if (externalForbidReason) return externalForbidReason
  const profile = getModeProfile(mode)
  const baseSpec = getModeBaseModelSpec(mode)
  if (!baseSpec.supportsDcp) {
    return 'GQA/MQA 注意力后端不支持 DCP（vllm_ascend/feature_validation.py:172）'
  }
  if (profile.isHiSparse) {
    return 'Ascend HiSparse 不支持 DCP（vllm/config/vllm.py:2240 & sfa_hisparse.py:261）'
  }
  if (activeMainKvFormat === 'hif8') {
    return '当前 main_kv_format=HIF8 不支持 DCP（hif8_c8.py:30；请先切换为 C8 或 BF16）'
  }
  if (
    requiresNativeC8ShardedQli(mode) &&
    activeIndexerFormat !== null &&
    activeIndexerFormat !== 'fp8_fp32' &&
    activeIndexerFormat !== 'int8_fp16'
  ) {
    return `${baseSpec.label} 当前 indexer_format=${activeIndexerFormat} 不支持 DCP 分片，请先切为 FP8+FP32 或 INT8+FP16（indexer.py:1241）`
  }
  return null
}

function resolveTpDcpLockReason(mode: KvManagerMode, parallel: KvParallelConfig, tp: TpSizeOption): string | null {
  if (parallel.dcpSize <= 1) return null
  if (parallel.pcpSize === 1) {
    if (isNonHisparseSfa(mode) && tp !== parallel.dcpSize) {
      return `SFA 模型在 pcp_size=1 且 dcp_size=${parallel.dcpSize} 时要求 tp_size == dcp_size（feature_validation.py:154；请先将 dcp_size 设为 1）`
    }
    if (tp % parallel.dcpSize !== 0) {
      return `当前 dcp_size=${parallel.dcpSize} 要求 tp_size 能被 dcp_size 整除（parallel.py:893；请先将 dcp_size 设为 1）`
    }
    return null
  }
  if (parallel.dcpSize !== parallel.pcpSize && tp * parallel.pcpSize !== parallel.dcpSize) {
    return `pcp_size=${parallel.pcpSize} 且 dcp_size=${parallel.dcpSize} 时要求 tp_size×pcp_size == dcp_size（parallel.py:895；请先调整 dcp_size）`
  }
  return null
}

function resolveTpDisabled(args: {
  mode: KvManagerMode
  parallel: KvParallelConfig
  totalGqaKvHeads: number
  totalQHeads: number
  activeMainKvFormat: MainKvFormat | null
}): Partial<Record<TpSizeOption, string>> {
  const { mode, parallel, totalGqaKvHeads, totalQHeads, activeMainKvFormat } = args
  const baseSpec = getModeBaseModelSpec(mode)
  const tpDisabled: Partial<Record<TpSizeOption, string>> = {}
  const isQuantMla = baseSpec.attentionFamily === 'sfa' && activeMainKvFormat !== null && activeMainKvFormat !== 'bf16'

  for (const tp of TP_SIZE_OPTIONS) {
    if (baseSpec.attentionFamily === 'gqa') {
      if (totalGqaKvHeads % tp !== 0 && tp % totalGqaKvHeads !== 0) {
        tpDisabled[tp] = `GQA num_kv_heads=${totalGqaKvHeads} 须能被 tp_size=${tp} 整除或整除 tp_size（复制模式）`
      }
      continue
    }
    if (totalQHeads % tp !== 0) {
      tpDisabled[tp] = `num_heads=${totalQHeads} 不能被 tp_size=${tp} 整除`
    } else if (isQuantMla && !QUANT_FLASH_MLA_SUPPORTED_Q_HEADS.has(totalQHeads / tp)) {
      tpDisabled[tp] =
        `QuantFlashMLA 要求每卡 local_q_heads=${totalQHeads}/${tp}=${totalQHeads / tp} ∈ {1,2,4,6,8,12,16,24,32,48,64,96,128}（flashmla.py:198）`
    } else {
      const lockReason = resolveTpDcpLockReason(mode, parallel, tp)
      if (lockReason) tpDisabled[tp] = lockReason
    }
  }
  return tpDisabled
}

function resolvePcpDisabled(
  mode: KvManagerMode,
  parallel: KvParallelConfig,
  isDecodeOnlyNode: boolean,
): Partial<Record<PcpSizeOption, string>> {
  const pcpDisabled: Partial<Record<PcpSizeOption, string>> = {}
  const sfa = isNonHisparseSfa(mode)
  for (const pcp of PCP_SIZE_OPTIONS) {
    if (isDecodeOnlyNode && pcp > 1) {
      pcpDisabled[pcp] = 'Decode 节点不执行长上下文 Prefill 切分，pcp_size 固定为 1'
    } else if (parallel.dcpSize > 1) {
      if (pcp === 1) {
        if (sfa && parallel.dcpSize !== parallel.tpSize) {
          pcpDisabled[pcp] =
            `切回 pcp_size=1 时 SFA 模型要求 dcp_size(${parallel.dcpSize}) == tp_size(${parallel.tpSize})（feature_validation.py:154；请先调整 dcp_size）`
        } else if (parallel.tpSize % parallel.dcpSize !== 0) {
          pcpDisabled[pcp] =
            `切回 pcp_size=1 时要求 tp_size(${parallel.tpSize}) % dcp_size(${parallel.dcpSize}) == 0（parallel.py:893；请先调整 dcp_size）`
        }
      } else if (parallel.dcpSize !== pcp && parallel.dcpSize !== parallel.tpSize * pcp) {
        const valid = [1, pcp, parallel.tpSize * pcp].filter(v => v <= 8).join(', ')
        pcpDisabled[pcp] =
          `pcp_size=${pcp} 时 dcp_size 只能取 {${valid}}，当前 dcp_size=${parallel.dcpSize} 不兼容（parallel.py:895；请先调整 dcp_size）`
      }
    }
  }
  return pcpDisabled
}

function resolveDcpDisabled(
  mode: KvManagerMode,
  parallel: KvParallelConfig,
  forbidDcpReason: string | null,
  peerDcpSize: number | null,
): Partial<Record<DcpSizeOption, string>> {
  const dcpDisabled: Partial<Record<DcpSizeOption, string>> = {}
  const profile = getModeProfile(mode)
  const baseSpec = getModeBaseModelSpec(mode)
  const isReplicatedIdx = !profile.isHiSparse && baseSpec.dcpIndexerMode === 'replicated'
  const sfa = isNonHisparseSfa(mode)

  for (const dcp of DCP_SIZE_OPTIONS) {
    if (forbidDcpReason && dcp > 1) {
      dcpDisabled[dcp] = forbidDcpReason
    } else if (isReplicatedIdx && peerDcpSize !== null && peerDcpSize > 1 && dcp > 1 && dcp !== peerDcpSize) {
      dcpDisabled[dcp] =
        `${baseSpec.label} 复制型 Indexer 在对端 dcp_size=${peerDcpSize}>1 时，本端 dcp_size 仅支持 1 或 ${peerDcpSize}，否则尾块扩展页数不齐（push_worker.py:732 / pull_worker.py:976）`
    } else if (parallel.pcpSize === 1) {
      if (sfa && dcp > 1 && dcp !== parallel.tpSize) {
        dcpDisabled[dcp] =
          `SFA 模型在 pcp_size=1 时开启 DCP 必须满足 dcp_size(${dcp}) == tp_size(${parallel.tpSize})（feature_validation.py:154）`
      } else if (parallel.tpSize % dcp !== 0) {
        dcpDisabled[dcp] =
          `pcp_size=1 时 DCP 复用 TP 进程，必须满足 tp_size(${parallel.tpSize}) % dcp_size(${dcp}) == 0（vllm/config/parallel.py:893）`
      }
    } else {
      const valid = new Set<number>([1, parallel.pcpSize, parallel.tpSize * parallel.pcpSize])
      if (!valid.has(dcp)) {
        const allowedList = Array.from(valid)
          .filter(v => v <= 8)
          .sort((a, b) => a - b)
          .join(', ')
        dcpDisabled[dcp] =
          `pcp_size=${parallel.pcpSize} 时 dcp_size 只能取 {${allowedList}}（1 / pcp_size / tp_size×pcp_size，vllm/config/parallel.py:895）`
      }
    }
  }
  return dcpDisabled
}

export function resolveParallelConstraints(args: {
  mode: KvManagerMode
  parallel: KvParallelConfig
  totalAttnLayers: number
  totalGqaKvHeads: number
  totalQHeads: number
  isDecodeOnlyNode?: boolean
  forbidDcpReason?: string | null
  forbidPpReason?: string | null
  activeMainKvFormat?: MainKvFormat | null
  activeIndexerFormat?: IndexerKvFormat | null
  peerDcpSize?: number | null
}): ParallelUiConstraints {
  const {
    mode,
    parallel,
    totalAttnLayers,
    totalGqaKvHeads,
    totalQHeads,
    isDecodeOnlyNode = false,
    forbidDcpReason = null,
    forbidPpReason = null,
    activeMainKvFormat = null,
    activeIndexerFormat = null,
    peerDcpSize = null,
  } = args
  const profile = getModeProfile(mode)
  const effectivePpForbid =
    forbidPpReason ?? (profile.isHiSparse ? 'HiSparse 不支持流水线并行 PP>1（vllm/config/vllm.py:2237）' : null)
  const ppDisabled: Partial<Record<PpSizeOption, string>> = {}
  for (const pp of PP_SIZE_OPTIONS) {
    if (effectivePpForbid && pp > 1) {
      ppDisabled[pp] = effectivePpForbid
    } else if (pp > totalAttnLayers) {
      ppDisabled[pp] = `pp_size=${pp} 大于 num_attention_layers=${totalAttnLayers}，存在空 Stage`
    }
  }

  const effectiveDcpForbid = resolveModeDcpForbidReason(
    mode,
    activeMainKvFormat,
    activeIndexerFormat,
    forbidDcpReason,
  )
  return {
    tpDisabled: resolveTpDisabled({ mode, parallel, totalGqaKvHeads, totalQHeads, activeMainKvFormat }),
    pcpDisabled: resolvePcpDisabled(mode, parallel, isDecodeOnlyNode),
    dcpDisabled: resolveDcpDisabled(mode, parallel, effectiveDcpForbid, peerDcpSize),
    ppDisabled,
  }
}

export function sanitizeParallelConfig(args: {
  mode: KvManagerMode
  parallel: KvParallelConfig
  totalAttnLayers: number
  totalGqaKvHeads: number
  totalQHeads: number
  isDecodeOnlyNode?: boolean
  forbidDcpReason?: string | null
  forbidPpReason?: string | null
  activeMainKvFormat?: MainKvFormat | null
  activeIndexerFormat?: IndexerKvFormat | null
}): KvParallelConfig {
  const {
    mode,
    totalAttnLayers,
    totalGqaKvHeads,
    totalQHeads,
    isDecodeOnlyNode = false,
    forbidDcpReason = null,
    forbidPpReason = null,
    activeMainKvFormat = null,
    activeIndexerFormat = null,
  } = args
  const profile = getModeProfile(mode)
  const baseSpec = getModeBaseModelSpec(mode)
  const effectiveDcpForbid = resolveModeDcpForbidReason(
    mode,
    activeMainKvFormat,
    activeIndexerFormat,
    forbidDcpReason,
  )
  const effectivePpForbid = forbidPpReason ?? (profile.isHiSparse ? 'HiSparse PP=1' : null)
  let tpSize = args.parallel.tpSize
  const pcpSize: PcpSizeOption = isDecodeOnlyNode ? 1 : args.parallel.pcpSize
  let ppSize: PpSizeOption = effectivePpForbid ? 1 : args.parallel.ppSize
  let dcpSize: DcpSizeOption = effectiveDcpForbid ? 1 : args.parallel.dcpSize

  const checkTp = (tp: TpSizeOption) =>
    baseSpec.attentionFamily === 'gqa'
      ? totalGqaKvHeads % tp === 0 || tp % totalGqaKvHeads === 0
      : totalQHeads % tp === 0
  if (!checkTp(tpSize)) {
    tpSize = [...TP_SIZE_OPTIONS].reverse().find(tp => tp <= tpSize && checkTp(tp)) ?? 1
  }
  if (ppSize > totalAttnLayers) {
    ppSize = [...PP_SIZE_OPTIONS].reverse().find(pp => pp <= totalAttnLayers) ?? 1
  }

  if (pcpSize === 1) {
    if (isNonHisparseSfa(mode)) {
      if (dcpSize > 1 && dcpSize !== tpSize) dcpSize = 1
    } else if (tpSize % dcpSize !== 0) {
      dcpSize = [...DCP_SIZE_OPTIONS].reverse().find(d => d <= dcpSize && tpSize % d === 0) ?? 1
    }
  } else {
    const valid = new Set<number>([1, pcpSize, tpSize * pcpSize])
    if (!valid.has(dcpSize)) {
      dcpSize = (valid.has(pcpSize) ? pcpSize : 1) as DcpSizeOption
    }
  }

  return { tpSize, pcpSize, dcpSize, ppSize }
}

function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0
}

function nearestPowerOfTwo(n: number, min: number, max: number): number {
  let p = min
  let best = min
  while (p <= max) {
    if (Math.abs(p - n) < Math.abs(best - n)) best = p
    p *= 2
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

function appendQuantFlashMlaConstraint(items: KvConstraintItem[], snap: KvManagerSnapshot): void {
  const baseSpec = getModeBaseModelSpec(snap.mode)
  if (
    baseSpec.attentionFamily !== 'sfa' ||
    snap.mainKvFormat === 'bf16' ||
    QUANT_FLASH_MLA_SUPPORTED_Q_HEADS.has(snap.localQHeads)
  ) {
    return
  }
  const candidates = Array.from(QUANT_FLASH_MLA_SUPPORTED_Q_HEADS)
    .map(lh => lh * snap.tpSize)
    .filter(qh => qh >= 2 && qh <= 256 && qh % 2 === 0)
  const nextQHeads = candidates.sort((a, b) => Math.abs(a - snap.qHeads) - Math.abs(b - snap.qHeads))[0] ?? 64
  items.push({
    id: 'quant-flashmla-q-heads',
    severity: 'warning',
    label: `local_q_heads=${snap.localQHeads} 不在 QuantFlashMLA 支持列表`,
    detail: `QuantFlashMLAConfig 要求 num_heads / tp_size = ${snap.qHeads} / ${snap.tpSize} = ${snap.localQHeads} ∈ {1,2,4,6,8,12,16,24,32,48,64,96,128}`,
    sourceRef: 'vllm_ascend/attention/flashmla.py:198',
    fix: { buttonLabel: `对齐 num_heads=${nextQHeads}`, patch: { realQHeads: nextQHeads } },
  })
}

function appendParallelTopologyNotes(items: KvConstraintItem[], snap: KvManagerSnapshot): void {
  const ws = snap.workerSlice
  const profile = getModeProfile(snap.mode)
  const baseSpec = getModeBaseModelSpec(snap.mode)
  const dcpSize = ws.parallel.dcpSize

  if (ws.worldSize > 1 || dcpSize > 1) {
    items.push({
      id: 'spmd-lockstep-blockpool',
      severity: 'info',
      label: `1 份 CPU BlockPool 锁步寻址 ${ws.worldSize} 张 NPU 独立 HBM（非跨卡共享物理显存）`,
      detail:
        'EngineCore 仅维护 1 个逻辑 BlockPool 分配 block_id；每张 NPU Worker 各自独立分配本地 kv_caches[0..num_blocks-1]，用同一 block_id 读写各自负责的层(PP) / 头(TP) / token分片(DCP)',
      sourceRef: 'vllm/v1/engine/core.py::plan_kv_cache',
    })
  }
  if (dcpSize > 1 && ws.parallel.pcpSize === 1 && !profile.isHiSparse && baseSpec.attentionFamily === 'sfa') {
    items.push({
      id: 'sfa-dcp-eq-tp',
      severity: 'info',
      label: `SFA 无 PCP 时锁定 dcp_size == tp_size=${ws.parallel.tpSize}`,
      detail: 'vllm-ascend SFA 在 pcp_size=1 时开启 DCP 要求占满整个 TP 组（dcp_size == tp_size），不允许取 TP 的真因子',
      sourceRef: 'vllm_ascend/feature_validation.py:154',
    })
  }
  if (dcpSize > 1 && !profile.isHiSparse && baseSpec.dcpIndexerMode === 'replicated' && snap.indexerLayers > 0) {
    items.push({
      id: 'glm53-replicated-indexer-dcp',
      severity: 'info',
      label: `${baseSpec.label} 开启 DCP 时：MLA 存本地 ${snap.blockSize} tokens，Indexer 复制存全量 ${snap.blockSize * dcpSize} tokens`,
      detail:
        'sfa_dcp_replicated_indexer_size = dcp_size：Indexer 设 dcp_sharded=True 以与 MLA 共享单张 BlockTable，同时每卡物理页放大 ×dcp_size 存全量索引',
      sourceRef: 'vllm_ascend/core/kv_cache_interface.py:463',
    })
  }
  if (profile.isHiSparse) {
    items.push({
      id: 'hisparse-pp1-dcp1',
      severity: 'info',
      label: 'HiSparse 锁定 PP=1, DCP=1；Host 源池与设备池拥有独立 BlockPool ID 空间',
      detail:
        'VllmConfig 禁止 HiSparse 开启 PP>1 或 DCP>1；HiSparseCoordinator 绑定独立 Host BlockPool (0..M-1) 与 Device BlockPool (0..N-1)',
      sourceRef: 'vllm/config/vllm.py:2237 & hisparse/coordinator.py:129',
    })
  }
  if (dcpSize > 1 && !profile.isHiSparse && baseSpec.usesKda && snap.kdaLayers > 0) {
    items.push({
      id: 'hybrid-mamba-dcp1',
      severity: 'info',
      label: `混合架构开启 DCP 时：MLA 按 ×${dcpSize} 切 N，KDA 状态组固定 dcp_world_size=1`,
      detail:
        '上游 MambaManager 禁止 DCP>1；vllm-ascend 在 Coordinator 中对 MambaSpec 单独覆写 dcp_world_size=1，仅 MLA 组按 dcp_size 扩块切分',
      sourceRef: 'patch_kv_cache_coordinator.py:189',
    })
  }
  if (dcpSize > 1 && requiresNativeC8ShardedQli(snap.mode)) {
    items.push({
      id: 'kimi-sharded-qli-c8',
      severity: 'info',
      label: `${baseSpec.label} 分片 Indexer 开启 DCP 时锁定原生 C8 QLI（禁用 BF16 / MXFP4）`,
      detail: 'Sharded Indexer 的跨卡 distributed_topk 要求原生 C8 QLI 路径（FP8+FP32 或 INT8+FP16）',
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
    appendQuantFlashMlaConstraint(items, snap)
    appendParallelTopologyNotes(items, snap)
    return items
  }
  if (snap.mode === 'paged' && snap.mainKvFormat === 'int8_c8') {
    const items = evaluateInt8QfaConstraints(snap, activeLayout, groupLogicalBlockSize)
    appendQuantFlashMlaConstraint(items, snap)
    appendParallelTopologyNotes(items, snap)
    return items
  }
  const items: KvConstraintItem[] = []
  appendQuantFlashMlaConstraint(items, snap)
  appendParallelTopologyNotes(items, snap)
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
