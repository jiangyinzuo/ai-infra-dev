import type { IndexerKvFormat, KvManagerMode, MainKvFormat } from './kvManagerModel.ts'

export type TpSizeOption = 1 | 2 | 4 | 8
export type PcpSizeOption = 1 | 2 | 4
export type DcpSizeOption = 1 | 2 | 4 | 8
export type PpSizeOption = 1 | 2 | 4

export const TP_SIZE_OPTIONS: readonly TpSizeOption[] = [1, 2, 4, 8]
export const PCP_SIZE_OPTIONS: readonly PcpSizeOption[] = [1, 2, 4]
export const DCP_SIZE_OPTIONS: readonly DcpSizeOption[] = [1, 2, 4, 8]
export const PP_SIZE_OPTIONS: readonly PpSizeOption[] = [1, 2, 4]

/** QuantFlashMLAConfig.SUPPORTED_Q_HEADS (vllm_ascend/attention/flashmla.py:190). */
export const QUANT_FLASH_MLA_SUPPORTED_Q_HEADS: ReadonlySet<number> = new Set([
  1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128,
])

export interface KvParallelConfig {
  tpSize: TpSizeOption
  pcpSize: PcpSizeOption
  dcpSize: DcpSizeOption
  ppSize: PpSizeOption
}

export interface KvParallelRankCursor {
  tpRank: number
  pcpRank: number
  ppRank: number
}

export const DEFAULT_PARALLEL_CONFIG: KvParallelConfig = {
  tpSize: 1,
  pcpSize: 1,
  dcpSize: 1,
  ppSize: 1,
}

export const DEFAULT_RANK_CURSOR: KvParallelRankCursor = {
  tpRank: 0,
  pcpRank: 0,
  ppRank: 0,
}

export interface ParallelUiConstraints {
  tpDisabled: Partial<Record<TpSizeOption, string>>
  pcpDisabled: Partial<Record<PcpSizeOption, string>>
  dcpDisabled: Partial<Record<DcpSizeOption, string>>
  ppDisabled: Partial<Record<PpSizeOption, string>>
}

export interface KvWorkerSliceView {
  parallel: KvParallelConfig
  cursor: KvParallelRankCursor
  worldSize: number
  /** PP-major, PCP, TP flattened global worker rank (`vllm/distributed/parallel_state.py:2316`). */
  globalRank: number
  dcpRank: number
  totalAttnLayers: number
  stageAttnLayers: number
  stageLayerStart: number
  stageLayerEnd: number
  totalIndexerLayers: number
  stageIndexerLayers: number
  totalKdaLayers: number
  stageKdaLayers: number
  totalKvHeads: number
  localKvHeads: number
  kvHeadStart: number
  kvHeadEnd: number
  kvTpReplicas: number
  physicalBlockSize: number
  logicalBlockSize: number
  axisCutSummary: string
}

function partitionStageRange(
  totalCount: number,
  ppSize: number,
  ppRank: number,
): { count: number; start: number; end: number } {
  if (totalCount <= 0) return { count: 0, start: 0, end: -1 }
  const stages = Math.max(1, ppSize)
  const rank = Math.max(0, Math.min(stages - 1, ppRank))
  const base = Math.floor(totalCount / stages)
  const rem = totalCount % stages
  const count = base + (rank < rem ? 1 : 0)
  const start = rank * base + Math.min(rank, rem)
  return { count, start, end: start + count - 1 }
}

/**
 * Exact vLLM DCP rank mapping (vllm/config/parallel.py:647-653, 891-901):
 * - When pcp_size == 1: DCP reuses TP ranks -> dcp_rank = tp_rank % dcp_size.
 * - When pcp_size > 1:
 *   - dcp_size == 1 -> 0
 *   - dcp_size == pcp_size -> pcp_rank
 *   - dcp_size == tp_size * pcp_size -> pcp_rank * tp_size + tp_rank
 */
export function computeWorkerDcpRank(parallel: KvParallelConfig, cursor: KvParallelRankCursor): number {
  const { tpSize, pcpSize, dcpSize } = parallel
  if (dcpSize <= 1) return 0
  if (pcpSize === 1) return cursor.tpRank % dcpSize
  if (dcpSize === pcpSize) return cursor.pcpRank % dcpSize
  return (cursor.pcpRank * tpSize + cursor.tpRank) % dcpSize
}

export function clampRankCursor(parallel: KvParallelConfig, cursor: KvParallelRankCursor): KvParallelRankCursor {
  return {
    tpRank: Math.max(0, Math.min(parallel.tpSize - 1, cursor.tpRank)),
    pcpRank: Math.max(0, Math.min(parallel.pcpSize - 1, cursor.pcpRank)),
    ppRank: Math.max(0, Math.min(parallel.ppSize - 1, cursor.ppRank)),
  }
}

function isHiSparseMode(mode: KvManagerMode): boolean {
  return mode === 'glm53_c8_hisparse' || mode === 'hisparse' || mode === 'kimi_k31_hisparse'
}

function isSfaSparseMlaMode(mode: KvManagerMode): boolean {
  return mode === 'glm53' || mode === 'glm53_flash' || mode === 'kimi_k31'
}

export function resolveDcpIndexerFormatDisabled(
  mode: KvManagerMode,
  dcpSize: number,
): Partial<Record<IndexerKvFormat, string>> {
  if (mode !== 'kimi_k31' || dcpSize <= 1) return {}
  const reason = `Kimi K3.1 开启 dcp_size=${dcpSize} 时分片 Indexer 仅支持原生 C8 QLI（FP8+FP32 / INT8+FP16），不支持 MXFP4+E8M0 与 BF16（indexer.py:1241）`
  return { mxfp4_e8m0: reason, bf16: reason }
}

export function resolveModeMainFormatDisabled(
  mode: KvManagerMode,
  dcpSize: number,
): Partial<Record<MainKvFormat, string>> {
  if (mode === 'glm53' || mode === 'kimi_k31') {
    return {
      hif8: 'HIF8 稀疏 MLA 要求 NoPE (qk_rope_head_dim=0)，当前模型 qk_rope_head_dim=64（sfa_v1.py:1255）',
    }
  }
  if (mode === 'glm53_c8_hisparse') {
    return {
      tq4: 'Ascend HiSparse 不支持 TurboQuant TQ4（sfa_hisparse.py:252）',
    }
  }
  if (mode === 'glm53_flash') {
    const out: Partial<Record<MainKvFormat, string>> = {
      tq4: 'TurboQuant TQ4 要求 qk_rope_head_dim=64，GLM-5.3-Flash 为 NoPE qk_rope_head_dim=0（turboquant/config.py:52）',
    }
    if (dcpSize > 1) {
      out.hif8 = `dcp_size=${dcpSize}>1 时不支持 HIF8（--kv-cache-dtype hif8 暂不支持 DCP，hif8_c8.py:30）`
    }
    return out
  }
  return {}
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

function resolveModeDcpForbidReason(
  mode: KvManagerMode,
  activeMainKvFormat: MainKvFormat | null,
  activeIndexerFormat: IndexerKvFormat | null,
  externalForbidReason: string | null,
): string | null {
  if (externalForbidReason) return externalForbidReason
  if (mode === 'paged') {
    return 'GQA/MQA 注意力后端不支持 DCP（vllm_ascend/feature_validation.py:172）'
  }
  if (isHiSparseMode(mode)) {
    return 'Ascend HiSparse 不支持 DCP（vllm/config/vllm.py:2240 & sfa_hisparse.py:261）'
  }
  if (activeMainKvFormat === 'hif8') {
    return '当前 main_kv_format=HIF8 不支持 DCP（hif8_c8.py:30；请先切换为 C8 或 BF16）'
  }
  if (
    mode === 'kimi_k31' &&
    activeIndexerFormat !== null &&
    activeIndexerFormat !== 'fp8_fp32' &&
    activeIndexerFormat !== 'int8_fp16'
  ) {
    return `Kimi K3.1 当前 indexer_format=${activeIndexerFormat} 不支持 DCP 分片，请先切为 FP8+FP32 或 INT8+FP16（indexer.py:1241）`
  }
  return null
}

function resolveTpDcpLockReason(mode: KvManagerMode, parallel: KvParallelConfig, tp: TpSizeOption): string | null {
  if (parallel.dcpSize <= 1) return null
  if (parallel.pcpSize === 1) {
    if (isSfaSparseMlaMode(mode) && tp !== parallel.dcpSize) {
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
  const tpDisabled: Partial<Record<TpSizeOption, string>> = {}
  const isQuantMla = mode !== 'paged' && activeMainKvFormat !== null && activeMainKvFormat !== 'bf16'

  for (const tp of TP_SIZE_OPTIONS) {
    if (mode === 'paged') {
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
  for (const pcp of PCP_SIZE_OPTIONS) {
    if (isDecodeOnlyNode && pcp > 1) {
      pcpDisabled[pcp] = 'Decode 节点不执行长上下文 Prefill 切分，pcp_size 固定为 1'
    } else if (parallel.dcpSize > 1) {
      if (pcp === 1) {
        if (isSfaSparseMlaMode(mode) && parallel.dcpSize !== parallel.tpSize) {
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
  for (const dcp of DCP_SIZE_OPTIONS) {
    if (forbidDcpReason && dcp > 1) {
      dcpDisabled[dcp] = forbidDcpReason
    } else if (mode === 'glm53' && peerDcpSize !== null && peerDcpSize > 1 && dcp > 1 && dcp !== peerDcpSize) {
      dcpDisabled[dcp] =
        `GLM-5.3 复制型 Indexer 在对端 dcp_size=${peerDcpSize}>1 时，本端 dcp_size 仅支持 1 或 ${peerDcpSize}，否则尾块扩展页数不齐（push_worker.py:732 / pull_worker.py:976）`
    } else if (parallel.pcpSize === 1) {
      if (isSfaSparseMlaMode(mode) && dcp > 1 && dcp !== parallel.tpSize) {
        dcpDisabled[dcp] =
          `SFA 模型在 pcp_size=1 时开启 DCP 必须满足 dcp_size(${dcp}) == tp_size(${parallel.tpSize})（feature_validation.py:154）`
      } else if (parallel.tpSize % dcp !== 0) {
        dcpDisabled[dcp] = `pcp_size=1 时 DCP 复用 TP 进程，必须满足 tp_size(${parallel.tpSize}) % dcp_size(${dcp}) == 0（vllm/config/parallel.py:893）`
      }
    } else {
      const valid = new Set<number>([1, parallel.pcpSize, parallel.tpSize * parallel.pcpSize])
      if (!valid.has(dcp)) {
        const allowedList = Array.from(valid)
          .filter(v => v <= 8)
          .sort((a, b) => a - b)
          .join(', ')
        dcpDisabled[dcp] = `pcp_size=${parallel.pcpSize} 时 dcp_size 只能取 {${allowedList}}（1 / pcp_size / tp_size×pcp_size，vllm/config/parallel.py:895）`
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
  const effectivePpForbid =
    forbidPpReason ?? (isHiSparseMode(mode) ? 'HiSparse 不支持流水线并行 PP>1（vllm/config/vllm.py:2237）' : null)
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
  const effectiveDcpForbid = resolveModeDcpForbidReason(
    mode,
    activeMainKvFormat,
    activeIndexerFormat,
    forbidDcpReason,
  )
  const effectivePpForbid = forbidPpReason ?? (isHiSparseMode(mode) ? 'HiSparse PP=1' : null)
  let tpSize = args.parallel.tpSize
  const pcpSize: PcpSizeOption = isDecodeOnlyNode ? 1 : args.parallel.pcpSize
  let ppSize: PpSizeOption = effectivePpForbid ? 1 : args.parallel.ppSize
  let dcpSize: DcpSizeOption = effectiveDcpForbid ? 1 : args.parallel.dcpSize

  const checkTp = (tp: TpSizeOption) =>
    mode === 'paged' ? totalGqaKvHeads % tp === 0 || tp % totalGqaKvHeads === 0 : totalQHeads % tp === 0
  if (!checkTp(tpSize)) {
    tpSize = [...TP_SIZE_OPTIONS].reverse().find(tp => tp <= tpSize && checkTp(tp)) ?? 1
  }

  if (ppSize > totalAttnLayers) {
    ppSize = [...PP_SIZE_OPTIONS].reverse().find(pp => pp <= totalAttnLayers) ?? 1
  }

  if (pcpSize === 1) {
    if (isSfaSparseMlaMode(mode)) {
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

function computeKvTpReplicas(isGqa: boolean, parallel: KvParallelConfig, totalGqaKvHeads: number): number {
  if (isGqa) {
    return parallel.tpSize > totalGqaKvHeads ? Math.max(1, Math.floor(parallel.tpSize / totalGqaKvHeads)) : 1
  }
  if (parallel.pcpSize === 1) return Math.max(1, Math.floor(parallel.tpSize / parallel.dcpSize))
  if (parallel.dcpSize === 1) return parallel.tpSize * parallel.pcpSize
  if (parallel.dcpSize === parallel.pcpSize) return parallel.tpSize
  return 1
}

function buildAxisCutSummary(args: {
  isGqa: boolean
  parallel: KvParallelConfig
  attnRange: { count: number; start: number; end: number }
  totalAttnLayers: number
  kvTpReplicas: number
  kvHeadStart: number
  kvHeadEnd: number
  localKvHeads: number
  totalKvHeads: number
  logicalBlockSize: number
  physicalBlockSize: number
}): string {
  const {
    isGqa,
    parallel,
    attnRange,
    totalAttnLayers,
    kvTpReplicas,
    kvHeadStart,
    kvHeadEnd,
    localKvHeads,
    totalKvHeads,
    logicalBlockSize,
    physicalBlockSize,
  } = args
  const parts: string[] = []
  if (parallel.ppSize > 1) {
    parts.push(`PP 切 L: Layer ${attnRange.start}–${attnRange.end} (${attnRange.count}/${totalAttnLayers}层)`)
  }
  if (parallel.tpSize > 1) {
    if (isGqa) {
      parts.push(
        kvTpReplicas > 1
          ? `TP 切 H: head ${kvHeadStart} (复制 ×${kvTpReplicas})`
          : `TP 切 H: head ${kvHeadStart}–${kvHeadEnd} (${localKvHeads}/${totalKvHeads}头)`,
      )
    } else {
      parts.push(kvTpReplicas > 1 ? `TP: MLA H=1 (×${kvTpReplicas} 副本)` : `TP: MLA H=1 (TP 复用 DCP)`)
    }
  }
  if (parallel.dcpSize > 1) {
    parts.push(`DCP 切 N: 逻辑块 ${logicalBlockSize} = ${parallel.dcpSize}×物理 ${physicalBlockSize} tokens`)
  }
  if (parallel.pcpSize > 1) {
    parts.push(
      parallel.dcpSize === 1
        ? `PCP: Prefill 切 ${parallel.pcpSize} 段（KV 未沿 N 切分）`
        : `PCP: Prefill 切 ${parallel.pcpSize} 段（联动 DCP=${parallel.dcpSize} 切 N）`,
    )
  }
  return parts.join('，') || '单卡全量持有 [L, B, N, H, C]'
}

export function computeWorkerSlice(args: {
  mode: KvManagerMode
  parallel: KvParallelConfig
  cursor: KvParallelRankCursor
  totalAttnLayers: number
  totalIndexerLayers: number
  totalKdaLayers: number
  totalGqaKvHeads: number
  physicalBlockSize: number
}): KvWorkerSliceView {
  const { mode, parallel, totalAttnLayers, totalIndexerLayers, totalKdaLayers, totalGqaKvHeads, physicalBlockSize } =
    args
  const cursor = clampRankCursor(parallel, args.cursor)
  const worldSize = parallel.tpSize * parallel.pcpSize * parallel.ppSize
  const globalRank = cursor.ppRank * (parallel.pcpSize * parallel.tpSize) + cursor.pcpRank * parallel.tpSize + cursor.tpRank
  const dcpRank = computeWorkerDcpRank(parallel, cursor)

  const attnRange = partitionStageRange(totalAttnLayers, parallel.ppSize, cursor.ppRank)
  const idxRange = partitionStageRange(totalIndexerLayers, parallel.ppSize, cursor.ppRank)
  const kdaRange = partitionStageRange(totalKdaLayers, parallel.ppSize, cursor.ppRank)

  const isGqa = mode === 'paged'
  const totalKvHeads = isGqa ? totalGqaKvHeads : 1
  const localKvHeads = isGqa ? Math.max(1, Math.floor(totalGqaKvHeads / parallel.tpSize)) : 1
  const kvTpReplicas = computeKvTpReplicas(isGqa, parallel, totalGqaKvHeads)
  const kvHeadGroupIdx = isGqa ? Math.floor(cursor.tpRank / kvTpReplicas) : 0
  const kvHeadStart = isGqa ? kvHeadGroupIdx * localKvHeads : 0
  const kvHeadEnd = kvHeadStart + localKvHeads - 1
  const logicalBlockSize = physicalBlockSize * parallel.dcpSize

  return {
    parallel,
    cursor,
    worldSize,
    globalRank,
    dcpRank,
    totalAttnLayers,
    stageAttnLayers: attnRange.count,
    stageLayerStart: attnRange.start,
    stageLayerEnd: attnRange.end,
    totalIndexerLayers,
    stageIndexerLayers: idxRange.count,
    totalKdaLayers,
    stageKdaLayers: kdaRange.count,
    totalKvHeads,
    localKvHeads,
    kvHeadStart,
    kvHeadEnd,
    kvTpReplicas,
    physicalBlockSize,
    logicalBlockSize,
    axisCutSummary: buildAxisCutSummary({
      isGqa,
      parallel,
      attnRange,
      totalAttnLayers,
      kvTpReplicas,
      kvHeadStart,
      kvHeadEnd,
      localKvHeads,
      totalKvHeads,
      logicalBlockSize,
      physicalBlockSize,
    }),
  }
}
