import { getModeBaseModelSpec, type KvManagerMode } from './kvModelRegistry.ts'

export type TpSizeOption = 1 | 2 | 4 | 8
export type PcpSizeOption = 1 | 2 | 4
export type DcpSizeOption = 1 | 2 | 4 | 8
export type PpSizeOption = 1 | 2 | 4

export const TP_SIZE_OPTIONS: readonly TpSizeOption[] = [1, 2, 4, 8]
export const PCP_SIZE_OPTIONS: readonly PcpSizeOption[] = [1, 2, 4]
export const DCP_SIZE_OPTIONS: readonly DcpSizeOption[] = [1, 2, 4, 8]
export const PP_SIZE_OPTIONS: readonly PpSizeOption[] = [1, 2, 4]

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
 * Exact vLLM DCP rank mapping (`vllm/config/parallel.py:647-653, 891-901`):
 * - When `pcp_size == 1`: DCP reuses TP ranks -> `dcp_rank = tp_rank % dcp_size`.
 * - When `pcp_size > 1`:
 *   - `dcp_size == 1` -> `0`
 *   - `dcp_size == pcp_size` -> `pcp_rank`
 *   - `dcp_size == tp_size * pcp_size` -> `pcp_rank * tp_size + tp_rank`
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

  const isGqa = getModeBaseModelSpec(mode).attentionFamily === 'gqa'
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
