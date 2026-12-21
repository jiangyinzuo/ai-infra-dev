/**
 * Pure KV Cache Pooling (AscendStoreConnector) model matching vllm-ascend's
 * `pool_worker.py` and `kv_transfer.py` (`put_step`, `dcp_write_layout`, `block_write_sharding`).
 * Zero DOM dependencies so it can be unit-tested directly in Node.
 */
import {
  cachePosition,
  copiesPerKV,
  countInRange,
  kvCopiesInTP,
  rankLayout,
  type Rank,
  type Stage,
} from '../core/layout.ts'
import { sequence } from '../format.ts'

export interface PoolWriteSharding {
  shardRank: number
  shardSize: number
  blockSpan: number
}

export interface PoolStoreSummary {
  putStep: number
  kvGroups: number
  hbmCopies: number
  pDcp: number
  dDcp: number | null
  dcpMismatch: boolean
  tpMismatch: boolean
  dedupBadge: string
  shardingBadge: string
  keySpec: string
}

/**
 * Number of TP ranks sharing identical KV heads (`put_step` in `pool_worker.py`).
 * - MLA / MQA (`kvHeads = 1`): `put_step = tp` (all TP ranks share one Pool key `head_or_tp_rank = 0`)
 * - GQA (`1 < kvHeads < tp`): `put_step = tp / kvHeads`
 * - MHA (`kvHeads >= tp`): `put_step = 1` (each TP rank writes its own head shard)
 */
export function poolPutStep(s: Stage): number {
  return kvCopiesInTP(s)
}

/** Distinct `head_or_tp_rank` key groups stored in the pool per logical block. */
export function poolKeyHeadGroups(s: Stage): number {
  return Math.max(1, Math.round(s.tp / poolPutStep(s)))
}

/**
 * Exact write-sharding rule from `KVCacheStoreSendingThread.block_write_sharding` & `dcp_write_layout`:
 * - With `dcp > 1` and `put_step == tp` (MLA/MQA): block ownership rotates across the
 *   `(tp * pcp) / dcp` DCP replica groups so every `@dcp:{dcp_rank}` key has exactly ONE writer.
 * - With `dcp == 1`: blocks rotate across `pcp * put_step` replicas within each KV head group.
 */
export function poolWriteSharding(s: Stage, r: Rank): PoolWriteSharding {
  const putStep = poolPutStep(s)
  if (s.dcp > 1) {
    const blockSpan = s.dcp * s.interleave
    if (putStep === s.tp) {
      const groups = (s.tp * s.pcp) / s.dcp
      return { shardRank: r.group, shardSize: groups, blockSpan }
    }
    return { shardRank: 0, shardSize: 1, blockSpan }
  }
  const blockSpan = Math.max(1, s.interleave)
  const shardRank = r.p * putStep + (r.t % putStep)
  const shardSize = s.pcp * putStep
  return { shardRank, shardSize, blockSpan }
}

/**
 * Duty writer rank(s) in stage `s` that PUT position `pos` into the shared KV Pool Store.
 * Returns exactly `poolKeyHeadGroups(s)` writers (1 per distinct KV head group) with zero duplicate writes.
 */
export function poolWritersAt(s: Stage, pos: number): Rank[] {
  if (pos < 0 || pos >= s.plan.prefill) return []
  const n = s.tp * s.pcp
  const writers: Rank[] = []
  for (let id = 0; id < n; id++) {
    const r = rankLayout(s, id)
    if (countInRange(s, r, pos, pos + 1, true) === 0) continue
    const { shardRank, shardSize, blockSpan } = poolWriteSharding(s, r)
    const blockIdx = Math.floor(pos / blockSpan)
    if (blockIdx % shardSize === shardRank) {
      writers.push(r)
    }
  }
  return writers
}

/**
 * All reader rank(s) in stage `s` that GET/LOAD position `pos` from the shared KV Pool Store
 * into their local NPU HBM KVCache.
 */
export function poolReadersAt(s: Stage, pos: number): Rank[] {
  const limit = s.side === 'D' ? s.plan.prefix : s.plan.prefill
  if (pos < 0 || pos >= limit) return []
  const n = s.tp * s.pcp
  const readers: Rank[] = []
  for (let id = 0; id < n; id++) {
    const r = rankLayout(s, id)
    if (countInRange(s, r, pos, pos + 1, true) > 0) {
      readers.push(r)
    }
  }
  return readers
}

/** Short cell tag displayed inside a Pool Store cell (e.g. `P0` for single writer, `P0+` for multi-head-group writes). */
export function poolWriterTag(s: Stage, writers: Rank[]): string {
  if (!writers.length) return ''
  if (writers.length === 1) return `${s.side}${writers[0].id}`
  return `${s.side}${writers[0].id}+`
}

/** Human-readable tooltip explaining Pool Store key, deduplication, writers, and readers for one token position. */
export function poolCellTooltip(
  writerStage: Stage,
  readerStage: Stage,
  pos: number,
  char: string,
  writers: Rank[],
  readers: Rank[],
  phase: string,
): string {
  const { shard } = cachePosition(pos, writerStage.dcp, writerStage.interleave)
  const writerNames = writers.map(r => `${writerStage.side}${r.id}`).join('、')
  const readerNames = readers.length <= 4
    ? readers.map(r => `${readerStage.side}${r.id}`).join('、')
    : `${readerStage.side}${readers[0].id} 等 ${readers.length} 卡`
  const keyInfo = writerStage.dcp > 1 ? `@dcp:${shard}` : 'Block Hash Key'
  const statusText =
    phase === 'empty'
      ? '尚未写入池化 Store'
      : phase === 'receiving'
        ? `正在由 ${writerNames} 写入（Put）`
        : phase === 'reading'
          ? `正被 ${readerNames} 并发读取（Load）`
          : `已驻留池化 Store（由 ${writerNames} 去重写入）`
  const hbmCopies = copiesPerKV(writerStage)
  const dedupNote = hbmCopies > 1 ? ` · ${hbmCopies} 份 HBM 副本去重存 1 份` : ''
  return `KV 池化 Store · 位置 ${pos}「${char}」 · ${keyInfo} · ${statusText}${dedupNote}`
}

export function poolStoreSummary(stages: Stage[]): PoolStoreSummary {
  const [writer, decode] = stages
  const putStep = poolPutStep(writer)
  const kvGroups = poolKeyHeadGroups(writer)
  const hbmCopies = copiesPerKV(writer)
  const pDcp = writer.dcp
  const dDcp = decode ? decode.dcp : null
  const dcpMismatch = Boolean(decode && writer.dcp !== decode.dcp)
  const tpMismatch = Boolean(decode && writer.tp !== decode.tp)

  const dedupBadge =
    writer.model === 'mla' || writer.model === 'mqa'
      ? hbmCopies > 1
        ? `${writer.model.toUpperCase()} 去重：${hbmCopies}× HBM 副本 → 池存 1 份（put_step=${putStep}）`
        : `${writer.model.toUpperCase()} 无副本（dcp_size=${pDcp}）：每个 dcp_rank 写 1 份（put_step=${putStep}）`
      : putStep > 1
        ? `${writer.model.toUpperCase()} 按 head_or_tp_rank=0..${kvGroups - 1} 去重（put_step=${putStep}，${hbmCopies}×→1×）`
        : `${writer.model.toUpperCase()} 按 head_or_tp_rank=0..${kvGroups - 1} 写入${writer.pcp > 1 ? `（pcp_size=${writer.pcp} 轮换去重）` : ''}`

  const shardingBadge =
    pDcp > 1
      ? dcpMismatch
        ? `P 按 dcp_size=${pDcp}（@dcp:0..${pDcp - 1}）写入，D（dcp_size=${dDcp}）按逻辑 Block 读取`
        : `按 @dcp:0..${pDcp - 1} 存储（dcp_size=${pDcp}）`
      : decode && tpMismatch
        ? `跨 TP 共享池（P tp_size=${writer.tp} → D tp_size=${decode.tp}）`
        : '按 Block Hash PoolKey 存储'

  const headPart = kvGroups === 1 ? 'head=0' : `head=0..${kvGroups - 1}`
  const dcpPart = pDcp > 1 ? `, dcp=0..${pDcp - 1}` : ''
  const keySpec = `Key(hash, ${headPart}${dcpPart})`

  return {
    putStep,
    kvGroups,
    hbmCopies,
    pDcp,
    dDcp,
    dcpMismatch,
    tpMismatch,
    dedupBadge,
    shardingBadge,
    keySpec,
  }
}

/** Count how many unique positions in `[0, limit)` are written by each rank (useful for verification & tooltips). */
export function poolWriterCounts(s: Stage): number[] {
  const counts = sequence(s.tp * s.pcp, () => 0)
  for (let pos = 0; pos < s.plan.prefill; pos++) {
    for (const r of poolWritersAt(s, pos)) {
      counts[r.id]++
    }
  }
  return counts
}
