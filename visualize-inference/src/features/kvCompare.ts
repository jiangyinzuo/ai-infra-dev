/**
 * Pure comparison logic explaining WHY two ranks in the same stage hold
 * identical or different KVCache contents:
 *   identical KVCache  <=>  same `dcp_rank` (token shard) AND same KV head group (`head_or_tp_rank`).
 */
import { kvCopiesInTP, type Rank, type Stage } from '../core/layout.ts'
import { rangeText } from '../format.ts'

export type KvCompareKind = 'ref' | 'same' | 'diff-shard' | 'diff-head' | 'diff-both'
export type CoordTone = 'none' | 'match' | 'diff-shard' | 'diff-head'

export interface RankKvComparison {
  kind: KvCompareKind
  sameShard: boolean
  sameKvHead: boolean
  headGroup: number
  replicaInHeadGroup: number
  putStep: number
  /** Compact KVCache conclusion badge shown beside the rank ID (`基准` / `KVCache 相同` / `KVCache 不同`) */
  badge: string
  /** Explicit DCP shard breakdown tag (`dcp_rank=0, 相同` / `dcp_rank=1, 不同`) */
  dcpShardTag: string
  /** Explicit KVHead breakdown tag (`KVHead=0, 相同` / `KVHead=1, 不同` / `KVHead=共享(MLA), 相同`) */
  kvHeadTag: string
  /** Per-rank concrete formula evaluation: `head_or_tp_rank = t // put_step = g` */
  headGroupExpr: string
  /** Per-rank concrete formula evaluation: `tp_rank % put_step = t % put_step = r` */
  replicaExpr: string
  /** Full human-readable tooltip explaining why this rank matches or differs from `ref` */
  reason: string
  /** Per-coordinate highlight tones inside the Rank / Group cell */
  tpTone: CoordTone
  pcpTone: CoordTone
  dcpTone: CoordTone
  kvHeadTone: CoordTone
}

export interface TpHeadFormulaExamples {
  putStep: number
  numGroups: number
  headGroupExample: string
  replicaExample: string
}

/** Build live concrete TP-axis examples for `head_or_tp_rank = tp_rank // put_step` and `tp_rank % put_step`. */
export function buildTpHeadFormulaExamples(s: Stage): TpHeadFormulaExamples {
  const putStep = kvCopiesInTP(s)
  const numGroups = Math.max(1, Math.round(s.tp / putStep))

  const groupParts: string[] = []
  const maxGroups = Math.min(numGroups, 3)
  for (let g = 0; g < maxGroups; g++) {
    const start = g * putStep
    const end = start + putStep - 1
    const tpList =
      putStep === 1
        ? `${start}`
        : putStep <= 4
          ? Array.from({ length: putStep }, (_, i) => start + i).join(',')
          : `${start}..${end}`
    groupParts.push(`tp=${tpList} → ${g}`)
  }
  const suffix = numGroups > maxGroups ? ' …' : ''
  const mlaNote = s.model === 'mla' && s.tp > 1 ? '（全共用 1 份 MLA 共享 KV）' : ''
  const headGroupExample = `例：${groupParts.join('；')}${suffix}${mlaNote}`

  let replicaExample: string
  if (putStep === 1) {
    replicaExample = '例：put_step=1，余数恒为 0（TP 卡之间无重复 KV head）'
  } else if (numGroups === 1) {
    const shown = Math.min(putStep, 4)
    const pairs = Array.from({ length: shown }, (_, i) => `tp=${i}→第${i}副本`).join('，')
    replicaExample = `例：${pairs}${putStep > shown ? ' …' : ''}`
  } else {
    const shownGroups = Math.min(numGroups, 2)
    const parts: string[] = []
    for (let g = 0; g < shownGroups; g++) {
      const start = g * putStep
      const tps =
        putStep <= 3
          ? Array.from({ length: putStep }, (_, i) => start + i).join(',')
          : `${start}..${start + putStep - 1}`
      const reps =
        putStep <= 3
          ? Array.from({ length: putStep }, (_, i) => i).join(',')
          : `0..${putStep - 1}`
      parts.push(`组${g}(tp=${tps})→${reps}`)
    }
    replicaExample = `例：${parts.join('；')}${numGroups > shownGroups ? ' …' : ''}`
  }

  return { putStep, numGroups, headGroupExample, replicaExample }
}

export function compareRankKvCache(s: Stage, r: Rank, ref: Rank): RankKvComparison {
  const putStep = kvCopiesInTP(s)
  const headGroup = Math.floor(r.t / putStep)
  const replicaInHeadGroup = r.t % putStep
  const refHeadGroup = Math.floor(ref.t / putStep)
  const sameShard = r.shard === ref.shard
  const sameKvHead = headGroup === refHeadGroup
  const isRef = r.id === ref.id

  const kind: KvCompareKind = isRef
    ? 'ref'
    : sameShard && sameKvHead
      ? 'same'
      : !sameShard && sameKvHead
        ? 'diff-shard'
        : sameShard && !sameKvHead
          ? 'diff-head'
          : 'diff-both'

  const dcpTone: CoordTone = sameShard ? 'match' : 'diff-shard'
  const kvHeadTone: CoordTone = sameKvHead ? 'match' : 'diff-head'

  // Highlight `pcp_rank` / `tp_rank` specifically when they drive the shard or KV-head match/diff.
  let pcpTone: CoordTone = 'none'
  let tpTone: CoordTone = 'none'

  if (s.pcp > 1 && s.dcp === s.pcp) {
    // DCP = PCP: `dcp_rank === pcp_rank`, so pcp_rank directly determines the token shard.
    pcpTone = sameShard ? 'match' : 'diff-shard'
    if (!sameKvHead) {
      tpTone = 'diff-head'
    } else if (s.tp > 1) {
      tpTone = 'match'
    }
  } else if (s.pcp > 1 && s.dcp === s.pcp * s.tp) {
    // DCP = PCP * TP: both pcp_rank and tp_rank participate in `dcp_rank = p * TP + t`.
    pcpTone = r.p === ref.p ? 'match' : 'diff-shard'
    if (!sameKvHead) {
      tpTone = 'diff-head'
    } else {
      tpTone = r.t === ref.t ? 'match' : 'diff-shard'
    }
  } else if (s.pcp === 1 && s.dcp > 1) {
    // Standalone DCP: `dcp_rank = tp_rank % dcp`.
    if (!sameKvHead) {
      tpTone = 'diff-head'
    } else {
      tpTone = sameShard ? 'match' : 'diff-shard'
    }
  } else {
    // DCP = 1: sequence is not sharded across ranks; only KV head differs across TP when put_step < tp.
    if (!sameKvHead) {
      tpTone = 'diff-head'
    } else if (s.tp > 1 && putStep > 1) {
      tpTone = 'match'
    }
  }

  const refName = `${s.side}${ref.id}`
  const rankName = `${s.side}${r.id}`
  const headDesc = s.model === 'mla' ? 'MLA 共享压缩 KV' : `KVHead=${rangeText(r.kv)}`
  const kvHeadValue = s.model === 'mla' ? '共享(MLA)' : rangeText(r.kv)

  const dcpShardTag = isRef
    ? `dcp_rank=${r.shard}`
    : `dcp_rank=${r.shard}, ${sameShard ? '相同' : '不同'}`
  const kvHeadTag = isRef
    ? `KVHead=${kvHeadValue}`
    : `KVHead=${kvHeadValue}, ${sameKvHead ? '相同' : '不同'}`

  let badge: string
  let reason: string
  if (kind === 'ref') {
    badge = '基准'
    reason = `当前对比基准卡 ${rankName}（DCP分片 dcp_rank=${r.shard}，${headDesc}）；点击其他卡可切换基准`
  } else if (kind === 'same') {
    badge = 'KVCache 相同'
    const shardWhy =
      s.dcp === 1
        ? '未开 DCP（dcp_rank 均为 0，存全量序列）'
        : s.pcp > 1 && s.dcp === s.pcp
          ? `同 pcp_rank=${r.p} ⇒ dcp_rank=${r.shard} 相同`
          : `dcp_rank=${r.shard} 相同`
    const headWhy =
      s.model === 'mla'
        ? 'MLA 不同 tp_rank 共用同一份压缩 KV'
        : `同属 KVHead=${rangeText(r.kv)}（put_step=${putStep}）`
    reason = `${rankName} 与 ${refName} KVCache 相同：${shardWhy}，且${headWhy}`
  } else if (kind === 'diff-shard') {
    badge = 'KVCache 不同'
    const shardWhy =
      s.pcp > 1 && s.dcp === s.pcp
        ? `pcp_rank=${r.p} ≠ ${ref.p} 导致 DCP分片 dcp_rank=${r.shard} ≠ ${ref.shard}`
        : `DCP分片 dcp_rank=${r.shard} ≠ ${ref.shard}`
    reason = `${rankName} 与 ${refName} KVCache 不同：${shardWhy}（KVHead 相同）`
  } else if (kind === 'diff-head') {
    badge = 'KVCache 不同'
    reason = `${rankName} 与 ${refName} KVCache 不同：DCP分片相同（dcp_rank=${r.shard}），但 KVHead=${rangeText(r.kv)} ≠ ${rangeText(ref.kv)}`
  } else {
    badge = 'KVCache 不同'
    reason = `${rankName} 与 ${refName} KVCache 不同：DCP分片 dcp_rank=${r.shard} ≠ ${ref.shard}，且 KVHead=${rangeText(r.kv)} ≠ ${rangeText(ref.kv)}`
  }

  const headGroupExpr = `head_or_tp_rank = tp_rank // put_step = ${headGroup}`
  const replicaExpr = `tp_rank % put_step = ${replicaInHeadGroup}`

  return {
    kind,
    sameShard,
    sameKvHead,
    headGroup,
    replicaInHeadGroup,
    putStep,
    badge,
    dcpShardTag,
    kvHeadTag,
    headGroupExpr,
    replicaExpr,
    reason,
    tpTone,
    pcpTone,
    dcpTone,
    kvHeadTone,
  }
}
