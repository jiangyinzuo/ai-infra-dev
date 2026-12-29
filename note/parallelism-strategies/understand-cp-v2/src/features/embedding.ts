import { rankId, projectionRows, prefillRanges, prefillWindowRanges, rankSeries, projectsNext, type Stage } from '../core/layout.ts'

// AscendVocabParallelEmbedding 的 STANDARD / PCP_X_TP。
// 默认词表先按 tp_rank 切，再按 pcp_rank 切。vocab shard index 与物理 rank 编号一般不同。
export function vocabShard(s: Stage, p: number, t: number) {
  const { vocabSize } = s
  const count = s.tp * s.pcp
  // 源码使用 lcm(DEFAULT_VOCAB_PADDING_SIZE, count) 对齐词表，默认粒度为 64。
  function gcd(a: number, b: number): number {
    return b === 0 ? a : gcd(b, a % b)
  }
  const alignment = 64 * count / gcd(64,count)
  const padded = Math.ceil(vocabSize / alignment) * alignment
  const width = padded / count
  const index = t * s.pcp + p
  const start = index * width
  return { index, width, start, alignment, padded, valid: Math.max(0, Math.min(width, vocabSize-start)) }
}

export function embeddingOwner(s: Stage, id: number) {
  const { width } = vocabShard(s,0,0)
  const shard = Math.floor(id / width)
  const p = shard % s.pcp
  const t = Math.floor(shard / s.pcp)
  return { p,t,rank:rankId(p,t,s.tp),local:id % width }
}

// 每个 tp_rank 都有独立的 pcp_group。所有列都查表，只有命中 ID 的卡提供该行向量。
// ReduceScatter 把每个 pcp_group 的部分和交给原 pcp_rank，随后在 tp_group 做 AllReduce。
export function embeddingGroups(s: Stage, p: number, owner: ReturnType<typeof embeddingOwner>) {
  const row = rankSeries(rankId(p,0,s.tp), 1, s.tp)
  const columns = Array.from({ length:s.tp }, (_,t) => ({
    group:rankSeries(t,s.tp,s.pcp), receiver:row.at(t), hit:t === owner.t,
  }))
  return { columns, row, target:row.at(owner.t) }
}

// 对照 _forward_with_token_exchange，按原始 pcp_rank 的顺序拼接输入。
export function embeddingPath(s: Stage, position: number, ids: number[], preferredPCP?: number) {
  const id = ids[position]
  const owner = embeddingOwner(s,id)
  const [rawLo, rawHi] = projectionRows(s, position)
  const hasOwners = rawHi > rawLo
  const lo = hasOwners ? rawLo : 0
  const hi = hasOwners ? rawHi : 1
  const p = preferredPCP !== undefined && lo <= preferredPCP && preferredPCP < hi ? preferredPCP : lo
  const useWindow = s.plan.startToken < s.tokens && position >= s.plan.startToken && position < s.tokens
  const positions = Array.from({ length:s.pcp }, (_,i) => {
    if (position >= s.tokens) return projectsNext(s,i) ? [position] : []
    const ranges = useWindow
      ? prefillWindowRanges(s.plan.startToken, s.tokens, s.pcp, s.dcp, i)
      : prefillRanges(Math.max(1, s.tokens), s.pcp, s.dcp, i)
    return ranges.flatMap(([a,b]) => Array.from({ length:b-a }, (_,j) => a+j))
  })
  // 单请求只补到各 PCP 行中的最大长度。null 表示填充，区别于有效的 ID 0。
  const width = Math.max(1, ...positions.map(xs => xs.length))
  const chunks = positions.map(xs => Array.from({ length:width }, (_,j) => {
    const pos = xs[j]
    if (pos === undefined) return null
    const value = ids[pos]
    return { pos, id:value, owner:embeddingOwner(s,value) }
  }))
  const gathered = chunks.flat()
  const local = chunks[p]
  return { id,owner,p,...embeddingGroups(s,p,owner),copies:Math.max(1, hi-lo),
    chunks,gathered,local,positions:positions[p],width }
}
