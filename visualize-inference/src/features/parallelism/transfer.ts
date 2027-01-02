import { cacheOwners, copiesPerKV, headOwners, headRange, rankId, rankLayout, type Range, type Rank, type Stage } from '../../core/layout.ts'

export type TransferMode = 'push' | 'pull'
export type TransferPart = { heads:Range; sourceAt:(position:number) => number }

// 普通 Mooncake，单层、单请求，无前缀命中。只推演历史行的来源，不推断物理页地址。
export function transferLimit(p:Stage, d:Stage) {
  if (p.model === 'mla') return ''
  if (p.dcp > 1 || d.dcp > 1) return '当前后端对非 MLA 的 KVCache 传输要求两端 DCP = 1。'
  if (Math.max(p.tp,d.tp) % Math.min(p.tp,d.tp)) return '普通多头传输要求 P、D 的 TP 互为整数倍。'
  return ''
}

// 对照 push_worker.py 的分区选择和 pull_worker.py 的候选组轮转。
// 工作进程按 TP 优先、PCP 在内编号，网页的 P 卡号则是 p * TP + t。
// Pull 的单请求在本批中序号为 0，选择第一组等价副本。
export function transferParts(p:Stage, d:Stage, receiver:Rank, mode:TransferMode): TransferPart[] {
  if (transferLimit(p,d)) return []
  const push = mode === 'push'
  if (p.model === 'mla') {
    const replicas = p.tp * p.pcp / p.dcp
    const group = push ? (receiver.t * d.pcp + receiver.p) % replicas : 0
    return [{ heads:receiver.kv, sourceAt(position) {
      if (p.dcp === 1) return rankId(group % p.pcp,Math.floor(group/p.pcp),p.tp)
      // 先选 dcp_group 副本，再由位置确定 dcp_rank。D 端是否接收这行由 D 的布局独立决定。
      return cacheOwners(p,position,0).at(group)
    }}]
  }

  // 多头路径按 P/D 的本地 KV 头区间求交。两端每卡都只有一个头时，
  // 连接器按较小的 TP 推断用于传输的头数，允许同一逻辑头存在多份副本。
  const heads = Math.max(p.kvHeads,Math.min(p.tp,d.tp))
  const [first,last] = headRange(heads,d.tp,receiver.t)
  const parts:TransferPart[] = []
  for (let h=first; h<last;) {
    const [t,end] = headOwners(h,heads,p.tp)
    const sourceTP = t + (push ? receiver.t % (end-t) : 0)
    const source = rankId(push ? receiver.p % p.pcp : 0,sourceTP,p.tp)
    const next = Math.min(last,headRange(heads,p.tp,sourceTP)[1])
    parts.push({ heads:heads === p.kvHeads ? [h,next] : receiver.kv, sourceAt:() => source })
    h = next
  }
  return parts
}

// 两种模式按相同的 KV 头区间切分。对每个接收端和头区间，选定的 P 端副本
// 在本次请求内固定。不同副本的卡互不重合，比较接收端的第一行即可区分。
export function transferSourcesDiffer(p:Stage, d:Stage) {
  if (copiesPerKV(p) === 1) return false
  for (let id=0; id<d.tp*d.pcp; id++) {
    const receiver = rankLayout(d,id)
    if (!receiver.cached) continue
    const first = receiver.shard * d.interleave
    const push = transferParts(p,d,receiver,'push')
    const pull = transferParts(p,d,receiver,'pull')
    if (push.length !== pull.length) return true
    if (push.some((part,i) => part.heads[0] !== pull[i].heads[0] ||
      part.heads[1] !== pull[i].heads[1] || part.sourceAt(first) !== pull[i].sourceAt(first))) return true
  }
  return false
}
