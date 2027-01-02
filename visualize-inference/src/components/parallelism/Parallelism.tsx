import { cachePosition, headOwners, projectionRows, rankLayout, type Stage } from '../../core/layout.ts'
import { sequenceLayout } from '../../features/parallelism/sequence.ts'
import { sequence } from '../../format.ts'
import type { Dispatch, State } from '../../state.ts'
import styles from './Parallelism.module.css'

// 表头和逐卡图共用位置列。TP 以头为横轴，其余三项以位置为横轴。
// SP 先取该位置所在的 PCP 行，再按本行的实际 token 顺序切给 TP 通信组。
export function Parallelism({ s,state,visible,dispatch }: {
  s:Stage; state:State; visible:number[]; dispatch:Dispatch
}) {
  const { prefix, prompt, startToken, prefill, last, reachesPromptEnd } = s.plan
  const ranks = sequence(s.pcp,p => rankLayout(s,p*s.tp))
  const rows = ranks.map(rank => sequenceLayout(s,rank,false))
  const next = sequenceLayout(s,ranks[0],true)
  function pcp(i:number) {
    if (s.side === 'D') {
      if (i === prompt) return reachesPromptEnd ? (s.dcp > 1 ? '全' : 0) : '—'
      if (!reachesPromptEnd || i !== last) return '—'
      return s.dcp > 1 ? '全' : 0
    }
    if (i < startToken || (i < prompt && i >= prefill)) return '—'
    if (i === prompt && !reachesPromptEnd) return '—'
    const [start,end] = projectionRows(s,i)
    if (end <= start) return '—'
    return end-start === 1 ? start : '全'
  }
  function sp(i:number) {
    if (s.side === 'D') {
      if (i === prompt ? !reachesPromptEnd : (!reachesPromptEnd || i !== last)) return '—'
      if (!s.sp) return s.tp === 1 ? 0 : '全'
      return next.shards.findIndex(shard => shard.valid.length > 0)
    }
    if (i < startToken || (i < prompt && i >= prefill)) return '—'
    if (i === prompt && !reachesPromptEnd) return '—'
    if (!s.sp) return s.tp === 1 ? 0 : '全'
    if (i >= s.tokens) return next.shards.findIndex(shard => shard.valid.length > 0)
    const [p0, p1] = projectionRows(s,i)
    if (p1 <= p0) return '—'
    const layout = rows[p0]
    const idx = layout.shards.findIndex(shard => shard.valid.includes(i))
    return idx >= 0 ? idx : '—'
  }
  function cell(i:number,owner:number|'全'|'—',axis:string,head=false) {
    const label = `${head ? 'Q 头' : '位置'} ${i} → ${axis} ${owner === '全' ? '全部' : owner}`
    return <button key={i} type="button" aria-pressed={i === (head ? state.head : state.token)}
      title={label} aria-label={label} data-owner={owner} className={typeof owner === 'number' && owner%2 ? `${styles.cell} ${styles.odd}` : styles.cell}
      onClick={() => dispatch({ type:head ? 'head' : 'token', value:i })}>
      {head && <span>{i}</span>}<b>{owner}</b>
    </button>
  }
  function strip(style:string,title:string,axis:string,assign:(i:number)=>number|'全'|'—') {
    const item = (i:number) => cell(i,style !== 'cache' && s.side === 'P' && (i < startToken || i >= prefill) ? '—' : assign(i),axis)
    const history = s.side === 'D' && style !== 'cache' ? visible.filter(i => i < prefix).length : 0
    return <div className={`data-row ${style}`}>
      <span className="row-label">{title}</span>
      <div className="blocks">
        {history > 0 && <span className="empty-caption" style={{ gridColumn:'span '+history }}>前缀在 P 端计算</span>}
        {visible.slice(history).map(item)}
      </div>
      <span>{axis}</span>
      <span className="next-cell">{s.side !== 'P' && item(prompt)}</span>
    </div>
  }
  return <div className={styles.map} aria-label={s.side+' 端并行切分'}>
    <div className={styles.head}>
      <b className={styles.title}>TP 按 Q 头切分</b>
      <div className="q">
        <span>Q 头<br/>tp_rank</span>
        {sequence(s.qHeads,h => cell(h,headOwners(h,s.qHeads,s.tp)[0],'tp_rank',true))}
      </div>
    </div>
    <div className={styles.positions}>
      <div className={styles.title}>
        <b>PCP / SP / DCP 按位置切分</b>
      </div>
      {strip('kv',s.side === 'D' ? 'PCP Decode 计算' : 'PCP Prefill 计算','pcp_rank',pcp)}
      {strip('x',s.sp ? 'SP 切分 X / Y' : 'SP 关闭（X / Y 复制）','tp_rank',sp)}
      {strip('cache',s.dcp > 1 ? 'DCP 切分 KVCache' : 'DCP 未切分','dcp_rank',i => cachePosition(i,s.dcp,s.interleave).shard)}
    </div>
  </div>
}
