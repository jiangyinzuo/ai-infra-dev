import { cachePosition, copiesPerKV, headOwners, kvCopiesInTP, projectionRows, rankLayout, type Stage } from '../core/layout.ts'
import { sequenceLayout } from '../features/sequence.ts'
import { sequence } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import styles from './Parallelism.module.css'

// 表头和逐卡图共用位置列。TP 以头为横轴，其余三项以位置为横轴。
// SP 先取该位置所在的 PCP 行，再按本行的实际 token 顺序切给 TP 通信组。
export function Parallelism({ s,prefill,state,visible,dispatch }: {
  s:Stage; prefill:Stage; state:State; visible:number[]; dispatch:Dispatch
}) {
  const ranks = sequence(s.pcp,p => rankLayout(s,p*s.tp))
  const rows = ranks.map(rank => sequenceLayout(s,rank,false))
  const next = sequenceLayout(s,ranks[0],true)
  const pcpStage = s.side === 'D' ? prefill : s
  function pcp(i:number) {
    if (i >= pcpStage.tokens) return '—'
    const [start,end] = projectionRows(pcpStage,i)
    return end-start === 1 ? start : '全'
  }
  function sp(i:number) {
    if (!s.sp) return s.tp === 1 ? 0 : '全'
    const layout = i === s.tokens ? next : rows[projectionRows(s,i)[0]]
    return layout.shards.findIndex(shard => shard.valid.includes(i))
  }
  function cell(i:number,owner:number|'全'|'—',axis:string,head=false) {
    const label = `${head ? 'Q 头' : '位置'} ${i} → ${axis} ${owner === '全' ? '全部' : owner}`
    return <button key={i} aria-pressed={i === (head ? state.head : state.token)}
      title={label} aria-label={label} data-owner={owner} className={typeof owner === 'number' && owner%2 ? `${styles.cell} ${styles.odd}` : styles.cell}
      onClick={() => dispatch({ type:head ? 'head' : 'token', value:i })}>
      {head && <span>{i}</span>}<b>{owner}</b>
    </button>
  }
  function strip(style:string,title:string,axis:string,assign:(i:number)=>number|'全'|'—') {
    const item = (i:number) => cell(i,assign(i),axis)
    const history = style === 'cache' || s.side !== 'D'
    return <div className={`data-row ${style}`}>
      <span className="row-label">{title}</span>
      <div className="blocks">{history ? visible.map(item) :
        <span className="empty-caption">历史位置已在 P 端计算</span>}</div>
      <span>{axis}</span>
      <span className="next-cell">{s.side !== 'P' && item(s.tokens)}</span>
    </div>
  }
  const copies = copiesPerKV(s)
  const tpCopies = kvCopiesInTP(s)
  const kvNote = s.model === 'mla'
    ? `MLA 各 Q 头共享压缩 KV，每个位置的 KVCache 存 ${copies} 份，${copies === 1 ? '无重复' : '有重复'}。`
    : tpCopies > 1
      ? `KV heads ${s.kvHeads} < TP ${s.tp}，组内每个 KV 头在 ${tpCopies} 张卡上重复存储。`
      : `KV heads ${s.kvHeads} ≥ TP ${s.tp}，组内 KV 头不重复。`
  return <div className={styles.map} aria-label={s.side+' 端并行切分'}>
    <div className={styles.head}>
      <b className={styles.title}>TP 按 Q 头切分对应的投影权重</b>
      <div className="q">
        <span>Q 头<br/>TP 坐标</span>
        {sequence(s.qHeads,h => cell(h,headOwners(h,s.qHeads,s.tp)[0],'TP 坐标',true))}
      </div>
      <span className="kv">{kvNote}</span>
    </div>
    <div className={styles.positions}>
      <div className={styles.title}>
        <b>PCP、SP、DCP 按 token 位置切分（序列维）</b>
        <span>同一列对应同一个位置，计算和存储可以分属不同的卡。</span>
      </div>
      {strip('kv','PCP 分配 Prefill 计算','PCP',pcp)}
      {strip('x',s.sp ? 'SP 在 PCP 行内切分 X / Y' : 'SP 关闭，层间 X / Y 复制','TP',sp)}
      {strip('cache',s.dcp > 1 ? 'DCP 交错切分 KVCache 行' : 'DCP 未切分 KVCache','分片',i => cachePosition(i,s.dcp,s.interleave).shard)}
    </div>
  </div>
}
