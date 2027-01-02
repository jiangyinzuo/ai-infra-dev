import type { Rank, Stage, Group } from '../../core/layout.ts'
import { sequenceLayout } from '../../features/parallelism/sequence.ts'
import { ownerText, rowLabel } from '../../format.ts'
import { Step, Peers } from './Collectives.tsx'
import { Op, Tensor, padColor, sub, xColor, yColor } from './Matrix.tsx'
import { tex } from '../common/MathFormula.tsx'

export function Sequence({ s,r,row,decode,output = false }: {
  s: Stage; r: Rank; row:Group; decode:boolean; output?:boolean
}) {
  const { tokens, width, padding, shards, local } = sequenceLayout(s,r,decode)
  const color = output ? yColor : xColor
  const n = tokens.length
  const cols = s.dims.hidden
  const code = s.side + r.id
  const parts = shards.map(({ id,rows,valid },i) => {
    const pad = width-valid.length
    const title = <>{s.side}{id}　{output ? <>Y<sup>({i})</sup></> : sub('X',i)}</>
    return <Tensor key={id} name={title} rows={width} cols={cols} color={color}
      caption={valid.length ? '位置 '+rowLabel(valid) : '仅填充'}
      rowIds={width <= 10 ? rows.map(x => x ?? '–') : undefined}
      bands={[{ size:valid.length,color },{ size:pad,color:padColor }]}/>
  })
  const extra = padding ? `灰色的 ${padding} 行是 TP 对齐填充，不参与 Attention 或写入 KVCache。` : ''
  const assignment = local.valid.length ? <>持有位置 <b>{rowLabel(local.valid)}</b></> : <>仅持有填充行</>
  const group = ownerText(row,s.side)
  if (!output) {
    const gathered = <Tensor name="X" color={xColor} rows={n} cols={cols}
      headRows={padding ? 1 : s.tp}
      rowIds={n <= 10 ? tokens : undefined} caption={'位置 '+rowLabel(tokens)}/>
    return <Step title="TP · AllGather（仅开启 SP 执行，SP 复用 tp_group）" participants={group}
      picture={<div className="sp-flow"><div><Peers terms={parts}/></div>
        <Op>↓　按行拼接{padding > 0 && '，去填充'}</Op>{gathered}</div>}
      formula={tex`X = \operatorname{AllGather}_{\rm TP}(X_t)_{[0:${n},:]}`}>
      同一个 pcp_rank {r.p} 内，{n} 行按 tp_rank 顺序分给 {s.tp} 卡，每卡 {width} 行。{code} 在 RMSNorm 后{assignment}。
      AllGather 恢复本组的 {n} 行，各卡再投影自己的头。{extra}
    </Step>
  }

  const terms = shards.map(({id},t) => <Tensor key={id} name={<>{s.side}{id}　{sub('Y', t)}</>}
    rows={n+padding} cols={cols} color={yColor} caption="局部贡献"
    bands={[{ size:n,color:yColor },{ size:padding,color:padColor }]}/>)
  return <Step title="TP · ReduceScatter（仅开启 SP 执行，SP 复用 tp_group）" participants={group}
    picture={<div className="sp-flow"><div><Peers terms={terms} sum/></div>
      <Op>↓　逐元素求和，按行分发</Op><div><Peers terms={parts}/></div></div>}
    formula={tex`Y^{(t)} = \left(\sum_{u=0}^{${s.tp-1}}\operatorname{pad}(Y_u)\right)_{[tb:(t+1)b,:]},\quad b=${width}`}>
    每卡的局部贡献覆盖全部 {n} 行。求和后，{code} {assignment}，与本卡 residual 对齐，接着做 RMSNorm。
    {extra}把有效行按 TP 顺序拼回去，与 AllReduce 的结果一致。
  </Step>
}
