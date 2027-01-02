import { Fragment } from 'react'
import { decodeAttentionHeads, headRange, kvHeadForQuery, shardRanges } from '../../core/layout.ts'
import type { Matrix } from '../../core/tensor.ts'
import { attention } from '../../features/parallelism/attention.ts'
import { ownerText, positions, qHeadsLabel, rangeText, widthOf, within } from '../../format.ts'
import { ByHead, Op, Tensor, cacheColor, kvColor, outColor, qColor, sub } from './Matrix.tsx'
import { Step, AllGather, AllToAll } from './Collectives.tsx'
import { WeightTile } from './Weights.tsx'
import { tex } from '../common/MathFormula.tsx'
import type { Phase } from './Projections.tsx'

function symbol({ symbol, transposed }: Matrix) {
  const [name,index] = symbol.split('_')
  return <>{index ? sub(name,index) : name}{transposed && <sup>T</sup>}</>
}

function LocalAttention({ s,r,head }: Pick<Phase,'s'|'r'> & { head:number }) {
  const mla = s.model === 'mla'
  const shard = r.shard
  const { rows } = shardRanges(s,shard,s.tokens+1)
  const split = s.dcp > 1
  const here = s.side+r.id
  const d = s.dims
  if (!rows) return <Step title="本地 · Attention" participants={here}
    picture={<Tensor name="KVCache" color={cacheColor} caption={'dcp_rank '+shard} rows={0}
      cols={mla ? d.kvRank + d.rope : widthOf(r.kv) * (d.key+d.value)}/>}>
    dcp_rank {shard} 没有有效位置。仍参与通信，合并时权重为 0。
  </Step>
  const heads = decodeAttentionHeads(s,r.t)
  const h = within(head,heads) ? head : heads[0]
  const kv = mla ? `dcp_rank ${shard}` : 'KV 头 '+kvHeadForQuery(h,s.qHeads,s.kvHeads)
  const { products, values, weights, output } = attention(s,rows,mla)
  const v = values.symbol
  const z = output.symbol
  const score = mla ? tex`S_j=\frac{\widetilde q\,c_j^\top+q_R k_{R,j}^\top}{\sqrt{d_k}}`
    : tex`S_j=\frac{q\,k_j^\top}{\sqrt{d_k}}`
  const partial = tex`\ell_s=\log\sum_{j\in J_s}e^{S_j},\quad ${z}_s=\sum_{j\in J_s}e^{S_j-\ell_s}${v}_j`
  const inputs = <div className="score-flow">
    <div>{products.map(({ query,keyT },i) => <Fragment key={i}>
      {i > 0 && <Op>+</Op>}
      <Tensor name={symbol(query)} color={qColor} caption={'Q 头 '+h} rows={query.rows} cols={query.cols}/>
      <Op>×</Op><Tensor name={symbol(keyT)} color={cacheColor} caption={kv} rows={keyT.rows} cols={keyT.cols}/>
    </Fragment>)}</div>
    <span>↓　除以 √d<sub>k</sub>，再做 Softmax</span>
    <div><Tensor name="A" color={outColor} caption="Softmax" rows={weights.rows} cols={weights.cols}/>
      <Op>×</Op><Tensor name={v} color={cacheColor} caption={kv} rows={values.rows} cols={values.cols}/>
      <Op>=</Op><Tensor name={split ? sub(z,'s') : z} color={qColor} caption={'Q 头 '+h} rows={output.rows} cols={output.cols}/>
    </div>
  </div>
  return <Step title="本地 · Attention" participants={here} picture={inputs}
    formula={[score,split ? partial : tex`${z}=\operatorname{softmax}(S)\,${v}`]}>
    位置 {s.tokens} 的 <b>{qHeadsLabel(heads)}</b> 分别读取本卡 KVCache。图中取 Q 头 {h}。
    dcp_rank = {shard} 的可见位置 J<sub>s</sub> 为 <b>{positions(s,shard,s.tokens+1)}</b>。
  </Step>
}

export function Decode({ s,r,groups,head }: Phase & { head:number }) {
  const { exchange,gather } = groups
  const d = s.dims
  const mla = s.model === 'mla'
  const zDim = mla ? d.kvRank : d.value
  const z = mla ? 'Z' : 'O'
  const here = s.side+r.id
  const n = widthOf(r.q)
  const local = qHeadsLabel(r.q)
  const needed = qHeadsLabel(decodeAttentionHeads(s,r.t))
  const channel = s.pcp > 1 ? 'TP' : 'DCP'
  const q = mla ? <>Q̃, Q<sub>R</sub></> : 'Q'
  const width = s.dcp/s.pcp
  return <>
    {mla && <Step title="本地 · 变换 Q" participants={here} picture={<>
      <ByHead name={sub('Q','N')} color={qColor} caption={local} rows={1} heads={n} dim={d.nope}/>
      <Op label="逐头">×</Op><WeightTile r={r} name="W_UK_T" caption={local}/><Op>=</Op>
      <ByHead name="Q̃" color={qColor} caption={local} rows={1} heads={n} dim={d.kvRank}/>
    </>} formula={tex`\widetilde Q_h = Q_{N,h}W_{UK,h}^{\top},\quad (1\times ${d.nope})(${d.nope}\times ${d.kvRank})=1\times ${d.kvRank}`}>
      将 W<sub>UK</sub> 的转置作用于 Q<sub>N</sub>，Q<sub>R</sub> 单独参与打分。
      {gather && !exchange && '同一 pcp_group 已有相同的 Q 头，无需汇集 Q。'}
    </Step>}
    {exchange && <Step title={channel+' · AllGather'} participants={ownerText(exchange,s.side)}
      picture={<AllGather s={s} group={exchange} data={q} axis="Q 头" color={qColor} result={needed}
        dim={mla ? d.kvRank+d.rope : d.key} describe={({ id }) => {
          const range = headRange(s.qHeads,s.tp,id%s.tp)
          return { size:widthOf(range), label:rangeText(range) }
        }}/>}>
      {here} 提供 {local}，组内各卡沿 Q 头维拼出 <b>{needed}</b>。KVCache 留在各自的卡上。
    </Step>}
    <LocalAttention s={s} r={r} head={head}/>
    {exchange && <Step title={channel+' · AllToAll'} participants={ownerText(exchange,s.side)}
      picture={<AllToAll s={s} r={r} group={exchange}/>}>
      每格对应 {n} 个 Q 头，每头有 {zDim} 维的 {sub(z,'s')} 和 1 个 LSE ℓ<sub>s</sub>。行是发送卡，列是接收卡。
      {here} 按 Q 头分发本 dcp_rank 的结果，收齐这些卡对 <b>{local}</b> 的贡献。
    </Step>}
    {gather && <Step title="PCP · AllGather" participants={ownerText(gather,s.side)}
      picture={<AllGather s={s} group={gather} data={<>[{sub(z,'s')}, ℓ<sub>s</sub>]</>} axis="dcp_rank" color={outColor}
        heads={n} dim={zDim+1} result={`${s.dcp} 份贡献`} describe={({ index }) =>
          ({ size:width, label:'dcp_rank '+rangeText([index*width,(index+1)*width]) })}/>}>
      同一 pcp_group 按 dcp_rank 拼接 <b>{local}</b> 的局部输出和 ℓ<sub>s</sub>。
      每张卡收齐 dcp_group {r.group} 的 {s.dcp} 份贡献。
    </Step>}
    {s.dcp > 1 && <Step title="本地 · LSE 合并" participants={here} picture={<>
      <Tensor name="softmax(ℓ)" color={kvColor} caption="dcp_rank 权重" rows={1} cols={s.dcp}/>
      <Op>×</Op><Tensor name={sub(z,'s')} color={outColor} caption={s.dcp+' 个 dcp_rank'} rows={s.dcp} cols={zDim}/>
      <Op>=</Op><Tensor name={z} color={qColor} caption="单个 Q 头" rows={1} cols={zDim}/>
    </>} formula={tex`m=\max_s\ell_s,\qquad ${z}=\frac{\sum_s e^{\ell_s-m}${z}_s}{\sum_s e^{\ell_s-m}}`}>
      每个 Q 头独立合并。按各 dcp_rank 的 Softmax 分母加权，跳过空 dcp_rank。
    </Step>}
    {mla && <Step title="本地 · V 升维" participants={here} picture={<>
      <ByHead name="Z" color={qColor} caption={local} rows={1} heads={n} dim={d.kvRank}/>
      <Op label="逐头">×</Op><WeightTile r={r} name="W_UV" caption={local}/><Op>=</Op>
      <ByHead name="O" color={qColor} caption={local} rows={1} heads={n} dim={d.value}/>
    </>} formula={tex`O_h=Z_h W_{UV,h},\quad (1\times ${d.kvRank})(${d.kvRank}\times ${d.value})=1\times ${d.value}`}>
      对 {local}，用 W<sub>UV</sub> 把{s.dcp > 1 && '合并后的'}压缩结果映射到 V 的维度。
    </Step>}
  </>
}
