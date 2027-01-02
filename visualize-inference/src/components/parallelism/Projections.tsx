import type { Rank, Stage, WeightName } from '../../core/layout.ts'
import { prefillPlan, prefillWindowRanges, attentionGroups } from '../../core/layout.ts'
import { tokenRows } from '../../features/parallelism/attention.ts'
import { ownerText, positions, qHeadsLabel, rangeText, tokenLabel, widthOf } from '../../format.ts'
import { Activation, Op, Tensor, kvColor, qColor, xColor, yColor, sub } from './Matrix.tsx'
import { WeightTile } from './Weights.tsx'
import { AllGather, Peers, Step } from './Collectives.tsx'
import { Sequence } from './Sequence.tsx'
import { tex } from '../common/MathFormula.tsx'

export interface Phase {
  s: Stage
  r: Rank
  groups: ReturnType<typeof attentionGroups>
  decode: boolean
}

function CacheInput({ s,r,decode,groups }: Phase) {
  const mla = s.model === 'mla'
  const { column } = groups
  const payload = mla ? 'KV-A 投影' : 'K、V'
  const input = mla ? 'KV-A 投影结果与 RoPE 的 cos、sin' : `KV 头 ${rangeText(r.kv)} 的 K 和 V`
  const activeLen = Math.max(0, s.tokens - s.plan.startToken)
  const replicated = activeLen > 0 && prefillPlan(activeLen, s.pcp, s.dcp).kind === 'replicate'
  const total = decode ? 1 : activeLen * (replicated ? s.pcp : 1)
  const diagram = <AllGather s={s} group={column} data={payload} axis="token 行" color={kvColor}
    dim={mla ? s.dims.kvRank+s.dims.rope : s.dims.key+s.dims.value} heads={mla ? undefined : widthOf(r.kv)}
    result={decode ? '新增 1 行' : `${total} 行`} describe={({ index }) => {
      if (decode) return { size:Number(index === 0), label:index === 0 ? `位置 ${s.tokens}` : '空' }
      const ranges = prefillWindowRanges(s.plan.startToken, s.tokens, s.pcp, s.dcp, index)
      return { size:ranges.reduce((n,range) => n+widthOf(range),0), label:tokenLabel(ranges) || '空' }
    }}/>
  return <Step title="PCP · AllGather" participants={ownerText(column,s.side)} picture={diagram}>
    {decode ? <>{s.side}{column.at(0)} 为这个请求提供位置 {s.tokens} 的{input}。其余卡同步写入 KVCache。
      {!r.projectNext && '本卡随后跳过此请求的计算。'}</> :
      <>沿 token 维汇集{input}，Q 留在本卡。
        {total > s.tokens && <>短请求在各 pcp_rank 复制。{total} 行中只取 pcp_rank 0 的 {s.tokens} 行写入。</>}
        按槽位写入后，{s.side}{r.id} 的 KVCache {r.cached ? <>保留位置 <b>{positions(s,r.shard,s.tokens)}</b></> : '没有有效行'}。</>}
  </Step>
}

function Projection({ s,r,decode }: Phase) {
  const d = s.dims
  const ranges = tokenRows(s,r,decode)
  const rows = decode ? 1 : r.projected
  const n = widthOf(r.q)
  const mla = s.model === 'mla'
  const q = qHeadsLabel(r.q)
  const kv = 'KV 头 '+rangeText(r.kv)
  const line = (weight:WeightName, output:React.ReactNode) => <div className="projection">
    <Activation name="X" color={xColor} ranges={ranges} dim={d.hidden}/>
    <Op>×</Op><WeightTile r={r} name={weight}/>
    {weight === 'W_QA' && <><Op label="RMSNorm">→</Op><WeightTile r={r} name="W_QB"/></>}
    <Op>→</Op>{output}
  </div>
  const diagram = <div className="projections">
    {line(mla ? 'W_QA' : 'W_Q',<Activation name="Q" color={qColor} ranges={ranges} dim={d.key} heads={r.q} caption={q}/>)}
    {mla ? line('W_KVA',<Activation name={<>[Ĉ, K̂<sub>R</sub>]</>} color={kvColor} ranges={ranges}
      dim={d.kvRank+d.rope} caption={`${d.kvRank} + ${d.rope} 列`}/>) : <>
      {line('W_K',<Activation name="K" color={kvColor} ranges={ranges} dim={d.key} heads={r.kv} caption={kv}/>)}
      {line('W_V',<Activation name="V" color={kvColor} ranges={ranges} dim={d.value} heads={r.kv} caption={kv}/>)}
    </>}
  </div>
  return <Step title="本地 · 输入投影" participants={s.side+r.id} picture={diagram}
    formula={mla ? [tex`[Q_N\mid\hat Q_R]=\operatorname{RMSNorm}(XW_{QA})W_{QB}`,tex`[\hat C\mid\hat K_R]=X W_{KVA}`]
      : tex`Q=XW_Q,\quad K=XW_K,\quad V=XW_V`}>
    <b>token {tokenLabel(ranges)}</b> 每行都计算 <b>{q}</b>。共 {rows} × {n} = {rows*n} 个 Q 向量，每个向量 {d.key} 维。
    {mla ? <>X 乘 W<sub>QA</sub> 得到 {rows} × {d.qRank}，经 RMSNorm 后乘 W<sub>QB</sub>，最后 {n*d.key} 列按 Q 头拆开。各头共享 KV-A 的输出。</>
      : <>每行同时生成 {kv} 的 K 和 V。每 {s.qHeads/s.kvHeads} 个 Q 头对应一个 KV 头。</>}
  </Step>
}

export function InputSteps(props: Phase) {
  const { s,r,groups,decode } = props
  const active = decode ? r.projectNext : r.projected > 0
  return <>
    {active && s.sp && <Sequence {...props} row={groups.row}/>}
    {active && <Projection {...props}/>}
    {s.pcp > 1 && (!decode ? s.tokens > s.plan.startToken : s.dcp === 1) && <CacheInput {...props}/>}
  </>
}

export function OutputSteps(props: Phase) {
  const { s,r,decode,groups:{ row } } = props
  const ranges = tokenRows(s,r,decode)
  const n = decode ? 1 : r.projected
  const heads = qHeadsLabel(r.q)
  const width = widthOf(r.q)*s.dims.value
  const partial = s.tp === 1 ? 'Y' : sub('Y',r.t)
  const picture = <>
    <Activation name="O" color={qColor} ranges={ranges} dim={s.dims.value} heads={r.q} caption={heads}/>
    <Op>×</Op><WeightTile r={r} name="W_O" caption="对应行"/>
    <Op>=</Op><Tensor name={partial} color={yColor} rows={n} cols={s.dims.hidden}/>
  </>
  const formula = tex`${s.tp === 1 ? 'Y' : `Y_{${r.t}}`}=\operatorname{Concat}_{h\in H_{${r.t}}}(O_h)\,W_{O,${r.t}}`
  return <>
    <Step title="本地 · 输出投影" participants={s.side+r.id} picture={picture} formula={formula}>
      <b>{heads}</b> 的输出 O 拼成 {widthOf(r.q)} × {s.dims.value} = {width} 列，对应 W<sub>O</sub> 的 {width} 行。
      {s.tp === 1 ? '本卡拥有全部 Q 头，直接得到 Y。' : '得到与最终输出同形的局部结果。'}
    </Step>
    {s.sp ? <Sequence {...props} row={row} output/> : s.tp > 1 &&
      <Step title="TP · AllReduce" participants={ownerText(row,s.side)} picture={<>
        <Peers sum terms={Array.from({ length:row.count }, (_,t) =>
          <Tensor key={t} name={s.side+row.at(t)} color={yColor} caption={sub('Y',t)} rows={n} cols={s.dims.hidden}/>)}/>
        <Op>=</Op><Tensor name="组内各卡" color={yColor} caption="相同的 Y" rows={n} cols={s.dims.hidden}/>
      </>} formula={tex`Y = \sum_{t=0}^{${s.tp-1}} Y_t`}>
        tp_group 对齐 token {tokenLabel(ranges)}，把各卡的 Y<sub>t</sub> 逐元素相加。每张卡都得到 {n} × {s.dims.hidden} 的 Y。
      </Step>}
  </>
}
