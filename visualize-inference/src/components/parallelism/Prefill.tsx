import { cacheRows, kvHeadForQuery } from '../../core/layout.ts'
import { attention, prefillBlock } from '../../features/parallelism/attention.ts'
import { ownerText, qHeadsLabel, rangeText, tokenLabel, widthOf } from '../../format.ts'
import { ByHead, Op, Tensor, cacheColor, kvColor, outColor, qColor, sub } from './Matrix.tsx'
import { Step, AllGather } from './Collectives.tsx'
import { WeightTile } from './Weights.tsx'
import { tex } from '../common/MathFormula.tsx'
import type { Phase } from './Projections.tsx'

export function Prefill({ s,r,groups,token,head }: Phase & { token:number; head:number }) {
  const here = s.side+r.id
  const d = s.dims
  const mla = s.model === 'mla'
  const { i,h,first,hasPrefix,block,merge } = prefillBlock(s,r,token,head)
  const k = mla ? h : kvHeadForQuery(h,s.qHeads,s.kvHeads)
  const kv = mla ? 'Q 头 '+h : 'KV 头 '+k
  const heads = widthOf(r.q)
  const local = qHeadsLabel(r.q)
  const label = tokenLabel(r.ranges)
  const { products, weights, values, output } = attention(s,widthOf(block),false)
  const { query, keyT } = products[0]
  const positions = rangeText(block)
  const n = r.ranges.at(-1)![0]
  const fragment = (group:string) => <ByHead name={<>[O<sub>b</sub>, ℓ<sub>b</sub>]</>} color={qColor}
    caption={group} rows={widthOf(merge)} heads={heads} dim={d.value+1}/>
  return <>
    {mla && <Step title="本地 · 展开 K 和 V" participants={here} picture={<>
      <Tensor name={sub('C',label)} color={cacheColor} rows={r.projected} cols={d.kvRank}/>
      <Op>×</Op><WeightTile r={r} name="W_KVB" caption={local}/><Op>=</Op>
      <ByHead name={sub('K','N, '+label)} color={kvColor} caption={local} rows={r.projected} heads={heads} dim={d.nope}/>
      <ByHead name={sub('V',label)} color={kvColor} caption={local} rows={r.projected} heads={heads} dim={d.value}/>
    </>} formula={tex`[K_N\mid V]=C W_{KVB},\quad K=[K_N\mid K_R]`}>
      只展开本卡 Q 头的 K<sub>N</sub> 和 V。将 K<sub>N</sub> 与共享的 K<sub>R</sub> 拼成 K。
    </Step>}
    <Step title={hasPrefix ? '本地 · 当前查询块' : '本地 · Attention'} participants={here} picture={<>
      <Tensor name={sub('q',i)} color={qColor} caption={'Q 头 '+h} rows={query.rows} cols={query.cols}/>
      <Op>×</Op><Tensor name={<>{sub('K',positions)}<sup>T</sup></>} color={kvColor} caption={kv} rows={keyT.rows} cols={keyT.cols}/>
      <Op label={<>÷ √d<sub>k</sub> 后 Softmax</>}>⟶</Op>
      <Tensor name="A" color={outColor} rows={weights.rows} cols={weights.cols}/>
      <Op>×</Op><Tensor name={sub('V',positions)} color={kvColor} caption={kv} rows={values.rows} cols={values.cols}/>
      <Op>=</Op><Tensor name={sub('O',hasPrefix ? 'b' : i)} color={qColor} caption={'Q 头 '+h} rows={output.rows} cols={output.cols}/>
    </>} formula={[
      tex`S_{${i},j}=\frac{q_{${i},${h}}\,k_{j,${k}}^\top}{\sqrt{d_k}},\quad ${first}\le j\le ${i}`,
      hasPrefix ? tex`O_b=\operatorname{softmax}(S_{${i},b})\,V_{b,${k}}` :
        tex`O_{${i},${h}}=\operatorname{softmax}(S_{${i},0:${i+1}})\,V_{0:${i+1},${k}}`
    ]}>
      {token === i && head === h ? '追踪' : '以本卡为例，'}<b>位置 {i}、Q 头 {h}</b>。因果掩码保留位置 {positions}。
      {hasPrefix ? '先在这个块内计算 Softmax 和加权和。' : '对所有可见的 V 做加权求和。'}
    </Step>
    {mla && s.pcp > 1 && s.dcp > 1 &&
      <Step title="DCP · AllGather" participants={ownerText(groups.shards,s.side)}
        picture={<AllGather s={s} group={groups.shards} data={<>C, K<sub>R</sub></>} axis="token 行"
          color={cacheColor} result={`共 ${s.tokens} 行`} dim={d.kvRank+d.rope} describe={({ index }) => {
            const size = cacheRows(s.tokens,s.dcp,s.interleave,index)
            return { size,label:size+' 行' }
          }}/>}>
        按全局请求长度分块汇集压缩 KV，按位置重排。图中合计各轮有效行。
        {first ? `位置 ${i} 只读前缀 0–${first-1}，随后用 W_KVB 展开。` : `位置 ${i} 没有前缀，跳过历史块计算。`}
      </Step>}
    {hasPrefix && s.dcp === 1 && <Step title="本地 · 读取前缀" participants={here} picture={<>
      <Tensor name="KVCache" color={cacheColor} caption={<>C, K<sub>R</sub></>} rows={s.tokens} cols={d.kvRank+d.rope}/>
      <Op label="读前缀">⟶</Op><WeightTile r={r} name="W_KVB" caption={local}/><Op>→</Op>
      <ByHead name="[K, V]" color={kvColor} caption={`位置 0–${n-1}`} rows={n} heads={heads} dim={d.key+d.value}/>
    </>}>本卡有完整的 KVCache。最后一个查询块从位置 {n} 开始，读取前 {n} 行并展开 K、V。</Step>}
    {hasPrefix && <Step title="本地 · 合并各块" participants={here} picture={<>
      {fragment('历史')}<Op>与</Op>{fragment('当前块')}<Op label="加权合并">⟶</Op>
      <ByHead name={sub('O',rangeText(merge))} color={outColor} caption={local} rows={widthOf(merge)} heads={heads} dim={d.value}/>
    </>} formula={tex`\ell_b=\log\sum_{j\in b}e^{S_{ij}},\qquad O_i=\frac{\sum_b e^{\ell_b}O_b}{\sum_b e^{\ell_b}}`}>
      对查询位置 {rangeText(merge)} 的每个 Q 头，用各块的 Softmax 分母给局部输出加权。没有前缀的查询直接使用当前块的输出。
    </Step>}
  </>
}
