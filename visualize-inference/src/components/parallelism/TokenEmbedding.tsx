import { embeddingPath, vocabShard } from '../../features/parallelism/embedding.ts'
import type { Stage } from '../../core/layout.ts'
import type { Dispatch, State } from '../../state.ts'
import { ownerText, rowLabel, sequence } from '../../format.ts'
import { Peers, Step } from './Collectives.tsx'
import { Grid, Tensor, Op, embedColor, xColor, padColor, useMatrixScale } from './Matrix.tsx'
import { tex } from '../common/MathFormula.tsx'
import { TokenPosition } from '../common/NumberInputs.tsx'

type Path = ReturnType<typeof embeddingPath>
type Rows = Path['local']
const zeroColor = '#edf1f5'

// 各阶段沿用实际行序，字符是 ID 对应的行标，不占用矩阵的列。
function tokenRows(items:Rows, selected:number, character:(id:number) => string) {
  const offset = .55 + .45 * Math.max(...items.map(item => item ? String(item.id).length : 1))
  const labels = items.map(item => item ?
    <tspan key={item.pos} className={item.pos === selected ? 'selected-token' : undefined}>
      <tspan x={-offset-.85}>{item.pos}</tspan>
      <tspan x={-offset} textAnchor="middle" fill={embedColor}>{character(item.id)}</tspan>
      <tspan x={-.25}>{item.id}</tspan>
    </tspan> : '–')
  return { rowIds:items.length <= 32 ? labels : undefined, zoomRowIds:labels }
}

function contributions(rows:Rows, position:number, match:(owner:NonNullable<Rows[number]>['owner']) => boolean) {
  return rows.map(item => ({
    size:1, color:!item ? padColor : !match(item.owner) ? zeroColor :
      item.pos === position ? 'var(--ink)' : embedColor,
  }))
}

// 每格画所选位置的一个 hidden 向量。ReduceScatter 后只展示选定的 PCP 行。
function EmbeddingGroups({ s,path,pos,char }: { s:Stage; path:Path; pos:number; char:string }) {
  const { columns,row,p,owner,id,positions } = path
  const code = (rank:number) => s.side + rank
  const names = ownerText(row,s.side)
  const width = s.dims.hidden
  function vector(rank:number,hit:boolean) {
    const value = hit ? `E[${id}]` : '零向量'
    return <span className={hit ? 'rank-vector hit' : 'rank-vector'}>
      <b>{code(rank)}</b>
      <Grid name={`${code(rank)} 位置 ${pos} ${value}`} rows={1} cols={width} color={hit ? embedColor : zeroColor}/>
      <span>{value}</span>
    </span>
  }
  return <div className="embedding-groups">
    <div className="matrix-flow">
      <table aria-label="Embedding 各 parallel group 对所选位置的贡献">
        <thead><tr>
          <th>位置 {pos}「{char}」</th>
          {columns.map(({group},t) => <th key={t} scope="col">
            tp_rank {t}{s.pcp > 1 && <span>pcp_group {ownerText(group,s.side)}</span>}
          </th>)}
        </tr></thead>
        <tbody>
          {sequence(s.pcp,i => <tr key={i}>
            <th scope="row">pcp_rank {i} 查表贡献</th>
            {columns.map(({group},t) => <td key={t}>{vector(group.at(i),group.at(i) === owner.rank)}</td>)}
          </tr>)}
          {s.pcp > 1 && <tr className="scatter">
            <th scope="row">↓ PCP ReduceScatter<span>位置 {pos} 分回 pcp_rank {p}</span></th>
            {columns.map(({receiver,hit},t) => <td key={t}><div>↓ pcp_group 求和</div>{vector(receiver,hit)}</td>)}
          </tr>}
          {s.tp > 1 && <tr className="reduce">
            <th scope="row">↔ TP AllReduce<span>pcp_rank {p} tp_group 求和</span></th>
            {columns.map(({receiver},t) => <td key={t}>{vector(receiver,true)}</td>)}
          </tr>}
        </tbody>
      </table>
    </div>
    <div className="group-reading">
      <b>沿位置 {pos} 追踪一个 1 × {width} 向量</b>
      {s.pcp > 1 && <p>每列是一个 pcp_group。组内先汇集 Token ID，再把查表结果求和，按原来的 token 分工分发。</p>}
      {s.tp > 1 && <p>每行是一个 tp_group。{names} 负责位置 {rowLabel(positions)}，逐行求和后各卡都得到位置 {pos} 的完整词向量。</p>}
      <p>仅 {code(owner.rank)} 命中 ID {id}。其他卡在这个位置贡献零向量，仍参与组内通信。</p>
    </div>
  </div>
}

export function TokenEmbedding({ s,state,dispatch }: { s:Stage; state:State; dispatch:Dispatch }) {
  const ref = useMatrixScale('steps')
  const { token:pos,focus,input } = state
  const promptTail = s.side === 'D' && pos === s.plan.last
  const preferred = focus.side === s.side ? Math.floor(focus.id/s.tp) : undefined
  const path = embeddingPath(s,pos,input.ids,preferred)
  const { id,owner,columns,row,p,target,copies,chunks,gathered,local,positions,width } = path
  const code = (rank:number) => s.side + rank
  const cols = s.dims.hidden
  const n = positions.length
  const columnLabel = columns.map(({group}) => ownerText(group,s.side)).join(' / ')
  const rowNames = ownerText(row,s.side)
  const { start,valid:shardSize } = vocabShard(s,owner.p,owner.t)
  const valid = local.slice(0,n)
  const labels = (items:Rows) => tokenRows(items,pos,input.character)
  const validRows = labels(valid)
  const gatheredRows = labels(gathered)
  const localRows = labels(local)
  const ids = (name:string,items:Rows) => <Tensor name={name} rows={items.length} cols={1}
    color={embedColor} bands={contributions(items,pos,()=>true)}
    {...(items === gathered ? gatheredRows : labels(items))}
    headRows={items === gathered ? s.pcp : 1}/>
  const tpPart = (t:number) => <Tensor name={code(row.at(t))} rows={n} cols={cols} color={embedColor}
    bands={contributions(valid,pos,o => o.t === t)} {...validRows}
    caption={t === owner.t ? '含选中行' : '选中行是 0'}/>
  const hidden = <Tensor name={<>h<sub>0</sub></>} color={embedColor} rows={n} cols={cols}
    bands={contributions(valid,pos,()=>true)} {...validRows} caption="词嵌入"/>
  const x = <Tensor name={<>X<sub>0</sub></>} color={xColor} rows={n} cols={cols}
    {...validRows} caption="首层输入"/>
  return <section className="detail" id="embedding" aria-labelledby="embedding-title">
    <div className="detail-heading">
      <h2 id="embedding-title">
        <TokenPosition state={state} dispatch={dispatch} prefix="embedding-"/>
        <span>「{input.characters[pos]}」的 Token ID 如何变成首层输入 <span className="x">X₀</span></span>
      </h2>
      <span>{s.side === 'R' ? '混部' : s.side + ' 端'} · {promptTail ? '处理最后一个 prompt token' : pos === s.tokens ? 'Decode' : 'Prefill'}</span>
    </div>
    <p>位置 <b>{pos}</b> 归 pcp_rank <b>{p}</b> 处理，Token ID <b className="embed">{id}</b> 命中 <b>{code(owner.rank)}</b> 的 vocab shard，local index 为 <b>{owner.local}</b>。
      {copies > 1 && <>本次有 {copies} 份相同输入，下面跟踪其中一份。</>}
      深色标记该位置的贡献，浅灰表示零，灰蓝色表示填充。</p>
    <div ref={ref}>
      {s.pcp*s.tp > 1 && <EmbeddingGroups s={s} path={path} pos={pos} char={input.characters[pos]}/>}
      <p className="batch-label"><b>整批矩阵</b>　左侧依次标注位置、原 token 和 Token ID。点击矩阵可放大查看所有行。</p>
      {s.pcp > 1 && <Step title="PCP AllGather Token ID" participants={columnLabel}
        picture={<><Peers terms={chunks.map((chunk,i) => ids(columns.map(c => code(c.group.at(i))).join('、'),chunk))}/>
          <Op label="各列分别拼接">⟶</Op>{ids('每卡的 ID',gathered)}</>}>
        {rowNames} 持有位置 {pos} 的 Token ID。每个 pcp_group 都按 pcp_rank 拼接整批 ID。
        {s.tp > 1 && <>同一行各卡的 ID 相同，左图将这些副本画在一起。各列独立通信。</>}
        {gathered.includes(null) && <>短的一侧补到 {width} 行，横线表示填充。</>}
      </Step>}
      <Step title={s.pcp > 1 ? 'Embedding 查表 → PCP ReduceScatter' : 'Embedding 查表'} participants={s.pcp > 1 ? columnLabel : rowNames}
        picture={s.pcp === 1 ? <>{ids('Token ID',local)}<Op label="查词表">→</Op><Peers terms={sequence(s.tp,tpPart)}/></> :
          <div className="embedding-columns">
            {columns.map(({group,receiver,hit},t) => <div key={t}>
              <Peers sum terms={sequence(s.pcp,i => <Tensor name={code(group.at(i))} rows={gathered.length}
                cols={cols} color={embedColor} headRows={s.pcp} {...gatheredRows}
                bands={contributions(gathered,pos,o => o.rank === group.at(i))}
                caption={group.at(i) === owner.rank ? `E[${id}]` : '选中行是零向量'}/>)}/>
              <Op label={`tp_rank ${t} 列求和分行`}>⟶</Op>
              <Tensor name={code(receiver)} rows={width} cols={cols} color={embedColor}
                {...localRows} bands={contributions(local,pos,o => o.t === t)}
                caption={hit ? `收到 E[${id}]` : '选中行是零向量'}/>
            </div>)}
          </div>}
        formula={tex`h_{0,${pos}}=E[${id},:]=E_{\mathrm{${code(owner.rank)}}}[${owner.local},:]`}>
        ID {id} 落在 {code(owner.rank)} 的词表范围 [{start}, {start+shardSize})，由它提供 E[{id}, :]。
        {s.pcp > 1 && <>每个 pcp_group 独立将 {gathered.length} × {cols} 的矩阵归约并按行切分，各卡收到 {width} × {cols}。图中每列只展开分给 pcp_rank {p} 的那一段。</>}
        {s.pcp > 1 && s.tp > 1 && <>先按 pcp_rank 分行，TP AllReduce 只需处理本行的 {n} 个有效位置。</>}
        {width > n && <>只看其中 {n} 个有效位置。</>}
      </Step>
      <Step title={s.tp > 1 ? 'TP · AllReduce → 首层 RMSNorm' : '首层 RMSNorm'} participants={rowNames}
        picture={<div className="embedding-flow">
          {s.tp > 1 && <div><Peers terms={sequence(s.tp,tpPart)} sum/></div>}
          {s.tp > 1 && <Op>↓　逐元素求和，组内各卡得到相同的 h₀</Op>}
          <div>{hidden}<Op label="RMSNorm">⟶</Op>{x}</div>
        </div>}
        formula={tex`X_{0,i}=\gamma\odot\frac{h_{0,i}}{\sqrt{\frac{1}{${cols}}\sum_{j=0}^{${cols-1}}h_{0,i,j}^2+\varepsilon}}`}>
        {s.tp > 1 && <>{rowNames} 对齐位置 {rowLabel(positions)} 后逐行求和。位置 {pos} 的向量由 {code(target)} 提供，AllReduce 后组内各卡都得到 E[{id}, :]。</>}
        每张卡沿 hidden 维逐行做 RMSNorm，γ 为缩放权重，ε 用于数值稳定。
        {s.sp && <>这里的 X₀ 在 tp_group 内复制。后续连续 SP 层的 X 由上一层输出与 residual 相加后归一化，再按行 AllGather。</>}
      </Step>
    </div>
  </section>
}
