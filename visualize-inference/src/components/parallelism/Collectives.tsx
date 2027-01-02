import { Fragment, type ReactNode } from 'react'
import type { Group, Rank, Stage } from '../../core/layout.ts'
import { sequence, qHeadsLabel } from '../../format.ts'
import { MathFormula } from '../common/MathFormula.tsx'
import { ByHead, Tensor, Op, outColor, type Band } from './Matrix.tsx'

export function Step({ title, participants, picture, children, formula }: {
  title:string; participants:string; picture:ReactNode; children:ReactNode; formula?:string | string[]
}) {
  return <div className="comm-step">
    <div><b>{title}</b><small>{participants}</small></div>
    <div className="matrix-flow">{picture}</div>
    <div className="comm-explain">{children}
      {formula && [formula].flat().map((expr,i) => <MathFormula key={i} expression={expr}/>)}
    </div>
  </div>
}

function peers(s:Stage, group:Group, color:string) {
  return sequence(group.count,i => {
    const id = group.at(i)
    const shade = 100 - (i % 4) * (group.count <= 2 ? 42 : 19)
    return { id, index:i, name:s.side+id, color:`color-mix(in srgb, ${color} ${shade}%, white)` }
  })
}

export function Peers({ terms, sum }: { terms:ReactNode[]; sum?:boolean }) {
  const items = terms.map((item,i) => <Fragment key={i}>{sum && i > 0 && <Op>+</Op>}{item}</Fragment>)
  return items.length <= 4 ? <>{items}</> :
    <div className="peers">{items.map((item,i) => <div key={i}>{item}</div>)}</div>
}

// 拼接 Q 头增加列组。拼接 token 或分片增加行。
export function AllGather({ s, group, data, axis, color, describe, result, heads, dim }: {
  s: Stage; group: Group; data:ReactNode; axis:'Q 头'|'token 行'|'dcp_rank'; color:string
  describe:(peer:{id:number;index:number})=>{size:number; label:string}; result:string; heads?:number; dim:number
}) {
  const across = axis === 'Q 头'
  const bands = peers(s,group,color).map(peer => ({ ...peer, ...describe(peer) }))
  const total = bands.reduce((n,b) => n+b.size,0)
  function block(name:ReactNode, n:number, color:string, caption:string, pieces?:Band[]) {
    const props = { name, rows:across ? 1 : n, color, caption, bands:pieces, across }
    const groups = across ? n : heads
    return groups ? <ByHead {...props} heads={groups} dim={dim}/> : <Tensor {...props} cols={dim}/>
  }
  const inputs = <Peers terms={bands.map(b => block(b.name,b.size,b.color,b.label))}/>
  const output = block(<>各卡的 {data}</>,total,color,result,bands)
  if (across) return <div className="head-gather"><div>{inputs}</div><Op>↓　按 Q 头拼接</Op>{output}</div>
  return <>{inputs}<Op label={`按 ${axis} 拼接`}>⟶</Op>{output}</>
}

// 行为发送卡，列为接收卡。格子的颜色跟随源分片。
export function AllToAll({ s, r, group }: { s:Stage; r:Rank; group:Group }) {
  const cards = peers(s,group,outColor)
  const table = (sending:boolean) => <table className="exchange">
    <caption>{s.side}{r.id} {sending ? '发送 · dcp_rank '+r.shard : '接收 · '+qHeadsLabel(r.q)}</caption>
    <thead><tr><th>发＼收</th>{cards.map(c => <th key={c.id}>{c.name}</th>)}</tr></thead>
    <tbody>{cards.map(from => <tr key={from.id}><th>{from.name}</th>
      {cards.map(to => <td key={to.id} style={{ background:(sending ? from : to).id === r.id ? from.color : '#e8eef4' }}/>)}
    </tr>)}</tbody>
  </table>
  return <>{table(true)}<Op label="按头交换">⟶</Op>{table(false)}</>
}
