import { attentionGroups, type Stage, type Rank, type Group } from '../../core/layout.ts'
import { ownerText } from '../../format.ts'
import type { Dispatch, State } from '../../state.ts'
import { pageRanks } from './Ranks.tsx'
import { useMatrixScale } from './Matrix.tsx'
import { InputSteps, OutputSteps } from './Projections.tsx'
import { Prefill } from './Prefill.tsx'
import { Decode } from './Decode.tsx'
import { Theory } from './Theory.tsx'

export function Attention({ stages, stage:s, rank:r, state, dispatch }: {
  stages:Stage[]; stage:Stage; rank:Rank; state:State; dispatch:Dispatch
}) {
  const ref = useMatrixScale('steps')
  const groups = attentionGroups(s,r)
  const { token,head } = state
  const promptTail = s.side === 'D' && s.tokens === s.plan.last
  const group = (name:string, ids:Group) => <span><b>{name}</b>　{ownerText(ids,s.side)}</span>
  function phase(decode:boolean) {
    const props = { s,r,groups,decode }
    const active = decode ? r.projectNext : r.projected > 0
    return <>
      <h3>{decode ? 'Decode · 位置 '+s.tokens : 'Prefill · '+s.tokens+' 个位置'}
        {s.side === 'P' && s.plan.truncated && '（最后一个 prompt token 留给 D）'}
        {promptTail && (s.plan.truncated ? '（D 首次计算）' : '（D 重算）')}</h3>
      <InputSteps {...props}/>
      {active && <>
        {decode ? <Decode {...props} head={head}/> : <Prefill {...props} token={token} head={head}/>}
        <OutputSteps {...props}/>
      </>}
    </>
  }
  return <section className="detail" id="attention" aria-labelledby="attention-title">
    <div className="detail-heading">
      <h2 id="attention-title">{s.side}{r.id} 的 Attention 计算与通信</h2>
      <span>点卡号切换视角</span>
      <div id="rank-picker">
        {stages.flatMap(stage => pageRanks(stage,state).map(id => {
          const side = stage.side
          return <button key={side+id} type="button" data-comm={side+'-'+id} aria-pressed={side === s.side && id === r.id}
            onClick={() => dispatch({ type:'select',side,id })}>{side}{id}</button>
        }))}
      </div>
    </div>
    <div id="comm-groups">{group('tp_group',groups.row)}{group('pcp_group',groups.column)}{group('dcp_group',groups.shards)}</div>
    <p id="matrix-key">输入投影中，行号表示 token 位置，列组上方是头编号。<b>（头数 × 每头维度）</b>合为一条轴，粗线分隔各头。点击矩阵可放大查看。</p>
    {promptTail && <p className="replay-note">D 首步输入位置 {s.tokens}「{state.input.characters[s.tokens]}」。当前 {s.model.toUpperCase()} 层可见 {s.tokens} 行前缀和当前行，共 {s.tokens+1} 行。模型最终用该位置的 logits 采样位置 {s.plan.prompt} 的首个生成 token。</p>}
    {s.sp && <p className="sp-note"><b>SP 复用本行 tp_group。</b>层间按 token 行做 RMSNorm，Attention 内按头分工。SP 不改变 PCP 分工、权重切分和 KVCache 的归属。</p>}
    <div id="comm-steps" ref={ref}>
      {s.model !== 'mla' && s.dcp > 1 && <p>当前后端仅对 MLA 等模型支持 DCP。以下为该配置的数学推演。</p>}
      {s.side !== 'D' && phase(false)}
      {s.side !== 'P' && phase(true)}
    </div>
    <Theory mla={s.model === 'mla'}/>
  </section>
}
