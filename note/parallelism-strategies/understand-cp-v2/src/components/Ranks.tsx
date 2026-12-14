import { Fragment, useState, type CSSProperties, type ReactNode } from 'react'
import { copiesPerKV, countInRange, hasInput, inputStage, kvHeadForQuery, rankLayout, spSize, trace, type Group, type Stage, type Rank } from '../core/layout.ts'
import { sequenceLayout } from '../features/sequence.ts'
import { transferLimit, transferParts, transferSourcesDiffer, type TransferMode, type TransferPart } from '../features/transfer.ts'
import { corpusLength, corpusVerses } from '../core/tokens.ts'
import { embeddingOwner, vocabShard } from '../features/embedding.ts'
import { indices, pageSize, rangeText, sequence, within } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import { Grid, embedColor, padColor, useMatrixScale } from './Matrix.tsx'
import { NumberBox, TokenPosition } from './NumberInputs.tsx'
import { WeightRows } from './Weights.tsx'
import { Parallelism } from './Parallelism.tsx'
import styles from './Ranks.module.css'

type View = { stages: Stage[]; state: State; dispatch: Dispatch }

const inputLabel = 'X 输入 hidden states'
const outputLabel = 'Y 输出 hidden states'

export function Follow({ stages, state, dispatch, pickRank }: View & { pickRank:boolean }) {
  const { token, head, config:c } = state
  const next = token === c.tokens
  const from = inputStage(stages,token)
  const tail = from.side === 'D' && !next
  const origin = trace(from,token,head)
  const id = state.input.ids[token]
  const owner = embeddingOwner(from,id)
  function part(label: string, s: Stage, group: Group, style: string) {
    const link = (id:number) => <button key={id} data-focus={`${s.side}-${id}`}
      title={`查看 ${s.side}${id} 的权重和分工`} onClick={() => {
        dispatch({ type:'select', side:s.side, id })
        requestAnimationFrame(() => document.getElementById(`rank-${s.side}-${id}`)?.scrollIntoView({ block:'nearest' }))
      }}>{s.side}{id}</button>
    return <span className="path-part"><span>{label}</span><b className={style}>
      {group.count <= 4 ? sequence(group.count,i => link(group.at(i))) :
        <>{link(group.at(0))} … {link(group.at(group.count-1))}（共 {group.count} 卡）</>}
    </b></span>
  }
  return <section aria-label="按位置和查询头追踪" id="follow">
    <div className="inspect">
      <TokenPosition state={state} dispatch={dispatch}/>
      <label htmlFor="token-id"><b className="embed">「{state.input.characters[token]}」</b>的 Token ID</label>
      <NumberBox id="token-id" key={token} n={id} min={0} max={c.vocabSize-1} label="Token ID" set={value => dispatch({ type:'id',value })}/>
      <label htmlFor="head">Q 头</label>
      <NumberBox id="head" n={head} min={0} max={c.qHeads-1} label="Q 头编号" set={value => dispatch({ type:'head',value })}/>
      {pickRank && <label>Rank <select value={state.focus.side+state.focus.id} onChange={e => {
        const value = e.target.value
        const side = stages.find(s => s.side === value[0])!.side
        dispatch({ type:'select', side, id:Number(value.slice(1)) })
      }}>
        {stages.flatMap(s => sequence(s.tp*s.pcp,i => <option key={s.side+i}>{s.side}{i}</option>))}
      </select></label>}
    </div>
    <div id="trail" aria-live="polite">
      {part('查词表',from,{ count:1, at:() => owner.rank },'embed')}
      {part(`Q 头 ${head} 投影`,from,origin.qRanks,'q')}
      {part(c.model === 'mla' ? '压缩 KV 投影' : `KV 头 ${origin.kvHead} 投影`,from,origin.kvRanks,'kv')}
      {tail && !from.plan.truncated && part('P 本地 KVCache',stages[0],trace(stages[0],token,head).cacheRanks,'cache')}
      {part(tail ? 'D 本地写入 KVCache' : c.split && !next ? 'P KVCache' : 'KVCache',from,origin.cacheRanks,'cache')}
      {c.split && !next && !tail && part('D KVCache',stages[1],trace(stages[1],token,head).cacheRanks,'cache')}
    </div>
  </section>
}

function Poem({ state, dispatch, visible }: { state: State; dispatch: Dispatch; visible: number[] }) {
  const { config:{tokens,corpus}, token, input } = state
  const verses = corpusVerses(corpus)
  const selectedID = input.ids[token]
  const lines = verses.filter(([start]) => start < tokens)
  return <div className={styles.poem}>
    <div className={styles.poemHeading}>
      <label>示例文本 <select id="corpus" value={corpus} onChange={e =>
        dispatch({ type:'configure',changes:{ corpus:e.target.value as State['config']['corpus'] } })}>
        <option value="jiu">李白《将进酒》</option>
        <option value="tao">《桃花源记》第一段</option>
      </select></label>
      <span>每字或标点算一个 token。两段文本共用同一套模拟 ID，同字同 ID。</span>
      {lines.length > 1 && <span>点字切换显示范围。当前显示位置 {rangeText([visible[0],visible.at(-1)!+1])}，共 {tokens} 个位置参与计算。</span>}
      {tokens < corpusLength(corpus) && <button onClick={() => dispatch({ type:'configure', changes:{ tokens:corpusLength(corpus) } })}>{corpus === 'jiu' ? '使用全文' : '使用整段'}（{corpusLength(corpus)} 个 token）</button>}
      {input.edited && <><button onClick={() => dispatch({ type:'restore-ids' })}>恢复原文</button><span>□ 表示示例文本以外的词条</span></>}
    </div>
    <div className={styles.verses} style={{ gridTemplateRows:`repeat(${Math.ceil(lines.length/3)}, auto)` }}>
      {lines.map(([start,end]) => <div key={start} className={start === visible[0] ? styles.currentVerse : styles.verse}>
        <span>{start}</span>
        {indices([start,Math.min(tokens,end)]).map(i => {
          const id = input.ids[i]
          const title = `位置 ${i}「${input.characters[i]}」 · Token ID ${id}`
          return <button key={i} data-pos={i} aria-pressed={i === token} title={title} aria-label={title}
            className={id === selectedID ? styles.sameId : ''} onClick={() => dispatch({ type:'token', value:i })}>
              {input.characters[i]}
            </button>
        })}
      </div>)}
    </div>
  </div>
}

type StageView = { s: Stage; state: State; dispatch: Dispatch; visible: number[]; source?: { p:Stage; mode:TransferMode } }

function Tracks({ s, r, state, dispatch, visible, source }: StageView & { r: Rank }) {
  const { head, token } = state
  const { prompt,prefix,truncated } = s.plan
  const mla = s.model === 'mla'
  const kv = kvHeadForQuery(head,s.qHeads,s.kvHeads)
  const layerRows = new Set(sequenceLayout(s,r,false).local.valid)
  const decodeRow = sequenceLayout(s,r,true).local.valid.length > 0
  const shard = vocabShard(s,r.p,r.t)
  const positions = indices([0,prompt])

  function track(style:'embed'|'q'|'kv'|'cache'|'x'|'y'|'x0', label:ReactNode, text:string, part?:TransferPart) {
    const cache = style === 'cache'
    const hidden = style === 'x' || style === 'y'
    const match = style === 'q' ? within(head,r.q) : style === 'kv' || cache ? within(kv,part?.heads ?? r.kv) : true
    // KVCache 由 DCP 决定落点。单 token 投影、SP 层间行和查表各自有独立的归属。
    function active(i:number) {
      if (cache) return (s.side !== 'P' || i < s.tokens) && countInRange(s,r,i,i+1,true) > 0
      if (!hasInput(s,i)) return false
      if (style === 'embed') {
        const id = state.input.ids[i]
        return id >= shard.start && id < shard.start+shard.valid
      }
      if (s.side === 'D' || i === prompt) return hidden ? decodeRow : r.projectNext
      return hidden ? layerRows.has(i) : countInRange(s,r,i,i+1,false) > 0
    }
    const empty = s.side === 'D' && !cache && prefix === prompt
    function cell(i:number) {
      const on = active(i)
      const local = on && s.side === 'D' && i === prefix && i < prompt
      const skipped = s.side === 'P' && i >= s.tokens
      const from = part && on && i < prefix ? 'P'+part.sourceAt(i) : ''
      const action = skipped ? 'P 不计算，留给 D' : from ? '复用 '+from+' 的 KVCache' :
        local ? (cache ? 'D 本地写入 KVCache' : truncated ? 'D 首次计算' : 'D 重算') : on ? '有' : '无'
      const title = `${s.side}${r.id} · ${text} · 位置 ${i}「${state.input.characters[i]}」 · ID ${state.input.ids[i]} · ${action}`
      return <button key={i} tabIndex={-1} data-pos={i} title={title} aria-label={title}
        data-source={from || undefined} data-local-replay={local || undefined} data-p-skipped={skipped || undefined}
        className={`${i === prompt ? '' : 'tok'}${on ? ' on' : ''}${on && match && token === i ? ' focus' : ''}`}
        onClick={() => dispatch({ type:'token', value:i })}>{from || (local && cache ? 'D' : '')}</button>
    }
    return <div className={`data-row ${style}`} key={part?.heads[0] ?? style}>
      <span className="row-label" title={text}>{label}</span>
      <div className="blocks">{empty ? <span className="empty-caption">历史位置已在 P 端计算</span> : visible.map(cell)}</div>
      <span className="count">{positions.filter(active).length}</span>
      <span className="next-cell">{s.side !== 'P' && cell(prompt)}</span>
    </div>
  }
  const qLabel = 'Q 头 ' + rangeText(r.q)
  const kvLabel = mla ? '压缩 KV' : 'KV 头 '+rangeText(r.kv)
  const parts = source ? transferParts(source.p,s,r,source.mode) : [undefined]
  return <div className="tracks">
    {track('embed','Embedding 查表','Token ID 命中本卡词表分片')}
    {s.sp && track('x0','X₀ 首层输入 hidden states','词嵌入经过首层 RMSNorm 得到的 hidden states')}
    {track('x',<>{inputLabel}{s.sp && <small>AllGather 前</small>}</>,
      s.sp ? '后续 SP 层 AllGather 前的本卡输入 hidden states' : '本卡输入 hidden states')}
    {track('q',qLabel,qLabel)}
    {track('kv',kvLabel,kvLabel)}
    {parts.map(part => {
      const label = mla ? 'KVCache · C, K_R' : 'KVCache · KV 头 '+rangeText(part?.heads ?? r.kv)
      return track('cache',mla ? <>KVCache · C, K<sub>R</sub></> : label,label,part)
    })}
    {track('y',<>{outputLabel}{s.sp && <small>ReduceScatter 后</small>}</>,
      s.sp ? 'ReduceScatter 后的本卡输出 hidden states' : s.tp === 1 ? '输出投影后的 hidden states' : 'AllReduce 后的本卡输出 hidden states')}
  </div>
}

export function pageRanks(s: Stage, state: State) {
  const lo = state.pages[s.side]*pageSize
  return sequence(Math.min(s.tp*s.pcp-lo,pageSize),i => lo+i)
}

function EmbeddingShard({ s,r,state }: { s:Stage; r:Rank; state:State }) {
  const { width,start,valid } = vocabShard(s,r.p,r.t)
  const id = state.input.ids[state.token]
  const hit = hasInput(s,state.token) && id >= start && id < start+valid
  const span = valid ? rangeText([start,start+valid]) : '仅填充'
  // 每次只生成一页的矩阵和行标。行号对应分片中的实际行，填充行没有 Token ID。
  const rowsPerPage = 64
  const count = Math.ceil(width/rowsPerPage)
  function at(index:number) {
    const offset = index*rowsPerPage
    const rows = Math.min(rowsPerPage,width-offset)
    const cols = s.dims.hidden
    const local = (i:number) => offset+i
    const selected = (i:number) => hit && start+local(i) === id
    return { rows,cols,color:embedColor, page:{ index,count,at },
      name:`${s.side}${r.id} 的词表分片 E　${width} × ${cols}`,
      label:`片内行 ${offset}–${offset+rows-1}` + (hit ? `，命中第 ${id-start} 行` : ''),
      bands:sequence(rows,i => ({ size:1, color:local(i) >= valid ? padColor : selected(i) ? 'var(--ink)' : embedColor })),
      zoomRowIds:sequence(rows,i => {
        const value = start+local(i)
        return <tspan className={selected(i) ? 'selected-token' : undefined}>
          {local(i) >= valid ? '填充' : `${state.input.character(value)} ${value}`}
        </tspan>
      }),
    }
  }
  const page = at(hit ? Math.floor((id-start)/rowsPerPage) : 0)
  return <div className={hit ? 'vocab hit' : 'vocab'} data-start={start} data-valid={valid}>
    <Grid {...page}/>
    <span>{span}</span>
    {hit && <b>「{state.input.character(id)}」{id}</b>}
    <span>{page.page.index+1} / {count} 页</span>
  </div>
}

function RankGroup({ s, state, dispatch, visible, source }: StageView) {
  const { prompt,prefix,truncated } = s.plan
  const n = s.tp*s.pcp
  const page = state.pages[s.side]
  const ids = pageRanks(s,state)
  const setPage = (v:number) => dispatch({ type:'select', side:s.side, id:(v-1)*pageSize })
  const title = { P:'Prefill', D:'Decode', R:'Prefill 与 Decode 混部' }[s.side]
  function pos(i:number) {
    const next = i === prompt
    const id = state.input.ids[i]
    const history = s.side === 'D' && i < prefix
    const replay = s.side === 'D' && i === prefix && !next
    const skipped = s.side === 'P' && i >= s.tokens
    const note = skipped ? '留给 D' : replay ? (truncated ? 'D 计算' : 'D 重算') : ''
    const title = `位置 ${i}「${state.input.characters[i]}」，Token ID ${id}${history ? '，复用前缀 KVCache' : note ? '，'+note : ''}`
    return <button key={i} data-pos={i} title={title} aria-label={title}
      className={`tok-number${i === state.token ? ' focus' : ''}${skipped ? ' skipped' : ''}${replay ? ' replay' : ''}`}
      onClick={() => dispatch({ type:'token',value:i })}>
      <b>{state.input.characters[i]}</b><span>{next && '下一步 '}{i}</span><small>{id}</small>
      {note && <em className="token-note">{note}</em>}
    </button>
  }
  return <>
    <div className="stage-top">
      <div><span className={`stage-badge ${s.side}`}>{s.side}</span><strong>{title}</strong>
        <span>TP {s.tp} · SP = {spSize(s.sp,s.tp)} · PCP {s.pcp} · DCP {s.dcp} · interleave size {s.interleave}</span>
        {s.side === 'P' && <strong>计算 {s.tokens} / {prompt} 个 prompt token</strong>}
        {s.side === 'D' && prefix < prompt && <strong>首步{truncated ? '计算' : '重算'}位置 {prefix}</strong>}
        <span>{n/s.dcp} 个 DCP 通信组 · 每行 {s.model === 'mla' ? '压缩 KV' : '每个 KV 头'} 存 {copiesPerKV(s)} 份</span>
      </div>
      {n > pageSize && <div className="pagebar">{ids[0]}–{ids.at(-1)} / {n} 卡
        <button aria-label="上一页 rank" disabled={!page} onClick={() => setPage(page)}>‹</button>
        <label>页 <NumberBox n={page+1} min={1} max={Math.ceil(n/pageSize)} label={s.side+' 页码'} defer set={setPage}/></label>
        <button aria-label="下一页 rank" disabled={(page+1)*pageSize >= n} onClick={() => setPage(page+2)}>›</button>
      </div>}
    </div>
    <Parallelism s={s} state={state} visible={visible} dispatch={dispatch}/>
    <div className="column-head"><span>Rank / 坐标</span><span className="embed">词表 E</span><span>Attention 权重</span>
      <div className="axis-row"><span className="axis-key"><b>Token</b>位置<span className="embed">Token ID</span></span>
        <div className="axis-tokens">{visible.map(pos)}</div>
        <span className="col-count">行数</span><span className="next-heading">{s.side === 'P' ? '下一步' : pos(prompt)}</span></div>
    </div>
    {ids.map(id => {
      const r = rankLayout(s,id)
      const selected = state.focus.side === s.side && state.focus.id === id
      const key = s.side+'-'+id
      const inspect = () => {
        dispatch({ type:'select', side:s.side, id })
        requestAnimationFrame(() => (document.getElementById('weights') ?? document.getElementById('attention'))?.scrollIntoView({ block:'nearest' }))
      }
      return <div className={selected ? 'worker selected' : 'worker'} key={id} id={'rank-'+key}>
        <div><button className="rank-button" data-inspect={key} aria-pressed={selected} onClick={inspect}
          aria-label={`查看 ${s.side}${id} 的权重和分工`}>
          <b>{s.side}{id}</b><small>PCP {r.p} · TP {r.t}</small><small>DCP 通信组 {r.group} · 分片 {r.shard}</small>
        </button></div>
        <EmbeddingShard s={s} r={r} state={state}/>
        <WeightRows s={s} r={r} inspect={inspect}/>
        <Tracks s={s} r={r} state={state} dispatch={dispatch} visible={visible} source={source}/>
      </div>
    })}
  </>
}

function Handoff({ plan,state,dispatch }: { plan:Stage['plan']; state:State; dispatch:Dispatch }) {
  const { mode,prompt,last,prefill,prefix,truncated } = plan
  const { input,config } = state
  const tail = <button className={styles.tail} aria-pressed={state.token === last}
    title={`追踪最后一个 prompt token，Token ID ${input.ids[last]}`}
    onClick={() => dispatch({ type:'token',value:last })}>位置 {last}「{input.characters[last]}」</button>
  const sample = <span>采样首个生成 token（位置 {prompt}）</span>
  if (truncated) return <div className={styles.replay} aria-label="P/D 交接" aria-live="polite">
    <div className={styles.replayFlow}>
      <b>P 只计算位置 {rangeText([0,prefill])}（{prefill} / {prompt} 个 token）</b>
      <strong>末位留给 D</strong>
      <span>→</span><span>D 首步计算 {tail}</span><span>→</span>{sample}
    </div>
    <table className={styles.handoff} aria-label="混合模型各层的交接与更新">
      <thead><tr>
        <th scope="col">混合模型</th>
        <th scope="col">P 传给 D 的前缀</th>
        <th scope="col">D 处理位置 {last}「{input.characters[last]}」</th>
      </tr></thead>
      <tbody>
        <tr>
          <th scope="row">{config.model.toUpperCase()} 层</th>
          <td className="cache">位置 {rangeText([0,prefix])} 的 KVCache，共 {prefix} 行</td>
          <td>在位置 {last} 写入本地 KV，当前查询可见 {prompt} 行</td>
        </tr>
        <tr>
          <th scope="row">线性注意力层</th>
          <td>处理完前 {prefix} 个 token 的递归状态 <b>S<sub>{prefix}</sub></b></td>
          <td><b>S<sub>{prompt}</sub> = F(S<sub>{prefix}</sub>, x<sub>{last}</sub>)</b>，末位只更新一次</td>
        </tr>
      </tbody>
    </table>
    <span>若 P 传来 S<sub>{prompt}</sub>，D 再输入「{input.characters[last]}」就会重复更新。逐卡矩阵和 KVCache 行对应 {config.model.toUpperCase()} 层。</span>
  </div>
  return <div className={styles.replay} aria-label="P/D 交接" aria-live="polite">
    <div className={styles.replayFlow}>
      <b>Prompt 共 {prompt} 个 token</b>
      <span>P 计算位置 <b>{rangeText([0,prefill])}</b>（{prefill} 个）</span>
      <span>→</span>
      <span className="cache">{prefix ? <>D 复用前 {prefix} 行 KVCache</> : 'D 无可复用前缀'}</span>
      {mode !== 'ignore' && <><span>→</span><span>D 重算 {tail}</span><span>→</span>{sample}</>}
    </div>
    {mode === 'ignore' ? <span>简化视图把整个 prompt 当作已就绪的历史，省略 D 对末位 {tail} 的处理。</span> :
      <span>
        {mode === 'linear' && '单 token 请求不截短 P 输入。此处只展示空前缀，省略递归状态交接。'}
        D 需要末位的 logits 才能采样。{prefix > 0 && '即使末行 KV 随物理块一起到达，D 也只复用前缀。'}
      </span>}
  </div>
}

export function Ranks(props: View) {
  const { stages, state, dispatch } = props
  const { tokens, model, recompute } = state.config
  const [choice,setChoice] = useState<TransferMode | 'off'>('push')
  const [prefill,decode] = stages
  const { prefix,truncated } = prefill.plan
  const limit = decode ? transferLimit(prefill,decode) : ''
  const differs = decode && !limit && transferSourcesDiffer(prefill,decode)
  const mode = differs ? choice : 'push'
  const source = decode && prefix > 0 && mode !== 'off' && !limit ? { p:prefill, mode } : undefined
  // 仅截取逐卡图的可见列。并行分片、通信和行数统计始终使用整个请求。
  const position = Math.min(state.token,tokens-1)
  const [start,end] = corpusVerses(state.config.corpus).find(range => within(position,range))!
  const visible = indices([start,Math.min(tokens,end)])
  const ref = useMatrixScale('ranks')
  return <section className="board" aria-label="各 rank 存储与计算位置">
      <div className="chart-bar">
        <h2>逐卡分布</h2>
        <div className="legend">
          <span><i className="embed"/>词表 E</span><span><i className="x"/>{inputLabel}</span>
          <span><i className="q"/>Q 投影</span><span><i className="kv"/>{model === 'mla' ? '压缩 KV 投影' : 'K / V 投影'}</span>
          <span><i className="cache"/>KVCache</span>
          <span><i className="y"/>{outputLabel}</span>
        </div>
        {decode && <div className="protocol-switches">
          {differs && <div className="transfer-switch" role="radiogroup" aria-label="KVCache 来源">
            KVCache 来源
            {(['off','push','pull'] as const).map(value => <label key={value}>
              <input type="radio" name="transfer" value={value} checked={mode === value} onChange={() => setChoice(value)}/>
              {{off:'隐藏',push:'Push',pull:'Pull'}[value]}
            </label>)}
          </div>}
          <div className="recompute-switch" role="radiogroup" aria-label="P/D 最后一个 prompt token 的处理">
            <span>最后一个 prompt token</span>
            {(['ignore','mla','linear'] as const).map(value => <label key={value}>
              <input type="radio" name="recompute" value={value} checked={recompute === value} onChange={() => dispatch({ type:'configure',changes:{ recompute:value } })}/>
              {{ignore:'不考虑重算',mla:'常规 '+model.toUpperCase(),linear:'线性注意力'}[value]}
            </label>)}
          </div>
        </div>}
      </div>
      <p className="xy-key"><b className="x">X</b> 代表 hidden states，是 Attention 的输入。<b className="y">Y</b> 是输出投影汇总后的 hidden states。
        {stages.some(s => s.sp) ? '开启 SP 时，首层 X₀ 在 TP 组内复制。后续连续 SP 层显示 AllGather 前的 X 和 ReduceScatter 后的 Y。' :
          '同一 TP 通信组的各卡持有相同的 X 和 Y。'}<br/>
        <b className="embed">E</b> 是 {state.config.vocabSize} × {state.config.hidden} 的词表权重。点击分片可翻页，深色为选中 ID，灰色为填充。下图数字为并行坐标或分片号，「全」表示组内全部坐标。</p>
      <Poem state={state} dispatch={dispatch} visible={visible}/>
      {decode && <Handoff plan={prefill.plan} state={state} dispatch={dispatch}/>}
      <div className="canvas" id="ranks" ref={ref} style={{ '--n':visible.length } as CSSProperties}>
        {stages.map((s,i) => <Fragment key={s.side}>
          {i > 0 && <div className="connect">↓<span><b>{truncated ? '前缀 KVCache 与递归状态交接' : 'KVCache 交接'}</b>　{limit || <>
            {source && <>P 卡号表示复用来源。{!differs ? '本次请求的 Push 和 Pull 来源相同。' :
              mode === 'push' ? 'Push 按接收卡选择 P 端副本。' : 'Pull 按请求轮换副本，图中取本批第一个请求。'}</>}
            {mode === 'off' && differs && '已隐藏 P 卡号。'}
            {prefix < tokens && <>D 在位置 {prefix} 本地写入 KV。下方 KVCache 行数包含这次写入。</>}
          </>}</span></div>}
          <RankGroup s={s} state={state} dispatch={dispatch} visible={visible} source={s.side === 'D' ? source : undefined}/>
        </Fragment>)}
      </div>
      <div className="guide" id="guide">
        {state.token === tokens ? '正在查看新增的 Decode 位置。' : '点击任一格追踪 token，点击卡号切换 rank。'}
        {' '}白点{source && '或深绿色格'}标出所选位置和头的归属。行数统计各行在整个 prompt 中的有效位置。右侧单列显示位置 {tokens} 的下一步输入。
      </div>
    </section>
}
