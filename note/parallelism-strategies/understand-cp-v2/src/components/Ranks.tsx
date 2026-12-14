import { Fragment, useState, type CSSProperties, type ReactNode } from 'react'
import { copiesPerKV, countInRange, kvHeadForQuery, rankLayout, spSize, trace, type Group, type Stage, type Rank } from '../core/layout.ts'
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
  const from = next ? stages.at(-1)! : stages[0]
  const origin = trace(from, token, head)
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
      {part(c.split && !next ? 'P KVCache' : 'KVCache',from,origin.cacheRanks,'cache')}
      {c.split && !next && part('D KVCache',stages[1],trace(stages[1],token,head).cacheRanks,'cache')}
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
  const mla = s.model === 'mla'
  const kv = kvHeadForQuery(head,s.qHeads,s.kvHeads)
  const layerRows = sequenceLayout(s,r,false).local.valid
  const nextRow = sequenceLayout(s,r,true).local.valid.length > 0
  const shard = vocabShard(s,r.p,r.t)
  function lookup(i:number) {
    const id = state.input.ids[i]
    return id >= shard.start && id < shard.start+shard.valid
  }
  function track(style:'embed'|'q'|'kv'|'cache'|'x'|'y'|'x0', label:ReactNode, text:string, part?:TransferPart) {
    const cache = style === 'cache'
    const embedding = style === 'embed'
    const hidden = style === 'x' || style === 'y'
    const match = style === 'q' ? within(head,r.q) : style === 'kv' || cache ? within(kv,part?.heads ?? r.kv) : true
    const future = embedding ? lookup(s.tokens) : hidden ? nextRow : cache ? r.cacheNext : r.projectNext
    const empty = !cache && s.side === 'D'
    const size = embedding ? sequence(s.tokens,lookup).filter(Boolean).length :
      hidden ? layerRows.length : cache ? r.cached : r.projected
    const message = style === 'q' ? '不接收历史 Q' : style === 'kv' ? '历史 KV 来自 P 端' : '本端仅计算下一步'
    function cell(i:number) {
      const next = i === s.tokens
      const on = next ? future : embedding ? lookup(i) : hidden ? layerRows.includes(i) : countInRange(s,r,i,i+1,cache) > 0
      const id = state.input.ids[i]
      const from = part && on && !next ? 'P'+part.sourceAt(i) : ''
      const title = `${s.side}${r.id} · ${text} · 位置 ${i}「${state.input.characters[i]}」 · ID ${id} · ${from ? '来自 '+from : on ? '有' : '无'}`
      return <button key={i} tabIndex={-1} data-pos={i} title={title} aria-label={title}
        data-source={from || undefined}
        className={`${next ? '' : 'tok'}${on ? ' on' : ''}${on && match && token === i ? ' focus' : ''}`}
        onClick={() => dispatch({ type:'token', value:i })}>{from}</button>
    }
    return <div className={`data-row ${style}`} key={part?.heads[0] ?? style}>
      <span className="row-label" title={text}>{label}</span>
      <div className="blocks">{empty ? <span className="empty-caption">{message}</span> : visible.map(cell)}</div>
      <span className="count">{empty ? '—' : size}</span>
      <span className="next-cell">{s.side !== 'P' && cell(s.tokens)}</span>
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
  const active = state.token === s.tokens ? s.side !== 'P' : s.side !== 'D'
  const hit = active && id >= start && id < start+valid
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

function RankGroup({ s, prefill, state, dispatch, visible, source }: StageView & { prefill:Stage }) {
  const n = s.tp*s.pcp
  const page = state.pages[s.side]
  const ids = pageRanks(s,state)
  const setPage = (v:number) => dispatch({ type:'select', side:s.side, id:(v-1)*pageSize })
  const title = { P:'Prefill', D:'Decode', R:'Prefill 与 Decode 混部' }[s.side]
  function pos(i:number) {
    const next = i === s.tokens
    const id = state.input.ids[i]
    const history = s.side === 'D' && !next
    const title = `位置 ${i}「${state.input.characters[i]}」，Token ID ${id}${history ? '，仅读取历史 KVCache' : ''}`
    return <button key={i} data-pos={i} title={title} aria-label={title}
      className={`tok-number${i === state.token ? ' focus' : ''}`}
      onClick={() => dispatch({ type:'token',value:i })}>
      <b>{state.input.characters[i]}</b><span>{next && '下一步 '}{i}</span><small>{id}</small>
    </button>
  }
  return <>
    <div className="stage-top">
      <div><span className={`stage-badge ${s.side}`}>{s.side}</span><strong>{title}</strong>
        <span>TP {s.tp} · SP = {spSize(s.sp,s.tp)} · PCP {s.pcp} · DCP {s.dcp} · interleave size {s.interleave}</span>
        <span>{n/s.dcp} 个 DCP 通信组 · 每行 {s.model === 'mla' ? '压缩 KV' : '每个 KV 头'} 存 {copiesPerKV(s)} 份</span>
      </div>
      {n > pageSize && <div className="pagebar">{ids[0]}–{ids.at(-1)} / {n} 卡
        <button aria-label="上一页 rank" disabled={!page} onClick={() => setPage(page)}>‹</button>
        <label>页 <NumberBox n={page+1} min={1} max={Math.ceil(n/pageSize)} label={s.side+' 页码'} defer set={setPage}/></label>
        <button aria-label="下一页 rank" disabled={(page+1)*pageSize >= n} onClick={() => setPage(page+2)}>›</button>
      </div>}
    </div>
    <Parallelism s={s} prefill={prefill} state={state} visible={visible} dispatch={dispatch}/>
    <div className="column-head"><span>Rank / 坐标</span><span className="embed">词表 E</span><span>Attention 权重</span>
      <div className="axis-row"><span className="axis-key"><b>Token</b>位置<span className="embed">Token ID</span></span>
        <div className="axis-tokens">{visible.map(pos)}</div>
        <span className="col-count">行数</span><span className="next-heading">{s.side === 'P' ? '下一步' : pos(s.tokens)}</span></div>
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

export function Ranks(props: View) {
  const { stages, state, dispatch } = props
  const { tokens, model } = state.config
  const [choice,setChoice] = useState<TransferMode | 'off'>('push')
  const [prefill,decode] = stages
  const limit = decode ? transferLimit(prefill,decode) : ''
  const differs = decode && !limit && transferSourcesDiffer(prefill,decode)
  const mode = differs ? choice : 'push'
  const source = decode && mode !== 'off' && !limit ? { p:prefill, mode } : undefined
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
        {differs && <div className="transfer-switch" role="radiogroup" aria-label="KVCache 来源">
          KVCache 来源
          {(['off','push','pull'] as const).map(value => <label key={value}>
            <input type="radio" name="transfer" value={value} checked={mode === value} onChange={() => setChoice(value)}/>
            {{off:'隐藏',push:'Push',pull:'Pull'}[value]}
          </label>)}
        </div>}
      </div>
      <p className="xy-key"><b className="x">X</b> 代表 hidden states，是 Attention 的输入。<b className="y">Y</b> 是输出投影汇总后的 hidden states。
        {stages.some(s => s.sp) ? '开启 SP 时，首层 X₀ 在 TP 组内复制。后续连续 SP 层显示 AllGather 前的 X 和 ReduceScatter 后的 Y。' :
          '同一 TP 通信组的各卡持有相同的 X 和 Y。'}<br/>
        <b className="embed">E</b> 是 {state.config.vocabSize} × {state.config.hidden} 的词表权重。点击分片可翻页，深色为选中 ID，灰色为填充。下图数字为并行坐标或分片号，「全」表示组内全部坐标。</p>
      <Poem state={state} dispatch={dispatch} visible={visible}/>
      <div className="canvas" id="ranks" ref={ref} style={{ '--n':visible.length } as CSSProperties}>
        {stages.map((s,i) => <Fragment key={s.side}>
          {i > 0 && <div className="connect">↓<span><b>历史 KVCache 交接</b>　{limit || (source ?
            <>D 端绿色格内标出来源 P 卡。{!differs ? '本次请求的 Push 和 Pull 来源相同。' :
              mode === 'push' ? 'Push 按接收卡选择 P 端副本。' : 'Pull 按请求轮换副本，图中取本批第一个请求。'}下一步由 D 端计算。</>
            : <>{tokens} 行按 D 端布局存放。Q 和权重不随请求传输。</>)}</span></div>}
          <RankGroup s={s} prefill={prefill ?? s} state={state} dispatch={dispatch} visible={visible} source={s.side === 'D' ? source : undefined}/>
        </Fragment>)}
      </div>
      <div className="guide" id="guide">
        {state.token === tokens ? '正在查看新增的 Decode 位置。' : '点击任一格追踪 token，点击卡号切换 rank。'}
        {' '}白点{source && '或深绿色格'}标出所选位置和头的归属。行数统计全部历史。下一步单独显示位置 {tokens}。
      </div>
    </section>
}
