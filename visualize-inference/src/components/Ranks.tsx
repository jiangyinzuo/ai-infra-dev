import { Fragment, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { copiesPerKV, countInRange, hasInput, inputStage, kvHeadForQuery, rankLayout, spSize, trace, type Group, type Rank, type Side, type Stage } from '../core/layout.ts'
import { buildTpHeadFormulaExamples, compareRankKvCache, type CoordTone } from '../features/kvCompare.ts'
import { sequenceLayout } from '../features/sequence.ts'
import { transferLimit, transferParts, transferSourcesDiffer, type TransferMode, type TransferPart } from '../features/transfer.ts'
import {
  buildForwardSteps,
  buildStepFlights,
  cacheTrackName,
  poolTrackName,
  resolveCellPhase,
  resolvePoolCellPhase,
  type CellPhase,
  type ForwardStep,
  type RankTrackKind,
} from '../features/forward.ts'
import {
  poolCellTooltip,
  poolKeyHeadGroups,
  poolReadersAt,
  poolStoreSummary,
  poolWriterTag,
  poolWritersAt,
  stackedLeaderDecision,
} from '../features/kvPool.ts'
import { corpusLength, corpusVerses } from '../core/tokens.ts'
import { embeddingOwner, vocabShard } from '../features/embedding.ts'
import { indices, pageSize, rangeText, sequence, within } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import { Grid, embedColor, padColor, useMatrixScale } from './Matrix.tsx'
import { NumberBox, TokenPosition } from './NumberInputs.tsx'
import { WeightRows } from './Weights.tsx'
import { Parallelism } from './Parallelism.tsx'
import { ForwardPlayer } from './ForwardPlayer.tsx'
import { BlockFlightOverlay } from './BlockFlightOverlay.tsx'
import { KvPoolBody, kvPoolHeadingMeta } from './KvPoolDetail.tsx'
import { HiSparseHostLane, HiSparseTransferAnalysis } from './HiSparseDetail.tsx'
import { hisparsePushSourceAt } from '../features/hisparse.ts'
import { loadSavedRanksUI, saveRanksUI } from '../features/storage.ts'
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
    const link = (id:number) => <button key={id} type="button" data-focus={`${s.side}-${id}`}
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
      {!next && token < from.plan.startToken ? (
        <>
          <span className="path-part"><span>状态</span><b className="cache">已命中 Prefix Cache / 前序 Chunk（&lt; req.start_token={from.plan.startToken}）</b></span>
          {part(c.split ? 'P KVCache' : 'KVCache', stages[0], trace(stages[0], token, head).cacheRanks, 'cache')}
          {c.split && part('D KVCache', stages[1], trace(stages[1], token, head).cacheRanks, 'cache')}
        </>
      ) : !next && !tail && token >= from.plan.prefill ? (
        <span className="path-part"><span>状态</span><b className="x">超出 req.end_token={from.plan.endToken}（未进入本轮计算与传输）</b></span>
      ) : (
        <>
          {part('查词表',from,{ count:1, at:() => owner.rank },'embed')}
          {origin.qRanks.count > 0 && part(`Q 头 ${head} 投影`,from,origin.qRanks,'q')}
          {origin.kvRanks.count > 0 && part(c.model === 'mla' ? '压缩 KV 投影' : `KV 头 ${origin.kvHead} 投影`,from,origin.kvRanks,'kv')}
          {tail && !from.plan.truncated && part('P 本地 KVCache',stages[0],trace(stages[0],token,head).cacheRanks,'cache')}
          {part(tail ? 'D 本地写入 KVCache' : c.split && !next ? 'P KVCache' : 'KVCache',from,origin.cacheRanks,'cache')}
          {c.split && !next && !tail && token < from.plan.prefix && part('D KVCache',stages[1],trace(stages[1],token,head).cacheRanks,'cache')}
        </>
      )}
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
        <option value="yue">范仲淹《岳阳楼记》</option>
        <option value="tao">陶渊明《桃花源记》</option>
      </select></label>
      {lines.length > 1 && <span>显示 {rangeText([visible[0],visible.at(-1)!+1])} / {tokens}</span>}
      {tokens < corpusLength(corpus) && <button type="button" onClick={() => dispatch({ type:'configure', changes:{ tokens:corpusLength(corpus) } })}>使用全文（{corpusLength(corpus)}）</button>}
      {input.edited && <button type="button" onClick={() => dispatch({ type:'restore-ids' })}>恢复原文</button>}
    </div>
    <div className={styles.verses} style={{ gridTemplateRows:`repeat(${Math.ceil(lines.length/3)}, auto)` }}>
      {lines.map(([start,end]) => <div key={start} className={start === visible[0] ? styles.currentVerse : styles.verse}>
        <span>{start}</span>
        {indices([start,Math.min(tokens,end)]).map(i => {
          const id = input.ids[i]
          const title = `位置 ${i}「${input.characters[i]}」 · Token ID ${id}`
          return <button key={i} type="button" data-pos={i} aria-pressed={i === token} title={title} aria-label={title}
            className={id === selectedID ? styles.sameId : ''} onClick={() => dispatch({ type:'token', value:i })}>
              {input.characters[i]}
            </button>
        })}
      </div>)}
    </div>
  </div>
}

type StageView = {
  s: Stage
  state: State
  dispatch: Dispatch
  visible: number[]
  source?: { p: Stage; mode: TransferMode }
  activeStep?: ForwardStep
  kvCompare?: boolean
  compareRefId?: number
  onToggleKvCompare?: () => void
  onSelectCompareRef?: (side: Side, id: number) => void
}

function coordClass(tone?: CoordTone): string | undefined {
  if (!tone || tone === 'none') return undefined
  return `coord-hl coord-${tone}`
}

function isLivePhase(phase: CellPhase) {
  return (
    phase === 'active' ||
    phase === 'resident' ||
    phase === 'reading' ||
    phase === 'partial' ||
    phase === 'reducing' ||
    phase === 'receiving' ||
    phase === 'receiving-partial' ||
    phase === 'in-place'
  )
}

function Tracks({ s, r, state, dispatch, visible, source, activeStep }: StageView & { r: Rank }) {
  const { head, token } = state
  const { prompt, prefix, last, truncated, startToken, endToken, prefill, reachesPromptEnd } = s.plan
  const mla = s.model === 'mla'
  const kv = kvHeadForQuery(head,s.qHeads,s.kvHeads)
  const layerRows = new Set(sequenceLayout(s,r,false).local.valid)
  const decodeRow = sequenceLayout(s,r,true).local.valid.length > 0
  const shard = vocabShard(s,r.p,r.t)
  const positions = indices([0,prompt])

  function track(style:RankTrackKind, label:ReactNode, text:string, part?:TransferPart, layerIdx = 0) {
    const cache = style === 'cache'
    const hidden = style === 'x' || style === 'y'
    const hisparse = Boolean(state.config.hisparse && s.side === 'D')
    const hisparseP = Boolean(state.config.hisparse && s.side === 'P')
    const match = style === 'q' || style === 'o' ? within(head,r.q) : style === 'kv' || cache ? within(kv,part?.heads ?? r.kv) : true
    const kvPool = state.config.kvPool
    // KVCache 由 DCP 决定落点。单 token 投影、SP 层间行和查表各自有独立的归属。
    function baseActive(i:number) {
      if (cache) {
        if (i === prompt && !reachesPromptEnd) return false
        if (s.side === 'P' && i >= prefill) return false
        if (s.side === 'R' && i < prompt && i >= prefill) return false
        if (s.side === 'D' && i >= prefix && i < prompt && !(reachesPromptEnd && i === last)) return false
        return countInRange(s,r,i,i+1,true) > 0
      }
      if (!hasInput(s,i)) return false
      if (style === 'embed') {
        const id = state.input.ids[i]
        return id >= shard.start && id < shard.start+shard.valid
      }
      if (s.side === 'D' || i === prompt) return hidden ? decodeRow : r.projectNext
      return hidden ? layerRows.has(i) : countInRange(s,r,i,i+1,false) > 0
    }
    function expandedActive(i:number) {
      if ((style !== 'x' && style !== 'y') || !s.sp) return baseActive(i)
      if (!hasInput(s,i)) return false
      if (s.side === 'D' || i === prompt) return r.projectNext
      return countInRange(s,r,i,i+1,false) > 0
    }
    function stateAt(i:number) {
      return resolveCellPhase(activeStep,s,r,state.input,style,i,baseActive(i),expandedActive(i),layerIdx)
    }
    const empty = s.side === 'D' && !cache && !(hisparse && style === 'kv') && (!reachesPromptEnd || prefix === prompt)
    function cell(i:number) {
      const baseOn = baseActive(i)
      const { phase, spGathered } = stateAt(i)
      const on = isLivePhase(phase)
      const released = phase === 'released'
      const isReplayPos = s.side === 'D' && reachesPromptEnd && prefix < prompt && i === last
      const local = on && isReplayPos
      const preCached = cache && on && i < startToken
      const inTransfer = i >= startToken && i < prefix
      const skipped =
        (s.side === 'P' && i >= prefill) ||
        (s.side === 'R' && i < prompt && i >= prefill) ||
        (s.side === 'D' && i >= prefix && i < prompt && !isReplayPos)
      const fromPool = cache && kvPool && !hisparse && s.side === 'D' && on && inTransfer
      const hisparseProtocol = state.config.layerwise ? 'push' : 'pull'
      const hisparseSender = cache && hisparse && source && on && inTransfer
        ? hisparsePushSourceAt(source.p, s, r.id, i, 'indexer', hisparseProtocol)
        : null
      const from = hisparseSender !== null ? `P${hisparseSender}` : !fromPool && part && on && inTransfer ? 'P'+part.sourceAt(i) : ''
      const cellTag = preCached ? '缓' : fromPool ? '池' : from || (local && cache ? 'D' : '')
      const reserveTag = cache && baseOn && (
        i < startToken ||
        (s.side === 'D' && (((Boolean(part) || kvPool || hisparse) && inTransfer) || isReplayPos))
      )
      const pageBoundary = (hisparse || hisparseP) && cache && i < prompt && (i + 1) % s.interleave === 0 && i < visible[visible.length - 1]
      const action = skipped
        ? (s.side === 'P' && reachesPromptEnd ? 'P 不计算，留给 D' : `超出 req.end_token（${endToken}），未进入本轮区间`)
        : preCached
          ? (phase === 'reading' ? `已命中缓存（< req.start_token=${startToken}）· 当前注意力读取中` : `已命中 Prefix Cache / 前序 Chunk（< req.start_token=${startToken}），跳过重算与重传`)
          : released ? '已消费并释放'
          : phase === 'temp-gather' ? 'DCP AllGather 临时前缀'
          : phase === 'clearing' || phase === 'clearing-solid' ? 'ReduceScatter 移交给目标卡'
          : !on ? (i < startToken && !cache ? `< req.start_token=${startToken}（已缓存，无需重算）` : activeStep ? (hisparse && cache && isReplayPos ? '被 P 端 _PushDcpStripe 裁剪跳过，待 D 本地写' : '尚未计算') : '无')
          : phase === 'partial' || phase === 'receiving-partial' ? '局部和（待归约）'
          : phase === 'reducing' ? '平移叠加求和'
          : phase === 'in-place' ? (activeStep?.inPlaceOp ? `原地执行 ${activeStep.inPlaceOp.formula}（SP 区间）` : '原地更新')
          : spGathered ? (style === 'kv' ? '经 PCP AllGather 从 pcp_group 其他卡收集' : '经 TP AllGather 从 tp_group 其他卡收集')
          : hisparse && style === 'kv' && i < prompt ? 'HiSparse Top-K：从 CPU Host Source 按需加载至 NPU'
          : fromPool ? `从池化 Store L${layerIdx} 读取`
          : hisparseSender !== null ? (hisparseProtocol === 'push' ? `经 MemFabric Layerwise Push 从 P${hisparseSender} 写入 NPU Indexer` : `经 MemFabric Pull (RDMA READ) 从 P${hisparseSender} 整页拉入 NPU Indexer`)
          : from ? '复用 '+from+' 的 KVCache'
          : local ? (cache ? (hisparse ? 'D 本地写入 NPU Indexer' : 'D 本地写入 KVCache') : truncated ? 'D 首次计算' : 'D 重算')
          : phase === 'reading' ? (hisparse && cache ? 'Indexer 稀疏打分选 Top-K 页' : '读取中') : '有'
      const title = `${s.side}${r.id} · ${text} · 位置 ${i}「${state.input.characters[i]}」 · ID ${state.input.ids[i]} · ${action}`
      const phaseCls =
        phase === 'partial' ? 'partial' :
        phase === 'reducing' ? 'reducing' :
        phase === 'receiving' ? 'receiving' :
        phase === 'receiving-partial' ? 'receiving-partial' :
        phase === 'clearing' ? 'clearing' :
        phase === 'clearing-solid' ? 'clearing-solid' :
        phase === 'temp-gather' ? 'temp-gather' :
        phase === 'active' ? 'step-new' :
        phase === 'in-place' ? 'in-place' :
        phase === 'reading' ? 'step-reading' : ''
      const classes = [
        i === prompt ? '' : 'tok',
        on ? 'on' : '',
        released ? 'released' : '',
        phaseCls,
        spGathered ? 'sp-gathered' : '',
        on && match && token === i ? 'focus' : '',
        pageBoundary ? 'page-edge' : '',
      ].filter(Boolean).join(' ')
      return <button key={i} type="button" tabIndex={-1} data-pos={i} title={title} aria-label={title}
        data-source={preCached ? undefined : fromPool ? 'POOL' : from || undefined}
        data-precached={preCached || undefined}
        data-local-replay={local || undefined} data-p-skipped={skipped || undefined}
        data-tag-slot={reserveTag || undefined}
        className={classes}
        onClick={() => dispatch({ type:'token', value:i })}>{cellTag}</button>
    }
    let liveCount = 0
    let rowNew = false
    let rowReading = false
    for (const i of positions) {
      const { phase } = stateAt(i)
      if (isLivePhase(phase) || phase === 'temp-gather') liveCount++
      if (phase === 'active' || phase === 'reducing' || phase === 'receiving' || phase === 'receiving-partial' || phase === 'temp-gather' || phase === 'in-place') rowNew = true
      if (phase === 'reading') rowReading = true
    }
    if (s.side !== 'P') {
      const nextState = stateAt(prompt)
      if (nextState.phase === 'active' || nextState.phase === 'reducing' || nextState.phase === 'receiving' || nextState.phase === 'receiving-partial' || nextState.phase === 'in-place') rowNew = true
      if (nextState.phase === 'reading') rowReading = true
    }
    const trackAnchor = cache ? cacheTrackName(layerIdx) : style
    const anchorKey = `${s.side}-${r.id}-${trackAnchor}`
    const multiLayerCls = cache && s.layers > 1 ? ` layer-lane layer-lane-${layerIdx}${activeStep?.layer === layerIdx ? ' layer-lane-cur' : ''}` : ''
    const hisparseCacheCls = cache && hisparse ? ' indexer-cache' : ''
    const rowClass = `data-row ${style}${hisparseCacheCls}${multiLayerCls}${rowNew ? ' row-active' : rowReading ? ' row-reading' : ''}`
    const rowKey = `${part?.heads[0] ?? style}-l${layerIdx}`
    return <div className={rowClass} key={rowKey} data-anchor={part && part !== parts[0] ? undefined : anchorKey}>
      <span className="row-label" title={text}>{label}</span>
      <div className="blocks">{empty ? <span className="empty-caption">{activeStep && activeStep.handoff === 'pending' ? '历史位置由 P 端计算' : '历史位置已在 P 端计算'}</span> : visible.map(cell)}</div>
      <span className={`count${activeStep && liveCount === 0 ? ' count-zero' : ''}`}>{liveCount}</span>
      <span className="next-cell">{s.side !== 'P' && cell(prompt)}</span>
    </div>
  }
  const qLabel = 'Q 头 ' + rangeText(r.q)
  const isDecodeHiSparse = Boolean(state.config.hisparse && s.side === 'D')
  const isPrefillHiSparse = Boolean(state.config.hisparse && s.side === 'P')
  const kvLabel = isDecodeHiSparse ? 'Top-K Main KV' : mla ? '压缩 KV' : 'KV 头 '+rangeText(r.kv)
  const parts = source ? transferParts(source.p,s,r,source.mode) : [undefined]
  const stStep = activeStep?.stages[s.side]
  const spExpandedNow = Boolean(s.sp && (stStep?.prefill.spExpanded || stStep?.replay.spExpanded || stStep?.decode.spExpanded))
  const yPreScatter = Boolean(s.sp && (
    (stStep?.prefill.yExpanded && stStep?.prefill.y === 'partial') ||
    (stStep?.replay.yExpanded && stStep?.replay.y === 'partial') ||
    (stStep?.decode.yExpanded && stStep?.decode.y === 'partial')
  ))
  const yPostExit = Boolean(s.sp && (
    (stStep?.prefill.yExpanded && stStep?.prefill.y === 'receiving') ||
    (stStep?.replay.yExpanded && stStep?.replay.y === 'receiving') ||
    (stStep?.decode.yExpanded && stStep?.decode.y === 'receiving')
  ))
  return <div className="tracks">
    {track('embed','Embedding 查表','Token ID 命中本卡 vocab shard')}
    {s.sp && track('x0','X₀ 首层输入 hidden states','词嵌入经过首层 RMSNorm 得到的 hidden states')}
    {track('x',<>{inputLabel}{s.sp && <small>{spExpandedNow ? 'AllGather 后' : 'AllGather 前'}</small>}</>,
      s.sp ? (spExpandedNow ? 'TP AllGather 后本卡临时补齐的输入 hidden states' : '后续 SP 层 AllGather 前的本卡输入 hidden states') : '本卡输入 hidden states')}
    {track('q',qLabel,qLabel)}
    {track('kv',isDecodeHiSparse ? <>Top-K Main KV<small>Host → NPU 按需加载</small></> : kvLabel, isDecodeHiSparse ? 'HiSparse 从 CPU Host Source 加载的 Top-K Main KV 临时缓冲' : kvLabel)}
    {sequence(s.layers, layerIdx =>
      parts.map(part => {
        const prefixTag = s.layers > 1 ? <span className={`layer-tag l${layerIdx}`}>L{layerIdx}</span> : null
        const textPrefix = s.layers > 1 ? `L${layerIdx} · ` : ''
        const labelText = textPrefix + (
          isDecodeHiSparse
            ? 'NPU Indexer · K_I, Scale'
            : isPrefillHiSparse
              ? (state.config.kvPool ? '复用缓冲 · Main KV + Indexer' : 'KVCache · Main KV + Indexer')
              : mla
                ? 'KVCache · C, K_R'
                : 'KVCache · KV 头 ' + rangeText(part?.heads ?? r.kv)
        )
        const labelNode = isDecodeHiSparse
          ? <>{prefixTag}NPU Indexer · K<sub>I</sub></>
          : isPrefillHiSparse
            ? <>{prefixTag}{state.config.kvPool ? '复用槽 · Main+Idx' : 'KVCache · Main+Idx'}</>
            : mla
              ? <>{prefixTag}KVCache · C, K<sub>R</sub></>
              : <>{prefixTag}KVCache · KV 头 {rangeText(part?.heads ?? r.kv)}</>
        return track('cache', labelNode, labelText, part, layerIdx)
      }),
    )}
    {track('o','O 注意力输出','O 注意力输出 · Q 头 '+rangeText(r.q))}
    {track('y',<>{outputLabel}{s.sp && <small>{yPreScatter ? 'ReduceScatter 前' : yPostExit ? 'AllGather 后' : 'ReduceScatter 后'}</small>}</>,
      s.sp ? 'ReduceScatter 后的本卡输出 hidden states' : s.tp === 1 ? '输出投影后的 hidden states' : 'AllReduce 后的本卡输出 hidden states')}
  </div>
}

export function pageRanks(s: Stage, state: State) {
  const lo = state.pages[s.side]*pageSize
  return sequence(Math.min(s.tp*s.pcp-lo,pageSize),i => lo+i)
}

function EmbeddingShard({ s,r,state,active }: { s:Stage; r:Rank; state:State; active?:boolean }) {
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
      name:`${s.side}${r.id} 的 vocab shard E　${width} × ${cols}`,
      label:`local row ${offset}–${offset+rows-1}` + (hit ? `，命中第 ${id-start} 行` : ''),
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
  return <div className={`vocab${hit ? ' hit' : ''}${active ? ' vocab-active' : ''}`} data-start={start} data-valid={valid}>
    <Grid {...page}/>
    <span>{span}</span>
    {hit && <b>「{state.input.character(id)}」{id}</b>}
    <span>{page.page.index+1} / {count} 页</span>
  </div>
}

function RankGroup({
  s,
  state,
  dispatch,
  visible,
  source,
  activeStep,
  kvCompare = false,
  compareRefId = 0,
  onToggleKvCompare,
  onSelectCompareRef,
}: StageView) {
  const { prompt, prefix, last, truncated, startToken, endToken, prefill, reachesPromptEnd } = s.plan
  const n = s.tp*s.pcp
  const page = state.pages[s.side]
  const ids = pageRanks(s,state)
  const setPage = (v:number) => dispatch({ type:'select', side:s.side, id:(v-1)*pageSize })
  const title = {
    P: state.config.hisparse
      ? `Prefill（${state.config.kvPool ? 'KV Offload + ' : ''}${state.config.layerwise ? 'MemFabric Push' : 'MemFabric Pull'}）`
      : 'Prefill',
    D: state.config.hisparse ? 'Decode · HiSparse（NPU Indexer + 共享 Host Source）' : 'Decode',
    R: 'Prefill 与 Decode 混部',
  }[s.side]
  const stageStep = activeStep?.stages[s.side]
  const activeWeights = stageStep && stageStep.activeWeights.length > 0 ? new Set(stageStep.activeWeights) : undefined
  const pendingNext = Boolean((activeStep && !activeStep.nextTokenReady) || !reachesPromptEnd)
  const justGenerated = Boolean(activeStep && activeStep.justSampledNext)
  const clampedRefId = Math.min(n - 1, Math.max(0, compareRefId))
  const refRank = kvCompare ? rankLayout(s, clampedRefId) : null
  const showHeadDiffLegend = s.model !== 'mla' && poolKeyHeadGroups(s) > 1
  const tpExamples = kvCompare ? buildTpHeadFormulaExamples(s) : null
  const showLeaderElection = state.config.kvPool && state.config.layerwise && s.pcp > 1 && s.dcp > 1 && s.side !== 'D'
  function pos(i:number) {
    const next = i === prompt
    const id = state.input.ids[i]
    const preCached = !next && i < startToken
    const history = s.side === 'D' && !next && i >= startToken && i < prefix
    const replay = s.side === 'D' && reachesPromptEnd && prefix < prompt && i === last
    const skipped = !next && !replay && (
      (s.side === 'P' && i >= prefill) ||
      (s.side === 'R' && i >= prefill) ||
      (s.side === 'D' && i >= prefix)
    )
    const note = preCached
      ? '已缓存'
      : skipped
        ? (s.side === 'P' && reachesPromptEnd ? '留给 D' : '未传')
        : replay
          ? (truncated ? 'D 计算' : 'D 重算')
          : ''
    const nextPrefix = next ? (pendingNext ? '待生成 ' : justGenerated ? '新生成 ' : '下一步 ') : ''
    const title = `位置 ${i}「${state.input.characters[i]}」，Token ID ${id}${preCached ? `，< req.start_token(${startToken}) 已命中缓存` : history ? '，本轮传输复用前缀 KVCache' : note ? '，'+note : next && !reachesPromptEnd ? '，本轮未到 prompt 末尾' : next && pendingNext ? '，尚未采样生成' : next && justGenerated ? '，刚刚采样生成' : ''}`
    return <button key={i} type="button" data-pos={i} title={title} aria-label={title}
      className={`tok-number${i === state.token ? ' focus' : ''}${preCached ? ' precached' : ''}${skipped ? ' skipped' : ''}${replay ? ' replay' : ''}${next && pendingNext ? ' pending-next' : ''}${next && justGenerated ? ' just-generated' : ''}`}
      onClick={() => dispatch({ type:'token',value:i })}>
      <b>{state.input.characters[i]}</b><span>{nextPrefix}{i}</span><small>{id}</small>
      {note && <em className="token-note">{note}</em>}
    </button>
  }
  const activeComputeCount = Math.max(0, prefill - startToken)
  const activeTransferCount = Math.max(0, endToken - startToken)
  return <>
    <div className="stage-top">
      <div><span className={`stage-badge ${s.side}`}>{s.side}</span><strong>{title}</strong>
        <span>TP {s.tp} · SP = {spSize(s.sp,s.tp)} · PCP {s.pcp} · DCP {s.dcp} · interleave size {s.interleave}</span>
        {s.side !== 'D' && (
          <strong>
            计算 {activeComputeCount} / {prompt} 个 prompt token
            {(startToken > 0 || !reachesPromptEnd) && ` · req=[${startToken}, ${endToken})`}
          </strong>
        )}
        {s.side === 'D' && reachesPromptEnd && prefix < prompt && <strong>首步{truncated ? '计算' : '重算'}位置 {last}</strong>}
        {s.side === 'D' && !reachesPromptEnd && <strong>本轮接收 [{startToken}, {endToken})（{activeTransferCount} 行）</strong>}
        {state.config.hisparse && s.side === 'D' ? (
          <span>共享 Host 存 1 份 Main KV（仅 D0 MR）· 每卡存 1 份 NPU Indexer（共 {n} 份）</span>
        ) : state.config.hisparse && s.side === 'P' ? (
          <span>{n/s.dcp} 个 dcp_group · {state.config.kvPool ? '复用缓冲' : 'HBM'}存 Main KV + Indexer · 每行存 {copiesPerKV(s)} 份</span>
        ) : (
          <span>{n/s.dcp} 个 dcp_group · 每行 {s.model === 'mla' ? '压缩 KV' : '每个 KV 头'} 存 {copiesPerKV(s)} 份</span>
        )}
      </div>
      {n > pageSize && <div className="pagebar">{ids[0]}–{ids.at(-1)} / {n} 卡
        <button type="button" aria-label="上一页 rank" disabled={!page} onClick={() => setPage(page)}>‹</button>
        <label htmlFor={`${s.side}-rank-page`}>页 <NumberBox id={`${s.side}-rank-page`} n={page+1} min={1} max={Math.ceil(n/pageSize)} label={s.side+' 页码'} defer set={setPage}/></label>
        <button type="button" aria-label="下一页 rank" disabled={(page+1)*pageSize >= n} onClick={() => setPage(page+2)}>›</button>
      </div>}
    </div>
    <Parallelism s={s} state={state} visible={visible} dispatch={dispatch}/>
    <div className="column-head">
      <div className="col-rank-head">
        <span>Rank / Group</span>
        <button
          type="button"
          className={`rank-compare-btn${kvCompare ? ' is-on' : ''}`}
          aria-pressed={kvCompare}
          title="KVCache 相同 ⇔ DCP 分片相同 AND KV head 相同"
          onClick={onToggleKvCompare}
        >
          {kvCompare ? 'KVCache异同 ✓' : 'KVCache异同'}
        </button>
      </div>
      <span className="embed">词表 E</span>
      <span
        className="col-weights-head"
        title={s.layers > 1
          ? `叠层个数等于上方「层数」开关（L0–L${s.layers - 1}），每层 Transformer 各持有一份独立 Attention 权重；色块表示本卡 TP 分片`
          : '当前展示 1 层（L0）Attention 权重；色块表示本卡 TP 分片'}
      >
        <span className="col-weights-title">
          Attention 权重
          <em className={`col-layers-badge${s.layers > 1 ? ' is-stacked' : ''}`}>×{s.layers} 层</em>
        </span>
        <small className="col-weights-note">
          {s.layers > 1 ? `叠层 = Transformer 层数（L0–L${s.layers - 1}）` : '单层权重（L0）'}
        </small>
      </span>
      <div className="axis-row"><span className="axis-key"><b>Token</b>位置<span className="embed">Token ID</span></span>
        <div className="axis-tokens">{visible.map(pos)}</div>
        <span className="col-count">行数</span><span className="next-heading">{s.side === 'P' ? '下一步' : pos(prompt)}</span></div>
    </div>
    {kvCompare && refRank && tpExamples && (
      <div className="kv-compare-bar" role="status">
        <div className="kv-compare-row">
          <strong>对比基准：{s.side}{refRank.id}</strong>
          <span className="kv-compare-formula">
            KVCache 相同 ⇔ DCP 分片相同 AND KV head 相同
          </span>
          <span className="kv-compare-hint">（DCP 分片即 <code>dcp_rank</code> · 点击任意卡号切换基准）</span>
          <span className="kv-compare-legend">
            <em className="cmp-swatch cmp-match">相同</em>
            {s.dcp > 1 && <em className="cmp-swatch cmp-shard">DCP 分片不同</em>}
            {showHeadDiffLegend && <em className="cmp-swatch cmp-head">KV head 不同</em>}
          </span>
        </div>
        <div className="kv-compare-formulas">
          <div className="kv-formula-pill">
            <code>head_or_tp_rank = tp_rank // put_step</code>
            <span>TP 轴上互不相同的第几组 KV head（当前共 {tpExamples.numGroups} 组）</span>
            <em className="kv-formula-ex">{tpExamples.headGroupExample}</em>
          </div>
          <div className="kv-formula-pill kv-formula-pill-rep">
            <code>tp_rank % put_step</code>
            <span>同一组 KV head 里的第几个 TP 副本（0..{tpExamples.putStep - 1}）</span>
            <em className="kv-formula-ex">{tpExamples.replicaExample}</em>
          </div>
        </div>
      </div>
    )}
    {ids.map(id => {
      const r = rankLayout(s,id)
      const selected = state.focus.side === s.side && state.focus.id === id
      const key = s.side+'-'+id
      const cmp = refRank ? compareRankKvCache(s, r, refRank) : null
      const leader = showLeaderElection ? stackedLeaderDecision(s, r) : null
      const inspect = () => {
        dispatch({ type:'select', side:s.side, id })
        requestAnimationFrame(() => (document.getElementById('weights') ?? document.getElementById('attention'))?.scrollIntoView({ block:'nearest' }))
      }
      const onRankClick = () => {
        if (kvCompare) {
          onSelectCompareRef?.(s.side, id)
          dispatch({ type:'select', side:s.side, id })
          return
        }
        inspect()
      }
      const workerClass = [
        'worker',
        selected ? 'selected' : '',
        cmp ? `kv-cmp-${cmp.kind}` : '',
        !cmp && leader?.isLeader ? 'kv-leader-row' : '',
      ].filter(Boolean).join(' ')
      const combinedTitle = [cmp?.reason, leader?.tooltip].filter(Boolean).join('\n') || undefined
      return <div className={workerClass} key={id} id={'rank-'+key}>
        <div><button type="button" className="rank-button" data-inspect={key} aria-pressed={cmp ? cmp.kind === 'ref' : selected} onClick={onRankClick}
          title={combinedTitle}
          aria-label={combinedTitle ?? `查看 ${s.side}${id} 的权重和分工`}>
          <span className="rank-title-row">
            <b>{s.side}{id}</b>
            {state.config.hisparse && s.side === 'D' && (
              <em
                className={`hisparse-role-pill ${id === 0 ? 'hisparse-role-owner' : 'hisparse-role-peer'}`}
                title={id === 0 ? 'TP rank 0 注册共享 Host Source 内存区域（MR），接收 Main MLA KV + 本卡 NPU Indexer' : '共享 D0 Host Source，本卡仅对外暴露并接收 NPU Indexer KV'}
              >
                {id === 0 ? 'Host MR 主 + Idx' : '共享 Host + Idx'}
              </em>
            )}
            {cmp && <em className={`kv-cmp-pill kv-cmp-${cmp.kind}`}>{cmp.badge}</em>}
            {leader && (
              <em className={`leader-pill ${leader.isLeader ? 'leader-yes' : 'leader-skip'}`} title={leader.tooltip}>
                {leader.isLeader ? '★ 写主' : '跳过写'}
              </em>
            )}
          </span>
          <small>tp_group={r.p}, <span className={coordClass(cmp?.tpTone)}>tp_rank={r.t}</span></small>
          <small>pcp_group={r.t}, <span className={coordClass(cmp?.pcpTone)}>pcp_rank={r.p}</span></small>
          <small>
            dcp_group={r.group},{' '}
            <span className={cmp ? (cmp.kind === 'ref' ? 'coord-hl coord-ref' : coordClass(cmp.dcpTone)) : undefined}>
              {cmp ? cmp.dcpShardTag : `dcp_rank=${r.shard}`}
            </span>
          </small>
          {cmp && (
            <small className="rank-kv-head">
              <span className={cmp.kind === 'ref' ? 'coord-hl coord-ref' : coordClass(cmp.kvHeadTone)}>
                {cmp.kvHeadTag}
              </span>
            </small>
          )}
          {(cmp || leader) && (
            <div className="rank-tp-formulas">
              {cmp && (
                <>
                  <small className="rank-formula-line" title={`TP 轴上互不相同的第 ${cmp.headGroup} 组 KV head`}>
                    <span className={cmp.kind === 'ref' ? 'coord-hl coord-ref' : coordClass(cmp.kvHeadTone)}>
                      {cmp.headGroupExpr}
                    </span>
                  </small>
                  <small className="rank-formula-line" title={`同一组 KV head 里的第 ${cmp.replicaInHeadGroup} 个 TP 副本`}>
                    <span className="coord-hl coord-rep">
                      {cmp.replicaExpr}
                    </span>
                  </small>
                </>
              )}
              {leader && (
                <small className="rank-formula-line" title={leader.tooltip}>
                  <span className={`coord-hl ${leader.isLeader ? 'coord-leader-yes' : 'coord-leader-skip'}`}>
                    {leader.isLeader ? '★ ' : ''}{leader.laneExpr}
                  </span>
                </small>
              )}
            </div>
          )}
        </button></div>
        <EmbeddingShard s={s} r={r} state={state} active={Boolean(stageStep?.embedActive)}/>
        <WeightRows s={s} r={r} inspect={inspect} activeWeights={activeWeights} activeLayer={activeStep?.layer}/>
        <Tracks s={s} r={r} state={state} dispatch={dispatch} visible={visible} source={source} activeStep={activeStep}/>
      </div>
    })}
  </>
}

function LinearHandoff({ plan,state,dispatch }: { plan:Stage['plan']; state:State; dispatch:Dispatch }) {
  const { prompt,last,prefill,prefix } = plan
  const { input,config } = state
  const tail = <button type="button" className={styles.tail} aria-pressed={state.token === last}
    title={`追踪最后一个 prompt token，Token ID ${input.ids[last]}`}
    onClick={() => dispatch({ type:'token',value:last })}>位置 {last}「{input.characters[last]}」</button>
  return <div className={styles.replay} aria-label="混合模型 P/D 交接">
    <div className={styles.replayFlow}>
      <b>P 计算 {rangeText([0,prefill])}</b>
      <strong>末位留给 D</strong>
      <span>→</span><span>D 首步计算 {tail}</span><span>→</span><span>采样位置 {prompt}</span>
    </div>
    <table className={styles.handoff} aria-label="混合模型各层的交接与更新">
      <tbody>
        <tr>
          <th scope="row">{config.model.toUpperCase()} 层</th>
          <td className="cache">前缀 KVCache {rangeText([0,prefix])}（{prefix} 行）</td>
          <td>位置 {last} 写本地 KV，可见 {prompt} 行</td>
        </tr>
        <tr>
          <th scope="row">线性注意力层</th>
          <td>递归状态 <b>S<sub>{prefix}</sub></b></td>
          <td><b>S<sub>{prompt}</sub> = F(S<sub>{prefix}</sub>, x<sub>{last}</sub>)</b></td>
        </tr>
      </tbody>
    </table>
  </div>
}

function PoolLane({
  stages,
  state,
  dispatch,
  visible,
  activeStep,
  detailsOpen,
  onToggleDetails,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
  visible: number[]
  activeStep?: ForwardStep
  detailsOpen: boolean
  onToggleDetails: () => void
}) {
  const [writerStage, decodeStage] = stages
  const readerStage = decodeStage ?? writerStage
  const plan = writerStage.plan
  const numLayers = writerStage.layers
  const { layerwise } = state.config
  const summary = poolStoreSummary(stages, layerwise)
  const headingMeta = kvPoolHeadingMeta(stages, layerwise)
  const isHiSparse = Boolean(state.config.hisparse && decodeStage)
  const positions = indices([0, plan.prompt])

  let anyLive = false
  let anyWriting = false
  let anyReading = false
  for (let l = 0; l < numLayers; l++) {
    for (const i of positions) {
      const phase = resolvePoolCellPhase(activeStep, plan, i, l)
      if (isLivePhase(phase)) anyLive = true
      if (phase === 'receiving' || phase === 'active') anyWriting = true
      if (phase === 'reading') anyReading = true
    }
  }

  const activeLayer = activeStep?.commOp?.kind === 'pool-put' || activeStep?.commOp?.kind === 'pool-load'
    ? activeStep.commOp.layer
    : activeStep?.layer
  const activity: 'writing' | 'reading' | 'resident' | 'pending' =
    anyWriting ? 'writing' : anyReading ? 'reading' : anyLive ? 'resident' : 'pending'

  const laneClass = [
    'pool-lane',
    anyWriting ? 'pool-lane-writing' : anyReading ? 'pool-lane-reading' : activeStep && !anyLive ? 'pool-lane-pending' : '',
  ].filter(Boolean).join(' ')

  const nextTitle = `KV 池化 Store · 位置 ${plan.prompt}「${state.input.characters[plan.prompt]}」 · Decode 新 token 默认暂存本地 HBM（save_decode_cache=false），凑满整块后可异步写池`

  return (
    <div className={laneClass} id="pool-lane" aria-label="KV 池化 Store（MemCache 后端）">
      <div className="pool-card-bar" id="kv-pool">
        <span className="stage-badge POOL">POOL</span>
        <strong>{isHiSparse ? 'Prefill KV Offload · AscendStore（MemCache 后端）' : 'KV 池化 Store（MemCache 后端）'}</strong>
        <span className="pool-card-meta">
          {isHiSparse ? `${headingMeta} · 仅 Prefill 写/恢复前缀（Decode HiSparse 不读池，走下方 MemFabric ${layerwise ? 'Push' : 'Pull'}）` : headingMeta}
        </span>
        <button
          type="button"
          className={`pool-jump${detailsOpen ? ' pool-jump-on' : ''}`}
          aria-expanded={detailsOpen}
          onClick={onToggleDetails}
        >
          {detailsOpen ? '收起 Key 与笔记 ▴' : '展开 Key 与笔记 ▾'}
        </button>
      </div>
      <div className="pool-meta">
        <div className="pool-head">
          <span className="pool-lane-title">池化泳道</span>
          <small>点击格子联动高亮下方 Key</small>
        </div>
      </div>
      <div className="tracks">
        {sequence(numLayers, layerIdx => {
          let liveCount = 0
          let rowNew = false
          let rowReading = false
          for (const i of positions) {
            const phase = resolvePoolCellPhase(activeStep, plan, i, layerIdx)
            if (isLivePhase(phase)) liveCount++
            if (phase === 'receiving' || phase === 'active') rowNew = true
            if (phase === 'reading') rowReading = true
          }
          const multiCls = numLayers > 1 ? ` layer-lane layer-lane-${layerIdx}${activeStep?.layer === layerIdx ? ' layer-lane-cur' : ''}` : ''
          const rowClass = `data-row pool${multiCls}${rowNew ? ' row-active' : rowReading ? ' row-reading' : ''}`
          const anchor = `POOL-0-${poolTrackName(layerIdx)}`
          return (
            <div className={rowClass} key={layerIdx} data-anchor={anchor}>
              <span className="row-label" title={`${numLayers > 1 ? `L${layerIdx} · ` : ''}${summary.keySpec} · ${summary.dedupBadge}`}>
                {numLayers > 1 && <span className={`layer-tag l${layerIdx}`}>L{layerIdx}</span>}
                池化 KVCache
                {layerIdx === 0 && <small>{summary.keySpec}</small>}
              </span>
              <div className="blocks">
                {visible.map(i => {
                  const phase = resolvePoolCellPhase(activeStep, plan, i, layerIdx)
                  const on = isLivePhase(phase)
                  const preCached = on && i < plan.startToken
                  const skipped = i >= plan.prefill
                  const writers = poolWritersAt(writerStage, i, layerwise)
                  const readers = poolReadersAt(readerStage, i)
                  const tag = preCached ? '缓' : on ? poolWriterTag(writerStage, writers) : ''
                  const layerTitlePrefix = numLayers > 1 ? `[L${layerIdx}] ` : ''
                  const title = skipped
                    ? `${layerTitlePrefix}KV 池化 Store · 位置 ${i}「${state.input.characters[i]}」 · ${plan.reachesPromptEnd ? '末位留给 D 本地计算，不经 P 写池' : `超出 req.end_token（${plan.endToken}），未进入本轮写池`}`
                    : preCached
                      ? `${layerTitlePrefix}KV 池化 Store · 位置 ${i}「${state.input.characters[i]}」 · 已命中缓存（< req.start_token=${plan.startToken}），跳过重复写/读`
                      : `${layerTitlePrefix}${poolCellTooltip(writerStage, readerStage, i, state.input.characters[i], writers, readers, phase, layerwise, layerIdx)}`
                  const phaseCls =
                    phase === 'receiving' ? 'receiving' :
                    phase === 'reading' ? 'step-reading' :
                    phase === 'active' ? 'step-new' : ''
                  const classes = [
                    'tok',
                    on ? 'on' : '',
                    phaseCls,
                    on && state.token === i ? 'focus' : '',
                  ].filter(Boolean).join(' ')
                  return (
                    <button
                      key={i}
                      type="button"
                      tabIndex={-1}
                      data-pos={i}
                      data-writer={preCached ? undefined : tag || undefined}
                      data-precached={preCached || undefined}
                      data-p-skipped={skipped || undefined}
                      data-tag-slot={!skipped || undefined}
                      title={title}
                      aria-label={title}
                      className={classes}
                      onClick={() => dispatch({ type: 'token', value: i })}
                    >
                      {tag}
                    </button>
                  )
                })}
              </div>
              <span className={`count${activeStep && liveCount === 0 ? ' count-zero' : ''}`}>{liveCount}</span>
              <span className="next-cell">
                <button
                  type="button"
                  tabIndex={-1}
                  data-pos={plan.prompt}
                  title={nextTitle}
                  aria-label={nextTitle}
                  className="pool-next-slot"
                  onClick={() => dispatch({ type: 'token', value: plan.prompt })}
                />
              </span>
            </div>
          )
        })}
      </div>
      {detailsOpen && (
        <div className="pool-card-body">
          <KvPoolBody
            stages={stages}
            state={state}
            dispatch={dispatch}
            visible={visible}
            activeLayer={activeLayer}
            activity={activity}
          />
        </div>
      )}
    </div>
  )
}

export function Ranks(props: View & { resetNonce?: number }) {
  const { stages, state, dispatch, resetNonce = 0 } = props
  const { tokens, model, recompute, kvPool, layerwise, hisparse, layers } = state.config
  const [choice,setChoice] = useState<TransferMode | 'off'>('push')
  const [initialUI] = useState(loadSavedRanksUI)
  const [playback,setPlayback] = useState(initialUI.playback)
  const [animPaused,setAnimPaused] = useState(false)
  const [animNonce,setAnimNonce] = useState(0)
  const [poolDetailsOpen,setPoolDetailsOpen] = useState(initialUI.poolDetailsOpen)
  const [hisparseDetailsOpen,setHisparseDetailsOpen] = useState(initialUI.hisparseDetailsOpen)
  const [kvCompare,setKvCompare] = useState(initialUI.kvCompare)
  const [compareRefs,setCompareRefs] = useState<Record<Side, number>>(initialUI.compareRefs)
  const prevExampleRef = useRef(state.example)
  const prevResetRef = useRef(resetNonce)
  const prevHisparseRef = useRef(hisparse)
  const steps = buildForwardSteps(stages,state.input,kvPool,layerwise,hisparse)
  useEffect(() => {
    const exampleChanged = prevExampleRef.current !== state.example
    const resetTriggered = prevResetRef.current !== resetNonce
    const hisparseTurnedOn = !prevHisparseRef.current && hisparse
    prevExampleRef.current = state.example
    prevResetRef.current = resetNonce
    prevHisparseRef.current = hisparse
    if (hisparseTurnedOn || (exampleChanged && state.example === 'hisparse')) {
      setPoolDetailsOpen(false)
      setHisparseDetailsOpen(true)
    }
    if (resetTriggered || (exampleChanged && state.example)) {
      setPlayback({ index:0, id:'init', overview:false })
      if (resetTriggered) {
        setPoolDetailsOpen(true)
        setHisparseDetailsOpen(true)
        setKvCompare(false)
        setCompareRefs({ P: 0, D: 0, R: 0 })
      }
      setAnimNonce(n => n + 1)
    }
  }, [state.example, resetNonce, hisparse])
  useEffect(() => {
    saveRanksUI({ playback, poolDetailsOpen, hisparseDetailsOpen, kvCompare, compareRefs })
  }, [playback, poolDetailsOpen, hisparseDetailsOpen, kvCompare, compareRefs])
  const matched = steps.findIndex(item => item.id === playback.id)
  const stepIndex = matched >= 0 ? matched : Math.min(playback.index, steps.length - 1)
  const activeStep = playback.overview ? undefined : steps[stepIndex]
  const goToStep = (index:number) => {
    const clamped = Math.max(0, Math.min(index, steps.length - 1))
    setPlayback({ index:clamped, id:steps[clamped].id, overview:false })
    setAnimNonce(n => n + 1)
  }
  const [prefill,decode] = stages
  const { prefix, truncated, startToken, endToken, reachesPromptEnd, last } = prefill.plan
  const limit = decode ? transferLimit(prefill,decode) : ''
  const differs = decode && !kvPool && !layerwise && !hisparse && !limit && transferSourcesDiffer(prefill,decode)
  const mode = differs ? choice : 'push'
  const source = decode && (!kvPool || hisparse) && prefix > startToken && mode !== 'off' && !limit ? { p:prefill, mode } : undefined
  // 仅截取逐卡图的可见列。并行分片、通信和行数统计始终使用整个请求。
  const position = Math.min(state.token,tokens-1)
  const [start,end] = corpusVerses(state.config.corpus).find(range => within(position,range))!
  const visible = indices([start,Math.min(tokens,end)])
  const ref = useMatrixScale('ranks')
  const flights = buildStepFlights(activeStep, stages, state.input, visible, mode === 'off' ? 'push' : mode)
  const hasAnim = Boolean(activeStep?.commOp || activeStep?.inPlaceOp)
  const layoutKey = `${activeStep?.id ?? 'overview'}-${hisparse ? 'hs1' : 'hs0'}-${kvPool ? 'pool' : 'p2p'}-${poolDetailsOpen ? 'd1' : 'd0'}-${hisparseDetailsOpen ? 'h1' : 'h0'}-${kvCompare ? 'cmp1' : 'cmp0'}-${layerwise ? 'lw' : 'bulk'}-L${layers}-r${startToken}-${endToken}-${stages.map(s => `${s.side}${s.tp}x${s.pcp}x${s.dcp}${s.sp ? 's' : ''}`).join('-')}-${state.pages.P}-${state.pages.D}-${state.pages.R}-${recompute}-${mode}-${visible[0]}-${visible.at(-1)}`
  const connectClass = activeStep
    ? activeStep.handoff === 'active'
      ? 'connect connect-active'
      : activeStep.handoff === 'pending'
        ? 'connect connect-pending'
        : 'connect'
    : 'connect'
  return <section className="board" aria-label="各 rank 存储与计算位置">
      <div className="chart-bar">
        <h2>逐卡分布</h2>
        <div className="legend">
          <span><i className="embed"/>词表 E</span><span><i className="x"/>{inputLabel}</span>
          <span><i className="q"/>Q 投影</span><span><i className="kv"/>{model === 'mla' ? '压缩 KV 投影' : 'K / V 投影'}</span>
          <span><i className="cache"/>{hisparse ? (kvPool ? 'P 复用缓冲' : 'P KVCache') : 'KVCache'}</span>
          {kvPool && <span><i className="pool"/>{hisparse ? 'P 池化 Store' : '池化 Store'}</span>}
          {hisparse && <>
            <span><i className="host"/>D Host Source (CPU)</span>
            <span><i className="indexer"/>D NPU Indexer</span>
          </>}
          <span><i className="o"/>O 注意力输出</span>
          <span><i className="y"/>{outputLabel}</span>
        </div>
        <div className="protocol-switches">
          <div
            className="hisparse-switch"
            role="radiogroup"
            aria-label="Decode HiSparse 开关"
            title="开启 PD 分离 + Prefill(PCP + DCP + KVOffload) + Decode HiSparse（Shared Host Source + NPU Indexer + MemFabric Layerwise Push）"
          >
            <span>HiSparse</span>
            {([false, true] as const).map(enabled => <label key={String(enabled)}>
              <input
                type="radio"
                name="hisparse"
                value={enabled ? 'on' : 'off'}
                checked={hisparse === enabled}
                onChange={() => {
                  dispatch({ type: 'configure', changes: { hisparse: enabled } })
                  setAnimNonce(n => n + 1)
                }}
              />
              {enabled ? '开启' : '关闭'}
            </label>)}
          </div>
          <div className="pool-switch" role="radiogroup" aria-label="KV 池化 Store 开关">
            <span>KV 池化 Store</span>
            {([false, true] as const).map(enabled => <label key={String(enabled)}>
              <input
                type="radio"
                name="kvPool"
                value={enabled ? 'on' : 'off'}
                checked={kvPool === enabled}
                onChange={() => {
                  dispatch({ type: 'configure', changes: { kvPool: enabled } })
                  setAnimNonce(n => n + 1)
                }}
              />
              {enabled ? '开启' : '关闭'}
            </label>)}
          </div>
          <div
            className="layerwise-switch"
            role="radiogroup"
            aria-label="use_layerwise 逐层流水开关"
            title="False：整步算完后批量传输（wait_for_save）；True：逐层流水传输（池化用 AscendStore save_kv_layer / wait_for_layer_load，P/D 非池化用 MooncakeLayerwise Push）"
          >
            <span>use_layerwise</span>
            {([false, true] as const).map(enabled => <label key={String(enabled)}>
              <input
                type="radio"
                name="layerwise"
                value={enabled ? 'true' : 'false'}
                checked={layerwise === enabled}
                onChange={() => {
                  dispatch({ type: 'configure', changes: { layerwise: enabled } })
                  setAnimNonce(n => n + 1)
                }}
              />
              {hisparse ? (enabled ? 'True · Push (逐层)' : 'False · Pull (批量)') : (enabled ? 'True · 逐层' : 'False · 批量')}
            </label>)}
          </div>
          <div className="layers-switch" role="radiogroup" aria-label="展示层数">
            <span>层数</span>
            {([1, 2, 3] as const).map(n => <label key={n}>
              <input
                type="radio"
                name="layers"
                value={n}
                checked={layers === n}
                onChange={() => {
                  dispatch({ type: 'configure', changes: { layers: n } })
                  setAnimNonce(n => n + 1)
                }}
              />
              {n} 层
            </label>)}
          </div>
          {decode && differs && <div className="transfer-switch" role="radiogroup" aria-label="KVCache 来源">
            KVCache 来源
            {(['off','push','pull'] as const).map(value => <label key={value}>
              <input type="radio" name="transfer" value={value} checked={mode === value} onChange={() => setChoice(value)}/>
              {{off:'隐藏',push:'Push',pull:'Pull'}[value]}
            </label>)}
          </div>}
          {decode && <div className="recompute-switch" role="radiogroup" aria-label="P/D 最后一个 prompt token 的处理">
            <span>最后一个 prompt token</span>
            {(['ignore','mla','linear'] as const).map(value => <label key={value}>
              <input type="radio" name="recompute" value={value} checked={recompute === value} onChange={() => dispatch({ type:'configure',changes:{ recompute:value } })}/>
              {{ignore:'不考虑重算',mla:'常规 '+model.toUpperCase(),linear:'线性注意力'}[value]}
            </label>)}
          </div>}
        </div>
      </div>
      <Poem state={state} dispatch={dispatch} visible={visible}/>
      {decode && truncated && reachesPromptEnd && <LinearHandoff plan={prefill.plan} state={state} dispatch={dispatch}/>}
      <ForwardPlayer
        steps={steps}
        stepIndex={stepIndex}
        overview={playback.overview}
        visible={visible}
        hasAnim={hasAnim}
        animPaused={animPaused}
        onStep={goToStep}
        onReset={() => goToStep(0)}
        onToggleOverview={() => setPlayback(prev => ({ ...prev, overview:!prev.overview }))}
        onTogglePause={() => setAnimPaused(p => !p)}
        onReplay={() => { setAnimPaused(false); setAnimNonce(n => n + 1) }}
        onJumpToken={pos => dispatch({ type:'token', value:pos })}
      />
      <div className={`canvas${animPaused ? ' anim-paused' : ''}${kvCompare ? ' kv-compare-on' : ''}`} id="ranks" ref={ref} data-anim={animNonce % 2} style={{ '--n':visible.length } as CSSProperties}>
        {stages.map((s,i) => <Fragment key={s.side}>
          {i > 0 && (
            hisparse ? (
              <>
                {kvPool && (
                  <PoolLane
                    stages={stages}
                    state={state}
                    dispatch={dispatch}
                    visible={visible}
                    activeStep={activeStep}
                    detailsOpen={poolDetailsOpen}
                    onToggleDetails={() => setPoolDetailsOpen(open => !open)}
                  />
                )}
                <HiSparseHostLane
                  stages={stages}
                  state={state}
                  dispatch={dispatch}
                  visible={visible}
                  activeStep={activeStep}
                  onJumpToAnalysis={() => {
                    setHisparseDetailsOpen(true)
                    requestAnimationFrame(() =>
                      document.getElementById('hisparse-analysis-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
                    )
                  }}
                />
              </>
            ) : kvPool ? (
              <PoolLane
                stages={stages}
                state={state}
                dispatch={dispatch}
                visible={visible}
                activeStep={activeStep}
                detailsOpen={poolDetailsOpen}
                onToggleDetails={() => setPoolDetailsOpen(open => !open)}
              />
            ) : (
              <div className={connectClass}>↓<span><b>{layerwise ? 'P → D Layerwise Push（MooncakeLayerwiseConnector 逐层推送）' : truncated && reachesPromptEnd ? '前缀 KVCache 与递归状态交接' : 'KVCache 交接'}</b>{(startToken > 0 || !reachesPromptEnd) && <>　区间 [{startToken}, {endToken})</>}{limit ? <>　{limit}</> : <>
                {source && <>　绿格 P 卡号为复用来源{layerwise ? '（逐层 Push）' : differs ? (mode === 'push' ? '（Push 按接收卡选择）' : '（Pull 按请求轮换）') : ''}</>}
                {reachesPromptEnd && prefix < tokens && <> · 位置 {last} 由 D 本地写入</>}
              </>}</span></div>
            )
          )}
          <RankGroup
            s={s}
            state={state}
            dispatch={dispatch}
            visible={visible}
            source={s.side === 'D' ? source : undefined}
            activeStep={activeStep}
            kvCompare={kvCompare}
            compareRefId={state.focus.side === s.side ? state.focus.id : compareRefs[s.side]}
            onToggleKvCompare={() => setKvCompare(v => !v)}
            onSelectCompareRef={(side, id) => setCompareRefs(prev => ({ ...prev, [side]: id }))}
          />
        </Fragment>)}
        {kvPool && !decode && (
          <PoolLane
            stages={stages}
            state={state}
            dispatch={dispatch}
            visible={visible}
            activeStep={activeStep}
            detailsOpen={poolDetailsOpen}
            onToggleDetails={() => setPoolDetailsOpen(open => !open)}
          />
        )}
        <BlockFlightOverlay
          containerRef={ref}
          flights={flights}
          opLabel={activeStep?.commOp?.label}
          inPlaceOp={activeStep?.inPlaceOp}
          paused={animPaused}
          replayKey={animNonce}
          layoutKey={layoutKey}
        />
      </div>
      {hisparse && decode && (
        <div className="hisparse-analysis-wrap" id="hisparse-analysis-section">
          <div className="hisparse-analysis-bar">
            <strong>HiSparse 跨节点 KV 传输分析</strong>
            <button
              type="button"
              className={`host-jump${hisparseDetailsOpen ? ' host-jump-on' : ''}`}
              aria-expanded={hisparseDetailsOpen}
              onClick={() => setHisparseDetailsOpen(open => !open)}
            >
              {hisparseDetailsOpen ? '收起分析面板 ▴' : '展开分析面板 ▾'}
            </button>
          </div>
          {hisparseDetailsOpen && (
            <HiSparseTransferAnalysis
              prefillStage={prefill}
              decodeStage={decode}
              protocol={layerwise ? 'push' : 'pull'}
              kvPool={kvPool}
              onChangeProtocol={next => {
                dispatch({ type: 'configure', changes: { layerwise: next === 'push' } })
                setAnimNonce(n => n + 1)
              }}
            />
          )}
        </div>
      )}
      <div className="guide" id="guide">
        点击格子追踪 token，点击卡号切换 rank；白点标记当前追踪位置与 Q 头。
      </div>
    </section>
}
