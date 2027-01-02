import type { CSSProperties } from 'react'
import type { Stage, Rank, Weight, WeightName } from '../../core/layout.ts'
import * as L from '../../core/layout.ts'
import { ownerText, rangeText, sequence, widthOf, within } from '../../format.ts'
import { Grid, kvColor, qColor, outColor, useMatrixScale } from './Matrix.tsx'

function used(s: Stage, w: Weight) {
  return !w.phase || w.phase === s.side || s.side === 'R'
}

function nameOf(w: Weight) {
  return w.name === 'W_UK_T' ? <>W<sub>UK</sub><sup>T</sup></> : <>W<sub>{w.name.slice(2)}</sub></>
}

// 圆括号内的两项构成二维矩阵的一条轴。逐头 BMM 单独写出每个头的二维形状。
function weightDimensions(w: Weight, global = false) {
  const shape = global ? w.globalShape : w.shape
  const heads = global ? w.total : widthOf(w.range)
  const [rows, cols] = shape
  if (w.axis === 'column') return `${rows} × (${heads} × ${cols/heads})`
  if (w.axis === 'row') return `(${heads} × ${rows/heads}) × ${cols}`
  if (w.axis === 'head') return `${heads} 头，每头 ${shape[1]} × ${shape[2]}`
  return shape.join(' × ')
}

function weightMeaning(w: Weight) {
  if (w.name === 'W_KVA') return 'KV 压缩 · 整矩阵复制'
  if (w.name === 'W_KVB') return 'KV 展开 · 按 Q 头 ' + rangeText(w.range) + ' 列切'
  if (w.axis === 'head') return (w.name === 'W_UK_T' ? '变换 Q' : '还原 V 输出') + ' · Q 头 ' + rangeText(w.range)
  if (w.axis === 'full') return '整矩阵复制'
  const kv = ['W_K', 'W_V'].includes(w.name)
  return (w.axis === 'column' ? '列切' : '行切') + ' · ' + (kv ? 'KV 头 ' : 'Q 头 ') + rangeText(w.range)
}


function WeightMatrix({ w, global = false, mini = false }: { w: Weight; global?: boolean; mini?: boolean }) {
  const { axis, total, range:[a,b] } = w
  const shape = global ? w.globalShape : w.shape
  const name = nameOf(w)
  if (shape.length === 3) {
    const [count, rows, cols] = shape
    const first = global ? 0 : a
    const perRow = Math.min(count, cols <= 4 ? 8 : Math.max(2, Math.floor(32/cols)))
    return <span className="head-tiles" style={{ gridTemplateColumns:`repeat(${perRow},max-content)` }}>
      {sequence(count, i => {
        const h = first+i
        return <span key={h} className="head-tile" data-head={h}>
          {!mini && <span>{h}</span>}
          <Grid rows={rows} cols={cols} name={name} mini={mini} color={within(h,w.range) ? kvColor : '#dbe4ef'}
            label={`Q 头 ${h}，${rows} × ${cols}`}/>
        </span>
      })}
    </span>
  }
  const [rows,cols] = shape
  const vertical = axis === 'column'
  const count = global ? total : b-a
  const color = w.name === 'W_O' ? outColor : w.name.startsWith('W_Q') ? qColor : kvColor
  return <Grid rows={rows} cols={cols} color={color} mini={mini} name={name}
    label={weightDimensions(w, global)} headCols={vertical ? count : 1} headRows={axis === 'row' ? count : 1}
    highlight={global ? { x:vertical ? a*cols/total : 0, y:vertical ? 0 : a*rows/total,
      width:vertical ? (b-a)*cols/total : cols, height:vertical ? rows : (b-a)*rows/total } : undefined}/>
}

export function WeightTile({ r, name, caption }: { r: Rank; name: WeightName; caption?: string }) {
  const w = r.weights.find(item => item.name === name)!
  return <span className="tensor"><b>{nameOf(w)}</b><WeightMatrix w={w}/>
    <span className="dims">{weightDimensions(w)}</span><span>{caption}</span></span>
}

function StackedWeightMatrix({
  w,
  layers,
  activeLayer,
  active = false,
  global = false,
  mini = false,
}: {
  w: Weight
  layers: number
  activeLayer?: number
  active?: boolean
  global?: boolean
  mini?: boolean
}) {
  if (layers <= 1) return <WeightMatrix w={w} global={global} mini={mini} />
  // Render back-to-front (L_{N-1} behind top-right -> L0 front bottom-left) as real stacked matrix layers.
  const indicesBackToFront = sequence(layers, i => layers - 1 - i)
  const stepPx = mini ? 3.5 : 6
  return (
    <span
      className={`weight-stack${mini ? ' weight-stack-mini' : ' weight-stack-detail'}`}
      style={{ '--layers': layers, '--stack-step': `${stepPx}px` } as CSSProperties}
    >
      {indicesBackToFront.map(l => {
        const isCurrent = active && activeLayer === l
        const isDimmed = active && activeLayer !== undefined && activeLayer !== l
        const cls = [
          'stack-slice',
          `stack-l${l}`,
          isCurrent ? 'stack-slice-active' : '',
          isDimmed ? 'stack-slice-dim' : '',
        ].filter(Boolean).join(' ')
        return (
          <span
            key={l}
            className={cls}
            data-layer={l}
            style={{ '--l': l } as CSSProperties}
          >
            <WeightMatrix w={w} global={global} mini={mini} />
          </span>
        )
      })}
    </span>
  )
}

export function WeightRows({ s, r, inspect, activeWeights, activeLayer }: {
  s: Stage; r: Rank; inspect: () => void; activeWeights?: ReadonlySet<WeightName>; activeLayer?: number
}) {
  const weights = r.weights.filter(w => used(s,w))
  const split = weights.findIndex(w => w.axis === 'head')
  const lines = split < 0 ? [weights] : [weights.slice(0,split), weights.slice(split)]
  const dimOthers = !!activeWeights && activeWeights.size > 0
  return <div className="weight-group">
    {lines.map((line,i) => <div key={i} className="weight-line">
      {line.map(w => {
        const active = !!activeWeights?.has(w.name)
        const cls = active ? 'small-w weight-active' : dimOthers ? 'small-w weight-dim' : 'small-w'
        const layerSuffix = s.layers > 1
          ? ` · 共 ${s.layers} 层叠层权重${active && activeLayer !== undefined ? `（当前计算 L${activeLayer}）` : ''}`
          : ''
        return <button key={w.name} type="button" className={cls} onClick={inspect} data-inspect={`${s.side}-${r.id}`}
          title={`${s.side}${r.id} · ${w.name} · ${weightMeaning(w)} · ${weightDimensions(w)}${layerSuffix}`}>
          <StackedWeightMatrix w={w} layers={s.layers} activeLayer={activeLayer} active={active} global mini/>
          <span className="w-name-row">
            {nameOf(w)}
            {s.layers > 1 && active && activeLayer !== undefined && (
              <em className={`w-layer-pill l${activeLayer}`}>L{activeLayer}</em>
            )}
          </span>
        </button>
      })}
    </div>)}
  </div>
}

function shapeName(stage: Stage) {
  return stage.model === 'mla' ? 'C 和 K_R' : 'K 和 V'
}

export function decodeDescription(stage: Stage, rank: Rank) {
  if (stage.side === 'P') return `D 复用 ${stage.plan.prefix} 行前缀 KVCache，从位置 ${stage.plan.prefix} 开始计算。Q 和权重留在 P 端。`
  if (!rank.projectNext) return '本次请求交给 pcp_rank 0 计算。本卡同步新增的 KV，保留完整历史副本。'
  const answer = `投影位置 ${stage.tokens} 的 Q 和${shapeName(stage)}。`
  if (stage.dcp === 1) return answer + '本卡读取本地历史，追加当前行。'
  const heads = L.decodeAttentionHeads(stage, rank.t)
  const local = rangeText(rank.q)
  const needQ = stage.dcp > stage.pcp ? `汇集 Q 头 ${rangeText(heads)}` : `各 dcp_rank 已有 Q 头 ${local}`
  return answer + needQ + `，按 LSE 合并后本卡得到 Q 头 ${local} 的结果。` +
    (rank.cacheNext ? '本卡追加新行。' : '新行存到该 dcp_group 的其他卡。')
}

export function groupDescription(stage: Stage, rank: Rank) {
  const group = L.dcpMembers(stage, rank)
  const members = ownerText(group, stage.side)
  if (stage.dcp === 1) return `dcp_group 只有 ${members}，本卡保留完整的 KVCache。`
  return `dcp_group 成员按 dcp_rank 排列为 ${members}。各卡分担同一份历史 KV 的不同位置。`
}


export function Weights({ stage, rank }: { stage: Stage; rank: Rank }) {
  const ref = useMatrixScale('weights')
  const { side, tokens, dcp, interleave, model } = stage
  const usage = { P: '本轮 Prefill 直接用 W_KVB 展开 K 和 V。', D: '本轮 Decode 使用 W_UK_T 和 W_UV，保留的 W_KVB 可供本地 Prefill 使用。', R: 'Prefill 直接用 W_KVB，Decode 使用 W_UK_T 和 W_UV。' }
  const text = side === 'D' ? `D 从 P 复用 ${stage.plan.prefix} 行前缀 KVCache。${stage.plan.mode === 'ignore' ? '' : 'D 首步处理最后一个 prompt token。'}` :
    rank.projected === 0 ? '输入很短，这个 pcp_rank 没有分到有效 token。权重仍驻留在本卡。' :
    `本卡处理位置 ${rank.ranges.map(rangeText).join(' 和 ')}，共 ${rank.projected} 行，投影 Q 头 ${rangeText(rank.q)} 及${stage.model === 'mla' ? '共享潜向量' : ' KV 头 ' + rangeText(rank.kv)}。`
  const locations = dcp === 1 ? '保留全部历史位置' :
    `每轮 ${dcp} 个 dcp_rank，每个 dcp_rank 连续最多 ${interleave} 行（interleave_size）。本卡为 dcp_rank ${rank.shard}`
  const kvLabel = stage.model === 'mla' ? '共享的 C 和 K_R' : 'KV 头 ' + rangeText(rank.kv)
  const rows = tokens ? `${locations}。${kvLabel} 在本卡保留 ${rank.cached} / ${tokens} 行。` : '首步前没有可复用的前缀。'

  return <section className="detail" id="weights" aria-label="所选 rank 的权重切分和计算范围">
    <div className="detail-heading">
      <h2 id="detail-title">{side}{rank.id} 的权重与分工</h2>
      <span id="coordinate">pcp_rank {rank.p} · tp_rank {rank.t} · dcp_group {rank.group} · dcp_rank {rank.shard}</span>
      <span id="convention">Y = XW，色块标出本卡持有的部分，下方数字为本卡形状</span>
    </div>
    <p id="members">{groupDescription(stage, rank)}</p>
    <div id="matrices" ref={ref} className={model === 'mla' ? 'mla-weights' : ''}>
      {rank.weights.map(w => <div key={w.name} className={used(stage,w) ? 'mat' : 'mat inactive'} data-weight={w.name}>
        <div className="mat-title">
          <b>{nameOf(w)}</b>
          {stage.layers > 1 && <em className="mat-layers-badge">×{stage.layers} 层</em>}
          {w.phase && <small>{w.phase === 'P' ? 'Prefill' : 'Decode'}{!used(stage,w) && ' 备用'}</small>}
        </div>
        <StackedWeightMatrix w={w} layers={stage.layers} global/>
        <span className="dims">本卡 {weightDimensions(w)}{stage.layers > 1 ? ` × ${stage.layers} 层` : ''}</span>
        {w.axis !== 'full' && <small>全局 {weightDimensions(w,true)}</small>}
        <small>{weightMeaning(w)}</small>
      </div>)}
    </div>
    {model === 'mla' && <p id="mla-kv"><b className="kv">W_KVA</b> 将 X 投影为 Ĉ 和 K̂<sub>R</sub>，分别经 RMSNorm 和 RoPE 得到 C 和 K<sub>R</sub>。<b className="kv">W_KVB</b> 把 C 展开为各 Q 头的 K<sub>N</sub> 和 V。<br/>
      加载时按头拆分 W_KVB 得到 <b className="kv">W_UK_T</b>（UKT，K 投影的转置）和 <b className="kv">W_UV</b>（UV，V 投影）。{usage[side]} 三者在本卡对应 Q 头 {rangeText(rank.q)}。</p>}
    <div id="description">
      <div><b className="q">Prefill 投影</b><p>{text}</p></div>
      <div><b className="cache">{side === 'D' ? '本步输入前的 KVCache' : '历史 KVCache'}</b><p>{rows}</p></div>
      <div><b>{side === 'D' && tokens === stage.plan.last ? 'Decode 首步' : '下一步 Decode'}</b><p>{decodeDescription(stage, rank)}</p></div>
    </div>
  </section>
}
