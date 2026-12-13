'use strict'

const L = Layout
const $ = id => document.getElementById(id)
const controls = $('controls').elements
const value = id => $(id).valueAsNumber
const bound = (n, low, high) => Math.min(high, Math.max(n, low))
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join('')
const fmt = n => n.toLocaleString('en-US')
const escapeText = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const rangeText = ([a, b]) => a + 1 === b ? String(a) : a + '–' + (b - 1)
const intervalText = ([a, b]) => `[${a}, ${b})`
const within = (i, [a, b]) => a <= i && i < b
const pageSize = 8
const keys = ['tp', 'pcp', 'dcp', 'qHeads', 'kvHeads', 'tokens', 'interleave', 'decodeTP', 'decodePCP', 'decodeDCP', 'decodeInterleave']
keys.push(...Object.keys(L.defaultDims))
for (const [key,max] of Object.entries(L.limits)) $(key).max = max
for (const key of ['tp','pcp','dcp']) $('decode'+key.toUpperCase()).max = L.limits[key]
const initial = {
  ...L.defaultDims,
  tp: 2, pcp: 2, dcp: 4, qHeads: 8, kvHeads: 1, tokens: 16, interleave: 2,
  model: 'mla', split: true, decodeTP: 2, decodePCP: 1, decodeDCP: 1, decodeInterleave: 2, token: 9, head: 5,
}
const examples = {
  full: {},
  pcp: { dcp: 2 },
  grid: { decodePCP: 2, decodeDCP: 4 },
  asymmetric: { decodeTP: 4, decodePCP: 2, decodeDCP: 2, decodeInterleave: 4 },
  long: { decodeInterleave: 4, tokens: 32, interleave: 4, token: 17 },
  gqa: { model: 'gqa', tp: 4, decodeTP: 4, dcp: 1, qHeads: 16, kvHeads: 2, head: 6, token: 5 },
  mha: { model: 'mha', dcp: 1, kvHeads: 8, split: false },
  mqa: { model: 'mqa', tp: 4, pcp: 1, dcp: 1, split: false },
}

let config, stages, token, head, focus
const pages = { P: 0, D: 0, R: 0 }

function readConfig() {
  const c = Object.fromEntries(keys.map(key => [key, value(key)]))
  c.model = controls.model.value
  c.split = controls.deployment.value === 'split'
  return c
}

function applyExample(example) {
  const preset = { ...initial, ...examples[example] }
  for (const key of keys) $(key).value = preset[key]
  controls.deployment.value = preset.split ? 'split' : 'same'
  controls.model.value = preset.model
  $('example').value = example
  token = preset.token
  head = preset.head
  focus = { side: preset.split ? 'P' : 'R', id: 0 }
  pages.P = pages.D = pages.R = 0
  refresh()
}

// 切换类型时给出一组可用的头数。手动改头数时按实际分组识别类型。
function selectAttention() {
  const c = readConfig()
  const resetDCP = c.model !== 'mla' && (c.dcp > 1 || (c.split && c.decodeDCP > 1))
  if (resetDCP) {
    $('dcp').value = 1
    if (c.split) $('decodeDCP').value = 1
  }
  $('kvHeads').value = c.model === 'mha' ? c.qHeads :
    c.model === 'gqa' ? L.gqaHeads(c) : 1
  return resetDCP
}

function refresh(resetDCP = false) {
  config = readConfig()
  const mla = config.model === 'mla'
  for (const id of ['qRank','kvRank','nope','rope']) $(id).parentElement.hidden = !mla
  $('headDim').parentElement.hidden = mla
  $('dim-source').hidden = !mla
  $('dim-summary').textContent = ''
  $('dConfig').hidden = !config.split
  $('pLabel').textContent = config.split ? 'Prefill' : '混部'
  const error = L.validate(config)
  $('visual').hidden = Boolean(error)
  $('explain').disabled = Boolean(error)
  $('error').hidden = !error
  $('error').textContent = error
  $('caution').hidden = true
  if (error) {
    $('summary').textContent = '调整参数后，分布图将自动更新。'
    return
  }
  const note = resetDCP ? '已将 DCP 设为 1，以匹配当前 vLLM-Ascend 的注意力实现。' : L.backendNotes(config)
  $('caution').hidden = !note
  $('caution').textContent = note
  stages = L.stages(config)
  const d = stages[0].dims
  $('dim-summary').textContent = `Hidden size ${d.hidden}　Q/K 每头 ${d.key}　V 每头 ${d.value}` +
    (mla ? `　Q 压缩维度 ${d.qRank}　KV 压缩维度 ${d.kvRank}` : '')
  const cards = stages.map(s => s.tp * s.pcp)
  const label = config.model === 'mla' ? 'MLA · 共享潜向量' :
    config.model === 'mha' ? 'MHA · 普通多头，每个 Q 头独享一组 K/V' : config.model.toUpperCase() + ' · 每 ' +
    config.qHeads / config.kvHeads + ' 个 Q 头共享一组 K/V'
  $('summary').innerHTML = (config.split
    ? `<b>P 端 ${cards[0]} 卡 + D 端 ${cards[1]} 卡</b>`
    : `<b>同一组 ${cards[0]} 卡</b>`) + '<br>' + label
  $('projection-name').textContent = config.model === 'mla' ? '压缩 KV 投影' : 'K / V 投影'
  $('mla-kv').hidden = config.model !== 'mla'
  token = bound(token, 0, config.tokens)
  head = bound(head, 0, config.qHeads - 1)
  $('token').max = config.tokens
  $('head').max = config.qHeads - 1
  if (!stages.some(stage => stage.side === focus.side)) focus = { side: stages[0].side, id: 0 }
  for (const s of stages) {
    if (focus.side === s.side) focus.id = Math.min(focus.id, s.tp * s.pcp - 1)
    pages[s.side] = Math.min(pages[s.side], Math.ceil(s.tp * s.pcp / pageSize) - 1)
  }
  renderHelp()
  draw()
}

function rankLinks(side, series) {
  const link = id => `<button data-focus="${side}-${id}" title="查看 ${side}${id} 的权重和分工">${side}${id}</button>`
  if (series.count <= 4) return seq(series.count, i => link(series.at(i)))
  return link(series.at(0)) + ' … ' + link(series.at(series.count - 1)) + '（共 ' + series.count + ' 卡）'
}

function renderTrace() {
  const decodeStep = token === config.tokens
  const from = decodeStep ? stages.at(-1) : stages[0]
  const origin = L.trace(from, token, head)
  const kind = config.model === 'mla' ? '压缩 KV' : `KV 头 ${origin.kvHead}`
  const part = (text, side, ranks, style) =>
    `<span class="path-part"><span>${text}</span><b class="${style}">${rankLinks(side, ranks)}</b></span>`
  const parts = [
    part(`Q 头 ${head} 投影`, from.side, origin.qRanks, 'q'),
    part(kind + ' 投影', from.side, origin.kvRanks, 'kv'),
    part(config.split && !decodeStep ? 'P KVCache' : 'KVCache', from.side, origin.cacheRanks, 'cache'),
  ]
  if (config.split && !decodeStep) {
    const dest = stages[1]
    parts.push(part('D KVCache', 'D', L.trace(dest, token, head).cacheRanks, 'cache'))
  }
  $('trail').innerHTML = parts.join('<span class="flow-sign">·</span>')
  $('back').disabled = token === 0
  $('forward').disabled = token === config.tokens
  if (document.activeElement !== $('token')) $('token').value = token
  if (document.activeElement !== $('head')) $('head').value = head
}

function tokenAxis(next) {
  const numbers = seq(config.tokens, i =>
    `<button class="tok-number${i === token ? ' focus' : ''}" data-pos="${i}" title="位置 ${i}">${i}</button>`)
  const final = next
    ? `<button data-pos="${config.tokens}" class="${token === config.tokens ? 'focus' : ''}" title="下一次 Decode 输入的位置 ${config.tokens}">下一步</button>`
    : '下一步'
  return `<div class="column-head"><span>Rank / 坐标</span><span>本阶段使用的权重</span>
    <div class="axis-row"><span>头 / 位置</span><div class="axis-tokens">${numbers}</div>
      <span class="col-count">行数</span><span class="next-heading">${final}</span></div></div>`
}

function usesWeight(stage, w) {
  return !w.phase || w.phase === stage.side || stage.side === 'R'
}

function matrixName(w) {
  if (w.name === 'W_UK_T') return 'W<sub>UK</sub><sup>T</sup>'
  return 'W<sub>' + w.name.slice(2) + '</sub>'
}

// 圆括号内的两项构成二维矩阵的一条轴。逐头 BMM 单独写出每个头的二维形状。
function weightDimensions(w, global = false) {
  const shape = global ? w.globalShape : w.shape
  const heads = global ? w.total : widthOf(w.range)
  const [rows, cols] = shape
  if (w.axis === 'column') return `${rows} × (${heads} × ${cols/heads})`
  if (w.axis === 'row') return `(${heads} × ${rows/heads}) × ${cols}`
  if (w.axis === 'head') return `${heads} 头，每头 ${shape[1]} × ${shape[2]}`
  return shape.join(' × ')
}

function weightMeaning(w) {
  if (w.name === 'W_KVA') return 'KV 压缩 · 整矩阵复制'
  if (w.name === 'W_KVB') return 'KV 展开 · 按 Q 头 ' + rangeText(w.range) + ' 列切'
  if (w.axis === 'head') return (w.name === 'W_UK_T' ? '变换 Q' : '还原 V 输出') + ' · Q 头 ' + rangeText(w.range)
  if (w.axis === 'full') return '整矩阵复制'
  const kv = ['W_K', 'W_V'].includes(w.name)
  return (w.axis === 'column' ? '列切' : '行切') + ' · ' + (kv ? 'KV 头 ' : 'Q 头 ') + rangeText(w.range)
}

// W_UK_T 和 W_UV 的第一维是独立的 Q 头。每个头拥有一张二维矩阵。
function headMatrices(w, global, mini = false) {
  const [count, rows, cols] = global ? w.globalShape : w.shape
  const first = global ? 0 : w.range[0]
  const perRow = Math.min(count, cols <= 4 ? 8 : Math.max(2, Math.floor(32/cols)))
  const tiles = seq(count, i => {
    const h = first+i
    const color = within(h, w.range) ? kvColor : '#dbe4ef'
    const label = `Q 头 ${h}，${rows} × ${cols}`
    return `<span class="head-tile" data-head="${h}">${mini ? '' : `<span>${h}</span>`}${grid(rows,cols,color,{mini,label})}</span>`
  })
  return `<span class="head-tiles" style="--per-row:${perRow}">${tiles}</span>`
}

// 缩略图、权重总览、Attention 共用同一套网格。一个坐标单位表示一个元素。
function matrix(w, mini) {
  const {axis, total, range:[a,b]} = w
  if (axis === 'head') return headMatrices(w, true, mini)
  const [rows, cols] = w.globalShape
  const vertical = axis === 'column'
  const x = vertical ? a*cols/total : 0
  const y = vertical ? 0 : a*rows/total
  const width = vertical ? (b-a)*cols/total : cols
  const height = vertical ? rows : (b-a)*rows/total
  const color = w.name === 'W_O' ? outColor : w.name.startsWith('W_Q') ? qColor : kvColor
  const rects = `<rect width="${cols}" height="${rows}" fill="#e6ecf3"/>
    <rect x="${x}" y="${y}" width="${width}" height="${height}" fill="${color}"/>`
  return grid(rows,cols,color,{rects, shape:w.globalShape, label:weightDimensions(w,true), mini,
    headCols:vertical ? total : 1, headRows:vertical ? 1 : total})
}

function tracks(stage, rank) {
  const mla = config.model === 'mla'
  const qLabel = 'Q 头 ' + rangeText(rank.q)
  const kvLabel = mla ? '压缩 KV' : 'KV 头 ' + rangeText(rank.kv)
  const cacheLabel = mla ? 'KVCache · C, K_R' : 'KVCache · 头 ' + rangeText(rank.kv)
  const kvHead = L.kvHeadForQuery(head, config.qHeads, config.kvHeads)
  const cells = (style, label, isCache) => {
    const size = isCache ? rank.cached : rank.projected
    const matchedHead = style === 'q' ? within(head, rank.q) : within(kvHead, rank.kv)
    const atNext = isCache ? rank.cacheNext : rank.projectNext
    const empty = !isCache && stage.side === 'D'
    const msg = style === 'q' ? '不接收历史 Q' : '历史 KV 来自 P 端'
    const bins = empty ? `<span class="empty-caption">${msg}</span>` :
      seq(stage.tokens, i => {
        const on = L.countInRange(stage, rank, i, i+1, isCache)
        const active = on && matchedHead && token === i
        const title = `${stage.side}${rank.id} · ${label} · 位置 ${i} · ${on ? '有' : '无'}`
        return `<button tabindex="-1" data-pos="${i}" class="tok${on ? ' on' : ''}${active ? ' focus' : ''}" title="${title}" aria-label="${title}"></button>`
      })
    const future = stage.side === 'P' ? '' :
      `<button data-pos="${stage.tokens}" tabindex="-1" class="${atNext ? 'on' : ''}${atNext && matchedHead && token === stage.tokens ? ' focus' : ''}" title="位置 ${stage.tokens} · ${label} · ${atNext ? '有' : '无'}" aria-label="下一步 ${label}"></button>`
    return `<div class="data-row ${style}"><span class="row-label" title="${label}">${label.replace("K_R", "K<sub>R</sub>")}</span>
      <div class="blocks">${bins}</div><span class="count" title="全序列 ${size} 行">${empty ? '—' : size}</span>
      <span class="next-cell">${future}</span></div>`
  }
  return cells('q', qLabel, false) + cells('kv', kvLabel, false) + cells('cache', cacheLabel, true)
}

function rankRow(stage, id) {
  const r = L.rankLayout(stage, id)
  const key = stage.side + '-' + id
  const code = stage.side + id
  const used = r.weights.filter(w => usesWeight(stage, w))
  // 按计算顺序分行。MLA Decode 把两个逐头投影和输出投影放在第二行。
  const split = used.findIndex(w => w.axis === 'head')
  const lines = split < 0 ? [used] : [used.slice(0,split), used.slice(split)]
  const weights = lines.map(line => `<div class="weight-line">${line.map(w =>
    `<button class="small-w" data-inspect="${key}" title="${code} · ${w.name} · ${weightMeaning(w)} · ${weightDimensions(w)}">${matrix(w, true)}<span>${matrixName(w)}</span></button>`
  ).join('')}</div>`).join('')
  return `<div class="worker" id="rank-${key}">
    <div><button class="rank-button" data-inspect="${key}" aria-label="查看 ${code} 的权重和分工">
      <b>${code}</b><small>PCP ${r.p} · TP ${r.t}</small><small>DCP 通信组 ${r.group} · 分片 ${r.shard}</small>
    </button></div>
    <div class="weight-group">${weights}</div>
    <div class="tracks">${tracks(stage, r)}</div>
  </div>`
}

function stageChart(s) {
  const n = s.tp * s.pcp
  const label = { P: 'Prefill', D: 'Decode', R: 'Prefill 与 Decode 混部' }[s.side]
  const page = pages[s.side]
  const lo = page * pageSize
  const hi = Math.min(n, lo + pageSize)
  const pagebar = n <= pageSize ? '' :
    `<div class="pagebar">${lo}–${hi-1} / ${n} 卡
      <button data-page="${s.side}" data-step="-1" aria-label="上一页 rank" ${lo === 0 ? 'disabled' : ''}>‹</button>
      <label>页 <input type="number" data-page-index="${s.side}" value="${page + 1}" min="1" max="${Math.ceil(n/pageSize)}"></label>
      <button data-page="${s.side}" data-step="1" aria-label="下一页 rank" ${hi === n ? 'disabled' : ''}>›</button>
    </div>`
  return `<div class="stage-top"><div><span class="stage-badge ${s.side}">${s.side}</span><strong>${label}</strong>
    <span>TP ${s.tp} · PCP ${s.pcp} · DCP ${s.dcp} · interleave size ${s.interleave}</span>
    <span>${n / s.dcp} 个 DCP 通信组 · 每行 ${s.model === 'mla' ? '压缩 KV' : '每个 KV 头'} 存 ${L.copiesPerKV(s)} 份</span></div>${pagebar}</div>
    ${tokenAxis(s.side !== 'P')}${seq(hi - lo, i => rankRow(s, lo + i))}`
}

function ownerText(series, side) {
  if (!series.count) return '无'
  const name = i => side + series.at(i)
  return Array.from({ length: series.count }, (_, i) => name(i)).join('、')
}

function shapeName(stage) {
  return stage.model === 'mla' ? 'C 和 K_R' : 'K 和 V'
}

function decodeDescription(stage, rank) {
  if (stage.side === 'P') return 'P 端到此停止。历史 KVCache 交给 D 端，Q 和模型权重留在本端。'
  if (!rank.projectNext) return '本次请求交给 PCP 0 计算。本卡同步新增的 KV，保留完整历史副本。'
  const answer = `投影位置 ${stage.tokens} 的 Q 和${shapeName(stage)}。`
  if (stage.dcp === 1) return answer + '本卡读取本地历史，追加当前行。'
  const heads = L.decodeAttentionHeads(stage, rank.t)
  const local = rangeText(rank.q)
  const needQ = stage.dcp > stage.pcp ? `汇集 Q 头 ${rangeText(heads)}` : `各分片已有 Q 头 ${local}`
  return answer + needQ + `，按 LSE 合并后本卡得到 Q 头 ${local} 的结果。` +
    (rank.cacheNext ? '本卡追加新行。' : '新行存到该 DCP 通信组的其他卡。')
}

function groupDescription(stage, rank) {
  const group = L.dcpMembers(stage, rank)
  const members = ownerText(group, stage.side)
  if (stage.dcp === 1) return `DCP 通信组只有 ${members}，本卡保留完整的 KVCache。`
  return `DCP 通信组成员按分片编号排列为 ${members}。各卡分担同一份历史 KV 的不同位置。`
}

function renderDetail() {
  const stage = stages.find(s => s.side === focus.side)
  const rank = L.rankLayout(stage, focus.id)
  const { side, tokens, dcp, interleave } = stage
  $('detail-title').textContent = side + rank.id + ' 的权重与分工'
  $('coordinate').textContent = `PCP ${rank.p} · TP ${rank.t} · DCP 通信组 ${rank.group} · 组内分片 ${rank.shard}`
  $('members').textContent = groupDescription(stage, rank)
  $('matrices').classList.toggle('mla-weights', stage.model === 'mla')
  $('matrices').innerHTML = rank.weights.map(w =>
    `<div class="mat${usesWeight(stage, w) ? '' : ' inactive'}" data-weight="${w.name}">
      <div class="mat-title"><b>${matrixName(w)}</b>${w.phase ? `<small>${w.phase === 'P' ? 'Prefill' : 'Decode'}${usesWeight(stage, w) ? '' : ' 备用'}</small>` : ''}</div>
      ${matrix(w, false)}
      <span class="dims">本卡 ${weightDimensions(w)}</span>
      ${w.axis === 'full' ? '' : `<small>全局 ${weightDimensions(w,true)}</small>`}
      <small>${weightMeaning(w)}</small>
    </div>`
  ).join('')
  if (stage.model === 'mla') {
    const usage = { P: '本轮 Prefill 直接用 W_KVB 展开 K 和 V。', D: '本轮 Decode 使用 W_UK_T 和 W_UV，保留的 W_KVB 可供本地 Prefill 使用。', R: 'Prefill 直接用 W_KVB，Decode 使用 W_UK_T 和 W_UV。' }
    $('mla-kv').innerHTML = `<b class="kv">W_KVA</b> 将 X 投影为 Ĉ 和 K̂<sub>R</sub>，分别经 RMSNorm 和 RoPE 得到 C 和 K<sub>R</sub>。<b class="kv">W_KVB</b> 把 C 展开为各 Q 头的 K<sub>N</sub> 和 V。<br>
      加载时按头拆分 W_KVB 得到 <b class="kv">W_UK_T</b>（UKT，K 投影的转置）和 <b class="kv">W_UV</b>（UV，V 投影）。${usage[side]} 三者在本卡对应 Q 头 ${rangeText(rank.q)}。`
  }
  const text = side === 'D' ? '本端不计算 prompt。接收 P 端的历史 KV，按 D 端布局存储。' :
    rank.projected === 0 ? '输入很短，这个 PCP 坐标没有分到有效 token。权重仍驻留在本卡。' :
    `本卡处理位置 ${rank.ranges.map(rangeText).join(' 和 ')}，共 ${rank.projected} 行，投影 Q 头 ${rangeText(rank.q)} 及${stage.model === 'mla' ? '共享潜向量' : ' KV 头 ' + rangeText(rank.kv)}。`
  const locations = dcp === 1 ? '保留全部历史位置' :
    `每轮 ${dcp} 片，每片最多 ${interleave} 行。本卡留第 ${rank.shard} 片`
  const kvLabel = stage.model === 'mla' ? '共享的 C 和 K<sub>R</sub>' : 'KV 头 ' + rangeText(rank.kv)
  const rows = `${locations}。${kvLabel} 在本卡保留 ${rank.cached} / ${tokens} 行。`
  $('description').innerHTML =
    `<div><b class="q">Prefill 投影</b><p>${text}</p></div>
     <div><b class="cache">历史 KVCache</b><p>${rows}</p></div>
     <div><b>下一步 Decode</b><p>${decodeDescription(stage, rank)}</p></div>`
  document.querySelectorAll('.worker').forEach(node => {
    const active = node.id === 'rank-' + side + '-' + focus.id
    node.classList.toggle('selected', active)
    node.querySelector('.rank-button').setAttribute('aria-pressed', String(active))
  })
  renderAttention(stage, rank)
}

function planExplanation(stage) {
  const { pcp, dcp, tokens } = stage
  const plan = L.prefillPlan(tokens, pcp, dcp)
  if (plan.kind === 'all') return 'PCP = 1，本轮由同一行 TP 组处理所有位置。'
  if (plan.kind === 'replicate') return '短请求触发复制。N < 3 × PCP 且 N ≠ 2 × PCP，每个 PCP 坐标都计算整个请求。'
  if (plan.kind === 'balance') return '等宽切分会留下空尾块。本轮保留等宽头块，剩余行均分为尾块，再倒序配对。'
  return `按 ${2 * pcp} 个块做首尾配对。第 p 行选块 p 和 ${2 * pcp - 1} − p，去掉超出实际长度的部分。`
}

function renderHelp() {
  const note = config.model === 'mla'
    ? 'MLA 采用带 Q 低秩投影的 DeepSeek 式结构。各 Q 头共享压缩向量，因此每个 TP rank 都保留完整的 A 投影权重。B 投影的输出按头划分，每个 TP rank 只保留本地 Q 头对应的列。'
    : 'MHA 的每个 Q 头独享一组 K/V，GQA 的每组 Q 头共享一组 K/V，MQA 的所有 Q 头共享一组 K/V。K 和 V 的头分组、位置和权重切分相同，故共用一行色带。'
  $('assumptions').innerHTML = `
    <p>单个自回归请求、一个注意力层，DP = PP = 1。一次 Prefill 处理从 0 开始的整个 prompt。下一步以位置 ${config.tokens} 为输入。行数只统计 prompt 中的有效 token，忽略填充、前缀命中和尾部重算。</p>
    <p>${planExplanation(stages[0])} 计算某个 token 和保存其 KVCache 的卡可能不同。PCP 通信组同步写入 KVCache 所需的数据。</p>
    <p>${note} 矩阵按 Y = XW 记号画，W_O 按输入的 Q 头切行。相同 TP 坐标的 PCP 副本持有相同注意力投影权重。图中不含可选的 Q 权重复制与 PCP 输出投影切分，也不含词嵌入、MLP 和 LM Head。</p>
    <p>投影行表示本地逻辑计算，KVCache 行表示持久保留的历史。临时 AllGather、分块读取和归约缓冲区未计入。interleave size 的单位是 token。使用真实块表时需满足对应后端的块对齐要求。</p>
    <p>分离时 P 与 D 使用独立的 rank 编号、模型权重和 KV 存储，按各自布局展示相同的历史。混部沿用同一套卡和 KVCache。展示常规设备 KV 布局，不含 HiSparse 共享 Host 池、Indexer 和外部卸载。两端独立配置 TP、PCP、DCP 和 interleave size。图展示对应的逻辑布局，未校验特定连接器的传输、重排或块对齐限制。</p>
    <p>默认使用稠密因果注意力、单 token Decode 和常规 TP 行并行输出投影。通信按逻辑数据流展示，忽略填充和算子融合。启用序列并行或专用输出投影优化时，实际通信可能不同。</p>
    <p>规则依据为本地 vLLM 9d86a6a392 的 <code>parallel_state.py</code>、<code>QKVParallelLinear</code>、<code>deepseek_v2.py</code> 及 vLLM-Ascend 2b915ffc9 的 <code>worker/v2/pcp_manager.py</code>、<code>compute_slot_mappings.py</code>、<code>attention/mla_v1.py</code>、<code>attention/context_parallel/{mla_cp, common_cp}.py</code> 和 <code>ops/triton/dcp/dcp_a2a.py</code>。图采用 DCP 通信组内 KV 头一致的等宽布局，后端支持范围还取决于模型和设备。</p>`
}

// 公式与程序共享同一批纯函数。页面直接读取函数文本，避免维护两套代码示例。
function formulaSource(...functions) {
  const source = functions.map(fn => fn.toString().replaceAll('\n  ', '\n')).join('\n\n')
  return `<details><summary>${functions.map(f => f.name + '()').join(' · ')}</summary><pre><code>${escapeText(source)}</code></pre></details>`
}

// 公式用 LaTeX 描述，代入的数值与逐卡分布图共用 layout.js。
const tex = String.raw
function mathML(expression) {
  return katex.renderToString(expression, { output: 'mathml', displayMode: true })
}

function formula(label, expression) {
  return `<div class="formula">${label}${mathML(expression)}</div>`
}

function cacheEquations(stage, trace) {
  const { dcp, interleave, side, model } = stage
  if (!trace.cacheRanks.count) return '<p>P 端不计算下一步。选择 D 端的卡可查看新增行。</p>'

  const { stripe, shard, local } = trace.position
  const kv = model === 'mla' ? '共享潜向量' : 'KV 头 ' + trace.kvHead
  return `
    <p>位置 x = ${token}，interleave size = ${interleave} 行，在 DCP = ${dcp} 个分片间轮转。段号和行号从 0 开始。</p>
    ${formula('交错段号', tex`g = \left\lfloor\frac{x}{\text{interleave size}}\right\rfloor = \left\lfloor\frac{${token}}{${interleave}}\right\rfloor = ${stripe}`)}
    ${formula('DCP 通信组内的目标分片编号', tex`r = g \bmod \mathrm{DCP} = ${stripe} \bmod ${dcp} = ${shard}`)}
    ${formula('片内逻辑行号', tex`\begin{aligned}
      \ell &= \left\lfloor\frac{g}{\mathrm{DCP}}\right\rfloor \times \text{interleave size} + (x \bmod \text{interleave size}) \\
           &= \left\lfloor\frac{${stripe}}{${dcp}}\right\rfloor \times ${interleave} + (${token} \bmod ${interleave}) = ${local}
    \end{aligned}`)}
    <p>位置 ${token} 的 ${kv} 保存在 <b>${ownerText(trace.cacheRanks, side)}</b>，片内逻辑行号为 <b>${local}</b>。定位物理地址还需查块表。</p>`
}

function explain() {
  const stage = stages.find(s => s.side === focus.side)
  const rank = L.rankLayout(stage, focus.id)
  const { tp, pcp, dcp, side, qHeads, kvHeads, tokens } = stage
  const trace = L.trace(stage, token, head)
  const h = rank.q[1] - rank.q[0]
  const qOwners = L.headOwners(head, qHeads, tp)
  const rep = L.kvCopiesInTP(stage)
  const source = stages[0]
  const plan = L.prefillPlan(tokens, source.pcp, source.dcp)
  const rankLabel = side + rank.id
  const pcpResult = token === tokens ? '当前选中下一步，PCP 规则见下方 Decode。' :
    '位置 ' + token + ' 的 Prefill 计算归 PCP ' + rangeText(L.prefillOwners(tokens, source.pcp, source.dcp, token)) + '。'
  const weightNote = stage.model === 'mla'
    ? '共享潜向量的 A 投影在所有卡上都有。每个 TP rank 按自己的 Q 头保留 B 投影及对应输出投影。'
    : tp > kvHeads
      ? `每个 KV 头的权重复制给 ${rep} 个相邻 TP rank。`
      : `每卡有 ${rank.kv[1] - rank.kv[0]} 组 K/V 投影头。当前卡持有 KV 头 ${rangeText(rank.kv)}。`
  const dcpRule = dcp === 1 ? '每张卡独占一个 DCP 通信组，分片编号都是 0。' :
    pcp === 1 ? 'DCP 通信组由连续的 TP rank 组成，分片编号是 t mod DCP。' :
      dcp === pcp ? '同一 TP 坐标的卡组成 DCP 通信组，分片编号等于 PCP 坐标 p。' :
        '本端所有卡组成一个 DCP 通信组，分片编号按 rank 从小到大排列。'
  const ownerSide = token === tokens ? stages.at(-1) : stages[0]
  const projected = stage === ownerSide ? trace : L.trace(ownerSide, token, head)
  const subtitle = `当前选中 ${rankLabel}，追踪位置 ${token} 的 Q 头 ${head}。展开函数名可查看 layout.js 中实际执行的函数。`
  $('proof').innerHTML = `
    <p>${subtitle}</p>
    <h3>1　物理卡与 DCP 通信组</h3>
    ${formula('本端卡数', tex`\mathrm{TP} \times \mathrm{PCP} = ${tp} \times ${pcp} = ${tp * pcp}`)}
    ${formula('本卡的 PCP 坐标为 p，TP 坐标为 t', tex`\mathrm{rank} = p \times \mathrm{TP} + t = ${rank.p} \times ${tp} + ${rank.t} = ${rank.id}`)}
    <p>${dcpRule} ${rankLabel} 在 DCP 通信组 ${rank.group}，分片编号为 ${rank.shard}。${groupDescription(stage, rank)}</p>
    ${formulaSource(L.rankId, L.dcpCoordinate, L.dcpMembers, L.attentionGroups)}
    <h3>2　TP 选头和权重</h3>
    ${formula('每卡的 Q 头数', tex`h = \frac{H_Q}{\mathrm{TP}} = \frac{${qHeads}}{${tp}} = ${h}`)}
    ${formula('本卡的 Q 头区间，含左端点，不含右端点', tex`[t h, (t+1)h) = [${rank.t} \times ${h}, ${rank.t + 1} \times ${h}) = ${intervalText(rank.q)}`)}
    <p>Q 头 ${head} 属于 TP 坐标 ${qOwners[0]}。${weightNote}</p>
    ${stage.model === 'mla' ? '' : formula('所选 Q 头对应 KV 头', tex`k = \left\lfloor\frac{q}{H_Q/H_{KV}}\right\rfloor =
      \left\lfloor\frac{${head}}{${qHeads}/${kvHeads}}\right\rfloor = ${trace.kvHead}`)}
    ${stage.model !== 'mla' && rep > 1 ? formula('本卡持有的 KV 头，每个头在 TP 组内有 R 份',
      tex`\left\lfloor\frac{t}{R}\right\rfloor = \left\lfloor\frac{${rank.t}}{${rep}}\right\rfloor = ${rank.kv[0]}`) : ''}
    <p>用 Y = XW 表示投影时，输出头按列切，W<sub>O</sub> 的输入头按行切。本卡矩阵的维度由 weightShapes() 计算。</p>
    ${formulaSource(L.headRange, L.kvHeadForQuery, L.dimensions, L.weightShapes, L.projectionWeights)}
    <h3>3　Prefill 把 token 分给 PCP</h3>
    <p>本轮 Prefill 有 N = ${tokens} 个 token。${planExplanation(source)}</p>
    ${source.pcp > 1 ? formula('Prefill 端的候选块宽', tex`w = \left\lceil\frac{N}{2 \times \mathrm{PCP}}\right\rceil
      = \left\lceil\frac{${tokens}}{2 \times ${source.pcp}}\right\rceil = ${plan.width}`) : ''}
    <p>${pcpResult} ${rankLabel} 的 Prefill 区间为 ${rank.ranges.map(intervalText).join(' ∪ ') || '∅'}。</p>
    <p>追踪位置的 Q 由 ${ownerText(projected.qRanks, ownerSide.side)} 计算，KV 由 ${ownerText(projected.kvRanks, ownerSide.side)} 投影。</p>
    ${formulaSource(L.prefillPlan, L.prefillRanges)}
    <h3>4　DCP 如何定位一行 KV</h3>
    ${cacheEquations(stage, trace)}
    ${formula('本端每个位置、每个 KV 头的副本数' + (stage.model === 'mla' ? '，MLA 按一个共享头计算' : ''),
      tex`\max\left(1,\frac{\mathrm{TP}}{H_{KV}}\right) \times \frac{\mathrm{PCP}}{\mathrm{DCP}}
        = ${rep} \times \frac{${pcp}}{${dcp}} = ${L.copiesPerKV(stage)}`)}
    <p>${rankLabel} 保存 ${rank.cached} 行历史 KV，未计下一步。</p>
    ${formulaSource(L.cachePosition, L.cacheRows, L.kvCopiesInTP, L.copiesPerKV)}
    <h3>5　下一步 Decode</h3>
    <p>${decodeDescription(stage, rank)}${stage.side !== 'P' && stage.pcp > 1 && stage.dcp === 1 ? '批内请求通常轮转分给不同 PCP 行，此处只画第一个请求。' : ''}</p>
    ${formulaSource(L.projectsNext, L.decodeAttentionHeads, L.shardRanges, L.trace)}
    <p>可直接打开 <a href="layout.js" target="_blank" rel="noopener">layout.js</a> 查看所有公式和注释。</p>`
  $('math').showModal()
  $('math').scrollTop = 0
}

// SVG 中一个单位就是一个方格。尺寸仅由容器的 --cell 和行列数决定。
// 轴标签放在矩阵外，既不占矩阵面积，也不改变格子的纵横比。
function mesh(rows, cols, headRows, headCols) {
  function axis(n, groups, vertical) {
    let fine = '', bold = ''
    for (let i=1; i<n; i++) {
      const line = vertical ? `M${i} 0v${rows}` : `M0 ${i}h${cols}`
      if (i % (n / groups) === 0) bold += line
      else fine += line
    }
    return `<path d="${fine}" stroke="white" stroke-width=".075" opacity=".78"/>
      <path d="${bold}" stroke="white" stroke-width=".18"/>`
  }
  return axis(cols,headCols,true) + axis(rows,headRows,false)
}

function grid(rows, cols, color, options = {}) {
  const {bands, across, rowIds, colIds, headCols = 1, headRows = 1, shape = [rows,cols]} = options
  if (!rows || !cols) return '<span class="empty-matrix">∅</span>'
  const labels = (rowIds || []).map((id,i) =>
    `<text x="-.25" y="${i+.5}" text-anchor="end">${id}</text>`).join('') +
    (colIds || []).map((id,i) =>
      `<text x="${(i+.5)*cols/headCols}" y="-.62" text-anchor="middle">${id}</text>`).join('')
  let start = 0
  const rects = bands ? bands.map(b => {
    const span = b.size * (across ? cols / headCols : 1)
    const offset = start
    start += span
    return across
      ? `<rect x="${offset}" width="${span}" height="${rows}" fill="${b.color}"/>`
      : `<rect y="${offset}" width="${cols}" height="${span}" fill="${b.color}"/>`
  }).join('') : options.rects || `<rect width="${cols}" height="${rows}" fill="${color}"/>`
  const label = options.label || shape.join(' × ')
  const style = `--cols:${cols};--rows:${rows}`
  return `<svg viewBox="0 0 ${cols} ${rows}" class="matrix-grid${rowIds ? ' row-ids' : ''}${colIds ? ' col-ids' : ''}"
    style="${style}" data-rows="${rows}" data-cols="${cols}" data-shape="${shape.join(',')}" aria-label="${label}"
    ${options.mini ? 'aria-hidden="true"' : 'role="button" tabindex="0"'}>
    <title>${label}</title>${labels}${rects}${mesh(rows,cols,headRows,headCols)}</svg>`
}

function tensor(name, color, caption, rows, cols, options = {}) {
  const shape = options.shape || [rows, cols]
  const dims = options.label || shape.join(' × ')
  return `<span class="tensor"><b>${name}</b>${grid(rows, cols, color, options)}
    <span class="dims">${dims}</span><span>${caption}</span></span>`
}

// 多头激活按 [token, head, dim] 记形状，绘图时把每个头的 dim 列并排展开。
function byHead(name, color, caption, rows, heads, dim, options = {}) {
  const label = `${rows} × (${heads} × ${dim})`
  return tensor(name, color, caption, rows, heads * dim, {headCols:heads, shape:[rows, heads, dim], label, ...options})
}

function weightTile(r, name, label = '') {
  const w = r.weights.find(w => w.name === name)
  if (w.axis === 'head') {
    return `<span class="tensor"><b>${matrixName(w)}</b>${headMatrices(w, false)}
      <span class="dims">${weightDimensions(w)}</span><span>${label}</span></span>`
  }
  const [rows, cols] = w.shape
  const groups = widthOf(w.range)
  const color = name === 'W_O' ? outColor : name.startsWith('W_Q') ? qColor : kvColor
  return tensor(matrixName(w), color, label, rows, cols, {
    shape:w.shape, label:weightDimensions(w),
    headCols:w.axis === 'column' ? groups : 1, headRows:w.axis === 'row' ? groups : 1,
  })
}

function op(sign, label = '') {
  return `<span class="op">${label ? `<span>${label}</span>` : ''}${sign}</span>`
}

// 参与卡多时分行摆放，每一张卡的输入都单独画。
function packPeers(terms, joiner = '') {
  if (terms.length <= 4) return terms.join(joiner)
  const cells = terms.map((term,i) => `<div>${i ? joiner : ''}${term}</div>`)
  return `<div class="peers">${cells.join('')}</div>`
}

function peers(s, group, color) {
  return Array.from({length:group.count}, (_,i) => {
    const id = group.at(i)
    const shade = 100 - (i % 4) * (group.count <= 2 ? 42 : 19)
    return {id, index:i, name:s.side+id, color:`color-mix(in srgb, ${color} ${shade}%, white)`}
  })
}

// 拼接头时增加列组，拼接 token 或分片时增加行。每个头包含 dim 个元素。
function gatherDiagram(s, group, data, axis, color, describe, result, {heads, dim}) {
  const across = axis === 'Q 头'
  const bands = peers(s, group, color).map(peer => ({...peer, ...describe(peer)}))
  const total = bands.reduce((n, band) => n + band.size, 0)
  const block = (name, n, fill, caption, pieces) => {
    const rows = across ? 1 : n
    const groups = across ? n : heads
    const options = {bands:pieces, across}
    return groups ? byHead(name, fill, caption, rows, groups, dim, options)
      : tensor(name, fill, caption, rows, dim, options)
  }
  const inputs = packPeers(bands.map(b => block(b.name, b.size, b.color, b.label)))
  const output = block(`各卡的 ${data}`, total, color, result, bands)
  if (across) return `<div class="head-gather"><div>${inputs}</div>${op('↓　按 Q 头拼接')}${output}</div>`
  return inputs + op('⟶', `按 ${axis} 拼接`) + output
}

function commStep(action, participants, picture, detail, expression = '') {
  const formulas = [expression].flat().filter(Boolean).map(mathML).join('')
  return `<div class="comm-step"><div><b>${action}</b><small>${participants}</small></div>
    <div class="matrix-flow">${picture}</div><div class="comm-explain">${detail}${formulas}</div></div>`
}

function positions(stage, shard, end) {
  const ranges = L.shardRanges(stage, shard, end)
  const segment = i => rangeText(ranges.at(i))
  if (!ranges.count) return '无有效行'
  return Array.from({ length: ranges.count }, (_, i) => segment(i)).join('、')
}

const qColor = 'var(--q)'
const kvColor = 'var(--kv)'
const cacheColor = 'var(--cache)'
const outColor = '#48617c'
const qHeadsLabel = range => 'Q 头 ' + rangeText(range)
const sub = (symbol, index) => symbol + '<sub>' + index + '</sub>'


const widthOf = ([a,b]) => b-a
const indices = ([a,b]) => Array.from({length:b-a}, (_,i) => i+a)
const localTokens = (s,r,decode) => decode ? [[s.tokens, s.tokens+1]] : r.ranges
const tokenLabel = ranges => ranges.map(rangeText).join(', ')

// 只展开能清楚读出的坐标，长序列始终保留区间和总行数。
function activation(name, color, ranges, dim, heads, caption = '') {
  const rows = ranges.reduce((n, range) => n+widthOf(range), 0)
  const rowIds = rows <= 10 ? ranges.flatMap(indices) : null
  const colIds = heads && widthOf(heads) <= 8 ? indices(heads) : null
  const options = {rowIds, colIds}
  const label = sub(name, tokenLabel(ranges))
  return heads ? byHead(label, color, caption, rows, widthOf(heads), dim, options)
    : tensor(label, color, caption, rows, dim, options)
}

// O 仍按 Q 头分布。乘本地 W_O 行块后，才产生能逐元素相加的同形 Y_t。
function outputStep(s, r, row, decode) {
  const ranges = localTokens(s, r, decode)
  const n = decode ? 1 : r.projected
  const heads = qHeadsLabel(r.q)
  const partial = s.tp === 1 ? 'Y' : sub('Y', r.t)
  const picture = activation('O', qColor, ranges, s.dims.value, r.q, heads) + op('×') + weightTile(r, 'W_O', '对应行') +
    op('=') + tensor(partial, outColor, '', n, s.dims.hidden)
  const projection = commStep('本地 · 输出投影', s.side + r.id, picture,
    `<b>${heads}</b> 的输出 O 拼成 ${widthOf(r.q)} × ${s.dims.value} = ${widthOf(r.q)*s.dims.value} 列，对应 W<sub>O</sub> 的 ${widthOf(r.q)*s.dims.value} 行。` +
    (s.tp === 1 ? '本卡拥有全部 Q 头，直接得到 Y。' : '得到与最终输出同形的局部结果。'),
    tex`${s.tp === 1 ? 'Y' : `Y_{${r.t}}`}=\operatorname{Concat}_{h\in H_{${r.t}}}(O_h)\,W_{O,${r.t}}`)
  if (s.tp === 1) return projection
  const terms = peers(s, row, outColor).map(({id, name, color}) =>
    tensor(name, color, sub('Y', id % s.tp), n, s.dims.hidden))
  return projection + commStep('TP · AllReduce', ownerText(row, s.side),
    packPeers(terms, op('+')) + op('=') + tensor('组内各卡', 'var(--navy)', '相同的 Y', n, s.dims.hidden),
    `TP 通信组对齐 token ${tokenLabel(ranges)}，把各卡的 Y<sub>t</sub> 逐元素相加。每张卡都得到 ${n} × ${s.dims.hidden} 的 Y。`,
    tex`Y = \sum_{t=0}^{${s.tp-1}} Y_t`)
}

function cacheInputStep(s, r, column, decode) {
  const mla = s.model === 'mla'
  const payload = mla ? 'KV-A 投影' : 'K、V'
  const input = mla ? 'KV-A 投影结果与 RoPE 的 cos、sin' : `KV 头 ${rangeText(r.kv)} 的 K 和 V`
  const replicated = L.prefillPlan(s.tokens, s.pcp, s.dcp).kind === 'replicate'
  const total = decode ? 1 : s.tokens * (replicated ? s.pcp : 1)
  const diagram = gatherDiagram(s, column, payload, 'token 行', kvColor, ({index}) => {
    if (decode) return {size: Number(index === 0), label: index === 0 ? `位置 ${s.tokens}` : '空'}
    const rows = L.prefillRanges(s.tokens, s.pcp, s.dcp, index)
    const size = rows.reduce((n,range) => n + widthOf(range), 0)
    return {size, label: tokenLabel(rows) || '空'}
  }, decode ? '新增 1 行' : `${total} 行`, mla ? {dim:s.dims.kvRank+s.dims.rope} : {heads:widthOf(r.kv), dim:s.dims.key+s.dims.value})
  const duplicate = total > s.tokens ? `短请求在各 PCP 坐标复制。${total} 行中只取 PCP 坐标 0 的 ${s.tokens} 行写入。` : ''
  const keep = r.cached ? `保留位置 <b>${positions(s, r.shard, s.tokens)}</b>` : '没有有效行'
  const action = decode ? `${s.side}${column.at(0)} 为这个请求提供位置 ${s.tokens} 的${input}。其余卡同步写入 KVCache。` +
    (r.projectNext ? '' : '本卡随后跳过此请求的计算。') :
    `沿 token 维汇集${input}，Q 留在本卡。${duplicate}按槽位写入后，${s.side}${r.id} 的 KVCache ${keep}。`
  return commStep('PCP · AllGather', ownerText(column, s.side), diagram, action)
}

function projectionStep(s, r, decode) {
  const d = s.dims
  const ranges = localTokens(s,r,decode)
  const rows = decode ? 1 : r.projected
  const x = activation('X', outColor, ranges, d.hidden)
  const q = activation('Q', qColor, ranges, d.key, r.q, qHeadsLabel(r.q))
  const w = name => weightTile(r, name)
  const n = widthOf(r.q)
  const line = (weights, output) => `<div class="projection">${x}${op('×')}${weights}${op('→')}${output}</div>`
  let detail = `<b>token ${tokenLabel(ranges)}</b> 每行都计算 <b>${qHeadsLabel(r.q)}</b>。共 ${rows} × ${n} = ${rows*n} 个 Q 向量，每个向量 ${d.key} 维。`
  let picture, expr
  if (s.model === 'mla') {
    const weights = w('W_QA') + op('→', 'RMSNorm') + w('W_QB')
    const kv = activation('[Ĉ, K̂<sub>R</sub>]', kvColor, ranges, d.kvRank+d.rope, null, `${d.kvRank} + ${d.rope} 列`)
    picture = line(weights, q) + line(w('W_KVA'), kv)
    detail += `X 乘 W<sub>QA</sub> 得到 ${rows} × ${d.qRank}，经 RMSNorm 后乘 W<sub>QB</sub>，最后 ${n*d.key} 列按 Q 头拆开。各头共享 KV-A 的输出。`
    expr = [tex`[Q_N\mid\hat Q_R]=\operatorname{RMSNorm}(XW_{QA})W_{QB}`, tex`[\hat C\mid\hat K_R]=X W_{KVA}`]
  } else {
    const kv = 'KV 头 ' + rangeText(r.kv)
    picture = line(w('W_Q'), q) + line(w('W_K'), activation('K',kvColor,ranges,d.key,r.kv,kv)) +
      line(w('W_V'), activation('V',kvColor,ranges,d.value,r.kv,kv))
    detail += `每行同时生成 ${kv} 的 K 和 V。每 ${s.qHeads/s.kvHeads} 个 Q 头对应一个 KV 头。`
    expr = tex`Q=XW_Q,\quad K=XW_K,\quad V=XW_V`
  }
  return commStep('本地 · 输入投影', s.side + r.id, `<div class="projections">${picture}</div>`, detail, expr)
}

function prefillSteps(s, r, groups) {
  const here = s.side + r.id
  const d = s.dims
  const mla = s.model === 'mla'
  const parts = []
  if (r.projected) parts.push(projectionStep(s, r, false))
  if (s.pcp > 1) parts.push(cacheInputStep(s, r, groups.column, false))
  if (!r.projected) return parts.join('')
  const current = r.ranges.find(range => within(token, range)) || r.ranges.at(-1)
  const [start, end] = current
  const i = within(token, current) ? token : end-1
  const h = within(head, r.q) ? head : r.q[0]
  const k = mla ? h : L.kvHeadForQuery(h, s.qHeads, s.kvHeads)
  const kv = mla ? 'Q 头 ' + h : 'KV 头 ' + k
  const example = `<b>位置 ${i}、Q 头 ${h}</b>`
  const selected = token === i && head === h ? `追踪${example}` : `以本卡的${example}为例`
  const heads = widthOf(r.q)
  if (mla) {
    const rows = r.projected
    const label = tokenLabel(r.ranges)
    const picture = tensor(sub('C', label), cacheColor, '', rows, d.kvRank) + op('×') +
      weightTile(r, 'W_KVB', qHeadsLabel(r.q)) + op('=') +
      byHead(sub('K', 'N, '+label), kvColor, qHeadsLabel(r.q), rows, heads, d.nope) +
      byHead(sub('V', label), kvColor, qHeadsLabel(r.q), rows, heads, d.value)
    parts.push(commStep('本地 · 展开 K 和 V', here, picture,
      '只展开本卡 Q 头的 K<sub>N</sub> 和 V。将 K<sub>N</sub> 与共享的 K<sub>R</sub> 拼成 K。',
      tex`[K_N\mid V]=C W_{KVB},\quad K=[K_N\mid K_R]`))
  }
  const hasPrefix = mla && r.ranges.some(([a]) => a > 0)
  const first = hasPrefix ? start : 0
  const rows = i+1-first
  const block = rangeText([first, i+1])
  const currentDiagram = tensor(sub('q', i), qColor, 'Q 头 ' + h, 1, d.key) + op('×') +
    tensor(sub('K', block)+'<sup>T</sup>', kvColor, kv, d.key, rows) + op('⟶', '÷ √d<sub>k</sub> 后 Softmax') +
    tensor('A', outColor, '', 1, rows) + op('×') +
    tensor(sub('V', block), kvColor, kv, rows, d.value) + op('=') +
    tensor(hasPrefix ? 'O<sub>b</sub>' : sub('O', i), qColor, 'Q 头 ' + h, 1, d.value)
  const attention = tex`S_{${i},j}=\frac{q_{${i},${h}}\,k_{j,${k}}^\top}{\sqrt{d_k}},\quad ${first}\le j\le ${i}`
  const output = hasPrefix ? tex`O_b=\operatorname{softmax}(S_{${i},b})\,V_{b,${k}}` :
    tex`O_{${i},${h}}=\operatorname{softmax}(S_{${i},0:${i+1}})\,V_{0:${i+1},${k}}`
  parts.push(commStep(hasPrefix ? '本地 · 当前查询块' : '本地 · Attention', here, currentDiagram,
    `${selected}。因果掩码保留位置 ${block}。` +
    (hasPrefix ? '先在这个块内计算 Softmax 和加权和。' : '对所有可见的 V 做加权求和。'),
    [attention, output]))
  if (mla && s.pcp > 1 && s.dcp > 1) {
    const picture = gatherDiagram(s, groups.shards, 'C, K<sub>R</sub>', 'token 行', cacheColor, ({index}) => {
      const size = L.cacheRows(s.tokens, s.dcp, s.interleave, index)
      return {size, label: size + ' 行'}
    }, `共 ${s.tokens} 行`, {dim:s.dims.kvRank+s.dims.rope})
    const need = start ? `位置 ${i} 只读前缀 0–${start-1}，随后用 W<sub>KVB</sub> 展开。` :
      `位置 ${i} 没有前缀，跳过历史块计算。`
    parts.push(commStep('DCP · AllGather', ownerText(groups.shards, s.side), picture,
      '按全局请求长度分块汇集压缩 KV，按位置重排。图中合计各轮有效行。' + need))
  }
  if (hasPrefix && s.dcp === 1) {
    const n = r.ranges.at(-1)[0]
    const picture = tensor('KVCache', cacheColor, 'C, K<sub>R</sub>', s.tokens, d.kvRank+d.rope) + op('⟶', '读前缀') +
      weightTile(r, 'W_KVB', qHeadsLabel(r.q)) + op('→') + byHead('[K, V]', kvColor, `位置 0–${n-1}`, n, heads, d.key+d.value)
    parts.push(commStep('本地 · 读取前缀', here, picture,
      `本卡有完整的 KVCache。最后一个查询块从位置 ${n} 开始，读取前 ${n} 行并展开 K、V。`))
  }
  if (hasPrefix) {
    const current = start ? [start, end] : r.ranges.at(-1)
    const label = rangeText(current)
    const fragment = group => byHead('[O<sub>b</sub>, ℓ<sub>b</sub>]', qColor, group, widthOf(current), heads, d.value+1)
    const merge = fragment('历史') + op('与') + fragment('当前块') + op('⟶', '加权合并') +
      byHead(sub('O', label), outColor, qHeadsLabel(r.q), widthOf(current), heads, d.value)
    parts.push(commStep('本地 · 合并各块', here, merge,
      `对查询位置 ${label} 的每个 Q 头，用各块的 Softmax 分母给局部输出加权。没有前缀的查询直接使用当前块的输出。`,
      tex`\ell_b=\log\sum_{j\in b}e^{S_{ij}},\qquad O_i=\frac{\sum_b e^{\ell_b}O_b}{\sum_b e^{\ell_b}}`))
  }
  parts.push(outputStep(s, r, groups.row, false))
  return parts.join('')
}

// 一格是一个 KV 分片对一段 Q 头的 (Z, LSE)。交换只改变这格由谁持有。
function exchangeDiagram(s, r, exchange) {
  const cards = peers(s, exchange, outColor)
  const table = sending => {
    const active = card => card.id === r.id
    const header = cards.map(card => `<th>${card.name}</th>`).join('')
    const rows = cards.map(from => {
      const cells = cards.map(to => {
        const fill = active(sending ? from : to) ? from.color : '#e8eef4'
        return `<td style="background:${fill}"></td>`
      }).join('')
      return `<tr><th>${from.name}</th>${cells}</tr>`
    }).join('')
    const caption = s.side + r.id + (sending ? ' 发送 · 分片 ' + r.shard : ' 接收 · ' + qHeadsLabel(r.q))
    return `<table class="exchange"><caption>${caption}</caption><tr><th>发＼收</th>${header}</tr>${rows}</table>`
  }
  return table(true) + op('⟶', '按头交换') + table(false)
}

function decodeSteps(s, r, groups) {
  const { row, column, exchange, gather } = groups
  const d = s.dims
  const zDim = s.model === 'mla' ? d.kvRank : d.value
  const here = s.side + r.id
  const members = group => ownerText(group, s.side)
  const mla = s.model === 'mla'
  const parts = []
  if (r.projectNext) parts.push(projectionStep(s, r, true))
  if (s.pcp > 1 && s.dcp === 1) {
    parts.push(cacheInputStep(s, r, column, true))
    if (!r.projectNext) return parts.join('')
  }
  const heads = L.decodeAttentionHeads(s, r.t)
  const n = widthOf(r.q)
  const local = qHeadsLabel(r.q)
  const needed = qHeadsLabel(heads)
  const channel = s.pcp > 1 ? 'TP' : 'DCP'
  const q = mla ? 'Q̃, Q<sub>R</sub>' : 'Q'
  if (mla) {
    const transform = byHead('Q<sub>N</sub>', qColor, local, 1, n, d.nope) + op('×', '逐头') + weightTile(r, 'W_UK_T', local) +
      op('=') + byHead('Q̃', qColor, local, 1, n, d.kvRank)
    parts.push(commStep('本地 · 变换 Q', here, transform, '将 W<sub>UK</sub> 的转置作用于 Q<sub>N</sub>，Q<sub>R</sub> 单独参与打分。' +
      (gather && !exchange ? '同一 PCP 通信组已有相同的 Q 头，无需汇集 Q。' : ''),
      tex`\widetilde Q_h = Q_{N,h}W_{UK,h}^{\top},\quad (1\times ${d.nope})(${d.nope}\times ${d.kvRank})=1\times ${d.kvRank}`))
  }
  if (exchange) {
    const diagram = gatherDiagram(s, exchange, q, 'Q 头', qColor, ({id}) => {
      const [first, last] = L.headRange(s.qHeads, s.tp, id % s.tp)
      const size = last-first
      return {size, label: rangeText([first, first+size])}
    }, needed, {dim:mla ? s.dims.kvRank+s.dims.rope : s.dims.key})
    parts.push(commStep(channel + ' · AllGather', members(exchange), diagram,
      `${here} 提供 ${local}，组内各卡沿 Q 头维拼出 <b>${needed}</b>。KVCache 留在各自的卡上。`))
  }
  const shard = r.shard
  const { rows } = L.shardRanges(s, shard, s.tokens + 1)
  const split = s.dcp > 1
  const score = mla
    ? tex`S_j=\frac{\widetilde q\,c_j^\top+q_R k_{R,j}^\top}{\sqrt{d_k}}`
    : tex`S_j=\frac{q\,k_j^\top}{\sqrt{d_k}}`
  const v = mla ? 'C' : 'V'
  const z = mla ? 'Z' : 'O'
  const partial = tex`\ell_s=\log\sum_{j\in J_s}e^{S_j},\quad ${z}_s=\sum_{j\in J_s}e^{S_j-\ell_s}${v}_j`
  const localOutput = split ? `[${sub(z,'s')}, ℓ<sub>s</sub>]` : z
  // 每个头独立计算。打分读取 KVCache 的转置，加权求和按原来的 token 行读取。
  const h = within(head, heads) ? head : heads[0]
  const kv = mla ? `分片 ${shard}` : 'KV 头 ' + L.kvHeadForQuery(h, s.qHeads, s.kvHeads)
  const product = (query, key, dim) => tensor(query, qColor, 'Q 头 '+h, 1, dim) + op('×') +
    tensor(key+'<sup>T</sup>', cacheColor, kv, dim, rows)
  const scores = mla ? product('q̃', 'C', d.kvRank) + op('+') + product('q<sub>R</sub>', 'K<sub>R</sub>', d.rope)
    : product('q', 'K', d.key)
  const weighted = tensor('A', outColor, 'Softmax', 1, rows) + op('×') +
    tensor(v, cacheColor, kv, rows, zDim) + op('=') +
    tensor(split ? sub(z,'s') : z, qColor, 'Q 头 '+h, 1, zDim)
  const inputs = rows ? `<div class="score-flow"><div>${scores}</div>
    <span>↓　除以 √d<sub>k</sub>，再做 Softmax</span><div>${weighted}</div></div>` :
    tensor('KVCache', cacheColor, `分片 ${shard}`, 0, mla ? d.kvRank + d.rope : widthOf(r.kv) * (d.key + d.value))
  const detail = rows ? `位置 ${s.tokens} 的 <b>${needed}</b> 分别读取本卡 KVCache。图中取 Q 头 ${h}。分片 s = ${shard} 的可见位置 J<sub>s</sub> 为 <b>${positions(s, shard, s.tokens+1)}</b>。`
    : `分片 ${shard} 没有有效位置。仍参与通信，合并时权重为 0。`
  parts.push(commStep('本地 · Attention', here, inputs, detail, rows ?
    [score, split ? partial : tex`${z}=\operatorname{softmax}(S)\,${v}`] : ''))
  if (exchange) {
    parts.push(commStep(channel + ' · AllToAll', members(exchange), exchangeDiagram(s, r, exchange),
      `每格对应 ${n} 个 Q 头，每头有 ${zDim} 维的 ${sub(z, 's')} 和 1 个 LSE ℓ<sub>s</sub>。行是发送卡，列是接收卡。${here} 按 Q 头分发本分片的结果，收齐这些卡对 <b>${local}</b> 的贡献。`))
  }
  if (gather) {
    const width = s.dcp / s.pcp
    const diagram = gatherDiagram(s, gather, localOutput, '分片', outColor, ({index}) =>
      ({size:width, label: '分片 ' + rangeText([index*width, (index+1)*width])}), `${s.dcp} 份贡献`, {heads:n, dim:zDim+1})
    parts.push(commStep('PCP · AllGather', members(gather), diagram,
      `同一 PCP 通信组按分片拼接 <b>${local}</b> 的局部输出和 ℓ<sub>s</sub>。每张卡收齐 DCP 通信组 ${r.group} 的 ${s.dcp} 份贡献。`))
  }
  if (split) {
    const diagram = tensor('softmax(ℓ)', kvColor, '分片权重', 1, s.dcp) + op('×') +
      tensor(sub(z, 's'), outColor, s.dcp + ' 个分片', s.dcp, zDim) + op('=') + tensor(z, qColor, '单个 Q 头', 1, zDim)
    parts.push(commStep('本地 · LSE 合并', here, diagram,
      '每个 Q 头独立合并。按各分片的 Softmax 分母加权，跳过空分片。',
      tex`m=\max_s\ell_s,\qquad ${z}=\frac{\sum_s e^{\ell_s-m}${z}_s}{\sum_s e^{\ell_s-m}}`))
  }
  if (mla) {
    const diagram = byHead('Z', qColor, local, 1, n, d.kvRank) + op('×', '逐头') + weightTile(r, 'W_UV', local) +
      op('=') + byHead('O', qColor, local, 1, n, d.value)
    parts.push(commStep('本地 · V 升维', here, diagram,
      `对 ${local}，用 W<sub>UV</sub> 把${split ? '合并后的' : ''}压缩结果映射到 V 的维度。`, tex`O_h=Z_h W_{UV,h},\quad (1\times ${d.kvRank})(${d.kvRank}\times ${d.value})=1\times ${d.value}`))
  }
  parts.push(outputStep(s, r, row, true))
  return parts.join('')
}

function renderAttention(s, r) {
  const groups = L.attentionGroups(s, r)
  const code = s.side + r.id
  $('attention-title').textContent = code + ' 的 Attention 计算与通信'
  $('rank-picker').innerHTML = stages.map(stage => {
    const start = pages[stage.side] * pageSize
    const count = Math.min(pageSize, stage.tp * stage.pcp - start)
    return seq(count, i => {
      const id = start + i
      return `<button data-comm="${stage.side}-${id}" aria-pressed="${stage.side + id === code}">${stage.side}${id}</button>`
    })
  }).join('')
  const describe = (name, group) => `<span><b>${name} 通信组</b>　${ownerText(group, s.side)}</span>`
  $('comm-groups').innerHTML = describe('TP', groups.row) + describe('PCP', groups.column) + describe('DCP', groups.shards)
  $('mla-attention').hidden = s.model !== 'mla'
  const prefill = s.side === 'D' ? '' : `<h3>Prefill · ${s.tokens} 个位置</h3>${prefillSteps(s, r, groups)}`
  const decode = s.side === 'P' ? '' : `<h3>Decode · 位置 ${s.tokens}</h3>${decodeSteps(s, r, groups)}`
  const note = s.model !== 'mla' && s.dcp > 1 ? '<p>当前后端仅对 MLA 等模型支持 DCP。以下为该配置的数学推演。</p>' : ''
  $('comm-steps').innerHTML = note + prefill + decode
  sizeMatrices()
}

// 一个章节只调整一个格子尺寸。排不下时统一缩小，达到下限后横向滚动。
function sizeMatrices() {
  if ($('visual').hidden) return
  function fit(container, lines, max, min) {
    let size = max
    while (size > min) {
      container.style.setProperty('--cell', size+'px')
      const ratio = Math.min(...lines.map(line => line.clientWidth / line.scrollWidth))
      if (ratio >= 1) return
      size = Math.max(min, Math.min(size-1, Math.floor(size*ratio)))
    }
    container.style.setProperty('--cell', size+'px')
  }
  const overview = $('matrices')
  const grids = [...overview.querySelectorAll('svg')]
  const height = Math.max(...grids.map(node => Number(node.dataset.rows)))
  fit(overview, [overview], Math.min(15, Math.max(3, Math.floor(290/height))), 3)
  fit($('comm-steps'), [...$('comm-steps').querySelectorAll('.matrix-flow')], 15, 4)
  // 逐卡图可增高换行，只需确保最宽的单个权重能放入一行。
  const widest = Math.max(...[...$('ranks').querySelectorAll('.matrix-grid')].map(svg => Number(svg.dataset.cols)))
  const available = $('ranks').querySelector('.weight-line').clientWidth
  $('ranks').style.setProperty('--cell', Math.min(2, Math.floor(available/widest))+'px')
}

function zoomMatrix(svg) {
  const card = svg.closest('.mat,.tensor')
  const name = card.querySelector('b').innerHTML
  const dims = svg.getAttribute('aria-label')
  $('matrix-title').innerHTML = `${name}　${dims}` + (card.matches('.mat') && !svg.closest('.head-tile') ? '（全局）' : '')
  const clone = svg.cloneNode(true)
  clone.removeAttribute('tabindex')
  clone.removeAttribute('role')
  $('enlarged').replaceChildren(clone)
  $('matrix-view').showModal()
  $('enlarged').scrollTo(0,0)
}

window.addEventListener('resize', sizeMatrices)
$('matrix-close').onclick = () => $('matrix-view').close()
$('matrix-view').onclick = e => { if (e.target === $('matrix-view')) $('matrix-view').close() }
$('visual').addEventListener('keydown', e => {
  if (e.target.matches('svg[role=button]') && ['Enter',' '].includes(e.key)) {
    e.preventDefault()
    zoomMatrix(e.target)
  }
})

function draw() {
  $('ranks').style.setProperty('--n', config.tokens)
  renderTrace()
  const link = `<div class="connect">↓<span><b>历史 KVCache 交接</b>　${fmt(config.tokens)} 行按 D 端布局存放。Q 和权重不随请求传输。</span></div>`
  $('ranks').innerHTML = stages.map(stageChart).join(link)
  const mode = token === config.tokens ? '正在查看新增的 Decode 位置。' :
      '点击任一格追踪 token，点击卡号查看该卡的权重。'
  $('guide').textContent = mode + ' 白点标出所选位置和头的归属。行数统计全部历史。下一步单独显示位置 ' + fmt(config.tokens) + '。'
  renderDetail()
}

function setToken(n) {
  token = bound(n, 0, config.tokens)
  draw()
}

function selectRank(key, action) {
  const [side, idStr] = key.split('-')
  const id = Number(idStr)
  focus = { side, id }
  if (action === 'focus') {
    pages[side] = Math.floor(id / pageSize)
    draw()
    $('rank-' + key).scrollIntoView({ block: 'nearest' })
  } else if (action === 'inspect') {
    renderDetail()
    document.querySelector('.detail').scrollIntoView({ block: 'nearest' })
  } else {
    renderDetail()
  }
}

function setPage(side, n) {
  const s = stages.find(stage => stage.side === side)
  pages[side] = bound(n, 0, Math.ceil(s.tp * s.pcp / pageSize) - 1)
  focus = { side, id: pages[side] * pageSize }
  draw()
}

$('controls').addEventListener('submit', e => e.preventDefault())
$('controls').addEventListener('input', e => {
  $('example').value = ''
  if (e.target.name === 'model') return refresh(selectAttention())
  if (e.target.id === 'qHeads' && controls.model.value === 'mha') $('kvHeads').value = e.target.value
  if (e.target.id === 'kvHeads' && value('kvHeads') >= 1) {
    const kv = value('kvHeads')
    controls.model.value = kv === value('qHeads') ? 'mha' : kv > 1 ? 'gqa' : 'mqa'
  }
  refresh()
})
$('visual').addEventListener('click', e => {
  const svg = e.target.closest('svg[role=button]')
  if (svg) return zoomMatrix(svg)
  const button = e.target.closest('button')
  if (!button) return
  const { pos, focus, inspect, page, step, comm } = button.dataset
  if (pos !== undefined) {
    setToken(Number(pos))
  } else if (focus) selectRank(focus, 'focus')
  else if (inspect) selectRank(inspect, 'inspect')
  else if (comm) selectRank(comm, 'comm')
  else if (page) setPage(page, pages[page] + Number(step))
})
$('ranks').addEventListener('change', e => {
  const side = e.target.dataset.pageIndex
  if (!side) return
  const page = e.target.valueAsNumber
  setPage(side, Number.isInteger(page) ? page - 1 : pages[side])
})
$('ranks').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.dataset.pageIndex) e.target.blur()
})
for (const name of ['token', 'head']) {
  $(name).oninput = () => {
    const n = value(name)
    if (!Number.isInteger(n)) return
    if (name === 'token') token = bound(n, 0, config.tokens)
    else head = bound(n, 0, config.qHeads - 1)
    draw()
  }
  $(name).onblur = () => { $(name).value = name === 'token' ? token : head }
  $(name).onkeydown = e => { if (e.key === 'Enter') e.target.blur() }
}
$('example').onchange = e => { if (e.target.value) applyExample(e.target.value) }
$('reset').onclick = () => applyExample('full')
$('explain').onclick = explain
$('close').onclick = () => $('math').close()
$('math').onclick = e => { if (e.target === $('math')) $('math').close() }
$('back').onclick = () => setToken(token - 1)
$('forward').onclick = () => setToken(token + 1)
for (const node of document.querySelectorAll('.equation')) {
  node.innerHTML = mathML(node.textContent)
}
applyExample('full')
