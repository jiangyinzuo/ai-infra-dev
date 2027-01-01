import { defaultDims, defaultReqEndToken, gqaHeads, inputStage, stages, trace, validate, type Config, type Side } from './core/layout.ts'
import { bound, pageSize } from './format.ts'
import { corpusLength, defaultVocabSize, poemLength, sampleTokens, type TokenInput } from './core/tokens.ts'

const initial: Config = {
  ...defaultDims, model:'mla', corpus:'yue', qHeads:8, kvHeads:1, gqaKvHeads:2,
  csaCompressRatio:2, csaTopK:4, csaCandidateTopKBlocks:3, csaCandidateBlockSize:2, csaSlidingWindow:4,
  realContextLen:32768, realBlockSize:128, realQHeads:64, realGqaKvHeads:8, realHeadDim:128, realTpSize:8,
  realAttnLayers:78, realIndexerLayers:21, realCandidateTopKBlocks:2048, realCandidateBlockSize:8, realKdaLayers:34, realKvDtype:'bf16',
  tokens:16, reqStartToken:0, reqEndToken:15, vocabSize:defaultVocabSize, split:true,
  kvPool:false, layerwise:false, hisparse:false, hisparseSharedHost:false, hisparseLayers:8, hisparseIndexGroupSize:4,
  hisparseGpuSpareBlocks:1, hisparseHostPrefixBlocks:0, hisparseTopK:3, hisparseHotCapacity:6,
  layers:1, recompute:'mla', dp:2, tp:2, pcp:2, dcp:4, sp:false, blockSize:2, interleave:2,
  decodeDP:2, decodeTP:2, decodePCP:1, decodeDCP:1, decodeSP:false, decodeBlockSize:2, decodeInterleave:2,
}

type Example = { title: string; config: Partial<Config>; token?: number; head?: number }

export const defaultExample = 'full'
export const examples: Record<string, Example> = {
  full: { title:'MLA · dcp_size=4', config:{} },
  hisparse: {
    title:'MLA · P(PCP+DCP+KVOffload) → D(HiSparse)',
    config:{
      split:true, kvPool:true, layerwise:true, hisparse:true, layers:2, recompute:'mla',
      tp:2, pcp:2, dcp:4, interleave:4, decodeTP:2, decodePCP:1, decodeDCP:1, decodeInterleave:4, tokens:16,
    },
    token:15,
    head:0,
  },
  poem: { title:'《岳阳楼记》全文 · MLA', config:{ corpus:'yue',tokens:poemLength }, token:5 },
  sp: { title:'MLA · TP + SP + PCP', config:{ sp:true, decodeSP:true }, token:12, head:1 },
  pcp: { title:'MLA · 2× dcp_group (dcp_size=2)', config:{ dcp:2 } },
  grid: { title:'MLA · Decode 跨 tp_group / pcp_group', config:{ decodePCP:2, decodeDCP:4 } },
  asymmetric: { title:'MLA · 异构 P/D 并行', config:{ decodeTP:4, decodePCP:2, decodeDCP:2, decodeInterleave:4 } },
  long: { title:'MLA · 32 tokens', config:{ tokens:32, interleave:4, decodeInterleave:4 }, token:17 },
  gqa: { title:'GQA · KV 头复制', config:{ model:'gqa', tp:4, decodeTP:4, dcp:1, qHeads:16, kvHeads:2 }, head:6, token:5 },
  mha: { title:'MHA · 均分头', config:{ model:'mha', dcp:1, kvHeads:8, split:false } },
  mqa: { title:'MQA · 共享头', config:{ model:'mqa', tp:4, pcp:1, dcp:1, split:false } },
}

export interface State {
  config: Config
  example: string
  notice: string
  token: number
  input: TokenInput
  head: number
  focus: { side: Side; id: number }
  pages: Record<Side, number>
}

export function preset(name: string): State {
  const { config, token = 9, head = 5 } = examples[name]
  const values = { ...initial, ...config }
  if (config.interleave !== undefined && config.blockSize === undefined) {
    values.blockSize = config.interleave
  }
  if (config.decodeInterleave !== undefined && config.decodeBlockSize === undefined) {
    values.decodeBlockSize = config.decodeInterleave
  }
  if (config.reqStartToken === undefined) {
    values.reqStartToken = 0
  }
  if (config.reqEndToken === undefined) {
    values.reqEndToken = defaultReqEndToken(values)
  }
  return { config:values, example:name, notice:'', token, input:sampleTokens(values.vocabSize,values.corpus), head, pages:{ P:0,D:0,R:0 },
    focus:{ side:values.split ? 'P' : 'R', id:0 } }
}

export type Action =
  | { type:'example'; name:string }
  | { type:'configure'; changes:Partial<Config> }
  | { type:'select'; side:Side; id:number }
  | { type:'token' | 'head'; value:number }
  | { type:'id'; value:number }
  | { type:'restore-ids' }

export type Dispatch = (action: Action) => void

// 只在切换位置时跟随计算端。之后可自由选择其他 rank 查看同一步的分工。
function selectPosition(state: State, token: number): State {
  const next = { ...state,token }
  if (!state.config.split) return next
  const stage = inputStage(stages(state.config),token)
  if (stage.side === state.focus.side) return next
  const qRanks = trace(stage,token,state.head).qRanks
  const id = qRanks.count > 0 ? qRanks.at(0) : 0
  return update(next,{ type:'select',side:stage.side,id })
}

export function update(state: State, action: Action): State {
  switch (action.type) {
    case 'example': return preset(action.name)
    case 'select': {
      const { side, id } = action
      return { ...state, focus:{ side,id }, pages:{ ...state.pages, [side]:Math.floor(id/pageSize) } }
    }
    case 'token': return selectPosition(state,bound(action.value, 0, state.config.tokens))
    case 'id': {
      const ids = state.input.ids.slice()
      ids[state.token] = bound(action.value,0,state.config.vocabSize-1)
      return { ...state, input:{ ...state.input, ids, edited:true } }
    }
    case 'restore-ids': return { ...state, input:sampleTokens(state.config.vocabSize,state.config.corpus) }
    case 'head': return { ...state, head:bound(action.value, 0, state.config.qHeads-1) }
  }
  const { changes } = action
  const c = { ...state.config, ...changes }
  if ('corpus' in changes && c.tokens > corpusLength(c.corpus)) c.tokens = corpusLength(c.corpus)
  let notice = ''
  if (changes.model) {
    if (c.model !== 'mla' && (c.dcp > 1 || (c.split && c.decodeDCP > 1))) {
      c.dcp = 1
      if (c.split) c.decodeDCP = 1
      notice = '已将 DCP 设为 1，以匹配当前 vLLM-Ascend 的注意力实现。'
    }
    if (!('kvHeads' in changes)) {
      c.kvHeads = c.model === 'mha' ? c.qHeads : c.model === 'gqa' ? gqaHeads(c) : 1
    }
  } else if ('qHeads' in changes && c.model === 'mha') {
    c.kvHeads = c.qHeads
  } else if ('kvHeads' in changes && c.kvHeads >= 1) {
    c.model = c.kvHeads === c.qHeads ? 'mha' : c.kvHeads > 1 ? 'gqa' : 'mqa'
  }
  // Keep global gqaKvHeads synchronized with GQA kvHeads across pages.
  if ('kvHeads' in changes && c.kvHeads > 1 && c.kvHeads < c.qHeads && c.qHeads % c.kvHeads === 0) {
    c.gqaKvHeads = c.kvHeads
  } else if ('gqaKvHeads' in changes && c.model === 'gqa' && c.gqaKvHeads > 1 && c.gqaKvHeads < c.qHeads && c.qHeads % c.gqaKvHeads === 0) {
    c.kvHeads = c.gqaKvHeads
  }
  if (Number.isInteger(c.qHeads) && c.qHeads >= 2) {
    const validDivs: number[] = []
    for (let h = 2; h < c.qHeads; h++) {
      if (c.qHeads % h === 0) validDivs.push(h)
    }
    if (validDivs.length > 0 && !validDivs.includes(c.gqaKvHeads)) {
      let best = validDivs[0]
      for (const d of validDivs) {
        if (Math.abs(d - c.gqaKvHeads) < Math.abs(best - c.gqaKvHeads)) best = d
      }
      c.gqaKvHeads = best
    } else if (validDivs.length === 0) {
      c.gqaKvHeads = 1
    }
  }
  if (c.tp === 1) c.sp = false
  if (c.decodeTP === 1) c.decodeSP = false
  if ('interleave' in changes && !('blockSize' in changes) && Number.isInteger(c.interleave) && c.interleave >= 1) {
    if (c.blockSize < c.interleave || c.blockSize % c.interleave !== 0) c.blockSize = c.interleave
  }
  if ('decodeInterleave' in changes && !('decodeBlockSize' in changes) && Number.isInteger(c.decodeInterleave) && c.decodeInterleave >= 1) {
    if (c.decodeBlockSize < c.decodeInterleave || c.decodeBlockSize % c.decodeInterleave !== 0) {
      c.decodeBlockSize = c.decodeInterleave
    }
  }
  if ('layerwise' in changes && changes.layerwise && !('layers' in changes) && c.layers < 2) {
    c.layers = 2
  }
  if ('hisparse' in changes && changes.hisparse) {
    // 仅对齐 Decode HiSparse 必需约束，保持 KV 池化 Store 与 Push/Pull (use_layerwise) 独立自由切换
    const adjusted: string[] = []
    if (!c.split) { c.split = true; adjusted.push('P/D 分离') }
    if (c.model !== 'mla') { c.model = 'mla'; c.kvHeads = 1; adjusted.push('MLA') }
    if (c.layerwise && c.decodeTP !== c.tp) { c.decodeTP = c.tp; adjusted.push(`D TP=${c.tp}`) }
    if (c.decodePCP !== 1 || c.decodeDCP !== 1) {
      c.decodePCP = 1
      c.decodeDCP = 1
      adjusted.push('D PCP=1, DCP=1')
    }
    if (c.decodeInterleave !== c.interleave) {
      c.decodeInterleave = c.interleave
      if (c.decodeBlockSize < c.decodeInterleave || c.decodeBlockSize % c.decodeInterleave !== 0) {
        c.decodeBlockSize = c.decodeInterleave
      }
      adjusted.push(`D cp_kv_cache_interleave_size=${c.interleave}`)
    }
    if (c.decodeTP === 1) c.decodeSP = false
    if (adjusted.length) {
      notice = `已自动对齐 Decode HiSparse 必需配置：${adjusted.join('、')}。`
    }
  } else if (c.hisparse) {
    const brokeBase =
      ('split' in changes && !c.split) ||
      ('model' in changes && c.model !== 'mla')
    if (brokeBase) {
      c.hisparse = false
      notice = '已自动关闭 Decode HiSparse（Decode HiSparse 要求 P/D 分离 + MLA / SFA 模型）。'
    } else {
      if ('layerwise' in changes && c.layerwise && c.decodeTP !== c.tp) {
        c.decodeTP = c.tp
        if (c.decodeTP === 1) c.decodeSP = false
        notice = `切至 Layerwise Push 时已自动将 Decode TP 对齐为 ${c.tp}（Push 要求 P/D TP 相等）。`
      }
      if ('tp' in changes && !('decodeTP' in changes) && c.layerwise && Number.isInteger(c.tp) && c.tp >= 1) {
        c.decodeTP = c.tp
        if (c.decodeTP === 1) c.decodeSP = false
        if (c.pcp > 1 && ![1, c.pcp, c.pcp * c.tp].includes(c.dcp)) {
          c.dcp = c.pcp * c.tp
        }
      }
      if ('interleave' in changes && !('decodeInterleave' in changes) && Number.isInteger(c.interleave) && c.interleave >= 1) {
        c.decodeInterleave = c.interleave
        if (!('decodeBlockSize' in changes) && (c.decodeBlockSize < c.decodeInterleave || c.decodeBlockSize % c.decodeInterleave !== 0)) {
          c.decodeBlockSize = c.decodeInterleave
        }
      }
    }
  }
  if ('layers' in changes && Number.isFinite(c.layers)) {
    c.layers = bound(Math.round(c.layers), 1, 3)
  }
  if (!('reqEndToken' in changes) && Number.isInteger(c.tokens) && c.tokens >= 1) {
    const prevDefaultEnd = defaultReqEndToken(state.config)
    const nextDefaultEnd = defaultReqEndToken(c)
    if (c.reqEndToken === prevDefaultEnd || c.reqEndToken > c.tokens || !Number.isInteger(c.reqEndToken)) {
      c.reqEndToken = nextDefaultEnd
    }
  }
  if (!('reqStartToken' in changes) && Number.isInteger(c.reqEndToken) && c.reqStartToken > c.reqEndToken) {
    c.reqStartToken = Math.max(0, c.reqEndToken)
  }
  const next = { ...state, config:c, notice, example:'' }
  if (validate(c)) return next
  if (c.vocabSize !== state.input.size || c.corpus !== state.input.corpus) next.input = sampleTokens(c.vocabSize,c.corpus)
  const sides = stages(c)
  const pages = { ...state.pages }
  const focus = { ...state.focus }
  if (!sides.some(s => s.side === focus.side)) return { ...next, pages:{ P:0,D:0,R:0 },
    focus:{ side:sides[0].side, id:0 }, token:Math.min(state.token,c.tokens), head:Math.min(state.head,c.qHeads-1) }
  for (const s of sides) {
    const last = s.tp * s.pcp - 1
    if (focus.side === s.side) focus.id = Math.min(focus.id,last)
    pages[s.side] = Math.min(pages[s.side], Math.floor(last/pageSize))
  }
  const result = { ...next, pages, focus, token:Math.min(state.token,c.tokens), head:Math.min(state.head,c.qHeads-1) }
  return 'recompute' in changes && result.token === c.tokens-1 ? selectPosition(result,result.token) : result
}
