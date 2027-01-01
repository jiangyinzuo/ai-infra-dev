/**
 * 单个注意力层的逻辑布局。可在浏览器或 Node 中单独运行，无 DOM 依赖。
 *
 * 约定
 *   tp、pcp、dcp 是并行度，p、t 是一张卡的 pcp_rank / tp_rank。
 *   qHeads 是模型的 Q 头总数，kvHeads 是显式 K/V 头数，MLA 用 1 条共享潜向量。
 *   config.tokens 是原始 prompt 长度。stage.tokens 是 P 实算长度或 D 本步计算前的历史长度。
 *   interleave 是连续分给同一 dcp_rank 的行数（cp_kv_cache_interleave_size）。
 *   所有编号从 0 开始。范围 [start, end) 不含 end。
 *
 * 例子
 *   prefillRanges(16, 2, 4, 1)       -> [[4, 8], [8, 12]]
 *   cachePosition(6, 4, 4)          -> {stripe: 1, shard: 1, local: 2}
 *   headRange(8, 2, 1)              -> [4, 8]
 */
import { corpusLength, maxCorpusLength, minVocabSize, type Corpus } from './tokens.ts'

export type Side = 'P' | 'D' | 'R'
export type Model = 'mla' | 'mha' | 'gqa' | 'mqa'
export type Range = [start: number, end: number]
export type Shape = [number, number] | [number, number, number]
export type Config = typeof defaultDims & {
  model: Model
  corpus: Corpus
  split: boolean
  kvPool: boolean
  layerwise: boolean
  hisparse: boolean
  hisparseSharedHost: boolean
  hisparseLayers: number
  hisparseIndexGroupSize: number
  /** Internal HiSparse input: non-tail blocks surviving in GPU BlockPool (unpin tail-first / _promote_imported_pages) */
  hisparseGpuSpareBlocks: number
  /** Internal HiSparse input: local Host prefix cache hit blocks (record_host_prefix_hit / _revive_gpu_copies) */
  hisparseHostPrefixBlocks: number
  /** Internal HiSparse input: sparse attention top-k per query (`index_topk`, width of `global_indices[R, K]`) */
  hisparseTopK: number
  /** Internal HiSparse input: per-request Hot cache slot capacity C (`device_buffer_size`, must satisfy C >= K) */
  hisparseHotCapacity: number
  /** Global shared GQA KV head count (preserved even when `model` is MLA/MQA/MHA on other tabs) */
  gqaKvHeads: number
  /** Global shared CSA token-dimension compression ratio r (r tokens -> 1 compressed KV slot) */
  csaCompressRatio: number
  /** Global shared CSA Decode sparse Top-K compressed slots attended per query */
  csaTopK: number
  /** Global shared CSA2 Stage-1 QLI coarse candidate block count (teaching grid) */
  csaCandidateTopKBlocks: number
  /** Global shared CSA2 Stage-1 QLI slots packed per coarse block (teaching grid) */
  csaCandidateBlockSize: number
  /** Global shared CSA2 near-end SWA sliding window length (teaching grid) */
  csaSlidingWindow: number
  /** Global shared real-scale KV parameters (shared by Model Architecture & KV Cache Manager) */
  realContextLen: number
  realBlockSize: number
  realQHeads: number
  realGqaKvHeads: number
  realHeadDim: number
  realTpSize: number
  realAttnLayers: number
  realIndexerLayers: number
  realCandidateTopKBlocks: number
  realCandidateBlockSize: number
  realKdaLayers: number
  realKvDtype: 'bf16' | 'fp8'
  layers: number
  recompute: 'ignore' | 'mla' | 'linear'
  tokens: number
  reqStartToken: number
  reqEndToken: number
  vocabSize: number
  qHeads: number
  kvHeads: number
  dp: number
  tp: number
  pcp: number
  dcp: number
  blockSize: number
  interleave: number
  sp: boolean
  decodeDP: number
  decodeTP: number
  decodePCP: number
  decodeDCP: number
  decodeBlockSize: number
  decodeInterleave: number
  decodeSP: boolean
}

export type Stage = Pick<Config, 'model' | 'corpus' | 'qHeads' | 'kvHeads' | 'tokens' | 'vocabSize' | 'tp' | 'pcp' | 'dcp' | 'blockSize' | 'interleave' | 'sp' | 'layers'> & {
  side: Side
  hisparse?: boolean
  plan: ReturnType<typeof promptPlan>
  dims: ReturnType<typeof dimensions>
}
export type Rank = ReturnType<typeof rankLayout>
export type Group = ReturnType<typeof rankSeries>
export type WeightName = keyof ReturnType<typeof weightShapes>
export interface Weight {
  name: WeightName
  axis: 'full' | 'column' | 'row' | 'head'
  range: Range
  total: number
  shape: Shape
  globalShape: Shape
  phase?: 'P' | 'D'
}

const maxInput = 2147483647

// 教学用小矩阵。上限只约束页面显示，和模型、硬件能支持的维度无关。
export const defaultDims = { hidden: 8, qRank: 4, kvRank: 4, nope: 2, rope: 2, valueDim: 2, headDim: 4 }
export const limits = { hidden:32, qRank:16, kvRank:16, nope:8, rope:8, valueDim:8, headDim:8,
  tokens:maxCorpusLength, vocabSize:maxInput, qHeads:16, kvHeads:16, gqaKvHeads:16, csaCompressRatio:4, csaTopK:512,
  csaCandidateTopKBlocks:256, csaCandidateBlockSize:32, csaSlidingWindow:256,
  realContextLen:2097152, realBlockSize:65536, realQHeads:256, realGqaKvHeads:64, realHeadDim:256, realTpSize:32,
  realAttnLayers:128, realIndexerLayers:128, realCandidateTopKBlocks:65536, realCandidateBlockSize:64, realKdaLayers:128,
  dp:8, tp:16, pcp:8, dcp:16,
  hisparseLayers:30, hisparseGpuSpareBlocks:32, hisparseHostPrefixBlocks:32, hisparseTopK:8, hisparseHotCapacity:12 }

export function dimensions(config: Config) {
  const { hidden, qRank, kvRank, nope, rope, valueDim, headDim } = config
  const mla = config.model === 'mla'
  return { hidden, qRank, kvRank, nope, rope, key: mla ? nope + rope : headDim, value: valueDim }
}

// 本卡权重按 Y = XW 表示。h 是本卡的 Q 头数，g 是本卡的 KV 头数。
export function weightShapes(d: Stage["dims"], h: number, g: number) {
  return {
    W_QA: [d.hidden, d.qRank],
    W_KVA: [d.hidden, d.kvRank + d.rope],
    W_QB: [d.qRank, h * d.key],
    W_KVB: [d.kvRank, h * (d.nope + d.value)],
    W_UK_T: [h, d.nope, d.kvRank],
    W_UV: [h, d.kvRank, d.value],
    W_Q: [d.hidden, h * d.key],
    W_K: [d.hidden, g * d.key],
    W_V: [d.hidden, g * d.value],
    W_O: [h * d.value, d.hidden],
  } satisfies Record<string, Shape>
}

// vLLM fused_moe/layer.py 的 make_parallel_config，SP 复用整组 TP rank。
export function spSize(enabled: boolean, tp: number) {
  return enabled && tp > 1 ? tp : 1
}

// 默认 req.end_token：不重算或混部时为全部 tokens，分离重算/截断模式为 tokens - 1。
export function defaultReqEndToken({ split, tokens, recompute }: Pick<Config, 'split' | 'tokens' | 'recompute'>) {
  const mode = split ? recompute : 'ignore'
  return mode === 'ignore' ? tokens : Math.max(0, tokens - 1)
}

// vLLM 在完整命中后回退一个位置来计算采样所需的 logits。
// Mooncake 遇到递归状态组时提前截短 P 的请求，单 token 请求除外。
// [startToken, endToken) 对应本次请求活跃计算与传输的全局半开 token 区间：
//   - [0, startToken)：前置已缓存 / 前序 chunk 已就绪（跳过重算与重传）
//   - [startToken, endToken)：本轮活跃区间（跨节点传输 / 写池）
//   - [endToken, prompt)：尾部截断 / 留待后续 chunk 或由 D 首步 Replay
export function promptPlan(config: Config) {
  const { split, tokens, recompute } = config
  const mode = split ? recompute : 'ignore'
  const last = tokens - 1
  const defaultEnd = defaultReqEndToken({ split, tokens, recompute })
  const rawStart = config.reqStartToken ?? 0
  const rawEnd = config.reqEndToken ?? defaultEnd
  const startToken = Math.max(0, Math.min(tokens, Number.isFinite(rawStart) ? Math.round(rawStart) : 0))
  const endToken = Math.max(startToken, Math.min(tokens, Number.isFinite(rawEnd) ? Math.round(rawEnd) : defaultEnd))
  const truncated = (mode === 'linear' && tokens > 1) || (mode === 'ignore' ? endToken < tokens : endToken < last)
  const prefill =
    tokens === 1 && endToken === 0 && mode !== 'ignore'
      ? 1
      : mode === 'mla' && endToken === last && tokens > 1
        ? tokens
        : endToken
  const prefix = endToken
  const reachesPromptEnd = split ? endToken >= last : endToken === tokens
  const hasActiveCompute = prefill > startToken
  const hasTransfer = endToken > startToken
  return {
    mode,
    prompt: tokens,
    last,
    truncated,
    prefill,
    prefix,
    startToken,
    endToken,
    reachesPromptEnd,
    hasActiveCompute,
    hasTransfer,
  }
}

// 1. 一套实例占用 TP × PCP 张卡。DCP 和 SP 复用现有卡。
// 两端使用相同模型。分离时各自配置并行度和 KV 的 interleave size。
export function stages(config: Config): Stage[] {
  const { tp, pcp, dcp, qHeads, kvHeads, interleave, model } = config
  const blockSize = config.blockSize ?? interleave
  const decodeBlockSize = config.decodeBlockSize ?? config.decodeInterleave
  const layers = Math.max(1, Math.min(3, Math.round(config.layers || 1)))
  const plan = promptPlan(config)
  const shared = { qHeads, kvHeads, plan, corpus:config.corpus, vocabSize:config.vocabSize, model, layers, dims: dimensions(config) }
  const prefill: Stage = { ...shared, tokens:plan.prefill, sp: config.sp && tp > 1, tp, pcp, dcp, blockSize, interleave, side: config.split ? 'P' : 'R', hisparse: config.hisparse }
  if (!config.split) return [prefill]
  const decode: Stage = {
    ...shared, tokens:plan.prefix, sp: config.decodeSP && config.decodeTP > 1, side: 'D', tp: config.decodeTP, pcp: config.decodePCP,
    dcp: config.decodeDCP, blockSize: decodeBlockSize, interleave: config.decodeInterleave, hisparse: config.hisparse,
  }
  return [prefill, decode]
}

// 逐卡图同时展示 D 首次前向与下一步。明细每次只展开一次前向。
export function stepAt(stage: Stage, position: number): Stage {
  if (stage.side === 'D' && position === stage.plan.prompt) return { ...stage, tokens:position }
  return stage
}

export function inputStage([prefill, decode]: Stage[], position: number) {
  if (!decode) return prefill
  const { prompt, prefix, last, reachesPromptEnd } = decode.plan
  if (position === prompt) return stepAt(decode, position)
  if (reachesPromptEnd && prefix < prompt && position === last) return decode
  return prefill
}

export function hasInput(stage: Stage, position: number) {
  const { startToken, prefill, prefix, prompt, last, reachesPromptEnd } = stage.plan
  if (stage.side === 'P') return position >= startToken && position < prefill
  if (stage.side === 'D') {
    if (position === prompt) return reachesPromptEnd
    return reachesPromptEnd && prefix < prompt && position === last
  }
  if (position === prompt) return reachesPromptEnd
  return position >= startToken && position < prefill
}

// 选 GQA 时，从 Q 头数的真因数中选一个能在两端均分或复制的 KV 头数。
export function gqaHeads(config: Config) {
  const n = config.qHeads
  if (!Number.isInteger(n) || n > maxInput) return 2
  const sides = stages(config)
  for (let i = 2; i * i <= n; i++) {
    if (n % i !== 0) continue
    for (const kv of [i, n / i]) {
      if (sides.every(s => s.tp % kv === 0 || kv % s.tp === 0)) return kv
    }
  }
  return 2 // 无可用分组时保留示例值，由 validate 解释约束。
}

// 本图只画等宽头切分，同一 dcp_group 内的卡必须拥有相同的 KV 头范围。
// 这是一项布局检查。具体后端的支持边界另由 backendNotes 标注。
export function validate(config: Config) {
  if (!Number.isInteger(config.vocabSize) || config.vocabSize < minVocabSize || config.vocabSize > limits.vocabSize) {
    return `词表大小应为 ${minVocabSize} 到 ${limits.vocabSize} 之间的整数。全文中的不同字、标点和换行符各占一个 ID。`
  }
  const dimKeys: (keyof typeof defaultDims)[] = config.model === 'mla' ? ['hidden', 'qRank', 'kvRank', 'nope', 'rope', 'valueDim']
    : ['hidden', 'headDim', 'valueDim']
  for (const key of dimKeys) {
    const d = config[key] ?? defaultDims[key]
    if (!Number.isInteger(d) || d < 1 || d > limits[key]) {
      const labels = {hidden:'Hidden size', qRank:'Q 压缩维度', kvRank:'KV 压缩维度', nope:'QK NoPE',
        rope:'QK RoPE', valueDim:'V 每头维度', headDim:'QK 每头维度'}
      return labels[key] + ' 应为 1 到 ' + limits[key] + ' 之间的整数。'
    }
  }
  if (
    config.hisparseLayers !== undefined &&
    (!Number.isInteger(config.hisparseLayers) || config.hisparseLayers < 1 || config.hisparseLayers > limits.hisparseLayers)
  ) {
    return `HiSparse Layers 应为 1 到 ${limits.hisparseLayers} 之间的整数。`
  }
  if (
    config.hisparseGpuSpareBlocks !== undefined &&
    (!Number.isInteger(config.hisparseGpuSpareBlocks) || config.hisparseGpuSpareBlocks < 0 || config.hisparseGpuSpareBlocks > limits.hisparseGpuSpareBlocks)
  ) {
    return `BlockPool 留存/晋升非尾页数应为 0 到 ${limits.hisparseGpuSpareBlocks} 之间的整数。`
  }
  if (
    config.hisparseHostPrefixBlocks !== undefined &&
    (!Number.isInteger(config.hisparseHostPrefixBlocks) || config.hisparseHostPrefixBlocks < 0 || config.hisparseHostPrefixBlocks > limits.hisparseHostPrefixBlocks)
  ) {
    return `Host 前缀命中块数应为 0 到 ${limits.hisparseHostPrefixBlocks} 之间的整数。`
  }
  if (
    config.hisparseTopK !== undefined &&
    (!Number.isInteger(config.hisparseTopK) || config.hisparseTopK < 1 || config.hisparseTopK > limits.hisparseTopK)
  ) {
    return `稀疏 Top-K (index_topk) 应为 1 到 ${limits.hisparseTopK} 之间的整数。`
  }
  if (
    config.hisparseHotCapacity !== undefined &&
    (!Number.isInteger(config.hisparseHotCapacity) || config.hisparseHotCapacity < 2 || config.hisparseHotCapacity > limits.hisparseHotCapacity)
  ) {
    return `Hot 槽位容量 C 应为 2 到 ${limits.hisparseHotCapacity} 之间的整数。`
  }
  if (
    config.hisparseTopK !== undefined &&
    config.hisparseHotCapacity !== undefined &&
    config.hisparseHotCapacity < config.hisparseTopK
  ) {
    return `HiSparse 要求 Hot 容量 C（${config.hisparseHotCapacity}）≥ 稀疏 Top-K（${config.hisparseTopK}）（vLLM runtime.py: device_buffer_size >= max_decode_query_len * index_topk，默认 (max_query_len+1)*K）。`
  }
  if (
    config.csaCompressRatio !== undefined &&
    (!Number.isInteger(config.csaCompressRatio) || config.csaCompressRatio < 2 || config.csaCompressRatio > limits.csaCompressRatio)
  ) {
    return `CSA 压缩比 r 应为 2 到 ${limits.csaCompressRatio} 之间的整数。`
  }
  if (
    config.csaTopK !== undefined &&
    (!Number.isInteger(config.csaTopK) || config.csaTopK < 1 || config.csaTopK > limits.csaTopK)
  ) {
    return `CSA 稀疏 Top-K 应为 1 到 ${limits.csaTopK} 之间的整数。`
  }
  for (const stage of stages(config)) {
    const { tp, pcp, dcp, qHeads, kvHeads, model } = stage
    const side = { P: 'Prefill 端', D: 'Decode 端', R: '混部实例' }[stage.side]
    for (const key of ['qHeads','kvHeads','tokens','tp','pcp','dcp','blockSize','interleave'] as const) {
      const n = key === 'tokens' ? config.tokens : stage[key]
      const max = key === 'interleave' || key === 'blockSize' ? maxInput : key === 'tokens' ? corpusLength(config.corpus) : limits[key]
      if (!Number.isInteger(n) || n < 1 || n > max) {
        const label = {qHeads:'Q heads',kvHeads:'KV heads',tokens:'Num Tokens',blockSize:'block_size',interleave:'cp_kv_cache_interleave_size',tp:'TP',pcp:'PCP',dcp:'DCP'}[key]
        return side + '的 ' + label + ' 应为 1 到 ' + max + ' 之间的整数。'
      }
    }
    if (dcp > 1 && (stage.blockSize < stage.interleave || stage.blockSize % stage.interleave !== 0)) {
      return `${side} 的 block_size（${stage.blockSize}）必须 ≥ cp_kv_cache_interleave_size（${stage.interleave}）且能被其整除（vLLM VllmConfig.validate_block_size）。`
    }
    if (model === 'mla' && kvHeads !== 1) return 'MLA 的主 KV 使用一条共享潜向量。'
    if (model === 'mha' && kvHeads !== qHeads) return 'MHA 要求 KV heads 和 Q heads 相等。'
    if (model === 'mqa' && kvHeads !== 1) return 'MQA 的全部 Q 头共享一组 K/V。'
    if (model === 'gqa' && !(1 < kvHeads && kvHeads < qHeads && qHeads % kvHeads === 0)) {
      return 'GQA 要求 1 < KV heads < Q heads，且 Q heads 能被 KV heads 整除。'
    }
    if (qHeads % kvHeads !== 0) return 'Q heads 要能被 KV heads 整除，才能均匀分组。'
    if (qHeads % tp !== 0) return side + ' 的 TP 必须整除 Q heads。'
    if (tp % kvHeads !== 0 && kvHeads % tp !== 0) {
      return side + ' 的 TP 和 KV heads 中，较大的值需要能被较小的值整除。'
    }
    if (pcp === 1 && tp % dcp !== 0) {
      return side + ' 的 PCP = 1，DCP 必须整除 TP。'
    }
    if (pcp > 1 && ![1, pcp, pcp * tp].includes(dcp)) {
      const sizes = [...new Set([1, pcp, pcp * tp])]
      return side + ' 的 PCP > 1，可选择的 DCP 为 ' + sizes.join('、') + '。'
    }
    const tpPerGroup = dcp > pcp ? dcp / pcp : 1
    const tpCopies = kvCopiesInTP(stage)
    if (tpCopies % tpPerGroup !== 0) {
      if (tpCopies === 1) {
        return `${side}：DCP 必须在持有相同 KV 头的副本卡之间切 token。当前 KV heads=${kvHeads}，TP=${tp}，不存在两张卡拿到相同的 KV 头，没有冗余副本，无法切 DCP！`
      }
      return `${side}：DCP 必须在持有相同 KV 头的副本卡之间切 token。当前 KV heads=${kvHeads}，TP=${tp}，每个 KV 头在 TP 内只有 ${tpCopies} 份副本，无法跨 ${tpPerGroup} 张 TP 卡切 DCP！`
    }
  }
  if (!Number.isInteger(config.dp) || config.dp < 1 || config.dp > limits.dp) {
    return `${config.split ? 'Prefill 端' : '混部实例'}的 DP 应为 1 到 ${limits.dp} 之间的整数。`
  }
  if (config.split && (!Number.isInteger(config.decodeDP) || config.decodeDP < 1 || config.decodeDP > limits.dp)) {
    return `Decode 端的 DP 应为 1 到 ${limits.dp} 之间的整数。`
  }
  if (!Number.isInteger(config.reqStartToken) || config.reqStartToken < 0 || config.reqStartToken > config.tokens) {
    return `req.start_token 应为 0 到 ${config.tokens}（Num Tokens）之间的整数。`
  }
  if (!Number.isInteger(config.reqEndToken) || config.reqEndToken < 0 || config.reqEndToken > config.tokens) {
    return `req.end_token 应为 0 到 ${config.tokens}（Num Tokens）之间的整数。`
  }
  if (config.reqStartToken > config.reqEndToken) {
    return `req.start_token（${config.reqStartToken}）不能大于 req.end_token（${config.reqEndToken}）。`
  }
  if (config.hisparse) {
    if (!config.split) {
      return 'Decode HiSparse 需要开启 P/D 分离（仅在 Decode 端启用 HiSparse）。'
    }
    if (config.model !== 'mla') {
      return '当前 Decode HiSparse P/D 演示仅支持 MLA / SFA 模型。'
    }
    if (config.decodePCP !== 1 || config.decodeDCP !== 1) {
      return 'Decode HiSparse 要求 Decode 端 PP=1、PCP=1、DCP=1（对应 Decode 单一 Host Source 页序列）。'
    }
    if (config.layerwise && config.decodeTP !== config.tp) {
      return `Layerwise Push + HiSparse 要求 Prefill 与 Decode 的 TP 相等（当前 P TP=${config.tp}，D TP=${config.decodeTP}；若需不等 TP 请切至 MemFabric Pull）。`
    }
    if (config.decodeInterleave !== config.interleave) {
      return `HiSparse P/D 传输要求两端 interleave size（cp_kv_cache_interleave_size）一致（当前 P=${config.interleave}，D=${config.decodeInterleave}）。`
    }
  }
  return ''
}

export function backendNotes(config: Config) {
  if (config.model !== 'mla' && stages(config).some(s => s.dcp > 1)) {
    return '仅作数学推演。当前 vLLM-Ascend 的 MHA、GQA 和 MQA 路径要求 DCP = 1。'
  }
  return ''
}

export function rankId(p: number, t: number, tp: number) {
  return p * tp + t
}

// 先按 PCP 列构组，再按全局 rank 排序确定组内编号。
// 全网格的组内顺序是 0, 1, …, TP×PCP−1，和遍历列的顺序不同。
export function dcpCoordinate({ tp, pcp, dcp }: Stage, p: number, t: number) {
  const rank = rankId(p, t, tp)
  if (dcp === 1) return { group: rank, shard: 0 }
  if (pcp === 1) return { group: Math.floor(t / dcp), shard: t % dcp }
  if (dcp === pcp) return { group: t, shard: p }
  return { group: 0, shard: rank }
}

// 同一 tp_rank 跨 pcp_group 构组时，相邻成员相隔 TP 张卡。其余情况按连续 rank 构组。
export function dcpMembers({ tp, pcp, dcp }: Stage, { id, shard }: Rank) {
  const step = pcp > 1 && dcp === pcp ? tp : 1
  return rankSeries(id - shard * step, step, dcp)
}

// Decode 做局部 Attention 时所需的 Q 头。不同 pcp_rank 已有相同的头，只汇集不同 tp_rank。
// 对应 common_cp.py 的 _dcp_all_gather_fragments。合并后回到本卡的 TP 头范围。
export function decodeAttentionHeads({ tp, pcp, dcp, qHeads }: Stage, t: number): Range {
  const distinctTP = Math.max(1, dcp / pcp)
  const firstTP = Math.floor(t / distinctTP) * distinctTP
  const width = qHeads / tp
  return [firstTP * width, (firstTP + distinctTP) * width]
}

// 固定 pcp_rank 的一行是 tp_group，固定 tp_rank 的一列是 pcp_group。
// DCP 跨整个网格时，先在行内交换不同头，再在列内收齐其余 PCP 行的贡献。
export function attentionGroups(stage: Stage, rank: Rank) {
  const { tp, pcp, dcp } = stage
  const row = rankSeries(rank.p * tp, 1, tp)
  const column = rankSeries(rank.t, tp, pcp)
  const shards = dcpMembers(stage, rank)
  const exchange = dcp > pcp ? (pcp === 1 ? shards : row) : null
  const gather = dcp > 1 && pcp > 1 ? column : null
  return { row, column, shards, exchange, gather }
}

// 2. 等宽头切分。若 TP 比头多，连续的若干 TP rank 各持有同一个完整头。
// 输入 heads = Q 头数时，已保证 heads 能被 TP 整除。
export function headRange(heads: number, tp: number, t: number): Range {
  if (heads >= tp) {
    const width = heads / tp
    return [t * width, (t + 1) * width]
  }
  const replicas = tp / heads
  const head = Math.floor(t / replicas)
  return [head, head + 1]
}

// 逆映射：给定一个头，找出所有持有它的 tp_rank。
export function headOwners(head: number, heads: number, tp: number): Range {
  if (heads >= tp) {
    const t = Math.floor(head / (heads / tp))
    return [t, t + 1]
  }
  const width = tp / heads
  return [head * width, (head + 1) * width]
}

export function kvHeadForQuery(q: number, qHeads: number, kvHeads: number) {
  return Math.floor(q / (qHeads / kvHeads))
}

// 同一 tp_group 中，每个 KV 头由几张卡持有。
export function kvCopiesInTP({ tp, kvHeads }: Stage) {
  return Math.max(1, tp / kvHeads)
}

// 以 Y = XW 为矩阵书写约定。输出维度切列，输入维度切行。
// MLA 的两个 A 投影属于同一个 fused_qkv_a_proj。此处按逻辑输出分别画出。
// mla_v1.py 加载本地 kv_b_proj 后，按头拆出 W_UK_T 和 W_UV。
// 这里关闭 dcp_q_replicate，两个三维张量均只持有本地 Q 头。
export function projectionWeights(stage: Stage, t: number): Weight[] {
  const { tp, qHeads, kvHeads, model } = stage
  const q = headRange(qHeads, tp, t)
  const kv = headRange(kvHeads, tp, t)
  const d = stage.dims
  const local = weightShapes(d, q[1] - q[0], kv[1] - kv[0])
  const global = weightShapes(d, qHeads, kvHeads)
  const part = (name: WeightName, axis: Weight["axis"], range: Range, total: number): Weight => ({
    name, axis, range, total, shape: local[name], globalShape: global[name],
  })
  const output = part('W_O', 'row', q, qHeads)
  if (model === 'mla') {
    return [
      part('W_QA', 'full', [0, 1], 1),
      part('W_KVA', 'full', [0, 1], 1),
      part('W_QB', 'column', q, qHeads),
      { ...part('W_KVB', 'column', q, qHeads), phase: 'P' },
      { ...part('W_UK_T', 'head', q, qHeads), phase: 'D' },
      { ...part('W_UV', 'head', q, qHeads), phase: 'D' },
      output,
    ]
  }
  return [
    part('W_Q', 'column', q, qHeads),
    part('W_K', 'column', kv, kvHeads),
    part('W_V', 'column', kv, kvHeads),
    output,
  ]
}

// 3. 单个新请求一次做完 Prefill，没有前缀命中。对照本地
// vllm_ascend/worker/v2/pcp_manager.py 的 replicated_requests 和 _iter_rank_chunks。
export function prefillPlan(n: number, pcp: number, dcp: number) {
  const width = Math.ceil(n / (2 * pcp))
  if (pcp === 1) return { kind: 'all', width }
  if (dcp > 1 && n < 3 * pcp && n !== 2 * pcp) return { kind: 'replicate', width }
  const lastChunkEmpty = (2 * pcp - 1) * width >= n
  return { kind: dcp > 1 && lastChunkEmpty ? 'balance' : 'pair', width }
}

export function prefillRanges(n: number, pcp: number, dcp: number, p: number): Range[] {
  const { kind, width } = prefillPlan(n, pcp, dcp)
  if (kind === 'all' || kind === 'replicate') return [[0, n]]

  const headStart = p * width
  const headEnd = Math.min(n, headStart + width)
  const tailIndex = pcp - 1 - p
  let tailStart = (pcp + tailIndex) * width
  let tailEnd = Math.min(n, tailStart + width)

  // 固定宽度会留下空尾块时，PCP + DCP 保持头块宽度，均分剩余的行。
  if (kind === 'balance') {
    const cut = pcp * width
    const tailWidth = Math.floor((n - cut) / pcp)
    const extra = (n - cut) % pcp
    tailStart = cut + tailIndex * tailWidth + Math.min(tailIndex, extra)
    tailEnd = tailStart + tailWidth + Number(tailIndex < extra)
  }
  const ranges: Range[] = [[headStart, headEnd], [tailStart, tailEnd]]
  return ranges.filter(([a, b]) => b > a)
}

// prefillRanges 的逆映射。用区间表示短请求的所有副本，避免枚举全部 rank。
export function prefillOwners(n: number, pcp: number, dcp: number, token: number): Range {
  const { kind, width } = prefillPlan(n, pcp, dcp)
  if (kind === 'replicate' || kind === 'all') return [0, pcp]
  const chunk = Math.floor(token / width)
  if (chunk < pcp) return [chunk, chunk + 1]
  let tailIndex = chunk - pcp
  if (kind === 'balance') {
    const remaining = n - pcp * width
    const small = Math.floor(remaining / pcp)
    const extra = remaining % pcp
    const offset = token - pcp * width
    const bigEnd = extra * (small + 1)
    tailIndex = offset < bigEnd
      ? Math.floor(offset / (small + 1))
      : extra + Math.floor((offset - bigEnd) / small)
  }
  return [pcp - 1 - tailIndex, pcp - tailIndex]
}

// 区间版 PCP 切分：仅对本轮活跃计算区间 [start, end) 做首尾均衡分块（跳过 [0, start) 前置缓存）。
export function prefillWindowRanges(start: number, end: number, pcp: number, dcp: number, p: number): Range[] {
  const n = end - start
  if (n <= 0) return []
  return prefillRanges(n, pcp, dcp, p).map(([a, b]) => [a + start, b + start] as Range)
}

export function prefillWindowOwners(start: number, end: number, pcp: number, dcp: number, token: number): Range {
  const n = end - start
  if (n <= 0 || token < start || token >= end) return [0, 0]
  return prefillOwners(n, pcp, dcp, token - start)
}

// 4. interleave size 以 token 为单位。local 是紧凑的本地逻辑行号，物理地址还需要块表。
export function cachePosition(token: number, dcp: number, interleave: number) {
  const stripe = Math.floor(token / interleave)
  const shard = stripe % dcp
  const local = Math.floor(stripe / dcp) * interleave + token % interleave
  return { stripe, shard, local }
}

// 求 dcp_rank = shard 在前 n 行里持有多少行。避免为长序列创建逐 token 数组。
export function cacheRows(n: number, dcp: number, interleave: number, shard: number) {
  const stripes = Math.floor(n / interleave)
  const fullRounds = Math.floor(stripes / dcp)
  const leftover = stripes % dcp
  const whole = fullRounds + Number(shard < leftover)
  return whole * interleave + (shard === leftover ? n % interleave : 0)
}

// 指定 dcp_rank 的第 i 个连续区间。只按需取样，长序列也无需生成逐行列表。
export function shardRanges(stage: Stage, shard: number, end: number) {
  const { dcp, interleave } = stage
  const width = dcp === 1 ? end : interleave
  const rows = cacheRows(end, dcp, interleave, shard)
  const count = rows ? Math.ceil(rows / width) : 0
  return {
    rows, count,
    at: (i: number): Range => {
      const start = (i * dcp + shard) * width
      return [start, Math.min(end, start + width)]
    },
  }
}

// 对某个固定 KV 头和位置，先算 TP 上的头副本，再乘 PCP，最后除以 DCP。
export function copiesPerKV(stage: Stage) {
  return kvCopiesInTP(stage) * stage.pcp / stage.dcp
}

// 5. 混部时，PCP-only 取批内第一个 Decode 请求，由 p=0 投影，
//    之后各 PCP 副本同步写 KV。启用 DCP 时每个 PCP 行都执行 Decode。
export function projectsNext(stage: Stage, p: number) {
  return stage.side !== 'P' && (stage.dcp > 1 || p === 0)
}

export function rankLayout(stage: Stage, id: number) {
  const { tp, pcp, dcp, tokens, interleave, qHeads, kvHeads, side, plan } = stage
  const p = Math.floor(id / tp)
  const t = id % tp
  const { group, shard } = dcpCoordinate(stage, p, t)
  const ranges = side === 'D' ? [] : prefillWindowRanges(plan.startToken, tokens, pcp, dcp, p)
  return {
    id, p, t, group, shard, ranges,
    q: headRange(qHeads, tp, t),
    kv: headRange(kvHeads, tp, t),
    weights: projectionWeights(stage, t),
    projected: ranges.reduce((total, [lo, hi]) => total + hi - lo, 0),
    cached: cacheRows(tokens, dcp, interleave, shard),
    projectNext: projectsNext(stage, p),
    cacheNext: side !== 'P' && cachePosition(tokens, dcp, interleave).shard === shard,
  }
}

// 区间 [start,end) 上实际命中的 token 数。图上的每格都调用同一计算。
export function countInRange(stage: Stage, rank: Rank, start: number, end: number, isCache: boolean) {
  if (isCache) {
    const { dcp, interleave } = stage
    return cacheRows(end, dcp, interleave, rank.shard)
      - cacheRows(start, dcp, interleave, rank.shard)
  }
  return rank.ranges.reduce((sum, [a, b]) =>
    sum + Math.max(0, Math.min(b, end) - Math.max(a, start)), 0)
}

// 6. 用等差数列表示持有者。给任意大配置也可以在常量时间内统计或按需取样。
export function rankSeries(first: number, step: number, count: number) {
  return { count, at: (i: number) => first + step * i }
}

// 选定 PCP 行区间和 TP 列区间，得到一个矩形内的所有 rank。
export function rectangleRanks([p0, p1]: Range, [t0, t1]: Range, tp: number) {
  const width = t1 - t0
  return {
    count: (p1 - p0) * width,
    at: (i: number) => rankId(p0 + Math.floor(i / width), t0 + i % width, tp),
  }
}

export function cacheOwners(stage: Stage, token: number, kvHead: number) {
  const { pcp, tp, dcp, interleave, kvHeads } = stage
  const [lo, hi] = headOwners(kvHead, kvHeads, tp)
  const { shard } = cachePosition(token, dcp, interleave)
  if (dcp === 1) return rectangleRanks([0, pcp], [lo, hi], tp)
  if (pcp === 1) return rankSeries(lo + shard, dcp, (hi - lo) / dcp)
  if (dcp === pcp) return rectangleRanks([shard, shard + 1], [lo, hi], tp)
  return rankSeries(shard, 1, 1)
}

// 计算某位置的 pcp_rank 区间。调用方选择当前参与计算的 P、D 或混部实例。
export function projectionRows({ tokens, pcp, dcp, plan }: Stage, token:number): Range {
  if (token < tokens) {
    if (token < plan.startToken) return [0, 0]
    return prefillWindowOwners(plan.startToken, tokens, pcp, dcp, token)
  }
  return [0, dcp > 1 ? pcp : 1]
}

export function trace(stage: Stage, token: number, qHead: number) {
  const { tp, dcp, qHeads, kvHeads, tokens, interleave } = stage
  const kvHead = kvHeadForQuery(qHead, qHeads, kvHeads)
  const qTP = headOwners(qHead, qHeads, tp)
  const kvTP = headOwners(kvHead, kvHeads, tp)
  const prompt = token < tokens
  const rows = projectionRows(stage,token)
  const computedHere = prompt ? stage.side !== 'D' : stage.side !== 'P'
  return {
    kvHead,
    qRanks: rectangleRanks(computedHere ? rows : [0, 0], qTP, tp),
    kvRanks: rectangleRanks(computedHere ? rows : [0, 0], kvTP, tp),
    cacheRanks: !prompt && stage.side === 'P'
      ? rankSeries(0, 1, 0) : cacheOwners(stage, token, kvHead),
    position: cachePosition(token, dcp, interleave),
  }
}
