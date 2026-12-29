import {
  cacheOwners,
  cachePosition,
  hasInput,
  prefillPlan,
  prefillWindowOwners,
  prefillWindowRanges,
  type Rank,
  type Side,
  type Stage,
  type WeightName,
} from '../core/layout.ts'
import type { TokenInput } from '../core/tokens.ts'
import { ownerText, rangeText, sequence, tokenLabel, within } from '../format.ts'
import { embeddingOwner } from './embedding.ts'
import { poolStoreSummary } from './kvPool.ts'
import {
  allDcpStripeBounds,
  formatSelectedPages,
  hisparseSummary,
  hisparseTopKPages,
} from './hisparse.ts'
import { buildStepFlights, isDcpTempPrefixPos } from './forwardFlights.ts'
import type {
  CellPhase,
  DomainTracks,
  EmbedLayoutMode,
  ForwardStep,
  HostStepState,
  PoolStepState,
  RankTrackKind,
  StageStepState,
  StepPhase,
} from './forwardTypes.ts'

export { buildStepFlights, isDcpTempPrefixPos }
export {
  cacheTrackName,
  hostTrackName,
  isCacheTrack,
  isHostTrack,
  isPoolTrack,
  layerIndexOfTrack,
  poolTrackName,
} from './forwardTypes.ts'
export type {
  BlockFlight,
  CellPhase,
  CommOpKind,
  DomainTracks,
  EmbedLayoutMode,
  FlightSide,
  ForwardStep,
  HostStepState,
  InPlaceOpAnnotation,
  LayerCacheTrack,
  LayerHostTrack,
  LayerPoolTrack,
  PoolStepState,
  ProducedToken,
  RankTrackKind,
  StageStepState,
  StepCommOp,
  StepPhase,
  TrackKind,
} from './forwardTypes.ts'

const emptyDomain: DomainTracks = {
  embed: 'empty',
  x0: 'empty',
  x: 'empty',
  q: 'empty',
  kv: 'empty',
  cache: 'empty',
  o: 'empty',
  y: 'empty',
}

function domain(overrides: Partial<DomainTracks>): DomainTracks {
  const layerCaches = overrides.layerCaches ? overrides.layerCaches.slice() : undefined
  const cache = overrides.cache ?? layerCaches?.[0] ?? 'empty'
  return { ...emptyDomain, ...overrides, cache, layerCaches }
}

function emptyStage(): StageStepState {
  return {
    prefill: emptyDomain,
    replay: emptyDomain,
    decode: emptyDomain,
    activeWeights: [],
    embedActive: false,
  }
}

function stageState(overrides: Partial<StageStepState>): StageStepState {
  return { ...emptyStage(), ...overrides }
}

function clonePools(arr: PoolStepState[] | undefined): PoolStepState[] | undefined {
  return arr ? arr.map(p => ({ ...p })) : undefined
}

function cloneHosts(arr: HostStepState[] | undefined): HostStepState[] | undefined {
  return arr ? arr.map(h => ({ ...h, fetchingPositions: h.fetchingPositions?.slice() })) : undefined
}

function layerArr(n: number, fill: CellPhase): CellPhase[] {
  return sequence(n, () => fill)
}

function withLayer(arr: CellPhase[], idx: number, phase: CellPhase): CellPhase[] {
  const copy = arr.slice()
  copy[idx] = phase
  return copy
}

function qkvWeights(s: Stage): WeightName[] {
  return s.model === 'mla' ? ['W_QA', 'W_KVA', 'W_QB'] : ['W_Q', 'W_K', 'W_V']
}

function prefillAttnWeights(s: Stage): WeightName[] {
  return s.model === 'mla' ? ['W_KVB'] : []
}

function pcpPartitionShort(s: Stage): string {
  const { startToken, prefill } = s.plan
  const n = prefill - startToken
  if (n <= 0) return `无新增计算（已缓存 ${rangeText([0, startToken])}）`
  const plan = prefillPlan(n, s.pcp, s.dcp)
  if (plan.kind === 'all') return `处理位置 ${rangeText([startToken, prefill])}`
  if (plan.kind === 'replicate') return `各 pcp_rank 复制计算 ${rangeText([startToken, prefill])}`
  const parts = sequence(s.pcp, p => `pcp_rank ${p}：${tokenLabel(prefillWindowRanges(startToken, prefill, s.pcp, s.dcp, p)) || '空'}`)
  return parts.length <= 3 ? parts.join('，') : `${s.pcp} 个 pcp_rank 首尾配对（${parts[0]} …）`
}

function targetCacheRanksText(s: Stage, pos: number): string {
  const { shard } = cachePosition(pos, s.dcp, s.interleave)
  if (s.model === 'mla') {
    const owners = cacheOwners(s, pos, 0)
    const names = owners.count <= 4 ? ownerText(owners, s.side) : `${s.side}${owners.at(0)} 等 ${owners.count} 卡`
    return s.dcp > 1 ? `写入 dcp_rank ${shard}（${names}）` : `写入 ${names}`
  }
  return s.dcp > 1 ? `写入 dcp_rank ${shard}` : '写入对应 KV 头所在卡'
}

type StageBuilder = (
  dom: DomainTracks,
  extra?: { activeWeights?: WeightName[]; embedActive?: boolean; readingHistoryLayer?: number },
) => Partial<Record<Side, StageStepState>>

interface EmbedStepOpts {
  prefix: string
  stage: Stage
  domainKind: 'prefill' | 'replay' | 'decode'
  phase: StepPhase
  phaseLabel: string
  titlePrefix: string
  embedDesc: string
  rsDescTwoStep: string
  rsDescSingle: string
  normDesc: string
  spDesc: string
  buildStages: StageBuilder
  poolLayers?: PoolStepState[]
  layerCount: number
  handoff: ForwardStep['handoff']
  nextTokenReady: boolean
  focusPos?: number
}

/** Shared step builder for Embedding lookup -> PCP ReduceScatter -> TP AllReduce -> RMSNorm -> SP AllGather. */
function pushEmbedAndNormSteps(steps: ForwardStep[], o: EmbedStepOpts) {
  const { stage } = o
  const base = {
    phase: o.phase,
    phaseLabel: o.phaseLabel,
    layerCount: o.layerCount,
    pool: o.poolLayers?.[0],
    poolLayers: clonePools(o.poolLayers),
    handoff: o.handoff,
    nextTokenReady: o.nextTokenReady,
    justSampledNext: false,
    focusPos: o.focusPos,
  }

  const sep = o.titlePrefix ? `${o.titlePrefix} · ` : ''
  steps.push({
    ...base,
    id: `${o.prefix}-embed`,
    title: `${sep}Embedding 查表`,
    description: o.embedDesc,
    stages: o.buildStages(domain({ embed: 'active' }), { embedActive: true }),
  })

  if (stage.pcp > 1) {
    steps.push({
      ...base,
      id: `${o.prefix}-embed-rs`,
      title: `${sep}PCP ReduceScatter${o.domainKind === 'prefill' ? '（Embedding 分回各 pcp_rank）' : ''}`,
      description: stage.tp > 1 ? o.rsDescTwoStep : o.rsDescSingle,
      stages: o.buildStages(domain({ embed: 'resident', embedLayout: 'pcp-scattered' })),
      commOp: { kind: 'pcp-reducescatter-embed', side: stage.side, domain: o.domainKind, label: 'PCP ReduceScatter' },
    })
  }

  if (stage.tp > 1) {
    steps.push({
      ...base,
      id: `${o.prefix}-embed-ar`,
      title: `${sep}TP AllReduce（${o.domainKind === 'prefill' ? '补齐完整 Embedding' : '补齐 Embedding'}）`,
      description:
        o.domainKind === 'prefill'
          ? 'Vocab Parallel 利用 E[id] 与其余 tp_rank 0 向量求和的固定 AllReduce 实现静态图捕获，同 tp_group 各卡均拿到完整青色词向量。'
          : 'Vocab Parallel 利用 E[id] 与 0 向量求和的固定 AllReduce 实现静态图捕获，同 tp_group 各卡均拿到完整青色词向量。',
      stages: o.buildStages(domain({ embed: 'reducing', embedLayout: 'pcp-row' })),
      commOp: { kind: 'tp-allreduce-embed', side: stage.side, domain: o.domainKind, label: 'TP AllReduce' },
    })
  }

  steps.push({
    ...base,
    id: o.domainKind === 'replay' ? `${o.prefix}-x` : `${o.prefix}-x-norm`,
    title: `${sep}${o.domainKind === 'prefill' ? '首层 RMSNorm' : 'RMSNorm'} → 输入 X`,
    description: o.normDesc,
    stages: o.buildStages(
      domain({ embed: 'released', x0: stage.sp ? 'active' : 'empty', x: stage.sp ? 'in-place' : 'active' }),
    ),
    inPlaceOp: stage.sp
      ? {
          side: stage.side,
          domain: o.domainKind,
          track: 'x',
          formula: "X' = RMSNorm(X₀)",
          tag: 'SP',
          color: 'var(--x)',
        }
      : undefined,
  })

  if (stage.sp) {
    steps.push({
      ...base,
      id: `${o.prefix}-sp-gather`,
      title: `${sep}TP AllGather（仅开启 SP 执行，SP 复用 tp_group）`,
      description: `仅开启 SP 执行，SP 复用 tp_group：${o.spDesc}`,
      stages: o.buildStages(domain({ embed: 'released', x0: 'resident', x: 'receiving', spExpanded: true })),
      commOp: { kind: 'tp-allgather-sp', side: stage.side, domain: o.domainKind, label: 'TP AllGather (仅 SP · 复用 tp_group)' },
    })
  }
}

interface OutputStepOpts {
  id: string
  stage: Stage
  domainKind: 'prefill' | 'replay' | 'decode'
  phase: StepPhase
  phaseLabel: string
  layer: number
  layerCount: number
  layerCaches: CellPhase[]
  titleTp: string
  titleSingle: string
  descSp: string
  descAr: string
  descSingle: string
  buildStages: StageBuilder
  poolLayers?: PoolStepState[]
  handoff: ForwardStep['handoff']
  nextTokenReady: boolean
  justSampledNext?: boolean
  producedToken?: ForwardStep['producedToken']
  focusPos?: number
}

/** Shared step builder for output projection W_O + optional TP ReduceScatter (SP) / TP AllReduce -> Y. */
function pushOutputProjectionStep(steps: ForwardStep[], o: OutputStepOpts) {
  const { stage } = o
  const isTp = stage.tp > 1
  steps.push({
    id: o.id,
    phase: o.phase,
    phaseLabel: o.phaseLabel,
    layer: o.layer,
    layerCount: o.layerCount,
    title: isTp ? o.titleTp : o.titleSingle,
    description: isTp ? (stage.sp ? o.descSp : o.descAr) : o.descSingle,
    stages: o.buildStages(
      domain({
        embed: 'released',
        x0: stage.sp ? 'released' : 'empty',
        x: 'released',
        q: 'released',
        kv: 'released',
        layerCaches: o.layerCaches,
        o: 'released',
        y: isTp ? 'reducing' : 'active',
        yExpanded: stage.sp,
      }),
      { activeWeights: ['W_O'] },
    ),
    pool: o.poolLayers?.[0],
    poolLayers: clonePools(o.poolLayers),
    commOp: isTp
      ? {
          kind: stage.sp ? 'tp-reducescatter-y' : 'tp-allreduce-y',
          side: stage.side,
          domain: o.domainKind,
          label: stage.sp ? 'TP ReduceScatter (仅 SP · 复用 tp_group)' : 'TP AllReduce',
        }
      : undefined,
    handoff: o.handoff,
    nextTokenReady: o.nextTokenReady,
    justSampledNext: Boolean(o.justSampledNext),
    producedToken: o.producedToken,
    focusPos: o.focusPos,
  })
}

interface SpZoneOpts {
  idPrefix: string
  stage: Stage
  domainKind: 'prefill' | 'replay' | 'decode'
  phase: StepPhase
  phaseLabel: string
  layer: number
  layerCount: number
  isLastLayer: boolean
  layerCaches: CellPhase[]
  titlePrefix: string
  buildStages: StageBuilder
  poolLayers?: PoolStepState[]
  handoff: ForwardStep['handoff']
  nextTokenReady: boolean
  unlockOnExit?: boolean
  producedTokenOnExit?: ForwardStep['producedToken']
  exitSampleSuffix?: string
  focusPos?: number
}

/**
 * Push dedicated SP-zone operator steps right after `W_O + TP ReduceScatter (SP) -> Y`:
 * 1) `SP · Residual + Post-Attn RMSNorm` (`Y' = RMSNorm(Y + Res)`, in-place on S/TP shard, 0 TP comm)
 * 2) `SP · MoE / FFN` (`Y'' = MoE(Y')` or `FFN(Y')`, in-place on S/TP shard, 0 TP comm)
 * 3) On final layer: `SP · TP AllGather (退出 SP) + Final RMSNorm` (exits SP before LM Head).
 */
function pushSpZoneSteps(steps: ForwardStep[], o: SpZoneOpts) {
  const { stage } = o
  if (!stage.sp) return
  const sep = o.titlePrefix ? `${o.titlePrefix} · ` : ''
  const isMla = stage.model === 'mla'
  const mlpName = isMla ? 'MoE' : 'FFN'
  const baseDom = {
    embed: 'released' as CellPhase,
    x0: 'released' as CellPhase,
    x: 'released' as CellPhase,
    q: 'released' as CellPhase,
    kv: 'released' as CellPhase,
    layerCaches: o.layerCaches,
    o: 'released' as CellPhase,
  }
  const common = {
    phase: o.phase,
    phaseLabel: o.phaseLabel,
    layer: o.layer,
    layerCount: o.layerCount,
    pool: o.poolLayers?.[0],
    poolLayers: clonePools(o.poolLayers),
    handoff: o.handoff,
    focusPos: o.focusPos,
  }

  steps.push({
    ...common,
    id: `${o.idPrefix}-sp-post-norm`,
    title: `${sep}SP · Residual + Post-Attn RMSNorm`,
    description:
      'SP 区间：各 tp_rank 仅在本地 S/TP 行的 Y 上原地执行 Residual Add 与 Post-Attn RMSNorm（Y\' = RMSNorm(Y + Res)），其余行不驻留、不计算。',
    stages: o.buildStages(domain({ ...baseDom, y: 'in-place' })),
    inPlaceOp: {
      side: stage.side,
      domain: o.domainKind,
      track: 'y',
      formula: "Y' = RMSNorm(Y + Res)",
      tag: 'SP',
      color: '#0e7c7b',
    },
    nextTokenReady: o.nextTokenReady,
    justSampledNext: false,
  })

  steps.push({
    ...common,
    id: `${o.idPrefix}-sp-mlp`,
    title: `${sep}SP · ${mlpName}（SP 区间逐 token 计算）`,
    description: isMla
      ? 'SP 区间：各 tp_rank 仅对本地 S/TP 行原地执行 MoE Router / Expert 计算（Y\'\' = MoE(Y\')），避免在 tp_group 内重复路由与重复计算。'
      : 'SP 区间：各 tp_rank 仅对本地 S/TP 行原地执行逐 token FFN 计算（Y\'\' = FFN(Y\')），激活显存与计算降为 1/TP。',
    stages: o.buildStages(domain({ ...baseDom, y: 'in-place' })),
    inPlaceOp: {
      side: stage.side,
      domain: o.domainKind,
      track: 'y',
      formula: isMla ? "Y'' = MoE(Y')" : "Y'' = FFN(Y')",
      tag: 'SP',
      color: '#5b5ea6',
    },
    nextTokenReady: o.nextTokenReady,
    justSampledNext: false,
  })

  if (o.isLastLayer) {
    const unlocks = Boolean(o.unlockOnExit)
    steps.push({
      ...common,
      id: `${o.idPrefix}-sp-exit`,
      title: `${sep}TP AllGather（退出 SP · 仅开启 SP 执行，SP 复用 tp_group）+ Final RMSNorm${o.exitSampleSuffix ?? ''}`,
      description: unlocks
        ? `末层结束退出 SP（仅开启 SP 执行，SP 复用 tp_group）：沿 tp_group 对 Y 做 TP AllGather 拼齐完整行并执行 Final RMSNorm（Y_out = FinalNorm(AG(Y''))），经 LM Head 采样解锁新 token。`
        : `末层结束退出 SP（仅开启 SP 执行，SP 复用 tp_group）：沿 tp_group 对 Y 做 TP AllGather 拼齐完整序列行，再执行 Final RMSNorm（Y_out = FinalNorm(AG(Y''))），恢复常规 TP 布局供 LM Head 使用。`,
      stages: o.buildStages(domain({ ...baseDom, y: 'receiving', yExpanded: true })),
      commOp: {
        kind: 'tp-allgather-y',
        side: stage.side,
        domain: o.domainKind,
        label: 'TP AllGather (退出 SP · 复用 tp_group)',
      },
      nextTokenReady: o.nextTokenReady || unlocks,
      justSampledNext: unlocks,
      producedToken: unlocks ? o.producedTokenOnExit : undefined,
    })
  }
}

export function buildForwardSteps(
  stages: Stage[],
  input: TokenInput,
  kvPool = false,
  layerwise = false,
  hisparse = false,
): ForwardStep[] {
  const [prefillStage, decodeStage] = stages
  const activeDecode = decodeStage ?? prefillStage
  const plan = prefillStage.plan
  const numLayers = Math.max(1, Math.min(3, prefillStage.layers || 1))
  const multi = numLayers > 1
  const pSide = prefillStage.side
  const dSide = activeDecode.side
  const chars = input.characters
  const ids = input.ids
  const prompt = plan.prompt
  const nextChar = chars[prompt]
  const nextId = ids[prompt]
  const afterNextPos = prompt + 1
  const afterNextChar = afterNextPos < chars.length ? chars[afterNextPos] : undefined
  const afterNextId = afterNextChar ? ids[afterNextPos] : undefined
  const poolInfo = kvPool ? poolStoreSummary(stages, layerwise) : null
  const rangeLabel = numLayers > 1 ? `L0–L${numLayers - 1}` : ''

  // Effective layerwise modes:
  // - Pool layerwise: AscendStoreConnector(use_layerwise=True)
  // - PD P2P layerwise push: MooncakeLayerwiseConnector
  // - HiSparse mode (independent of kvPool & Push/Pull):
  //   - hisparsePush (layerwise=True): P -> D MemFabric Layerwise Push (+ optional Prefill AscendStore KVOffload)
  //   - hisparsePull (layerwise=False): D <- P MemFabric Pull (+ optional Prefill bulk KVOffload)
  const hisparseMode = Boolean(hisparse && decodeStage)
  const hisparsePush = hisparseMode && layerwise
  const hisparsePull = hisparseMode && !layerwise
  const poolLayerwise = kvPool && layerwise
  const pdLayerwisePush = Boolean(decodeStage) && !kvPool && layerwise
  const anyLayerwiseTransfer = poolLayerwise || pdLayerwisePush
  const hsSummary = hisparseMode && decodeStage ? hisparseSummary(prefillStage, decodeStage, layerwise ? 'push' : 'pull') : null
  const hasPreCached = plan.startToken > 0
  const hasActiveCompute = plan.hasActiveCompute
  const hasTransfer = plan.hasTransfer
  const customRange = hasPreCached || !plan.reachesPromptEnd
  const computeCount = Math.max(0, plan.prefill - plan.startToken)
  const transferCount = Math.max(0, plan.endToken - plan.startToken)
  const transferSpanText = customRange ? `[${plan.startToken}, ${plan.endToken})（${transferCount} 行）` : `${plan.prefix} 行`
  const putSpanText = customRange ? `[${plan.startToken}, ${plan.prefill})（${computeCount} 行）` : `${plan.prefill} 行`
  const rangeNote = hasPreCached
    ? `；[0, ${plan.startToken}) 已命中缓存/前序 chunk 就绪，本次区间 [${plan.startToken}, ${plan.endToken})`
    : !plan.reachesPromptEnd
      ? `；本次区间 [0, ${plan.endToken})，[${plan.endToken}, ${prompt}) 留待后续 chunk`
      : ''
  // Real vllm-ascend save_kv_layer timing:
  // - Standard MHA/GQA/MQA: @maybe_transfer_kv_layer wraps unified_attention_with_output -> fires right AFTER Attention (O), BEFORE W_O!
  // - MLA: maybe_save_kv_layer_to_connector runs inside AscendMLAImpl.forward right AFTER o_proj (W_O -> Y)!
  const saveBeforeWO = prefillStage.model !== 'mla'

  const lid = (base: string, l: number) => (multi ? `${base}-l${l}` : base)

  const poolDedupPhrase = (): string => {
    if (!poolInfo) return ''
    if (poolInfo.hbmCopies > 1) {
      if (poolLayerwise) {
        return poolInfo.putStep > 1
          ? `按 put_step = ${poolInfo.putStep}${prefillStage.dcp > 1 ? ' 与 _is_layerwise_save_leader' : prefillStage.pcp > 1 ? ' 与 _layerwise_save_mask' : ''} 去重（${poolInfo.hbmCopies} 份 HBM 副本仅写 1 份）`
          : `按 PCP = ${prefillStage.pcp} 轮换去重（${poolInfo.hbmCopies} 份 HBM 副本仅写 1 份，各 TP 独立写本卡 KV 头）`
      }
      return poolInfo.putStep > 1
        ? `按 put_step = ${poolInfo.putStep}${prefillStage.dcp > 1 ? ' 与 dcp_write_layout' : prefillStage.pcp > 1 ? ' 与 PCP 轮换' : ''} 去重（${poolInfo.hbmCopies} 份 HBM 副本仅写 1 份）`
        : `按 PCP = ${prefillStage.pcp} 轮换去重（${poolInfo.hbmCopies} 份 HBM 副本仅写 1 份，各 TP 独立写本卡 KV 头）`
    }
    return `各 ${pSide} 卡按 ${poolInfo.keySpec} 无重复写入`
  }

  // Mutable per-layer persistent state trackers updated cleanly as each layer executes
  const pCache: CellPhase[] = layerArr(numLayers, 'empty')
  const dPrefixCache: CellPhase[] = layerArr(numLayers, 'empty')
  const dReplayCache: CellPhase[] = layerArr(numLayers, 'empty')
  const decodeCache: CellPhase[] = layerArr(numLayers, 'empty')
  const poolState: PoolStepState[] | undefined = kvPool
    ? sequence(numLayers, () => ({ prefill: 'empty' as CellPhase }))
    : undefined
  const hostState: HostStepState[] | undefined = hisparseMode
    ? sequence(numLayers, () => ({ prefix: 'empty' as CellPhase, replay: 'empty' as CellPhase, decode: 'empty' as CellPhase }))
    : undefined

  const makePSettled = (caches: CellPhase[] = pCache) =>
    domain({
      embed: 'released',
      x0: prefillStage.sp ? 'released' : 'empty',
      x: 'released',
      q: 'released',
      kv: 'released',
      layerCaches: caches,
      o: 'released',
      y: 'released',
    })

  const makeDReplaySettled = (caches: CellPhase[] = dReplayCache) =>
    domain({
      embed: 'released',
      x0: activeDecode.sp ? 'released' : 'empty',
      x: 'released',
      q: 'released',
      kv: 'released',
      layerCaches: caches,
      o: 'released',
      y: 'released',
    })

  const prefillStages = (
    dom: DomainTracks,
    extra?: { activeWeights?: WeightName[]; embedActive?: boolean; dPrefixOverride?: CellPhase[] },
  ): Partial<Record<Side, StageStepState>> => ({
    [pSide]: stageState({
      prefill: dom,
      activeWeights: extra?.activeWeights ?? [],
      embedActive: extra?.embedActive ?? false,
    }),
    ...(decodeStage
      ? {
          D: stageState({
            prefill: domain({ layerCaches: extra?.dPrefixOverride ?? dPrefixCache }),
          }),
        }
      : {}),
  })

  const steps: ForwardStep[] = []
  let stampedHostIdx = 0
  const syncHostSnapshots = () => {
    if (!hostState) return
    while (stampedHostIdx < steps.length) {
      if (steps[stampedHostIdx].hostLayers === undefined) {
        steps[stampedHostIdx].hostLayers = cloneHosts(hostState)
      }
      stampedHostIdx++
    }
  }

  // Step 0: Initial state (positions [0, startToken) are already pre-cached / resident)
  steps.push({
    id: 'init',
    phase: 'init',
    phaseLabel: '准备',
    layerCount: numLayers,
    title: hasPreCached
      ? `初始状态 · [0, ${plan.startToken}) 已缓存，待处理 [${plan.startToken}, ${plan.endToken})${multi ? `（共 ${numLayers} 层）` : ''}`
      : `初始状态 · 等待 Prefill${multi ? `（共 ${numLayers} 层）` : ''}`,
    description: hisparseMode
      ? hisparsePush
        ? `D-first Proxy 已先向 Decode 分配共享 Host Source（仅 D0 注册 MR）与各卡 NPU Indexer 块并发布元数据。Prefill（PCP=${prefillStage.pcp}、DCP=${prefillStage.dcp}${kvPool ? '、AscendStore KV Offload 复用缓冲' : '、无池化'}）${multi ? `共 ${numLayers} 层（${rangeLabel}）` : ''}逐层经 MemFabric Push 直写 Decode HiSparse${rangeNote}。`
        : `P-first MemFabric Pull 模式：Prefill（PCP=${prefillStage.pcp}、DCP=${prefillStage.dcp}${kvPool ? '、含 Prefill 池化 Store' : '、无池化'}）先算完全部${multi ? ` ${numLayers} 层（${rangeLabel}）` : ''}，随后由 Decode HiSparse 主动按整页 RDMA READ 拉取 Main KV 至共享 Host Source（仅 D0 注册 MR）与 Indexer KV 至各卡 NPU${rangeNote}。`
      : `输入 ${prompt} 个 token（${pcpPartitionShort(prefillStage)}${plan.truncated && plan.reachesPromptEnd ? `；末位 ${plan.last} 留给 D` : ''}${rangeNote}）` +
        `${multi ? `，展示 ${numLayers} 个 Transformer 层（${rangeLabel} 独立 KVCache Lane）` : ''}` +
        `${anyLayerwiseTransfer ? '，已开启 use_layerwise=True 逐层流水传输' : ''}，${hasPreCached ? `[0, ${plan.startToken}) 已常驻 KVCache，其余激活与新槽位均为空。` : `所有激活与 KVCache${kvPool ? '（含池化 Store）' : ''}均为空。`}`,
    stages: {
      [pSide]: emptyStage(),
      ...(decodeStage ? { D: emptyStage() } : {}),
    },
    pool: poolState?.[0],
    poolLayers: clonePools(poolState),
    handoff: hasActiveCompute || hasTransfer ? 'pending' : 'done',
    nextTokenReady: false,
    justSampledNext: false,
  })

  // --- Phase 1: Prefill (Embedding once, then Layers 0 .. numLayers-1) ---
  if (hasActiveCompute) {
    pushEmbedAndNormSteps(steps, {
      prefix: 'p',
      stage: prefillStage,
      domainKind: 'prefill',
      phase: 'prefill',
      phaseLabel: 'Prefill',
      titlePrefix: '',
      embedDesc:
        (prefillStage.pcp > 1 ? '沿 pcp_group 同步 Token ID 后，' : '') +
        `各卡查本地 vocab shard E${hasPreCached ? `（跳过已缓存 [0, ${plan.startToken})，仅算 [${plan.startToken}, ${plan.prefill})）` : ''}；每位置仅命中 1 卡（青色格），其余卡输出零向量。`,
      rsDescTwoStep:
        'Vocab Parallel 利用 E[id] 与其余卡 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 经 ReduceScatter 将完整词向量分回目标 pcp_rank（另一 tp_rank 仍为 0，待下一步 TP AllReduce）。',
      rsDescSingle:
        'Vocab Parallel 利用 E[id] 与其余卡 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 经 ReduceScatter 将完整词向量分回目标 pcp_rank 的 Embedding。',
      normDesc:
        `各卡本地对完整 Embedding 做首层 RMSNorm 得到输入 X${prefillStage.sp ? '（首层 X₀ 复制，后续 SP 层按 tp_rank 切分）' : ''}，释放 Embedding 缓冲。`,
      spDesc: 'tp_group 内将各卡 SP shard 的 X 方块垂直平移复制到同组其余卡，补齐本 pcp_rank 的全部 token 行。',
      buildStages: prefillStages,
      poolLayers: poolState,
      layerCount: numLayers,
      handoff: 'pending',
      nextTokenReady: false,
    })
  }

  const prefillNeedsPcpKvGather =
    hasActiveCompute && prefillStage.pcp > 1 && prefillPlan(computeCount, prefillStage.pcp, prefillStage.dcp).kind !== 'replicate'
  const prefillUsesDcpGather = hasActiveCompute && prefillStage.model === 'mla' && prefillStage.pcp > 1 && prefillStage.dcp > 1

  const pushLayerwisePrefillTransfer = (l: number, beforeWO: boolean) => {
    const isLastLayer = l === numLayers - 1
    const pCachesReading = withLayer(pCache, l, 'reading')
    const basePrefillDom = beforeWO
      ? domain({
          embed: 'released',
          x0: prefillStage.sp ? 'released' : 'empty',
          x: 'released',
          q: 'released',
          kv: 'released',
          layerCaches: pCachesReading,
          o: 'resident',
          y: 'empty',
        })
      : domain({
          embed: 'released',
          x0: prefillStage.sp ? 'released' : 'empty',
          x: 'released',
          q: 'released',
          kv: 'released',
          layerCaches: pCachesReading,
          o: 'released',
          y: isLastLayer && decodeStage ? 'released' : 'resident',
        })
    const timingNote = beforeWO
      ? `${prefillStage.model.toUpperCase()} 在 Attention 算出 O 后即触发 save_kv_layer（不等 W_O 算 Y），与后续 W_O / 下层计算并行掩盖。`
      : `MLA 将 o_proj 融在注意力模块内，W_O 算完 Y 后触发 save_kv_layer，与 FFN / 下层计算并行掩盖。`

    if (poolLayerwise && poolState) {
      const poolsNow = clonePools(poolState)!
      poolsNow[l] = { prefill: 'receiving' }
      const unlockOnThisStep =
        !hisparseMode && Boolean(decodeStage) && !beforeWO && isLastLayer && plan.reachesPromptEnd && plan.prefix === prompt && !prefillStage.sp
      steps.push({
        id: multi ? `p-l${l}-pool-put` : 'p-pool-put',
        phase: 'handoff',
        phaseLabel: hisparseMode ? 'P 池化写' : '池化写入',
        layer: l,
        layerCount: numLayers,
        title: hisparseMode
          ? `${pSide} · Prefill KV Offload 写池 (AscendStore · MemCache)`
          : `${pSide} · 写入池化 Store (save_kv_layer)`,
        description: hisparseMode
          ? `${timingNote} Prefill 侧 AscendStore（GvaDataPlane）按 memcache-cp-v3 独立分片 Key ${poolDedupPhrase()}，将 L${l} 的 ${putSpanText} 写入 MemCache（供后续 Prefill 前缀恢复；Decode HiSparse 不读池，下一步由 MemFabric Push 直写）。`
          : `${timingNote} MemCache 逐层模式（GvaDataPlane）${poolDedupPhrase()}，通过 batch_alloc + batch_copy(L2G) 将 L${l} 的 ${putSpanText} KVCache 写入对应块级 GVA 对象（详见下方 Key 明细）。`,
        stages: prefillStages(basePrefillDom),
        pool: poolsNow[0],
        poolLayers: poolsNow,
        commOp: { kind: 'pool-put', side: pSide, domain: 'prefill', label: `L${l} Pool Put`, layer: l },
        handoff: 'active',
        nextTokenReady: unlockOnThisStep,
        justSampledNext: unlockOnThisStep,
        producedToken: unlockOnThisStep
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      poolState[l] = { prefill: 'resident' }
    }

    if (hisparsePush && decodeStage && hostState && hsSummary) {
      const stripes = allDcpStripeBounds(prefillStage, plan.startToken, plan.prefix)
      const clippedHead = stripes.find(b => b.pageWrites.some(w => w.clippedFirst))
      const clippedTail = stripes.find(b => b.pageWrites.some(w => w.clippedLast))
      const clipParts: string[] = []
      if (clippedHead) clipParts.push(`dcp_rank=${clippedHead.dcpRank} 首页裁为 [${clippedHead.firstPageStartRow}, ${hsSummary.blockSize})`)
      if (clippedTail) clipParts.push(`dcp_rank=${clippedTail.dcpRank} 末页裁为 [0, ${clippedTail.lastPageStopRow})`)
      const clipNote = !hasTransfer
        ? `当前 [${plan.startToken}, ${plan.prefix}) 为空区间，跳过 Push。`
        : clipParts.length
          ? `边界页裁剪（_PushDcpStripe）：${clipParts.join('，')}，其余 DCP 分片整页写入。`
          : `当前 [${plan.startToken}, ${plan.prefix}) 对齐块大小 B=${hsSummary.blockSize}，各 DCP 分片均整页写入。`
      const hostSenders = hsSummary.hostPushRanks.map(id => `P${id}`).join('、')
      const idxSenders = hsSummary.indexerPushRanksByD
        .map((ranks, dId) => `D${dId}←{${ranks.map(id => `P${id}`).join(',')}}`)
        .join('；')

      syncHostSnapshots()
      const hostsNow = cloneHosts(hostState)!
      hostsNow[l] = { ...hostsNow[l], prefix: hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty') }
      steps.push({
        id: multi ? `p-l${l}-hisparse-push-host` : 'p-hisparse-push-host',
        phase: 'handoff',
        phaseLabel: 'Push Host',
        layer: l,
        layerCount: numLayers,
        title: `P → D Host · Push Main KV（共享 Host · ${transferSpanText}）`,
        description: `${!kvPool ? `${timingNote} ` : ''}MemFabric URMA WRITE：仅 D0 归属的 P 副本组（${hostSenders}）将 L${l} Main MLA KV 写入 Decode CPU 共享 Host Source（Token-Fused，仅 D0 注册 MR，避免重复写）。${clipNote}`,
        stages: prefillStages(basePrefillDom),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        hostLayers: hostsNow,
        commOp: hasTransfer
          ? { kind: 'hisparse-push-host', side: 'D', domain: 'prefill', label: `L${l} Push Main KV → Host`, layer: l }
          : undefined,
        handoff: 'active',
        nextTokenReady: false,
        justSampledNext: false,
      })
      stampedHostIdx = steps.length
      hostState[l].prefix = plan.prefix > 0 ? 'resident' : 'empty'

      const dPrefixNow = withLayer(dPrefixCache, l, hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty'))
      const unlockAfterIdx = !beforeWO && isLastLayer && plan.reachesPromptEnd && plan.prefix === prompt && !prefillStage.sp
      steps.push({
        id: multi ? `p-l${l}-hisparse-push-indexer` : 'p-hisparse-push-indexer',
        phase: 'handoff',
        phaseLabel: 'Push Indexer',
        layer: l,
        layerCount: numLayers,
        title: `P → D NPU · Push Indexer KV（各 D 卡 · ${transferSpanText}）`,
        description:
          `MemFabric URMA WRITE：按 D rank 分别由归属 P 副本组（${idxSenders}）推送 L${l} Indexer KV 至每张 Decode NPU（共用 _PushDcpStripe 边界页裁剪）。` +
          (kvPool
            ? `复用该层缓冲前调用 wait_for_layer_reuse 等待 WRITE 完成`
            : `后台 WRITE 与后续层计算并行掩盖`) +
          (isLastLayer ? '，所有层完成后发送 DONE 通知 D 端解锁。' : `，随后推进至 L${l + 1}。`),
        stages: prefillStages(basePrefillDom, { dPrefixOverride: dPrefixNow }),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: hasTransfer
          ? { kind: 'hisparse-push-indexer', side: 'D', domain: 'prefill', label: `L${l} Push Indexer → D NPU`, layer: l }
          : undefined,
        handoff: 'active',
        nextTokenReady: unlockAfterIdx,
        justSampledNext: unlockAfterIdx,
        producedToken: unlockAfterIdx
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
    } else if (!poolLayerwise && pdLayerwisePush && decodeStage) {
      const dPrefixNow = withLayer(dPrefixCache, l, hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty'))
      const unlockOnThisStep = !beforeWO && isLastLayer && plan.reachesPromptEnd && plan.prefix === prompt && !prefillStage.sp
      steps.push({
        id: multi ? `p-l${l}-push` : 'pd-handoff',
        phase: 'handoff',
        phaseLabel: '逐层 Push',
        layer: l,
        layerCount: numLayers,
        title: `P → D · Layerwise Push（${transferSpanText} KVCache）`,
        description:
          `${timingNote} MooncakeLayerwiseConnector 通过后台发送线程将 P 端 L${l} ${transferSpanText} KVCache 直接推送至 D 端 L${l} 通道` +
          (isLastLayer ? '，末层完成后发送 DONE_SENDING_MSG 解锁 D 端。' : `（此时 P 无需等待即可推进到 L${l + 1}）。`),
        stages: prefillStages(basePrefillDom, { dPrefixOverride: dPrefixNow }),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: hasTransfer
          ? { kind: 'pd-kv-transfer', side: 'D', domain: 'prefill', label: `L${l} Layerwise Push`, layer: l }
          : undefined,
        handoff: 'active',
        nextTokenReady: unlockOnThisStep,
        justSampledNext: unlockOnThisStep,
        producedToken: unlockOnThisStep
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
    }
  }

  for (let l = 0; l < (hasActiveCompute ? numLayers : 0); l++) {
    const isLastLayer = l === numLayers - 1

    if (l > 0) {
      steps.push({
        id: `p-l${l}-x`,
        phase: 'prefill',
        phaseLabel: 'Prefill',
        layer: l,
        layerCount: numLayers,
        title: prefillStage.sp ? 'SP · Residual + Input RMSNorm → X' : '残差 / FFN → 输入 X',
        description: prefillStage.sp
          ? `SP 区间：各 tp_rank 仅在本地 S/TP 行上原地将 L${l - 1} 输出 Y'' 与残差相加并做 Input RMSNorm，生成 L${l} 输入 X' = RMSNorm(Y'' + Res)（仅占 1/TP 行）${pdLayerwisePush ? `，D 端已提前收到 L0–L${l - 1}` : ''}${poolLayerwise ? `，池化 Store 已落盘 L0–L${l - 1}` : ''}。`
          : `L${l - 1} 输出 Y 经残差、FFN 与 RMSNorm 成为 L${l} 输入 X（L0–L${l - 1} 的 KVCache 持续驻留 HBM）${pdLayerwisePush ? `，D 端已提前收到 L0–L${l - 1}` : ''}${poolLayerwise ? `，池化 Store 已落盘 L0–L${l - 1}` : ''}。`,
        stages: prefillStages(
          domain({
            embed: 'released',
            x0: prefillStage.sp ? 'released' : 'empty',
            x: prefillStage.sp ? 'in-place' : 'active',
            y: prefillStage.sp ? 'reading' : 'empty',
            layerCaches: pCache,
          }),
        ),
        inPlaceOp: prefillStage.sp
          ? {
              side: pSide,
              domain: 'prefill',
              track: 'x',
              formula: "X' = RMSNorm(Y'' + Res)",
              tag: 'SP',
              color: 'var(--x)',
            }
          : undefined,
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        handoff: pdLayerwisePush || poolLayerwise ? 'active' : 'pending',
        nextTokenReady: false,
        justSampledNext: false,
      })

      if (prefillStage.sp) {
        steps.push({
          id: `p-l${l}-sp-gather`,
          phase: 'prefill',
          phaseLabel: 'Prefill',
          layer: l,
          layerCount: numLayers,
          title: 'TP AllGather（仅开启 SP 执行，SP 复用 tp_group）',
          description: `仅开启 SP 执行，SP 复用 tp_group：L${l} 在 tp_group 内将各卡 SP shard 的 X 补齐为本 pcp_rank 的全部 token 行。`,
          stages: prefillStages(
            domain({
              embed: 'released',
              x0: 'released',
              x: 'receiving',
              spExpanded: true,
              layerCaches: pCache,
            }),
          ),
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          commOp: { kind: 'tp-allgather-sp', side: pSide, domain: 'prefill', label: 'TP AllGather (仅 SP · 复用 tp_group)' },
          handoff: pdLayerwisePush || poolLayerwise ? 'active' : 'pending',
          nextTokenReady: false,
          justSampledNext: false,
        })
      }
    }

    steps.push({
      id: lid('p-qkv', l),
      phase: 'prefill',
      phaseLabel: 'Prefill',
      layer: l,
      layerCount: numLayers,
      title: `Q / ${prefillStage.model === 'mla' ? '压缩 KV' : 'K、V'} 投影`,
      description:
        (prefillStage.model === 'mla'
          ? 'X 乘 W_QA→W_QB 得本地 Q 头，乘 W_KVA 得共享压缩 KV；'
          : 'X 分别乘 W_Q、W_K、W_V 得本地 Q 头与 KV 头；') +
        '投影完成后释放输入 X。',
      stages: prefillStages(
        domain({
          embed: 'released',
          x0: prefillStage.sp ? 'released' : 'empty',
          x: 'released',
          q: 'active',
          kv: 'active',
          layerCaches: pCache,
        }),
        { activeWeights: qkvWeights(prefillStage) },
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: l > 0 && (pdLayerwisePush || poolLayerwise) ? 'active' : 'pending',
      nextTokenReady: false,
      justSampledNext: false,
    })

    if (prefillNeedsPcpKvGather) {
      steps.push({
        id: lid('p-kv-ag', l),
        phase: 'prefill',
        phaseLabel: 'Prefill',
        layer: l,
        layerCount: numLayers,
        title: 'PCP AllGather KV',
        description: `各 pcp_rank 的 ${prefillStage.model === 'mla' ? '压缩 KV' : 'K、V'} 沿 pcp_group 平移复制到同组其余卡的 KV 行，补齐写 KVCache 所需的全部位置。`,
        stages: prefillStages(
          domain({
            embed: 'released',
            x0: prefillStage.sp ? 'released' : 'empty',
            x: 'released',
            q: 'resident',
            kv: 'receiving',
            kvExpanded: true,
            layerCaches: pCache,
          }),
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: { kind: 'pcp-allgather-kv', side: pSide, domain: 'prefill', label: 'PCP AllGather KV' },
        handoff: l > 0 && (pdLayerwisePush || poolLayerwise) ? 'active' : 'pending',
        nextTokenReady: false,
        justSampledNext: false,
      })
    }

    steps.push({
      id: lid('p-kv-cache', l),
      phase: 'prefill',
      phaseLabel: 'Prefill',
      layer: l,
      layerCount: numLayers,
      title: '写入 KVCache',
      description:
        (prefillStage.dcp > 1
          ? `各卡本地按 dcp_size = ${prefillStage.dcp}、interleave_size = ${prefillStage.interleave} 将归属本卡 dcp_rank 的 KV 行持久写入${multi ? ` L${l} ` : ''}绿色 KVCache`
          : `各卡本地将全部 ${plan.prefill} 行 KV 持久写入${multi ? ` L${l} ` : ''}绿色 KVCache`) +
        (prefillNeedsPcpKvGather ? '，释放临时收集的远端 KV。' : '。'),
      stages: prefillStages(
        domain({
          embed: 'released',
          x0: prefillStage.sp ? 'released' : 'empty',
          x: 'released',
          q: 'resident',
          kv: 'reading',
          layerCaches: withLayer(pCache, l, 'active'),
        }),
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: l > 0 && (pdLayerwisePush || poolLayerwise) ? 'active' : 'pending',
      nextTokenReady: false,
      justSampledNext: false,
    })
    pCache[l] = 'resident'

    if (prefillUsesDcpGather) {
      const dcpTemp = sequence(numLayers, i => i === l)
      steps.push({
        id: lid('p-dcp-gather', l),
        phase: 'prefill',
        phaseLabel: 'Prefill',
        layer: l,
        layerCount: numLayers,
        title: 'DCP AllGather 完整 KVCache',
        description: `dcp_group 内沿${multi ? ` L${l} ` : ''} KVCache 行做 AllGather，将各 dcp_rank 的绿色 KVCache 临时汇集至每张卡（浅绿框补齐全部 ${plan.prefill} 行），供下一步 Prefill Attention 读取前缀并在注意力后释放。`,
        stages: prefillStages(
          domain({
            embed: 'released',
            x0: prefillStage.sp ? 'released' : 'empty',
            x: 'released',
            q: 'resident',
            kv: 'resident',
            layerCaches: pCache,
            dcpTempPrefix: l === 0,
            layerDcpTemp: dcpTemp,
          }),
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: { kind: 'dcp-allgather-prefix', side: pSide, domain: 'prefill', label: 'DCP AllGather', layer: l },
        handoff: l > 0 && (pdLayerwisePush || poolLayerwise) ? 'active' : 'pending',
        nextTokenReady: false,
        justSampledNext: false,
      })
    }

    steps.push({
      id: lid('p-attn', l),
      phase: 'prefill',
      phaseLabel: 'Prefill',
      layer: l,
      layerCount: numLayers,
      title: 'Attention → 输出 O',
      description:
        prefillStage.model === 'mla'
          ? prefillStage.pcp > 1
            ? 'W_KVB 展开本地与前缀 KV，分别计算当前块与历史前缀因果注意力并按 LSE 合并得 O（释放临时前缀缓冲）。'
            : 'W_KVB 展开压缩 KV 为本地 Q 头的 K_N、V，执行因果注意力得 O。'
          : '用本地 Q 与可见前缀/当前 K、V 计算因果注意力得 O。',
      stages: prefillStages(
        domain({
          embed: 'released',
          x0: prefillStage.sp ? 'released' : 'empty',
          x: 'released',
          q: 'reading',
          kv: 'reading',
          layerCaches: withLayer(pCache, l, prefillStage.pcp > 1 ? 'reading' : 'resident'),
          o: 'active',
        }),
        { activeWeights: prefillAttnWeights(prefillStage) },
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: l > 0 && (pdLayerwisePush || poolLayerwise) ? 'active' : 'pending',
      nextTokenReady: false,
      justSampledNext: false,
    })

    // MHA / GQA / MQA in use_layerwise=True: save_kv_layer fires right AFTER Attention (O), BEFORE W_O!
    if (anyLayerwiseTransfer && saveBeforeWO) {
      pushLayerwisePrefillTransfer(l, true)
    }

    // Unlock Decode on the final W_O step if MHA/GQA layerwise already pushed/put on step above and prefix===prompt
    const unlockAtFinalWO =
      Boolean(decodeStage) && anyLayerwiseTransfer && saveBeforeWO && isLastLayer && plan.reachesPromptEnd && plan.prefix === prompt && !prefillStage.sp
    pushOutputProjectionStep(steps, {
      id: lid('p-y', l),
      stage: prefillStage,
      domainKind: 'prefill',
      phase: 'prefill',
      phaseLabel: 'Prefill',
      layer: l,
      layerCount: numLayers,
      layerCaches: pCache,
      titleTp: `输出投影 W_O + ${prefillStage.sp ? 'TP ReduceScatter（仅开启 SP 执行，SP 复用 tp_group）' : 'TP AllReduce'} → Y`,
      titleSingle: '输出投影 W_O → 输出 Y',
      descSp: '仅开启 SP 执行，SP 复用 tp_group：O × W_O 得浅色局部 Y_t，同时经 TP ReduceScatter 将各行平移叠加到归属 tp_rank（相加变深）并释放 Q、KV、O。',
      descAr: 'O × W_O 得浅色局部 Y_t，经 TP AllReduce 彼此平移叠加（相加变深）得完整 Y，释放 Q、KV、O，绿色 KVCache 常驻。',
      descSingle: '单卡持有全部 Q 头，O × W_O 直接得到完整输出 Y；释放 Q、KV、O，绿色 KVCache 常驻。',
      buildStages: prefillStages,
      poolLayers: poolState,
      handoff: anyLayerwiseTransfer && (l > 0 || saveBeforeWO) ? 'active' : 'pending',
      nextTokenReady: unlockAtFinalWO,
      justSampledNext: unlockAtFinalWO,
      producedToken: unlockAtFinalWO
        ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
        : undefined,
    })

    // MLA in use_layerwise=True: save_kv_layer fires right AFTER o_proj (W_O -> Y)!
    if (anyLayerwiseTransfer && !saveBeforeWO) {
      pushLayerwisePrefillTransfer(l, false)
    }

    pushSpZoneSteps(steps, {
      idPrefix: lid('p', l),
      stage: prefillStage,
      domainKind: 'prefill',
      phase: 'prefill',
      phaseLabel: 'Prefill',
      layer: l,
      layerCount: numLayers,
      isLastLayer,
      layerCaches: pCache,
      titlePrefix: '',
      buildStages: prefillStages,
      poolLayers: poolState,
      handoff: anyLayerwiseTransfer ? 'active' : 'pending',
      nextTokenReady: false,
      unlockOnExit: Boolean(decodeStage) && anyLayerwiseTransfer && isLastLayer && plan.reachesPromptEnd && plan.prefix === prompt,
      producedTokenOnExit: { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' },
    })
  }

  // If 100% prefix-cached on P (startToken === prefill), pre-populate resident states for [0, startToken)
  if (!hasActiveCompute) {
    for (let l = 0; l < numLayers; l++) {
      pCache[l] = plan.prefill > 0 ? 'resident' : 'empty'
      dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
      if (poolState) poolState[l] = { prefill: plan.prefill > 0 ? 'resident' : 'empty' }
      if (hostState) hostState[l].prefix = plan.prefix > 0 ? 'resident' : 'empty'
    }
  }

  // --- Phase 2: Bulk Transition (when use_layerwise=False) or Colocated Sample ---
  if (!decodeStage) {
    if (plan.reachesPromptEnd) {
      steps.push({
        id: 'r-prefill-sample',
        phase: 'prefill',
        phaseLabel: 'Prefill 采样',
        layerCount: numLayers,
        title: `LM Head 采样 → 解锁位置 ${prompt}「${nextChar}」`,
        description: `取末层末位 ${plan.last} 的输出经 LM Head 采样出首个新 token，释放 Y，右侧「下一步」列就绪。`,
        stages: {
          R: stageState({ prefill: makePSettled() }),
        },
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        handoff: kvPool && !poolLayerwise ? 'pending' : 'done',
        nextTokenReady: true,
        justSampledNext: true,
        producedToken: { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' },
      })
    }

    if (kvPool && !poolLayerwise && poolState && hasActiveCompute) {
      const receivingPools = sequence(numLayers, () => ({ prefill: 'receiving' as CellPhase }))
      steps.push({
        id: 'r-pool-put',
        phase: 'handoff',
        phaseLabel: '池化写入',
        layerCount: numLayers,
        title: `R · ${multi ? `批量写入池化 Store (${rangeLabel} · ` : '写入池化 Store (Put · '}${putSpanText})`,
        description: `use_layerwise=False：整步 Prefill 完成后由 wait_for_save 一次性提交，${poolDedupPhrase()}，经 MemCache batch_put_from_layers 将${multi ? ` ${rangeLabel} 共 ${numLayers} 层的` : ''} ${putSpanText} KVCache 批量写入共享池化 Store。`,
        stages: {
          R: stageState({ prefill: makePSettled(layerArr(numLayers, 'reading')) }),
        },
        pool: receivingPools[0],
        poolLayers: receivingPools,
        commOp: { kind: 'pool-put', side: 'R', domain: 'prefill', label: multi ? `批量 Pool Put (${rangeLabel})` : 'Pool Store Put' },
        handoff: 'active',
        nextTokenReady: plan.reachesPromptEnd,
        justSampledNext: false,
      })

      if (plan.reachesPromptEnd) {
        const readingPools = sequence(numLayers, () => ({ prefill: 'reading' as CellPhase }))
        steps.push({
          id: 'r-pool-load',
          phase: 'handoff',
          phaseLabel: '池化读取',
          layerCount: numLayers,
          title: `R · ${multi ? `批量从池化 Store 读取 (${rangeLabel} · ` : '从池化 Store 读取 KVCache (Load · '}${putSpanText})`,
          description: `模拟 HBM 换出重载或后续请求命中前缀：各 R 卡调用 start_load_kv（按 tp_rank 轮转 Key 均衡读负载）从池化 Store 并发拉回${multi ? ` ${rangeLabel}` : ''} ${putSpanText} KVCache。`,
          stages: {
            R: stageState({ prefill: makePSettled(layerArr(numLayers, 'receiving')) }),
          },
          pool: readingPools[0],
          poolLayers: readingPools,
          commOp: { kind: 'pool-load', side: 'R', domain: 'prefill', label: multi ? `批量 Pool Load (${rangeLabel})` : 'Pool Store Load' },
          handoff: 'done',
          nextTokenReady: true,
          justSampledNext: false,
        })
      }
      for (let l = 0; l < numLayers; l++) poolState[l] = { prefill: 'resident' }
    }
  } else if (!anyLayerwiseTransfer && (hasActiveCompute || hasTransfer)) {
    // Bulk P/D handoff (use_layerwise=False)
    if (hisparsePull && hostState && hsSummary) {
      if (kvPool && poolState && hasActiveCompute) {
        const receivingPools = sequence(numLayers, () => ({ prefill: 'receiving' as CellPhase }))
        steps.push({
          id: 'p-pool-put',
          phase: 'handoff',
          phaseLabel: 'P 池化写',
          layerCount: numLayers,
          title: `P · ${multi ? `批量写池 (${rangeLabel} · ` : '批量写入池化 Store ('}${putSpanText})`,
          description: `Prefill 整步完成后触发 wait_for_save，${poolDedupPhrase()}，将${multi ? ` ${rangeLabel}` : ''} ${putSpanText} 写入 MemCache（供后续 Prefill 前缀复用；Decode HiSparse 不读池，下一步主动 MemFabric Pull）。`,
          stages: {
            P: stageState({ prefill: makePSettled(layerArr(numLayers, 'reading')) }),
            D: emptyStage(),
          },
          pool: receivingPools[0],
          poolLayers: receivingPools,
          commOp: { kind: 'pool-put', side: 'P', domain: 'prefill', label: multi ? `批量 Pool Put (${rangeLabel})` : 'Pool Store Put' },
          handoff: 'active',
          nextTokenReady: false,
          justSampledNext: false,
        })
        for (let l = 0; l < numLayers; l++) poolState[l] = { prefill: 'resident' }
      }

      const isDirectDecode = plan.reachesPromptEnd && plan.prefix === prompt
      const hostSources = hsSummary.hostPushRanks.map(id => `P${id}`).join('、')

      syncHostSnapshots()
      const hostsPulling = sequence(numLayers, () => ({
        prefix: (hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty')) as CellPhase,
        replay: 'empty' as CellPhase,
        decode: 'empty' as CellPhase,
      }))
      steps.push({
        id: 'd-hisparse-pull-host',
        phase: 'handoff',
        phaseLabel: 'Pull Host',
        layerCount: numLayers,
        title: `D Host ← P · ${multi ? `批量 Pull Main KV (${rangeLabel} · ` : 'Pull Main KV ('}${transferSpanText})`,
        description: `Decode 侧 D0（_HiSparsePullThread）主动发起 MemFabric RDMA READ，从 P 副本组 g0（${hostSources}）按整页拉取${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} Main MLA KV 至共享 Host Source；若 P 为 Component-Major 则整组件块读完后在 CPU 执行 _reorder_host_pages 重排。`,
        stages: {
          P: stageState({ prefill: makePSettled(layerArr(numLayers, hasTransfer ? 'reading' : 'resident')) }),
          D: emptyStage(),
        },
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        hostLayers: hostsPulling,
        commOp: hasTransfer
          ? {
              kind: 'hisparse-pull-host',
              side: 'D',
              domain: 'prefill',
              label: multi ? `批量 Pull Main KV (${rangeLabel})` : 'Pull Main KV ← P (READ)',
            }
          : undefined,
        handoff: 'active',
        nextTokenReady: false,
        justSampledNext: false,
      })
      stampedHostIdx = steps.length
      for (let l = 0; l < numLayers; l++) hostState[l].prefix = plan.prefix > 0 ? 'resident' : 'empty'

      steps.push({
        id: 'd-hisparse-pull-indexer',
        phase: 'handoff',
        phaseLabel: 'Pull Indexer',
        layerCount: numLayers,
        title: `D NPU ← P · ${multi ? `批量 Pull Indexer KV (${rangeLabel} · ` : 'Pull Indexer KV ('}${transferSpanText})`,
        description: isDirectDecode
          ? `Decode 各卡主动发起 MemFabric RDMA READ，从 P 副本组 g0（${hostSources}）按整页拉取${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} Indexer KV 至本地 NPU，位置 ${prompt}「${nextChar}」就绪进入 Decode。`
          : `Decode 各卡主动发起 MemFabric RDMA READ，从 P 副本组 g0（${hostSources}）按整页拉取${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} Indexer KV 至本地 NPU${plan.reachesPromptEnd ? `，末位 ${plan.last} 交由 D 首步 Replay 写入` : `，[${plan.endToken}, ${prompt}) 留待后续 Chunk`}。`,
        stages: {
          P: stageState({ prefill: makePSettled(layerArr(numLayers, hasTransfer ? 'reading' : 'resident')) }),
          D: stageState({ prefill: domain({ layerCaches: layerArr(numLayers, hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty')) }) }),
        },
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: hasTransfer
          ? {
              kind: 'hisparse-pull-indexer',
              side: 'D',
              domain: 'prefill',
              label: multi ? `批量 Pull Indexer (${rangeLabel})` : 'Pull Indexer ← P (READ)',
            }
          : undefined,
        handoff: 'active',
        nextTokenReady: isDirectDecode,
        justSampledNext: isDirectDecode,
        producedToken: isDirectDecode
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      for (let l = 0; l < numLayers; l++) {
        dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
      }
    } else if (kvPool && poolState) {
      if (hasActiveCompute) {
        const receivingPools = sequence(numLayers, () => ({ prefill: 'receiving' as CellPhase }))
        steps.push({
          id: 'p-pool-put',
          phase: 'handoff',
          phaseLabel: '池化写入',
          layerCount: numLayers,
          title: `P · ${multi ? `批量写入池化 Store (${rangeLabel} · ` : '写入池化 Store (Put · '}${putSpanText})`,
          description: `释放 P 端激活 Y；use_layerwise=False 整步完成后触发 wait_for_save，${poolDedupPhrase()}，经 MemCache batch_put_from_layers 将${multi ? ` ${rangeLabel}` : ''} ${putSpanText} KVCache 批量写入共享池化 Store。`,
          stages: {
            P: stageState({ prefill: makePSettled(layerArr(numLayers, 'reading')) }),
            D: emptyStage(),
          },
          pool: receivingPools[0],
          poolLayers: receivingPools,
          commOp: { kind: 'pool-put', side: 'P', domain: 'prefill', label: multi ? `批量 Pool Put (${rangeLabel})` : 'Pool Store Put' },
          handoff: 'active',
          nextTokenReady: false,
          justSampledNext: false,
        })
      }

      const isDirectDecode = plan.reachesPromptEnd && plan.prefix === prompt
      const readingPools = sequence(numLayers, () => ({
        prefill: 'resident' as CellPhase,
        prefixPhase: (hasTransfer ? 'reading' : 'resident') as CellPhase,
      }))
      steps.push({
        id: 'd-pool-load',
        phase: 'handoff',
        phaseLabel: '池化读取',
        layerCount: numLayers,
        title: isDirectDecode
          ? `D · ${multi ? `批量从池化 Store 读取 (${rangeLabel} · ` : '从池化 Store 读取 '}${transferSpanText} KVCache${multi ? ')' : ' (Load)'}`
          : `D · ${multi ? `批量从池化 Store 读取 (${rangeLabel} · ` : '从池化 Store 读取'}${plan.truncated && !customRange ? '前缀 KVCache 与递归状态' : ` ${transferSpanText} KVCache`}${multi ? ')' : ' (Load)'}`,
        description: isDirectDecode
          ? `D 端各卡调用 start_load_kv 从池化 Store 并发拉取${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} KVCache 至本地 HBM（无需 P/D 直连），位置 ${prompt}「${nextChar}」就绪进入 Decode。`
          : hasTransfer
            ? `D 端各卡调用 start_load_kv 从池化 Store 并发拉取${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} KVCache${plan.truncated && plan.reachesPromptEnd ? `（含递归状态 S_${plan.prefix}）` : ''}至本地 HBM${plan.reachesPromptEnd ? `，末位 ${plan.last} 交由 D 首步处理` : `，[${plan.endToken}, ${prompt}) 留待后续 Chunk`}。`
            : hasPreCached
              ? `[0, ${plan.startToken}) 已命中本地前缀缓存，跳过池化读取。`
              : `单 token 无可复用前缀，由 D 首步直接计算位置 0。`,
        stages: {
          P: stageState({ prefill: makePSettled() }),
          D: stageState({ prefill: domain({ layerCaches: layerArr(numLayers, hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty')) }) }),
        },
        pool: readingPools[0],
        poolLayers: readingPools,
        commOp: hasTransfer
          ? { kind: 'pool-load', side: 'D', domain: 'prefill', label: multi ? `批量 Pool Load (${rangeLabel})` : 'Pool Store Load' }
          : undefined,
        handoff: 'active',
        nextTokenReady: isDirectDecode,
        justSampledNext: isDirectDecode,
        producedToken: isDirectDecode
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      for (let l = 0; l < numLayers; l++) {
        poolState[l] = { prefill: plan.prefill > 0 ? 'resident' : 'empty' }
        dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
      }
    } else {
      // Bulk P -> D P2P transfer
      const isDirectDecode = plan.reachesPromptEnd && plan.prefix === prompt
      steps.push({
        id: 'pd-handoff',
        phase: 'handoff',
        phaseLabel: 'P → D 交接',
        layerCount: numLayers,
        title: isDirectDecode
          ? `P → D · ${multi ? `批量传输 ${rangeLabel} ` : '传输 '}${transferSpanText} KVCache`
          : `P → D · ${multi ? `批量${rangeLabel} ` : ''}${plan.truncated && !customRange ? '前缀 KVCache 与递归状态交接' : `传输 ${transferSpanText} KVCache`}`,
        description: isDirectDecode
          ? `释放 P 端激活 Y；use_layerwise=False 整步完成后将${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} 绿色 KVCache 按列批量传输至 D 端，位置 ${prompt}「${nextChar}」就绪进入 Decode。`
          : hasTransfer
            ? `释放 P 端激活 Y；将${multi ? ` ${rangeLabel}` : ''} ${transferSpanText} 绿色 KVCache 批量传输至 D 端${plan.truncated && plan.reachesPromptEnd ? `（含递归状态 S_${plan.prefix}）` : ''}${plan.reachesPromptEnd ? `，末位 ${plan.last} 交由 D 首步处理` : `，[${plan.endToken}, ${prompt}) 留待后续 Chunk`}。`
            : hasPreCached
              ? `释放 P 端激活 Y；[0, ${plan.startToken}) 已命中本地前缀缓存，跳过 P → D 传输。`
              : `释放 P 端激活 Y；单 token 无可复用前缀，由 D 首步直接计算位置 0。`,
        stages: {
          P: stageState({ prefill: makePSettled() }),
          D: stageState({ prefill: domain({ layerCaches: layerArr(numLayers, hasTransfer ? 'receiving' : (plan.prefix > 0 ? 'resident' : 'empty')) }) }),
        },
        commOp: hasTransfer
          ? { kind: 'pd-kv-transfer', side: 'D', domain: 'prefill', label: multi ? `批量 P → D 传输 (${rangeLabel})` : 'P → D 传输 KVCache' }
          : undefined,
        handoff: 'active',
        nextTokenReady: isDirectDecode,
        justSampledNext: isDirectDecode,
        producedToken: isDirectDecode
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
      })
      for (let l = 0; l < numLayers; l++) {
        dPrefixCache[l] = plan.prefix > 0 ? 'resident' : 'empty'
      }
    }
  }

  // If req.end_token stops before the end of the prompt (chunked prefill / multi-token tail truncation),
  // conclude cleanly after completing [req.start_token, req.end_token) without running end-of-prompt Replay/Decode.
  if (!plan.reachesPromptEnd) {
    steps.push({
      id: 'chunk-done',
      phase: 'done',
      phaseLabel: '区间完成',
      layerCount: numLayers,
      title: `本轮区间 [${plan.startToken}, ${plan.endToken}) 完成 · 等待后续 Chunk`,
      description:
        `${hasPreCached ? `前置 [0, ${plan.startToken}) 已命中缓存；` : ''}` +
        `本轮完成 [${plan.startToken}, ${plan.endToken})（共 ${transferCount} tokens）${decodeStage ? '的计算与跨节点 KV 传输' : '的 Prefill 计算'}。` +
        `尾部 [${plan.endToken}, ${prompt}) 超出 req.end_token（chunked prefill 后续分片 / 尾部截断），暂不进入末位 Replay 与 Decode 采样。`,
      stages: decodeStage
        ? {
            P: stageState({ prefill: makePSettled() }),
            D: stageState({ prefill: domain({ layerCaches: dPrefixCache }) }),
          }
        : {
            R: stageState({ prefill: makePSettled() }),
          },
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: 'done',
      nextTokenReady: false,
      justSampledNext: false,
    })
    syncHostSnapshots()
    return steps
  }

  // --- Phase 2b: D First Step (Replay on position plan.last) when decodeStage && prefix < prompt ---
  if (decodeStage && plan.prefix < prompt) {
    const lastChar = chars[plan.last]
    const lastId = ids[plan.last]
    const lastEmbedOwner = embeddingOwner(decodeStage, lastId)
    const replayNeedsPcpKvGather = decodeStage.pcp > 1 && decodeStage.dcp === 1

    const replayStages = (
      dom: DomainTracks,
      extra?: { activeWeights?: WeightName[]; embedActive?: boolean; readingHistoryLayer?: number; dPrefixOverride?: CellPhase[] },
    ): Partial<Record<Side, StageStepState>> => {
      const prefixCaches = extra?.dPrefixOverride
        ? extra.dPrefixOverride
        : extra?.readingHistoryLayer !== undefined && plan.prefix > 0
          ? withLayer(dPrefixCache, extra.readingHistoryLayer, 'reading')
          : dPrefixCache
      return {
        P: stageState({ prefill: makePSettled() }),
        D: stageState({
          prefill: domain({ layerCaches: prefixCaches }),
          replay: dom,
          activeWeights: extra?.activeWeights ?? [],
          embedActive: extra?.embedActive ?? false,
        }),
      }
    }

    pushEmbedAndNormSteps(steps, {
      prefix: 'd-replay',
      stage: decodeStage,
      domainKind: 'replay',
      phase: 'replay',
      phaseLabel: 'D 首步',
      titlePrefix: `位置 ${plan.last}`,
      embedDesc: `D${lastEmbedOwner.rank} 命中 vocab shard（ID ${lastId}），其余卡输出零向量。`,
      rsDescTwoStep:
        'Vocab Parallel 利用 E[id] 与 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 将完整词向量分回目标 pcp_rank（另一 tp_rank 为 0，待 TP AllReduce）。',
      rsDescSingle:
        'Vocab Parallel 利用 E[id] 与 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 将完整词向量分回目标 pcp_rank 的 Embedding。',
      normDesc: `各卡本地对 Embedding 做 RMSNorm 得输入 X${decodeStage.sp ? '（SP 层仅落于 tp_rank 0）' : ''}，释放 Embedding 缓冲。`,
      spDesc: 'tp_rank 0 的单 token X 方块平移复制到同 tp_group 其余卡，补齐完整输入 X。',
      buildStages: replayStages,
      poolLayers: poolState,
      layerCount: numLayers,
      handoff: 'done',
      nextTokenReady: false,
      focusPos: plan.last,
    })
    const replayEmbedStep = steps.find(st => st.id === 'd-replay-embed')
    if (replayEmbedStep) replayEmbedStep.title = `位置 ${plan.last}「${lastChar}」· Embedding 查表`

    for (let l = 0; l < numLayers; l++) {
      const isLastLayer = l === numLayers - 1

      if (l > 0) {
        steps.push({
          id: `d-replay-l${l}-x`,
          phase: 'replay',
          phaseLabel: 'D 首步',
          layer: l,
          layerCount: numLayers,
          title: decodeStage.sp ? `位置 ${plan.last} · SP · Residual + Input RMSNorm → X` : `位置 ${plan.last} · 残差 / FFN → X`,
          description: decodeStage.sp
            ? `SP 区间：tp_rank 0 原地将 L${l - 1} 输出 Y'' 与残差相加并做 Input RMSNorm，生成 L${l} 输入 X' = RMSNorm(Y'' + Res)。`
            : `L${l - 1} 输出 Y 经残差、FFN 与 RMSNorm 进入 L${l}（D 端 L0–L${l - 1} KVCache 已集齐 ${prompt} 行）。`,
          stages: replayStages(
            domain({
              embed: 'released',
              x0: decodeStage.sp ? 'released' : 'empty',
              x: decodeStage.sp ? 'in-place' : 'active',
              y: decodeStage.sp ? 'reading' : 'empty',
              layerCaches: dReplayCache,
            }),
          ),
          inPlaceOp: decodeStage.sp
            ? {
                side: 'D',
                domain: 'replay',
                track: 'x',
                formula: "X' = RMSNorm(Y'' + Res)",
                tag: 'SP',
                color: 'var(--x)',
              }
            : undefined,
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          handoff: 'done',
          nextTokenReady: false,
          justSampledNext: false,
          focusPos: plan.last,
        })

        if (decodeStage.sp) {
          steps.push({
            id: `d-replay-l${l}-sp-gather`,
            phase: 'replay',
            phaseLabel: 'D 首步',
            layer: l,
            layerCount: numLayers,
            title: `位置 ${plan.last} · TP AllGather（仅开启 SP 执行，SP 复用 tp_group）`,
            description: `仅开启 SP 执行，SP 复用 tp_group：L${l} 将 tp_rank 0 的单 token X 补齐至同 tp_group 其余卡。`,
            stages: replayStages(
              domain({
                embed: 'released',
                x0: 'released',
                x: 'receiving',
                spExpanded: true,
                layerCaches: dReplayCache,
              }),
            ),
            pool: poolState?.[0],
            poolLayers: clonePools(poolState),
            commOp: { kind: 'tp-allgather-sp', side: 'D', domain: 'replay', label: 'TP AllGather (仅 SP · 复用 tp_group)' },
            handoff: 'done',
            nextTokenReady: false,
            justSampledNext: false,
            focusPos: plan.last,
          })
        }
      }

      // Layerwise Pool Load right at layer entry before L{l} Attention (skipped in HiSparse mode since MemFabric Push already filled Host Source & NPU Indexer).
      if (poolLayerwise && !hisparseMode && poolState && hasTransfer) {
        const poolsNow = clonePools(poolState)!
        poolsNow[l] = { prefill: 'resident', prefixPhase: 'reading' }
        const dPrefixNow = withLayer(dPrefixCache, l, 'receiving')
        steps.push({
          id: multi ? `d-replay-l${l}-pool-load` : 'd-pool-load',
          phase: 'handoff',
          phaseLabel: '池化读取',
          layer: l,
          layerCount: numLayers,
          title: 'D · 从池化 Store 读取前缀 (wait_for_layer_load)',
          description: `进入 L${l} 前调用 wait_for_layer_load：D 端各卡从池化 Store L${l} 通道拉取 ${transferSpanText} 前缀 KVCache（同时后台预取下一层）。`,
          stages: replayStages(
            domain({
              embed: 'released',
              x0: decodeStage.sp ? 'released' : 'empty',
              x: 'resident',
              layerCaches: dReplayCache,
            }),
            { dPrefixOverride: dPrefixNow },
          ),
          pool: poolsNow[0],
          poolLayers: poolsNow,
          commOp: { kind: 'pool-load', side: 'D', domain: 'prefill', label: `L${l} Pool Load`, layer: l },
          handoff: 'active',
          nextTokenReady: false,
          justSampledNext: false,
          focusPos: plan.last,
        })
        dPrefixCache[l] = 'resident'
      }

      if (hisparseMode && hostState) syncHostSnapshots()
      const replayHostActive = hisparseMode && hostState ? cloneHosts(hostState)! : undefined
      if (replayHostActive) replayHostActive[l] = { ...replayHostActive[l], replay: 'active' }
      steps.push({
        id: lid('d-replay-qkv', l),
        phase: 'replay',
        phaseLabel: 'D 首步',
        layer: l,
        layerCount: numLayers,
        title: hisparseMode
          ? `位置 ${plan.last} · Q / KV 投影 → 写 NPU Indexer & 镜像写 Host Source`
          : `位置 ${plan.last} · ${replayNeedsPcpKvGather ? 'Q / KV 投影' : 'Q / KV 投影与写 KVCache'}`,
        description: hisparseMode
          ? `投影位置 ${plan.last} 的 Q、Main KV 与 Indexer KV：本地写入各卡${multi ? ` L${l}` : ''} NPU Indexer，并经 Eager Host Mirroring 同步写入共享 Host Source（${hisparsePush ? `补齐被边界页裁剪留出的位置 ${plan.last}` : `写入位置 ${plan.last}`}，共 ${prompt} 行），释放 X。`
          : replayNeedsPcpKvGather
            ? `投影位置 ${plan.last} 的 Q 与 KV，释放 X。`
            : `投影位置 ${plan.last} 的 Q、KV，本地${targetCacheRanksText(decodeStage, plan.last)}${multi ? ` L${l}` : ''} KVCache（集齐 ${prompt} 行），释放 X。`,
        stages: replayStages(
          domain({
            embed: 'released',
            x0: decodeStage.sp ? 'released' : 'empty',
            x: 'released',
            q: 'active',
            kv: 'active',
            layerCaches: replayNeedsPcpKvGather ? dReplayCache : withLayer(dReplayCache, l, 'active'),
          }),
          { activeWeights: qkvWeights(decodeStage) },
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        hostLayers: replayHostActive,
        handoff: 'done',
        nextTokenReady: false,
        justSampledNext: false,
        focusPos: plan.last,
      })
      if (hisparseMode && hostState) {
        stampedHostIdx = steps.length
        hostState[l].replay = 'resident'
      }

      if (replayNeedsPcpKvGather) {
        steps.push({
          id: lid('d-replay-kv-ag', l),
          phase: 'replay',
          phaseLabel: 'D 首步',
          layer: l,
          layerCount: numLayers,
          title: `位置 ${plan.last} · PCP AllGather KV`,
          description: `pcp_rank 0 的新 KV 沿 pcp_group 平移复制到同组其余卡的 KV 行。`,
          stages: replayStages(
            domain({
              embed: 'released',
              x0: decodeStage.sp ? 'released' : 'empty',
              x: 'released',
              q: 'resident',
              kv: 'receiving',
              kvExpanded: true,
              layerCaches: dReplayCache,
            }),
          ),
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          commOp: { kind: 'pcp-allgather-kv', side: 'D', domain: 'replay', label: 'PCP AllGather KV' },
          handoff: 'done',
          nextTokenReady: false,
          justSampledNext: false,
          focusPos: plan.last,
        })

        steps.push({
          id: lid('d-replay-kv-cache', l),
          phase: 'replay',
          phaseLabel: 'D 首步',
          layer: l,
          layerCount: numLayers,
          title: `位置 ${plan.last} · 写入 KVCache`,
          description: `各副本本地将新 KV 写入${multi ? ` L${l} ` : ''}绿色 KVCache（集齐 ${prompt} 行），释放临时 KV。`,
          stages: replayStages(
            domain({
              embed: 'released',
              x0: decodeStage.sp ? 'released' : 'empty',
              x: 'released',
              q: 'resident',
              kv: 'released',
              layerCaches: withLayer(dReplayCache, l, 'active'),
            }),
          ),
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          handoff: 'done',
          nextTokenReady: false,
          justSampledNext: false,
          focusPos: plan.last,
        })
      }
      dReplayCache[l] = 'resident'

      const replaySparseSel = hisparseMode ? hisparseTopKPages(prompt, decodeStage.interleave, l) : null
      if (hisparseMode && hostState && replaySparseSel) {
        syncHostSnapshots()
        const hostsFetching = cloneHosts(hostState)!
        hostsFetching[l] = { ...hostsFetching[l], fetchingPositions: replaySparseSel.selectedPositions }
        steps.push({
          id: lid('d-replay-hisparse-fetch', l),
          phase: 'replay',
          phaseLabel: 'HiSparse 检索',
          layer: l,
          layerCount: numLayers,
          title: `位置 ${plan.last} · Indexer 选 Top-K 页 → 从 Host 加载 Main KV`,
          description: `HiSparse 稀疏检索：D 端 NPU Indexer 对全部 ${prompt} 行历史打分，选中 Top-K 页 ${formatSelectedPages(replaySparseSel)}（${replaySparseSel.selectedPositions.length}/${prompt} 行），仅将选中页从 CPU Host Source 加载至 NPU；其余 ${prompt - replaySparseSel.selectedPositions.length} 行留在 Host 跳过加载。`,
          stages: replayStages(
            domain({
              embed: 'released',
              x0: decodeStage.sp ? 'released' : 'empty',
              x: 'released',
              q: 'resident',
              kv: 'receiving',
              layerCaches: withLayer(dReplayCache, l, 'reading'),
              hisparseFetchPositions: replaySparseSel.selectedPositions,
            }),
            { readingHistoryLayer: l },
          ),
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          hostLayers: hostsFetching,
          commOp: { kind: 'hisparse-host-fetch', side: 'D', domain: 'replay', label: `L${l} Top-K Host → NPU`, layer: l },
          handoff: 'done',
          nextTokenReady: false,
          justSampledNext: false,
          focusPos: plan.last,
        })
        stampedHostIdx = steps.length
      }

      steps.push({
        id: lid('d-replay-attn', l),
        phase: 'replay',
        phaseLabel: 'D 首步',
        layer: l,
        layerCount: numLayers,
        title: hisparseMode ? `位置 ${plan.last} · Sparse Attention → 输出 O` : `位置 ${plan.last} · Attention → 输出 O`,
        description: hisparseMode && replaySparseSel
          ? `HiSparse 稀疏注意力：读取已从 Host 加载的 Top-K Main KV（${replaySparseSel.selectedPositions.length}/${prompt} 行）完成位置 ${plan.last} 注意力并经 W_UV 升维得输出 O，随后释放临时加载缓冲。`
          : `读${multi ? ` L${l} ` : ''} ${prompt} 行 KVCache 完成位置 ${plan.last} 注意力${decodeStage.model === 'mla' ? '并经 W_UV 升维' : ''}得输出 O，释放临时 KV。`,
        stages: replayStages(
          domain({
            embed: 'released',
            x0: decodeStage.sp ? 'released' : 'empty',
            x: 'released',
            q: 'reading',
            kv: hisparseMode ? 'reading' : 'released',
            layerCaches: hisparseMode ? dReplayCache : withLayer(dReplayCache, l, 'reading'),
            hisparseFetchPositions: replaySparseSel?.selectedPositions,
            o: 'active',
          }),
          {
            activeWeights: decodeStage.model === 'mla' ? (['W_UK_T', 'W_UV'] as WeightName[]) : [],
            readingHistoryLayer: hisparseMode ? undefined : l,
          },
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        handoff: 'done',
        nextTokenReady: false,
        justSampledNext: false,
        focusPos: plan.last,
      })

      const sampleOnReplayY = isLastLayer && !decodeStage.sp
      pushOutputProjectionStep(steps, {
        id: lid('d-replay-y', l),
        stage: decodeStage,
        domainKind: 'replay',
        phase: 'replay',
        phaseLabel: 'D 首步',
        layer: l,
        layerCount: numLayers,
        layerCaches: dReplayCache,
        titleTp: `位置 ${plan.last} · 输出投影 W_O + ${decodeStage.sp ? 'TP ReduceScatter（仅开启 SP 执行，SP 复用 tp_group）' : 'TP AllReduce'} → Y${sampleOnReplayY ? ` 并采样「${nextChar}」` : ''}`,
        titleSingle: `位置 ${plan.last} · 输出投影 W_O → Y${sampleOnReplayY ? ` 并采样「${nextChar}」` : ''}`,
        descSp: `仅开启 SP 执行，SP 复用 tp_group：O × W_O 得局部 Y_t，经 TP ReduceScatter 平移叠加变深并落于 tp_rank 0（释放 Q、O），进入 SP 区间。`,
        descAr: sampleOnReplayY
          ? `O × W_O 得局部 Y_t，经 TP AllReduce 平移叠加变深得 Y（释放 Q、O），采样解锁位置 ${prompt}「${nextChar}」。`
          : `O × W_O 得局部 Y_t，经 TP AllReduce 平移叠加变深得 L${l} 输出 Y，释放 Q、O。`,
        descSingle: sampleOnReplayY
          ? `O × W_O 得 Y（释放 Q、O），经 LM Head 采样解锁位置 ${prompt}「${nextChar}」。`
          : `O × W_O 得 L${l} 输出 Y，释放 Q、O。`,
        buildStages: replayStages,
        poolLayers: poolState,
        handoff: 'done',
        nextTokenReady: sampleOnReplayY,
        justSampledNext: sampleOnReplayY,
        producedToken: sampleOnReplayY
          ? { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' }
          : undefined,
        focusPos: plan.last,
      })

      pushSpZoneSteps(steps, {
        idPrefix: lid('d-replay', l),
        stage: decodeStage,
        domainKind: 'replay',
        phase: 'replay',
        phaseLabel: 'D 首步',
        layer: l,
        layerCount: numLayers,
        isLastLayer,
        layerCaches: dReplayCache,
        titlePrefix: `位置 ${plan.last}`,
        buildStages: replayStages,
        poolLayers: poolState,
        handoff: 'done',
        nextTokenReady: false,
        unlockOnExit: isLastLayer,
        exitSampleSuffix: ` 并采样「${nextChar}」`,
        producedTokenOnExit: { pos: prompt, char: nextChar, id: nextId, label: '首个生成 token' },
        focusPos: plan.last,
      })
    }
  }

  // --- Phase 3: Full Autoregressive Decode on position `prompt` (Layers 0 .. numLayers-1) ---
  const decodeLoadsFromPool = poolLayerwise && !hisparseMode && (!decodeStage || plan.prefix === prompt)

  const decodeBaseStages = (
    decodeDomain: DomainTracks,
    extra?: { activeWeights?: WeightName[]; embedActive?: boolean; readingHistoryLayer?: number; historyOverride?: CellPhase[] },
  ): Partial<Record<Side, StageStepState>> => {
    const historyLayer = extra?.readingHistoryLayer
    if (decodeStage) {
      const prefixCaches = extra?.historyOverride
        ? extra.historyOverride
        : historyLayer !== undefined && plan.prefix > 0
          ? withLayer(dPrefixCache, historyLayer, 'reading')
          : dPrefixCache
      const replayCaches = historyLayer !== undefined && plan.prefix < prompt
        ? withLayer(dReplayCache, historyLayer, 'reading')
        : dReplayCache
      return {
        P: stageState({ prefill: makePSettled() }),
        D: stageState({
          prefill: domain({ layerCaches: prefixCaches }),
          replay: plan.prefix < prompt ? makeDReplaySettled(replayCaches) : emptyDomain,
          decode: decodeDomain,
          activeWeights: extra?.activeWeights ?? [],
          embedActive: extra?.embedActive ?? false,
        }),
      }
    }
    const rPrefillCaches = extra?.historyOverride
      ? extra.historyOverride
      : historyLayer !== undefined
        ? withLayer(pCache, historyLayer, 'reading')
        : pCache
    return {
      R: stageState({
        prefill: makePSettled(rPrefillCaches),
        decode: decodeDomain,
        activeWeights: extra?.activeWeights ?? [],
        embedActive: extra?.embedActive ?? false,
      }),
    }
  }

  const nextEmbedOwner = embeddingOwner(activeDecode, nextId)
  pushEmbedAndNormSteps(steps, {
    prefix: 'd',
    stage: activeDecode,
    domainKind: 'decode',
    phase: 'decode',
    phaseLabel: 'Decode',
    titlePrefix: `位置 ${prompt}`,
    embedDesc:
      `${decodeStage && plan.prefix < prompt ? '释放上步 Y；' : ''}${dSide}${nextEmbedOwner.rank} 命中 vocab shard（ID ${nextId}），其余卡输出零向量。`,
    rsDescTwoStep:
      `Vocab Parallel 利用 E[id] 与 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 将 ${dSide}${nextEmbedOwner.rank} 命中的完整词向量分回目标 pcp_rank（另一 tp_rank 为 0，待 TP AllReduce）。`,
    rsDescSingle:
      'Vocab Parallel 利用 E[id] 与 0 向量求和的固定算子实现静态图捕获：沿 pcp_group 将完整词向量分回目标 pcp_rank 的 Embedding。',
    normDesc: `各卡本地对 Embedding 做 RMSNorm 得到输入 X${activeDecode.sp ? '（SP 仅落于 tp_rank 0）' : ''}，释放 Embedding 缓冲。`,
    spDesc: 'tp_rank 0 的单 token 方块垂直平移复制到同 tp_group 其余卡，补齐完整输入 X。',
    buildStages: decodeBaseStages,
    poolLayers: poolState,
    layerCount: numLayers,
    handoff: 'done',
    nextTokenReady: true,
  })
  const decodeEmbedStep = steps.find(st => st.id === 'd-embed')
  if (decodeEmbedStep) decodeEmbedStep.title = `位置 ${prompt}「${nextChar}」· Embedding 查表`

  const decodeNeedsPcpKvGather = activeDecode.pcp > 1 && activeDecode.dcp === 1
  const decodeExchange = activeDecode.dcp > activeDecode.pcp
  const decodeGatherPcp = activeDecode.dcp > 1 && activeDecode.pcp > 1
  const exChannel = activeDecode.pcp > 1 ? 'TP' : 'DCP'

  for (let l = 0; l < numLayers; l++) {
    const isLastLayer = l === numLayers - 1
    if (l > 0) {
      steps.push({
        id: `d-l${l}-x`,
        phase: 'decode',
        phaseLabel: 'Decode',
        layer: l,
        layerCount: numLayers,
        title: activeDecode.sp ? `位置 ${prompt} · SP · Residual + Input RMSNorm → X` : `位置 ${prompt} · 残差 / FFN → X`,
        description: activeDecode.sp
          ? `SP 区间：tp_rank 0 原地将 L${l - 1} 输出 Y'' 与残差相加并做 Input RMSNorm，生成 L${l} 输入 X' = RMSNorm(Y'' + Res)。`
          : `L${l - 1} 输出 Y 经残差、FFN 与 RMSNorm 进入 L${l}（L0–L${l - 1} KVCache 已更新至 ${prompt + 1} 行）。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: activeDecode.sp ? 'in-place' : 'active',
            y: activeDecode.sp ? 'reading' : 'empty',
            layerCaches: decodeCache,
          }),
        ),
        inPlaceOp: activeDecode.sp
          ? {
              side: dSide,
              domain: 'decode',
              track: 'x',
              formula: "X' = RMSNorm(Y'' + Res)",
              tag: 'SP',
              color: 'var(--x)',
            }
          : undefined,
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })

      if (activeDecode.sp) {
        steps.push({
          id: `d-l${l}-sp-gather`,
          phase: 'decode',
          phaseLabel: 'Decode',
          layer: l,
          layerCount: numLayers,
          title: `位置 ${prompt} · TP AllGather（仅开启 SP 执行，SP 复用 tp_group）`,
          description: `仅开启 SP 执行，SP 复用 tp_group：L${l} 将 tp_rank 0 的单 token X 补齐至同 tp_group 其余卡。`,
          stages: decodeBaseStages(
            domain({
              embed: 'released',
              x0: 'released',
              x: 'receiving',
              spExpanded: true,
              layerCaches: decodeCache,
            }),
          ),
          pool: poolState?.[0],
          poolLayers: clonePools(poolState),
          commOp: { kind: 'tp-allgather-sp', side: dSide, domain: 'decode', label: 'TP AllGather (仅 SP · 复用 tp_group)' },
          handoff: 'done',
          nextTokenReady: true,
          justSampledNext: false,
        })
      }
    }

    // Layerwise Pool Load inside Decode (for Colocated reload OR P/D recompute='ignore' where Decode is D's 1st forward)
    if (decodeLoadsFromPool && poolState && (decodeStage ? hasTransfer : hasActiveCompute)) {
      const poolsNow = clonePools(poolState)!
      poolsNow[l] = { prefill: 'reading' }
      const historyReceiving = withLayer(decodeStage ? dPrefixCache : pCache, l, 'receiving')
      steps.push({
        id: multi ? `d-l${l}-pool-load` : (decodeStage ? 'd-pool-load' : 'r-pool-load'),
        phase: 'handoff',
        phaseLabel: '池化读取',
        layer: l,
        layerCount: numLayers,
        title: `${dSide} · 从池化 Store 读取前缀 (wait_for_layer_load)`,
        description: decodeStage
          ? `进入 L${l} 前调用 wait_for_layer_load：D 端各卡从池化 Store L${l} 通道并发拉取 ${transferSpanText} 前缀 KVCache（后台同步预取下一层）。`
          : `模拟 HBM 换出重载或后续请求命中前缀：进入 L${l} 前调用 wait_for_layer_load 从池化 Store L${l} 通道拉回 ${putSpanText} KVCache。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'resident',
            layerCaches: decodeCache,
          }),
          { historyOverride: historyReceiving },
        ),
        pool: poolsNow[0],
        poolLayers: poolsNow,
        commOp: { kind: 'pool-load', side: dSide, domain: 'prefill', label: `L${l} Pool Load`, layer: l },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
      if (decodeStage) dPrefixCache[l] = 'resident'
    }

    steps.push({
      id: lid('d-qkv', l),
      phase: 'decode',
      phaseLabel: 'Decode',
      layer: l,
      layerCount: numLayers,
      title: `位置 ${prompt} · Q / ${activeDecode.model === 'mla' ? '压缩 KV' : 'K、V'} 投影`,
      description: `投影位置 ${prompt} 的本地 Q 头与${activeDecode.model === 'mla' ? '共享压缩 KV' : ' KV 头'}，释放输入 X。`,
      stages: decodeBaseStages(
        domain({
          embed: 'released',
          x0: activeDecode.sp ? 'released' : 'empty',
          x: 'released',
          q: 'active',
          kv: 'active',
          layerCaches: decodeCache,
        }),
        { activeWeights: qkvWeights(activeDecode) },
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: 'done',
      nextTokenReady: true,
      justSampledNext: false,
    })

    if (decodeNeedsPcpKvGather) {
      steps.push({
        id: lid('d-kv-ag', l),
        phase: 'decode',
        phaseLabel: 'Decode',
        layer: l,
        layerCount: numLayers,
        title: `位置 ${prompt} · PCP AllGather KV`,
        description: `pcp_rank 0 的新 KV 沿 pcp_group 平移复制到同组其余卡的 KV 行，补齐各副本待写入的 KV。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'released',
            q: 'resident',
            kv: 'receiving',
            kvExpanded: true,
            layerCaches: decodeCache,
          }),
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: { kind: 'pcp-allgather-kv', side: dSide, domain: 'decode', label: 'PCP AllGather KV' },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
    }

    if (hisparseMode && hostState) syncHostSnapshots()
    const decodeHostActive = hisparseMode && hostState ? cloneHosts(hostState)! : undefined
    if (decodeHostActive) decodeHostActive[l] = { ...decodeHostActive[l], decode: 'active' }
    steps.push({
      id: lid('d-kv-cache', l),
      phase: 'decode',
      phaseLabel: 'Decode',
      layer: l,
      layerCount: numLayers,
      title: hisparseMode
        ? `位置 ${prompt} · 追加写 NPU Indexer & 镜像写 Host Source`
        : `位置 ${prompt} · 追加写入 KVCache`,
      description: hisparseMode
        ? `将新生成位置 ${prompt} 的 Indexer KV 追加写入各卡${multi ? ` L${l}` : ''} NPU Indexer，并同步将 Main KV 镜像写入共享 Host Source（共 ${prompt + 1} 行），释放临时 KV 激活。`
        : `各卡本地将新行${targetCacheRanksText(activeDecode, prompt)}${multi ? ` L${l}` : ''} KVCache（全局共 ${prompt + 1} 行），随后释放临时 KV 激活` +
          (kvPool ? '（Decode 单步新 token 默认驻留 HBM，凑满整块后可由 save_decode_cache 异步写池）。' : '。'),
      stages: decodeBaseStages(
        domain({
          embed: 'released',
          x0: activeDecode.sp ? 'released' : 'empty',
          x: 'released',
          q: 'resident',
          kv: 'released',
          layerCaches: withLayer(decodeCache, l, 'active'),
        }),
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      hostLayers: decodeHostActive,
      handoff: 'done',
      nextTokenReady: true,
      justSampledNext: false,
    })
    if (hisparseMode && hostState) {
      stampedHostIdx = steps.length
      hostState[l].decode = 'resident'
    }
    decodeCache[l] = 'resident'

    const decodeSparseSel = hisparseMode ? hisparseTopKPages(prompt + 1, activeDecode.interleave, l) : null
    if (hisparseMode && hostState && decodeSparseSel) {
      syncHostSnapshots()
      const hostsFetching = cloneHosts(hostState)!
      hostsFetching[l] = { ...hostsFetching[l], fetchingPositions: decodeSparseSel.selectedPositions }
      steps.push({
        id: lid('d-hisparse-fetch', l),
        phase: 'decode',
        phaseLabel: 'HiSparse 检索',
        layer: l,
        layerCount: numLayers,
        title: `位置 ${prompt} · Indexer 选 Top-K 页 → 从 Host 加载 Main KV`,
        description: `HiSparse 稀疏检索：D 端 NPU Indexer 对全部 ${prompt + 1} 行历史打分，选中 Top-K 页 ${formatSelectedPages(decodeSparseSel)}（${decodeSparseSel.selectedPositions.length}/${prompt + 1} 行），仅将选中页从 CPU Host Source 加载至 NPU；其余 ${prompt + 1 - decodeSparseSel.selectedPositions.length} 行留在 Host 跳过加载。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'released',
            q: 'resident',
            kv: 'receiving',
            layerCaches: withLayer(decodeCache, l, 'reading'),
            hisparseFetchPositions: decodeSparseSel.selectedPositions,
          }),
          { readingHistoryLayer: l },
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        hostLayers: hostsFetching,
        commOp: { kind: 'hisparse-host-fetch', side: 'D', domain: 'decode', label: `L${l} Top-K Host → NPU`, layer: l },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
      stampedHostIdx = steps.length
    }

    if (decodeExchange) {
      steps.push({
        id: lid('d-q-gather', l),
        phase: 'decode',
        phaseLabel: 'Decode',
        layer: l,
        layerCount: numLayers,
        title: `位置 ${prompt} · ${exChannel} AllGather Q`,
        description: `${activeDecode.model === 'mla' ? '经 W_UKᵀ 吸收后，' : ''}沿 ${exChannel === 'TP' ? 'tp_group' : 'dcp_group'} 将各卡 Q 头方块平移复制给同组其余卡，使每卡拥有完整 Q 头以读取本地 dcp_rank 的 KVCache。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'released',
            q: 'resident',
            kv: 'released',
            layerCaches: decodeCache,
          }),
          { activeWeights: activeDecode.model === 'mla' ? ['W_UK_T'] : [] },
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: { kind: 'decode-allgather-q', side: dSide, domain: 'decode', label: `${exChannel} AllGather Q` },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
    }

    steps.push({
      id: lid('d-attn', l),
      phase: 'decode',
      phaseLabel: 'Decode',
      layer: l,
      layerCount: numLayers,
      title: hisparseMode
        ? `位置 ${prompt} · Sparse Attention → 输出 O`
        : `位置 ${prompt} · ${activeDecode.dcp > 1 ? 'DCP Partial Attention → 局部 O' : '本地 Attention → 输出 O'}`,
      description: hisparseMode && decodeSparseSel
        ? `HiSparse 稀疏注意力：W_UKᵀ 变换 Q，仅读取从 Host Source 加载的 Top-K Main KV（${decodeSparseSel.selectedPositions.length}/${prompt + 1} 行）完成注意力并经 W_UV 升维得 O，随后释放临时加载缓冲。`
        : activeDecode.dcp > 1
          ? `各卡读取本地${multi ? ` L${l}` : ''} dcp_rank 的 KVCache（全局 ${prompt + 1} 行），在 O 行算出浅色局部输出 [Z_s, ℓ_s]。`
          : `${activeDecode.model === 'mla' ? 'W_UKᵀ 变换 Q，' : ''}读取本地${multi ? ` L${l}` : ''} ${prompt + 1} 行 KVCache 完成注意力${activeDecode.model === 'mla' ? '并经 W_UV 升维得 O' : '得 O'}。`,
      stages: decodeBaseStages(
        domain({
          embed: 'released',
          x0: activeDecode.sp ? 'released' : 'empty',
          x: 'released',
          q: 'reading',
          kv: hisparseMode ? 'reading' : 'released',
          layerCaches: hisparseMode ? decodeCache : withLayer(decodeCache, l, 'reading'),
          hisparseFetchPositions: decodeSparseSel?.selectedPositions,
          o: activeDecode.dcp > 1 ? 'partial' : 'active',
        }),
        {
          activeWeights: activeDecode.model === 'mla'
            ? (activeDecode.dcp > 1 ? (decodeExchange ? [] : ['W_UK_T']) : ['W_UK_T', 'W_UV'])
            : [],
          readingHistoryLayer: hisparseMode ? undefined : l,
        },
      ),
      pool: poolState?.[0],
      poolLayers: clonePools(poolState),
      handoff: 'done',
      nextTokenReady: true,
      justSampledNext: false,
    })

    if (decodeExchange) {
      steps.push({
        id: lid('d-a2a', l),
        phase: 'decode',
        phaseLabel: 'Decode',
        layer: l,
        layerCount: numLayers,
        title: `位置 ${prompt} · ${exChannel} AllToAll（交换局部 O）`,
        description: `沿 ${exChannel === 'TP' ? 'tp_group' : 'dcp_group'} 在 O 行按 Q 头平移交换各 dcp_rank 的局部结果 [Z_s, ℓ_s]，每卡收齐本卡 Q 头的贡献并释放 Q。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'released',
            q: 'released',
            kv: 'released',
            layerCaches: decodeCache,
            o: 'partial',
          }),
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: { kind: 'decode-alltoall', side: dSide, domain: 'decode', label: `${exChannel} AllToAll` },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
    }

    if (activeDecode.dcp > 1) {
      steps.push({
        id: lid('d-lse', l),
        phase: 'decode',
        phaseLabel: 'Decode',
        layer: l,
        layerCount: numLayers,
        title: `位置 ${prompt} · ${decodeGatherPcp ? 'PCP AllGather + LSE 合并 → O' : 'LSE 合并 → O'}`,
        description: decodeGatherPcp
          ? `沿 pcp_group 在 O 行将各 dcp_rank 的 [Z_s, ℓ_s] 平移叠加，按 LSE 加权合并变深${activeDecode.model === 'mla' ? '并经 W_UV 升维得完整 O' : '得完整 O'}。`
          : `在 O 行按各 dcp_rank 的 Softmax 分母 LSE 加权合并变深${activeDecode.model === 'mla' ? '并经 W_UV 升维得完整 O' : '得完整 O'}。`,
        stages: decodeBaseStages(
          domain({
            embed: 'released',
            x0: activeDecode.sp ? 'released' : 'empty',
            x: 'released',
            q: 'released',
            kv: 'released',
            layerCaches: decodeCache,
            o: 'reducing',
          }),
          { activeWeights: activeDecode.model === 'mla' ? ['W_UV'] : [] },
        ),
        pool: poolState?.[0],
        poolLayers: clonePools(poolState),
        commOp: {
          kind: decodeGatherPcp ? 'decode-pcp-lse' : 'decode-lse-local',
          side: dSide,
          domain: 'decode',
          label: decodeGatherPcp ? 'PCP AllGather + LSE' : 'LSE 合并',
        },
        handoff: 'done',
        nextTokenReady: true,
        justSampledNext: false,
      })
    }

    pushOutputProjectionStep(steps, {
      id: lid('d-y', l),
      stage: activeDecode,
      domainKind: 'decode',
      phase: 'decode',
      phaseLabel: 'Decode',
      layer: l,
      layerCount: numLayers,
      layerCaches: decodeCache,
      titleTp: `位置 ${prompt} · 输出投影 W_O + ${activeDecode.sp ? 'TP ReduceScatter（仅开启 SP 执行，SP 复用 tp_group）' : 'TP AllReduce'} → Y`,
      titleSingle: `位置 ${prompt} · 输出投影 W_O → 输出 Y`,
      descSp: `仅开启 SP 执行，SP 复用 tp_group：O × W_O 得浅色局部 Y_t，同时经 TP ReduceScatter 平移叠加到 tp_rank 0（相加变深）并释放 Q、O，绿色 KVCache 留存 ${prompt + 1} 行。`,
      descAr: `O × W_O 得浅色局部 Y_t，经 TP AllReduce 彼此平移叠加（相加变深）得完整 Y 并释放 Q、O，绿色 KVCache 留存 ${prompt + 1} 行。`,
      descSingle: `单卡 O × W_O 直接得完整 Y，释放 Q、O，绿色 KVCache 留存 ${prompt + 1} 行。`,
      buildStages: decodeBaseStages,
      poolLayers: poolState,
      handoff: 'done',
      nextTokenReady: true,
    })

    pushSpZoneSteps(steps, {
      idPrefix: lid('d', l),
      stage: activeDecode,
      domainKind: 'decode',
      phase: 'decode',
      phaseLabel: 'Decode',
      layer: l,
      layerCount: numLayers,
      isLastLayer,
      layerCaches: decodeCache,
      titlePrefix: `位置 ${prompt}`,
      buildStages: decodeBaseStages,
      poolLayers: poolState,
      handoff: 'done',
      nextTokenReady: true,
    })
  }

  steps.push({
    id: 'd-sample',
    phase: 'done',
    phaseLabel: '生成新 Token',
    layerCount: numLayers,
    title: `${dSide} Decode 完成 · 采样下一个 token`,
    description: hisparseMode
      ? `位置 ${prompt} 末层输出 Y 经 LM Head 采样出下一 token 并释放 Y。Decode 共享 Host Source（CPU）与各卡 NPU Indexer 均已保留 0–${prompt} 共 ${prompt + 1} 行${kvPool ? `，Prefill AscendStore 池化 Store 持久保存 ${plan.prefill} 行前缀供后续复用` : ''}。`
      : `位置 ${prompt} 末层输出 Y 经 LM Head 采样出下一 token 并释放 Y，${multi ? `${rangeLabel} 各层 ` : ''}KVCache 持久保留 0–${prompt} 共 ${prompt + 1} 行` +
        (kvPool ? `，池化 Store 持久保存 ${plan.prefill} 行前缀供后续复用。` : '。'),
    stages: decodeBaseStages(
      domain({
        embed: 'released',
        x0: activeDecode.sp ? 'released' : 'empty',
        x: 'released',
        q: 'released',
        kv: 'released',
        layerCaches: decodeCache,
        o: 'released',
        y: 'released',
      }),
    ),
    pool: poolState?.[0],
    poolLayers: clonePools(poolState),
    handoff: 'done',
    nextTokenReady: true,
    justSampledNext: false,
    producedToken: afterNextChar
      ? { pos: afterNextPos, char: afterNextChar, id: afterNextId, label: '下一生成 token' }
      : { pos: afterNextPos, char: 'EOS', label: '序列结束' },
  })

  syncHostSnapshots()
  return steps
}

/**
 * Determine the visual lifecycle phase of a single track cell during step-by-step playback.
 * For KVCache tracks, pass `layerIdx` (0..layers-1) to resolve that specific layer's lane.
 */
export function resolveCellPhase(
  step: ForwardStep | undefined,
  s: Stage,
  r: Rank,
  input: TokenInput,
  style: RankTrackKind,
  pos: number,
  baseActive: boolean,
  expandedActive: boolean,
  layerIdx = 0,
): { phase: CellPhase; spGathered: boolean } {
  const { prompt, prefix, last, startToken, reachesPromptEnd } = s.plan
  const isReplayPos = s.side === 'D' && reachesPromptEnd && prefix < prompt && pos === last
  const isUncoveredTailOnD = s.side === 'D' && pos >= prefix && pos < prompt && !isReplayPos

  if (pos === prompt && !reachesPromptEnd) return { phase: 'empty', spGathered: false }
  if (isUncoveredTailOnD) return { phase: 'empty', spGathered: false }

  if (!step) return { phase: baseActive ? 'resident' : 'empty', spGathered: false }
  const st = step.stages[s.side]
  if (!st) return { phase: 'empty', spGathered: false }

  const dom =
    pos === prompt
      ? st.decode
      : isReplayPos
        ? st.replay
        : st.prefill

  const isDecodeLike = pos === prompt || isReplayPos
  const hasTokenInput = hasInput(s, pos)

  if (style === 'embed') {
    if (!hasTokenInput || dom.embed === 'empty') return { phase: 'empty', spGathered: false }
    const layout: EmbedLayoutMode = dom.embedLayout ?? (dom.embed === 'released' ? 'pcp-row' : 'shard')
    if (layout === 'shard') {
      return { phase: baseActive ? dom.embed : 'empty', spGathered: false }
    }
    const owner = embeddingOwner(s, input.ids[pos])
    const pSpan: [number, number] = isDecodeLike
      ? [0, s.dcp > 1 ? s.pcp : 1]
      : prefillWindowOwners(startToken, s.tokens, s.pcp, s.dcp, pos)
    if (layout === 'pcp-scattered') {
      if (r.t !== owner.t) return { phase: 'empty', spGathered: false }
      if (within(r.p, pSpan)) {
        return { phase: r.id === owner.rank ? 'resident' : 'receiving', spGathered: false }
      }
      if (r.id === owner.rank) return { phase: 'clearing-solid', spGathered: false }
      return { phase: 'empty', spGathered: false }
    }
    if (!within(r.p, pSpan)) return { phase: 'empty', spGathered: false }
    if (dom.embed === 'reducing' && step.commOp?.kind === 'tp-allreduce-embed') {
      return { phase: r.t === owner.t ? 'resident' : 'receiving', spGathered: false }
    }
    return { phase: dom.embed, spGathered: false }
  }

  if (style === 'kv' && s.side === 'D') {
    const fetchDom = st.decode.hisparseFetchPositions
      ? st.decode
      : st.replay.hisparseFetchPositions
        ? st.replay
        : null
    if (fetchDom) {
      const hit = fetchDom.hisparseFetchPositions!.includes(pos)
      return { phase: hit ? fetchDom.kv : 'empty', spGathered: false }
    }
  }

  if (style === 'kv' && dom.kvExpanded) {
    if (!hasTokenInput) return { phase: 'empty', spGathered: false }
    if (baseActive) return { phase: 'resident', spGathered: false }
    return { phase: dom.kv, spGathered: true }
  }

  if (style === 'cache') {
    const tempOnThisLayer = dom.layerDcpTemp ? Boolean(dom.layerDcpTemp[layerIdx]) : Boolean(layerIdx === 0 && dom.dcpTempPrefix)
    if (tempOnThisLayer && isDcpTempPrefixPos(s, r, pos)) {
      return { phase: 'temp-gather', spGathered: false }
    }
    if (!baseActive) return { phase: 'empty', spGathered: false }
    const cachePhase = dom.layerCaches ? (dom.layerCaches[layerIdx] ?? 'empty') : (layerIdx === 0 ? dom.cache : 'empty')
    // Positions [0, req.start_token) are pre-cached / already transferred prior to this request:
    // resident from Step 0, never re-written or re-transferred, only read during Attention/Indexer scoring.
    if (pos < startToken) {
      const readingTransfer =
        step.commOp?.kind === 'pool-put' ||
        step.commOp?.kind === 'hisparse-pull-host' ||
        step.commOp?.kind === 'hisparse-pull-indexer'
      return { phase: cachePhase === 'reading' && !readingTransfer ? 'reading' : 'resident', spGathered: false }
    }
    return { phase: cachePhase, spGathered: false }
  }

  if (style === 'x' && s.sp && dom.spExpanded) {
    if (!expandedActive) return { phase: 'empty', spGathered: false }
    if (baseActive) return { phase: 'resident', spGathered: false }
    return { phase: dom.x, spGathered: true }
  }

  if (style === 'y' && s.sp && dom.yExpanded) {
    if (!expandedActive) return { phase: 'empty', spGathered: false }
    if (dom.y === 'partial') return { phase: 'partial', spGathered: false }
    if (dom.y === 'reducing') return { phase: baseActive ? 'reducing' : 'clearing', spGathered: false }
    if (dom.y === 'receiving') return { phase: baseActive ? 'resident' : 'receiving', spGathered: !baseActive }
    return { phase: baseActive ? dom.y : 'empty', spGathered: false }
  }

  if (!baseActive) return { phase: 'empty', spGathered: false }

  return { phase: dom[style], spGathered: false }
}

/**
 * Determine the lifecycle phase of a single token slot inside layer `layerIdx`'s KV Pool Store lane.
 */
export function resolvePoolCellPhase(
  step: ForwardStep | undefined,
  plan: Stage['plan'],
  pos: number,
  layerIdx = 0,
): CellPhase {
  if (pos < 0 || pos >= plan.prefill) return 'empty'
  if (!step) return 'resident'
  if (pos < plan.startToken) return 'resident'
  const layerState = step.poolLayers?.[layerIdx] ?? (layerIdx === 0 ? step.pool : undefined)
  if (!layerState) return 'empty'
  if (layerState.prefixPhase && pos < plan.prefix) return layerState.prefixPhase
  return layerState.prefill
}

/**
 * Determine the lifecycle phase of a single token slot inside layer `layerIdx`'s
 * Decode HiSparse Shared Host Source lane (CPU memory).
 */
export function resolveHostCellPhase(
  step: ForwardStep | undefined,
  plan: Stage['plan'],
  pos: number,
  layerIdx = 0,
): CellPhase {
  if (pos < 0 || pos > plan.prompt) return 'empty'
  const hasReplay = plan.reachesPromptEnd && plan.prefix < plan.prompt
  if (!step) {
    if (pos < plan.prefix) return 'resident'
    if (hasReplay && pos === plan.last) return 'resident'
    if (plan.reachesPromptEnd && pos === plan.prompt) return 'resident'
    return 'empty'
  }
  const layerState = step.hostLayers?.[layerIdx]
  if (!layerState) return 'empty'
  if (layerState.fetchingPositions?.includes(pos)) return 'reading'
  if (pos < plan.startToken) return 'resident'
  if (pos < plan.prefix) return layerState.prefix
  if (hasReplay && pos === plan.last) return layerState.replay
  if (plan.reachesPromptEnd && pos === plan.prompt) return layerState.decode
  return 'empty'
}
