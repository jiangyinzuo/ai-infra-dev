import type { KvManagerSnapshot } from './kvManagerModel.ts'
import type { PdSideModes } from './kvModelRegistry.ts'
import type { PdConfig, PdInspectedSide } from './kvPdBridge.ts'
import {
  REQ_D_ID,
  REQ_P_ID,
  allocateDecodeBlocks,
  allocatePrefillBlocks,
  buildPdWalkthroughCtx,
  buildPrefillReleaseBadges,
  buildPrefillUniformBadges,
  formatBlockIdList,
  labelPdSteadyRequests,
  makeClientIngress,
  makeHostBadges,
  makeReqD,
  makeReqP,
  releaseDecodeBlocks,
  releasePrefillBlocks,
  type PdClientIngressCard,
  type PdWalkthroughCtx,
} from './kvPdWalkthroughCtx.ts'
import type {
  WalkthroughBlockBadge,
  WalkthroughConnectorArrow,
  WalkthroughStepMeta,
} from './kvWalkthrough.ts'

export type { PdClientIngressCard } from './kvPdWalkthroughCtx.ts'

type PdRequestLifecycleTone = 'active' | 'lease' | 'waiting' | 'destroyed'

export interface PdRequestStatusBadge {
  label: string
  tone: PdRequestLifecycleTone
  tip: string
}

export interface PdWalkthroughFrame {
  step: number
  totalSteps: number
  steps: readonly WalkthroughStepMeta[]
  meta: WalkthroughStepMeta
  shortTitle: string
  apiBadge: string
  summary: string
  clientIngress: PdClientIngressCard
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  pRequestStatuses: Record<string, PdRequestStatusBadge>
  dRequestStatuses: Record<string, PdRequestStatusBadge>
  pIsReleasedStep: boolean
  dIsReleasedStep: boolean
  pBlockBadges: Record<number, WalkthroughBlockBadge>
  dBlockBadges: Record<number, WalkthroughBlockBadge>
  dHostBadges: Record<number, WalkthroughBlockBadge>
  focusSide: PdInspectedSide | null
  focusBlockId: number | null
  connectorArrows: readonly WalkthroughConnectorArrow[]
}

export const PD_PULL_STEPS: readonly WalkthroughStepMeta[] = [
  { index: 0, l1Id: 'init', l1Label: '初始态', l2Id: 'pd-init', l2Label: '稳态基线', l3Label: 'P 端与 D 端各自独立运行稳态请求', shortTitle: '初始态' },
  { index: 1, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-req-init', l2Label: '初始化请求 C', l3Label: '1. 客户端请求 C 接入 MindIE-Motor Coordinator（P/D 均尚未建 Request）', shortTitle: '请求 C：接入 Coordinator' },
  { index: 2, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-p-stage', l2Label: 'Prefill 计算与锁块', l3Label: '1. Coordinator 路由至 P 端，创建 req_P 并分配 P 端源物理块', shortTitle: 'req_P：P 端建表并分配源块' },
  { index: 3, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-p-stage', l2Label: 'Prefill 计算与锁块', l3Label: '2. P 端算完首 token，request_finished() 挂起租约（不调 _free_blocks）', shortTitle: 'req_P：租约挂起并回传 params' },
  { index: 4, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-pull-xfer', l2Label: 'Decode 建表与 Pull', l3Label: '1. Coordinator 转发至 D 端，新建 req_D 查 Automatic Prefix Caching 并分配目标块', shortTitle: 'req_D：D 端建表并分配目标块' },
  { index: 5, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-pull-xfer', l2Label: 'Decode 建表与 Pull', l3Label: '2. D 端发起 Mooncake 单边 READ 搬运未命中块（req_P 与 req_D 同时存活）', shortTitle: 'Mooncake Pull READ 跨机搬运' },
  { index: 6, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-pull-xfer', l2Label: 'Decode 建表与 Pull', l3Label: '3. D 端发 ZMQ DONE，P 端解除租约回收源块并销毁 req_P', shortTitle: 'ZMQ DONE 释放并销毁 req_P' },
  { index: 7, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-decode-end', l2Label: 'Decode 生成与回收', l3Label: '1. req_P 已消失；D 端 req_D 进入 RUNNING 自回归 Decode', shortTitle: 'req_D：Decode 生成' },
  { index: 8, l1Id: 'pd_req_c', l1Label: '请求 C (Pull)', l2Id: 'pd-decode-end', l2Label: 'Decode 生成与回收', l3Label: '2. req_D 结束，D 端回收物理块（尾块退队头、满块挂 MRU）并销毁 req_D', shortTitle: 'req_D：D 端释放并销毁' },
]

export const PD_PUSH_STEPS: readonly WalkthroughStepMeta[] = [
  { index: 0, l1Id: 'init', l1Label: '初始态', l2Id: 'pd-init', l2Label: '稳态基线', l3Label: 'P 端与 D 端各自独立运行稳态请求', shortTitle: '初始态' },
  { index: 1, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-req-init', l2Label: '初始化请求 C', l3Label: '1. 客户端请求 C 接入 MindIE-Motor Coordinator（P/D 均尚未建 Request）', shortTitle: '请求 C：接入 Coordinator' },
  { index: 2, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-d-prealloc', l2Label: 'Decode 预占位与派发', l3Label: '1. Push 模式 D 端先创建 req_D，命中 Automatic Prefix Caching 块 0 并预占目标槽位', shortTitle: 'req_D：D 端先建表预占位' },
  { index: 3, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-d-prealloc', l2Label: 'Decode 预占位与派发', l3Label: '2. D 端经 Metaserver 下发目标块表，P 端此时创建 req_P 并分配源块', shortTitle: 'req_P：派发 P 端建表分配' },
  { index: 4, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-push-xfer', l2Label: 'Prefill 逐层 Push', l3Label: '1. P 端逐层计算并单边 WRITE 推送至 D 端预留槽位', shortTitle: 'Mooncake Push WRITE 逐层推送' },
  { index: 5, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-push-xfer', l2Label: 'Prefill 逐层 Push', l3Label: '2. wait_for_save() + DONE 通知，P 端源块立刻释放并销毁 req_P', shortTitle: 'Push 完成立刻销毁 req_P' },
  { index: 6, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-decode-end', l2Label: 'Decode 生成与回收', l3Label: '1. req_P 已消失；D 端 req_D 进入 RUNNING 自回归 Decode', shortTitle: 'req_D：Decode 生成' },
  { index: 7, l1Id: 'pd_req_c', l1Label: '请求 C (Push)', l2Id: 'pd-decode-end', l2Label: 'Decode 生成与回收', l3Label: '2. req_D 结束，D 端回收物理块（尾块退队头、满块挂 MRU）并销毁 req_D', shortTitle: 'req_D：D 端释放并销毁' },
]

type FramePatch = Pick<PdWalkthroughFrame, 'apiBadge' | 'summary' | 'clientIngress'> &
  Partial<
    Pick<
      PdWalkthroughFrame,
      | 'pRequestStatuses'
      | 'dRequestStatuses'
      | 'pIsReleasedStep'
      | 'dIsReleasedStep'
      | 'pBlockBadges'
      | 'dBlockBadges'
      | 'dHostBadges'
      | 'focusSide'
      | 'focusBlockId'
      | 'connectorArrows'
    >
  >

function makeFrame(
  ctx: PdWalkthroughCtx,
  steps: readonly WalkthroughStepMeta[],
  step: number,
  patch: FramePatch,
): PdWalkthroughFrame {
  return {
    step,
    totalSteps: steps.length,
    steps,
    meta: steps[step],
    shortTitle: steps[step].shortTitle,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pRequestStatuses: {},
    dRequestStatuses: {},
    pIsReleasedStep: false,
    dIsReleasedStep: false,
    pBlockBadges: {},
    dBlockBadges: {},
    dHostBadges: {},
    focusSide: null,
    focusBlockId: null,
    connectorArrows: [],
    ...patch,
  }
}

function buildTransferStepVisuals(ctx: PdWalkthroughCtx, isPush: boolean): {
  apiBadge: string
  summary: string
  arrows: WalkthroughConnectorArrow[]
} {
  const op = isPush ? 'WRITE' : 'READ'
  const srcId = ctx.pTransferSrc
  const heteroNote =
    ctx.pLogicalBs !== ctx.dLogicalBs
      ? `（P 端 ${ctx.pTotalBlocks} 逻辑块 [${ctx.pLogicalBs} tokens/块] → D 端 3 逻辑块 [${ctx.dLogicalBs} tokens/块]）`
      : ''

  if (ctx.hasHiSparse && ctx.h1 !== null) {
    const isComponentMajorP = ctx.pSnap.mainKvFormat === 'bf16' || ctx.pSnap.mainKvFormat === 'hif8'
    return {
      apiBadge: isPush
        ? 'P: save_kv_layer() → Mooncake D2H WRITE (Host) + D2D WRITE (Indexer)'
        : 'D: start_load_kv() → Mooncake D2H READ (Host) + D2D READ (Indexer)',
      summary:
        `D 端块 0 已命中跳过；Mooncake 仅搬运未命中块 1、2${heteroNote}：Main MLA 写 D 端 Host #${ctx.h1}、#${ctx.h2}，Indexer 写 HBM #${ctx.d1}、#${ctx.d2}` +
        (isComponentMajorP ? '；HiSparse (_reorder_host_pages) CPU 原地重排 [NoPE|RoPE] → 逐 token' : ''),
      arrows: [
        { id: `pd-wt-d2h-${srcId}-${ctx.h1}`, fromAnchor: `p-slab-${srcId}`, toAnchor: `d-host-${ctx.h1}`, fromSide: 'right', toSide: 'left', label: `Mooncake D2H ${op}`, color: '#1a5b94', curveStyle: 'cross_col', labelDy: -14 },
        { id: `pd-wt-idx-${srcId}-${ctx.d1}`, fromAnchor: `p-slab-${srcId}`, toAnchor: `slab-${ctx.d1}`, fromSide: 'right', toSide: 'left', label: 'Mooncake Indexer D2D', color: '#2d62c6', curveStyle: 'cross_col', labelDy: 14 },
      ],
    }
  }

  if (ctx.transformLabel) {
    return {
      apiBadge: isPush
        ? `P: save_kv_layer() → TransformExecutor(${ctx.transformLabel}) + WRITE`
        : `D: start_load_kv() → READ + TransformExecutor(${ctx.transformLabel})`,
      summary: isPush
        ? `D 端块 0 已命中跳过；P 端经 Mooncake TransformExecutor (${ctx.transformLabel}) 在 2×2 MiB staging 上压缩后单边 WRITE 至 D 端 #${ctx.d1}、#${ctx.d2}（Indexer 旁路裸传）`
        : `D 端块 0 已命中跳过；D 端单边 READ 至 2×2 MiB staging 后由 Mooncake TransformExecutor (${ctx.transformLabel}) 流水线转码落盘 #${ctx.d1}、#${ctx.d2}（Indexer 旁路裸传）`,
      arrows: [
        { id: `pd-wt-tf-${srcId}-${ctx.d1}`, fromAnchor: `p-slab-${srcId}`, toAnchor: `slab-${ctx.d1}`, fromSide: 'right', toSide: 'left', label: isPush ? `P 端 ${ctx.transformLabel} + WRITE` : `Mooncake READ + ${ctx.transformLabel}`, color: '#b26219', curveStyle: 'cross_col' },
      ],
    }
  }

  const gqaNote =
    ctx.sideModes.pMode === 'paged'
      ? `（Mooncake 按 head 切段，tp_size=${ctx.pdConfig.pParallel.tpSize} → ${ctx.pdConfig.dParallel.tpSize}）`
      : ctx.pdConfig.pParallel.dcpSize > 1
        ? `（Mooncake 汇聚 P 端 dcp_size=${ctx.pdConfig.pParallel.dcpSize} 分片）`
        : ''
  return {
    apiBadge: isPush ? 'P: save_kv_layer() → batch_transfer_sync(WRITE)' : 'D: start_load_kv() → batch_transfer_sync(READ)',
    summary: `D 端块 0 本地命中跳过传输；Mooncake 单边 ${op} 从 P 端 ${formatBlockIdList(ctx.pBlockIds)} 搬入 D 端 #${ctx.d1}、#${ctx.d2}${heteroNote}${gqaNote}`,
    arrows: [
      { id: `pd-wt-d2d-${srcId}-${ctx.d1}`, fromAnchor: `p-slab-${srcId}`, toAnchor: `slab-${ctx.d1}`, fromSide: 'right', toSide: 'left', label: `Mooncake D2D ${op}`, color: '#2d62c6', curveStyle: 'cross_col' },
    ],
  }
}

function buildDecodeAllocArrows(args: {
  idPrefix: string
  d0: number
  d1: number
  hitLabel: string
  allocLabel: string
  allocColor: string
}): WalkthroughConnectorArrow[] {
  return [
    { id: `${args.idPrefix}-coord-to-d`, fromAnchor: 'pd-coord', toAnchor: `d-req-box-${REQ_D_ID}`, fromSide: 'bottom', toSide: 'left', label: 'coord → D (do_remote_prefill)', color: '#1d4ed8', dashed: true, curveStyle: 'coord_under' },
    { id: `${args.idPrefix}-hit-${args.d0}`, fromAnchor: `d-bt-${REQ_D_ID}-0`, toAnchor: `slab-${args.d0}`, fromSide: 'bottom', toSide: 'top', label: args.hitLabel, color: '#047857', curveStyle: 'cross_col' },
    { id: `${args.idPrefix}-alloc-${args.d1}`, fromAnchor: 'fq-head', toAnchor: `slab-${args.d1}`, fromSide: 'left', toSide: 'left', label: args.allocLabel, color: args.allocColor, curveStyle: 'col3_left_arc' },
  ]
}

function buildReqCInitStep(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], isPush: boolean): PdWalkthroughFrame {
  return makeFrame(ctx, steps, 1, {
    apiBadge: 'Client → mindie-motor-coord: POST /v1/chat/completions (req_c)',
    summary: isPush
      ? `客户端请求 C（${ctx.reqCTokens} tokens）到达 MindIE-Motor Coordinator；此时 P/D 两端均尚未创建 Request、Logical Block 与 BlockTable，下一步 Push 模式将先发往 D 端建 req_D 预占位`
      : `客户端请求 C（${ctx.reqCTokens} tokens）到达 MindIE-Motor Coordinator；此时 P/D 两端均尚未创建 Request、Logical Block 与 BlockTable，下一步 Pull 模式将先发往 P 端建 req_P`,
    clientIngress: makeClientIngress(ctx.reqCTokens, 'sent', 'POST /v1/chat/completions (stream=True)，等待 Coordinator 分发', true),
    connectorArrows: [
      { id: 'pd-wt-client-to-coord', fromAnchor: 'pd-client-req-c', toAnchor: 'pd-coord', fromSide: 'bottom', toSide: 'top', label: '请求 C 接入', color: '#1d4ed8', dashed: true, curveStyle: 'cross_col' },
    ],
  })
}

function buildPdTransferFrame(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number, isPush: boolean): PdWalkthroughFrame {
  allocatePrefillBlocks(ctx)
  allocateDecodeBlocks(ctx, false)
  ctx.pSnap.requests.unshift(makeReqP(ctx, true))
  ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  const xfer = buildTransferStepVisuals(ctx, isPush)
  const pActiveBadge: WalkthroughBlockBadge = isPush ? { label: '逐层WRITE', tone: 'allocated' } : { label: 'READ源', tone: 'pending' }
  const dActiveBadge: WalkthroughBlockBadge = { label: isPush ? '接收落盘' : 'READ落盘', tone: 'allocated' }
  const pBlockBadges: Record<number, WalkthroughBlockBadge> = {}
  for (let idx = 0; idx < ctx.pBlockIds.length; idx++) {
    const id = ctx.pBlockIds[idx]
    pBlockBadges[id] = idx === 0 && ctx.pLogicalBs === ctx.dLogicalBs && ctx.pBlockIds.length > 1 ? { label: '已跳过', tone: 'freed_lifo' } : pActiveBadge
  }

  return makeFrame(ctx, steps, step, {
    apiBadge: xfer.apiBadge,
    summary: xfer.summary,
    clientIngress: makeClientIngress(
      ctx.reqCTokens,
      isPush ? 'sent' : 'ttft',
      isPush ? '等待 P 端逐层 WRITE 推送完成并产出首 token' : '已接收首 token (TTFT)，等待 D 端 Mooncake READ 完成续吐',
      false,
    ),
    pRequestStatuses: {
      [REQ_P_ID]: isPush
        ? { label: '逐层 Push WRITE', tone: 'active', tip: 'P 端边 Prefill 边经 Mooncake WRITE 推送至 D 端预留地址' }
        : { label: '租约挂起 (READ 源)', tone: 'lease', tip: 'req_P 仍留在 P.scheduler.requests 与 delayed_free_requests 中，保活源物理块供 D 端单边 READ' },
    },
    dRequestStatuses: {
      [REQ_D_ID]: {
        label: isPush ? 'WAITING_FOR_REMOTE_KVS (接收 WRITE)' : 'WAITING_FOR_REMOTE_KVS (READ 中)',
        tone: 'waiting',
        tip: 'D 端 req_D 处于 WAITING_FOR_REMOTE_KVS，等待跨机 KV 落盘后切入 RUNNING',
      },
    },
    pBlockBadges,
    dBlockBadges: { [ctx.d0]: { label: '本地命中', tone: 'survived' }, [ctx.d1]: dActiveBadge, [ctx.d2]: dActiveBadge },
    dHostBadges: makeHostBadges(ctx, null, { label: 'D2H写入', tone: 'allocated' }, { label: 'D2H写入', tone: 'allocated' }),
    focusSide: 'prefill',
    focusBlockId: ctx.pTransferSrc,
    connectorArrows: xfer.arrows,
  })
}

function buildPdDoneReleasePrefillFrame(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number, isPush: boolean): PdWalkthroughFrame {
  allocateDecodeBlocks(ctx, false)
  releasePrefillBlocks(ctx)
  ctx.pSnap.requests.unshift(makeReqP(ctx, false))
  ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  const srcId = ctx.pTransferSrc
  const connectorArrows: WalkthroughConnectorArrow[] = isPush
    ? [
        { id: `pd-wt-push-done-${srcId}-${ctx.d1}`, fromAnchor: `p-slab-${srcId}`, toAnchor: `slab-${ctx.d1}`, fromSide: 'right', toSide: 'left', label: 'P 端 DONE 通知就绪', color: '#047857', dashed: true, curveStyle: 'cross_col' },
        { id: 'pd-wt-push-ttft-to-client', fromAnchor: 'pd-coord', toAnchor: 'pd-client-req-c', fromSide: 'top', toSide: 'bottom', label: 'SSE 返回首 token (TTFT)', color: '#047857', dashed: true, curveStyle: 'cross_col' },
      ]
    : [
        { id: `pd-wt-done-${ctx.d1}-${srcId}`, fromAnchor: `slab-${ctx.d1}`, toAnchor: `p-slab-${srcId}`, fromSide: 'left', toSide: 'right', label: 'ZMQ DONE → P._free_blocks(req_P)', color: '#047857', dashed: true, curveStyle: 'cross_col' },
      ]

  return makeFrame(ctx, steps, step, {
    apiBadge: isPush
      ? 'P: wait_for_save() + _send_done() → P._free_blocks(req_P) + del requests[req_P]'
      : 'D: DONE_RECVING_MSG(req_P) → P._update_from_kv_xfer_finished() → _free_blocks(req_P)',
    summary: isPush
      ? `最后一层 WRITE 落盘后 P 端发 DONE 给 D 端，并立刻调用 _free_blocks(req_P) 回收 P 端源块 ${formatBlockIdList(ctx.pBlockIds)} 与销毁 req_P（无需长期租约）；D 端 req_D 就绪`
      : `D 端拉取完成通过 ZMQ 发送 DONE_RECVING_MSG(remote_request_id=req_P)；P 端解除租约调用 _free_blocks(req_P) 回收 ${formatBlockIdList(ctx.pBlockIds)} 并 del P.scheduler.requests[req_P]`,
    clientIngress: makeClientIngress(
      ctx.reqCTokens,
      'ttft',
      isPush ? 'P 端产出首 token 经 Coordinator SSE 返回（TTFT），D 端就绪接棒' : '跨机传输完成，P 端销毁 req_P，D 端 req_D 就绪',
      isPush,
    ),
    pRequestStatuses: {
      [REQ_P_ID]: {
        label: isPush ? '已销毁 (立即释放)' : '已销毁 (del requests[req_P])',
        tone: 'destroyed',
        tip: 'P.scheduler._free_blocks(req_P) 释放所有物理块并执行 del self.requests[req_P.id]',
      },
    },
    dRequestStatuses: {
      [REQ_D_ID]: { label: '就绪 (切入 RUNNING)', tone: 'active', tip: 'KV 已全部落盘，D 端将 req_D 从 WAITING_FOR_REMOTE_KVS 切入 RUNNING 队列' },
    },
    pIsReleasedStep: true,
    pBlockBadges: buildPrefillReleaseBadges(ctx),
    dBlockBadges: { [ctx.d0]: { label: '就绪', tone: 'survived' }, [ctx.d1]: { label: '就绪', tone: 'survived' }, [ctx.d2]: { label: '就绪', tone: 'survived' } },
    focusSide: isPush ? 'decode' : 'prefill',
    focusBlockId: isPush ? ctx.d1 : srcId,
    connectorArrows,
  })
}

function buildDecodeGenerateStep(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number): PdWalkthroughFrame {
  allocateDecodeBlocks(ctx, true)
  releasePrefillBlocks(ctx)
  ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], true))
  const dBlockBadges: Record<number, WalkthroughBlockBadge> = {
    [ctx.d0]: { label: 'Decode中', tone: 'survived' },
    [ctx.d1]: { label: '已写Hash', tone: 'allocated' },
    [ctx.d2]: { label: '尾块生成', tone: 'allocated' },
  }
  const dHostBadges: Record<number, WalkthroughBlockBadge> = {}
  const arrows: WalkthroughConnectorArrow[] = [
    { id: 'pd-wt-d-stream-to-coord', fromAnchor: `d-req-box-${REQ_D_ID}`, toAnchor: 'pd-coord', fromSide: 'left', toSide: 'bottom', label: 'D: 流式返回 tokens', color: '#047857', dashed: true, curveStyle: 'coord_under' },
    { id: 'pd-wt-coord-sse-to-client', fromAnchor: 'pd-coord', toAnchor: 'pd-client-req-c', fromSide: 'top', toSide: 'bottom', label: 'SSE 流式返回用户', color: '#047857', dashed: true, curveStyle: 'cross_col' },
  ]
  let apiBadge = 'D: cache_full_blocks(req_D) + execute_model(decode)'
  let summary = `P 端 req_P 已彻底销毁；D 端 req_D 为满块 #${ctx.d1} 写入链式 SHA-256 Hash，进入自回归 Decode 生成（尾块 #${ctx.d2} 未满，hash=None）`

  if (ctx.hasHiSparse && ctx.h1 !== null && ctx.resId !== null) {
    dHostBadges[ctx.h1] = { label: 'H2D源', tone: 'revived' }
    dBlockBadges[ctx.resId] = { label: 'H2D换入', tone: 'revived' }
    arrows.push({ id: `pd-wt-h2d-${ctx.h1}-${ctx.resId}`, fromAnchor: `d-host-${ctx.h1}`, toAnchor: `slab-${ctx.resId}`, fromSide: 'right', toSide: 'right', label: 'HiSparse H2D Top-K', color: '#047857', curveStyle: 'col3_right_arc' })
    apiBadge = 'D: hisparse_gather_compact(Host → HBM Resident/Hot)'
    summary = `P 端 req_P 已彻底销毁；跨机传输全部结束（Resident / Hot 跨机 0 B），D 端 req_D 本地经 HiSparse 从 Host #${ctx.h1} 换入 Top-K 至 HBM #${ctx.resId}`
  }

  return makeFrame(ctx, steps, step, {
    apiBadge,
    summary,
    clientIngress: makeClientIngress(ctx.reqCTokens, 'streaming', 'SSE 持续接收 Decode 流式 tokens（P 端已彻底释放）', true),
    dRequestStatuses: {
      [REQ_D_ID]: { label: 'RUNNING (Decode 生成中)', tone: 'active', tip: 'D 端 req_D 自回归解码，持续向 Coordinator 流式返回 token' },
    },
    dBlockBadges,
    dHostBadges,
    focusSide: 'decode',
    focusBlockId: ctx.hasHiSparse && ctx.resId !== null ? ctx.resId : ctx.d1,
    connectorArrows: arrows,
  })
}

function buildDecodeReleaseStep(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number): PdWalkthroughFrame {
  releasePrefillBlocks(ctx)
  releaseDecodeBlocks(ctx)
  ctx.dSnap.requests.unshift(makeReqD(ctx, [-1, -1, -1], [null, null, null], true))
  return makeFrame(ctx, steps, step, {
    apiBadge: 'D: Scheduler._free_request(req_D) → _free_blocks(req_D) + del requests[req_D]',
    summary: `req_D 生成结束（delay_free_blocks=False）：尾块 #${ctx.d2} 退回 D 端 FreeQueue 队头，满块 #${ctx.d0}、#${ctx.d1} 挂回 MRU 队尾（保留 Prefix Cache），并销毁 req_D`,
    clientIngress: makeClientIngress(ctx.reqCTokens, 'done', '收到 SSE [DONE]，请求 C 端到端完成，P/D 副本均已销毁', true),
    dRequestStatuses: {
      [REQ_D_ID]: { label: '已销毁 (del requests[req_D])', tone: 'destroyed', tip: 'D.scheduler._free_blocks(req_D) 释放物理块并执行 del self.requests[req_D.id]' },
    },
    dIsReleasedStep: true,
    dBlockBadges: { [ctx.d0]: { label: '挂回MRU', tone: 'freed_mru' }, [ctx.d1]: { label: '挂回MRU', tone: 'freed_mru' }, [ctx.d2]: { label: '退回队头', tone: 'freed_lifo' } },
    dHostBadges: makeHostBadges(ctx, { label: '仍被共享', tone: 'survived' }, { label: 'Host回收', tone: 'freed_lifo' }, { label: 'Host回收', tone: 'freed_lifo' }),
    focusSide: 'decode',
    focusBlockId: ctx.d1,
    connectorArrows: [
      { id: 'pd-wt-coord-done-to-client', fromAnchor: 'pd-coord', toAnchor: 'pd-client-req-c', fromSide: 'top', toSide: 'bottom', label: 'SSE [DONE] 完成', color: '#047857', dashed: true, curveStyle: 'cross_col' },
      { id: `pd-wt-rel-tail-${ctx.d2}`, fromAnchor: `slab-${ctx.d2}`, toAnchor: 'fq-head', fromSide: 'left', toSide: 'left', label: '尾块 LIFO 退回队头', color: '#b45309', curveStyle: 'col3_left_arc' },
      { id: `pd-wt-rel-mru-${ctx.d1}`, fromAnchor: `slab-${ctx.d1}`, toAnchor: 'fq-cached-seg', fromSide: 'right', toSide: 'right', label: '满块挂回 MRU', color: '#047857', curveStyle: 'col3_right_arc' },
    ],
  })
}

function buildPullStep(ctx: PdWalkthroughCtx, step: number): PdWalkthroughFrame {
  const steps = PD_PULL_STEPS
  if (step === 1) return buildReqCInitStep(ctx, steps, false)

  if (step === 2) {
    allocatePrefillBlocks(ctx)
    ctx.pSnap.requests.unshift(makeReqP(ctx, true))
    const dcpTag =
      ctx.sideModes.supportsDcp && ctx.pdConfig.pParallel.dcpSize > 1
        ? `（logical_block_size=${ctx.pLogicalBs}, dcp_size=${ctx.pdConfig.pParallel.dcpSize}）`
        : ''
    return makeFrame(ctx, steps, step, {
      apiBadge: 'P: Scheduler.add_request(req_P, max_tokens=1) → KVCacheManager.allocate_slots()',
      summary: `Coordinator 发 max_tokens=1 至 P 端：P 进程独立创建 req_P${dcpTag} 并写入 P 端私有 BlockTable（${formatBlockIdList(ctx.pBlockIds)}）；此时 D 端尚无 req_D`,
      clientIngress: makeClientIngress(ctx.reqCTokens, 'sent', '已路由至 Prefill 节点（max_tokens=1），等待首 token', false),
      pRequestStatuses: {
        [REQ_P_ID]: { label: '运行中 (Prefill)', tone: 'active', tip: 'P 端独立创建的 Request 实例，按本端 block_size × dcp_size 切块并映射 P 端 BlockPool' },
      },
      pBlockBadges: buildPrefillUniformBadges(ctx, { label: 'P新分配', tone: 'allocated' }, { label: 'P尾块', tone: 'allocated' }),
      focusSide: 'prefill',
      focusBlockId: ctx.pTransferSrc,
      connectorArrows: [
        { id: 'pd-wt-coord-to-p-req', fromAnchor: 'pd-coord', toAnchor: `p-req-box-${REQ_P_ID}`, fromSide: 'bottom', toSide: 'right', label: 'coord → P (do_remote_decode)', color: '#334155', dashed: true, curveStyle: 'coord_under' },
        { id: `pd-wt-p-alloc-${ctx.pTransferSrc}`, fromAnchor: 'p-fq-head', toAnchor: `p-slab-${ctx.pTransferSrc}`, fromSide: 'left', toSide: 'left', label: 'P: popleft_n 分配源块', color: '#1d4ed8', curveStyle: 'col3_left_arc' },
      ],
    })
  }

  if (step === 3) {
    allocatePrefillBlocks(ctx)
    ctx.pSnap.requests.unshift(makeReqP(ctx, true))
    return makeFrame(ctx, steps, step, {
      apiBadge: 'P: _free_request(req_P) → request_finished() → add_delayed_request() (delay_free_blocks=True)',
      summary: `P 端 Prefill 算完首 token（FINISHED_LENGTH_CAPPED），但 MooncakePullConnectorScheduler.request_finished() 登记租约并返回 delay_free_blocks=True：跳过 _free_blocks()，req_P 挂起不删、源块 ${formatBlockIdList(ctx.pBlockIds)} ref_cnt=1，回传 remote_block_ids 给 Coordinator`,
      clientIngress: makeClientIngress(ctx.reqCTokens, 'ttft', 'P 端产出首 token 经 Coordinator SSE 返回（TTFT），并挂起租约', true),
      pRequestStatuses: {
        [REQ_P_ID]: {
          label: '租约挂起 (delay_free=True)',
          tone: 'lease',
          tip: 'Scheduler._free_request() 跳过 _free_blocks()；req_P 留在 P.scheduler.requests 与 MooncakeSchedulerSendingThread.delayed_free_requests 中等待 DONE',
        },
      },
      pBlockBadges: buildPrefillUniformBadges(ctx, { label: '租约锁定', tone: 'pending' }),
      focusSide: 'prefill',
      focusBlockId: ctx.pTransferSrc,
      connectorArrows: [
        { id: 'pd-wt-p-req-to-coord', fromAnchor: `p-req-box-${REQ_P_ID}`, toAnchor: 'pd-coord', fromSide: 'right', toSide: 'bottom', label: '回传首 token + params', color: '#7c3aed', dashed: true, curveStyle: 'coord_under' },
        { id: 'pd-wt-pull-ttft-to-client', fromAnchor: 'pd-coord', toAnchor: 'pd-client-req-c', fromSide: 'top', toSide: 'bottom', label: 'SSE 返回首 token (TTFT)', color: '#047857', dashed: true, curveStyle: 'cross_col' },
      ],
    })
  }

  if (step === 4) {
    allocatePrefillBlocks(ctx)
    allocateDecodeBlocks(ctx, false)
    ctx.pSnap.requests.unshift(makeReqP(ctx, true))
    ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return makeFrame(ctx, steps, step, {
      apiBadge: 'D: Scheduler.add_request(req_D) + get_computed_blocks() + allocate_slots()',
      summary: `Coordinator 携带 remote_block_ids 调 D 端新建 req_D（此时 P 端 req_P 仍在租约挂起，两端对象重叠存活）：D 端查 Automatic Prefix Caching 命中块 0 → 复用 #${ctx.d0}，仅为未命中块 1、2 分配 #${ctx.d1}、#${ctx.d2}${ctx.hasHiSparse ? ` 及 Host #${ctx.h1}、#${ctx.h2}` : ''}`,
      clientIngress: makeClientIngress(ctx.reqCTokens, 'ttft', '已接收首 token (TTFT)，Coordinator 转发至 D 端新建 req_D', false),
      pRequestStatuses: {
        [REQ_P_ID]: { label: '租约挂起 (跨机保活)', tone: 'lease', tip: 'req_P 仍在 P.scheduler.requests 中挂起，等待 D 端完成单边 READ 后发 ZMQ DONE 释放' },
      },
      dRequestStatuses: {
        [REQ_D_ID]: { label: 'WAITING_FOR_REMOTE_KVS', tone: 'waiting', tip: 'D 端新建独立 Request req_D 与私有 BlockTable，块 0 本地命中，块 1、2 等待远程拉取' },
      },
      pBlockBadges: buildPrefillUniformBadges(ctx, { label: '租约锁定', tone: 'pending' }),
      dBlockBadges: { [ctx.d0]: { label: 'LRU命中', tone: 'revived' }, [ctx.d1]: { label: 'D新分配', tone: 'allocated' }, [ctx.d2]: { label: 'D尾块', tone: 'allocated' } },
      dHostBadges: makeHostBadges(ctx, { label: 'Host复用', tone: 'revived' }, { label: 'Host新分配', tone: 'allocated' }, { label: 'Host尾块', tone: 'allocated' }),
      focusSide: 'decode',
      focusBlockId: ctx.d1,
      connectorArrows: buildDecodeAllocArrows({ idPrefix: 'pd-wt', d0: ctx.d0, d1: ctx.d1, hitLabel: 'Automatic Prefix Caching 命中（免传输）', allocLabel: 'popleft_n 分配目标块', allocColor: '#1d4ed8' }),
    })
  }

  if (step === 5) return buildPdTransferFrame(ctx, steps, 5, false)
  if (step === 6) return buildPdDoneReleasePrefillFrame(ctx, steps, 6, false)
  if (step === 7) return buildDecodeGenerateStep(ctx, steps, step)
  return buildDecodeReleaseStep(ctx, steps, step)
}

function buildPushStep(ctx: PdWalkthroughCtx, step: number): PdWalkthroughFrame {
  const steps = PD_PUSH_STEPS
  if (step === 1) return buildReqCInitStep(ctx, steps, true)

  if (step === 2) {
    allocateDecodeBlocks(ctx, false)
    ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return makeFrame(ctx, steps, step, {
      apiBadge: 'D: Scheduler.add_request(req_D) + allocate_slots()（Push 模式 D 端先建表占位）',
      summary: `Push 模式下 Coordinator 先发往 D 端：D 端率先创建 req_D（此时 P 端尚无 req_P），块 0 命中本地 LRU #${ctx.d0}，预分配目标槽位 #${ctx.d1}、#${ctx.d2}${ctx.hasHiSparse ? ` 及 Host #${ctx.h1}、#${ctx.h2}` : ''} 写入 D 端 BlockTable`,
      clientIngress: makeClientIngress(ctx.reqCTokens, 'sent', 'Push 模式先路由至 D 端预占目标块，等待首 token', false),
      dRequestStatuses: {
        [REQ_D_ID]: { label: '预占位 (待 WRITE)', tone: 'waiting', tip: 'Push 模式下 req_D 先于 req_P 创建，预先分配目标物理块并准备上报 Metaserver' },
      },
      dBlockBadges: { [ctx.d0]: { label: 'LRU命中', tone: 'revived' }, [ctx.d1]: { label: '待WRITE', tone: 'pending' }, [ctx.d2]: { label: '待WRITE', tone: 'pending' } },
      dHostBadges: makeHostBadges(ctx, { label: 'Host复用', tone: 'revived' }, { label: '待WRITE', tone: 'pending' }, { label: '待WRITE', tone: 'pending' }),
      focusSide: 'decode',
      focusBlockId: ctx.d1,
      connectorArrows: buildDecodeAllocArrows({ idPrefix: 'pd-wt-push', d0: ctx.d0, d1: ctx.d1, hitLabel: 'Automatic Prefix Caching 命中（免推送）', allocLabel: 'D 端预占目标槽位', allocColor: '#7c3aed' }),
    })
  }

  if (step === 3) {
    allocateDecodeBlocks(ctx, false)
    allocatePrefillBlocks(ctx)
    ctx.pSnap.requests.unshift(makeReqP(ctx, true))
    ctx.dSnap.requests.unshift(makeReqD(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return makeFrame(ctx, steps, step, {
      apiBadge: 'D: metaserver_client.submit(remote_block_ids) → P: Scheduler.add_request(req_P)',
      summary: `D 端将 req_D 的物理块地址表 POST 至 Coordinator Metaserver 并派发至 P 端；P 端此时新建 req_P 并分配源物理块 ${formatBlockIdList(ctx.pBlockIds)} 准备逐层推送`,
      clientIngress: makeClientIngress(ctx.reqCTokens, 'sent', 'D 端上报目标块表，Coordinator 派发 P 端创建 req_P', false),
      pRequestStatuses: {
        [REQ_P_ID]: { label: '运行中 (准备 WRITE)', tone: 'active', tip: 'P 端收到 D 端目标地址表后创建 req_P 并分配本端源物理块' },
      },
      dRequestStatuses: {
        [REQ_D_ID]: { label: 'WAITING_FOR_REMOTE_KVS', tone: 'waiting', tip: '已向 Metaserver 提交 D 端物理块表，等待 P 端逐层 WRITE' },
      },
      pBlockBadges: buildPrefillUniformBadges(ctx, { label: 'P新分配', tone: 'allocated' }, { label: 'P尾块', tone: 'allocated' }),
      dBlockBadges: { [ctx.d0]: { label: '本地命中', tone: 'survived' }, [ctx.d1]: { label: '待WRITE', tone: 'pending' }, [ctx.d2]: { label: '待WRITE', tone: 'pending' } },
      focusSide: 'prefill',
      focusBlockId: ctx.pTransferSrc,
      connectorArrows: [
        { id: 'pd-wt-d-req-to-coord', fromAnchor: `d-req-box-${REQ_D_ID}`, toAnchor: 'pd-coord', fromSide: 'left', toSide: 'bottom', label: 'POST metaserver (D 块表)', color: '#7c3aed', dashed: true, curveStyle: 'coord_under', labelDy: -6 },
        { id: 'pd-wt-coord-to-p-req', fromAnchor: 'pd-coord', toAnchor: `p-req-box-${REQ_P_ID}`, fromSide: 'bottom', toSide: 'right', label: 'coord → P (do_remote_decode)', color: '#334155', dashed: true, curveStyle: 'coord_under', labelDy: 24 },
      ],
    })
  }

  if (step === 4) return buildPdTransferFrame(ctx, steps, 4, true)
  if (step === 5) return buildPdDoneReleasePrefillFrame(ctx, steps, 5, true)
  if (step === 6) return buildDecodeGenerateStep(ctx, steps, step)
  return buildDecodeReleaseStep(ctx, steps, step)
}

export function buildPdWalkthroughFrame(args: {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  sideModes: PdSideModes
  pdConfig: PdConfig
  step: number
}): PdWalkthroughFrame {
  const isPush = args.pdConfig.transferMode === 'push'
  const steps = isPush ? PD_PUSH_STEPS : PD_PULL_STEPS
  const clamped = Math.max(0, Math.min(steps.length - 1, Math.round(args.step)))

  if (clamped === 0) {
    return {
      step: 0,
      totalSteps: steps.length,
      steps,
      meta: steps[0],
      shortTitle: steps[0].shortTitle,
      apiBadge: isPush ? 'PD 分离稳态（Push 模式）' : 'PD 分离稳态（Pull 模式）',
      summary: 'P/D 两端各自运行独立的 Scheduler、Logical Block、BlockTable 与 BlockPool',
      clientIngress: makeClientIngress(null, 'idle', '经 MindIE-Motor Coordinator 网关接入', false),
      pSnap: labelPdSteadyRequests(args.pSnap, 'prefill'),
      dSnap: labelPdSteadyRequests(args.dSnap, 'decode'),
      pRequestStatuses: {},
      dRequestStatuses: {},
      pIsReleasedStep: false,
      dIsReleasedStep: false,
      pBlockBadges: {},
      dBlockBadges: {},
      dHostBadges: {},
      focusSide: null,
      focusBlockId: null,
      connectorArrows: [],
    }
  }

  const ctx = buildPdWalkthroughCtx(args)
  return isPush ? buildPushStep(ctx, clamped) : buildPullStep(ctx, clamped)
}
