import { hashBlockTokensSha256 } from '../core/sha256.ts'
import type { KvManagerSnapshot } from './kvManagerModel.ts'
import type { PdConfig, PdInspectedSide, PdSideModes } from './kvPdBridge.ts'
import type {
  WalkthroughBlockBadge,
  WalkthroughConnectorArrow,
  WalkthroughStepMeta,
} from './kvWalkthrough.ts'

export interface PdWalkthroughFrame {
  step: number
  totalSteps: number
  steps: readonly WalkthroughStepMeta[]
  meta: WalkthroughStepMeta
  shortTitle: string
  apiBadge: string
  summary: string
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  pBlockBadges: Record<number, WalkthroughBlockBadge>
  dBlockBadges: Record<number, WalkthroughBlockBadge>
  dHostBadges: Record<number, WalkthroughBlockBadge>
  focusSide: PdInspectedSide | null
  focusBlockId: number | null
  connectorArrows: readonly WalkthroughConnectorArrow[]
}

export const PD_PULL_STEPS: readonly WalkthroughStepMeta[] = [
  {
    index: 0,
    l1Id: 'init',
    l1Label: '初始态',
    l2Id: 'pd-init',
    l2Label: '稳态基线',
    l3Label: '请求 A、B 运行中',
    shortTitle: '初始态',
  },
  {
    index: 1,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-p-stage',
    l2Label: 'Prefill 计算与锁块',
    l3Label: '1. P 端切分 Logical Block 并分配源物理块',
    shortTitle: '请求 C：P 端分配源块',
  },
  {
    index: 2,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-p-stage',
    l2Label: 'Prefill 计算与锁块',
    l3Label: '2. P 端 Prefill 完成并挂住租约（delay_free_blocks=True）',
    shortTitle: '请求 C：P 端租约锁定',
  },
  {
    index: 3,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-pull-xfer',
    l2Label: 'Decode 分配与 Pull',
    l3Label: '1. D 端查 Automatic Prefix Caching 命中块 0（跳过传输），分配块 1、2 目标块',
    shortTitle: '请求 C：D 端命中块 0 并分配',
  },
  {
    index: 4,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-pull-xfer',
    l2Label: 'Decode 分配与 Pull',
    l3Label: '2. D 端发起 Mooncake 单边 READ 搬运未命中块',
    shortTitle: '请求 C：Mooncake Pull READ',
  },
  {
    index: 5,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-pull-xfer',
    l2Label: 'Decode 分配与 Pull',
    l3Label: '3. D 端发 DONE ACK，P 端解除租约回收物理块',
    shortTitle: '请求 C：DONE 释放 P 端块',
  },
  {
    index: 6,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-decode-end',
    l2Label: 'Decode 生成与回收',
    l3Label: '1. D 端就绪进入 Decode（HiSparse 本地 H2D 换入 Top-K）',
    shortTitle: '请求 C：Decode 生成',
  },
  {
    index: 7,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Pull)',
    l2Id: 'pd-decode-end',
    l2Label: 'Decode 生成与回收',
    l3Label: '2. 请求 C 结束，D 端尾块退回队头、满块挂回 MRU',
    shortTitle: '请求 C：D 端释放回收',
  },
]

export const PD_PUSH_STEPS: readonly WalkthroughStepMeta[] = [
  {
    index: 0,
    l1Id: 'init',
    l1Label: '初始态',
    l2Id: 'pd-init',
    l2Label: '稳态基线',
    l3Label: '请求 A、B 运行中',
    shortTitle: '初始态',
  },
  {
    index: 1,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-d-prealloc',
    l2Label: 'Decode 预占位与派发',
    l3Label: '1. D 端先命中 Automatic Prefix Caching 块 0（跳过），预分配块 1、2 目标槽位',
    shortTitle: '请求 C：D 端先预占位',
  },
  {
    index: 2,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-d-prealloc',
    l2Label: 'Decode 预占位与派发',
    l3Label: '2. D 端经 Metaserver 下发目标地址，P 端分配源物理块',
    shortTitle: '请求 C：派发 P 端分配',
  },
  {
    index: 3,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-push-xfer',
    l2Label: 'Prefill 逐层 Push',
    l3Label: '1. P 端逐层计算并单边 WRITE 推送至 D 端预留槽位',
    shortTitle: '请求 C：Mooncake Push WRITE',
  },
  {
    index: 4,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-push-xfer',
    l2Label: 'Prefill 逐层 Push',
    l3Label: '2. wait_for_save() + DONE 通知，P 端源块立刻释放',
    shortTitle: '请求 C：Push 完成释放 P',
  },
  {
    index: 5,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-decode-end',
    l2Label: 'Decode 生成与回收',
    l3Label: '1. D 端就绪进入 Decode（HiSparse 本地 H2D 换入 Top-K）',
    shortTitle: '请求 C：Decode 生成',
  },
  {
    index: 6,
    l1Id: 'pd_req_c',
    l1Label: '请求 C (Push)',
    l2Id: 'pd-decode-end',
    l2Label: 'Decode 生成与回收',
    l3Label: '2. 请求 C 结束，D 端尾块退回队头、满块挂回 MRU',
    shortTitle: '请求 C：D 端释放回收',
  },
]

type PhysBlock = KvManagerSnapshot['physicalBlocks'][number]
type HostBlock = KvManagerSnapshot['hostBlocks'][number]
type ManagedReq = KvManagerSnapshot['requests'][number]

interface Digest {
  short: string
  full: string
}

interface PdWalkthroughCtx {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  pById: Map<number, PhysBlock>
  dById: Map<number, PhysBlock>
  hById: Map<number, HostBlock>
  pGroupId: string
  pGroupColor: string
  dGroupId: string
  dGroupColor: string
  p0: number
  p1: number
  p2: number
  d0: number
  d1: number
  d2: number
  h0: number | null
  h1: number | null
  h2: number | null
  resId: number | null
  d0Digest: Digest
  b1Digest: Digest
  hasHiSparse: boolean
  transformLabel: string | null
  sideModes: PdSideModes
  pdConfig: PdConfig
}

function clonePdSnapshot(snap: KvManagerSnapshot): KvManagerSnapshot {
  return {
    ...snap,
    requests: snap.requests.map(r => ({
      ...r,
      tables: Object.fromEntries(Object.entries(r.tables).map(([k, v]) => [k, v.map(e => ({ ...e }))])),
    })),
    physicalBlocks: snap.physicalBlocks.map(b => ({
      ...b,
      owners: [...b.owners],
      packedPages: b.packedPages ? b.packedPages.map(p => ({ ...p })) : undefined,
    })),
    hostBlocks: snap.hostBlocks.map(hb => ({ ...hb })),
    freeQueueIds: [...snap.freeQueueIds],
  }
}

function primaryGroup(snap: KvManagerSnapshot): { id: string; color: string } {
  const col = snap.deviceColumns.find(c => !c.isTailGroup) ?? snap.deviceColumns[0]
  return { id: col.id, color: col.color }
}

function resolveTransformTag(
  pSnap: KvManagerSnapshot,
  dSnap: KvManagerSnapshot,
  sideModes: PdSideModes,
  dHiSparse: boolean,
): string | null {
  if (dHiSparse || sideModes.pMode === 'paged' || sideModes.pMode === 'glm53_flash') return null
  if (pSnap.mainKvFormat === 'bf16' && dSnap.mainKvFormat === 'c8') return 'BF16ToC8'
  if (pSnap.mainKvFormat === 'bf16' && dSnap.mainKvFormat === 'tq4') return 'BF16ToTQ4'
  if (pSnap.mainKvFormat === 'c8' && dSnap.mainKvFormat === 'tq4') return 'C8ToTQ4'
  return null
}

function makeDigest(parentFull: string | null, seed: number): Digest {
  const full = hashBlockTokensSha256(parentFull, `pd-req-c-block-${seed}`)
  return { full, short: `0x${full.slice(0, 8)}…` }
}

function setPhysActive(blk: PhysBlock, groupId: string, color: string, owner: string, digest: Digest | null) {
  blk.state = 'active'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 1
  blk.owners = [owner]
  blk.blockHash = digest ? digest.short : null
  blk.blockHashFull = digest ? digest.full : null
}

function setPhysCachedFree(blk: PhysBlock, groupId: string, color: string, digest: Digest) {
  blk.state = 'cached_free'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = digest.short
  blk.blockHashFull = digest.full
}

function setPhysCleanFree(blk: PhysBlock) {
  blk.state = 'free'
  blk.groupId = null
  blk.color = '#cbd5e1'
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = null
  blk.blockHashFull = null
}

function removeFromQueue(snap: KvManagerSnapshot, id: number) {
  snap.freeQueueIds = snap.freeQueueIds.filter(q => q !== id)
}

function prependToQueue(snap: KvManagerSnapshot, id: number) {
  removeFromQueue(snap, id)
  snap.freeQueueIds.unshift(id)
}

function appendToQueue(snap: KvManagerSnapshot, id: number) {
  removeFromQueue(snap, id)
  snap.freeQueueIds.push(id)
}

function makeReqC(
  ctx: PdWalkthroughCtx,
  dBlockIds: [number, number, number],
  dHostIds: [number | null, number | null, number | null],
  withBlock1Hash: boolean,
): ManagedReq {
  const bs = ctx.dSnap.blockSize
  const tailTokens = Math.max(1, Math.floor(bs * 0.5))
  const totalTokens = bs * 2 + tailTokens
  const entries = [
    {
      reqId: 'req-c',
      logicalIndex: 0,
      tokenStart: 0,
      tokenEnd: bs,
      groupId: ctx.dGroupId,
      physicalBlockId: dBlockIds[0],
      hostBlockId: dHostIds[0],
      packedSlotIndex: null,
      sharedPrefix: true,
      blockHash: ctx.d0Digest.short,
      blockHashFull: ctx.d0Digest.full,
    },
    {
      reqId: 'req-c',
      logicalIndex: 1,
      tokenStart: bs,
      tokenEnd: bs * 2,
      groupId: ctx.dGroupId,
      physicalBlockId: dBlockIds[1],
      hostBlockId: dHostIds[1],
      packedSlotIndex: null,
      sharedPrefix: false,
      blockHash: withBlock1Hash ? ctx.b1Digest.short : null,
      blockHashFull: withBlock1Hash ? ctx.b1Digest.full : null,
    },
    {
      reqId: 'req-c',
      logicalIndex: 2,
      tokenStart: bs * 2,
      tokenEnd: totalTokens,
      groupId: ctx.dGroupId,
      physicalBlockId: dBlockIds[2],
      hostBlockId: dHostIds[2],
      packedSlotIndex: null,
      sharedPrefix: false,
      blockHash: null,
      blockHashFull: null,
    },
  ]

  return {
    id: 'req-c',
    label: '请求 C（新增 PD 请求）',
    tokens: totalTokens,
    totalLogicalBlocks: 3,
    omittedMiddleBlocks: 0,
    tokensTooltip: `2 个满块 (${bs * 2} tokens) + 1 个未满尾块 (${tailTokens} tokens)`,
    tables: { [ctx.dGroupId]: entries },
  }
}

function buildContext(args: {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  sideModes: PdSideModes
  pdConfig: PdConfig
}): PdWalkthroughCtx {
  const pSnap = clonePdSnapshot(args.pSnap)
  const dSnap = clonePdSnapshot(args.dSnap)
  const pById = new Map(pSnap.physicalBlocks.map(b => [b.blockId, b]))
  const dById = new Map(dSnap.physicalBlocks.map(b => [b.blockId, b]))
  const hById = new Map(dSnap.hostBlocks.map(hb => [hb.blockId, hb]))
  const pGroup = primaryGroup(pSnap)
  const dGroup = primaryGroup(dSnap)

  const pClean = pSnap.freeQueueIds.filter(id => pById.get(id)?.state === 'free')
  const dClean = dSnap.freeQueueIds.filter(id => dById.get(id)?.state === 'free')
  const dCached = dSnap.freeQueueIds.filter(id => dById.get(id)?.state === 'cached_free')

  const p0 = pClean[0] ?? 1
  const p1 = pClean[1] ?? 2
  const p2 = pClean[2] ?? 3
  const d0 = dCached[0] ?? dClean[0] ?? 1
  const d1 = dClean[0] ?? 2
  const d2 = dClean[1] ?? 3

  const hasHiSparse = dSnap.hostColumn !== null && dSnap.hostBlocks.length > 0
  const freeHosts = dSnap.hostBlocks.filter(hb => hb.state === 'free').map(hb => hb.blockId)
  const activeHosts = dSnap.hostBlocks.filter(hb => hb.state === 'active' || hb.state === 'shared').map(hb => hb.blockId)
  const h0 = hasHiSparse ? (activeHosts[0] ?? freeHosts[0] ?? null) : null
  const h1 = hasHiSparse ? (freeHosts[0] ?? null) : null
  const h2 = hasHiSparse ? (freeHosts[1] ?? null) : null
  const resBlk = dSnap.physicalBlocks.find(
    b => b.groupId !== null && (b.groupId.includes('resident') || b.groupId.includes('hot')),
  )

  const d0Blk = dById.get(d0)
  const d0Digest: Digest =
    d0Blk?.blockHash && d0Blk.blockHashFull
      ? { short: d0Blk.blockHash, full: d0Blk.blockHashFull }
      : makeDigest(null, 501)
  const b1Digest = makeDigest(d0Digest.full, 709)

  return {
    pSnap,
    dSnap,
    pById,
    dById,
    hById,
    pGroupId: pGroup.id,
    pGroupColor: pGroup.color,
    dGroupId: dGroup.id,
    dGroupColor: dGroup.color,
    p0,
    p1,
    p2,
    d0,
    d1,
    d2,
    h0,
    h1,
    h2,
    resId: resBlk?.blockId ?? null,
    d0Digest,
    b1Digest,
    hasHiSparse,
    transformLabel: resolveTransformTag(pSnap, dSnap, args.sideModes, hasHiSparse),
    sideModes: args.sideModes,
    pdConfig: args.pdConfig,
  }
}

function allocatePrefillBlocks(ctx: PdWalkthroughCtx) {
  for (const [idx, id] of [ctx.p0, ctx.p1, ctx.p2].entries()) {
    const blk = ctx.pById.get(id)
    if (!blk) continue
    const digest = idx === 0 ? ctx.d0Digest : idx === 1 ? ctx.b1Digest : null
    setPhysActive(blk, ctx.pGroupId, ctx.pGroupColor, '请求 C', digest)
    removeFromQueue(ctx.pSnap, id)
  }
}

function releasePrefillBlocks(ctx: PdWalkthroughCtx) {
  const b0 = ctx.pById.get(ctx.p0)
  const b1 = ctx.pById.get(ctx.p1)
  const b2 = ctx.pById.get(ctx.p2)
  if (b0) {
    setPhysCachedFree(b0, ctx.pGroupId, ctx.pGroupColor, ctx.d0Digest)
    appendToQueue(ctx.pSnap, ctx.p0)
  }
  if (b1) {
    setPhysCachedFree(b1, ctx.pGroupId, ctx.pGroupColor, ctx.b1Digest)
    appendToQueue(ctx.pSnap, ctx.p1)
  }
  if (b2) {
    setPhysCleanFree(b2)
    prependToQueue(ctx.pSnap, ctx.p2)
  }
}

function allocateDecodeBlocks(ctx: PdWalkthroughCtx, withBlock1Hash: boolean) {
  const b0 = ctx.dById.get(ctx.d0)
  const b1 = ctx.dById.get(ctx.d1)
  const b2 = ctx.dById.get(ctx.d2)
  if (b0) {
    setPhysActive(b0, ctx.dGroupId, ctx.dGroupColor, '请求 C', ctx.d0Digest)
    removeFromQueue(ctx.dSnap, ctx.d0)
  }
  if (b1) {
    setPhysActive(b1, ctx.dGroupId, ctx.dGroupColor, '请求 C', withBlock1Hash ? ctx.b1Digest : null)
    removeFromQueue(ctx.dSnap, ctx.d1)
  }
  if (b2) {
    setPhysActive(b2, ctx.dGroupId, ctx.dGroupColor, '请求 C', null)
    removeFromQueue(ctx.dSnap, ctx.d2)
  }
  if (ctx.hasHiSparse) {
    const h0 = ctx.h0 !== null ? ctx.hById.get(ctx.h0) : null
    const h1 = ctx.h1 !== null ? ctx.hById.get(ctx.h1) : null
    const h2 = ctx.h2 !== null ? ctx.hById.get(ctx.h2) : null
    if (h0) {
      h0.refCount = Math.max(2, h0.refCount + 1)
      h0.state = 'shared'
    }
    if (h1) {
      h1.refCount = 1
      h1.state = 'active'
    }
    if (h2) {
      h2.refCount = 1
      h2.state = 'active'
    }
  }
}

function releaseDecodeBlocks(ctx: PdWalkthroughCtx) {
  const b0 = ctx.dById.get(ctx.d0)
  const b1 = ctx.dById.get(ctx.d1)
  const b2 = ctx.dById.get(ctx.d2)
  if (b2) {
    setPhysCleanFree(b2)
    prependToQueue(ctx.dSnap, ctx.d2)
  }
  if (b0) {
    setPhysCachedFree(b0, ctx.dGroupId, ctx.dGroupColor, ctx.d0Digest)
    appendToQueue(ctx.dSnap, ctx.d0)
  }
  if (b1) {
    setPhysCachedFree(b1, ctx.dGroupId, ctx.dGroupColor, ctx.b1Digest)
    appendToQueue(ctx.dSnap, ctx.d1)
  }
  if (ctx.hasHiSparse) {
    const h1 = ctx.h1 !== null ? ctx.hById.get(ctx.h1) : null
    const h2 = ctx.h2 !== null ? ctx.hById.get(ctx.h2) : null
    if (h1) {
      h1.refCount = 0
      h1.state = 'free'
    }
    if (h2) {
      h2.refCount = 0
      h2.state = 'free'
    }
  }
}

function buildTransferStepVisuals(ctx: PdWalkthroughCtx, isPush: boolean): {
  apiBadge: string
  summary: string
  arrows: WalkthroughConnectorArrow[]
} {
  const op = isPush ? 'WRITE' : 'READ'
  const arrows: WalkthroughConnectorArrow[] = []
  if (ctx.hasHiSparse && ctx.h1 !== null) {
    const isComponentMajorP = ctx.pSnap.mainKvFormat === 'bf16' || ctx.pSnap.mainKvFormat === 'hif8'
    arrows.push({
      id: `pd-wt-d2h-${ctx.p1}-${ctx.h1}`,
      fromAnchor: `p-slab-${ctx.p1}`,
      toAnchor: `d-host-${ctx.h1}`,
      fromSide: 'right',
      toSide: 'left',
      label: `Mooncake D2H ${op}`,
      color: '#1a5b94',
      curveStyle: 'cross_col',
      labelDy: -14,
    })
    arrows.push({
      id: `pd-wt-idx-${ctx.p1}-${ctx.d1}`,
      fromAnchor: `p-slab-${ctx.p1}`,
      toAnchor: `slab-${ctx.d1}`,
      fromSide: 'right',
      toSide: 'left',
      label: `Mooncake Indexer D2D`,
      color: '#2d62c6',
      curveStyle: 'cross_col',
      labelDy: 14,
    })
    return {
      apiBadge: isPush
        ? 'P: save_kv_layer() → Mooncake D2H WRITE (Host) + D2D WRITE (Indexer)'
        : 'D: start_load_kv() → Mooncake D2H READ (Host) + D2D READ (Indexer)',
      summary:
        `块 0 已命中跳过；Mooncake 仅搬运未命中块 1、2：Main MLA 写 D 端 Host #${ctx.h1}、#${ctx.h2}（TP rank 0 导入），Indexer 写 HBM #${ctx.d1}、#${ctx.d2}` +
        (isComponentMajorP ? '；HiSparse (_reorder_host_pages) CPU 原地重排 [NoPE|RoPE] → 逐 token' : ''),
      arrows,
    }
  }

  if (ctx.transformLabel) {
    arrows.push({
      id: `pd-wt-tf-${ctx.p1}-${ctx.d1}`,
      fromAnchor: `p-slab-${ctx.p1}`,
      toAnchor: `slab-${ctx.d1}`,
      fromSide: 'right',
      toSide: 'left',
      label: isPush ? `P 端 ${ctx.transformLabel} + WRITE` : `Mooncake READ + ${ctx.transformLabel}`,
      color: '#b26219',
      curveStyle: 'cross_col',
    })
    return {
      apiBadge: isPush
        ? `P: save_kv_layer() → TransformExecutor(${ctx.transformLabel}) + WRITE`
        : `D: start_load_kv() → READ + TransformExecutor(${ctx.transformLabel})`,
      summary: isPush
        ? `块 0 已命中跳过；P 端经 Mooncake TransformExecutor (${ctx.transformLabel}) 在 2×2 MiB staging 上压缩后单边 WRITE 至 D 端 #${ctx.d1}、#${ctx.d2}（Indexer 旁路裸传）`
        : `块 0 已命中跳过；D 端单边 READ 至 2×2 MiB staging 后由 Mooncake TransformExecutor (${ctx.transformLabel}) 流水线转码落盘 #${ctx.d1}、#${ctx.d2}（Indexer 旁路裸传）`,
      arrows,
    }
  }

  const gqaNote =
    ctx.sideModes.pMode === 'paged'
      ? `（Mooncake 按 head 切段，tp_size=${ctx.pdConfig.pParallel.tpSize} → ${ctx.pdConfig.dParallel.tpSize}）`
      : ctx.pdConfig.pParallel.dcpSize > 1
        ? `（Mooncake 汇聚 P 端 dcp_size=${ctx.pdConfig.pParallel.dcpSize} 分片）`
        : ''
  arrows.push({
    id: `pd-wt-d2d-${ctx.p1}-${ctx.d1}`,
    fromAnchor: `p-slab-${ctx.p1}`,
    toAnchor: `slab-${ctx.d1}`,
    fromSide: 'right',
    toSide: 'left',
    label: `Mooncake D2D ${op}`,
    color: '#2d62c6',
    curveStyle: 'cross_col',
  })
  return {
    apiBadge: isPush ? 'P: save_kv_layer() → batch_transfer_sync(WRITE)' : 'D: start_load_kv() → batch_transfer_sync(READ)',
    summary: `块 0 本地命中跳过传输；Mooncake 单边 ${op} 将 P 端 #${ctx.p1}、#${ctx.p2} 搬入 D 端 #${ctx.d1}、#${ctx.d2}${gqaNote}`,
    arrows,
  }
}

function buildDecodeGenerateStep(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number): PdWalkthroughFrame {
  allocateDecodeBlocks(ctx, true)
  releasePrefillBlocks(ctx)
  ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], true))
  const dBlockBadges: Record<number, WalkthroughBlockBadge> = {
    [ctx.d0]: { label: 'Decode中', tone: 'survived' },
    [ctx.d1]: { label: '已写Hash', tone: 'allocated' },
    [ctx.d2]: { label: '尾块生成', tone: 'allocated' },
  }
  const dHostBadges: Record<number, WalkthroughBlockBadge> = {}
  const arrows: WalkthroughConnectorArrow[] = []
  let apiBadge = 'D: cache_full_blocks() + execute_model(decode)'
  let summary = `D 端为满块 #${ctx.d1} 写入链式 SHA-256 Hash，进入自回归 Decode 生成（尾块 #${ctx.d2} 未满，hash=None）`

  if (ctx.hasHiSparse && ctx.h1 !== null && ctx.resId !== null) {
    dHostBadges[ctx.h1] = { label: 'H2D源', tone: 'revived' }
    dBlockBadges[ctx.resId] = { label: 'H2D换入', tone: 'revived' }
    arrows.push({
      id: `pd-wt-h2d-${ctx.h1}-${ctx.resId}`,
      fromAnchor: `d-host-${ctx.h1}`,
      toAnchor: `slab-${ctx.resId}`,
      fromSide: 'right',
      toSide: 'right',
      label: 'HiSparse H2D Top-K',
      color: '#047857',
      curveStyle: 'col3_right_arc',
    })
    apiBadge = 'D: hisparse_gather_compact(Host → HBM Resident/Hot)'
    summary = `跨机传输已全部完成（Resident / Hot 跨机 0 B）；Decode 本地经 HiSparse (hisparse_gather_compact) 从 Host #${ctx.h1} 换入 Top-K 至 HBM #${ctx.resId}`
  }

  return {
    step,
    totalSteps: steps.length,
    steps,
    meta: steps[step],
    shortTitle: steps[step].shortTitle,
    apiBadge,
    summary,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {},
    dBlockBadges,
    dHostBadges,
    focusSide: 'decode',
    focusBlockId: ctx.hasHiSparse && ctx.resId !== null ? ctx.resId : ctx.d1,
    connectorArrows: arrows,
  }
}

function buildDecodeReleaseStep(ctx: PdWalkthroughCtx, steps: readonly WalkthroughStepMeta[], step: number): PdWalkthroughFrame {
  releasePrefillBlocks(ctx)
  allocateDecodeBlocks(ctx, true)
  releaseDecodeBlocks(ctx)
  ctx.dSnap.requests.push(makeReqC(ctx, [-1, -1, -1], [null, null, null], true))

  const dBlockBadges: Record<number, WalkthroughBlockBadge> = {
    [ctx.d2]: { label: '退回队头', tone: 'freed_lifo' },
    [ctx.d0]: { label: '挂回MRU', tone: 'freed_mru' },
    [ctx.d1]: { label: '挂回MRU', tone: 'freed_mru' },
  }
  const dHostBadges: Record<number, WalkthroughBlockBadge> = {}
  if (ctx.hasHiSparse) {
    if (ctx.h1 !== null) dHostBadges[ctx.h1] = { label: 'Host释放', tone: 'freed_lifo' }
    if (ctx.h2 !== null) dHostBadges[ctx.h2] = { label: 'Host释放', tone: 'freed_lifo' }
  }
  const arrows: WalkthroughConnectorArrow[] = [
    {
      id: `pd-wt-free-tail-${ctx.d2}`,
      fromAnchor: `slab-${ctx.d2}`,
      toAnchor: 'fq-head',
      fromSide: 'left',
      toSide: 'left',
      label: 'prepend_n 退回队头',
      color: '#475569',
      curveStyle: 'col3_left_arc',
    },
    {
      id: `pd-wt-free-mru-${ctx.d1}`,
      fromAnchor: `slab-${ctx.d1}`,
      toAnchor: 'fq-cached-seg',
      fromSide: 'right',
      toSide: 'right',
      label: 'append_n 挂回 MRU',
      color: '#d97706',
      curveStyle: 'col3_right_arc',
    },
  ]

  return {
    step,
    totalSteps: steps.length,
    steps,
    meta: steps[step],
    shortTitle: steps[step].shortTitle,
    apiBadge: 'D: KVCacheManager.free(req_c) → prepend_n(尾块) + append_n(满块)',
    summary: `请求 C 结束：D 端无 hash 尾块 #${ctx.d2} 退回 FreeQueue 队头（ref_cnt=0），满块 #${ctx.d0}、#${ctx.d1} 保留 Hash 挂回队尾 MRU 供后续请求复用`,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {},
    dBlockBadges,
    dHostBadges,
    focusSide: 'decode',
    focusBlockId: ctx.d1,
    connectorArrows: arrows,
  }
}

function makeHostBadges(
  ctx: PdWalkthroughCtx,
  b0: WalkthroughBlockBadge | null,
  b1: WalkthroughBlockBadge | null,
  b2: WalkthroughBlockBadge | null,
): Record<number, WalkthroughBlockBadge> {
  const badges: Record<number, WalkthroughBlockBadge> = {}
  if (!ctx.hasHiSparse) return badges
  if (b0 && ctx.h0 !== null) badges[ctx.h0] = b0
  if (b1 && ctx.h1 !== null) badges[ctx.h1] = b1
  if (b2 && ctx.h2 !== null) badges[ctx.h2] = b2
  return badges
}

function buildPullStep3DecodeAlloc(ctx: PdWalkthroughCtx): PdWalkthroughFrame {
  const steps = PD_PULL_STEPS
  allocatePrefillBlocks(ctx)
  allocateDecodeBlocks(ctx, false)
  ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  return {
    step: 3,
    totalSteps: steps.length,
    steps,
    meta: steps[3],
    shortTitle: steps[3].shortTitle,
    apiBadge: 'D: get_computed_blocks() + allocate_slots() + update_state_after_alloc()',
    summary: `D 端查 Automatic Prefix Caching 命中块 0 → touch() 复用本地缓存块 #${ctx.d0}（跳过跨机传输）；仅为未命中块 1、2 弹出 #${ctx.d1}、#${ctx.d2}${ctx.hasHiSparse ? ` 及 Host #${ctx.h1}、#${ctx.h2}` : ''}`,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {
      [ctx.p0]: { label: '跳过传输', tone: 'freed_lifo' },
      [ctx.p1]: { label: '租约锁定', tone: 'pending' },
      [ctx.p2]: { label: '租约锁定', tone: 'pending' },
    },
    dBlockBadges: {
      [ctx.d0]: { label: 'LRU命中', tone: 'revived' },
      [ctx.d1]: { label: 'D新分配', tone: 'allocated' },
      [ctx.d2]: { label: 'D尾块', tone: 'allocated' },
    },
    dHostBadges: makeHostBadges(
      ctx,
      { label: 'Host复用', tone: 'revived' },
      { label: 'Host新分配', tone: 'allocated' },
      { label: 'Host尾块', tone: 'allocated' },
    ),
    focusSide: 'decode',
    focusBlockId: ctx.d1,
    connectorArrows: [
      {
        id: `pd-wt-coord-to-d-${ctx.d1}`,
        fromAnchor: 'pd-coord',
        toAnchor: 'bt-req-c-1',
        fromSide: 'right',
        toSide: 'left',
        label: 'coord → D (do_remote_prefill)',
        color: '#334155',
        dashed: true,
        curveStyle: 'cross_col',
      },
      {
        id: `pd-wt-d-hit-${ctx.d0}`,
        fromAnchor: 'bt-req-c-0',
        toAnchor: `slab-${ctx.d0}`,
        fromSide: 'bottom',
        toSide: 'top',
        label: 'Automatic Prefix Caching 命中（免传输）',
        color: '#047857',
        curveStyle: 'cross_col',
      },
      {
        id: `pd-wt-d-alloc-${ctx.d1}`,
        fromAnchor: 'fq-head',
        toAnchor: `slab-${ctx.d1}`,
        fromSide: 'left',
        toSide: 'left',
        label: 'popleft_n 分配目标块',
        color: '#1d4ed8',
        curveStyle: 'col3_left_arc',
      },
    ],
  }
}

function buildPullStep4Read(ctx: PdWalkthroughCtx): PdWalkthroughFrame {
  const steps = PD_PULL_STEPS
  allocatePrefillBlocks(ctx)
  allocateDecodeBlocks(ctx, false)
  ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  const xfer = buildTransferStepVisuals(ctx, false)
  return {
    step: 4,
    totalSteps: steps.length,
    steps,
    meta: steps[4],
    shortTitle: steps[4].shortTitle,
    apiBadge: xfer.apiBadge,
    summary: xfer.summary,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {
      [ctx.p0]: { label: '已跳过', tone: 'freed_lifo' },
      [ctx.p1]: { label: 'READ源', tone: 'pending' },
      [ctx.p2]: { label: 'READ源', tone: 'pending' },
    },
    dBlockBadges: {
      [ctx.d0]: { label: '本地命中', tone: 'survived' },
      [ctx.d1]: { label: 'READ落盘', tone: 'allocated' },
      [ctx.d2]: { label: 'READ落盘', tone: 'allocated' },
    },
    dHostBadges: makeHostBadges(
      ctx,
      null,
      { label: 'D2H写入', tone: 'allocated' },
      { label: 'D2H写入', tone: 'allocated' },
    ),
    focusSide: 'prefill',
    focusBlockId: ctx.p1,
    connectorArrows: xfer.arrows,
  }
}

function buildPullStep(ctx: PdWalkthroughCtx, step: number): PdWalkthroughFrame {
  const steps = PD_PULL_STEPS
  if (step === 1) {
    allocatePrefillBlocks(ctx)
    ctx.dSnap.requests.push(makeReqC(ctx, [-1, -1, -1], [null, null, null], false))
    const dcpTag =
      ctx.sideModes.supportsDcp && ctx.pdConfig.pParallel.dcpSize > 1
        ? `（按 dcp_size=${ctx.pdConfig.pParallel.dcpSize} 分片）`
        : ''
    return {
      step,
      totalSteps: steps.length,
      steps,
      meta: steps[step],
      shortTitle: steps[step].shortTitle,
      apiBadge: 'P: KVCacheManager.allocate_slots(req_c)',
      summary: `请求 C 经 mindie-motor-coord 先路由至 Prefill 节点：P 端分配源物理块 #${ctx.p0}、#${ctx.p1}、#${ctx.p2}${dcpTag}，D 端尚未分配（BlockTable 待映射）`,
      pSnap: ctx.pSnap,
      dSnap: ctx.dSnap,
      pBlockBadges: {
        [ctx.p0]: { label: 'P新分配', tone: 'allocated' },
        [ctx.p1]: { label: 'P新分配', tone: 'allocated' },
        [ctx.p2]: { label: 'P尾块', tone: 'allocated' },
      },
      dBlockBadges: {},
      dHostBadges: {},
      focusSide: 'prefill',
      focusBlockId: ctx.p1,
      connectorArrows: [
        {
          id: `pd-wt-coord-to-p-${ctx.p1}`,
          fromAnchor: 'pd-coord',
          toAnchor: `p-slab-${ctx.p1}`,
          fromSide: 'bottom',
          toSide: 'top',
          label: 'coord → P (do_remote_decode)',
          color: '#334155',
          dashed: true,
          curveStyle: 'cross_col',
        },
      ],
    }
  }

  if (step === 2) {
    allocatePrefillBlocks(ctx)
    ctx.dSnap.requests.push(makeReqC(ctx, [-1, -1, -1], [null, null, null], false))
    return {
      step,
      totalSteps: steps.length,
      steps,
      meta: steps[step],
      shortTitle: steps[step].shortTitle,
      apiBadge: 'P: request_finished() → (delay_free_blocks=True, kv_transfer_params)',
      summary: `P 端 Prefill 计算完毕但挂住租约（delay_free_blocks=True，ref_cnt 保持 1 不进 FreeQueue），回传 remote_block_ids=[#${ctx.p0}, #${ctx.p1}, #${ctx.p2}] 给 MindIE-Motor Coordinator`,
      pSnap: ctx.pSnap,
      dSnap: ctx.dSnap,
      pBlockBadges: {
        [ctx.p0]: { label: '租约锁定', tone: 'pending' },
        [ctx.p1]: { label: '租约锁定', tone: 'pending' },
        [ctx.p2]: { label: '租约锁定', tone: 'pending' },
      },
      dBlockBadges: {},
      dHostBadges: {},
      focusSide: 'prefill',
      focusBlockId: ctx.p1,
      connectorArrows: [
        {
          id: `pd-wt-p-to-coord-${ctx.p1}`,
          fromAnchor: `p-slab-${ctx.p1}`,
          toAnchor: 'pd-coord',
          fromSide: 'top',
          toSide: 'bottom',
          label: '回传 kv_transfer_params',
          color: '#7c3aed',
          dashed: true,
          curveStyle: 'cross_col',
        },
      ],
    }
  }

  if (step === 3) return buildPullStep3DecodeAlloc(ctx)
  if (step === 4) return buildPullStep4Read(ctx)

  if (step === 5) {
    allocateDecodeBlocks(ctx, false)
    releasePrefillBlocks(ctx)
    ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return {
      step,
      totalSteps: steps.length,
      steps,
      meta: steps[step],
      shortTitle: steps[step].shortTitle,
      apiBadge: 'D: _send_done_recving() → P: get_finished() 解除租约',
      summary: `D 端拉取完成通过 ZMQ 发送 DONE；P 端解除租约，满块 #${ctx.p0}、#${ctx.p1} 挂回 MRU（ref_cnt=0），未满尾块 #${ctx.p2} 退回队头`,
      pSnap: ctx.pSnap,
      dSnap: ctx.dSnap,
      pBlockBadges: {
        [ctx.p0]: { label: '挂回MRU', tone: 'freed_mru' },
        [ctx.p1]: { label: '挂回MRU', tone: 'freed_mru' },
        [ctx.p2]: { label: '退回队头', tone: 'freed_lifo' },
      },
      dBlockBadges: {
        [ctx.d0]: { label: '就绪', tone: 'survived' },
        [ctx.d1]: { label: '就绪', tone: 'survived' },
        [ctx.d2]: { label: '就绪', tone: 'survived' },
      },
      dHostBadges: {},
      focusSide: 'prefill',
      focusBlockId: ctx.p1,
      connectorArrows: [
        {
          id: `pd-wt-done-${ctx.d1}-${ctx.p1}`,
          fromAnchor: `slab-${ctx.d1}`,
          toAnchor: `p-slab-${ctx.p1}`,
          fromSide: 'left',
          toSide: 'right',
          label: 'ZMQ DONE 释放租约',
          color: '#047857',
          dashed: true,
          curveStyle: 'cross_col',
        },
      ],
    }
  }

  if (step === 6) return buildDecodeGenerateStep(ctx, steps, step)
  return buildDecodeReleaseStep(ctx, steps, step)
}

function buildPushStep1Prealloc(ctx: PdWalkthroughCtx): PdWalkthroughFrame {
  const steps = PD_PUSH_STEPS
  allocateDecodeBlocks(ctx, false)
  ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  return {
    step: 1,
    totalSteps: steps.length,
    steps,
    meta: steps[1],
    shortTitle: steps[1].shortTitle,
    apiBadge: 'D: get_computed_blocks() + allocate_slots()（Push 模式下 D 端先占位）',
    summary: `Push 模式下 D 端先行：块 0 命中本地 LRU #${ctx.d0}（跳过），提前预分配目标槽位 #${ctx.d1}、#${ctx.d2}${ctx.hasHiSparse ? ` 及 Host #${ctx.h1}、#${ctx.h2}` : ''} 等待 P 端写入`,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {},
    dBlockBadges: {
      [ctx.d0]: { label: 'LRU命中', tone: 'revived' },
      [ctx.d1]: { label: '待WRITE', tone: 'pending' },
      [ctx.d2]: { label: '待WRITE', tone: 'pending' },
    },
    dHostBadges: makeHostBadges(
      ctx,
      { label: 'Host复用', tone: 'revived' },
      { label: '待WRITE', tone: 'pending' },
      { label: '待WRITE', tone: 'pending' },
    ),
    focusSide: 'decode',
    focusBlockId: ctx.d1,
    connectorArrows: [
      {
        id: `pd-wt-push-coord-to-d-${ctx.d1}`,
        fromAnchor: 'pd-coord',
        toAnchor: 'bt-req-c-1',
        fromSide: 'right',
        toSide: 'left',
        label: 'coord → D (do_remote_prefill)',
        color: '#334155',
        dashed: true,
        curveStyle: 'cross_col',
      },
      {
        id: `pd-wt-push-hit-${ctx.d0}`,
        fromAnchor: 'bt-req-c-0',
        toAnchor: `slab-${ctx.d0}`,
        fromSide: 'bottom',
        toSide: 'top',
        label: 'Automatic Prefix Caching 命中（免推送）',
        color: '#047857',
        curveStyle: 'cross_col',
      },
      {
        id: `pd-wt-push-pre-${ctx.d1}`,
        fromAnchor: 'fq-head',
        toAnchor: `slab-${ctx.d1}`,
        fromSide: 'left',
        toSide: 'left',
        label: 'D 端预占目标槽位',
        color: '#7c3aed',
        curveStyle: 'col3_left_arc',
      },
    ],
  }
}

function buildPushStep3Write(ctx: PdWalkthroughCtx): PdWalkthroughFrame {
  const steps = PD_PUSH_STEPS
  allocateDecodeBlocks(ctx, false)
  allocatePrefillBlocks(ctx)
  ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
  const xfer = buildTransferStepVisuals(ctx, true)
  return {
    step: 3,
    totalSteps: steps.length,
    steps,
    meta: steps[3],
    shortTitle: steps[3].shortTitle,
    apiBadge: xfer.apiBadge,
    summary: xfer.summary,
    pSnap: ctx.pSnap,
    dSnap: ctx.dSnap,
    pBlockBadges: {
      [ctx.p0]: { label: '已跳过', tone: 'freed_lifo' },
      [ctx.p1]: { label: '逐层WRITE', tone: 'allocated' },
      [ctx.p2]: { label: '逐层WRITE', tone: 'allocated' },
    },
    dBlockBadges: {
      [ctx.d0]: { label: '本地命中', tone: 'survived' },
      [ctx.d1]: { label: '接收落盘', tone: 'allocated' },
      [ctx.d2]: { label: '接收落盘', tone: 'allocated' },
    },
    dHostBadges: makeHostBadges(
      ctx,
      null,
      { label: 'D2H写入', tone: 'allocated' },
      { label: 'D2H写入', tone: 'allocated' },
    ),
    focusSide: 'prefill',
    focusBlockId: ctx.p1,
    connectorArrows: xfer.arrows,
  }
}

function buildPushStep(ctx: PdWalkthroughCtx, step: number): PdWalkthroughFrame {
  const steps = PD_PUSH_STEPS
  if (step === 1) return buildPushStep1Prealloc(ctx)

  if (step === 2) {
    allocateDecodeBlocks(ctx, false)
    allocatePrefillBlocks(ctx)
    ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return {
      step,
      totalSteps: steps.length,
      steps,
      meta: steps[step],
      shortTitle: steps[step].shortTitle,
      apiBadge: 'D: metaserver_client.submit(remote_block_ids) → P: allocate_slots()',
      summary: `D 端经 MindIE-Motor Coordinator Metaserver 上报目标地址表并派发至 P 端；P 端分配源物理块 #${ctx.p0}、#${ctx.p1}、#${ctx.p2} 准备逐层推送`,
      pSnap: ctx.pSnap,
      dSnap: ctx.dSnap,
      pBlockBadges: {
        [ctx.p0]: { label: 'P新分配', tone: 'allocated' },
        [ctx.p1]: { label: 'P新分配', tone: 'allocated' },
        [ctx.p2]: { label: 'P尾块', tone: 'allocated' },
      },
      dBlockBadges: {
        [ctx.d0]: { label: '本地命中', tone: 'survived' },
        [ctx.d1]: { label: '待WRITE', tone: 'pending' },
        [ctx.d2]: { label: '待WRITE', tone: 'pending' },
      },
      dHostBadges: {},
      focusSide: 'prefill',
      focusBlockId: ctx.p1,
      connectorArrows: [
        {
          id: `pd-wt-d-to-coord-${ctx.d1}`,
          fromAnchor: `slab-${ctx.d1}`,
          toAnchor: 'pd-coord',
          fromSide: 'top',
          toSide: 'bottom',
          label: 'POST metaserver (D 地址)',
          color: '#7c3aed',
          dashed: true,
          curveStyle: 'cross_col',
          labelDy: 10,
        },
        {
          id: `pd-wt-coord-to-p-${ctx.p1}`,
          fromAnchor: 'pd-coord',
          toAnchor: `p-slab-${ctx.p1}`,
          fromSide: 'bottom',
          toSide: 'top',
          label: 'coord → P (do_remote_decode)',
          color: '#334155',
          dashed: true,
          curveStyle: 'cross_col',
          labelDy: -10,
        },
      ],
    }
  }

  if (step === 3) return buildPushStep3Write(ctx)

  if (step === 4) {
    allocateDecodeBlocks(ctx, false)
    releasePrefillBlocks(ctx)
    ctx.dSnap.requests.push(makeReqC(ctx, [ctx.d0, ctx.d1, ctx.d2], [ctx.h0, ctx.h1, ctx.h2], false))
    return {
      step,
      totalSteps: steps.length,
      steps,
      meta: steps[step],
      shortTitle: steps[step].shortTitle,
      apiBadge: 'P: wait_for_save() + _send_done() → P 端源块立刻释放',
      summary: `最后一层 WRITE 落盘后 P 端发 DONE 给 D 端；与 Pull 不同，Push 完毕 P 端立刻释放源块（#${ctx.p0}、#${ctx.p1} 挂回 MRU，#${ctx.p2} 退回队头），无需长期锁租约`,
      pSnap: ctx.pSnap,
      dSnap: ctx.dSnap,
      pBlockBadges: {
        [ctx.p0]: { label: '挂回MRU', tone: 'freed_mru' },
        [ctx.p1]: { label: '挂回MRU', tone: 'freed_mru' },
        [ctx.p2]: { label: '退回队头', tone: 'freed_lifo' },
      },
      dBlockBadges: {
        [ctx.d0]: { label: '就绪', tone: 'survived' },
        [ctx.d1]: { label: '就绪', tone: 'survived' },
        [ctx.d2]: { label: '就绪', tone: 'survived' },
      },
      dHostBadges: {},
      focusSide: 'decode',
      focusBlockId: ctx.d1,
      connectorArrows: [
        {
          id: `pd-wt-push-done-${ctx.p1}-${ctx.d1}`,
          fromAnchor: `p-slab-${ctx.p1}`,
          toAnchor: `slab-${ctx.d1}`,
          fromSide: 'right',
          toSide: 'left',
          label: 'P 端 DONE 通知就绪',
          color: '#047857',
          dashed: true,
          curveStyle: 'cross_col',
        },
      ],
    }
  }

  if (step === 5) return buildDecodeGenerateStep(ctx, steps, step)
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
      summary: '请求 A、B 稳态运行中；点击「下一步 ▶」演练新请求 C 跨 Prefill → Mooncake P2P → Decode 全流程',
      pSnap: args.pSnap,
      dSnap: args.dSnap,
      pBlockBadges: {},
      dBlockBadges: {},
      dHostBadges: {},
      focusSide: null,
      focusBlockId: null,
      connectorArrows: [],
    }
  }

  const ctx = buildContext(args)
  return isPush ? buildPushStep(ctx, clamped) : buildPullStep(ctx, clamped)
}
