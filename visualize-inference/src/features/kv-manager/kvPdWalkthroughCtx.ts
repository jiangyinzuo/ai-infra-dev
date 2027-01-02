import { hashBlockTokensSha256 } from '../../core/sha256.ts'
import type { KvManagerSnapshot } from './kvManagerModel.ts'
import type { PdSideModes } from './kvModelRegistry.ts'
import type { PdConfig, PdInspectedSide } from './kvPdBridge.ts'
import type { WalkthroughBlockBadge } from './kvWalkthrough.ts'
import {
  appendQueueBlockId,
  cloneKvSnapshot,
  findPrimaryDeviceGroup,
  prependQueueBlockId,
  removeQueueBlockId,
  setPhysBlockActive,
  setPhysBlockCachedFree,
  setPhysBlockCleanFree,
  type WalkthroughHashDigest,
} from './kvWalkthroughPrimitives.ts'

type PdClientStage = 'idle' | 'sent' | 'ttft' | 'streaming' | 'done'

export interface PdClientIngressCard {
  reqLabel: string
  tokens: number | null
  stage: PdClientStage
  detail: string
  active: boolean
}

type PhysBlock = KvManagerSnapshot['physicalBlocks'][number]
type HostBlock = KvManagerSnapshot['hostBlocks'][number]
type ManagedReq = KvManagerSnapshot['requests'][number]

export const REQ_P_ID = 'req-p'
export const REQ_D_ID = 'req-d'

export interface PdWalkthroughCtx {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  pById: Map<number, PhysBlock>
  dById: Map<number, PhysBlock>
  hById: Map<number, HostBlock>
  pGroupId: string
  pGroupColor: string
  dGroupId: string
  dGroupColor: string
  reqCTokens: number
  pLogicalBs: number
  dLogicalBs: number
  pTotalBlocks: number
  pBlockIds: number[]
  pBlockIsFull: boolean[]
  pBlockDigests: (WalkthroughHashDigest | null)[]
  pTransferSrc: number
  d0: number
  d1: number
  d2: number
  h0: number | null
  h1: number | null
  h2: number | null
  resId: number | null
  d0Digest: WalkthroughHashDigest
  b1Digest: WalkthroughHashDigest
  hasHiSparse: boolean
  transformLabel: string | null
  sideModes: PdSideModes
  pdConfig: PdConfig
}

export function labelPdSteadyRequests(raw: KvManagerSnapshot, side: PdInspectedSide): KvManagerSnapshot {
  const snap = cloneKvSnapshot(raw)
  const prefix = side === 'prefill' ? 'p-' : 'd-'
  const ownerMap: Record<string, string> =
    side === 'prefill'
      ? { '请求 A': '请求 P-A', '请求 B': '请求 P-B' }
      : { '请求 A': '请求 D-A', '请求 B': '请求 D-B' }
  const labelMap: Record<string, string> =
    side === 'prefill'
      ? { 'req-a': '请求 P-A（在途 Prefill）', 'req-b': '请求 P-B（在途 Prefill）' }
      : { 'req-a': '请求 D-A（Decode 生成中）', 'req-b': '请求 D-B（Decode 生成中）' }

  for (const req of snap.requests) {
    const nextId = `${prefix}${req.id}`
    if (labelMap[req.id]) req.label = labelMap[req.id]
    req.id = nextId
    for (const entries of Object.values(req.tables)) {
      for (const entry of entries) entry.reqId = nextId
    }
  }
  for (const blk of snap.physicalBlocks) {
    blk.owners = blk.owners.map(o => ownerMap[o] ?? o)
  }
  for (const hb of snap.hostBlocks) {
    hb.owners = hb.owners.map(o => ownerMap[o] ?? o)
  }
  return snap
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

function makeDigest(parentFull: string | null, seed: number): WalkthroughHashDigest {
  const full = hashBlockTokensSha256(parentFull, `pd-req-c-block-${seed}`)
  return { full, short: `0x${full.slice(0, 8)}…` }
}

export function makeClientIngress(
  tokens: number | null,
  stage: PdClientStage,
  detail: string,
  active: boolean,
): PdClientIngressCard {
  return { reqLabel: 'Client（用户请求 C）', tokens, stage, detail, active }
}

export function formatBlockIdList(ids: readonly number[]): string {
  return ids.map(id => `#${id}`).join('、')
}

export function makeReqP(ctx: PdWalkthroughCtx, mapped: boolean): ManagedReq {
  const pDcp = ctx.pSnap.workerSlice.parallel.dcpSize
  const bs = ctx.pSnap.blockSize
  const entries = ctx.pBlockIds.map((pid, idx) => {
    const start = idx * ctx.pLogicalBs
    const end = Math.min(ctx.reqCTokens, (idx + 1) * ctx.pLogicalBs)
    const digest = ctx.pBlockDigests[idx]
    return {
      reqId: REQ_P_ID,
      logicalIndex: idx,
      tokenStart: start,
      tokenEnd: end,
      groupId: ctx.pGroupId,
      physicalBlockId: mapped ? pid : -1,
      hostBlockId: null,
      packedSlotIndex: null,
      sharedPrefix: false,
      blockHash: digest?.short ?? null,
      blockHashFull: digest?.full ?? null,
    }
  })

  const fullCount = ctx.pBlockIsFull.filter(Boolean).length
  const tailCount = ctx.pTotalBlocks - fullCount
  const logicalDesc =
    pDcp > 1
      ? `P 端 logical_block_size = ${bs} × ${pDcp} (dcp_size) = ${ctx.pLogicalBs} tokens`
      : `P 端 logical_block_size = ${ctx.pLogicalBs} tokens`

  return {
    id: REQ_P_ID,
    label: 'req_P（请求 C, Prefill 副本）',
    tokens: ctx.reqCTokens,
    totalLogicalBlocks: ctx.pTotalBlocks,
    omittedMiddleBlocks: Math.max(0, ctx.pTotalBlocks - ctx.pBlockIds.length),
    tokensTooltip: `${logicalDesc}\n${fullCount} 个满块 + ${tailCount} 个未满尾块，仅驻留 P 端 Scheduler.requests`,
    tables: { [ctx.pGroupId]: entries },
  }
}

export function makeReqD(
  ctx: PdWalkthroughCtx,
  dBlockIds: [number, number, number],
  dHostIds: [number | null, number | null, number | null],
  withBlock1Hash: boolean,
): ManagedReq {
  const dDcp = ctx.dSnap.workerSlice.parallel.dcpSize
  const bs = ctx.dSnap.blockSize
  const lb = ctx.dLogicalBs
  const tailTokens = ctx.reqCTokens - lb * 2
  const specs: readonly {
    idx: number
    start: number
    end: number
    sharedPrefix: boolean
    digest: WalkthroughHashDigest | null
  }[] = [
    { idx: 0, start: 0, end: lb, sharedPrefix: true, digest: ctx.d0Digest },
    { idx: 1, start: lb, end: lb * 2, sharedPrefix: false, digest: withBlock1Hash ? ctx.b1Digest : null },
    { idx: 2, start: lb * 2, end: ctx.reqCTokens, sharedPrefix: false, digest: null },
  ]
  const entries = specs.map(s => ({
    reqId: REQ_D_ID,
    logicalIndex: s.idx,
    tokenStart: s.start,
    tokenEnd: s.end,
    groupId: ctx.dGroupId,
    physicalBlockId: dBlockIds[s.idx],
    hostBlockId: dHostIds[s.idx],
    packedSlotIndex: null,
    sharedPrefix: s.sharedPrefix,
    blockHash: s.digest?.short ?? null,
    blockHashFull: s.digest?.full ?? null,
  }))

  const logicalDesc =
    dDcp > 1
      ? `D 端 logical_block_size = ${bs} × ${dDcp} (dcp_size) = ${lb} tokens`
      : `D 端 logical_block_size = ${lb} tokens`

  return {
    id: REQ_D_ID,
    label: 'req_D（请求 C, Decode 副本）',
    tokens: ctx.reqCTokens,
    totalLogicalBlocks: 3,
    omittedMiddleBlocks: 0,
    tokensTooltip: `${logicalDesc}\n2 个满块 (${lb * 2} tokens) + 1 个未满尾块 (${tailTokens} tokens)，仅驻留 D 端 Scheduler.requests`,
    tables: { [ctx.dGroupId]: entries },
  }
}

export function buildPdWalkthroughCtx(args: {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  sideModes: PdSideModes
  pdConfig: PdConfig
}): PdWalkthroughCtx {
  const pSnap = labelPdSteadyRequests(args.pSnap, 'prefill')
  const dSnap = labelPdSteadyRequests(args.dSnap, 'decode')
  const pById = new Map(pSnap.physicalBlocks.map(b => [b.blockId, b]))
  const dById = new Map(dSnap.physicalBlocks.map(b => [b.blockId, b]))
  const hById = new Map(dSnap.hostBlocks.map(hb => [hb.blockId, hb]))
  const pGroup = findPrimaryDeviceGroup(pSnap)
  const dGroup = findPrimaryDeviceGroup(dSnap)

  const pLogicalBs = pSnap.workerSlice.logicalBlockSize
  const dLogicalBs = dSnap.workerSlice.logicalBlockSize
  const reqCTokens = dLogicalBs * 2 + Math.max(1, Math.floor(dLogicalBs * 0.5))

  const pClean = pSnap.freeQueueIds.filter(id => pById.get(id)?.state === 'free')
  const dClean = dSnap.freeQueueIds.filter(id => dById.get(id)?.state === 'free')
  const dCached = dSnap.freeQueueIds.filter(id => dById.get(id)?.state === 'cached_free')

  const pTotalBlocks = Math.max(1, Math.ceil(reqCTokens / pLogicalBs))
  const pDisplayedCount = Math.min(pTotalBlocks, Math.max(1, Math.min(3, pClean.length || 3)))
  const pBlockIds = Array.from({ length: pDisplayedCount }, (_, i) => pClean[i] ?? i + 1)
  const pBlockIsFull = pBlockIds.map((_, idx) => (idx + 1) * pLogicalBs <= reqCTokens)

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
  const d0Digest: WalkthroughHashDigest =
    d0Blk?.blockHash && d0Blk.blockHashFull
      ? { short: d0Blk.blockHash, full: d0Blk.blockHashFull }
      : makeDigest(null, 501)
  const b1Digest = makeDigest(d0Digest.full, 709)

  const pBlockDigests: (WalkthroughHashDigest | null)[] = []
  let pPrevFull: string | null = null
  for (let idx = 0; idx < pBlockIds.length; idx++) {
    if (!pBlockIsFull[idx]) {
      pBlockDigests.push(null)
      continue
    }
    const digest: WalkthroughHashDigest =
      pLogicalBs === dLogicalBs && idx === 0
        ? d0Digest
        : pLogicalBs === dLogicalBs && idx === 1
          ? b1Digest
          : makeDigest(pPrevFull, 811 + idx)
    pBlockDigests.push(digest)
    pPrevFull = digest.full
  }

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
    reqCTokens,
    pLogicalBs,
    dLogicalBs,
    pTotalBlocks,
    pBlockIds,
    pBlockIsFull,
    pBlockDigests,
    pTransferSrc: pBlockIds[Math.min(1, pBlockIds.length - 1)],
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

export function allocatePrefillBlocks(ctx: PdWalkthroughCtx): void {
  for (let idx = 0; idx < ctx.pBlockIds.length; idx++) {
    const id = ctx.pBlockIds[idx]
    const blk = ctx.pById.get(id)
    if (!blk) continue
    setPhysBlockActive(blk, ctx.pGroupId, ctx.pGroupColor, 'req_P', ctx.pBlockDigests[idx])
    removeQueueBlockId(ctx.pSnap, id)
  }
}

export function releasePrefillBlocks(ctx: PdWalkthroughCtx): void {
  for (let idx = 0; idx < ctx.pBlockIds.length; idx++) {
    const id = ctx.pBlockIds[idx]
    const blk = ctx.pById.get(id)
    if (!blk) continue
    const digest = ctx.pBlockDigests[idx]
    if (ctx.pBlockIsFull[idx] && digest) {
      setPhysBlockCachedFree(blk, ctx.pGroupId, ctx.pGroupColor, digest)
      appendQueueBlockId(ctx.pSnap, id)
    } else {
      setPhysBlockCleanFree(blk)
      prependQueueBlockId(ctx.pSnap, id)
    }
  }
}

export function buildPrefillReleaseBadges(ctx: PdWalkthroughCtx): Record<number, WalkthroughBlockBadge> {
  const badges: Record<number, WalkthroughBlockBadge> = {}
  for (let idx = 0; idx < ctx.pBlockIds.length; idx++) {
    const id = ctx.pBlockIds[idx]
    badges[id] = ctx.pBlockIsFull[idx]
      ? { label: '挂回MRU', tone: 'freed_mru' }
      : { label: '退回队头', tone: 'freed_lifo' }
  }
  return badges
}

export function buildPrefillUniformBadges(
  ctx: PdWalkthroughCtx,
  badge: WalkthroughBlockBadge,
  tailBadge?: WalkthroughBlockBadge,
): Record<number, WalkthroughBlockBadge> {
  const badges: Record<number, WalkthroughBlockBadge> = {}
  for (let idx = 0; idx < ctx.pBlockIds.length; idx++) {
    const id = ctx.pBlockIds[idx]
    badges[id] = !ctx.pBlockIsFull[idx] && tailBadge ? tailBadge : badge
  }
  return badges
}

export function allocateDecodeBlocks(ctx: PdWalkthroughCtx, withBlock1Hash: boolean): void {
  const activeSpecs: readonly [number, WalkthroughHashDigest | null][] = [
    [ctx.d0, ctx.d0Digest],
    [ctx.d1, withBlock1Hash ? ctx.b1Digest : null],
    [ctx.d2, null],
  ]
  for (const [id, digest] of activeSpecs) {
    const blk = ctx.dById.get(id)
    if (!blk) continue
    setPhysBlockActive(blk, ctx.dGroupId, ctx.dGroupColor, 'req_D', digest)
    removeQueueBlockId(ctx.dSnap, id)
  }
  if (!ctx.hasHiSparse) return
  const h0 = ctx.h0 !== null ? ctx.hById.get(ctx.h0) : null
  if (h0) {
    h0.refCount = Math.max(2, h0.refCount + 1)
    h0.state = 'shared'
  }
  for (const hid of [ctx.h1, ctx.h2]) {
    const hb = hid !== null ? ctx.hById.get(hid) : null
    if (!hb) continue
    hb.refCount = 1
    hb.state = 'active'
  }
}

export function releaseDecodeBlocks(ctx: PdWalkthroughCtx): void {
  const b2 = ctx.dById.get(ctx.d2)
  if (b2) {
    setPhysBlockCleanFree(b2)
    prependQueueBlockId(ctx.dSnap, ctx.d2)
  }
  for (const [id, digest] of [
    [ctx.d0, ctx.d0Digest],
    [ctx.d1, ctx.b1Digest],
  ] as const) {
    const blk = ctx.dById.get(id)
    if (!blk) continue
    setPhysBlockCachedFree(blk, ctx.dGroupId, ctx.dGroupColor, digest)
    appendQueueBlockId(ctx.dSnap, id)
  }
  if (!ctx.hasHiSparse) return
  for (const hid of [ctx.h1, ctx.h2]) {
    const hb = hid !== null ? ctx.hById.get(hid) : null
    if (!hb) continue
    hb.refCount = 0
    hb.state = 'free'
  }
}

export function makeHostBadges(
  ctx: PdWalkthroughCtx,
  b0: WalkthroughBlockBadge | null,
  b1: WalkthroughBlockBadge | null,
  b2: WalkthroughBlockBadge | null,
): Record<number, WalkthroughBlockBadge> {
  if (!ctx.hasHiSparse) return {}
  const res: Record<number, WalkthroughBlockBadge> = {}
  if (ctx.h0 !== null && b0) res[ctx.h0] = b0
  if (ctx.h1 !== null && b1) res[ctx.h1] = b1
  if (ctx.h2 !== null && b2) res[ctx.h2] = b2
  return res
}
