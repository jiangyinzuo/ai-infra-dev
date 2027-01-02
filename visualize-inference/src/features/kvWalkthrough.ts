import { hashBlockTokensSha256 } from '../core/sha256.ts'
import type { KvManagerSnapshot } from './kvManagerModel.ts'

type WalkthroughBadgeTone =
  | 'revived'
  | 'allocated'
  | 'freed_lifo'
  | 'freed_mru'
  | 'evicted'
  | 'pending'
  | 'survived'

export interface WalkthroughBlockBadge {
  label: string
  tone: WalkthroughBadgeTone
}

type ConnectorCurveStyle = 'cross_col' | 'col3_left_arc' | 'col3_right_arc' | 'col3_inner_s'

export interface WalkthroughConnectorArrow {
  id: string
  fromAnchor: string
  toAnchor: string
  label: string
  color: string
  dashed?: boolean
  curveStyle: ConnectorCurveStyle
  fromSide: 'left' | 'right' | 'top' | 'bottom'
  toSide: 'left' | 'right' | 'top' | 'bottom'
  labelDy?: number
}

export type Level1Id = 'init' | 'req_c' | 'req_d' | 'pd_req_c'

export interface WalkthroughStepMeta {
  index: number
  l1Id: Level1Id
  l1Label: string
  l2Id: string
  l2Label: string
  l3Label: string
  shortTitle: string
}

export interface WalkthroughFrame {
  step: number
  totalSteps: number
  meta: WalkthroughStepMeta
  shortTitle: string
  apiBadge: string
  summary: string
  snapshot: KvManagerSnapshot
  blockBadges: Record<number, WalkthroughBlockBadge>
  focusBlockId: number | null
  connectorArrows: readonly WalkthroughConnectorArrow[]
}

export const WALKTHROUGH_STEPS: readonly WalkthroughStepMeta[] = [
  // Level 1: 初始态
  {
    index: 0,
    l1Id: 'init',
    l1Label: '初始态',
    l2Id: 'init-base',
    l2Label: '稳态基线',
    l3Label: '请求 A、B 运行中',
    shortTitle: '初始态',
  },
  // Level 1: 请求 C
  {
    index: 1,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-create',
    l2Label: '新增请求与建表',
    l3Label: '1. 切分 Logical Block 与计算 SHA-256',
    shortTitle: '请求 C：切分 Logical Block',
  },
  {
    index: 2,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-create',
    l2Label: '新增请求与建表',
    l3Label: '2. get_cached_block() 查表命中 LRU 缓存',
    shortTitle: '请求 C：HashMap 命中',
  },
  {
    index: 3,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-reuse',
    l2Label: '复用 LRU 缓存块',
    l3Label: '1. FreeKVCacheBlockQueue.remove() 摘除节点',
    shortTitle: '请求 C：从队列摘除 LRU 块',
  },
  {
    index: 4,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-reuse',
    l2Label: '复用 LRU 缓存块',
    l3Label: '2. BlockPool.touch() 置 ref_cnt=1 并写 BlockTable[0]',
    shortTitle: '请求 C：touch() 写 BlockTable[0]',
  },
  {
    index: 5,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-free1',
    l2Label: '获取 Free 块（块1）',
    l3Label: '1. FreeKVCacheBlockQueue.popleft_n() 弹出队头',
    shortTitle: '请求 C：弹出队头 Free 块',
  },
  {
    index: 6,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-free1',
    l2Label: '获取 Free 块（块1）',
    l3Label: '2. BlockPool.get_new_blocks() 分配并写 BlockTable[1]',
    shortTitle: '请求 C：写 BlockTable[1]',
  },
  {
    index: 7,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-free1',
    l2Label: '获取 Free 块（块1）',
    l3Label: '3. BlockPool.cache_full_blocks() 写满块 Hash 进表',
    shortTitle: '请求 C：满块写入 HashMap',
  },
  {
    index: 8,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-free2',
    l2Label: '获取 Free 块（尾块2）',
    l3Label: '1. FreeKVCacheBlockQueue.popleft_n() 弹出队头',
    shortTitle: '请求 C：弹出尾块 Free',
  },
  {
    index: 9,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-free2',
    l2Label: '获取 Free 块（尾块2）',
    l3Label: '2. get_new_blocks() 写 BlockTable[2]（未满 hash=None）',
    shortTitle: '请求 C：映射完成',
  },
  {
    index: 10,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-release',
    l2Label: '结束释放与回收',
    l3Label: '1. 无 hash 尾块 → prepend_n() 退回队列头段',
    shortTitle: '请求 C：尾块退回队头',
  },
  {
    index: 11,
    l1Id: 'req_c',
    l1Label: '请求 C',
    l2Id: 'c-release',
    l2Label: '结束释放与回收',
    l3Label: '2. 有 hash 块 → append_n() 挂回队列尾段（MRU）',
    shortTitle: '请求 C：缓存块挂回队尾',
  },
  // Level 1: 请求 D
  {
    index: 12,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-create',
    l2Label: '新增请求与建表',
    l3Label: '1. 切分长上下文全新 Logical Block（全未命中）并建空表',
    shortTitle: '请求 D：新建空 BlockTable',
  },
  {
    index: 13,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-drain',
    l2Label: '获取全部剩余 Free 块',
    l3Label: '1. popleft_n() 批量弹出剩余全部 Free 块（空块归 0）',
    shortTitle: '请求 D：弹出剩余全部 Free 块',
  },
  {
    index: 14,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-drain',
    l2Label: '获取全部剩余 Free 块',
    l3Label: '2. get_new_blocks() 分配内存并填 BlockTable 前 K-1 项',
    shortTitle: '请求 D：填前 K-1 项映射',
  },
  {
    index: 15,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-evict',
    l2Label: '空块耗尽 → 淘汰 LRU',
    l3Label: '1. popleft_n(1) 队头直指最冷 LRU 块并弹出',
    shortTitle: '请求 D：弹出最冷 LRU 块',
  },
  {
    index: 16,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-evict',
    l2Label: '空块耗尽 → 淘汰 LRU',
    l3Label: '2. _maybe_evict_cached_block() 清除旧 Hash 淘汰缓存',
    shortTitle: '请求 D：清除旧 Hash',
  },
  {
    index: 17,
    l1Id: 'req_d',
    l1Label: '请求 D',
    l2Id: 'd-evict',
    l2Label: '空块耗尽 → 淘汰 LRU',
    l3Label: '3. get_new_blocks() 覆写并写末项 BlockTable（队尾留存）',
    shortTitle: '请求 D：覆写完成映射',
  },
]

export const WALKTHROUGH_TOTAL_STEPS = WALKTHROUGH_STEPS.length

type ManagedReq = KvManagerSnapshot['requests'][number]
type PhysBlock = KvManagerSnapshot['physicalBlocks'][number]

interface Digest {
  short: string
  full: string
}

interface WalkthroughCtx {
  snap: KvManagerSnapshot
  byId: Map<number, PhysBlock>
  groupId: string
  groupColor: string
  f0Id: number
  f1Id: number
  restClean: number[]
  c0Id: number
  c1Id: number
  c0Digest: Digest
  f0Digest: Digest
  dDigests: Digest[]
}

function cloneSnapshot(snap: KvManagerSnapshot): KvManagerSnapshot {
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
    freeQueueIds: [...snap.freeQueueIds],
  }
}

function findPrimaryGroup(snap: KvManagerSnapshot): { id: string; color: string } {
  const nonTail = snap.deviceColumns.find(c => !c.isTailGroup) ?? snap.deviceColumns[0]
  return { id: nonTail.id, color: nonTail.color }
}

function pickQueueRoles(snap: KvManagerSnapshot): { cleanFree: number[]; cachedFree: number[] } {
  const byId = new Map(snap.physicalBlocks.map(b => [b.blockId, b]))
  const cleanFree: number[] = []
  const cachedFree: number[] = []
  for (const id of snap.freeQueueIds) {
    const blk = byId.get(id)
    if (!blk) continue
    if (blk.state === 'cached_free') cachedFree.push(id)
    else if (blk.state === 'free') cleanFree.push(id)
  }
  return { cleanFree, cachedFree }
}

function setActiveBlock(
  blk: PhysBlock,
  groupId: string,
  color: string,
  owner: string,
  digest: Digest | null,
) {
  blk.state = 'active'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 1
  blk.owners = [owner]
  blk.blockHash = digest ? digest.short : null
  blk.blockHashFull = digest ? digest.full : null
}

function setCachedFreeBlock(blk: PhysBlock, groupId: string, color: string, digest: Digest) {
  blk.state = 'cached_free'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = digest.short
  blk.blockHashFull = digest.full
}

function setCleanFreeBlock(blk: PhysBlock) {
  blk.state = 'free'
  blk.groupId = null
  blk.color = '#cbd5e1'
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = null
  blk.blockHashFull = null
}

function makeReqC(ctx: WalkthroughCtx, mappedPhys: [number, number, number], step: number): ManagedReq {
  const { groupId, c0Digest, f0Digest, snap } = ctx
  const B = snap.blockSize
  const partialTokens = Math.max(1, Math.floor(B * 0.5))
  const totalTokens = B * 2 + partialTokens
  return {
    id: 'req-c',
    label: step >= 10 ? '请求 C（已释放）' : '请求 C（新增）',
    tokens: totalTokens,
    tokensTooltip: `新增请求 C：共 ${totalTokens} tokens（2 个完整块 + 1 个未满尾块，block_size=${B}）`,
    totalLogicalBlocks: 3,
    omittedMiddleBlocks: 0,
    tables: {
      [groupId]: [
        {
          reqId: 'req-c',
          logicalIndex: 0,
          tokenStart: 0,
          tokenEnd: B,
          sharedPrefix: step >= 4 && step <= 9,
          groupId,
          physicalBlockId: mappedPhys[0],
          packedSlotIndex: null,
          blockHash: c0Digest.short,
          blockHashFull: c0Digest.full,
          hostBlockId: null,
        },
        {
          reqId: 'req-c',
          logicalIndex: 1,
          tokenStart: B,
          tokenEnd: B * 2,
          sharedPrefix: false,
          groupId,
          physicalBlockId: mappedPhys[1],
          packedSlotIndex: null,
          blockHash: f0Digest.short,
          blockHashFull: f0Digest.full,
          hostBlockId: null,
        },
        {
          reqId: 'req-c',
          logicalIndex: 2,
          tokenStart: B * 2,
          tokenEnd: totalTokens,
          sharedPrefix: false,
          groupId,
          physicalBlockId: mappedPhys[2],
          packedSlotIndex: null,
          blockHash: null,
          blockHashFull: null,
          hostBlockId: null,
        },
      ],
    },
  }
}

function makeReqD(ctx: WalkthroughCtx, freeCount: number, freeAssigned: boolean, evictedAssigned: boolean): ManagedReq {
  const { groupId, snap, f1Id, restClean, c1Id, dDigests } = ctx
  const B = snap.blockSize
  const totalBlocks = freeCount + 1 // K = (remaining free blocks) + 1 (forces 1 LRU eviction)
  const totalTokens = totalBlocks * B
  const freePoolOrder = [f1Id, ...restClean]
  // Display first 2 blocks + last 2 blocks (with omitted middle divider when totalBlocks > 4)
  const visibleIndices =
    totalBlocks > 4 ? [0, 1, totalBlocks - 2, totalBlocks - 1] : Array.from({ length: totalBlocks }, (_, i) => i)
  const omittedMiddleBlocks = Math.max(0, totalBlocks - visibleIndices.length)

  return {
    id: 'req-d',
    label: '请求 D（新增）',
    tokens: totalTokens,
    tokensTooltip: `新增请求 D：共 ${totalTokens.toLocaleString()} tokens（${totalBlocks} 个全新逻辑块，消耗全部 ${freeCount} 个 Free 块后再触发 1 次 LRU 淘汰）`,
    totalLogicalBlocks: totalBlocks,
    omittedMiddleBlocks,
    tables: {
      [groupId]: visibleIndices.map(logicalIdx => {
        const isLast = logicalIdx === totalBlocks - 1
        const physId = isLast
          ? evictedAssigned
            ? c1Id
            : -1
          : freeAssigned
            ? (freePoolOrder[logicalIdx] ?? -1)
            : -1
        const digest = dDigests[Math.min(logicalIdx, dDigests.length - 1)]
        return {
          reqId: 'req-d',
          logicalIndex: logicalIdx,
          tokenStart: logicalIdx * B,
          tokenEnd: (logicalIdx + 1) * B,
          sharedPrefix: false,
          groupId,
          physicalBlockId: physId,
          packedSlotIndex: null,
          blockHash: digest.short,
          blockHashFull: digest.full,
          hostBlockId: null,
        }
      }),
    },
  }
}

function makeFrame(
  step: number,
  apiBadge: string,
  summary: string,
  snap: KvManagerSnapshot,
  blockBadges: Record<number, WalkthroughBlockBadge>,
  focusBlockId: number | null,
  connectorArrows: readonly WalkthroughConnectorArrow[],
): WalkthroughFrame {
  const meta = WALKTHROUGH_STEPS[step]
  return {
    step,
    totalSteps: WALKTHROUGH_TOTAL_STEPS,
    meta,
    shortTitle: meta.shortTitle,
    apiBadge,
    summary,
    snapshot: snap,
    blockBadges,
    focusBlockId,
    connectorArrows,
  }
}

function buildReqCFrame(ctx: WalkthroughCtx, step: number): WalkthroughFrame {
  const { snap, byId, groupId, groupColor, f0Id, f1Id, restClean, c0Id, c1Id, c0Digest, f0Digest } = ctx
  const c0Blk = byId.get(c0Id)!
  const f0Blk = byId.get(f0Id)!
  const f1Blk = byId.get(f1Id)!

  if (step === 1) {
    snap.requests.push(makeReqC(ctx, [-1, -1, -1], step))
    return makeFrame(
      step,
      'Request → Logical Block + SHA-256',
      `新增请求 C：切分 3 个 Logical Block（块2 未满 hash=None），在 BlockTable 中预留 3 个待映射槽`,
      snap,
      {},
      null,
      [],
    )
  }

  if (step === 2) {
    snap.requests.push(makeReqC(ctx, [-1, -1, -1], step))
    return makeFrame(
      step,
      `BlockPool.get_cached_block() → #${c0Id}`,
      `查 BlockHashToBlockMap：逻辑块0 的 SHA-256 命中队列尾段 #${c0Id}（ref_cnt=0，可随时复用）`,
      snap,
      { [c0Id]: { label: 'Hash命中', tone: 'pending' } },
      c0Id,
      [
        {
          id: 'c-s2-lookup',
          fromAnchor: 'log-req-c-0',
          toAnchor: `fq-node-${c0Id}`,
          label: 'BlockPool.get_cached_block()',
          color: '#7c3aed',
          dashed: true,
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  if (step === 3) {
    // Atomic Step 1 of LRU reuse: splice #c0 out of FreeKVCacheBlockQueue (still ref_cnt=0 briefly before touch increments)
    snap.freeQueueIds = [f0Id, f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [-1, -1, -1], step))
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.remove(#${c0Id})`,
      `O(1) 修改前驱/后继指针，把 #${c0Id} 从 Cached 队列中摘除（此时队列尾段只剩 #${c1Id}）`,
      snap,
      { [c0Id]: { label: '已摘除', tone: 'revived' } },
      c0Id,
      [
        {
          id: 'c-s3-remove',
          fromAnchor: 'fq-cached-seg',
          toAnchor: `slab-${c0Id}`,
          label: 'FreeKVCacheBlockQueue.remove()',
          color: '#047857',
          dashed: true,
          curveStyle: 'col3_right_arc',
          fromSide: 'right',
          toSide: 'right',
        },
      ],
    )
  }

  if (step === 4) {
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    snap.freeQueueIds = [f0Id, f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, -1, -1], step))
    return makeFrame(
      step,
      `BlockPool.touch(#${c0Id})`,
      `#${c0Id} 的 ref_cnt: 0→1，写入请求 C 的 BlockTable[0] → #${c0Id}（零重算复用前缀）`,
      snap,
      { [c0Id]: { label: 'LRU复用', tone: 'revived' } },
      c0Id,
      [
        {
          id: 'c-s4-touch',
          fromAnchor: 'bt-req-c-0',
          toAnchor: `slab-${c0Id}`,
          label: 'BlockPool.touch()',
          color: '#047857',
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  if (step === 5) {
    // Atomic Step 1 of Free #1: pop #f0 from head
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    snap.freeQueueIds = [f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, -1, -1], step))
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.popleft_n(1) → #${f0Id}`,
      `逻辑块1 未命中缓存 → 从 FreeKVCacheBlockQueue 队头弹出空闲块 #${f0Id}`,
      snap,
      {
        [c0Id]: { label: 'LRU复用', tone: 'revived' },
        [f0Id]: { label: '已弹出', tone: 'allocated' },
      },
      f0Id,
      [
        {
          id: 'c-s5-pop',
          fromAnchor: 'fq-head',
          toAnchor: `slab-${f0Id}`,
          label: 'FreeKVCacheBlockQueue.popleft_n()',
          color: '#1d4ed8',
          dashed: true,
          curveStyle: 'col3_inner_s',
          fromSide: 'top',
          toSide: 'bottom',
        },
      ],
    )
  }

  if (step === 6) {
    // Atomic Step 2 of Free #1: allocate + write BlockTable[1] (hash not cached until full block computed)
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    setActiveBlock(f0Blk, groupId, groupColor, '请求 C', null)
    snap.freeQueueIds = [f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, f0Id, -1], step))
    return makeFrame(
      step,
      `BlockPool.get_new_blocks() → #${f0Id}`,
      `#${f0Id} 置 ref_cnt: 0→1，写入请求 C 的 BlockTable[1] → #${f0Id}（此时尚未写入 HashMap）`,
      snap,
      {
        [c0Id]: { label: 'LRU复用', tone: 'revived' },
        [f0Id]: { label: '新分配', tone: 'allocated' },
      },
      f0Id,
      [
        {
          id: 'c-s6-bind',
          fromAnchor: 'bt-req-c-1',
          toAnchor: `slab-${f0Id}`,
          label: 'BlockPool.get_new_blocks()',
          color: '#1d4ed8',
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  if (step === 7) {
    // Atomic Step 3 of Free #1: cache_full_blocks() registers block_hash in BlockHashToBlockMap
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    setActiveBlock(f0Blk, groupId, groupColor, '请求 C', f0Digest)
    snap.freeQueueIds = [f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, f0Id, -1], step))
    return makeFrame(
      step,
      `BlockPool.cache_full_blocks(#${f0Id})`,
      `逻辑块1 为满块 → 绑定链式 SHA-256 并插入 BlockHashToBlockMap，后续请求可复用 #${f0Id}`,
      snap,
      {
        [c0Id]: { label: 'LRU复用', tone: 'revived' },
        [f0Id]: { label: '已写Hash', tone: 'pending' },
      },
      f0Id,
      [
        {
          id: 'c-s7-hash',
          fromAnchor: 'log-req-c-1',
          toAnchor: `slab-${f0Id}`,
          label: 'BlockPool.cache_full_blocks()',
          color: '#7c3aed',
          dashed: true,
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  if (step === 8) {
    // Atomic Step 1 of Free #2 (tail block): pop #f1 from head
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    setActiveBlock(f0Blk, groupId, groupColor, '请求 C', f0Digest)
    snap.freeQueueIds = [...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, f0Id, -1], step))
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.popleft_n(1) → #${f1Id}`,
      `为未满尾块逻辑块2 分配内存 → 再从队头弹出空闲块 #${f1Id}`,
      snap,
      {
        [c0Id]: { label: 'LRU复用', tone: 'revived' },
        [f0Id]: { label: '新分配', tone: 'allocated' },
        [f1Id]: { label: '已弹出', tone: 'allocated' },
      },
      f1Id,
      [
        {
          id: 'c-s8-pop',
          fromAnchor: 'fq-head',
          toAnchor: `slab-${f1Id}`,
          label: 'FreeKVCacheBlockQueue.popleft_n()',
          color: '#1d4ed8',
          dashed: true,
          curveStyle: 'col3_inner_s',
          fromSide: 'top',
          toSide: 'bottom',
        },
      ],
    )
  }

  if (step === 9) {
    // Atomic Step 2 of Free #2: allocate + map BlockTable[2] (partial tail keeps block_hash = None)
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    setActiveBlock(f0Blk, groupId, groupColor, '请求 C', f0Digest)
    setActiveBlock(f1Blk, groupId, groupColor, '请求 C', null)
    snap.freeQueueIds = [...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, f0Id, f1Id], step))
    return makeFrame(
      step,
      `BlockPool.get_new_blocks() → #${f1Id}`,
      `#${f1Id} 置 ref_cnt: 0→1（未满块 block_hash=None），写入 BlockTable[2] → #${f1Id}，请求 C 全部映射就绪`,
      snap,
      {
        [c0Id]: { label: 'LRU复用', tone: 'revived' },
        [f0Id]: { label: '新分配', tone: 'allocated' },
        [f1Id]: { label: '新分配', tone: 'allocated' },
      },
      f1Id,
      [
        {
          id: 'c-s9-bind',
          fromAnchor: 'bt-req-c-2',
          toAnchor: `slab-${f1Id}`,
          label: 'BlockPool.get_new_blocks()',
          color: '#1d4ed8',
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  if (step === 10) {
    // Release Step 1: unhashed tail #f1 -> prepend_n() to Free head
    setActiveBlock(c0Blk, groupId, groupColor, '请求 C', c0Digest)
    setActiveBlock(f0Blk, groupId, groupColor, '请求 C', f0Digest)
    setCleanFreeBlock(f1Blk)
    snap.freeQueueIds = [f1Id, ...restClean, c1Id]
    snap.requests.push(makeReqC(ctx, [c0Id, f0Id, -1], step))
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.prepend_n([#${f1Id}])`,
      `请求 C 结束释放：#${f1Id} 无 hash（block_hash is None），ref_cnt: 1→0 并插回队列头段优先复用`,
      snap,
      { [f1Id]: { label: '退回队头', tone: 'freed_lifo' } },
      f1Id,
      [
        {
          id: 'c-s10-prepend',
          fromAnchor: `slab-${f1Id}`,
          toAnchor: `fq-node-${f1Id}`,
          label: 'FreeKVCacheBlockQueue.prepend_n()',
          color: '#334155',
          curveStyle: 'col3_left_arc',
          fromSide: 'left',
          toSide: 'left',
        },
      ],
    )
  }

  // Step 11: Release Step 2: hashed blocks #f0, #c0 -> append_n() to Cached tail (MRU)
  setCleanFreeBlock(f1Blk)
  setCachedFreeBlock(f0Blk, groupId, groupColor, f0Digest)
  setCachedFreeBlock(c0Blk, groupId, groupColor, c0Digest)
  snap.freeQueueIds = [f1Id, ...restClean, c1Id, f0Id, c0Id]
  snap.requests.push(makeReqC(ctx, [-1, -1, -1], step))
  return makeFrame(
    step,
    `FreeKVCacheBlockQueue.append_n([#${f0Id}, #${c0Id}])`,
    `有 hash 的 #${f0Id}、#${c0Id} 置 ref_cnt: 1→0 并逆序挂到队尾（MRU）；#${c0Id} 成功排到了 #${c1Id} 之后`,
    snap,
    {
      [f0Id]: { label: '挂回队尾', tone: 'freed_mru' },
      [c0Id]: { label: '挂回队尾', tone: 'freed_mru' },
    },
    c0Id,
    [
      {
        id: 'c-s11-append',
        fromAnchor: `slab-${c0Id}`,
        toAnchor: `fq-node-${c0Id}`,
        label: 'FreeKVCacheBlockQueue.append_n()',
        color: '#b45309',
        curveStyle: 'col3_right_arc',
        fromSide: 'right',
        toSide: 'right',
      },
    ],
  )
}

function buildReqDFrame(ctx: WalkthroughCtx, step: number): WalkthroughFrame {
  const { snap, byId, groupId, groupColor, f0Id, f1Id, restClean, c0Id, c1Id, c0Digest, f0Digest, dDigests } = ctx
  const f0Blk = byId.get(f0Id)!
  const f1Blk = byId.get(f1Id)!
  const c0Blk = byId.get(c0Id)!
  const c1Blk = byId.get(c1Id)!
  const allFreeForD = [f1Id, ...restClean]
  const freeCount = allFreeForD.length
  const totalBlocksD = freeCount + 1
  const lastFreeId = allFreeForD[allFreeForD.length - 1]

  // Starting state for Request D = post-Request-C released pool: Free=[f1, ...restClean], Cached=[c1, f0, c0]
  setCleanFreeBlock(f1Blk)
  setCachedFreeBlock(f0Blk, groupId, groupColor, f0Digest)
  setCachedFreeBlock(c0Blk, groupId, groupColor, c0Digest)

  if (step === 12) {
    snap.freeQueueIds = [...allFreeForD, c1Id, f0Id, c0Id]
    snap.requests.push(makeReqD(ctx, freeCount, false, false))
    return makeFrame(
      step,
      'Request D → Logical Block + SHA-256',
      `新增请求 D（${totalBlocksD} 个全新逻辑块，全未命中缓存），建空 BlockTable；当前 Free 仅剩 ${freeCount} 块`,
      snap,
      {},
      null,
      [],
    )
  }

  if (step === 13) {
    // Atomic Step 1 of draining Free: popleft_n(freeCount) empties the entire Free section!
    snap.freeQueueIds = [c1Id, f0Id, c0Id]
    snap.requests.push(makeReqD(ctx, freeCount, false, false))
    const badges: Record<number, WalkthroughBlockBadge> = {}
    for (const id of allFreeForD) badges[id] = { label: '已弹出', tone: 'allocated' }
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.popleft_n(${freeCount})`,
      `从队头批量弹出全部 ${freeCount} 个 Free 块；Free 区归 0，head.next 现直接指向最冷 LRU 块 #${c1Id}`,
      snap,
      badges,
      f1Id,
      [
        {
          id: 'd-s13-pop',
          fromAnchor: 'fq-head',
          toAnchor: `slab-${f1Id}`,
          label: `FreeKVCacheBlockQueue.popleft_n(${freeCount})`,
          color: '#1d4ed8',
          dashed: true,
          curveStyle: 'col3_inner_s',
          fromSide: 'top',
          toSide: 'bottom',
        },
      ],
    )
  }

  if (step === 14) {
    // Atomic Step 2 of draining Free: assign all K-1 slabs to Request D & fill BlockTable[0..K-2]
    allFreeForD.forEach((id, idx) => {
      const blk = byId.get(id)!
      setActiveBlock(blk, groupId, groupColor, '请求 D', dDigests[idx])
    })
    snap.freeQueueIds = [c1Id, f0Id, c0Id]
    snap.requests.push(makeReqD(ctx, freeCount, true, false))
    const badges: Record<number, WalkthroughBlockBadge> = {}
    for (const id of allFreeForD) badges[id] = { label: '请求D分配', tone: 'allocated' }
    return makeFrame(
      step,
      `BlockPool.get_new_blocks(${freeCount})`,
      `全部 ${freeCount} 个空块置 ref_cnt: 0→1 并填入 BlockTable[0..${freeCount - 1}]；末块（逻辑块${totalBlocksD - 1}）仍缺 1 块`,
      snap,
      badges,
      lastFreeId,
      [
        {
          id: 'd-s14-bind',
          fromAnchor: `bt-req-d-${freeCount - 1}`,
          toAnchor: `slab-${lastFreeId}`,
          label: 'BlockPool.get_new_blocks()',
          color: '#1d4ed8',
          curveStyle: 'cross_col',
          fromSide: 'right',
          toSide: 'left',
        },
      ],
    )
  }

  // From step 15 onward, all K-1 Free blocks are active under Request D
  allFreeForD.forEach((id, idx) => {
    const blk = byId.get(id)!
    setActiveBlock(blk, groupId, groupColor, '请求 D', dDigests[idx])
  })

  if (step === 15) {
    // Atomic Step 1 of LRU eviction: popleft_n(1) pops coldest LRU block #c1 from head!
    snap.freeQueueIds = [f0Id, c0Id]
    snap.requests.push(makeReqD(ctx, freeCount, true, false))
    return makeFrame(
      step,
      `FreeKVCacheBlockQueue.popleft_n(1) → #${c1Id}`,
      `Free 已空 → 为逻辑块${totalBlocksD - 1} 调 popleft_n(1)，直接弹出队头最冷缓存块 #${c1Id}（#${c0Id} 留在队尾）`,
      snap,
      {
        [c1Id]: { label: '弹出最冷', tone: 'evicted' },
        [c0Id]: { label: '队尾留存', tone: 'survived' },
      },
      c1Id,
      [
        {
          id: 'd-s15-pop',
          fromAnchor: 'fq-cached-seg',
          toAnchor: `slab-${c1Id}`,
          label: 'FreeKVCacheBlockQueue.popleft_n(1)',
          color: '#dc2626',
          dashed: true,
          curveStyle: 'col3_right_arc',
          fromSide: 'right',
          toSide: 'right',
        },
      ],
    )
  }

  if (step === 16) {
    // Atomic Step 2 of LRU eviction: _maybe_evict_cached_block(#c1) removes old hash from BlockHashToBlockMap!
    setCleanFreeBlock(c1Blk)
    snap.freeQueueIds = [f0Id, c0Id]
    snap.requests.push(makeReqD(ctx, freeCount, true, false))
    return makeFrame(
      step,
      `BlockPool._maybe_evict_cached_block(#${c1Id})`,
      `检测到 #${c1Id} 带有旧 block_hash → 从 BlockHashToBlockMap 清除旧 Hash 并置 block_hash=None`,
      snap,
      {
        [c1Id]: { label: '清旧Hash', tone: 'evicted' },
        [c0Id]: { label: '队尾留存', tone: 'survived' },
      },
      c1Id,
      [
        {
          id: 'd-s16-evict',
          fromAnchor: 'fq-cached-seg',
          toAnchor: `slab-${c1Id}`,
          label: 'BlockPool._maybe_evict_cached_block()',
          color: '#dc2626',
          curveStyle: 'col3_right_arc',
          fromSide: 'right',
          toSide: 'right',
        },
      ],
    )
  }

  // Step 17: Atomic Step 3 of LRU eviction: overwrite #c1 -> ref_cnt=1, bind Request D BlockTable[K-1]
  setActiveBlock(c1Blk, groupId, groupColor, '请求 D', dDigests[dDigests.length - 1])
  snap.freeQueueIds = [f0Id, c0Id]
  snap.requests.push(makeReqD(ctx, freeCount, true, true))
  return makeFrame(
    step,
    `BlockPool.get_new_blocks() → #${c1Id}`,
    `#${c1Id} 覆写给请求 D（ref_cnt: 0→1）并写入 BlockTable[${totalBlocksD - 1}]；刚被请求 C 刷新的 #${c0Id} 安然留存队尾！`,
    snap,
    {
      [c1Id]: { label: 'LRU淘汰覆写', tone: 'evicted' },
      [c0Id]: { label: '队尾留存', tone: 'survived' },
    },
    c1Id,
    [
      {
        id: 'd-s17-bind',
        fromAnchor: `bt-req-d-${totalBlocksD - 1}`,
        toAnchor: `slab-${c1Id}`,
        label: 'BlockPool.get_new_blocks()',
        color: '#dc2626',
        curveStyle: 'cross_col',
        fromSide: 'right',
        toSide: 'left',
      },
    ],
  )
}

/**
 * Apply deterministic 3-level Request C + Request D walkthrough (Steps 0..17)
 * directly on top of any live `KvManagerSnapshot` without mutating the input.
 */
export function buildWalkthroughFrame(baseSnap: KvManagerSnapshot, rawStep: number): WalkthroughFrame {
  const step = Math.max(0, Math.min(WALKTHROUGH_TOTAL_STEPS - 1, Math.trunc(rawStep)))
  const { cleanFree, cachedFree } = pickQueueRoles(baseSnap)
  if (step === 0 || cleanFree.length < 2 || cachedFree.length < 2) {
    return makeFrame(
      0,
      '稳态基线',
      '请求 A、B 运行中；FreeKVCacheBlockQueue 前段为 Free 空块，后段为 Cached 缓存块',
      baseSnap,
      {},
      null,
      [],
    )
  }

  const snap = cloneSnapshot(baseSnap)
  const byId = new Map(snap.physicalBlocks.map(b => [b.blockId, b]))
  const { id: groupId, color: groupColor } = findPrimaryGroup(snap)
  const [f0Id, f1Id, ...restClean] = cleanFree
  const [c0Id, c1Id] = cachedFree
  const c0Blk = byId.get(c0Id)!

  const c0Digest: Digest = { short: c0Blk.blockHash ?? '0x0000', full: c0Blk.blockHashFull ?? '00'.repeat(32) }
  const f0Full = hashBlockTokensSha256(c0Digest.full, `reqC:${snap.mode}:b1:9101..9104`)
  const f0Digest: Digest = { short: `0x${f0Full.slice(0, 14)}…`, full: f0Full }

  // Chain authentic SHA-256 digests for all Request D logical blocks
  const dCount = restClean.length + 2
  const dDigests: Digest[] = []
  let prevD: string | null = null
  for (let i = 0; i < dCount; i++) {
    const full = hashBlockTokensSha256(prevD, `reqD:${snap.mode}:b${i}:${9200 + i * 7}`)
    dDigests.push({ short: `0x${full.slice(0, 14)}…`, full })
    prevD = full
  }

  const ctx: WalkthroughCtx = {
    snap,
    byId,
    groupId,
    groupColor,
    f0Id,
    f1Id,
    restClean,
    c0Id,
    c1Id,
    c0Digest,
    f0Digest,
    dDigests,
  }

  return step <= 11 ? buildReqCFrame(ctx, step) : buildReqDFrame(ctx, step)
}
