import { VLLM_NONE_HASH, hashBlockTokensSha256, sha256Hex } from '../../core/sha256.ts'
import {
  formatMixRatio,
  type HostBlockSlot,
  type KvGroupColumn,
  type KvLayoutSection,
  type LogicalBlockEntry,
  type ManagedRequest,
  type ModeBuildContext,
  type ModePlanResult,
  type PackedSlabPageSlot,
  type PhysicalBlockSlot,
} from './kvManagerTypes.ts'
import { INDEXER_FORMAT_SPECS } from './kvModelRegistry.ts'

interface BlockHashDigest {
  short: string
  full: string
}

function formatShortSha256(fullHex: string): string {
  return `0x${fullHex.slice(0, 14)}…`
}

/**
 * Compute real vLLM V1 parent-chained SHA-256 block hashes (`vllm/v1/core/kv_cache_utils.py::hash_block_tokens`).
 * Block 0 chains from `VLLM_NONE_HASH = sha256("vllm-none-hash")`; each subsequent block hashes
 * `(parent_block_hash, curr_block_tokens, extra_keys)` so shared prefixes yield identical 64-hex digests.
 */
function buildChainedHashBook(
  indicesA: number[],
  indicesB: number[],
  sharedSet: Set<number>,
  blockSize: number,
): {
  shared: Map<number, BlockHashDigest>
  reqA: Map<number, BlockHashDigest>
  reqB: Map<number, BlockHashDigest>
  cachedFree: readonly BlockHashDigest[]
} {
  const shared = new Map<number, BlockHashDigest>()
  let parentHex: string | null = null
  for (const idx of indicesA) {
    if (!sharedSet.has(idx)) continue
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentHex, `shared_prefix|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    shared.set(idx, { short: formatShortSha256(full), full })
    parentHex = full
  }

  const sharedTip = parentHex ?? VLLM_NONE_HASH
  const reqA = new Map<number, BlockHashDigest>()
  let parentA = sharedTip
  for (const idx of indicesA) {
    if (sharedSet.has(idx)) {
      reqA.set(idx, shared.get(idx)!)
      continue
    }
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentA, `req_A|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    reqA.set(idx, { short: formatShortSha256(full), full })
    parentA = full
  }

  const reqB = new Map<number, BlockHashDigest>()
  let parentB = sharedTip
  for (const idx of indicesB) {
    if (sharedSet.has(idx)) {
      reqB.set(idx, shared.get(idx)!)
      continue
    }
    const start = idx * blockSize
    const full = hashBlockTokensSha256(parentB, `req_B|b=${idx}|tok=[${start}..${start + blockSize - 1}]`)
    reqB.set(idx, { short: formatShortSha256(full), full })
    parentB = full
  }

  const cachedFullA = hashBlockTokensSha256(null, `evictable_lru_block_a|bs=${blockSize}`)
  const cachedFullB = hashBlockTokensSha256(cachedFullA, `evictable_lru_block_b|bs=${blockSize}`)
  return {
    shared,
    reqA,
    reqB,
    cachedFree: [
      { short: formatShortSha256(cachedFullA), full: cachedFullA },
      { short: formatShortSha256(cachedFullB), full: cachedFullB },
    ] as const,
  }
}

/** Deterministic Fisher-Yates scatter over physical IDs `[1 .. N-1]`, keeping Null Block `#0` pinned at `0`. */
function scatterPoolSlots<T extends { blockId: number }>(
  slots: T[],
  seedStr: string,
): { scattered: T[]; remap: Map<number, number> } {
  if (slots.length <= 2) {
    return { scattered: slots, remap: new Map(slots.map(s => [s.blockId, s.blockId])) }
  }
  const digest = sha256Hex(seedStr)
  let rng = Number.parseInt(digest.slice(0, 8), 16) >>> 0
  const nextUint32 = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0
    return rng
  }
  const order = Array.from({ length: slots.length - 1 }, (_, i) => i + 1)
  for (let i = order.length - 1; i > 0; i--) {
    const j = nextUint32() % (i + 1)
    const tmp = order[i]
    order[i] = order[j]
    order[j] = tmp
  }
  const scattered: T[] = [slots[0]]
  const remap = new Map<number, number>([[0, 0]])
  for (let newId = 1; newId < slots.length; newId++) {
    const oldId = order[newId - 1]
    scattered.push({ ...slots[oldId], blockId: newId })
    remap.set(oldId, newId)
  }
  return { scattered, remap }
}

/** Pick up to 4 representative logical block indices (first 2 + last 2) when `total > 4`. */
function sampleLogicalIndices(total: number): { indices: number[]; omitted: number } {
  if (total <= 4) {
    return { indices: Array.from({ length: total }, (_, i) => i), omitted: 0 }
  }
  return {
    indices: [0, 1, total - 2, total - 1],
    omitted: total - 4,
  }
}

function buildHostSampleBlocks(
  sampleAIndices: number[],
  sampleBIndices: number[],
  sharedLogicalSet: Set<number>,
  hashBook: ReturnType<typeof buildChainedHashBook>,
): { hostBlocks: HostBlockSlot[]; hostIdByA: Map<number, number>; hostIdByB: Map<number, number> } {
  const hostBlocks: HostBlockSlot[] = [{ blockId: 0, state: 'null', refCount: 0, owners: ['保留空块'], blockHash: null }]
  const hostIdByA = new Map<number, number>()
  const hostIdByB = new Map<number, number>()
  for (const logicalIdx of sampleAIndices) {
    if (!sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({
      blockId: id,
      state: 'shared',
      refCount: 2,
      owners: ['请求 A', '请求 B'],
      blockHash: hashBook.shared.get(logicalIdx)!.short,
    })
    hostIdByA.set(logicalIdx, id)
    hostIdByB.set(logicalIdx, id)
  }
  for (const logicalIdx of sampleAIndices) {
    if (sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({
      blockId: id,
      state: 'active',
      refCount: 1,
      owners: ['请求 A'],
      blockHash: hashBook.reqA.get(logicalIdx)!.short,
    })
    hostIdByA.set(logicalIdx, id)
  }
  for (const logicalIdx of sampleBIndices) {
    if (sharedLogicalSet.has(logicalIdx)) continue
    const id = hostBlocks.length
    hostBlocks.push({
      blockId: id,
      state: 'active',
      refCount: 1,
      owners: ['请求 B'],
      blockHash: hashBook.reqB.get(logicalIdx)!.short,
    })
    hostIdByB.set(logicalIdx, id)
  }
  const targetHostLen = Math.ceil((hostBlocks.length + 4) / 5) * 5
  while (hostBlocks.length < targetHostLen) {
    hostBlocks.push({ blockId: hostBlocks.length, state: 'free', refCount: 0, owners: [], blockHash: null })
  }
  return { hostBlocks, hostIdByA, hostIdByB }
}

function populatePackedSeqColumn(args: {
  col: KvGroupColumn
  pagesPerSlab: number
  sampleAIndices: number[]
  sampleBIndices: number[]
  sharedLogicalSet: Set<number>
  hashBook: ReturnType<typeof buildChainedHashBook>
  hostIdByA: Map<number, number>
  hostIdByB: Map<number, number>
  ctx: ModeBuildContext
  physicalBlocks: PhysicalBlockSlot[]
  sampleBlocksByCol: Map<string, number>
}): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const {
    col,
    pagesPerSlab,
    sampleAIndices,
    sampleBIndices,
    sharedLogicalSet,
    hashBook,
    hostIdByA,
    hostIdByB,
    ctx,
    physicalBlocks,
    sampleBlocksByCol,
  } = args
  const packChunks = (
    indices: number[],
    state: 'shared' | 'active',
    owners: string[],
    digests: Map<number, BlockHashDigest>,
  ): Map<number, { pid: number; slotIndex: number }> => {
    const map = new Map<number, { pid: number; slotIndex: number }>()
    const refPerPage = state === 'shared' ? 2 : 1
    for (let i = 0; i < indices.length; i += pagesPerSlab) {
      const chunk = indices.slice(i, i + pagesPerSlab)
      const pid = physicalBlocks.length
      const packedPages: PackedSlabPageSlot[] = chunk.map((logicalIdx, slotIndex) => {
        const d = digests.get(logicalIdx)!
        return {
          slotIndex,
          logicalIndex: logicalIdx,
          refCount: refPerPage,
          shared: state === 'shared',
          blockHash: d.short,
          blockHashFull: d.full,
        }
      })
      physicalBlocks.push({
        blockId: pid,
        state,
        groupId: col.id,
        color: col.color,
        refCount: chunk.length * refPerPage,
        owners,
        blockHash: packedPages[0].blockHash,
        blockHashFull: packedPages[0].blockHashFull,
        packedPages,
      })
      sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
      for (let s = 0; s < chunk.length; s++) map.set(chunk[s], { pid, slotIndex: s })
    }
    return map
  }

  const sharedMap = packChunks(
    sampleAIndices.filter(idx => sharedLogicalSet.has(idx)),
    'shared',
    ['请求 A', '请求 B'],
    hashBook.shared,
  )
  const exclAMap = packChunks(
    sampleAIndices.filter(idx => !sharedLogicalSet.has(idx)),
    'active',
    ['请求 A'],
    hashBook.reqA,
  )
  const exclBMap = packChunks(
    sampleBIndices.filter(idx => !sharedLogicalSet.has(idx)),
    'active',
    ['请求 B'],
    hashBook.reqB,
  )

  const mapReq = (
    reqId: string,
    indices: number[],
    maxTok: number,
    exclMap: Map<number, { pid: number; slotIndex: number }>,
    digests: Map<number, BlockHashDigest>,
    hostIds: Map<number, number>,
  ): LogicalBlockEntry[] =>
    indices.map(logicalIdx => {
      const start = logicalIdx * ctx.blockSize
      const shared = sharedMap.get(logicalIdx)
      const target = shared ?? exclMap.get(logicalIdx)!
      const d = digests.get(logicalIdx)!
      return {
        reqId,
        groupId: col.id,
        logicalIndex: logicalIdx,
        tokenStart: start,
        tokenEnd: Math.min(maxTok, start + ctx.blockSize),
        physicalBlockId: target.pid,
        packedSlotIndex: target.slotIndex,
        sharedPrefix: shared !== undefined,
        blockHash: d.short,
        blockHashFull: d.full,
        hostBlockId: col.id === 'indexer' ? (hostIds.get(logicalIdx) ?? null) : null,
      }
    })

  return {
    aEntries: mapReq('A', sampleAIndices, ctx.contextLen, exclAMap, hashBook.reqA, hostIdByA),
    bEntries: mapReq('B', sampleBIndices, ctx.reqBTokens, exclBMap, hashBook.reqB, hostIdByB),
  }
}

function populateUnpackedSeqColumn(args: {
  col: KvGroupColumn
  sampleAIndices: number[]
  sampleBIndices: number[]
  sharedLogicalSet: Set<number>
  hashBook: ReturnType<typeof buildChainedHashBook>
  hostIdByA: Map<number, number>
  hostIdByB: Map<number, number>
  ctx: ModeBuildContext
  physicalBlocks: PhysicalBlockSlot[]
  sampleBlocksByCol: Map<string, number>
}): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const {
    col,
    sampleAIndices,
    sampleBIndices,
    sharedLogicalSet,
    hashBook,
    hostIdByA,
    hostIdByB,
    ctx,
    physicalBlocks,
    sampleBlocksByCol,
  } = args
  const sharedPidByLogical = new Map<number, number>()
  for (const logicalIdx of sampleAIndices) {
    if (!sharedLogicalSet.has(logicalIdx)) continue
    const pid = physicalBlocks.length
    const d = hashBook.shared.get(logicalIdx)!
    physicalBlocks.push({
      blockId: pid,
      state: 'shared',
      groupId: col.id,
      color: col.color,
      refCount: 2,
      owners: ['请求 A', '请求 B'],
      blockHash: d.short,
      blockHashFull: d.full,
    })
    sharedPidByLogical.set(logicalIdx, pid)
    sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
  }

  const mapReq = (
    reqId: string,
    ownerLabel: string,
    indices: number[],
    maxTok: number,
    digests: Map<number, BlockHashDigest>,
    hostIds: Map<number, number>,
  ): LogicalBlockEntry[] =>
    indices.map(logicalIdx => {
      const start = logicalIdx * ctx.logicalBlockSize
      const sharedPid = sharedPidByLogical.get(logicalIdx)
      const d = digests.get(logicalIdx)!
      const pid =
        sharedPid !== undefined
          ? sharedPid
          : (() => {
              const nextPid = physicalBlocks.length
              physicalBlocks.push({
                blockId: nextPid,
                state: 'active',
                groupId: col.id,
                color: col.color,
                refCount: 1,
                owners: [ownerLabel],
                blockHash: d.short,
                blockHashFull: d.full,
              })
              sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
              return nextPid
            })()
      return {
        reqId,
        groupId: col.id,
        logicalIndex: logicalIdx,
        tokenStart: start,
        tokenEnd: Math.min(maxTok, start + ctx.logicalBlockSize),
        physicalBlockId: pid,
        packedSlotIndex: null,
        sharedPrefix: sharedPid !== undefined,
        blockHash: d.short,
        blockHashFull: d.full,
        hostBlockId: col.id === 'indexer' ? (hostIds.get(logicalIdx) ?? null) : null,
      }
    })

  return {
    aEntries: mapReq('A', '请求 A', sampleAIndices, ctx.contextLen, hashBook.reqA, hostIdByA),
    bEntries: mapReq('B', '请求 B', sampleBIndices, ctx.reqBTokens, hashBook.reqB, hostIdByB),
  }
}

function populateFixedGroupColumn(
  col: KvGroupColumn,
  perReq: number,
  ctx: ModeBuildContext,
  physicalBlocks: PhysicalBlockSlot[],
  sampleBlocksByCol: Map<string, number>,
): { aEntries: LogicalBlockEntry[]; bEntries: LogicalBlockEntry[] } {
  const alloc = (reqId: string, owner: string, tokenEnd: number): LogicalBlockEntry[] =>
    Array.from({ length: perReq }, (_, i) => {
      const pid = physicalBlocks.length
      physicalBlocks.push({
        blockId: pid,
        state: 'active',
        groupId: col.id,
        color: col.color,
        refCount: 1,
        owners: [owner],
        blockHash: null,
        blockHashFull: null,
      })
      sampleBlocksByCol.set(col.id, (sampleBlocksByCol.get(col.id) ?? 0) + 1)
      return {
        reqId,
        groupId: col.id,
        logicalIndex: i,
        tokenStart: 0,
        tokenEnd,
        physicalBlockId: pid,
        packedSlotIndex: null,
        sharedPrefix: false,
        blockHash: null,
        blockHashFull: null,
        hostBlockId: null,
      }
    })
  return { aEntries: alloc('A', '请求 A', ctx.contextLen), bEntries: alloc('B', '请求 B', ctx.reqBTokens) }
}

function remapTablesAndFreeQueue(args: {
  reqATables: Record<string, LogicalBlockEntry[]>
  reqBTables: Record<string, LogicalBlockEntry[]>
  physRemap: Map<number, number>
  hostRemap: Map<number, number>
  rawCleanFreeIds: number[]
  rawCachedFreeIds: number[]
}): number[] {
  const { reqATables, reqBTables, physRemap, hostRemap, rawCleanFreeIds, rawCachedFreeIds } = args
  for (const tables of [reqATables, reqBTables]) {
    for (const entries of Object.values(tables)) {
      for (const entry of entries) {
        entry.physicalBlockId = physRemap.get(entry.physicalBlockId) ?? entry.physicalBlockId
        if (entry.hostBlockId !== null) entry.hostBlockId = hostRemap.get(entry.hostBlockId) ?? entry.hostBlockId
      }
    }
  }
  return [...rawCleanFreeIds.map(id => physRemap.get(id)!), ...rawCachedFreeIds.map(id => physRemap.get(id)!)]
}

export function buildSamplePoolAndRequests(
  ctx: ModeBuildContext,
  plan: ModePlanResult,
): {
  requests: ManagedRequest[]
  scatteredPhys: PhysicalBlockSlot[]
  scatteredHost: HostBlockSlot[]
  freeQueueIds: number[]
} {
  const sampleA = sampleLogicalIndices(ctx.totalLogicalBlocksA)
  const sampleB = sampleLogicalIndices(ctx.totalLogicalBlocksB)
  const sharedCount = Math.min(2, Math.min(sampleA.indices.length, sampleB.indices.length) - 1)
  const sharedLogicalSet = new Set(sampleA.indices.slice(0, Math.max(1, sharedCount)))
  const hashBook = buildChainedHashBook(sampleA.indices, sampleB.indices, sharedLogicalSet, ctx.logicalBlockSize)

  const physicalBlocks: PhysicalBlockSlot[] = [
    {
      blockId: 0,
      state: 'null',
      groupId: null,
      color: '#94a3b8',
      refCount: 0,
      owners: ['保留空块'],
      blockHash: null,
      blockHashFull: null,
    },
  ]
  const hostBuilt =
    plan.hostColumn !== null
      ? buildHostSampleBlocks(sampleA.indices, sampleB.indices, sharedLogicalSet, hashBook)
      : { hostBlocks: [] as HostBlockSlot[], hostIdByA: new Map<number, number>(), hostIdByB: new Map<number, number>() }

  const reqATables: Record<string, LogicalBlockEntry[]> = {}
  const reqBTables: Record<string, LogicalBlockEntry[]> = {}
  const sampleBlocksByCol = new Map<string, number>()
  const diagramColumns = plan.deviceColumns.filter(col => !col.isTailGroup)

  for (const col of diagramColumns) {
    const isSeq =
      col.id.startsWith('full-attn') || col.id === 'mla-indexer' || col.id === 'mla-kpool' || col.id === 'indexer'
    const pagesPerSlab = col.id === 'indexer' ? plan.packedIndexerPagesPerSlab : 1
    const seqArgs = {
      col,
      sampleAIndices: sampleA.indices,
      sampleBIndices: sampleB.indices,
      sharedLogicalSet,
      hashBook,
      hostIdByA: hostBuilt.hostIdByA,
      hostIdByB: hostBuilt.hostIdByB,
      ctx,
      physicalBlocks,
      sampleBlocksByCol,
    }
    const built = isSeq
      ? pagesPerSlab > 1
        ? populatePackedSeqColumn({ ...seqArgs, pagesPerSlab })
        : populateUnpackedSeqColumn(seqArgs)
      : populateFixedGroupColumn(
          col,
          col.id.startsWith('kda-state') || col.id === 'kpool-tail' ? 1 : 2,
          ctx,
          physicalBlocks,
          sampleBlocksByCol,
        )
    reqATables[col.id] = built.aEntries
    reqBTables[col.id] = built.bEntries
  }

  const firstCol = diagramColumns[0]
  const rawCachedFreeIds = hashBook.cachedFree.map(d => {
    const cid = physicalBlocks.length
    physicalBlocks.push({
      blockId: cid,
      state: 'cached_free',
      groupId: firstCol.id,
      color: firstCol.color,
      refCount: 0,
      owners: [],
      blockHash: d.short,
      blockHashFull: d.full,
    })
    sampleBlocksByCol.set(firstCol.id, (sampleBlocksByCol.get(firstCol.id) ?? 0) + 1)
    return cid
  })
  const rawCleanFreeIds: number[] = []
  const targetPhysLen = Math.ceil((physicalBlocks.length + 6) / 4) * 4
  while (physicalBlocks.length < targetPhysLen) {
    const fid = physicalBlocks.length
    physicalBlocks.push({
      blockId: fid,
      state: 'free',
      groupId: null,
      color: '#cbd5e1',
      refCount: 0,
      owners: [],
      blockHash: null,
      blockHashFull: null,
    })
    rawCleanFreeIds.push(fid)
  }

  const { scattered: scatteredPhys, remap: physRemap } = scatterPoolSlots(
    physicalBlocks,
    `hbm-scatter:${ctx.mode}:${ctx.hisparseProfile}:${ctx.indexerPackMode}`,
  )
  const { scattered: scatteredHost, remap: hostRemap } =
    hostBuilt.hostBlocks.length > 0
      ? scatterPoolSlots(hostBuilt.hostBlocks, `host-scatter:${ctx.mode}`)
      : { scattered: hostBuilt.hostBlocks, remap: new Map<number, number>() }

  const freeQueueIds = remapTablesAndFreeQueue({
    reqATables,
    reqBTables,
    physRemap,
    hostRemap,
    rawCleanFreeIds,
    rawCachedFreeIds,
  })
  for (const col of plan.deviceColumns) col.samplePoolBlocks = sampleBlocksByCol.get(col.id) ?? 0

  const requests: ManagedRequest[] = [
    {
      id: 'A',
      label: '请求 A',
      tokens: ctx.contextLen,
      tokensTooltip: `取自全局输入 num_tokens = ${ctx.contextLen}\nblocks_per_request = ⌈${ctx.contextLen} / ${ctx.logicalBlockSize}⌉ = ${ctx.totalLogicalBlocksA}`,
      totalLogicalBlocks: ctx.totalLogicalBlocksA,
      omittedMiddleBlocks: sampleA.omitted,
      tables: reqATables,
    },
    {
      id: 'B',
      label: '请求 B',
      tokens: ctx.reqBTokens,
      tokensTooltip: `示例短请求（取约 0.75 × num_tokens 且末块留半块以演示非满尾块）：\nnum_tokens_B = ${ctx.totalLogicalBlocksB} × ${ctx.logicalBlockSize} − ⌊${ctx.logicalBlockSize} / 2⌋ = ${ctx.reqBTokens}\nblocks_per_request = ⌈${ctx.reqBTokens} / ${ctx.logicalBlockSize}⌉ = ${ctx.totalLogicalBlocksB}`,
      totalLogicalBlocks: ctx.totalLogicalBlocksB,
      omittedMiddleBlocks: sampleB.omitted,
      tables: reqBTables,
    },
  ]
  return { requests, scatteredPhys, scatteredHost, freeQueueIds }
}

function pushIfNonEmpty(out: KvLayoutSection[], section: KvLayoutSection, includeWhenHost = false): void {
  if (section.columns.length > 0 || (includeWhenHost && section.hostColumn)) {
    out.push(section)
  }
}

export function buildLayoutSections(ctx: ModeBuildContext, plan: ModePlanResult): KvLayoutSection[] {
  const { mode, attnLayers, indexerLayers, kdaLayers, gqaKvHeads, headDim, blockSize, mainKvFormat } = ctx
  const { deviceColumns, hostColumn, hostFormula } = plan
  const ratioLabel = formatMixRatio(kdaLayers, attnLayers)

  if (mode === 'paged') {
    return [
      {
        id: 'gqa',
        title: `Qwen3-8B 全注意力（GQA，${attnLayers} 层，${gqaKvHeads} KV 头 × ${headDim} 维）`,
        accentColor: '#2d62c6',
        columns: deviceColumns,
      },
    ]
  }
  if (mode === 'glm53') {
    return [
      {
        id: 'mla',
        title: `MLA + IndexShare 共享组（${attnLayers} 层 MLA + ${indexerLayers} 层 Indexer）`,
        accentColor: '#2d62c6',
        columns: deviceColumns,
      },
    ]
  }

  const out: KvLayoutSection[] = []
  const hisparseCols = deviceColumns.filter(c => c.id.startsWith('resident') || c.id.startsWith('hot'))
  const kdaCols = deviceColumns.filter(c => c.id.startsWith('kda-state'))

  if (mode === 'glm53_c8_hisparse') {
    const mainDesc =
      mainKvFormat === 'tq4'
        ? '4-bit TQ4 含 RoPE，386 B/token'
        : mainKvFormat === 'bf16'
          ? '16-bit BF16，1152 B/token'
          : '8-bit C8 含 RoPE，656 B/token'
    pushIfNonEmpty(
      out,
      {
        id: 'hisparse',
        title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 ${mainDesc}）`,
        accentColor: '#008368',
        columns: hisparseCols,
        hostColumn,
        hostFormula,
      },
      true,
    )
    pushIfNonEmpty(out, {
      id: 'mla_indexer',
      title: `Sparse MLA 索引缓存（IndexShare SFA Indexer，${Math.max(1, indexerLayers)} 层逐 Token，常驻 NPU）`,
      accentColor: '#6d3fb3',
      columns: deviceColumns.filter(c => c.id === 'indexer'),
    })
    return out
  }
  if (mode === 'glm53_flash') {
    pushIfNonEmpty(out, {
      id: 'mla',
      title: `Sparse MLA（NoPE + KPool Indexer，${attnLayers} 层）`,
      accentColor: '#2d62c6',
      columns: deviceColumns.filter(c => c.id === 'mla-kpool' || c.id === 'kpool-tail'),
    })
    pushIfNonEmpty(out, {
      id: 'kda',
      title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，O(1) 定长）`,
      accentColor: '#b26219',
      columns: kdaCols,
    })
    return out
  }
  if (mode === 'kimi_k31') {
    pushIfNonEmpty(out, {
      id: 'mla',
      title: `Paired SFA 共享组（${attnLayers} 层 DSA MLA + ${indexerLayers} 层 Indexer，全驻留 HBM）`,
      accentColor: '#2d62c6',
      columns: deviceColumns.filter(c => c.id === 'mla-indexer'),
    })
    pushIfNonEmpty(out, {
      id: 'kda',
      title: `KDA 线性注意力状态（${kdaLayers} 层，与 DSA 呈 ${ratioLabel} 混合，按 ${attnLayers} 槽均分复用 MLA 槽位）`,
      accentColor: '#b26219',
      columns: kdaCols,
    })
    return out
  }
  if (mode === 'hisparse') {
    pushIfNonEmpty(
      out,
      {
        id: 'hisparse',
        title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 NoPE C8）`,
        accentColor: '#008368',
        columns: hisparseCols,
        hostColumn,
        hostFormula,
      },
      true,
    )
    pushIfNonEmpty(out, {
      id: 'mla_indexer',
      title: `Sparse MLA 索引与尾缓存（KPool Indexer，${attnLayers} 层，常驻 NPU）`,
      accentColor: '#6d3fb3',
      columns: deviceColumns.filter(c => c.id === 'indexer' || c.id === 'kpool-tail'),
    })
    pushIfNonEmpty(out, {
      id: 'kda',
      title: `KDA 线性注意力状态（${kdaLayers} 层，与 MLA 呈 ${ratioLabel} 混合，常驻 NPU 动态装箱）`,
      accentColor: '#b26219',
      columns: kdaCols,
    })
    return out
  }

  const idxTag = ctx.indexerFormat && INDEXER_FORMAT_SPECS[ctx.indexerFormat].isC8Quant ? 'C8' : 'BF16'
  pushIfNonEmpty(out, {
    id: 'mla_indexer',
    title: `${idxTag} Indexer 打包优化对比（PR #28665，${Math.max(1, indexerLayers)} 层原生 ${blockSize}-token 页，常驻 NPU）`,
    accentColor: '#6d3fb3',
    columns: deviceColumns.filter(c => c.id === 'indexer'),
  })
  pushIfNonEmpty(
    out,
    {
      id: 'hisparse',
      title: `HiSparse 稀疏卸载与热缓存（Sparse MLA 主 KV，${attnLayers} 层 8-bit C8 含 RoPE，656 B/token）`,
      accentColor: '#008368',
      columns: hisparseCols,
      hostColumn,
      hostFormula,
    },
    true,
  )
  pushIfNonEmpty(out, {
    id: 'kda',
    title: `KDA 线性注意力状态（${kdaLayers} 层，与 DSA 呈 ${ratioLabel} 混合，常驻 NPU，对齐 Automatic Prefix Caching 检查点）`,
    accentColor: '#b26219',
    columns: kdaCols,
  })
  return out
}
