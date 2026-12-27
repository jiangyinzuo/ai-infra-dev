/**
 * Pure HiSparse P/D Layerwise Push & Decode Top-K sparse retrieval model matching
 * vllm-ascend's `hisparse_pd.py` (`_PushDcpStripe`, `_MemFabricPushWorker`, `_HiSparseDestinationCaches`)
 * and `push_worker.py` (`_compute_transfer_partition`, `map_push_blocks`).
 * Zero DOM dependencies so it can be unit-tested directly in Node.
 */
import { cacheOwners, cachePosition, rankId, rankLayout, type Stage } from '../core/layout.ts'
import { sequence } from '../format.ts'

export type HiSparseTarget = 'host' | 'indexer'

export interface HiSparsePageWrite {
  /** Global kernel page index (`floor(token / B)`). */
  page: number
  /** Local inclusive start row inside this page `[0, B)`. */
  startRow: number
  /** Local exclusive stop row inside this page `(0, B]`. */
  stopRow: number
  /** Global inclusive start token written on this page. */
  tokenStart: number
  /** Global exclusive end token written on this page. */
  tokenEnd: number
  /** True when the global start_token clipped the head of this page. */
  clippedFirst: boolean
  /** True when the global end_token clipped the tail of this page. */
  clippedLast: boolean
}

export interface PushDcpStripeBounds {
  dcpSize: number
  dcpRank: number
  interleave: number
  kernelBlockSize: number
  startToken: number
  endToken: number
  ownsFirst: boolean
  ownsLast: boolean
  firstPageStartRow: number
  lastPageStopRow: number
  ownedPages: number[]
  pageWrites: HiSparsePageWrite[]
}

export interface HiSparseTopKSelection {
  blockSize: number
  totalHistory: number
  numPages: number
  selectedPages: number[]
  skippedPages: number[]
  selectedPositions: number[]
}

export interface HiSparsePushSummary {
  /** Number of redundant P DCP groups (`P.tp * P.pcp / P.dcp`). */
  replicas: number
  /** Prefill rank IDs in `dcp_group 0` that push Main KV into D0's Shared Host Source. */
  hostPushRanks: number[]
  /** For each Decode rank `dId`, the Prefill rank IDs pushing its NPU Indexer KV. */
  indexerPushRanksByD: number[][]
  /** Shared Host Source owner rank on Decode (always D0 when `hisparse_shared_host_pool=True`). */
  hostOwnerRank: number
  /** Block size (= Prefill interleave size) used for page boundaries. */
  blockSize: number
}

/**
 * Exact TypeScript mirror of `_PushDcpStripe.page_row_bounds` in `hisparse_pd.py`.
 *
 * Only clips the first/last mapped page when this `dcp_rank` owns the global
 * boundary stripe:
 *   owns_first = (dcp_size == 1) || ((start_token // interleave) % dcp_size == dcp_rank)
 *   owns_last  = (dcp_size == 1) || (((end_token - 1) // interleave) % dcp_size == dcp_rank)
 */
export function pushDcpStripeBounds(
  dcpSize: number,
  dcpRank: number,
  interleave: number,
  kernelBlockSize: number,
  startToken: number,
  endToken: number,
): PushDcpStripeBounds {
  const safeBlock = Math.max(1, kernelBlockSize)
  const safeInterleave = Math.max(1, interleave)
  const validRange = endToken > startToken

  const ownsFirst = !validRange || dcpSize === 1 || Math.floor(startToken / safeInterleave) % dcpSize === dcpRank
  const ownsLast = !validRange || dcpSize === 1 || Math.floor((endToken - 1) / safeInterleave) % dcpSize === dcpRank

  const firstPageStartRow = !validRange ? 0 : ownsFirst ? startToken % safeBlock : 0
  const lastPageStopRow = !validRange ? safeBlock : ownsLast ? ((endToken - 1) % safeBlock) + 1 : safeBlock

  const ownedPages: number[] = []
  const pageWrites: HiSparsePageWrite[] = []
  if (validRange) {
    const firstGlobalPage = Math.floor(startToken / safeBlock)
    const lastGlobalPageExcl = Math.ceil(endToken / safeBlock)
    const pagesPerStripe = Math.max(1, Math.floor(safeInterleave / safeBlock))
    for (let page = firstGlobalPage; page < lastGlobalPageExcl; page++) {
      const ownerRank = dcpSize === 1 ? 0 : Math.floor(page / pagesPerStripe) % dcpSize
      if (dcpSize === 1 || ownerRank === dcpRank) {
        ownedPages.push(page)
      }
    }
    const count = ownedPages.length
    for (let idx = 0; idx < count; idx++) {
      const page = ownedPages[idx]
      const startRow = idx === 0 ? firstPageStartRow : 0
      const stopRow = idx === count - 1 ? lastPageStopRow : safeBlock
      pageWrites.push({
        page,
        startRow,
        stopRow,
        tokenStart: page * safeBlock + startRow,
        tokenEnd: page * safeBlock + stopRow,
        clippedFirst: idx === 0 && startRow > 0,
        clippedLast: idx === count - 1 && stopRow < safeBlock,
      })
    }
  }

  return {
    dcpSize,
    dcpRank,
    interleave: safeInterleave,
    kernelBlockSize: safeBlock,
    startToken,
    endToken,
    ownsFirst,
    ownsLast,
    firstPageStartRow,
    lastPageStopRow,
    ownedPages,
    pageWrites,
  }
}

/** Enumerate `_PushDcpStripe.page_row_bounds` for every `dcp_rank in [0, p.dcp)`. */
export function allDcpStripeBounds(p: Stage, startToken: number, endToken: number): PushDcpStripeBounds[] {
  const blockSize = Math.max(1, p.interleave)
  return sequence(p.dcp, dcpRank =>
    pushDcpStripeBounds(p.dcp, dcpRank, p.interleave, blockSize, startToken, endToken),
  )
}

/**
 * Resolve the exact Prefill sender rank pushing `pos` into either:
 * - `target === 'host'`: Decode's shared Host Source pool (owned by D0 -> `d_tp_rank = 0`, `ownerGroup = 0`)
 * - `target === 'indexer'`: Decode rank `receiverRankId`'s NPU Indexer (`ownerGroup = d_tp_rank % replicas`)
 *
 * Matches `MooncakePushConnectorWorker._compute_transfer_partition` + `hisparse_pd.py`.
 */
export function hisparsePushSourceAt(
  p: Stage,
  d: Stage,
  receiverRankId: number,
  pos: number,
  target: HiSparseTarget,
): number {
  const replicas = (p.tp * p.pcp) / p.dcp
  const dstRank = target === 'host' ? rankLayout(d, 0) : rankLayout(d, receiverRankId)
  const ownerGroup = (dstRank.t * d.pcp + dstRank.p) % replicas
  if (p.dcp === 1) {
    return rankId(ownerGroup % p.pcp, Math.floor(ownerGroup / p.pcp), p.tp)
  }
  return cacheOwners(p, pos, 0).at(ownerGroup)
}

/** Return all Prefill rank IDs belonging to DCP replica group `ownerGroup`. */
export function prefillRanksInReplicaGroup(p: Stage, ownerGroup: number): number[] {
  const n = p.tp * p.pcp
  const result: number[] = []
  for (let id = 0; id < n; id++) {
    const r = rankLayout(p, id)
    if (p.dcp === 1) {
      const linearGroup = r.t * p.pcp + r.p
      if (linearGroup === ownerGroup) result.push(id)
    } else if (r.group === ownerGroup) {
      result.push(id)
    }
  }
  return result
}

/** Summarize HiSparse Push topology for headers, badges, and detail cards. */
export function hisparseSummary(p: Stage, d: Stage): HiSparsePushSummary {
  const replicas = (p.tp * p.pcp) / p.dcp
  const hostPushRanks = prefillRanksInReplicaGroup(p, 0)
  const indexerPushRanksByD = sequence(d.tp * d.pcp, dId => {
    const dst = rankLayout(d, dId)
    const ownerGroup = (dst.t * d.pcp + dst.p) % replicas
    return prefillRanksInReplicaGroup(p, ownerGroup)
  })
  return {
    replicas,
    hostPushRanks,
    indexerPushRanksByD,
    hostOwnerRank: 0,
    blockSize: Math.max(1, p.interleave),
  }
}

/**
 * Deterministic page-level Top-K sparse selection representing Decode HiSparse retrieval:
 * NPU Indexer scores all historical pages `[0, numPages)` and selects:
 * - Always Page 0 (attention sink)
 * - Always the latest page `numPages - 1` (local window)
 * - Plus a deterministic layer-varying high-score middle page when `numPages >= 5`
 *
 * Non-selected pages remain resident in CPU Host Source and are NOT loaded into NPU HBM.
 */
export function hisparseTopKPages(
  totalHistory: number,
  blockSize: number,
  layerIdx = 0,
): HiSparseTopKSelection {
  const safeBlock = Math.max(1, blockSize)
  const safeHistory = Math.max(0, totalHistory)
  const numPages = safeHistory > 0 ? Math.ceil(safeHistory / safeBlock) : 0
  const selectedSet = new Set<number>()

  if (numPages >= 1) selectedSet.add(0)
  if (numPages >= 2) selectedSet.add(numPages - 1)
  if (numPages >= 5) {
    // Pick 1 middle page deterministically per layer so ~50% of pages stay sparse-skipped
    const middleCount = numPages - 2
    const midPage = 1 + ((layerIdx + 1) % middleCount)
    selectedSet.add(midPage)
  }

  const selectedPages = [...selectedSet].sort((a, b) => a - b)
  const skippedPages: number[] = []
  for (let page = 0; page < numPages; page++) {
    if (!selectedSet.has(page)) skippedPages.push(page)
  }
  const selectedPositions: number[] = []
  for (const page of selectedPages) {
    const lo = page * safeBlock
    const hi = Math.min(safeHistory, (page + 1) * safeBlock)
    for (let pos = lo; pos < hi; pos++) {
      selectedPositions.push(pos)
    }
  }

  return {
    blockSize: safeBlock,
    totalHistory: safeHistory,
    numPages,
    selectedPages,
    skippedPages,
    selectedPositions,
  }
}

/** Format a compact page range summary like `B0 (0–3), B3 (12–15)`. */
export function formatSelectedPages(sel: HiSparseTopKSelection): string {
  return sel.selectedPages
    .map(page => {
      const lo = page * sel.blockSize
      const hi = Math.min(sel.totalHistory, (page + 1) * sel.blockSize) - 1
      return lo === hi ? `B${page} (${lo})` : `B${page} (${lo}–${hi})`
    })
    .join('、')
}

/** Check whether a Prefill rank owns `pos` in its DCP shard. */
export function prefillRankOwnsPos(p: Stage, rankIdVal: number, pos: number): boolean {
  const r = rankLayout(p, rankIdVal)
  return cachePosition(pos, p.dcp, p.interleave).shard === r.shard
}

export type MainKvLayout = 'token-fused' | 'component-major'
export type IndexerLayout = 'key-only' | 'packed-key-scale' | 'split-key-scale'
export type HiSparseTransferProtocol = 'push' | 'pull'

export type TransferGranularity =
  | 'whole-page'
  | 'page-row-slice'
  | 'per-token-row'
  | 'component-block'

export interface RdmaPagePlan {
  page: number
  dcpRank: number
  senderRank: number
  startRow: number
  stopRow: number
  blockSize: number
  clippedFirst: boolean
  clippedLast: boolean
  granularity: TransferGranularity
  /** Exact RDMA WRITE/READ descriptor count for this page (before cross-page coalescing). */
  opCount: number
  /** Compact component breakdown label, e.g. '整页 (NoPE+RoPE)' or '2×3=6 条逐 token 写 (NoPE, RoPE)'. */
  opLabel: string
  needsHostReorder: boolean
}

export interface HiSparseTransferPlan {
  protocol: HiSparseTransferProtocol
  mainLayout: MainKvLayout
  indexerLayout: IndexerLayout
  startToken: number
  endToken: number
  blockSize: number
  /** Headline verdict answering "按块还是逐 token？" for Main KV -> Host Source. */
  mainVerdict: string
  mainGranularityTag: 'block' | 'mixed' | 'token'
  /** Headline verdict answering "按块还是逐 token？" for Indexer KV -> D NPU. */
  indexerVerdict: string
  indexerGranularityTag: 'block' | 'mixed'
  /** Per-page Main KV transfer plan into Decode Shared Host Source (D0 MR). */
  hostPages: RdmaPagePlan[]
  /** Total RDMA ops for Main KV -> Host Source (1 layer, 1 request). */
  hostTotalOps: number
  /** Per-page Indexer KV transfer plan for D0 (each D rank has the same op count, potentially from a different P replica group in Push). */
  indexerPagesD0: RdmaPagePlan[]
  /** Per-D-rank sender mapping for Indexer KV (`owner = d.t % replicas` in Push; `owner = 0` in Pull). */
  indexerSendersByD: Array<{ dRank: number; ownerGroup: number; pRanks: number[] }>
  /** Total RDMA ops for Indexer KV across ALL D ranks (1 layer, 1 request). */
  indexerTotalOpsAllD: number
  /** True when Pull + Component-Major triggers `_reorder_host_pages` on Decode CPU after whole-component READ. */
  needsHostReorder: boolean
}

/**
 * Compute the exact cross-node RDMA transfer granularity plan (Push vs Pull,
 * Token-Fused vs Component-Major MLA, and 3 Indexer layouts) matching `hisparse_pd.py`.
 */
export function buildHiSparseTransferPlan(
  p: Stage,
  d: Stage,
  opts: {
    protocol: HiSparseTransferProtocol
    mainLayout: MainKvLayout
    indexerLayout: IndexerLayout
    startToken: number
    endToken: number
  },
): HiSparseTransferPlan {
  const { protocol, mainLayout, indexerLayout, startToken, endToken } = opts
  const blockSize = Math.max(1, p.interleave)
  const replicas = (p.tp * p.pcp) / p.dcp
  const validRange = endToken > startToken
  const firstGlobalPage = validRange ? Math.floor(startToken / blockSize) : 0
  const lastGlobalPageExcl = validRange ? Math.ceil(endToken / blockSize) : 0

  const senderFor = (dRankId: number, pos: number, target: HiSparseTarget) => {
    if (protocol === 'pull') {
      // Pull uses candidate group 0 for a single request.
      return hisparsePushSourceAt(p, d, 0, pos, 'host')
    }
    return hisparsePushSourceAt(p, d, dRankId, pos, target)
  }

  const stripeByRank = allDcpStripeBounds(p, startToken, endToken)
  const hostPages: RdmaPagePlan[] = []
  const indexerPagesD0: RdmaPagePlan[] = []

  for (let page = firstGlobalPage; page < lastGlobalPageExcl; page++) {
    const repToken = page * blockSize
    const dcpRank = p.dcp === 1 ? 0 : cachePosition(repToken, p.dcp, p.interleave).shard
    const hostSender = senderFor(0, repToken, 'host')
    const idxSender = senderFor(0, repToken, 'indexer')

    let startRow = 0
    let stopRow = blockSize
    let clippedFirst = false
    let clippedLast = false

    if (protocol === 'push') {
      const write = stripeByRank[dcpRank]?.pageWrites.find(w => w.page === page)
      if (write) {
        startRow = write.startRow
        stopRow = write.stopRow
        clippedFirst = write.clippedFirst
        clippedLast = write.clippedLast
      }
    }
    const validRows = Math.max(0, stopRow - startRow)
    const isFull = startRow === 0 && stopRow === blockSize

    // --- Main KV -> Decode Shared Host Source ---
    if (protocol === 'push') {
      if (mainLayout === 'token-fused') {
        hostPages.push({
          page,
          dcpRank,
          senderRank: hostSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: 1,
          opLabel: isFull
            ? `1 条整页 WRITE（${blockSize} 行，连续页可合并）`
            : `1 条行切片 WRITE（[${startRow}, ${stopRow}) 共 ${validRows} 行）`,
          needsHostReorder: false,
        })
      } else {
        // Component-major MLA in Push: write NoPE & RoPE row-by-row into token-fused Host Source!
        const ops = 2 * validRows
        hostPages.push({
          page,
          dcpRank,
          senderRank: hostSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: 'per-token-row',
          opCount: ops,
          opLabel: `${ops} 条逐 token WRITE（${validRows} 行 × NoPE/RoPE）`,
          needsHostReorder: false,
        })
      }
    } else {
      // Pull: always whole pages (NO row clipping); component-major reads whole NoPE & RoPE blocks then reorders on CPU!
      if (mainLayout === 'token-fused') {
        hostPages.push({
          page,
          dcpRank,
          senderRank: hostSender,
          startRow: 0,
          stopRow: blockSize,
          blockSize,
          clippedFirst: false,
          clippedLast: false,
          granularity: 'whole-page',
          opCount: 1,
          opLabel: `1 条整页 READ（${blockSize} 行，连续页可合并）`,
          needsHostReorder: false,
        })
      } else {
        hostPages.push({
          page,
          dcpRank,
          senderRank: hostSender,
          startRow: 0,
          stopRow: blockSize,
          blockSize,
          clippedFirst: false,
          clippedLast: false,
          granularity: 'component-block',
          opCount: 2,
          opLabel: `2 条整组件块 READ（整页 NoPE + 整页 RoPE）→ CPU 重排`,
          needsHostReorder: true,
        })
      }
    }

    // --- Indexer KV -> Decode NPU Indexer ---
    if (protocol === 'push') {
      if (indexerLayout === 'key-only') {
        indexerPagesD0.push({
          page,
          dcpRank,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: 1,
          opLabel: isFull ? `1 条整页 Key WRITE` : `1 条 Key 行切片 [${startRow}, ${stopRow})`,
          needsHostReorder: false,
        })
      } else if (indexerLayout === 'packed-key-scale') {
        indexerPagesD0.push({
          page,
          dcpRank,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: isFull ? 1 : 2,
          opLabel: isFull
            ? `1 条整页 WRITE（Key+Scale 整块）`
            : `2 条行切片 WRITE（Key [${startRow},${stopRow}) + Scale [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      } else {
        indexerPagesD0.push({
          page,
          dcpRank,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'component-block' : 'page-row-slice',
          opCount: 2,
          opLabel: isFull
            ? `2 条整组件块 WRITE（整页 Key + 整页 Scale）`
            : `2 条行切片 WRITE（Key [${startRow},${stopRow}) + Scale [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      }
    } else {
      const splitOps = indexerLayout === 'split-key-scale' ? 2 : 1
      indexerPagesD0.push({
        page,
        dcpRank,
        senderRank: idxSender,
        startRow: 0,
        stopRow: blockSize,
        blockSize,
        clippedFirst: false,
        clippedLast: false,
        granularity: splitOps === 1 ? 'whole-page' : 'component-block',
        opCount: splitOps,
        opLabel:
          splitOps === 1
            ? `1 条整页 READ（${indexerLayout === 'packed-key-scale' ? 'Key+Scale' : 'Key'} 整块）`
            : `2 条整组件块 READ（整页 Key + 整页 Scale）`,
        needsHostReorder: false,
      })
    }
  }

  const hasClipped = hostPages.some(pg => pg.clippedFirst || pg.clippedLast)
  const hostTotalOps = hostPages.reduce((sum, pg) => sum + pg.opCount, 0)
  const dCount = d.tp * d.pcp
  const indexerTotalOpsAllD = indexerPagesD0.reduce((sum, pg) => sum + pg.opCount, 0) * dCount
  const needsHostReorder = protocol === 'pull' && mainLayout === 'component-major'

  const indexerSendersByD = sequence(dCount, dRank => {
    const dst = rankLayout(d, dRank)
    const ownerGroup = protocol === 'pull' ? 0 : (dst.t * d.pcp + dst.p) % replicas
    return {
      dRank,
      ownerGroup,
      pRanks: prefillRanksInReplicaGroup(p, ownerGroup),
    }
  })

  let mainVerdict: string
  let mainGranularityTag: 'block' | 'mixed' | 'token'
  if (protocol === 'push') {
    if (mainLayout === 'token-fused') {
      mainGranularityTag = hasClipped ? 'mixed' : 'block'
      mainVerdict = hasClipped
        ? '按整页块 WRITE（连续满页合并）+ 边界页按有效 token 行切片 WRITE'
        : '按整页块 WRITE（相邻连续页通过 _contiguous_page_ranges 合并成单次大 WRITE）'
    } else {
      mainGranularityTag = 'token'
      mainVerdict = '逐 token 逐行 WRITE！（Host Source 要求 NoPE/RoPE 交错，每个有效 token 发 2 条 WRITE）'
    }
  } else {
    mainGranularityTag = 'block'
    mainVerdict =
      mainLayout === 'token-fused'
        ? '按整页块 READ（无边界页裁剪，相邻连续页合并）'
        : '按整组件块 READ（整页 NoPE + 整页 RoPE，非逐 token！）→ Decode CPU 本地 _reorder_host_pages 重排'
  }

  let indexerVerdict: string
  let indexerGranularityTag: 'block' | 'mixed'
  if (protocol === 'push') {
    indexerGranularityTag = hasClipped ? 'mixed' : 'block'
    indexerVerdict = hasClipped
      ? indexerLayout === 'packed-key-scale'
        ? '满页整块 WRITE；边界页拆为 Key + Scale 2 段行切片 WRITE（不覆盖空洞）'
        : '满页按整页/整组件块 WRITE；边界页按有效行切片 WRITE'
      : '全部按整页/整组件块 WRITE（非逐 token）'
  } else {
    indexerGranularityTag = 'block'
    indexerVerdict = '全部按整页/整组件块 READ（普通 Mooncake Pull，无边界页裁剪）'
  }

  return {
    protocol,
    mainLayout,
    indexerLayout,
    startToken,
    endToken,
    blockSize,
    mainVerdict,
    mainGranularityTag,
    indexerVerdict,
    indexerGranularityTag,
    hostPages,
    hostTotalOps,
    indexerPagesD0,
    indexerSendersByD,
    indexerTotalOpsAllD,
    needsHostReorder,
  }
}
