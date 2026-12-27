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
export function allDcpStripeBounds(
  p: Stage,
  startToken: number,
  endToken: number,
  kernelBlockSize?: number,
): PushDcpStripeBounds[] {
  const interleave = Math.max(1, p.interleave)
  const blockSize = resolveKernelBlockSize(interleave, kernelBlockSize)
  return sequence(p.dcp, dcpRank =>
    pushDcpStripeBounds(p.dcp, dcpRank, interleave, blockSize, startToken, endToken),
  )
}

/** Return all positive divisors of `n` in ascending order. */
export function positiveDivisors(n: number): number[] {
  const safe = Math.max(1, Math.floor(n))
  const out: number[] = []
  for (let d = 1; d <= safe; d++) {
    if (safe % d === 0) out.push(d)
  }
  return out
}

/** Resolve a valid `kernel_block_size` (`B_k`) that divides `interleave` (`I`). */
export function resolveKernelBlockSize(interleave: number, requested?: number): number {
  const safeI = Math.max(1, Math.floor(interleave))
  if (requested === undefined || !Number.isInteger(requested) || requested < 1) return safeI
  if (safeI % requested === 0) return requested
  const divs = positiveDivisors(safeI)
  let best = 1
  for (const d of divs) {
    if (d <= requested) best = d
  }
  return best
}

/** Resolve a valid Prefill Manager physical block size `B_m` that is a positive multiple of `interleave` (`I`). */
export function resolveManagerBlockSize(interleave: number, requested?: number): number {
  const safeI = Math.max(1, Math.floor(interleave))
  if (requested === undefined || !Number.isInteger(requested) || requested < safeI) return safeI
  return Math.max(1, Math.floor(requested / safeI)) * safeI
}

/**
 * Deterministic non-sequential physical block IDs (1-based; block 0 is vLLM's reserved null block).
 * Prefix matches `test_hisparse_pd.py` (`p_blocks = (3, 1, 2)`, `host_blocks = (5, 2, 1, 6, 3, 4)`).
 */
export function syntheticPhysicalBlocks(count: number, kind: 'prefill' | 'decode-host'): number[] {
  const seed = kind === 'prefill' ? [3, 1, 2, 6, 4, 5, 9, 7, 8, 12, 10, 11] : [5, 2, 1, 6, 3, 4, 9, 7, 10, 8, 12, 11]
  const out: number[] = []
  for (let i = 0; i < count; i++) {
    if (i < seed.length) {
      out.push(seed[i])
    } else {
      const base = Math.floor(i / 3) * 3
      const perm = kind === 'prefill' ? [3, 1, 2] : [2, 3, 1]
      out.push(base + perm[i % 3])
    }
  }
  return out
}

/**
 * Explicit 4-tier KV cache block hierarchy under vLLM + vLLM-Ascend DCP:
 *   `B_k (kernel_block_size) | I (cp_kv_cache_interleave_size) | B_m (manager_block_size) | B_v (virtual_block_size = dcp * B_m)`
 */
export interface BlockHierarchy {
  /** Attention kernel & Mooncake RDMA transfer page unit (`layer_block_size // block_size_scale`). */
  kernelBlockSize: number
  /** DCP interleave stripe width (`cp_kv_cache_interleave_size`). */
  interleave: number
  /** Per-rank Manager physical block size (`KVCacheGroup.block_size` = `blockSizeScale * B_k`). */
  managerBlockSize: number
  /** `block_size_scale` (`B_m / B_k`): contiguous physical kernel blocks inside one Manager physical block. */
  blockSizeScale: number
  /** Prefill Scheduler virtual block size (`P.dcp * B_m`). */
  prefillVirtualBlockSize: number
  /** Decode Scheduler virtual block size (`D.dcp = 1`, `D_scale = 1`, equals `B_k`). */
  decodeVirtualBlockSize: number
  /** Number of Kernel Blocks inside one DCP interleave stripe (`I / B_k`). */
  kernelBlocksPerStripe: number
  /** Number of DCP interleave rounds inside one Prefill virtual block (`B_m / I`). */
  roundsPerVirtualBlock: number
  /** Total Prefill Scheduler virtual blocks (= Manager physical blocks allocated per Prefill rank) for `endToken`. */
  prefillNumVirtualBlocks: number
  /** Total global Kernel Blocks (= Decode Host Source physical blocks for `D.dcp = 1, D_scale = 1`) for `endToken`. */
  totalGlobalKernelBlocks: number
  /** Synthetic Prefill Manager block table `local_block_ids` (1-based; 0 is null block). */
  prefillMgrPhysBlocks: number[]
  /** Synthetic Decode Host Source physical block table `remote_block_ids` (1-based; 0 is null block). */
  decodeHostPhysBlocks: number[]
}

export function buildBlockHierarchy(
  p: Stage,
  endToken: number,
  opts?: { kernelBlockSize?: number; managerBlockSize?: number },
): BlockHierarchy {
  const interleave = Math.max(1, p.interleave)
  const kernelBlockSize = resolveKernelBlockSize(interleave, opts?.kernelBlockSize)
  const managerBlockSize = resolveManagerBlockSize(interleave, opts?.managerBlockSize)
  const blockSizeScale = managerBlockSize / kernelBlockSize
  const kernelBlocksPerStripe = interleave / kernelBlockSize
  const roundsPerVirtualBlock = managerBlockSize / interleave
  const prefillVirtualBlockSize = p.dcp * managerBlockSize
  const decodeVirtualBlockSize = kernelBlockSize
  const safeTokens = Math.max(0, endToken)
  const prefillNumVirtualBlocks = safeTokens > 0 ? Math.ceil(safeTokens / prefillVirtualBlockSize) : 0
  const totalGlobalKernelBlocks = safeTokens > 0 ? Math.ceil(safeTokens / kernelBlockSize) : 0
  return {
    kernelBlockSize,
    interleave,
    managerBlockSize,
    blockSizeScale,
    prefillVirtualBlockSize,
    decodeVirtualBlockSize,
    kernelBlocksPerStripe,
    roundsPerVirtualBlock,
    prefillNumVirtualBlocks,
    totalGlobalKernelBlocks,
    prefillMgrPhysBlocks: syntheticPhysicalBlocks(prefillNumVirtualBlocks, 'prefill'),
    decodeHostPhysBlocks: syntheticPhysicalBlocks(totalGlobalKernelBlocks, 'decode-host'),
  }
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
  protocol: HiSparseTransferProtocol = 'push',
): number {
  const replicas = (p.tp * p.pcp) / p.dcp
  const dstRank = target === 'host' || protocol === 'pull' ? rankLayout(d, 0) : rankLayout(d, receiverRankId)
  const ownerGroup = protocol === 'pull' ? 0 : (dstRank.t * d.pcp + dstRank.p) % replicas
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

/** Summarize HiSparse transfer topology for headers, badges, and detail cards. */
export function hisparseSummary(
  p: Stage,
  d: Stage,
  protocol: HiSparseTransferProtocol = 'push',
): HiSparsePushSummary {
  const replicas = (p.tp * p.pcp) / p.dcp
  const hostPushRanks = prefillRanksInReplicaGroup(p, 0)
  const indexerPushRanksByD = sequence(d.tp * d.pcp, dId => {
    const dst = rankLayout(d, dId)
    const ownerGroup = protocol === 'pull' ? 0 : (dst.t * d.pcp + dst.p) % replicas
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

/** Format a compact kernel-block range summary like `kernel block 0 (0–3)、kernel block 3 (12–15)`. */
export function formatSelectedPages(sel: HiSparseTopKSelection): string {
  return sel.selectedPages
    .map(page => {
      const lo = page * sel.blockSize
      const hi = Math.min(sel.totalHistory, (page + 1) * sel.blockSize) - 1
      return lo === hi ? `kernel block ${page} (${lo})` : `kernel block ${page} (${lo}–${hi})`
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
  /** Global Kernel Block index `K_g = floor(token / B_k)`. */
  page: number
  /** Global DCP stripe index `floor(K_g / (I / B_k))`. */
  stripe: number
  dcpRank: number
  senderRank: number
  /** Prefill Scheduler virtual block index `V_idx = floor(token / B_v)` (equals P block-table column). */
  prefillVirtualBlock: number
  /** Rank-local Kernel Block index on Prefill after DCP sharding. */
  prefillLocalKernelIdx: number
  /** Prefill Manager physical block ID (`local_block_ids[V_idx]`, 1-based). */
  prefillMgrPhysBlock: number
  /** Sub-index `[0, block_size_scale)` inside the Prefill Manager physical block. */
  prefillInnerKernel: number
  /** Prefill physical Kernel Block ID (`prefillMgrPhysBlock * scale + prefillInnerKernel`). */
  prefillPhysKernelId: number
  /** Decode Host Source physical block ID (`remote_block_ids[K_g]`, 1-based; D has DCP=1, scale=1). */
  decodeHostPhysBlock: number
  startRow: number
  stopRow: number
  /** Kernel Block size `B_k` (tokens per RDMA page). */
  blockSize: number
  clippedFirst: boolean
  clippedLast: boolean
  granularity: TransferGranularity
  /** Exact RDMA WRITE/READ descriptor count for this kernel page (before cross-page coalescing). */
  opCount: number
  /** Compact component breakdown label, e.g. '1 WRITE（整页）' or '6 WRITE（逐 token ×2）'. */
  opLabel: string
  needsHostReorder: boolean
}

export interface HiSparseTransferPlan {
  protocol: HiSparseTransferProtocol
  mainLayout: MainKvLayout
  indexerLayout: IndexerLayout
  startToken: number
  endToken: number
  /** Kernel Block size `B_k` (tokens per attention/RDMA page). */
  blockSize: number
  /** Complete 4-tier KV cache block hierarchy (`B_k | I | B_m | B_v`) and physical block tables. */
  blocks: BlockHierarchy
  /** Headline verdict answering "按块还是逐 token？" for Main KV -> Host Source. */
  mainVerdict: string
  mainGranularityTag: 'block' | 'mixed' | 'token'
  /** Headline verdict answering "按块还是逐 token？" for Indexer KV -> D NPU. */
  indexerVerdict: string
  indexerGranularityTag: 'block' | 'mixed'
  /** Per-kernel-page Main KV transfer plan into Decode Shared Host Source (D0 MR). */
  hostPages: RdmaPagePlan[]
  /** Total RDMA ops for Main KV -> Host Source (1 layer, 1 request). */
  hostTotalOps: number
  /** Per-kernel-page Indexer KV transfer plan for D0 (each D rank has the same op count, potentially from a different P replica group in Push). */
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
 * Token-Fused vs Component-Major MLA, and 3 Indexer layouts) matching `hisparse_pd.py`
 * and `MooncakePushConnectorWorker.map_push_blocks` (`push_worker.py`).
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
    kernelBlockSize?: number
    managerBlockSize?: number
  },
): HiSparseTransferPlan {
  const { protocol, mainLayout, indexerLayout, startToken, endToken } = opts
  const blocks = buildBlockHierarchy(p, endToken, {
    kernelBlockSize: opts.kernelBlockSize,
    managerBlockSize: opts.managerBlockSize,
  })
  const blockSize = blocks.kernelBlockSize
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

  const stripeByRank = allDcpStripeBounds(p, startToken, endToken, blockSize)
  const hostPages: RdmaPagePlan[] = []
  const indexerPagesD0: RdmaPagePlan[] = []

  for (let page = firstGlobalPage; page < lastGlobalPageExcl; page++) {
    const repToken = page * blockSize
    const stripe = Math.floor(page / blocks.kernelBlocksPerStripe)
    const offsetInStripe = page % blocks.kernelBlocksPerStripe
    const dcpRank = p.dcp === 1 ? 0 : stripe % p.dcp
    const hostSender = senderFor(0, repToken, 'host')
    const idxSender = senderFor(0, repToken, 'indexer')

    // Exact `MooncakePushConnectorWorker.map_push_blocks` coordinate mapping:
    const prefillLocalKernelIdx =
      p.dcp === 1
        ? page
        : Math.floor(stripe / p.dcp) * blocks.kernelBlocksPerStripe + offsetInStripe
    const prefillVirtualBlock = Math.floor(prefillLocalKernelIdx / blocks.blockSizeScale)
    const prefillInnerKernel = prefillLocalKernelIdx % blocks.blockSizeScale
    const prefillMgrPhysBlock = blocks.prefillMgrPhysBlocks[prefillVirtualBlock] ?? 1
    const prefillPhysKernelId = prefillMgrPhysBlock * blocks.blockSizeScale + prefillInnerKernel
    const decodeHostPhysBlock = blocks.decodeHostPhysBlocks[page] ?? 1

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
    const sharedCoords = {
      page,
      stripe,
      dcpRank,
      prefillVirtualBlock,
      prefillLocalKernelIdx,
      prefillMgrPhysBlock,
      prefillInnerKernel,
      prefillPhysKernelId,
      decodeHostPhysBlock,
    }

    // --- Main KV -> Decode Shared Host Source ---
    if (protocol === 'push') {
      if (mainLayout === 'token-fused') {
        hostPages.push({
          ...sharedCoords,
          senderRank: hostSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: 1,
          opLabel: isFull
            ? `1 WRITE（整内核页）`
            : `1 WRITE（切片 [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      } else {
        // Component-major MLA in Push: write NoPE & RoPE row-by-row into token-fused Host Source!
        const ops = 2 * validRows
        hostPages.push({
          ...sharedCoords,
          senderRank: hostSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: 'per-token-row',
          opCount: ops,
          opLabel: `${ops} WRITE（逐 token ×2）`,
          needsHostReorder: false,
        })
      }
    } else {
      // Pull: always whole kernel pages (NO row clipping); component-major reads whole NoPE & RoPE blocks then reorders on CPU!
      if (mainLayout === 'token-fused') {
        hostPages.push({
          ...sharedCoords,
          senderRank: hostSender,
          startRow: 0,
          stopRow: blockSize,
          blockSize,
          clippedFirst: false,
          clippedLast: false,
          granularity: 'whole-page',
          opCount: 1,
          opLabel: `1 READ（整内核页）`,
          needsHostReorder: false,
        })
      } else {
        hostPages.push({
          ...sharedCoords,
          senderRank: hostSender,
          startRow: 0,
          stopRow: blockSize,
          blockSize,
          clippedFirst: false,
          clippedLast: false,
          granularity: 'component-block',
          opCount: 2,
          opLabel: `2 READ（NoPE+RoPE）→ CPU 重排`,
          needsHostReorder: true,
        })
      }
    }

    // --- Indexer KV -> Decode NPU Indexer ---
    if (protocol === 'push') {
      if (indexerLayout === 'key-only') {
        indexerPagesD0.push({
          ...sharedCoords,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: 1,
          opLabel: isFull ? `1 WRITE（整内核页）` : `1 WRITE（切片 [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      } else if (indexerLayout === 'packed-key-scale') {
        indexerPagesD0.push({
          ...sharedCoords,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'whole-page' : 'page-row-slice',
          opCount: isFull ? 1 : 2,
          opLabel: isFull
            ? `1 WRITE（整内核页 K+S）`
            : `2 WRITE（K+S 切片 [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      } else {
        indexerPagesD0.push({
          ...sharedCoords,
          senderRank: idxSender,
          startRow,
          stopRow,
          blockSize,
          clippedFirst,
          clippedLast,
          granularity: isFull ? 'component-block' : 'page-row-slice',
          opCount: 2,
          opLabel: isFull
            ? `2 WRITE（整组件块 K+S）`
            : `2 WRITE（K+S 切片 [${startRow},${stopRow})）`,
          needsHostReorder: false,
        })
      }
    } else {
      const splitOps = indexerLayout === 'split-key-scale' ? 2 : 1
      indexerPagesD0.push({
        ...sharedCoords,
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
            ? `1 READ（整内核页）`
            : `2 READ（整组件块 K+S）`,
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
        ? '连续满页合并为单次大 WRITE；仅持有边界 stripe 的 rank 裁剪有效行。'
        : '相邻连续页经 _contiguous_page_ranges 合并为单次大 WRITE。'
    } else {
      mainGranularityTag = 'token'
      mainVerdict = 'Host 要求 NoPE/RoPE 交错，Push 无法远端重排，每个有效 token 发 2 条 WRITE。'
    }
  } else {
    mainGranularityTag = 'block'
    mainVerdict =
      mainLayout === 'token-fused'
        ? '无边界页裁剪，整页 READ 且相邻连续页合并。'
        : '按整页读 NoPE + RoPE 两块（非逐 token），读完后在 Decode CPU 原地 _reorder_host_pages 重排。'
  }

  let indexerVerdict: string
  let indexerGranularityTag: 'block' | 'mixed'
  if (protocol === 'push') {
    indexerGranularityTag = hasClipped ? 'mixed' : 'block'
    indexerVerdict = hasClipped
      ? indexerLayout === 'packed-key-scale'
        ? '满页整块写；边界页拆为 Key + Scale 两段切片，避免踩无效槽位。'
        : '满页按整页/整组件写；边界页按有效行切片。'
      : '全部按整页/整组件块 WRITE（非逐 token）。'
  } else {
    indexerGranularityTag = 'block'
    indexerVerdict = '普通 Mooncake Pull 整页/整组件块 READ，无边界页裁剪。'
  }

  return {
    protocol,
    mainLayout,
    indexerLayout,
    startToken,
    endToken,
    blockSize,
    blocks,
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
