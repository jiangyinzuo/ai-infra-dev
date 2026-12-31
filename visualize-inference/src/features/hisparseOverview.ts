import { cachePosition, type Config, type Model } from '../core/layout.ts'

export type CoreFlowId = 'prefill' | 'decode'
export type OperatorKind = 'AscendC' | 'Triton' | 'MemFabric' | 'ACL DMA'
export type DiagramNodeId =
  | 'prefill_kv'
  | 'memfabric_link'
  | 'npu_indexer'
  | 'npu_resident'
  | 'npu_hot'
  | 'host_source'
  | 'ascend_store'

export type TokenSparseStatus = 'resident_hit' | 'hot_hit' | 'host_miss' | 'overflow' | 'unselected'

export type ResidentBlockState = 'pinned' | 'gpu_copy' | 'released'
export type LayerRole = 'leader' | 'follower'

export interface BlockSlot {
  /** Global token ID, or null for an unused slot in a partial tail block. */
  token: number | null
  inHot?: boolean
  inResident?: boolean
  isNewDecodeToken?: boolean
  selected?: boolean
  resolution?: TokenSparseStatus
}

export interface MemoryBlock {
  blockId: number
  /**
   * 'active' = normal populated block (Prefill / Indexer / Host)
   * 'pinned' = Resident ACTIVE_TAIL_PAGES (=2) hard-pinned tail block
   * 'gpu_copy' = Resident unpinned / revived / promoted non-tail block (still readable in HBM)
   * 'released' = Resident block evicted to null_block (0)
   */
  state: 'active' | ResidentBlockState
  /** True when this block hit local Host prefix cache (`record_host_prefix_hit`) */
  isPrefixHit?: boolean
  /** True when this surviving GPU copy was revived via `_revive_gpu_copies` from a Host prefix hit */
  isRevivedCopy?: boolean
  slots: BlockSlot[]
}

export interface HotTokenSlot {
  slotIndex: number
  token: number | null
  prevToken: number | null
  status: 'hit' | 'refilled' | 'untouched' | 'empty'
}

export interface UbHashEntry {
  hostRow: number
  kind: 'hit' | 'miss' | 'overflow'
  slot: number | null
}

export interface UbHashBucket {
  bucket: number
  /** Cached host_row key stored in UB `keys[bucket]`, or null (`-1`) if empty */
  key: number | null
  /** Initial bucket `hash_slot(key, ubHashSize)` before linear probing */
  homeBucket: number | null
  /** Number of linear-probing steps from `homeBucket` (0 = direct hit, >0 = collision) */
  probeSteps: number
  kind: 'empty' | 'hit' | 'miss' | 'overflow'
  slot: number | null
}

export interface HotSwapEntry {
  hostRow: number
  slot: number
  evictedRow: number | null
  hmaPage: number
  physRow: number
}

export interface SparseSequenceStep {
  title: string
  tokens: number[]
}

export interface HotStepSimulation {
  stepIndex: number
  decodeStepNum: number
  stepTitle: string
  /** Newly appended Query token written & decoded at this step (e.g. promptTokens + stepIndex) */
  queryToken: number
  /** Next token ID predicted by this Decode step (queryToken + 1) */
  predictedToken: number
  /** Total Decode KV sequence length including queryToken (0 .. seqLen - 1) */
  seqLen: number
  /** Exact Resident block IDs currently non-null in resident_block_table (Pinned tail + surviving GPU Copies) */
  residentBlockIds: number[]
  pinnedTailStartBlock: number
  /** Sparse attention Top-K width per query (`index_topk`, fixed width of `global_indices[R, K]`) */
  topK: number
  /** Per-request Hot buffer slot capacity C (`device_buffer_size`, must satisfy C >= K in vLLM) */
  capacity: number
  selectedTokens: number[]
  residentHits: number[]
  hotHits: number[]
  hostMisses: number[]
  overflowTokens: number[]
  evictionCount: number
  occupiedBefore: number
  occupiedAfter: number
  initialHotTags: (number | null)[]
  finalHotTags: (number | null)[]
  initialLruSlots: number[]
  finalLruSlots: number[]
  lruSegmentCounts: { untouched: number; refilled: number; hits: number }
  ubHashEntries: UbHashEntry[]
  /** Open-addressing linear-probing hash table in AIV on-chip UB (`__ubuf__ keys[]/values[]`) */
  ubHashSize: number
  ubHashTable: UbHashBucket[]
  hmaPageIds: number[]
  swapEntries: HotSwapEntry[]
  tokenStatusMap: Record<number, TokenSparseStatus>
}

export interface LayerRowTrajectory {
  layerIndex: number
  groupId: number
  leaderLayerIndex: number
  role: LayerRole
  stepResults: HotStepSimulation[]
}

export interface SparseTrajectoryView {
  numLayers: number
  groupSize: number
  numGroups: number
  steps: SparseSequenceStep[]
  activeStepIndex: number
  activeLayerIndex: number
  activeGroupId: number
  leaderLayerIndex: number
  stepResults: HotStepSimulation[]
  layerRows: LayerRowTrajectory[]
}

export interface DiagramRankSlot {
  id: string
  label: string
  tpRank: number
  pcpRank: number
  dcpRank: number
  showDcpTag: boolean
  kvHeadTag?: string
  isHostOwner: boolean
}

export interface HiSparseTopology {
  split: boolean
  model: Model
  pdTransport: 'push' | 'pull'
  hasExternalStore: boolean
  /** Prompt token count (Prefill input length, Token 0 .. promptTokens - 1) */
  numTokens: number
  /** Current Decode total sequence length (Prompt + completed Decode steps, grows unboundedly) */
  decodeSeqLen: number
  /** Active layer & IndexGroup metadata */
  numLayers: number
  indexGroupSize: number
  layerRole: LayerRole
  layerIndex: number
  groupId: number
  leaderLayerIndex: number
  /** Surviving non-tail Resident GPU Copy block IDs (unpinned / revived / promoted) */
  gpuCopyBlockIds: number[]
  /** Internal HiSparse input: configured non-tail GPU Pool spare/retained block quota */
  gpuSpareBlocks: number
  /** Internal HiSparse input: local Host prefix cache hit blocks (record_host_prefix_hit) */
  hostPrefixBlocks: number
  /** Internal HiSparse input: sparse attention top-k per query (`index_topk`) */
  topK: number
  /** Internal HiSparse input: per-request Hot cache capacity C (`device_buffer_size` slots) */
  hotCapacity: number
  /** Unused padding rows in the last HMA page when `hotCapacity % blockSize !== 0` (vLLM runtime.py:184) */
  hotPaddingRows: number
  /** True when every block at this Decode step is non-null in resident_block_table (`all_context_pages_on_device`) */
  allOnDevice: boolean

  /** Prefill instance (only used when split=true) */
  prefillDP: number
  prefillTP: number
  prefillPCP: number
  prefillDCP: number
  prefillBlockSize: number
  prefillInterleave: number
  prefillEffectiveBlockSize: number
  prefillRanks: DiagramRankSlot[]
  prefillBlocksByDcpRank: MemoryBlock[][]

  /** HiSparse instance (Decode when split=true, or unified instance when split=false) */
  dp: number
  tp: number
  pcp: number
  blockSize: number
  ranks: DiagramRankSlot[]
  indexerBlocks: MemoryBlock[]
  residentBlocks: MemoryBlock[]
  hotSlots: HotTokenSlot[]
  hostBlocks: MemoryBlock[]
  activeTailBlocks: number
  sparseStep: HotStepSimulation
  sparseTrajectory: SparseTrajectoryView

  /** Whether TP ranks within ONE DP rank share a single physical Host DRAM pool via MemFabric */
  sharedHostInDp: boolean
  /** Whether the user can toggle shared Host in colocated mode (MLA/MQA + TP>1 + PCP=1) */
  canToggleSharedHost: boolean
}

export interface DiagramNodeInfo {
  id: DiagramNodeId
  name: string
  scopeBadge: string
  granularityBadge: string
  shortDesc: string
  where: string
  owner: string
  detail: string
  sourceFiles: string[]
}

export interface CoreFlowStep {
  id: string
  index: number
  title: string
  actor: string
  summary: string
  dataFlow: string
  ops: string[]
  advancedNote: string
  highlightIds: DiagramNodeId[]
}

export interface CoreFlow {
  id: CoreFlowId
  title: string
  steps: CoreFlowStep[]
}

export interface OperatorCard {
  id: string
  stepTag: string
  name: string
  shortName: string
  kind: OperatorKind
  tier: 'core' | 'advanced'
  oneLiner: string
  active: boolean
  detail: string
  sourcePath: string
}

export interface KvFormatBrief {
  title: string
  totalBytes: number
  segments: { label: string; bytes: number; color: string }[]
  note: string
}

export interface ResidencySimInput {
  residentTokens: number[]
  initialHotSlots: (number | null)[]
  queryTopK: number[][]
}

export interface TokenResolution {
  token: number
  status: 'resident_hit' | 'hot_hit' | 'host_miss'
  locationLabel: string
  evictedToken: number | null
}

export interface ResidencySimResult {
  unionTokens: number[]
  protectedHotSlots: number[]
  resolutions: TokenResolution[]
  compactSwapList: { hostRow: number; hotSlot: number; evictedToken: number | null }[]
  finalHotSlots: (number | null)[]
  hitStats: {
    residentHits: number
    hotHits: number
    hostMisses: number
    totalUnique: number
  }
  overflowCount: number
}

export interface SimPreset {
  id: string
  title: string
  summary: string
  input: ResidencySimInput
}

export const SIM_PRESETS: SimPreset[] = [
  {
    id: 'mixed_miss',
    title: '① 常规 Decode',
    summary: '2 个 Resident 命中，2 个 Hot 命中，2 个缺失从 Host 回填并替换最老的 Hot 槽。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [2, 5, 7, 9],
      queryTopK: [[2, 4, 7, 10, 14, 15]],
    },
  },
  {
    id: 'all_hit',
    title: '② 全命中',
    summary: '全部落在 NPU（Resident / Hot），swap_counts = 0，无需读取 Host。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [2, 5, 7, 9],
      queryTopK: [[2, 5, 7, 9, 13, 15]],
    },
  },
  {
    id: 'spec_union',
    title: '③ 投机解码保护',
    summary: '同请求 2 条 Query 求并集：Hot[1]=t5 受 Request-Union 保护，不会被踢出。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [1, 5, 7, 9],
      queryTopK: [
        [1, 3, 7, 14, 15],
        [5, 7, 11, 14, 15],
      ],
    },
  },
]

export const KV_FORMATS_BRIEF: KvFormatBrief[] = [
  {
    title: 'A3 INT8 C8 / A5 FP8 C8',
    totalBytes: 656,
    segments: [
      { label: 'NoPE (INT8/FP8)', bytes: 512, color: '#1a5b94' },
      { label: 'RoPE (BF16)', bytes: 128, color: '#6d3fb3' },
      { label: 'Scale', bytes: 16, color: '#008368' },
    ],
    note: '656B/token（NoPE-only 为 528B），可被 C8 融合算子零拷贝寻址。',
  },
  {
    title: 'BF16 Packed',
    totalBytes: 1152,
    segments: [
      { label: 'NoPE (BF16)', bytes: 1024, color: '#2d62c6' },
      { label: 'RoPE (BF16)', bytes: 128, color: '#8353bb' },
    ],
    note: 'Decode 经 pack_attention_rows_kernel 拆分后送入 PA_BSND。',
  },
]

export const ADVANCED_FLOW_NOTES = [
  {
    title: 'Request-Union（投机解码保护）',
    body: '同一请求的多条 Query（Target + Draft）在 Resolver 内先求并集，锁定并集命中的全部 Hot 槽，再按 LRU 替换其余槽位，避免同请求 Query 互相驱逐。',
  },
  {
    title: 'HostMirrorConnector（Mirror 重叠）',
    body: 'Target 写完 Resident 后把 D2H Mirror 放到 DMA 流异步执行，Compute 流直接算 Draft，在 Draft 与 AsyncOutput 前汇合 host_write_event。',
  },
  {
    title: 'Hot Tag 失效（防脏读）',
    body: '槽位覆写走 invalidate_written_slots（A3 batched / A5 自适应 sort）；Block 回收由 RecycledGroupInvalidator 按 range / groups / flags 三路清空过期 Tag（置 -1）。',
  },
  {
    title: 'A3 vs A5 (950) 预取差异',
    body: '两者 Leader 均走 C8 Overlap；Follower 在 A3 走 AIV gather_rows_kernel，在 A5 FULL Graph 走 build_urma_descriptors + 独立 URMA 流异步预取。',
  },
]

const HOT_DEMO_CAPACITY = 6
const DEFAULT_TOP_K = 3
/** Upstream vllm/v1/hisparse/types.py: ACTIVE_TAIL_PAGES = 2 */
export const ACTIVE_TAIL_PAGES = 2

function safePosInt(value: number, fallback: number): number {
  return Number.isFinite(value) && value >= 1 ? Math.round(value) : fallback
}

function kvReplicatedAcrossTp(model: Model, tp: number, kvHeads: number): boolean {
  if (model === 'mla' || model === 'mqa') return true
  return kvHeads === 1 || (tp > kvHeads && kvHeads === 1)
}

function kvHeadLabel(model: Model, tp: number, kvHeads: number, tpRank: number): string | undefined {
  if (model === 'mla' || model === 'mqa') return undefined
  if (kvHeads >= tp) {
    const perRank = Math.max(1, Math.floor(kvHeads / tp))
    const start = tpRank * perRank
    return perRank === 1 ? `KV Head ${start}` : `KV Head ${start}-${start + perRank - 1}`
  }
  const groupSize = Math.max(1, Math.floor(tp / kvHeads))
  return `KV Head ${Math.floor(tpRank / groupSize)}`
}

function buildRankSlots(
  tp: number,
  pcp: number,
  dcp: number,
  model: Model,
  kvHeads: number,
  sharedHostInDp: boolean,
): DiagramRankSlot[] {
  const all: DiagramRankSlot[] = []
  for (let p = 0; p < pcp; p++) {
    for (let t = 0; t < tp; t++) {
      const rank = p * tp + t
      const dcpRank = dcp > 1 ? (pcp === 1 ? t % dcp : dcp === pcp ? p : rank) : 0
      all.push({
        id: `p${p}-t${t}`,
        label: pcp > 1 ? `PCP ${p} · TP ${t}` : `TP ${t}`,
        tpRank: t,
        pcpRank: p,
        dcpRank,
        showDcpTag: dcp > 1,
        kvHeadTag: kvHeadLabel(model, tp, kvHeads, t),
        isHostOwner: !sharedHostInDp || t === 0,
      })
    }
  }
  return all
}

/**
 * Partition token sequence belonging to a single physical rank into Physical Blocks of `blockSize`.
 * When `dcp > 1`, uses the exact vLLM-Ascend `cachePosition(pos, dcp, interleave)` ownership rule.
 */
export function buildShardedPhysicalBlocks(
  numTokens: number,
  blockSize: number,
  dcp: number,
  interleave: number,
): MemoryBlock[][] {
  const perShardTokens: number[][] = Array.from({ length: dcp }, () => [])
  for (let pos = 0; pos < numTokens; pos++) {
    const { shard } = dcp > 1 ? cachePosition(pos, dcp, interleave) : { shard: 0 }
    perShardTokens[shard].push(pos)
  }

  return perShardTokens.map(owned => {
    const numBlocks = Math.ceil(owned.length / blockSize)
    const blocks: MemoryBlock[] = []
    for (let b = 0; b < numBlocks; b++) {
      const slots: BlockSlot[] = []
      for (let off = 0; off < blockSize; off++) {
        const idx = b * blockSize + off
        slots.push({ token: idx < owned.length ? owned[idx] : null })
      }
      blocks.push({ blockId: b, state: 'active', slots })
    }
    return blocks
  })
}

/**
 * Compute surviving non-tail Resident GPU Copy block IDs (`0 .. k-1`) driven by BlockPool
 * spare/eviction quota:
 * - Colocated: `_release_host_synced_pages` unpins tail-first (`[N-3 .. 0]`) into `free_block_queue`,
 *   so FIFO `get_new_blocks` evicts tail-adjacent pages first and leaves head pages `0 .. k-1`.
 * - PD Separated: `_promote_imported_pages` promotes `pages[:spare]` (`0 .. k-1`) from head.
 */
export function defaultGpuCopyBlocks(
  promptTokens: number,
  blockSize: number,
  spareBlocks: number = 1,
): number[] {
  const n = safePosInt(promptTokens, 16)
  const b = safePosInt(blockSize, 2)
  const k = Number.isFinite(spareBlocks) ? Math.max(0, Math.round(spareBlocks)) : 1
  const step1Blocks = Math.ceil((n + 1) / b)
  const nonTail = Math.max(0, step1Blocks - ACTIVE_TAIL_PAGES)
  const count = Math.min(k, nonTail)
  return Array.from({ length: count }, (_, i) => i)
}

function safeNonNegInt(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.round(value) : fallback
}

function stepResidentBlocks(seqLen: number, blockSize: number, gpuCopyBlocks: readonly number[]): {
  totalBlocks: number
  pinnedTailStartBlock: number
  residentBlockSet: Set<number>
} {
  const totalBlocks = Math.ceil(seqLen / blockSize)
  const pinnedTailStartBlock = Math.max(0, totalBlocks - Math.min(totalBlocks, ACTIVE_TAIL_PAGES))
  const residentBlockSet = new Set<number>()
  for (let b = pinnedTailStartBlock; b < totalBlocks; b++) residentBlockSet.add(b)
  for (const b of gpuCopyBlocks) {
    if (Number.isInteger(b) && b >= 0 && b < pinnedTailStartBlock) residentBlockSet.add(b)
  }
  return { totalBlocks, pinnedTailStartBlock, residentBlockSet }
}

/**
 * Build a realistic autoregressive Decode trajectory for one IndexGroup (`groupId`) starting right
 * after Prefill of `promptTokens` (Token 0 .. P-1).
 * Each Decode step selects up to `topK` (`index_topk`) tokens in total (Resident + Hot + Host),
 * strictly distinct from Hot capacity `C` (`device_buffer_size >= topK`, default `C = 2 * topK`).
 */
export function defaultSparseSequence(
  promptTokens: number,
  blockSize: number,
  gpuCopyBlocks?: readonly number[],
  groupId: number = 0,
  stepCount: number = 5,
  topK: number = DEFAULT_TOP_K,
): SparseSequenceStep[] {
  const p = safePosInt(promptTokens, 16)
  const b = safePosInt(blockSize, 2)
  const k = Math.max(1, Math.min(8, safePosInt(topK, DEFAULT_TOP_K)))
  const gpuCopies = gpuCopyBlocks ?? defaultGpuCopyBlocks(p, b)

  // Cold tokens strictly in evicted (non-Resident) blocks at Step 1 (seqLen = p + 1)
  const step1Res = stepResidentBlocks(p + 1, b, gpuCopies)
  const coldPool: number[] = []
  for (let t = 0; t < p; t++) {
    if (!step1Res.residentBlockSet.has(Math.floor(t / b))) coldPool.push(t)
  }

  const pickCold = (preferred: number, fallbackIdx: number, used: Set<number>): number | null => {
    if (coldPool.length === 0) return null
    const shifted =
      groupId === 0
        ? preferred
        : coldPool[(Math.max(0, coldPool.indexOf(preferred)) + groupId * 2) % coldPool.length]
    if (coldPool.includes(shifted) && !used.has(shifted)) {
      used.add(shifted)
      return shifted
    }
    const cand = coldPool[(fallbackIdx + groupId * 2) % coldPool.length]
    if (!used.has(cand)) {
      used.add(cand)
      return cand
    }
    const nextFree = coldPool.find(t => !used.has(t))
    if (nextFree !== undefined) {
      used.add(nextFree)
      return nextFree
    }
    return null
  }

  const used = new Set<number>()
  const c0 = pickCold(2, 0, used)
  const c1 = pickCold(5, 1, used)
  const c2 = pickCold(8, 2, used)
  const c3 = pickCold(10, 3, used)
  const c4 = pickCold(12, 4, used)
  const c5 = pickCold(3, 5, used)
  const c6 = pickCold(11, 6, used)
  const c7 = pickCold(4, 7, used)
  const c8 = pickCold(6, 8, used)
  const c9 = pickCold(7, 9, used)
  const extraCold = coldPool.filter(t => !used.has(t))
  const prefixResTok = gpuCopies.length > 0 && gpuCopies[0] * b < p ? gpuCopies[0] * b : null

  /** Build a step capped strictly to `k` (`index_topk`) unique valid tokens within `[0, seqLen)`. */
  const make = (title: string, seqLen: number, priorityItems: (number | null)[]): SparseSequenceStep => {
    const picked: number[] = []
    const seen = new Set<number>()
    const tryAdd = (tok: number | null) => {
      if (tok === null || tok < 0 || tok >= seqLen || seen.has(tok) || picked.length >= k) return
      seen.add(tok)
      picked.push(tok)
    }
    for (const item of priorityItems) tryAdd(item)
    for (const tok of extraCold) tryAdd(tok)
    for (const tok of coldPool) tryAdd(tok)
    for (let t = seqLen - 1; t >= 0 && picked.length < k; t--) tryAdd(t)
    return {
      title,
      tokens: picked.sort((a, bVal) => a - bVal),
    }
  }

  const base: SparseSequenceStep[] = [
    // Step 1: 1 Resident query + (K-1) fresh cold -> starts filling empty Hot
    make('空 → 填充', p + 1, [c0, p, c1, prefixResTok, c2, c3, c4, c5]),
    // Step 2: fresh cold batch -> brings Hot near full (e.g. 2->5/6 for K=3,C=6)
    make('继续填充', p + 2, [c2, c3, c4, c5, c6, p + 1, c0, c1]),
    // Step 3: rescues c0 (Hot Hit -> MRU) + new misses -> reaches C/C and triggers first eviction!
    make('满槽淘汰', p + 3, [c0, c5, c6, c7, c8, p + 2, c2, c3]),
    // Step 4: all-hit step (c0 + c3 collide in H=8 UB hash table -> linear probing!) + Resident query
    make('全命中保活', p + 4, [c0, c3, p + 3, prefixResTok, c5, c6, c2, c4]),
    // Step 5: fresh cold wave -> tests LRU victim eviction order
    make('顺位淘汰', p + 5, [c7, c8, c9, c1, c4, p + 4, c2, c6]),
  ]

  const count = Math.max(1, stepCount)
  if (count <= base.length) return base.slice(0, count)

  const extra = base.slice()
  for (let stepIdx = base.length; stepIdx < count; stepIdx++) {
    const queryTok = p + stepIdx
    const candidates: (number | null)[] = [queryTok]
    for (let j = 0; j < k; j++) {
      if (coldPool.length > 0) {
        candidates.push(coldPool[(stepIdx * 3 + groupId * 2 + j * 5) % coldPool.length])
      }
    }
    extra.push(make('续写', p + stepIdx + 1, candidates))
  }
  return extra
}

/** Exact match of `hash_slot(key, size)` in hisparse_resolver_kernel.h:68-72 (Knuth multiplicative hash). */
export function ubHashSlot(key: number, size: number): number {
  const mixed = Math.imul(key, 2654435761) >>> 0
  return (size & (size - 1)) === 0
    ? mixed & (size - 1)
    : Number((BigInt(mixed) * BigInt(size)) >> 32n)
}

/**
 * Exact simulation of one `hisparse_resolve_residency` step (hisparse_resolver_kernel.h:624-808):
 * 1) Resident fast path (`resident_block_table[blk] != 0`, covering BOTH ACTIVE_TAIL_PAGES=2
 *    pinned tail blocks AND any surviving unpinned/revived/promoted GPU Copy blocks) skips Hot & LRU.
 * 2) Cold rows (resident_block_table == 0) enter UB Request-Union Hash Table & probe `device_global_indices`.
 * 3) Protected Hot hits move to MRU tail (`pos C-1`); Host misses pop victims from LRU head (`pos 0`).
 * 4) Rebuilds `lru_slots` as `[untouched | refilled misses | protected hits (MRU)]`.
 */
export function resolveHotStep(
  seqLen: number,
  blockSize: number,
  residentBlockSet: ReadonlySet<number>,
  pinnedTailStartBlock: number,
  selectedTopK: readonly number[],
  capacity: number = HOT_DEMO_CAPACITY,
  initialTags?: readonly (number | null)[],
  initialLru?: readonly number[],
  stepIndex: number = 0,
  stepTitle: string = 'Step 1',
  queryToken: number = seqLen - 1,
  topK: number = DEFAULT_TOP_K,
): HotStepSimulation {
  const initialHotTags: (number | null)[] =
    initialTags !== undefined
      ? Array.from({ length: capacity }, (_, i) => initialTags[i] ?? null)
      : Array.from({ length: capacity }, () => null)
  const initialLruSlots: number[] =
    initialLru !== undefined && initialLru.length === capacity
      ? [...initialLru]
      : Array.from({ length: capacity }, (_, i) => i)

  const hotPages = Math.max(1, Math.ceil(capacity / blockSize))
  const hmaPageIds = Array.from({ length: hotPages }, (_, i) => 42 + i * 7)

  const selectedTokens = [...new Set(selectedTopK.filter(t => Number.isInteger(t) && t >= 0 && t < seqLen))].sort(
    (a, b) => a - b,
  )

  const residentHits: number[] = []
  const coldRows: number[] = []
  const tokenStatusMap: Record<number, TokenSparseStatus> = {}

  for (const tok of selectedTokens) {
    if (residentBlockSet.has(Math.floor(tok / blockSize))) {
      residentHits.push(tok)
      tokenStatusMap[tok] = 'resident_hit'
    } else {
      coldRows.push(tok)
    }
  }

  const coldSet = new Set(coldRows)
  const hitSlotByRow = new Map<number, number>()
  const hitSlotSet = new Set<number>()
  for (let s = 0; s < capacity; s++) {
    const tag = initialHotTags[s]
    if (tag !== null && coldSet.has(tag)) {
      hitSlotSet.add(s)
      if (!hitSlotByRow.has(tag)) hitSlotByRow.set(tag, s)
    }
  }

  const hotHits: number[] = []
  const missRows: number[] = []
  for (const row of coldRows) {
    if (hitSlotByRow.has(row)) {
      hotHits.push(row)
      tokenStatusMap[row] = 'hot_hit'
    } else {
      missRows.push(row)
    }
  }

  // Exact partition of initialLruSlots (hisparse_resolver_kernel.h:696-807):
  // pos 0 = LRU (evict/fill first), pos C-1 = MRU (most recently hit)
  const hitsInLruOrder = initialLruSlots.filter(s => hitSlotSet.has(s))
  const nonHitsInLruOrder = initialLruSlots.filter(s => !hitSlotSet.has(s))

  const finalHotTags = initialHotTags.slice()
  const swapEntries: HotSwapEntry[] = []
  const hostMisses: number[] = []
  const overflowTokens: number[] = []
  const missSlotByRow = new Map<number, number>()
  let evictionCount = 0

  for (let rank = 0; rank < missRows.length; rank++) {
    const row = missRows[rank]
    if (rank >= nonHitsInLruOrder.length) {
      overflowTokens.push(row)
      tokenStatusMap[row] = 'overflow'
      continue
    }
    const victimSlot = nonHitsInLruOrder[rank]
    const evictedRow = finalHotTags[victimSlot]
    if (evictedRow !== null) evictionCount++
    finalHotTags[victimSlot] = row
    hostMisses.push(row)
    missSlotByRow.set(row, victimSlot)
    tokenStatusMap[row] = 'host_miss'
    const hmaPage = hmaPageIds[Math.floor(victimSlot / blockSize)] ?? hmaPageIds[0]
    swapEntries.push({
      hostRow: row,
      slot: victimSlot,
      evictedRow,
      hmaPage,
      physRow: hmaPage * blockSize + (victimSlot % blockSize),
    })
  }

  const refilledCount = swapEntries.length
  const untouched = nonHitsInLruOrder.slice(refilledCount)
  const refilled = nonHitsInLruOrder.slice(0, refilledCount)
  const finalLruSlots = [...untouched, ...refilled, ...hitsInLruOrder]

  const ubHashEntries: UbHashEntry[] = coldRows.map(row => {
    if (hitSlotByRow.has(row)) {
      return { hostRow: row, kind: 'hit', slot: hitSlotByRow.get(row)! }
    }
    if (missSlotByRow.has(row)) {
      return { hostRow: row, kind: 'miss', slot: missSlotByRow.get(row)! }
    }
    return { hostRow: row, kind: 'overflow', slot: null }
  })

  // Exact open-addressing linear-probing hash table in AIV __ubuf__ (hisparse_resolver_kernel.h:326-377)
  const ubHashSize = coldRows.length <= 5 ? 8 : coldRows.length <= 11 ? 16 : 32
  const ubHashTable: UbHashBucket[] = Array.from({ length: ubHashSize }, (_, bucket) => ({
    bucket,
    key: null,
    homeBucket: null,
    probeSteps: 0,
    kind: 'empty',
    slot: null,
  }))
  for (const row of coldRows) {
    const home = ubHashSlot(row, ubHashSize)
    let h = home
    for (let probe = 0; probe < ubHashSize; probe++) {
      if (ubHashTable[h].key === null) {
        const isHit = hitSlotByRow.has(row)
        const isMiss = missSlotByRow.has(row)
        ubHashTable[h] = {
          bucket: h,
          key: row,
          homeBucket: home,
          probeSteps: probe,
          kind: isHit ? 'hit' : isMiss ? 'miss' : 'overflow',
          slot: isHit ? hitSlotByRow.get(row)! : isMiss ? missSlotByRow.get(row)! : null,
        }
        break
      }
      h = (h + 1) % ubHashSize
    }
  }

  return {
    stepIndex,
    decodeStepNum: stepIndex + 1,
    stepTitle,
    queryToken,
    predictedToken: queryToken + 1,
    seqLen,
    residentBlockIds: [...residentBlockSet].sort((a, b) => a - b),
    pinnedTailStartBlock,
    topK: Math.max(topK, selectedTokens.length),
    capacity,
    selectedTokens,
    residentHits,
    hotHits,
    hostMisses,
    overflowTokens,
    evictionCount,
    occupiedBefore: initialHotTags.filter(t => t !== null).length,
    occupiedAfter: finalHotTags.filter(t => t !== null).length,
    initialHotTags,
    finalHotTags,
    initialLruSlots,
    finalLruSlots,
    lruSegmentCounts: {
      untouched: untouched.length,
      refilled: refilled.length,
      hits: hitsInLruOrder.length,
    },
    ubHashEntries,
    ubHashSize,
    ubHashTable,
    hmaPageIds,
    swapEntries,
    tokenStatusMap,
  }
}

/**
 * Chain an arbitrary number of sequential Decode steps (`Decode #1, #2, ...`, unbounded!)
 * starting from an EMPTY Hot cache (`dgi = [-1..-1], lru = [0..C-1]`).
 * At Decode step `i` (0-indexed), Query = `promptTokens + i`, `seqLen = promptTokens + i + 1`,
 * and Resident holds ACTIVE_TAIL_PAGES (=2) sliding tail blocks + any surviving `gpuCopyBlocks`.
 */
export function simulateHotTrajectory(
  promptTokens: number,
  blockSize: number,
  steps: readonly SparseSequenceStep[],
  gpuCopyBlocks: readonly number[] = defaultGpuCopyBlocks(promptTokens, blockSize),
  capacity: number = HOT_DEMO_CAPACITY,
  topK: number = DEFAULT_TOP_K,
): HotStepSimulation[] {
  let currTags: (number | null)[] = Array.from({ length: capacity }, () => null)
  let currLru: number[] = Array.from({ length: capacity }, (_, i) => i)
  const results: HotStepSimulation[] = []
  for (let i = 0; i < steps.length; i++) {
    const queryToken = promptTokens + i
    const seqLen = promptTokens + i + 1
    const { pinnedTailStartBlock, residentBlockSet } = stepResidentBlocks(seqLen, blockSize, gpuCopyBlocks)
    const res = resolveHotStep(
      seqLen,
      blockSize,
      residentBlockSet,
      pinnedTailStartBlock,
      steps[i].tokens,
      capacity,
      currTags,
      currLru,
      i,
      steps[i].title,
      queryToken,
      topK,
    )
    results.push(res)
    currTags = res.finalHotTags
    currLru = res.finalLruSlots
  }
  return results
}

/**
 * Derive the exact HiSparse topology, memory sharing scope, block/token layout,
 * and full `Layers (1..30) x Decode Tokens (1..N)` Hot/LRU execution matrix directly from shared `Config`.
 */
export function buildHiSparseTopology(
  config: Config,
  trajectoryInput?: {
    stepCount?: number
    stepIndex?: number
    layerIndex?: number
    customGroupSteps?: Record<number, SparseSequenceStep[]>
    gpuCopyBlocks?: number[]
  } | null,
): HiSparseTopology {
  const split = config.split
  const promptTokens = safePosInt(config.tokens, 16)
  const dp = safePosInt(split ? config.decodeDP : config.dp, 2)
  const tp = safePosInt(split ? config.decodeTP : config.tp, 2)
  const pcp = split ? 1 : safePosInt(config.pcp, 1)
  // vLLM-Ascend requires P and D kernel block_size to match Decode Host Source page_size
  const blockSize = safePosInt(config.blockSize, 2)
  const numLayers = Math.max(1, Math.min(30, safePosInt(config.hisparseLayers, 8)))
  const indexGroupSize = config.hisparseIndexGroupSize === 1 ? 1 : 4
  const numGroups = Math.ceil(numLayers / indexGroupSize)

  const replicated = kvReplicatedAcrossTp(config.model, tp, safePosInt(config.kvHeads, 1))
  const canShareGeometry = tp > 1 && pcp === 1 && replicated
  const sharedHostInDp = split ? canShareGeometry : canShareGeometry && config.hisparseSharedHost
  const canToggleSharedHost = !split && canShareGeometry

  const ranks = buildRankSlots(tp, pcp, 1, config.model, safePosInt(config.kvHeads, 1), sharedHostInDp)

  const gpuSpareBlocks = Math.min(32, safeNonNegInt(config.hisparseGpuSpareBlocks, 1))
  const promptBlocks = Math.ceil(promptTokens / blockSize)
  const hostPrefixBlocks = Math.min(promptBlocks, safeNonNegInt(config.hisparseHostPrefixBlocks, 0))
  const topK = Math.max(1, Math.min(8, safePosInt(config.hisparseTopK, DEFAULT_TOP_K)))
  const hotCapacity = Math.max(2, Math.min(12, safePosInt(config.hisparseHotCapacity, HOT_DEMO_CAPACITY)))
  const hotPages = Math.max(1, Math.ceil(hotCapacity / blockSize))
  const hotPaddingRows = hotPages * blockSize - hotCapacity

  const gpuCopyBlockIds =
    trajectoryInput?.gpuCopyBlocks !== undefined
      ? trajectoryInput.gpuCopyBlocks
      : Array.from({ length: gpuSpareBlocks }, (_, i) => i)
  const stepCount = Math.max(1, trajectoryInput?.stepCount ?? 5)
  const activeStepIndex = Math.max(0, Math.min(stepCount - 1, trajectoryInput?.stepIndex ?? 0))
  const layerIndex = Math.max(0, Math.min(numLayers - 1, trajectoryInput?.layerIndex ?? 0))
  const groupId = Math.floor(layerIndex / indexGroupSize)
  const leaderLayerIndex = groupId * indexGroupSize
  const layerRole: LayerRole = layerIndex === leaderLayerIndex ? 'leader' : 'follower'

  // Simulate each IndexGroup's independent Hot/LRU trajectory across all `stepCount` Decode tokens
  const customMap = trajectoryInput?.customGroupSteps ?? {}
  const groupSteps: SparseSequenceStep[][] = []
  const groupResults: HotStepSimulation[][] = []
  for (let g = 0; g < numGroups; g++) {
    const raw = customMap[g]
    const gSteps =
      raw && raw.length >= stepCount
        ? raw.slice(0, stepCount)
        : raw && raw.length > 0
          ? [...raw, ...defaultSparseSequence(promptTokens, blockSize, gpuCopyBlockIds, g, stepCount, topK).slice(raw.length)]
          : defaultSparseSequence(promptTokens, blockSize, gpuCopyBlockIds, g, stepCount, topK)
    groupSteps.push(gSteps)
    groupResults.push(simulateHotTrajectory(promptTokens, blockSize, gSteps, gpuCopyBlockIds, hotCapacity, topK))
  }

  const layerRows: LayerRowTrajectory[] = Array.from({ length: numLayers }, (_, l) => {
    const g = Math.floor(l / indexGroupSize)
    const leader = g * indexGroupSize
    return {
      layerIndex: l,
      groupId: g,
      leaderLayerIndex: leader,
      role: l === leader ? 'leader' : 'follower',
      stepResults: groupResults[g],
    }
  })

  const activeGroupSteps = groupSteps[groupId]
  const activeGroupResults = groupResults[groupId]
  const sparseStep = activeGroupResults[activeStepIndex]
  const sparseTrajectory: SparseTrajectoryView = {
    numLayers,
    groupSize: indexGroupSize,
    numGroups,
    steps: activeGroupSteps,
    activeStepIndex,
    activeLayerIndex: layerIndex,
    activeGroupId: groupId,
    leaderLayerIndex,
    stepResults: activeGroupResults,
    layerRows,
  }

  const decodeSeqLen = sparseStep.seqLen
  const totalDecodeBlocks = Math.ceil(decodeSeqLen / blockSize)
  const pinnedTailStartBlock = sparseStep.pinnedTailStartBlock
  const activeTailBlocks = totalDecodeBlocks - pinnedTailStartBlock
  const residentBlockSet = new Set(sparseStep.residentBlockIds)
  const selectedSet = new Set(sparseStep.selectedTokens)
  const refilledSlotSet = new Set(sparseStep.swapEntries.map(e => e.slot))
  const hitRowSet = new Set(sparseStep.hotHits)

  const hotSlots: HotTokenSlot[] = sparseStep.finalHotTags.map((tok, slotIndex) => {
    const prevToken = sparseStep.initialHotTags[slotIndex]
    const status: HotTokenSlot['status'] =
      tok === null
        ? 'empty'
        : refilledSlotSet.has(slotIndex)
          ? 'refilled'
          : hitRowSet.has(tok)
            ? 'hit'
            : 'untouched'
    return { slotIndex, token: tok, prevToken, status }
  })
  const hotTokenSet = new Set(hotSlots.map(s => s.token).filter((t): t is number => t !== null))

  // Prefill geometry: strictly holds Prompt tokens (0 .. promptTokens - 1)
  const prefillDP = safePosInt(config.dp, 2)
  const prefillTP = safePosInt(config.tp, 2)
  const prefillPCP = safePosInt(config.pcp, 1)
  const prefillDCP = safePosInt(config.dcp, 1)
  const prefillBlockSize = blockSize
  const prefillInterleave = safePosInt(config.interleave, 2)
  const prefillEffectiveBlockSize = prefillBlockSize * prefillDCP
  const prefillRanks = buildRankSlots(
    prefillTP,
    prefillPCP,
    prefillDCP,
    config.model,
    safePosInt(config.kvHeads, 1),
    false,
  )
  const rawPrefillShards = buildShardedPhysicalBlocks(
    promptTokens,
    prefillBlockSize,
    prefillDCP,
    prefillInterleave,
  )
  const prefillBlocksByDcpRank = rawPrefillShards.map(blocks =>
    blocks.map(block => ({
      ...block,
      slots: block.slots.map(slot => ({
        ...slot,
        selected: slot.token !== null && selectedSet.has(slot.token),
        resolution: slot.token !== null ? (sparseStep.tokenStatusMap[slot.token] ?? 'unselected') : undefined,
      })),
    })),
  )

  // Decode / Colocated continuous blocks (0 .. decodeSeqLen - 1)
  const indexerBlocks: MemoryBlock[] = []
  const residentBlocks: MemoryBlock[] = []
  const hostBlocks: MemoryBlock[] = []
  const allOnDevice = totalDecodeBlocks > 0 && residentBlockSet.size >= totalDecodeBlocks

  for (let b = 0; b < totalDecodeBlocks; b++) {
    const isPinned = b >= pinnedTailStartBlock
    const isGpuCopy = !isPinned && residentBlockSet.has(b)
    const isResident = isPinned || isGpuCopy
    const isPrefixHit = b < hostPrefixBlocks
    const isRevivedCopy = isGpuCopy && isPrefixHit
    const resState: ResidentBlockState = isPinned ? 'pinned' : isGpuCopy ? 'gpu_copy' : 'released'
    const idxSlots: BlockSlot[] = []
    const resSlots: BlockSlot[] = []
    const hstSlots: BlockSlot[] = []
    for (let off = 0; off < blockSize; off++) {
      const pos = b * blockSize + off
      const tok = pos < decodeSeqLen ? pos : null
      const sel = tok !== null && selectedSet.has(tok)
      const isNew = tok === sparseStep.queryToken
      const resStatus: TokenSparseStatus | undefined =
        tok !== null ? (sparseStep.tokenStatusMap[tok] ?? 'unselected') : undefined
      idxSlots.push({ token: tok, selected: sel, isNewDecodeToken: isNew, resolution: resStatus })
      resSlots.push({
        token: isResident ? tok : null,
        selected: isResident && sel,
        isNewDecodeToken: isResident && isNew,
        resolution: isResident ? resStatus : undefined,
      })
      hstSlots.push({
        token: tok,
        inHot: tok !== null && hotTokenSet.has(tok),
        inResident: tok !== null && isResident,
        isNewDecodeToken: isNew,
        selected: sel,
        resolution: resStatus,
      })
    }
    indexerBlocks.push({ blockId: b, state: 'active', isPrefixHit, slots: idxSlots })
    residentBlocks.push({ blockId: b, state: resState, isPrefixHit, isRevivedCopy, slots: resSlots })
    hostBlocks.push({ blockId: b, state: 'active', isPrefixHit, slots: hstSlots })
  }

  return {
    split,
    model: config.model,
    pdTransport: config.layerwise ? 'push' : 'pull',
    hasExternalStore: config.kvPool,
    numTokens: promptTokens,
    decodeSeqLen,
    numLayers,
    indexGroupSize,
    layerRole,
    layerIndex,
    groupId,
    leaderLayerIndex,
    gpuCopyBlockIds: sparseStep.residentBlockIds.filter(b => b < pinnedTailStartBlock),
    gpuSpareBlocks,
    hostPrefixBlocks,
    topK,
    hotCapacity,
    hotPaddingRows,
    allOnDevice,
    prefillDP,
    prefillTP,
    prefillPCP,
    prefillDCP,
    prefillBlockSize,
    prefillInterleave,
    prefillEffectiveBlockSize,
    prefillRanks,
    prefillBlocksByDcpRank,
    dp,
    tp,
    pcp,
    blockSize,
    ranks,
    indexerBlocks,
    residentBlocks,
    hotSlots,
    hostBlocks,
    activeTailBlocks,
    sparseStep,
    sparseTrajectory,
    sharedHostInDp,
    canToggleSharedHost,
  }
}

export function buildDiagramNodeMap(topo: HiSparseTopology): Record<DiagramNodeId, DiagramNodeInfo> {
  const isPush = topo.pdTransport === 'push'
  return {
    prefill_kv: {
      id: 'prefill_kv',
      name: 'Prefill NPU KV',
      scopeBadge: 'Prefill 每卡 HBM · 不跨 DP',
      granularityBadge:
        topo.prefillDCP > 1
          ? `Physical Block = ${topo.prefillBlockSize}（Logical Block = ${topo.prefillEffectiveBlockSize}）`
          : `Physical Block = ${topo.prefillBlockSize}`,
      shortDesc: 'Prefill 端不开 HiSparse，按物理 Block 存放本卡分到的 Token（DCP > 1 时按 interleave 交错分片）。',
      where: `Prefill DP 0..DP ${topo.prefillDP - 1} 各 NPU HBM`,
      owner: `FullAttentionManager 按 Block 分配（单卡块大小 ${topo.prefillBlockSize}，interleave=${topo.prefillInterleave}）`,
      detail: isPush
        ? 'Push 模式要求 P 端 Eager、DCP=1、TP 与 D 端对齐，每算完一层即推送。'
        : 'Pull 模式允许 P 端开 DCP > 1 或 QSA，拉取进 Decode Host 后拼回连续全量 Host Block。',
      sourceFiles: ['vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py'],
    },
    memfabric_link: {
      id: 'memfabric_link',
      name: isPush ? 'MemFabric Layerwise Push' : 'MemFabric Pull',
      scopeBadge: 'P → D 跨节点互联',
      granularityBadge: `Kernel Page 粒度（P / D block_size = ${topo.blockSize} 必须相等）`,
      shortDesc: isPush
        ? '逐层把 Main KV 按 Kernel Page 写进 Decode Host，Indexer KV 写进全部 Decode NPU。'
        : 'Decode 拉取 Prefill 各 DCP 分片的 Kernel Page 到 Decode Host 并重组回连续行。',
      where: 'Prefill ↔ Decode RDMA / SDMA / URMA',
      owner: isPush ? 'P 端 _MemFabricPushWorker' : 'D 端 _HiSparsePullThread',
      detail: 'P 与 D 的 kernel block_size 必须等于 Decode Host Source page_size（pull_worker.py:856 / push_worker.py:881 / hisparse_pd.py:505）；仅 HMA 多组对齐后的 manager block（kernel_block_size × scale）允许两端 scale 不同。',
      sourceFiles: [
        'vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py',
        'vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py',
      ],
    },
    npu_indexer: {
      id: 'npu_indexer',
      name: 'NPU Indexer KV',
      scopeBadge: '每卡 HBM 独有 · 不跨 DP',
      granularityBadge: `Block 粒度（B = ${topo.blockSize}）· 全量常驻`,
      shortDesc: '普通前缀可缓存的 GPU Block 组，全量历史所有 Block 常驻 NPU HBM，每步 Decode 用它算 Top-K。',
      where: topo.split ? 'Decode 每张 NPU 卡的 HBM' : '每张 NPU 卡的 HBM',
      owner: 'FullAttentionManager（KVCacheGroupRole.HISPARSE_INDEXER），HiSparse 不卸载 Indexer',
      detail: '多组 HMA 布局下 1 个 Manager Block 可打包多个 Kernel Page（block_size_scale ≥ 1），在 binding.py 中展开给 Indexer 内核。',
      sourceFiles: ['vllm_ascend/hisparse/binding.py', 'vllm/v1/hisparse/layout.py'],
    },
    npu_resident: {
      id: 'npu_resident',
      name: 'NPU Resident KV',
      scopeBadge: '每卡 HBM 独有 · 不跨 DP',
      granularityBadge: `Device Block（B = ${topo.blockSize}）· 尾页强 Pin + 存活 GPU Copy`,
      shortDesc: '并非只有最后一个块：Decode 稳态强制 Pin 住最后 ACTIVE_TAIL_PAGES=2 个活跃尾页，且任意已 unpin 但未被驱逐（或 revive/promote）的前序块同样留在 Resident 直接可读。',
      where: '每张 NPU 卡的 HBM（Host 层的整页写回缓存）',
      owner: 'HiSparseCoordinator + HiSparseDeviceManager（HBM 空闲 ≥ watermark 时可全量/部分常驻；按 tail-first unpin，被 BlockPool 驱逐才置 null）',
      detail: '由调度器按 HBM 水位与 BlockPool 驱逐自动管理：尾部 ACTIVE_TAIL_PAGES=2 块硬 Pin 不可驱逐；前序块写回后按 tail-first unpin，靠前共享前缀（如 Block 0）最晚被驱逐，在被覆盖前仍留在 resident_block_table 直接可读。',
      sourceFiles: ['vllm/v1/hisparse/coordinator.py', 'vllm/v1/hisparse/types.py'],
    },
    npu_hot: {
      id: 'npu_hot',
      name: 'NPU Hot KV',
      scopeBadge: '每卡 HBM 独有 · 不跨 DP',
      granularityBadge: 'Token 行粒度（Tag / LRU）· 不分逻辑块',
      shortDesc: '内容完全按单 Token 槽管理、不分逻辑 Block：每个槽存放 Top-K 从不同 Host Block 拉回的离散历史 Token。',
      where: '每张 NPU 卡的 HBM（每请求固定配额 device_buffer_size 行）',
      owner: 'HiSparseHotManager 借固定块配额 + HiSparseRuntime 维护 device_global_indices / lru_slots',
      detail: '虽然底层按 ceil(device_buffer_size / block_size) 向 HMA 借物理空间，但运行时逻辑完全是扁平的 Token 行数组，由 AscendC Resolver 按单 Token 做命中与 LRU 替换。',
      sourceFiles: ['vllm/v1/core/single_type_kv_cache_manager.py', 'vllm_ascend/hisparse/cache_ops.py'],
    },
    host_source: {
      id: 'host_source',
      name: topo.sharedHostInDp ? 'Shared Host DRAM' : 'Private Host DRAM',
      scopeBadge: topo.sharedHostInDp ? '单 DP 内 TP 共池 · 不支持跨 DP 共池' : '单卡私有 · 不支持跨 DP 共池',
      granularityBadge: `Host Block / Kernel Page（B = ${topo.blockSize}）· 按块分配 / 按 Token 读`,
      shortDesc: topo.sharedHostInDp
        ? '仅在单个 DP 副本内由 TP 0 分配并写、全 TP 通过 DVA 按 Token 行直读；不同 DP 副本各自独立分配 host_pool_gib。'
        : '独立 CPU BlockPool 按 Host Block 存全量连续历史；每张卡各自私有映射，Decode 时按 Token 行稀疏拉取到 Hot。',
      where: topo.sharedHostInDp ? '位于每个 DP 副本内部（group = get_tp_group()）' : '每张 NPU 卡对应一份独立 pinned Host DRAM',
      owner: 'HiSparseHostManager（host_resident=True）+ AscendHiSparseOffloadManager',
      detail: '配置项：PD 分离下 MemFabric 自动启用单 DP 内 TP 共池；混部需在 HiSparseConnector 配 transfer_backend="memfabric"。不支持 Decode 节点跨 DP 共池（按 dp_index 严格隔离）。',
      sourceFiles: ['vllm/v1/hisparse/runtime.py', 'vllm_ascend/hisparse/host_pool.py'],
    },
    ascend_store: {
      id: 'ascend_store',
      name: 'AscendStore 全局共池',
      scopeBadge: '最外层 · 跨实例 / 跨 DP 全局共池',
      granularityBadge: `整块同步（Block = ${topo.blockSize}）· 不支持 use_layerwise / store_tp_size`,
      shortDesc: topo.split
        ? '全局池放最外层：Prefill 双向读写前缀；Decode（HiSparse）仅单向贡献闲置 Host DRAM 容量，禁止读写 KV。'
        : '全局池放最外层：跨所有混部 DP 副本整块读写 Host Source + NPU Indexer（MemCache / Mooncake Store）。',
      where: '集群外层共享存储池（同一 MetaService / mooncake_master）',
      owner: topo.split
        ? 'Prefill: AscendStore(enable_lookup=true) · Decode: DECODE_CAPACITY(enable_lookup=false, save_decode_cache=false)'
        : 'HiSparseStoreMode.COLOCATED（kv_role=kv_both, load_async=true, use_layerwise=false）',
      detail: '支持：混部全 DP 全局读写、PD 分离 Prefill 读写 + Decode 仅贡献容量。不支持：HiSparse Decode 读写全局池、Decode 节点内跨 DP 共享读写池、store_tp_size 跨 TP 共池、use_layerwise=true、yuanrong 与 mooncake_memfabric。',
      sourceFiles: [
        'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/cache_config.py',
        'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/layout.py',
        'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/shared_transfer.py',
      ],
    },
  }
}

export function buildCoreFlows(topo: HiSparseTopology): CoreFlow[] {
  const isPD = topo.split
  const isPush = topo.pdTransport === 'push'

  const prefillSteps: CoreFlowStep[] = isPD
    ? [
        {
          id: 'pd-p1',
          index: 1,
          title: 'Prefill 常规计算 KV',
          actor: 'Prefill NPU',
          summary: 'P 端不开 HiSparse，按物理 Block 算出 Main KV 和 Indexer KV 留在 P 端显存。',
          dataFlow: 'Prompt → Prefill NPU Physical Blocks (Main KV + Indexer)',
          ops: ['普通 SFA / QSA Prefill'],
          advancedNote: isPush
            ? 'Push 要求 P 端 Eager、DCP=1、TP 对齐；每算完一层就推送。'
            : 'Pull 支持 P 端开 DCP>1 或 QSA，整请求算完后由 D 端拉取。',
          highlightIds: ['prefill_kv'],
        },
        {
          id: 'pd-p2',
          index: 2,
          title: isPush ? 'Main KV 逐层直写 Decode Host' : 'D 端拉取 Main KV 至 Decode Host',
          actor: 'MemFabric',
          summary: isPush
            ? '逐层 RDMA WRITE 把 Kernel Page 写进 Decode Host DRAM（共享池下只写 TP 0 一份）。'
            : 'RDMA READ 汇总 P 端各 DCP 分片到 Decode Host DRAM，拼回连续 Host Blocks。',
          dataFlow: topo.sharedHostInDp
            ? 'Prefill Main KV ══▶ Decode Shared Host Blocks (TP 0)'
            : 'Prefill Main KV ══▶ Decode Private Host Blocks',
          ops: isPush ? ['_MemFabricPushWorker', '_WriteAddresses'] : ['_HiSparsePullThread', '_reorder_host_pages'],
          advancedNote: '导入后 Decode 仅保留最后一个尾页在 Resident，其余历史页只占 Host DRAM。',
          highlightIds: ['prefill_kv', 'memfabric_link', 'host_source'],
        },
        {
          id: 'pd-p3',
          index: 3,
          title: 'Indexer KV 写入 Decode NPU',
          actor: 'MemFabric → Decode',
          summary: '轻量 Indexer Blocks 直接写入目标 DP 副本内所有 Decode NPU 的 HBM。',
          dataFlow: 'Prefill Indexer Blocks ══▶ Decode 全 TP 卡 NPU Indexer',
          ops: ['_indexer_write_addresses'],
          advancedNote: '自动转换 Key-Only / Packed / Split Key-Scale 5 种布局。',
          highlightIds: ['memfabric_link', 'npu_indexer'],
        },
      ]
    : [
        {
          id: 'col-p1',
          index: 1,
          title: '新 KV 打包写 Resident',
          actor: 'Compute',
          summary: '算出本 Chunk KV 与 Indexer，按块写入 NPU Resident Device Blocks。',
          dataFlow: 'Prompt Chunk → NPU Resident Blocks + Indexer Blocks',
          ops: ['scatter_packed_kv_kernel'],
          advancedNote: 'C8 打包 656B/行；PCP>1 时先 all_gather 再写入。',
          highlightIds: ['npu_resident', 'npu_indexer'],
        },
        {
          id: 'col-p2',
          index: 2,
          title: 'Prefill 注意力',
          actor: 'Compute',
          summary: '历史全在 Resident 时走 C8 零拷贝分页；否则经 Staging 拼装 Resident + Host。',
          dataFlow: 'Resident (+ Mapped Host) → Attention Output',
          ops: ['scatter_min_representatives', 'gather_resident_rows_kernel', 'gather_rows_kernel'],
          advancedNote: '_c8_resident_prefill_view 按子页对齐直接读取，免拷贝。',
          highlightIds: ['npu_resident', 'host_source'],
        },
        {
          id: 'col-p3',
          index: 3,
          title: '异步 D2H 镜像到 Host',
          actor: 'DMA',
          summary: '后台 DMA 将 Resident 新块异步拷贝到 Host Blocks，同步后早期 Resident 块可释放为 null。',
          dataFlow: 'NPU Resident Blocks ──DMA D2H──▶ Host DRAM Blocks',
          ops: ['swap_blocks_batch'],
          advancedNote: 'eager_host_mirror=true；开 AscendStore 时同步整块写入跨 DP 池。',
          highlightIds: ['npu_resident', 'host_source'],
        },
      ]

  const decodeSteps: CoreFlowStep[] = [
    {
      id: 'dec-1',
      index: 1,
      title: 'Indexer 选 Top-K',
      actor: 'Compute',
      summary: '用当前 Query 对常驻 NPU 的全部 Indexer Blocks 打分，选出离散的 Top-K Token 编号。',
      dataFlow: 'Query × NPU Indexer Blocks → logical_topk (Token IDs)',
      ops: ['SFA / QSA Indexer'],
      advancedNote: '1 Leader + 3 Followers 共享同一份 Top-K，只在 Leader 打分。',
      highlightIds: ['npu_indexer'],
    },
    {
      id: 'dec-2',
      index: 2,
      title: 'Resolver 裁决与 LRU 规划',
      actor: 'Compute',
      summary: '在 NPU 上先查 Resident 块表，再查 Hot Token Tag 表，缺失的 Token 按 LRU 分配 Hot 槽位。',
      dataFlow: 'logical_topk → Resident 命中 / Hot 槽命中 / Host 行缺失',
      ops: ['hisparse_resolve_residency(.c8)'],
      advancedNote: '无 CPU 同步，兼容 FULL ACL Graph；投机解码保护同请求 Query 并集。',
      highlightIds: ['npu_hot', 'npu_resident'],
    },
    {
      id: 'dec-3',
      index: 3,
      title: '按 Token 行回填 + 注意力计算',
      actor: 'Compute ‖ Copy',
      summary: 'Leader 用 C8 Overlap 边从 Host 按 Token 行读缺失项边算 Attention；Follower 异步预取进 Hot 槽。',
      dataFlow: 'Host（离散 Token 行）──H2D──▶ Hot 槽 + Resident 尾页 → Attention',
      ops: ['npu_fused_sparse_attention_overlap.c8', 'gather_rows_kernel'],
      advancedNote: 'A3 Follower 走 AIV gather；A5 FULL Graph 走 URMA 独立流预取。',
      highlightIds: ['host_source', 'npu_hot', 'npu_resident'],
    },
    {
      id: 'dec-4',
      index: 4,
      title: topo.sharedHostInDp ? '新 Token 写尾页 → TP 0 镜像 + 广播' : '新 Token 写尾页 → 异步镜像',
      actor: 'Compute → DMA',
      summary: topo.sharedHostInDp
        ? '各 TP 卡新 Token 写 Resident 尾页；仅 TP 0 异步 D2H 写回 Shared Host 并广播同步。'
        : '新 Token 写入 Resident 尾页，异步 D2H Mirror 到本卡 Host 并清理过期 Hot Tag。',
      dataFlow: topo.sharedHostInDp
        ? '新 Token → Resident 尾页 ──(TP 0 D2H)──▶ Shared Host + Broadcast'
        : '新 Token → Resident 尾页 ──DMA D2H──▶ Private Host',
      ops: ['scatter_packed_kv_kernel', 'swap_blocks_batch', 'invalidate_written_slots'],
      advancedNote: '投机解码时 HostMirrorConnector 把 Target D2H 与 Draft 计算重叠。',
      highlightIds: ['npu_resident', 'host_source'],
    },
  ]

  return [
    { id: 'prefill', title: 'Prefill 流程', steps: prefillSteps },
    { id: 'decode', title: 'Decode 主链路', steps: decodeSteps },
  ]
}

export function buildOperatorCards(topo: HiSparseTopology): OperatorCard[] {
  const isPD = topo.split
  const isPush = topo.pdTransport === 'push'

  return [
    {
      id: 'hisparse_resolve_residency',
      stepTag: '驻留裁决',
      shortName: 'hisparse_resolve_residency',
      name: 'torch.ops._C_ascend.hisparse_resolve_residency(.c8)',
      kind: 'AscendC',
      tier: 'core',
      oneLiner: '在 NPU 上判定 Top-K 命中 Resident 块 / Hot 槽还是缺失，并按 Token 规划 LRU 替换。',
      active: true,
      detail: '设备侧完成 Request-Union 保护、LRU 驱逐与紧凑 swap 列表 / overlap_plan 生成，零 CPU 同步。',
      sourcePath: 'vllm_ascend/hisparse/cache_ops.py',
    },
    {
      id: 'npu_fused_sparse_attention_overlap_c8',
      stepTag: '通算融合',
      shortName: 'npu_fused_sparse_attention_overlap.c8',
      name: 'torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8',
      kind: 'AscendC',
      tier: 'core',
      oneLiner: '算 C8 稀疏 Attention 的同时从映射 Host 读取缺失 Token 行并填进 Hot。',
      active: topo.pcp === 1,
      detail: '依赖 hisparse_mapped_host_view 暴露的 DVA 视图，隐藏 Host 读取延迟；PCP > 1 时退回普通量化 SFA。',
      sourcePath: 'vllm_ascend/attention/sfa_hisparse.py',
    },
    {
      id: 'gather_rows_kernel',
      stepTag: 'Host → Hot',
      shortName: 'gather_rows_kernel',
      name: 'gather_rows_kernel (Compact / Masked / Prefill)',
      kind: 'Triton',
      tier: 'core',
      oneLiner: 'NPU AIV 从映射 Host 地址按 Token 行号稀疏拉取缺失 KV 到 Hot / Staging。',
      active: true,
      detail: 'Decode 紧凑模式启用 PARALLEL_COLUMNS=min(topk,128) 并行拉取。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'scatter_packed_kv_kernel',
      stepTag: '写入 Resident',
      shortName: 'scatter_packed_kv_kernel',
      name: 'scatter_packed_kv_kernel',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '将新算出的 KV 打包按 slot_mapping 写入 NPU Resident 尾页块。',
      active: true,
      detail: '显式处理 HMA 块间 stride，忽略 padding 负槽位。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'swap_blocks_batch',
      stepTag: 'Resident → Host',
      shortName: 'swap_blocks_batch',
      name: 'torch.ops._C_ascend.swap_blocks_batch',
      kind: 'ACL DMA',
      tier: 'core',
      oneLiner: '批量异步 DMA：把 Resident 新写的 KV 镜像（D2H）到 Host DRAM。',
      active: true,
      detail: 'direction=1 为 D2H Mirror，单批上限 2047 自动分片提交。',
      sourcePath: 'vllm_ascend/hisparse/backend.py',
    },
    {
      id: 'invalidation_kernels',
      stepTag: '防脏读失效',
      shortName: 'invalidate_written_slots / recycled',
      name: 'invalidate_written_slots & RecycledGroupInvalidator',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '槽位覆写或 Block 回收时，把 Hot Tag 表里的过期条目置 -1。',
      active: true,
      detail: '写槽：A3 batched / A5 自适应 sort；回收块：range / groups / flags 三路派发。',
      sourcePath: 'vllm_ascend/hisparse/recycled_invalidate.py',
    },
    {
      id: 'prefill_staging_kernels',
      stepTag: '混部 Prefill',
      shortName: 'scatter_min + gather_resident',
      name: 'scatter_min_representatives & gather_resident_rows_kernel',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '混部跨 Chunk Prefill 时选代表页并把 Resident + Host 拼进 Staging。',
      active: !isPD,
      detail: '全驻留时走 _c8_resident_prefill_view 零拷贝快路径。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'pd_memfabric_transfer',
      stepTag: 'PD 跨节点',
      shortName: isPush ? '_MemFabricPushWorker' : '_HiSparsePullThread',
      name: isPush ? '_MemFabricPushWorker (Layerwise Push)' : '_HiSparsePullThread (MemFabric Pull)',
      kind: 'MemFabric',
      tier: 'core',
      oneLiner: isPush
        ? '逐层将 P 端 Main KV 按 Kernel Page 写入 Decode Host，Indexer 写入全 D NPU。'
        : 'Decode 端拉取 P 端各 DCP 分片到 Host（必要时 CPU 重排）并拉取 Indexer。',
      active: isPD,
      detail: 'A3 走 SDMA/RDMA，A5 走 device_urma；通过握手对齐页布局。',
      sourcePath: 'vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py',
    },

    // Advanced
    {
      id: 'urma_prefetch_pair',
      stepTag: 'A5 URMA',
      shortName: 'build_urma_descriptors + arena.sparse_copy',
      name: 'build_urma_descriptors (Triton) + arena.sparse_copy (URMA)',
      kind: 'MemFabric',
      tier: 'advanced',
      oneLiner: 'A5 FULL Graph 专属：构造 64B 对齐描述包，独立流异步预取 3 个 Follower。',
      active: true,
      detail: 'descriptor_bank [3, aligned_stride] 跨组复用，释放 AIV 算力。',
      sourcePath: 'vllm_ascend/hisparse/urma_prefetch.py',
    },
    {
      id: 'non_overlap_attns',
      stepTag: '备用注意力',
      shortName: 'npu_kv_quant_sfa / pack + npu_sfa / QSA',
      name: 'npu_kv_quant_sparse_flash_attention_vllm / pack_attention_rows_kernel / QSA FIA',
      kind: 'AscendC',
      tier: 'advanced',
      oneLiner: '非 C8 Overlap 场景（PCP>1、Prefill、BF16、QSA）的稀疏注意力算子。',
      active: true,
      detail: '按模型与量化类型自动分派至 TND / PA_BSND / BNSD 注意力内核。',
      sourcePath: 'vllm_ascend/attention/sfa_hisparse.py',
    },
    {
      id: 'host_pool_registration',
      stepTag: 'Host 映射',
      shortName: 'MemFabricSharedHostRegion / aclrtHostRegister',
      name: 'MemFabricSharedHostRegion & MappedHostTensor',
      kind: 'ACL DMA',
      tier: 'advanced',
      oneLiner: 'Host 内存注册与 DVA 映射：实现同 DP 内 TP 共享或单卡私有映射。',
      active: true,
      detail: '共享池严格绑定 group = get_tp_group()，DP 间完全隔离。',
      sourcePath: 'vllm_ascend/hisparse/host_pool.py',
    },
    {
      id: 'ascendstore_bridge',
      stepTag: '跨 DP 池',
      shortName: 'plan_hisparse_store_views',
      name: 'plan_hisparse_store_views (AscendStore Bridge)',
      kind: 'MemFabric',
      tier: 'advanced',
      oneLiner: '把 Host Source 与 Indexer 按块桥接给 AscendStore，实现跨 DP 前缀共享或 Decode 容量贡献。',
      active: topo.hasExternalStore,
      detail: '混部为 COLOCATED 整块复用，PD 分离 Decode 为 DECODE_CAPACITY。',
      sourcePath: 'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/layout.py',
    },
  ]
}

export function simulateResidencyStep(input: ResidencySimInput): ResidencySimResult {
  const residentSet = new Set(input.residentTokens)

  const unionTokens: number[] = []
  const unionSet = new Set<number>()
  for (const row of input.queryTopK) {
    for (const tok of row) {
      if (!unionSet.has(tok)) {
        unionSet.add(tok)
        unionTokens.push(tok)
      }
    }
  }

  const protectedHotSlots: number[] = []
  const hotTokenToSlot = new Map<number, number>()
  input.initialHotSlots.forEach((tok, idx) => {
    if (tok !== null) {
      hotTokenToSlot.set(tok, idx)
      if (unionSet.has(tok) && !residentSet.has(tok)) {
        protectedHotSlots.push(idx)
      }
    }
  })
  const protectedSet = new Set(protectedHotSlots)

  const emptyCandidates: number[] = []
  const lruCandidates: number[] = []
  for (let idx = input.initialHotSlots.length - 1; idx >= 0; idx--) {
    if (input.initialHotSlots[idx] === null) {
      emptyCandidates.push(idx)
    } else if (!protectedSet.has(idx)) {
      lruCandidates.push(idx)
    }
  }
  const victimQueue = [...emptyCandidates, ...lruCandidates]

  const finalHotSlots = input.initialHotSlots.slice()
  const resolutions: TokenResolution[] = []
  const compactSwapList: { hostRow: number; hotSlot: number; evictedToken: number | null }[] = []

  let residentHits = 0
  let hotHits = 0
  let hostMisses = 0
  let overflowCount = 0

  for (const tok of unionTokens) {
    if (residentSet.has(tok)) {
      residentHits++
      const resIdx = input.residentTokens.indexOf(tok)
      resolutions.push({ token: tok, status: 'resident_hit', locationLabel: `Res[${resIdx}]`, evictedToken: null })
    } else if (hotTokenToSlot.has(tok)) {
      hotHits++
      const slot = hotTokenToSlot.get(tok)!
      resolutions.push({ token: tok, status: 'hot_hit', locationLabel: `Hot[${slot}]`, evictedToken: null })
    } else {
      hostMisses++
      const victim = victimQueue.shift()
      if (victim === undefined) {
        overflowCount++
        resolutions.push({ token: tok, status: 'host_miss', locationLabel: 'Hot 已满', evictedToken: null })
      } else {
        const evictedToken = finalHotSlots[victim]
        finalHotSlots[victim] = tok
        compactSwapList.push({ hostRow: tok, hotSlot: victim, evictedToken })
        resolutions.push({ token: tok, status: 'host_miss', locationLabel: `Host→Hot[${victim}]`, evictedToken })
      }
    }
  }

  return {
    unionTokens,
    protectedHotSlots,
    resolutions,
    compactSwapList,
    finalHotSlots,
    hitStats: { residentHits, hotHits, hostMisses, totalUnique: unionTokens.length },
    overflowCount,
  }
}
