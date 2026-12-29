/**
 * Pure KV Cache Pooling (AscendStoreConnector · MemCache backend) model matching vllm-ascend's
 * `pool_worker.py`, `kv_transfer.py`, `backend/memcache_backend.py`, `backend/layerwise_keys.py`,
 * and `layerwise/planes/gva.py`.
 * Zero DOM dependencies so it can be unit-tested directly in Node.
 */
import {
  cachePosition,
  copiesPerKV,
  countInRange,
  kvCopiesInTP,
  limits,
  rankLayout,
  stages,
  validate,
  type Config,
  type Rank,
  type Stage,
} from '../core/layout.ts'
import { sequence } from '../format.ts'

export interface PoolWriteSharding {
  shardRank: number
  shardSize: number
  blockSpan: number
}

export type MemcacheKeyMode = 'bulk-pool-key' | 'gva-single' | 'gva-shared-dcp' | 'gva-stacked-cp-v3'

export type KeySegmentKind = 'model' | 'dcp' | 'head' | 'layout' | 'meta' | 'hash' | 'layer'

export interface KeySegment {
  kind: KeySegmentKind
  text: string
}

export interface MemcacheBlockEntry {
  /** Logical block index (0-based) */
  blockIdx: number
  /** Logical block token range [blockStart, blockEnd] (inclusive, clamped to prefill) */
  blockStart: number
  blockEnd: number
  /** Token positions belonging to this shard within this logical block */
  positions: number[]
  /** Decode context parallel shard index (0 when dcp=1) */
  dcpRank: number
  /** KV head group index (`Math.floor(writer.t / put_step)`) */
  headOrTpRank: number
  /** Duty writer rank for this `(blockIdx, dcpRank, headOrTpRank)` */
  writer: Rank
  /** Reader rank(s) in readerStage loading these positions */
  readers: Rank[]
  /** Structured key segments for syntax-colored rendering */
  segments: KeySegment[]
  /** Exact wire key string */
  key: string
  /** Compact byte-layout / layer badge */
  offsetBadge: string
  /** Detailed MemCache value layout note */
  valueNote: string
  /** True when multiple dcp_ranks share this exact MemCache key via 2MB-aligned GVA offsets */
  sharedAcrossDcp: boolean
}

export interface PoolStoreSummary {
  putStep: number
  kvGroups: number
  hbmCopies: number
  pDcp: number
  dDcp: number | null
  dcpMismatch: boolean
  tpMismatch: boolean
  mode: MemcacheKeyMode
  modeTitle: string
  keyTemplate: string
  objectLayoutNote: string
  dedupBadge: string
  shardingBadge: string
  keySpec: string
}

/**
 * Number of TP ranks sharing identical KV heads (`put_step` in `pool_worker.py`).
 * - MLA / MQA (`kvHeads = 1`): `put_step = tp` (all TP ranks share one Pool key `head_or_tp_rank = 0`)
 * - GQA (`1 < kvHeads < tp`): `put_step = tp / kvHeads`
 * - MHA (`kvHeads >= tp`): `put_step = 1` (each TP rank writes its own head shard)
 */
export function poolPutStep(s: Stage): number {
  return kvCopiesInTP(s)
}

/** Distinct `head_or_tp_rank` key groups stored in the pool per logical block. */
export function poolKeyHeadGroups(s: Stage): number {
  return Math.max(1, Math.round(s.tp / poolPutStep(s)))
}

/** Physical per-rank KV cache block size (`cache_config.block_size`). */
export function stageBlockSize(s: Stage): number {
  return Math.max(1, s.blockSize || s.interleave)
}

/**
 * Effective logical KV block span (`resolve_dcp_kv_block_size` in vLLM):
 * - DCP-sharded group (`dcp > 1`): `block_size × dcp_size`
 * - Non-DCP group (`dcp == 1`): `block_size`
 */
export function poolBlockSpan(s: Stage): number {
  const bs = stageBlockSize(s)
  return s.dcp > 1 ? s.dcp * bs : bs
}

/** Display model name used as key prefix in MemCache examples. */
export function poolModelName(s: Stage): string {
  return s.model === 'mla' ? 'DeepSeek-V3' : `Model-${s.model.toUpperCase()}`
}

/**
 * Exact MemCache backend key mode matching `vllm-ascend`:
 * - `use_layerwise=False`: `PoolKey` (`KVPoolWorker` + `MemcacheBackend.put` / `batch_put_from_layers`)
 * - `use_layerwise=True` + stacked `pcp > 1 && dcp > 1`: `MemcacheBackend.bind_layerwise_keys`
 *   with `memcache-cp-v3` isolated per-shard GVA keys (`layer_byte_offset = 0`)
 * - `use_layerwise=True` + standalone `pcp === 1 && dcp > 1 && put_step > 1`:
 *   shared GVA object across all `dcp_rank` shards at `dcp_rank * 2MB_align`
 * - `use_layerwise=True` otherwise (`dcp === 1` or `put_step === 1`):
 *   single-shard GVA object per `(block_hash, head_or_tp_rank)` at `layer_byte_offset = 0`
 */
export function memcacheKeyMode(s: Stage, layerwise: boolean): MemcacheKeyMode {
  if (!layerwise) return 'bulk-pool-key'
  if (s.pcp > 1 && s.dcp > 1) return 'gva-stacked-cp-v3'
  if (s.pcp === 1 && s.dcp > 1 && poolPutStep(s) > 1) return 'gva-shared-dcp'
  return 'gva-single'
}

/**
 * Exact write-sharding rule from `KVCacheStoreSendingThread.block_write_sharding` & `dcp_write_layout`:
 * - With `dcp > 1` and `put_step == tp` (MLA/MQA): block ownership rotates across the
 *   `(tp * pcp) / dcp` DCP replica groups so every `@dcp:{dcp_rank}` key has exactly ONE writer.
 * - With `dcp == 1`: blocks rotate across `pcp * put_step` replicas within each KV head group.
 */
export function poolWriteSharding(s: Stage, r: Rank): PoolWriteSharding {
  const putStep = poolPutStep(s)
  const blockSpan = poolBlockSpan(s)
  if (s.dcp > 1) {
    if (putStep === s.tp) {
      const groups = (s.tp * s.pcp) / s.dcp
      return { shardRank: r.group, shardSize: groups, blockSpan }
    }
    return { shardRank: 0, shardSize: 1, blockSpan }
  }
  const shardRank = r.p * putStep + (r.t % putStep)
  const shardSize = s.pcp * putStep
  return { shardRank, shardSize, blockSpan }
}

/**
 * Exact writer election from `LayerwiseKVPoolWorker._is_layerwise_save_leader`
 * and `_layerwise_save_mask` (MemCache GVA layerwise path).
 */
export function isLayerwiseSaveLeader(s: Stage, r: Rank, blockIdx: number): boolean {
  const putStep = poolPutStep(s)
  if (s.pcp > 1 && s.dcp > 1) {
    if (s.dcp === s.pcp) return r.t % putStep === r.shard % putStep
    if (s.dcp === s.pcp * s.tp) return true
    return r.t % putStep === r.shard % putStep
  }
  if (s.dcp <= 1) {
    if (s.pcp > 1) {
      const writerCount = s.pcp * putStep
      const writerRank = r.p * putStep + (r.t % putStep)
      return blockIdx % writerCount === writerRank
    }
    return r.t % putStep === 0
  }
  // Standalone PCP=1, DCP>1: elect minimum TP peer holding this (head, dcp_rank)
  const head = Math.floor(r.t / putStep)
  const startT = head * putStep
  const endT = startT + putStep
  let minPeer = -1
  for (let t = startT; t < endT; t++) {
    if (t % s.dcp === r.shard) {
      minPeer = t
      break
    }
  }
  return minPeer < 0 ? true : r.t === minPeer
}

/**
 * Duty writer rank(s) in stage `s` that PUT position `pos` into the shared KV Pool Store.
 * Returns exactly `poolKeyHeadGroups(s)` writers (1 per distinct KV head group) with zero duplicate writes.
 */
export function poolWritersAt(s: Stage, pos: number, layerwise = false): Rank[] {
  if (pos < 0 || pos >= s.plan.prefill) return []
  const n = s.tp * s.pcp
  const putStep = poolPutStep(s)
  const blockSpan = poolBlockSpan(s)
  const blockIdx = Math.floor(pos / blockSpan)
  const writers: Rank[] = []
  for (let id = 0; id < n; id++) {
    const r = rankLayout(s, id)
    if (countInRange(s, r, pos, pos + 1, true) === 0) continue
    if (layerwise) {
      if (isLayerwiseSaveLeader(s, r, blockIdx)) {
        writers.push(r)
      }
    } else {
      const { shardRank, shardSize } = poolWriteSharding(s, r)
      if (blockIdx % shardSize === shardRank) {
        writers.push(r)
      }
    }
  }
  writers.sort((a, b) => Math.floor(a.t / putStep) - Math.floor(b.t / putStep) || a.id - b.id)
  return writers
}

/**
 * All reader rank(s) in stage `s` that GET/LOAD position `pos` from the shared KV Pool Store
 * into their local NPU HBM KVCache.
 */
export function poolReadersAt(s: Stage, pos: number): Rank[] {
  const limit = s.side === 'D' ? s.plan.prefix : s.plan.prefill
  if (pos < 0 || pos >= limit) return []
  const n = s.tp * s.pcp
  const readers: Rank[] = []
  for (let id = 0; id < n; id++) {
    const r = rankLayout(s, id)
    if (countInRange(s, r, pos, pos + 1, true) > 0) {
      readers.push(r)
    }
  }
  return readers
}

/** Short cell tag displayed inside a Pool Store cell (e.g. `P0` for single writer, `P0+` for multi-head-group writes). */
export function poolWriterTag(s: Stage, writers: Rank[]): string {
  if (!writers.length) return ''
  if (writers.length === 1) return `${s.side}${writers[0].id}`
  return `${s.side}${writers[0].id}+`
}

export function formatKeySegments(segments: KeySegment[]): string {
  return segments.map(seg => seg.text).join('')
}

/** Build the MemCache backend key segments with full explicit field names (`group`, `pp_rank`, `head_or_tp_rank`, `dcp`). */
export function buildMemcacheKeySegments(
  s: Stage,
  layerwise: boolean,
  coords: { blockEnd: number; dcpRank: number; headOrTpRank: number },
): KeySegment[] {
  const modelName = poolModelName(s)
  const hashText = `@hash(0..${coords.blockEnd})`
  const mode = memcacheKeyMode(s, layerwise)

  if (mode === 'bulk-pool-key') {
    return [
      { kind: 'model', text: modelName },
      { kind: 'dcp', text: `@dcp:${coords.dcpRank}` },
      { kind: 'head', text: `@head_or_tp_rank:${coords.headOrTpRank}` },
      { kind: 'meta', text: '@pp_rank:0@group:0@cache_role:kv@cache_family:default' },
      { kind: 'hash', text: hashText },
    ]
  }

  const base: KeySegment[] = [
    { kind: 'model', text: modelName },
    { kind: 'meta', text: '@group:0@pp_rank:0' },
    { kind: 'hash', text: hashText },
    { kind: 'head', text: `@head_or_tp_rank:${coords.headOrTpRank}` },
  ]

  if (mode === 'gva-stacked-cp-v3') {
    return [
      ...base,
      { kind: 'layout', text: '@layout:memcache-cp-v3:<digest>' },
      { kind: 'dcp', text: `@dcp_size:${s.dcp}@dcp_rank:${coords.dcpRank}` },
    ]
  }

  if (mode === 'gva-shared-dcp') {
    return [
      ...base,
      { kind: 'dcp', text: `@dcp:shared(0..${s.dcp - 1})` },
    ]
  }

  return [
    ...base,
    { kind: 'dcp', text: `@dcp:${coords.dcpRank}` },
  ]
}

/** Build `LayerPoolKey` segments (for explicit comparison with MemCache's GVA block keys). */
export function buildLayerPoolKeySegments(
  s: Stage,
  coords: { blockEnd: number; dcpRank: number; headOrTpRank: number; layerLabel: string },
): KeySegment[] {
  return [
    { kind: 'model', text: poolModelName(s) },
    { kind: 'dcp', text: `@dcp:${coords.dcpRank}` },
    { kind: 'head', text: `@head_or_tp_rank:${coords.headOrTpRank}` },
    { kind: 'meta', text: '@group:0@cache_role:kv@cache_family:default' },
    { kind: 'layer', text: `@layer_id:${coords.layerLabel}` },
    { kind: 'hash', text: `@hash(0..${coords.blockEnd})` },
  ]
}

function entryLayoutMeta(
  s: Stage,
  mode: MemcacheKeyMode,
  dcpRank: number,
  activeLayer?: number,
): { offsetBadge: string; valueNote: string; sharedAcrossDcp: boolean } {
  const numLayers = s.layers || 1
  const layerSpan = activeLayer !== undefined
    ? `L${activeLayer}`
    : numLayers > 1
      ? `L0..L${numLayers - 1}`
      : 'L0'

  if (mode === 'bulk-pool-key') {
    return {
      offsetBadge: `batch_put (${layerSpan})`,
      valueNote: `PoolKey · batch_put_from_layers 一次写入 ${layerSpan} 全部层`,
      sharedAcrossDcp: false,
    }
  }
  if (mode === 'gva-shared-dcp') {
    return {
      offsetBadge: `共享 Key/GVA · 分片 ${dcpRank} 偏移 (${layerSpan})`,
      valueNote: `Standalone (PCP=1) DCP 共享大 GVA · 同块共用 1 个 Key，dcp_rank=${dcpRank} 写入各自片内偏移 (${layerSpan})`,
      sharedAcrossDcp: true,
    }
  }
  if (mode === 'gva-stacked-cp-v3') {
    return {
      offsetBadge: `独立 GVA · 0 + ${layerSpan}`,
      valueNote: `memcache-cp-v3 独立分片 GVA 对象 · layer_byte_offset=0，逐层写入 ${layerSpan}`,
      sharedAcrossDcp: false,
    }
  }
  return {
    offsetBadge: `GVA · 0 + ${layerSpan}`,
    valueNote: `单分片 GVA 对象 · layer_byte_offset=0，逐层写入 ${layerSpan}`,
    sharedAcrossDcp: false,
  }
}

/**
 * Enumerate every KVCache MemCache write entry `(blockIdx, dcpRank, headOrTpRank)`
 * for `[0, writerStage.plan.prefill)`.
 */
export function poolBlockEntries(
  writerStage: Stage,
  readerStage: Stage,
  layerwise: boolean,
  options?: { visible?: number[]; activeLayer?: number },
): MemcacheBlockEntry[] {
  const limit = writerStage.plan.prefill
  if (limit <= 0) return []
  const blockSpan = poolBlockSpan(writerStage)
  const putStep = poolPutStep(writerStage)
  const mode = memcacheKeyMode(writerStage, layerwise)
  const visibleSet = options?.visible ? new Set(options.visible) : null
  const numBlocks = Math.ceil(limit / blockSpan)
  const entries: MemcacheBlockEntry[] = []

  for (let blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
    const blockStart = blockIdx * blockSpan
    const blockEnd = Math.min((blockIdx + 1) * blockSpan, limit) - 1

    for (let dcpRank = 0; dcpRank < writerStage.dcp; dcpRank++) {
      const positions: number[] = []
      for (let pos = blockStart; pos <= blockEnd; pos++) {
        if (cachePosition(pos, writerStage.dcp, writerStage.interleave).shard === dcpRank) {
          positions.push(pos)
        }
      }
      if (!positions.length) continue
      if (visibleSet && !positions.some(pos => visibleSet.has(pos))) continue

      const repPos = positions[0]
      const writers = poolWritersAt(writerStage, repPos, layerwise)
      const readers = poolReadersAt(readerStage, repPos)
      const { offsetBadge, valueNote, sharedAcrossDcp } = entryLayoutMeta(
        writerStage,
        mode,
        dcpRank,
        options?.activeLayer,
      )

      for (const writer of writers) {
        const headOrTpRank = Math.floor(writer.t / putStep)
        const segments = buildMemcacheKeySegments(writerStage, layerwise, {
          blockEnd,
          dcpRank,
          headOrTpRank,
        })
        entries.push({
          blockIdx,
          blockStart,
          blockEnd,
          positions,
          dcpRank,
          headOrTpRank,
          writer,
          readers,
          segments,
          key: formatKeySegments(segments),
          offsetBadge,
          valueNote,
          sharedAcrossDcp,
        })
      }
    }
  }
  return entries
}

/**
 * Build MemCache Key table rows for hybrid non-main cache groups under stacked PCP+DCP
 * (`non-dcp-attn`, `non-dcp-align`, `sharded-mamba`) so the Key table below stays in sync
 * with the selected Cache Group tab above.
 */
export function previewGroupMemcacheEntries(
  writerStage: Stage,
  readerStage: Stage,
  groupKind: Exclude<LayerwiseGroupKind, 'main-dcp'>,
  activeLayer?: number,
): MemcacheBlockEntry[] {
  const limit = writerStage.plan.prefill
  if (limit <= 0) return []
  const putStep = poolPutStep(writerStage)
  const blockSpan = stageBlockSize(writerStage)
  const numBlocks = Math.ceil(limit / blockSpan)
  const modelName = poolModelName(writerStage)
  const layerSuffix = activeLayer !== undefined ? ` + L${activeLayer}` : ''
  const offsetBadge = `独立 GVA · 0${layerSuffix}`
  const entries: MemcacheBlockEntry[] = []

  const allWriterRanks = sequence(writerStage.pcp * writerStage.tp, id => rankLayout(writerStage, id))
  const allReaderRanks = sequence(readerStage.pcp * readerStage.tp, id => rankLayout(readerStage, id))

  for (let blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
    const blockStart = blockIdx * blockSpan
    const blockEnd = Math.min((blockIdx + 1) * blockSpan, limit) - 1
    const positions = sequence(blockEnd - blockStart + 1, i => blockStart + i)
    const hashText = `@hash(0..${blockEnd})`

    if (groupKind === 'non-dcp-attn') {
      const kvGroups = poolKeyHeadGroups(writerStage)
      const writerCount = writerStage.pcp * putStep
      const slot = blockIdx % writerCount
      const pcpRank = Math.floor(slot / putStep)
      const tpOffset = slot % putStep
      for (let head = 0; head < kvGroups; head++) {
        const tpRank = head * putStep + tpOffset
        const writer = rankLayout(writerStage, pcpRank * writerStage.tp + tpRank)
        const readers = readerStage.side === writerStage.side
          ? allWriterRanks.filter(r => Math.floor(r.t / putStep) === head)
          : allReaderRanks
        const segments: KeySegment[] = [
          { kind: 'model', text: modelName },
          { kind: 'meta', text: '@group:1@pp_rank:0' },
          { kind: 'hash', text: hashText },
          { kind: 'head', text: `@head_or_tp_rank:${head}` },
          { kind: 'layout', text: '@layout:memcache-cp-v3:<digest>' },
        ]
        entries.push({
          blockIdx,
          blockStart,
          blockEnd,
          positions,
          dcpRank: 0,
          headOrTpRank: head,
          writer,
          readers,
          segments,
          key: formatKeySegments(segments),
          offsetBadge,
          valueNote: `Draft 非 DCP 组：无 @dcp_rank，_layerwise_save_mask 命中槽 ${slot}/${writerCount}（真实实现用 crc32(key)），独立 GVA 偏移 0`,
          sharedAcrossDcp: false,
        })
      }
      continue
    }

    if (groupKind === 'non-dcp-align') {
      const pcpRank = blockIdx % writerStage.pcp
      for (let t = 0; t < writerStage.tp; t++) {
        const writer = rankLayout(writerStage, pcpRank * writerStage.tp + t)
        const readers = readerStage.side === writerStage.side
          ? allWriterRanks.filter(r => r.t === t)
          : allReaderRanks.filter(r => r.t === t % readerStage.tp)
        const segments: KeySegment[] = [
          { kind: 'model', text: modelName },
          { kind: 'meta', text: '@group:1@pp_rank:0' },
          { kind: 'hash', text: hashText },
          { kind: 'head', text: `@head_or_tp_rank:${t}` },
          { kind: 'layout', text: '@layout:memcache-cp-v3:<digest>' },
        ]
        entries.push({
          blockIdx,
          blockStart,
          blockEnd,
          positions,
          dcpRank: 0,
          headOrTpRank: t,
          writer,
          readers,
          segments,
          key: formatKeySegments(segments),
          offsetBadge,
          valueNote: `Align-State 组（TP_RANK）：tp_rank=${t} 独立 Key、无 @dcp_rank，_layerwise_save_mask 跨 PCP 命中槽 ${pcpRank}/${writerStage.pcp}，独立 GVA 偏移 0`,
          sharedAcrossDcp: false,
        })
      }
      continue
    }

    // sharded-mamba
    for (let p = 0; p < writerStage.pcp; p++) {
      for (let t = 0; t < writerStage.tp; t++) {
        const writer = rankLayout(writerStage, p * writerStage.tp + t)
        const segments: KeySegment[] = [
          { kind: 'model', text: modelName },
          { kind: 'meta', text: '@group:1@pp_rank:0' },
          { kind: 'hash', text: hashText },
          { kind: 'head', text: `@head_or_tp_rank:${t}` },
          { kind: 'layout', text: '@layout:memcache-cp-v3:<digest>' },
          { kind: 'dcp', text: `@pcp_size:${writerStage.pcp}@pcp_rank:${p}` },
        ]
        entries.push({
          blockIdx,
          blockStart,
          blockEnd,
          positions,
          dcpRank: p,
          headOrTpRank: t,
          writer,
          readers: [writer],
          segments,
          key: formatKeySegments(segments),
          offsetBadge,
          valueNote: `Sharded Mamba：按 (pcp_rank=${p}, tp_rank=${t}) 切分状态头，带 @pcp_rank 且不含 @dcp_rank，独立 GVA 偏移 0`,
          sharedAcrossDcp: false,
        })
      }
    }
  }
  return entries
}

/** Return the exact MemCache Key entry/entries (one per `head_or_tp_rank`) covering token position `pos`. */
export function poolKeysAtPosition(
  writerStage: Stage,
  readerStage: Stage,
  pos: number,
  layerwise: boolean,
  activeLayer?: number,
): MemcacheBlockEntry[] {
  if (pos < 0 || pos >= writerStage.plan.prefill) return []
  const blockSpan = poolBlockSpan(writerStage)
  const blockIdx = Math.floor(pos / blockSpan)
  const blockStart = blockIdx * blockSpan
  const blockEnd = Math.min((blockIdx + 1) * blockSpan, writerStage.plan.prefill) - 1
  const dcpRank = cachePosition(pos, writerStage.dcp, writerStage.interleave).shard
  const positions: number[] = []
  for (let p = blockStart; p <= blockEnd; p++) {
    if (cachePosition(p, writerStage.dcp, writerStage.interleave).shard === dcpRank) {
      positions.push(p)
    }
  }
  const putStep = poolPutStep(writerStage)
  const mode = memcacheKeyMode(writerStage, layerwise)
  const writers = poolWritersAt(writerStage, pos, layerwise)
  const readers = poolReadersAt(readerStage, pos)
  const { offsetBadge, valueNote, sharedAcrossDcp } = entryLayoutMeta(writerStage, mode, dcpRank, activeLayer)

  return writers.map(writer => {
    const headOrTpRank = Math.floor(writer.t / putStep)
    const segments = buildMemcacheKeySegments(writerStage, layerwise, {
      blockEnd,
      dcpRank,
      headOrTpRank,
    })
    return {
      blockIdx,
      blockStart,
      blockEnd,
      positions,
      dcpRank,
      headOrTpRank,
      writer,
      readers,
      segments,
      key: formatKeySegments(segments),
      offsetBadge,
      valueNote,
      sharedAcrossDcp,
    }
  })
}

/** Human-readable tooltip explaining exact MemCache key(s), GVA offset, writers, and readers for one token position. */
export function poolCellTooltip(
  writerStage: Stage,
  readerStage: Stage,
  pos: number,
  char: string,
  writers: Rank[],
  readers: Rank[],
  phase: string,
  layerwise = false,
  activeLayer?: number,
): string {
  const blockSpan = poolBlockSpan(writerStage)
  const blockIdx = Math.floor(pos / blockSpan)
  const blockStart = blockIdx * blockSpan
  const blockEnd = Math.min((blockIdx + 1) * blockSpan, writerStage.plan.prefill) - 1
  const { shard } = cachePosition(pos, writerStage.dcp, writerStage.interleave)
  const writerNames = writers.map(r => `${writerStage.side}${r.id}`).join('、')
  const readerNames = readers.length <= 4
    ? readers.map(r => `${readerStage.side}${r.id}`).join('、')
    : `${readerStage.side}${readers[0].id} 等 ${readers.length} 卡`
  const statusText =
    phase === 'empty'
      ? '尚未写入池化 Store'
      : phase === 'receiving'
        ? `正在由 ${writerNames} 写入（MemCache Put）`
        : phase === 'reading'
          ? `正被 ${readerNames} 并发读取（MemCache Load）`
          : `已驻留池化 Store（由 ${writerNames} 去重写入）`
  const entries = poolKeysAtPosition(writerStage, readerStage, pos, layerwise, activeLayer)
  const keyLines = entries
    .map(e => `• ${writerStage.side}${e.writer.id} (head_or_tp_rank=${e.headOrTpRank}, dcp_rank=${e.dcpRank}): ${e.key}  [${e.offsetBadge}]`)
    .join('\n')
  const hbmCopies = copiesPerKV(writerStage)
  const dedupNote = hbmCopies > 1 ? ` · ${hbmCopies} 份 HBM 副本去重存 1 份` : ''
  const header = `MemCache 池化 Store · 位置 ${pos}「${char}」 · Logical Block ${blockIdx} (${blockStart}..${blockEnd}) · dcp_rank=${shard}`
  return `${header}\n${statusText}${dedupNote}${keyLines ? `\n${keyLines}` : ''}`
}

export function poolStoreSummary(stages: Stage[], layerwise = false): PoolStoreSummary {
  const [writer, decode] = stages
  const putStep = poolPutStep(writer)
  const kvGroups = poolKeyHeadGroups(writer)
  const hbmCopies = copiesPerKV(writer)
  const pDcp = writer.dcp
  const dDcp = decode ? decode.dcp : null
  const dcpMismatch = Boolean(decode && writer.dcp !== decode.dcp)
  const tpMismatch = Boolean(decode && writer.tp !== decode.tp)
  const mode = memcacheKeyMode(writer, layerwise)

  const dedupBadge =
    writer.model === 'mla' || writer.model === 'mqa'
      ? hbmCopies > 1
        ? `${writer.model.toUpperCase()} 去重：${hbmCopies}× HBM 副本 → 池存 1 份（put_step=${putStep}）`
        : `${writer.model.toUpperCase()} 无副本（dcp_size=${pDcp}）：每个 dcp_rank 写 1 份（put_step=${putStep}）`
      : putStep > 1
        ? `${writer.model.toUpperCase()} 按 head_or_tp_rank=0..${kvGroups - 1} 去重（put_step=${putStep}，${hbmCopies}×→1×）`
        : `${writer.model.toUpperCase()} 按 head_or_tp_rank=0..${kvGroups - 1} 写入${writer.pcp > 1 ? `（pcp_size=${writer.pcp} 轮换去重）` : ''}`

  const modeTitle =
    mode === 'bulk-pool-key'
      ? 'PoolKey（batch_put_from_layers）'
      : mode === 'gva-stacked-cp-v3'
        ? 'GVA Key · memcache-cp-v3 独立分片'
        : mode === 'gva-shared-dcp'
          ? 'Standalone (PCP=1) DCP 共享大 GVA'
          : 'GVA Key · 单分片对象'

  const keyTemplate =
    mode === 'bulk-pool-key'
      ? '{model}@dcp:{dcp_rank}@head_or_tp_rank:{head_or_tp_rank}@pp_rank:0@group:0@cache_role:kv@cache_family:default@{hash}'
      : mode === 'gva-stacked-cp-v3'
        ? '{model}@group:0@pp_rank:0@{hash}@head_or_tp_rank:{head_or_tp_rank}@layout:memcache-cp-v3:<digest>@dcp_size:{dcp}@dcp_rank:{dcp_rank}'
        : mode === 'gva-shared-dcp'
          ? '{model}@group:0@pp_rank:0@{hash}@head_or_tp_rank:{head_or_tp_rank}@dcp:shared(0..dcp-1)'
          : '{model}@group:0@pp_rank:0@{hash}@head_or_tp_rank:{head_or_tp_rank}@dcp:{dcp_rank}'

  const objectLayoutNote =
    mode === 'bulk-pool-key'
      ? '每个 (块, dcp_rank, head_or_tp_rank) 对应 1 条 PoolKey，batch_put_from_layers 一次写入所有层。'
      : mode === 'gva-stacked-cp-v3'
        ? '叠加 PCP+DCP：每个 dcp_rank 独立分配 1 个 GVA 对象（offset=0），各层 L0..L_N 写入同一对象的不同层偏移；下表显式展开各字段名（线上单组 PP=1 短格式为 {model}@{hash}@{head_or_tp_rank}@layout:memcache-cp-v3:<digest>@dcp_size:N@dcp_rank:d）。'
        : mode === 'gva-shared-dcp'
          ? `Standalone (PCP=1) DCP 共享大 GVA（DCP=${pDcp}, put_step=${putStep}>1）：同块全部 dcp_rank 共用 1 个 Key 与 1 个大 GVA，各分片按片内偏移写入；下表显式展开各字段名（线上单组 PP=1 短格式为 {model}@{hash}@{head_or_tp_rank}）。`
          : '每个 (块, head_or_tp_rank) 对应 1 个 GVA 对象（offset=0），各层 L0..L_N 逐层写入同一对象；下表显式展开各字段名（线上单组 PP=1 短格式为 {model}@{hash}@{head_or_tp_rank}）。'

  const shardingBadge =
    mode === 'gva-shared-dcp'
      ? `Standalone (PCP=1) DCP 共享大 GVA · 同块 dcp_rank=0..${pDcp - 1} 共用 Key`
      : mode === 'gva-stacked-cp-v3'
        ? `叠加 PCP+DCP：按 memcache-cp-v3 拆出 @dcp_rank:0..${pDcp - 1} 独立 GVA 对象`
        : pDcp > 1
          ? dcpMismatch
            ? `P 按 dcp_size=${pDcp}（@dcp:0..${pDcp - 1}）写入，D（dcp_size=${dDcp}）按逻辑 Block 读取`
            : `按 @dcp:0..${pDcp - 1} 独立 PoolKey 存储（dcp_size=${pDcp}）`
          : decode && tpMismatch
            ? `跨 TP 共享池（P tp_size=${writer.tp} → D tp_size=${decode.tp}）`
            : mode === 'bulk-pool-key'
              ? '按 PoolKey（含 @dcp:0/@head_or_tp_rank）存储'
              : '按 GVA Key（{model}@{hash}@{head}）存储'

  const headPart = kvGroups === 1 ? 'head:0' : `head:0..${kvGroups - 1}`
  const keySpec =
    mode === 'bulk-pool-key'
      ? pDcp > 1
        ? `PoolKey · dcp:0..${pDcp - 1}`
        : `PoolKey · ${headPart}`
      : mode === 'gva-stacked-cp-v3'
        ? `GVA cp-v3 · dcp:0..${pDcp - 1}`
        : mode === 'gva-shared-dcp'
          ? `共享大 GVA (${pDcp} 分片)`
          : `GVA Key · ${headPart}`

  return {
    putStep,
    kvGroups,
    hbmCopies,
    pDcp,
    dDcp,
    dcpMismatch,
    tpMismatch,
    mode,
    modeTitle,
    keyTemplate,
    objectLayoutNote,
    dedupBadge,
    shardingBadge,
    keySpec,
  }
}

/** Count how many unique positions in `[0, limit)` are written by each rank (useful for verification & tooltips). */
export function poolWriterCounts(s: Stage, layerwise = false): number[] {
  const counts = sequence(s.tp * s.pcp, () => 0)
  for (let pos = 0; pos < s.plan.prefill; pos++) {
    for (const r of poolWritersAt(s, pos, layerwise)) {
      counts[r.id]++
    }
  }
  return counts
}

export type LayerwiseGroupKind = 'main-dcp' | 'non-dcp-attn' | 'non-dcp-align' | 'sharded-mamba'

export type LayerwiseElectionRegime =
  | 'stacked-dcp-eq-pcp'
  | 'stacked-dcp-eq-pcp-tp'
  | 'stacked-non-dcp-attn'
  | 'stacked-non-dcp-align'
  | 'stacked-sharded-mamba'
  | 'pcp-block-mask'
  | 'standalone-dcp'
  | 'plain-tp'

export interface StackedLeaderDecision {
  mode: 'dcp-eq-pcp' | 'dcp-eq-pcp-tp'
  isLeader: boolean
  putStep: number
  headOrTpRank: number
  tpMod: number
  dcpMod: number
  /** Compact formula string for the rank lane (`0%2(0) == 0%2(0)` or `DCP=PCP×TP · 无副本全员写`) */
  laneExpr: string
  /** Ultra-compact cell formula for the PCP × TP matrix (`0%2 == 0%2`, `1%2 ≠ 0%2`, or `return True`) */
  cellExpr: string
  /** Full human-readable tooltip explaining why this rank leads or skips */
  tooltip: string
}

export interface BlockWriteSlot {
  /** Primary physical block label on this rank, e.g. "Physical Block 0" */
  label: string
  /** Corresponding logical block & shard label, e.g. "Logical Block 0 · shard 0" or "Logical Block 0 · 整块" */
  logicalLabel: string
  /** 0-based logical/physical block index (-1 for ellipsis placeholder) */
  blockIdx: number
  /** DCP shard index when dcp_sharded=True; null for non-DCP groups */
  dcpShard: number | null
  /** Global logical block token range [blockStart, blockEnd] (inclusive) */
  blockStart: number
  blockEnd: number
  /** Token positions held by this rank inside this physical block */
  positions: number[]
  /** True when this rank writes this block to MemCache */
  writes: boolean
  ellipsis?: boolean
}

export interface BlockSizeLegendInfo {
  dcpSharded: boolean
  blockSize: number
  effectiveBlockSize: number
  dcpSize: number
  interleave: number
  numTokens: number
  numBlocks: number
  effectiveBlockFormula: string
  effectiveBlockMeaning: string
  physicalBlockFormula: string
  physicalBlockMeaning: string
  numBlocksFormula: string
  numBlocksMeaning: string
}

function summarizeBlockSlots(allSlots: BlockWriteSlot[]): {
  slots: BlockWriteSlot[]
  writtenCount: number
} {
  let writtenCount = 0
  let firstHit = -1
  for (let i = 0; i < allSlots.length; i++) {
    if (allSlots[i].writes) {
      writtenCount++
      if (firstHit < 0) firstHit = i
    }
  }
  const numBlocks = allSlots.length
  if (numBlocks <= 16) {
    return { slots: allSlots, writtenCount }
  }
  const slots: BlockWriteSlot[] = allSlots.slice(0, 8)
  if (firstHit >= 8 && firstHit < numBlocks - 1) {
    if (firstHit > 8) {
      slots.push({
        label: '…',
        logicalLabel: '',
        blockIdx: -1,
        dcpShard: null,
        blockStart: -1,
        blockEnd: -1,
        positions: [],
        writes: false,
        ellipsis: true,
      })
    }
    slots.push(allSlots[firstHit])
  }
  slots.push({
    label: `…共 ${numBlocks} 块`,
    logicalLabel: '',
    blockIdx: -1,
    dcpShard: null,
    blockStart: -1,
    blockEnd: -1,
    positions: [],
    writes: false,
    ellipsis: true,
  })
  return { slots, writtenCount }
}

function makeNonDcpBlockSlots(
  limit: number,
  blockSpan: number,
  writesBlock: (blockIdx: number) => boolean,
): { slots: BlockWriteSlot[]; writtenCount: number; numBlocks: number } {
  const numBlocks = Math.max(1, Math.ceil(limit / blockSpan))
  const allSlots: BlockWriteSlot[] = sequence(numBlocks, b => {
    const blockStart = b * blockSpan
    const blockEnd = Math.min((b + 1) * blockSpan, limit) - 1
    const positions = blockStart <= blockEnd ? sequence(blockEnd - blockStart + 1, i => blockStart + i) : []
    return {
      label: `Physical Block ${b}`,
      logicalLabel: `Logical Block ${b} · 整块`,
      blockIdx: b,
      dcpShard: null,
      blockStart,
      blockEnd,
      positions,
      writes: positions.length > 0 && writesBlock(b),
    }
  })
  return { ...summarizeBlockSlots(allSlots), numBlocks }
}

function makeDcpBlockSlots(
  s: Stage,
  shard: number,
  isLeader: boolean,
): { slots: BlockWriteSlot[]; writtenCount: number; numBlocks: number } {
  const limit = s.plan.prefill
  const blockSpan = poolBlockSpan(s)
  const numBlocks = Math.max(1, Math.ceil(limit / blockSpan))
  const allSlots: BlockWriteSlot[] = sequence(numBlocks, b => {
    const blockStart = b * blockSpan
    const blockEnd = Math.min((b + 1) * blockSpan, limit) - 1
    const positions: number[] = []
    for (let pos = blockStart; pos <= blockEnd; pos++) {
      if (cachePosition(pos, s.dcp, s.interleave).shard === shard) {
        positions.push(pos)
      }
    }
    return {
      label: `Physical Block ${b}`,
      logicalLabel: `Logical Block ${b} · shard ${shard}`,
      blockIdx: b,
      dcpShard: shard,
      blockStart,
      blockEnd,
      positions,
      writes: isLeader && positions.length > 0,
    }
  })
  return { ...summarizeBlockSlots(allSlots), numBlocks }
}

export interface LayerwiseLeaderCell {
  rank: Rank
  isLeader: boolean
  headOrTpRank: number
  /** Compact formula / status shown on the cell's top-right (`0%2 == 2%2`, `writer_rank=0/4`, `min{0,2}==0`) */
  cellExpr: string
  /** Key coordinate segments rendered cleanly on the cell's 2nd line */
  keyPrimary: string
  keySecondary?: string
  /** Concrete per-block write mask chips (only written blocks are colored; skipped blocks stay uncolored) */
  blockSlots?: BlockWriteSlot[]
  /** Short share badge (e.g. "写 ~1/4 块" or "独占 1/4 状态头") */
  writeShareBadge?: string
  tooltip: string
}

export interface LayerwiseLeaderRow {
  pcpRank: number
  rowSub?: string
  cells: LayerwiseLeaderCell[]
}

export type KeyHeadModeName = 'TP_STEP' | 'TP_RANK'

export interface KeyHeadModeInfo {
  mode: KeyHeadModeName
  code: 'KeyHeadMode.TP_STEP' | 'KeyHeadMode.TP_RANK'
  formula: string
  tpReplicaNote: string
}

function makeKeyHeadModeInfo(mode: KeyHeadModeName): KeyHeadModeInfo {
  if (mode === 'TP_RANK') {
    return {
      mode: 'TP_RANK',
      code: 'KeyHeadMode.TP_RANK',
      formula: 'head_or_tp_rank = tp_rank',
      tpReplicaNote: '每张 TP 卡对应一个独立 Key',
    }
  }
  return {
    mode: 'TP_STEP',
    code: 'KeyHeadMode.TP_STEP',
    formula: 'head_or_tp_rank = tp_rank // put_step',
    tpReplicaNote: '同组 put_step 张 TP 卡共用 1 个池化 Key',
  }
}

export interface SaveStageSummary {
  /** 'active': actively elects/filters; 'pass': returns True for all ranks and hands off to stage 2; 'bypass': returns None */
  state: 'active' | 'pass' | 'bypass'
  fn: string
  role: string
  expr: string
  detail: string
}

export interface SavePipelineInfo {
  ownerStage: SaveStageSummary
  maskStage: SaveStageSummary
}

export interface LayerwiseLeaderMatrix {
  regime: LayerwiseElectionRegime
  groupKind: LayerwiseGroupKind
  isStackedPcpDcp: boolean
  /** True when deduplication is handled per-block by `_layerwise_save_mask` instead of static per-rank election */
  usesBlockMask: boolean
  /** Exact top-right workload summary replacing ambiguous "共 N/N 卡参与写池" */
  statsSummary: string
  /** Explicit block-unit definition tying Logical KV Blocks to effective_block_size and num_blocks */
  blockUnitDesc: string
  /** Structured explanation of effective_block_size (Logical Block) vs block_size (Physical Block) */
  blockSizeLegend: BlockSizeLegendInfo
  putStep: number
  kvGroups: number
  branchTitle: string
  formulaText: string
  /** Two-stage save decision pipeline contrasting `_is_layerwise_save_owner/leader` vs `_layerwise_save_mask` */
  savePipeline: SavePipelineInfo
  /** KeyHeadMode mapping determining `head_or_tp_rank` and TP replica folding */
  keyHeadMode: KeyHeadModeInfo
  /** Pure monospace coordinate tuple identifying the PoolKey, e.g. `(head_or_tp_rank, dcp_rank)` */
  keyCoord: string
  /** Short clarifying note next to `keyCoord`, e.g. GVA sharing hint */
  keyCoordNote?: string
  /** Short 1-line real-world model/layer example triggering this branch */
  exampleNote: string
  /** Structured bullet list breaking down each parallelism axis / election rule */
  exampleBullets: { label: string; text: string }[]
  /** Optional two-part `==` formula explanation shown for `DCP = PCP` */
  showModExplain: boolean
  /** True when the matrix is previewing a hybrid auxiliary group rather than the main KV table below */
  isHybridPreview: boolean
  rows: LayerwiseLeaderRow[]
  tpLeaderCounts: number[]
  footUnit: string
  isBalanced: boolean
  totalLeaders: number
}

export interface StackedLeaderMatrixCell extends StackedLeaderDecision {
  rank: Rank
}

export interface StackedLeaderMatrixRow {
  pcpRank: number
  cells: StackedLeaderMatrixCell[]
}

export interface StackedLeaderMatrix {
  mode: 'dcp-eq-pcp' | 'dcp-eq-pcp-tp'
  putStep: number
  kvGroups: number
  formulaText: string
  rows: StackedLeaderMatrixRow[]
  tpLeaderCounts: number[]
  isBalanced: boolean
  totalLeaders: number
}

/**
 * Compute the exact `_is_layerwise_save_leader` evaluation for a single rank
 * under stacked PCP + DCP (`pcp > 1 && dcp > 1`). Returns `null` outside stacked PCP + DCP.
 */
export function stackedLeaderDecision(s: Stage, r: Rank): StackedLeaderDecision | null {
  if (!(s.pcp > 1 && s.dcp > 1)) return null
  const putStep = poolPutStep(s)
  const headOrTpRank = Math.floor(r.t / putStep)
  const tpMod = r.t % putStep
  const dcpMod = r.shard % putStep
  const mode: 'dcp-eq-pcp' | 'dcp-eq-pcp-tp' = s.dcp === s.pcp ? 'dcp-eq-pcp' : 'dcp-eq-pcp-tp'
  const isLeader = mode === 'dcp-eq-pcp' ? tpMod === dcpMod : true
  const rankName = `${s.side}${r.id}`

  if (mode === 'dcp-eq-pcp') {
    const op = isLeader ? '==' : '≠'
    const laneExpr = `${r.t}%${putStep}(${tpMod}) ${op} ${r.shard}%${putStep}(${dcpMod})`
    const cellExpr = `${r.t}%${putStep} ${op} ${r.shard}%${putStep}`
    const tooltip = isLeader
      ? `${rankName} 当选写主（DCP = PCP）：tp_rank % put_step (${r.t} % ${putStep} = ${tpMod}) == dcp_rank % put_step (${r.shard} % ${putStep} = ${dcpMod})，负责写入唯一 PoolKey (head_or_tp_rank=${headOrTpRank}, dcp_rank=${r.shard})`
      : `${rankName} 跳过写入（DCP = PCP）：tp_rank % put_step (${r.t} % ${putStep} = ${tpMod}) ≠ dcp_rank % put_step (${r.shard} % ${putStep} = ${dcpMod})，同 PoolKey (head_or_tp_rank=${headOrTpRank}, dcp_rank=${r.shard}) 由同组写主负责`
    return { mode, isLeader, putStep, headOrTpRank, tpMod, dcpMod, laneExpr, cellExpr, tooltip }
  }

  return {
    mode,
    isLeader: true,
    putStep,
    headOrTpRank,
    tpMod,
    dcpMod,
    laneExpr: 'DCP=PCP×TP · 无副本全员写',
    cellExpr: 'return True',
    tooltip: `${rankName} 当选写主（DCP = PCP × TP）：无冗余副本，独占唯一 PoolKey (head_or_tp_rank=${headOrTpRank}, dcp_rank=${r.shard})，直接 return True`,
  }
}

/**
 * Build the `PCP × TP` writer-election matrix for `_is_layerwise_save_leader`
 * under stacked PCP + DCP (`pcp > 1 && dcp > 1`). Returns `null` otherwise.
 */
export function buildStackedLeaderMatrix(s: Stage): StackedLeaderMatrix | null {
  if (!(s.pcp > 1 && s.dcp > 1)) return null
  const putStep = poolPutStep(s)
  const kvGroups = poolKeyHeadGroups(s)
  const mode: 'dcp-eq-pcp' | 'dcp-eq-pcp-tp' = s.dcp === s.pcp ? 'dcp-eq-pcp' : 'dcp-eq-pcp-tp'
  const formulaText =
    mode === 'dcp-eq-pcp'
      ? 'tp_rank % put_step == dcp_rank % put_step'
      : 'return True（DCP = PCP × TP，无冗余副本，全员写自己的分片）'

  const tpLeaderCounts = sequence(s.tp, () => 0)
  const rows: StackedLeaderMatrixRow[] = []
  let totalLeaders = 0

  for (let p = 0; p < s.pcp; p++) {
    const cells: StackedLeaderMatrixCell[] = []
    for (let t = 0; t < s.tp; t++) {
      const rank = rankLayout(s, p * s.tp + t)
      const decision = stackedLeaderDecision(s, rank)!
      if (decision.isLeader) {
        tpLeaderCounts[t]++
        totalLeaders++
      }
      cells.push({ rank, ...decision })
    }
    rows.push({ pcpRank: p, cells })
  }

  const isBalanced = new Set(tpLeaderCounts).size === 1
  return { mode, putStep, kvGroups, formulaText, rows, tpLeaderCounts, isBalanced, totalLeaders }
}

/**
 * Build the generalized `PCP × TP` writer-election matrix covering every
 * `_is_layerwise_save_owner` / `_is_layerwise_save_leader` / `_layerwise_save_mask`
 * branch across all `use_layerwise=True` topologies and hybrid cache group kinds.
 */
export function buildLayerwiseLeaderMatrix(
  s: Stage,
  requestedGroup: LayerwiseGroupKind = 'main-dcp',
): LayerwiseLeaderMatrix {
  const putStep = poolPutStep(s)
  const kvGroups = poolKeyHeadGroups(s)
  const bs = stageBlockSize(s)
  const effDcp = poolBlockSpan(s)
  const limit = s.plan.prefill
  const numBlocksDcp = Math.max(1, Math.ceil(limit / effDcp))
  const numBlocksNonDcp = Math.max(1, Math.ceil(limit / bs))
  const dcpUnitDesc = `每格 = 单卡 1 个 Physical Block（对应全局 Logical Block 的 1 个 dcp_rank shard）：effective_block_size = block_size × dcp_size = ${bs} × ${s.dcp} = ${effDcp} tokens，block_size = ${bs} tokens，num_blocks = ⌈${limit}/${effDcp}⌉ = ${numBlocksDcp} 块`
  const nonDcpUnitDesc = `每格 = 单卡 1 个 Physical Block（非 DCP 组下与全局 Logical Block 1:1 整块等价）：effective_block_size = block_size = ${bs} tokens，num_blocks = ⌈${limit}/${bs}⌉ = ${numBlocksNonDcp} 块`
  const dcpBlockSizeLegend: BlockSizeLegendInfo = {
    dcpSharded: true,
    blockSize: bs,
    effectiveBlockSize: effDcp,
    dcpSize: s.dcp,
    interleave: s.interleave,
    numTokens: limit,
    numBlocks: numBlocksDcp,
    effectiveBlockFormula: `block_size × dcp_size = ${bs} × ${s.dcp} = ${effDcp} tokens（= virtual_block_size）`,
    effectiveBlockMeaning: '池化 / Scheduler 视角：该 DCP 组 1 个逻辑块（即跨卡 1 个 Virtual Block）覆盖的全局 token 数',
    physicalBlockFormula: `${bs} tokens（cp_kv_cache_interleave_size = ${s.interleave}）`,
    physicalBlockMeaning: '单张卡 HBM 上 1 个 Physical Block（即该 Logical Block 切给本卡 dcp_rank 的 shard）实际存放与写池的 token 数',
    numBlocksFormula: `⌈num_tokens / effective_block_size⌉ = ⌈${limit} / ${effDcp}⌉ = ${numBlocksDcp} 块`,
    numBlocksMeaning: `本次 Prompt 划分出的总逻辑块数（每张卡对应分配 ${numBlocksDcp} 个物理块槽）`,
  }
  const nonDcpBlockSizeLegend: BlockSizeLegendInfo = {
    dcpSharded: false,
    blockSize: bs,
    effectiveBlockSize: bs,
    dcpSize: 1,
    interleave: s.interleave,
    numTokens: limit,
    numBlocks: numBlocksNonDcp,
    effectiveBlockFormula: `block_size = ${bs} tokens（dcp_sharded = False）`,
    effectiveBlockMeaning: '1 个全局 Logical Block 覆盖的 token 数；因未沿 DCP 切分序列，与单卡 Physical Block 整块等价',
    physicalBlockFormula: `${bs} tokens`,
    physicalBlockMeaning: `单张卡 HBM 上 1 个 Physical Block 实际存放的 token 数（与 Logical Block 完全一致，含该块全部 ${bs} 个连续 token）`,
    numBlocksFormula: `⌈num_tokens / effective_block_size⌉ = ⌈${limit} / ${bs}⌉ = ${numBlocksNonDcp} 块`,
    numBlocksMeaning: `本次 Prompt 划分出的总逻辑块 / 物理块数`,
  }
  const isStacked = s.pcp > 1 && s.dcp > 1
  const groupKind: LayerwiseGroupKind = isStacked ? requestedGroup : 'main-dcp'
  const tpLeaderCounts = sequence(s.tp, () => 0)
  const rows: LayerwiseLeaderRow[] = []
  let totalLeaders = 0

  // 1) Stacked PCP + DCP (4 cache group branches of _is_layerwise_save_owner)
  if (isStacked) {
    if (groupKind === 'main-dcp') {
      const dcpEqPcp = s.dcp === s.pcp
      for (let p = 0; p < s.pcp; p++) {
        const cells: LayerwiseLeaderCell[] = []
        for (let t = 0; t < s.tp; t++) {
          const rank = rankLayout(s, p * s.tp + t)
          const d = stackedLeaderDecision(s, rank)!
          const { slots: blockSlots } = makeDcpBlockSlots(s, rank.shard, d.isLeader)
          if (d.isLeader) {
            tpLeaderCounts[t]++
            totalLeaders++
          }
          cells.push({
            rank,
            isLeader: d.isLeader,
            headOrTpRank: d.headOrTpRank,
            cellExpr: d.cellExpr,
            keyPrimary: `head_or_tp_rank=${d.headOrTpRank}`,
            keySecondary: `dcp_rank=${rank.shard}`,
            blockSlots,
            tooltip: d.tooltip,
          })
        }
        rows.push({ pcpRank: p, rowSub: dcpEqPcp ? `dcp=${p}` : undefined, cells })
      }
      return {
        regime: dcpEqPcp ? 'stacked-dcp-eq-pcp' : 'stacked-dcp-eq-pcp-tp',
        groupKind,
        isStackedPcpDcp: true,
        usesBlockMask: false,
        statsSummary: dcpEqPcp
          ? `仅 ${totalLeaders} / ${s.pcp * s.tp} 卡当选写主 · 其余卡跳过`
          : `${totalLeaders} / ${s.pcp * s.tp} 卡各独占 1/${s.dcp} DCP 分片（无副本）`,
        blockUnitDesc: dcpUnitDesc,
        blockSizeLegend: dcpBlockSizeLegend,
        putStep,
        kvGroups,
        branchTitle: dcpEqPcp ? 'DCP = PCP · 主 KV 卡级轮值选主' : 'DCP = PCP × TP · 无副本全员写',
        formulaText: dcpEqPcp
          ? 'tp_rank % put_step == dcp_rank % put_step'
          : 'return True（DCP = PCP × TP，无冗余副本）',
        savePipeline: {
          ownerStage: {
            state: 'active',
            fn: '_is_layerwise_save_owner → _is_layerwise_save_leader',
            role: '卡级选主 · 生效',
            expr: dcpEqPcp
              ? 'uses_dcp_keys=True ⇒ tp_rank % put_step == dcp_rank % put_step'
              : 'uses_dcp_keys=True ⇒ return True',
            detail: dcpEqPcp
              ? `静态筛选写主：每行同 dcp_rank 内的 ${putStep} 张 TP 副本仅 1 张返回 True，其余卡整组跳过`
              : `每张卡独占 1 份 dcp_rank 分片，无副本冲突，全部返回 True`,
          },
          maskStage: {
            state: 'bypass',
            fn: '_layerwise_save_mask',
            role: '块级分摊 · 跳过',
            expr: '_group_uses_dcp_keys(gid) == True ⇒ return None',
            detail: '已由卡级选主完成去重，不对 Block 做哈希掩码过滤（当选卡写入全部 Block）',
          },
        },
        keyHeadMode: makeKeyHeadModeInfo('TP_STEP'),
        keyCoord: '(head_or_tp_rank, dcp_rank)',
        keyCoordNote: `独立 memcache-cp-v3 Key · 偏移 0${s.model === 'mla' ? '（MLA 下 head_or_tp_rank 恒为 0）' : ''}`,
        exampleNote: dcpEqPcp
          ? `DeepSeek / GLM-5 / Kimi-K3 等 MLA/SFA 主注意力层（dcp_sharded=True，TP=${s.tp}, PCP=${s.pcp}, DCP=${s.dcp}）`
          : `MLA / SFA 主注意力层满切配置（dcp_sharded=True，TP=${s.tp}, PCP=${s.pcp}, DCP=${s.dcp}）`,
        exampleBullets: dcpEqPcp
          ? [
              {
                label: 'PCP / DCP 轴',
                text: `DCP = PCP = ${s.dcp}，每个 pcp_rank 对应不同 dcp_rank 分片，各自写入独立的 memcache-cp-v3 Key（偏移 0）`,
              },
              {
                label: 'TP 轴（轮值去重）',
                text: `同 pcp_rank 内每组有 put_step = ${putStep} 张相同 KVCache 副本 → 按 tp_rank % put_step == dcp_rank % put_step 轮选 1 张写主`,
              },
            ]
          : [
              {
                label: '分片归属',
                text: `DCP = PCP × TP = ${s.dcp}，每张卡独占 1 份 dcp_rank 分片（相同 KVCache 副本数 = 1），无冗余副本`,
              },
              {
                label: '写主策略',
                text: '直接 return True，全员各自写入独立的 memcache-cp-v3 Key（偏移 0）',
              },
            ],
        showModExplain: dcpEqPcp,
        isHybridPreview: false,
        rows,
        tpLeaderCounts,
        footUnit: '次',
        isBalanced: new Set(tpLeaderCounts).size === 1,
        totalLeaders,
      }
    }

    if (groupKind === 'non-dcp-attn') {
      const writerCount = s.pcp * putStep
      const numBlocks = numBlocksNonDcp
      for (let p = 0; p < s.pcp; p++) {
        const cells: LayerwiseLeaderCell[] = []
        for (let t = 0; t < s.tp; t++) {
          const rank = rankLayout(s, p * s.tp + t)
          const head = Math.floor(t / putStep)
          const writerRank = p * putStep + (t % putStep)
          const { slots: blockSlots, writtenCount } = makeNonDcpBlockSlots(
            limit,
            bs,
            b => b % writerCount === writerRank,
          )
          const isLeader = writtenCount > 0
          if (isLeader) {
            tpLeaderCounts[t] += writtenCount
            totalLeaders++
          }
          const cellExpr = `槽 ${writerRank}/${writerCount}`
          const tooltip = isLeader
            ? `${s.side}${rank.id} 本次写入 ${writtenCount}/${numBlocks} 块（长期均摊 ~1/${writerCount}，_layerwise_save_mask）：非 DCP 组（align_state=False，tp_replicas=put_step=${putStep}），writer_rank = pcp_rank(${p}) × ${putStep} + tp_rank(${t}) % ${putStep} = ${writerRank}；染色块写入 MemCache，未染色块跳过`
            : `${s.side}${rank.id} 本次写入 0/${numBlocks} 块（长期均摊 ~1/${writerCount}）：当前全局 Prompt 仅 ${numBlocks} 块（< 轮换槽数 ${writerCount}），槽 ${writerRank}/${writerCount} 本次未轮到，拉长序列即参与写入`
          cells.push({
            rank,
            isLeader,
            headOrTpRank: head,
            cellExpr,
            keyPrimary: `head_or_tp_rank=${head}`,
            keySecondary: '无 dcp_rank',
            blockSlots,
            writeShareBadge: `写 ${writtenCount}/${numBlocks} 块`,
            tooltip,
          })
        }
        rows.push({ pcpRank: p, cells })
      }
      return {
        regime: 'stacked-non-dcp-attn',
        groupKind,
        isStackedPcpDcp: true,
        usesBlockMask: true,
        statsSummary: `当前 Prompt 共 ${numBlocks} 块 · ${totalLeaders}/${s.pcp * s.tp} 卡命中写入（长期每卡 ~1/${writerCount}）`,
        blockUnitDesc: nonDcpUnitDesc,
        blockSizeLegend: nonDcpBlockSizeLegend,
        putStep,
        kvGroups,
        branchTitle: 'DCP=1 普通组（uses_dcp_keys=False, align_state=False）· 块级哈希轮换',
        formulaText: 'crc32(key) % (pcp_size × put_step) == pcp_rank × put_step + tp_rank % put_step',
        savePipeline: {
          ownerStage: {
            state: 'pass',
            fn: '_is_layerwise_save_owner',
            role: '卡级筛选 · 全员放行',
            expr: 'pcp_size > 1 and not _group_uses_dcp_keys(gid) ⇒ return True',
            detail: '不走 _is_layerwise_save_leader 静态选主（不再压给 pcp_rank=0），所有卡全部放行给下一级按 Block 均摊',
          },
          maskStage: {
            state: 'active',
            fn: '_layerwise_save_mask',
            role: '块级分摊 · 生效',
            expr: `tp_replicas=put_step(${putStep}) ⇒ crc32(key) % ${writerCount} == pcp_rank×${putStep} + tp_rank%${putStep}`,
            detail: `同一 head_or_tp_rank 的 ${writerCount} 张副本卡（PCP×put_step）按 Block Key 哈希各分担 1/${writerCount}，兼顾 0 冗余与负载均衡`,
          },
        },
        keyHeadMode: makeKeyHeadModeInfo('TP_STEP'),
        keyCoord: '(head_or_tp_rank)',
        keyCoordNote: `不含 pcp_rank / dcp_rank · 同组 ${writerCount} 张副本卡按 Block 哈希均摊`,
        exampleNote:
          'Eagle3 / DSpark 等投机推理 Draft 层（主模型开 PCP+DCP，Draft 层保持 DCP=1、dcp_sharded=False、align_state=False）',
        exampleBullets: [
          {
            label: 'PCP 轴（无序列切分）',
            text: 'DCP=1，每个 pcp_rank 都保留完整序列的 Draft KV，全部参与块级轮换（不再全压给 pcp_rank=0）',
          },
          {
            label: 'TP 轴（tp_replicas = put_step）',
            text: `align_state=False ⇒ 同 KV head 组的 put_step = ${putStep} 张 TP 副本也并入轮换池（共 ${writerCount} 张副本卡长期各分摊 1/${writerCount} 的 Block）`,
          },
        ],
        showModExplain: false,
        isHybridPreview: true,
        rows,
        tpLeaderCounts,
        footUnit: '块',
        isBalanced: new Set(tpLeaderCounts).size === 1,
        totalLeaders,
      }
    }

    if (groupKind === 'non-dcp-align') {
      const writerCount = s.pcp
      const numBlocks = numBlocksNonDcp
      for (let p = 0; p < s.pcp; p++) {
        const cells: LayerwiseLeaderCell[] = []
        for (let t = 0; t < s.tp; t++) {
          const rank = rankLayout(s, p * s.tp + t)
          const { slots: blockSlots, writtenCount } = makeNonDcpBlockSlots(
            limit,
            bs,
            b => b % writerCount === p,
          )
          const isLeader = writtenCount > 0
          if (isLeader) {
            tpLeaderCounts[t] += writtenCount
            totalLeaders++
          }
          const cellExpr = `槽 ${p}/${writerCount}`
          const tooltip = isLeader
            ? `${s.side}${rank.id} 本次写入本列 Key 的 ${writtenCount}/${numBlocks} 块（长期均摊 ~1/${writerCount}，_layerwise_save_mask）：align_state=True 采用 KeyHeadMode.TP_RANK（每列 tp_rank=${t} 独立 Key，tp_replicas=1），染色块写入 MemCache，未染色块跳过`
            : `${s.side}${rank.id} 本次写入 0/${numBlocks} 块（长期均摊 ~1/${writerCount}）：当前全局 Prompt 仅 ${numBlocks} 块（< PCP=${writerCount}），槽 ${p}/${writerCount} 本次未轮到`
          cells.push({
            rank,
            isLeader,
            headOrTpRank: t,
            cellExpr,
            keyPrimary: `tp_rank=${t}`,
            keySecondary: 'align_state',
            blockSlots,
            writeShareBadge: `写本列 ${writtenCount}/${numBlocks} 块`,
            tooltip,
          })
        }
        rows.push({ pcpRank: p, cells })
      }
      return {
        regime: 'stacked-non-dcp-align',
        groupKind,
        isStackedPcpDcp: true,
        usesBlockMask: true,
        statsSummary: `当前 Prompt 每列共 ${numBlocks} 块 · 同列跨 ${writerCount} 张 PCP 卡轮换（长期 ~1/${writerCount}）`,
        blockUnitDesc: nonDcpUnitDesc,
        blockSizeLegend: nonDcpBlockSizeLegend,
        putStep,
        kvGroups: s.tp,
        branchTitle: 'DCP=1 Align-State 组（uses_dcp_keys=False, align_state=True）· 块级哈希轮换',
        formulaText: 'crc32(key) % pcp_size == pcp_rank',
        savePipeline: {
          ownerStage: {
            state: 'pass',
            fn: '_is_layerwise_save_owner',
            role: '卡级筛选 · 全员放行',
            expr: 'pcp_size > 1 and not _group_uses_dcp_keys(gid) ⇒ return True',
            detail: '不走 _is_layerwise_save_leader 静态选主，全部 PCP×TP 卡放行进入 _layerwise_save_mask',
          },
          maskStage: {
            state: 'active',
            fn: '_layerwise_save_mask',
            role: '块级分摊 · 生效',
            expr: `align_state=True ⇒ tp_replicas=1, crc32(key) % ${writerCount} == pcp_rank`,
            detail: `每列 tp_rank 拥有独立 Key（TP 间不去重，小对象冗余可接受）；同列 ${writerCount} 张 PCP 卡按 Block 哈希各分担 1/${writerCount}，不再全压 pcp_rank=0`,
          },
        },
        keyHeadMode: makeKeyHeadModeInfo('TP_RANK'),
        keyCoord: '(tp_rank)',
        keyCoordNote: `不含 pcp_rank / dcp_rank · 同列 ${writerCount} 张 PCP 卡按 Block 哈希均摊`,
        exampleNote:
          'DeepSeek-V4.1 / Kimi-K3 / Qwen3.8 中 tp_replicated=True 的 Mamba / PLE 递归状态组（DCP=1、align_state=True）',
        exampleBullets: [
          {
            label: 'PCP 轴（跨 PCP 块级轮换）',
            text: `DCP=1，每个 pcp_rank 保留相同递归状态；同列 ${writerCount} 个 pcp_rank 按 crc32(key) % ${writerCount} == pcp_rank 均摊写入`,
          },
          {
            label: 'TP 轴（tp_replicas = 1）',
            text: 'align_state=True 采用 KeyHeadMode.TP_RANK，每张 TP 卡独立建 Key（小对象冗余可接受，无需跨 TP 合并）',
          },
        ],
        showModExplain: false,
        isHybridPreview: true,
        rows,
        tpLeaderCounts,
        footUnit: '块',
        isBalanced: new Set(tpLeaderCounts).size === 1,
        totalLeaders,
      }
    }

    // groupKind === 'sharded-mamba'
    const totalHeadShards = s.pcp * s.tp
    const { slots: shardedMambaSlots } = makeNonDcpBlockSlots(limit, bs, () => true)
    for (let p = 0; p < s.pcp; p++) {
      const cells: LayerwiseLeaderCell[] = []
      for (let t = 0; t < s.tp; t++) {
        const rank = rankLayout(s, p * s.tp + t)
        tpLeaderCounts[t]++
        totalLeaders++
        cells.push({
          rank,
          isLeader: true,
          headOrTpRank: t,
          cellExpr: 'return True',
          keyPrimary: `tp_rank=${t}`,
          keySecondary: `pcp_rank=${p}`,
          blockSlots: shardedMambaSlots,
          writeShareBadge: `独占 1/${totalHeadShards} 状态头`,
          tooltip: `${s.side}${rank.id} 仅持有并写入自己的 1/${totalHeadShards} 状态头分片：sharded_mamba_group_ids 按 (pcp_rank=${p}, tp_rank=${t}) 切分状态头，各卡互不重叠`,
        })
      }
      rows.push({ pcpRank: p, cells })
    }
    return {
      regime: 'stacked-sharded-mamba',
      groupKind,
      isStackedPcpDcp: true,
      usesBlockMask: false,
      statsSummary: `${totalHeadShards} 卡各自独占 1/${totalHeadShards} 状态头分片（非全量，互不重叠）`,
      blockUnitDesc: nonDcpUnitDesc,
        blockSizeLegend: nonDcpBlockSizeLegend,
      putStep,
      kvGroups: s.tp,
      branchTitle: 'Sharded Mamba 组（group_id in sharded_mamba_group_ids）',
      formulaText: 'return True（每张卡写自己的 Mamba 状态分片）',
      savePipeline: {
        ownerStage: {
          state: 'active',
          fn: '_is_layerwise_save_owner',
          role: '卡级筛选 · 全员独占写',
          expr: 'group_id in sharded_mamba_group_ids ⇒ return True',
          detail: '状态头沿 (pcp_rank, tp_rank) 切分，每张卡状态互不重叠，直接 return True 全员写入',
        },
        maskStage: {
          state: 'bypass',
          fn: '_layerwise_save_mask',
          role: '块级分摊 · 跳过',
          expr: 'group_id in sharded_mamba_group_ids ⇒ return None',
          detail: '不存在副本卡，显式跳过块级掩码（每卡写入全部 Block）',
        },
      },
      keyHeadMode: makeKeyHeadModeInfo('TP_RANK'),
      keyCoord: '(tp_rank, pcp_rank)',
      keyCoordNote: 'Layerwise 附带 PCP 后缀 · 不含 dcp_rank',
      exampleNote: 'KDA / Mamba 按 PCP 维度切分状态头的线性注意力组（group_id in sharded_mamba_group_ids）',
      exampleBullets: [
        {
          label: '分片方式',
          text: '状态头按 (pcp_rank, tp_rank) 切分，每张卡持有互不重叠的独一份状态',
        },
        {
          label: '写主策略',
          text: '_is_layerwise_save_owner 前置分支直接 return True，全员各自写入',
        },
      ],
      showModExplain: false,
      isHybridPreview: true,
      rows,
      tpLeaderCounts,
      footUnit: '次',
      isBalanced: true,
      totalLeaders,
    }
  }

  // 2) PCP > 1, DCP = 1 (_layerwise_save_mask block-level rotation)
  if (s.pcp > 1 && s.dcp === 1) {
    const writerCount = s.pcp * putStep
    const numBlocks = numBlocksNonDcp
    for (let p = 0; p < s.pcp; p++) {
      const cells: LayerwiseLeaderCell[] = []
      for (let t = 0; t < s.tp; t++) {
        const rank = rankLayout(s, p * s.tp + t)
        const head = Math.floor(t / putStep)
        const writerRank = p * putStep + (t % putStep)
        const { slots: blockSlots, writtenCount } = makeNonDcpBlockSlots(
          limit,
          bs,
          b => b % writerCount === writerRank,
        )
        const isLeader = writtenCount > 0
        if (isLeader) {
          tpLeaderCounts[t] += writtenCount
          totalLeaders++
        }
        cells.push({
          rank,
          isLeader,
          headOrTpRank: head,
          cellExpr: `槽 ${writerRank}/${writerCount}`,
          keyPrimary: `head_or_tp_rank=${head}`,
          keySecondary: `writer_rank=${writerRank}`,
          blockSlots,
          writeShareBadge: `写 ${writtenCount}/${numBlocks} 块`,
          tooltip: isLeader
            ? `${s.side}${rank.id} 本次写入 ${writtenCount}/${numBlocks} 块（长期均摊 ~1/${writerCount}）：writer_rank = pcp_rank(${p}) × put_step(${putStep}) + tp_rank(${t}) % put_step(${putStep}) = ${writerRank}，染色块写入 MemCache，未染色块跳过`
            : `${s.side}${rank.id} 本次写入 0/${numBlocks} 块（长期均摊 ~1/${writerCount}）：当前 Prompt 仅 ${numBlocks} 块（< ${writerCount}），槽 ${writerRank}/${writerCount} 本次未轮到`,
        })
      }
      rows.push({ pcpRank: p, cells })
    }
    return {
      regime: 'pcp-block-mask',
      groupKind: 'main-dcp',
      isStackedPcpDcp: false,
      usesBlockMask: true,
      statsSummary: `当前 Prompt 共 ${numBlocks} 块 · ${totalLeaders}/${s.pcp * s.tp} 卡命中写入（长期每卡 ~1/${writerCount}）`,
      blockUnitDesc: nonDcpUnitDesc,
        blockSizeLegend: nonDcpBlockSizeLegend,
      putStep,
      kvGroups,
      branchTitle: 'PCP > 1, DCP = 1 · 按 Block 哈希轮换（_layerwise_save_mask）',
      formulaText: 'crc32(key) % (pcp_size × put_step) == pcp_rank × put_step + tp_rank % put_step',
      savePipeline: {
        ownerStage: {
          state: 'pass',
          fn: '_is_layerwise_save_owner',
          role: '卡级筛选 · 全员放行',
          expr: 'pcp_size > 1 and not _group_uses_dcp_keys(gid) ⇒ return True',
          detail: '纯 PCP 场景不做静态卡级过滤，全员放行并交给下一级 _layerwise_save_mask 块级分摊',
        },
        maskStage: {
          state: 'active',
          fn: '_layerwise_save_mask',
          role: '块级分摊 · 生效',
          expr: `tp_replicas=put_step(${putStep}) ⇒ crc32(key) % ${writerCount} == pcp_rank×${putStep} + tp_rank%${putStep}`,
          detail: `同组 ${writerCount} 张副本卡按 Block Key 哈希均摊写入，避免所有块压在单张卡上`,
        },
      },
      keyHeadMode: makeKeyHeadModeInfo('TP_STEP'),
      keyCoord: '(head_or_tp_rank)',
      keyCoordNote: `同组 ${writerCount} 张副本卡按 Block Key 哈希分摊写任务`,
      exampleNote: `仅开 PCP=${s.pcp}、未开 DCP（DCP=1）的长序列 Prefill`,
      exampleBullets: [
        {
          label: '副本情况',
          text: `DCP=1，不沿序列（token 轴）切分；同一 KV head 组的 ${writerCount} 张卡（pcp_size × put_step）都保留完整 KVCache 副本`,
        },
        {
          label: '按块轮换',
          text: `_is_layerwise_save_owner 全部返回 True，由 _layerwise_save_mask 按 crc32(key) 将不同 Block 均摊给全部 ${writerCount} 张卡写`,
        },
      ],
      showModExplain: false,
      isHybridPreview: false,
      rows,
      tpLeaderCounts,
      footUnit: '块',
      isBalanced: new Set(tpLeaderCounts).size === 1,
      totalLeaders,
    }
  }

  // 3) Standalone DCP: PCP = 1, DCP > 1
  if (s.pcp === 1 && s.dcp > 1) {
    const sharedGva = putStep > 1
    const cells: LayerwiseLeaderCell[] = []
    for (let t = 0; t < s.tp; t++) {
      const rank = rankLayout(s, t)
      const head = Math.floor(t / putStep)
      const peers: number[] = []
      for (let cand = head * putStep; cand < (head + 1) * putStep; cand++) {
        if (cand % s.dcp === rank.shard) peers.push(cand)
      }
      const minPeer = peers.length ? peers[0] : t
      const isLeader = t === minPeer
      if (isLeader) {
        tpLeaderCounts[t]++
        totalLeaders++
      }
      const peerSet = peers.join(',')
      const cellExpr = peers.length <= 1
        ? `独占 dcp${rank.shard}`
        : isLeader
          ? `min{${peerSet}}==${t}`
          : `跳(写主${s.side}${minPeer})`
      const tooltip = isLeader
        ? `${s.side}${rank.id} 当选写主（Standalone DCP）：同 head=${head}、dcp_rank=${rank.shard} 的候选 TP 卡为 {${peerSet}}，选最小 rank ${minPeer} 写入${sharedGva ? `共享大 GVA 的 dcp_rank=${rank.shard} 片内偏移` : '独立 Key'}`
        : `${s.side}${rank.id} 跳过写：同 head=${head}、dcp_rank=${rank.shard} 的候选 TP 卡为 {${peerSet}}，已由最小 rank ${s.side}${minPeer} 负责写入`
      const { slots: blockSlots } = makeDcpBlockSlots(s, rank.shard, isLeader)
      cells.push({
        rank,
        isLeader,
        headOrTpRank: head,
        cellExpr,
        keyPrimary: `head_or_tp_rank=${head}`,
        keySecondary: sharedGva ? `共享GVA·片${rank.shard}` : `dcp_rank=${rank.shard}`,
        blockSlots,
        tooltip,
      })
    }
    rows.push({ pcpRank: 0, cells })
    return {
      regime: 'standalone-dcp',
      groupKind: 'main-dcp',
      isStackedPcpDcp: false,
      usesBlockMask: false,
      statsSummary: `仅 ${totalLeaders} / ${s.tp} 卡当选写主`,
      blockUnitDesc: dcpUnitDesc,
        blockSizeLegend: dcpBlockSizeLegend,
      putStep,
      kvGroups,
      branchTitle: sharedGva
        ? 'Standalone (PCP=1) DCP · 同头组 min(peers) 选主（共享大 GVA）'
        : 'Standalone (PCP=1) DCP · put_step=1 每卡独立写',
      formulaText: 'peers = [t in head_group if t % dcp_size == dcp_rank]; tp_rank == min(peers)',
      savePipeline: {
        ownerStage: {
          state: 'active',
          fn: '_is_layerwise_save_owner → _is_layerwise_save_leader',
          role: '卡级选主 · 生效',
          expr: sharedGva ? 'tp_rank == min(peers)' : 'put_step == 1 ⇒ return True',
          detail: sharedGva
            ? '同 (head_or_tp_rank, dcp_rank) 的候选 TP 卡中仅最小 rank 当选写主，写入共享 GVA 对应偏移'
            : 'put_step = 1 无 TP 副本重叠，每卡直接返回 True 写各自独立分片',
        },
        maskStage: {
          state: 'bypass',
          fn: '_layerwise_save_mask',
          role: '块级分摊 · 跳过',
          expr: 'pcp_size == 1 ⇒ return None',
          detail: 'PCP = 1 不触发块级掩码，由卡级选主直接决定整批 Block 写入权',
        },
      },
      keyHeadMode: makeKeyHeadModeInfo('TP_STEP'),
      keyCoord: sharedGva ? '(head_or_tp_rank)' : '(head_or_tp_rank, dcp_rank)',
      keyCoordNote: sharedGva
        ? '同块各 dcp_rank 共享 1 个大 GVA，各写主写各自片内偏移'
        : 'put_step = 1 · 每张 TP 卡独立 Key',
      exampleNote: sharedGva
        ? `DeepSeek-V2/V3 或 GLM-5.2/5.3 单机 Standalone DCP（PCP=1, TP=${s.tp}, DCP=${s.dcp}, put_step=${putStep}）`
        : `Standalone DCP 且 put_step=1（PCP=1, TP=${s.tp}, DCP=${s.dcp}，无 TP 副本重叠）`,
      exampleBullets: sharedGva
        ? [
            {
              label: '写主选举',
              text: '每个 (head_or_tp_rank, dcp_rank) 组在 TP 副本 peers 中选最小 tp_rank（min(peers)）当写主',
            },
            {
              label: '对象布局',
              text: '同块所有 dcp_rank 共享 1 个大 GVA Key，各写主写入各自的 dcp_rank 片内偏移',
            },
          ]
        : [
            {
              label: '副本情况',
              text: 'put_step = 1，同块内没有 TP 冗余副本，每张卡持有独立分片',
            },
            {
              label: '写主策略',
              text: 'min(peers) 即自身，全员直接写入各自的独立 Key',
            },
          ],
      showModExplain: false,
      isHybridPreview: false,
      rows,
      tpLeaderCounts,
      footUnit: '卡',
      isBalanced: new Set(tpLeaderCounts).size === 1,
      totalLeaders,
    }
  }

  // 4) Plain TP (PCP = 1, DCP = 1)
  const cells: LayerwiseLeaderCell[] = []
  for (let t = 0; t < s.tp; t++) {
    const rank = rankLayout(s, t)
    const head = Math.floor(t / putStep)
    const tpMod = t % putStep
    const isLeader = tpMod === 0
    if (isLeader) {
      tpLeaderCounts[t]++
      totalLeaders++
    }
    const cellExpr = putStep === 1 ? 'put_step=1 · 独立写' : `${t}%${putStep} ${isLeader ? '==' : '≠'} 0`
    const tooltip = isLeader
      ? `${s.side}${rank.id} 当选写主（PCP=1, DCP=1）：tp_rank % put_step (${t} % ${putStep} = 0) == 0，负责写入 head_or_tp_rank=${head}`
      : `${s.side}${rank.id} 跳过写：tp_rank % put_step (${t} % ${putStep} = ${tpMod}) ≠ 0，同 KV head=${head} 由 0 号副本写`
    const { slots: blockSlots } = makeNonDcpBlockSlots(limit, bs, () => isLeader)
    cells.push({
      rank,
      isLeader,
      headOrTpRank: head,
      cellExpr,
      keyPrimary: `head_or_tp_rank=${head}`,
      blockSlots,
      tooltip,
    })
  }
  rows.push({ pcpRank: 0, cells })
  return {
    regime: 'plain-tp',
    groupKind: 'main-dcp',
    isStackedPcpDcp: false,
    usesBlockMask: false,
    statsSummary: `仅 ${totalLeaders} / ${s.tp} 卡当选写主`,
    blockUnitDesc: nonDcpUnitDesc,
        blockSizeLegend: nonDcpBlockSizeLegend,
    putStep,
    kvGroups,
    branchTitle: 'PCP = 1, DCP = 1 · 常规 TP 副本去重',
    formulaText: 'tp_rank % put_step == 0',
    savePipeline: {
      ownerStage: {
        state: 'active',
        fn: '_is_layerwise_save_owner → _is_layerwise_save_leader',
        role: '卡级选主 · 生效',
        expr: `tp_rank % ${putStep} == 0`,
        detail:
          putStep > 1
            ? `同 KV head 组内 ${putStep} 张 TP 副本中仅 0 号副本返回 True，其余卡跳过`
            : 'put_step = 1 无副本，每卡返回 True 写各自 KV head',
      },
      maskStage: {
        state: 'bypass',
        fn: '_layerwise_save_mask',
        role: '块级分摊 · 跳过',
        expr: 'pcp_size == 1 ⇒ return None',
        detail: 'PCP = 1 不触发块级掩码，由卡级选主直接完成去重',
      },
    },
    keyHeadMode: makeKeyHeadModeInfo('TP_STEP'),
    keyCoord: '(head_or_tp_rank)',
    keyCoordNote: s.model === 'mla' ? 'MLA 下 put_step = TP，head_or_tp_rank 恒为 0' : undefined,
    exampleNote:
      putStep > 1
        ? `常规 MLA / GQA 仅开 TP=${s.tp}（未开 PCP/DCP，put_step=${putStep}）`
        : '单卡 TP=1 或 MHA（num_kv_head ≥ TP，put_step=1）',
    exampleBullets:
      putStep > 1
        ? [
            {
              label: '副本情况',
              text: `同一 KV head 组内有 put_step = ${putStep} 张内容完全相同的 TP 副本`,
            },
            {
              label: '写主策略',
              text: `每组仅选择第 0 号 TP 副本（tp_rank % ${putStep} == 0）写 1 次，其余副本跳过`,
            },
          ]
        : [
            {
              label: '副本情况',
              text: '每张 TP 卡持有互不相同的 KV head（put_step = 1，无冗余副本）',
            },
            {
              label: '写主策略',
              text: 'tp_rank % 1 == 0 恒成立，全员各自写入',
            },
          ],
    showModExplain: false,
    isHybridPreview: false,
    rows,
    tpLeaderCounts,
    footUnit: '次',
    isBalanced: new Set(tpLeaderCounts).size === 1,
    totalLeaders,
  }
}

export type PutStepTarget = 'eq1' | 'gt1'

export interface NearestPutStepPatch {
  changes: Partial<Config>
  nextPutStep: number
  summary: string
}

function normalizeCandidateDcp(pcp: number, tp: number, desiredDcp: number, model: Config['model']): number {
  if (model !== 'mla') return 1
  if (pcp === 1) {
    if (tp % desiredDcp === 0) return desiredDcp
    for (let d = Math.min(desiredDcp, tp); d >= 1; d--) {
      if (tp % d === 0) return d
    }
    return 1
  }
  const allowed = [1, pcp, pcp * tp]
  if (allowed.includes(desiredDcp)) return desiredDcp
  return desiredDcp >= pcp ? pcp : 1
}

function tryPutStepCandidate(
  base: Config,
  raw: Partial<Config>,
  target: PutStepTarget,
): NearestPutStepPatch | null {
  const c: Config = { ...base, ...raw }
  if (c.model !== 'mla') {
    c.dcp = 1
    if (c.split) c.decodeDCP = 1
  } else {
    c.dcp = normalizeCandidateDcp(c.pcp, c.tp, c.dcp, c.model)
    if (c.split) {
      c.decodeDCP = normalizeCandidateDcp(c.decodePCP, c.decodeTP, c.decodeDCP, c.model)
    }
  }
  if (c.tp === 1) c.sp = false
  if (c.decodeTP === 1) c.decodeSP = false

  if (validate(c) !== '') return null
  const nextPutStep = poolPutStep(stages(c)[0])
  if (target === 'eq1' ? nextPutStep !== 1 : nextPutStep <= 1) return null

  const diffKeys: (keyof Config)[] = [
    'model',
    'qHeads',
    'kvHeads',
    'tp',
    'pcp',
    'dcp',
    'sp',
    'decodeTP',
    'decodePCP',
    'decodeDCP',
    'decodeSP',
  ]
  const changes: Partial<Config> = {}
  const labels: string[] = []
  for (const key of diffKeys) {
    if (c[key] !== base[key]) {
      ;(changes as Record<string, unknown>)[key] = c[key]
      if (key === 'model') labels.push(`模型 ${base.model.toUpperCase()}→${c.model.toUpperCase()}`)
      else if (key === 'kvHeads') labels.push(`KV heads ${base.kvHeads}→${c.kvHeads}`)
      else if (key === 'qHeads') labels.push(`Q heads ${base.qHeads}→${c.qHeads}`)
      else if (key === 'tp') labels.push(`TP ${base.tp}→${c.tp}`)
      else if (key === 'dcp') labels.push(`DCP ${base.dcp}→${c.dcp}`)
      else if (key === 'decodeTP') labels.push(`Decode TP ${base.decodeTP}→${c.decodeTP}`)
      else if (key === 'decodeDCP') labels.push(`Decode DCP ${base.decodeDCP}→${c.decodeDCP}`)
    }
  }
  // Ensure explicit kvHeads accompanies a model switch so update() keeps the chosen head count.
  if ('model' in changes && !('kvHeads' in changes)) {
    changes.kvHeads = c.kvHeads
  }
  return {
    changes,
    nextPutStep,
    summary: `${labels.join('，')}（put_step = ${nextPutStep}）`,
  }
}

/**
 * Find the minimal valid `Config` adjustment nearest to `base` that yields
 * `put_step === 1` (`'eq1'`) or `put_step > 1` (`'gt1'`) on the writer stage.
 * Returns `null` when `base` already satisfies the target.
 */
export function findNearestPutStepConfig(
  base: Config,
  target: PutStepTarget,
): NearestPutStepPatch | null {
  if (validate(base) !== '') return null
  const currentPutStep = poolPutStep(stages(base)[0])
  if (target === 'eq1' ? currentPutStep === 1 : currentPutStep > 1) return null

  const candidates: Partial<Config>[] = []
  const withDecodeAlign = (raw: Partial<Config>): Partial<Config>[] => {
    const list: Partial<Config>[] = [raw]
    if (base.split) {
      const nextTp = raw.tp ?? base.tp
      list.push({ ...raw, decodeTP: nextTp })
    }
    return list
  }

  if (target === 'gt1') {
    if (base.model === 'mla' || base.model === 'mqa') {
      // Currently tp === 1: bump tp to smallest valid divisor of qHeads >= 2.
      for (let t = 2; t <= limits.tp; t++) {
        if (base.qHeads % t === 0) candidates.push(...withDecodeAlign({ tp: t }))
      }
      // If qHeads is 1 (or has no divisor <= limits.tp), bump qHeads alongside tp=2.
      const nextQ = Math.min(limits.qHeads, Math.max(2, base.qHeads % 2 === 0 ? base.qHeads : base.qHeads * 2))
      candidates.push(...withDecodeAlign({ qHeads: nextQ, tp: 2 }))
    } else if (base.model === 'gqa') {
      // 1) Keep TP & GPU count fixed by shrinking kvHeads (< tp).
      for (let k = Math.min(base.tp - 1, base.qHeads - 1); k >= 2; k--) {
        if (base.tp % k === 0 && base.qHeads % k === 0) {
          candidates.push(...withDecodeAlign({ kvHeads: k }))
        }
      }
      // 2) Keep kvHeads fixed by growing TP to a multiple of kvHeads dividing qHeads.
      for (let t = base.kvHeads * 2; t <= limits.tp; t += base.kvHeads) {
        if (base.qHeads % t === 0) {
          candidates.push(...withDecodeAlign({ tp: t }))
        }
      }
      // 3) Grow TP and qHeads together while staying GQA.
      const nextTp = Math.min(limits.tp, Math.max(4, base.kvHeads * 2))
      const nextQ = Math.min(limits.qHeads, Math.max(nextTp * 2, base.qHeads))
      if (nextQ > base.kvHeads && nextQ % nextTp === 0 && nextTp % base.kvHeads === 0) {
        candidates.push(...withDecodeAlign({ qHeads: nextQ, tp: nextTp }))
      }
      // 4) Switch to MLA keeping TP fixed (if tp >= 2) or bumping TP to 2.
      candidates.push(...withDecodeAlign({ model: 'mla', kvHeads: 1, tp: Math.max(2, base.tp) }))
    } else {
      // MHA (kvHeads === qHeads): cannot have put_step > 1 while staying MHA.
      // 1) Keep TP & qHeads fixed via GQA (when tp >= 4 has a valid divisor k in (1, tp)).
      for (let k = Math.min(base.tp - 1, base.qHeads - 1); k >= 2; k--) {
        if (base.tp % k === 0 && base.qHeads % k === 0) {
          candidates.push(...withDecodeAlign({ model: 'gqa', kvHeads: k }))
        }
      }
      // 2) Keep TP & qHeads fixed via MLA (when tp >= 2).
      if (base.tp >= 2) {
        candidates.push(...withDecodeAlign({ model: 'mla', kvHeads: 1 }))
      }
      // 3) Bump TP to 2 via MLA (when tp === 1).
      const nextQ = base.qHeads >= 2 && base.qHeads % 2 === 0 ? base.qHeads : Math.min(limits.qHeads, Math.max(2, base.qHeads * 2))
      candidates.push(...withDecodeAlign({ model: 'mla', kvHeads: 1, qHeads: nextQ, tp: 2 }))
    }
    candidates.push({
      model: 'mla',
      kvHeads: 1,
      qHeads: Math.max(2, base.qHeads % 2 === 0 ? base.qHeads : 4),
      tp: 2,
      dcp: base.pcp > 1 ? base.pcp : 1,
      ...(base.split ? { decodeTP: 2, decodeDCP: 1 } : {}),
    })
  } else {
    // target === 'eq1': keep the current model / PCP / DCP topology intact whenever possible.
    if (base.model === 'gqa') {
      // 1) Keep TP & GQA by raising kvHeads >= tp (< qHeads).
      for (let k = base.tp; k < base.qHeads; k += base.tp) {
        if (base.qHeads % k === 0) {
          candidates.push(...withDecodeAlign({ kvHeads: k }))
        }
      }
      // 2) Keep kvHeads & GQA by shrinking TP = kvHeads.
      candidates.push(...withDecodeAlign({ tp: base.kvHeads }))
      // 3) Keep TP by switching to MHA (kvHeads = qHeads >= tp).
      candidates.push(...withDecodeAlign({ model: 'mha', kvHeads: base.qHeads }))
    } else {
      // MLA / MQA: preserve model + PCP + DCP (stays inside stacked PCP+DCP!) by setting tp = 1.
      candidates.push(...withDecodeAlign({ tp: 1 }))
      // Fallback if tp=1 cannot validate for any reason.
      for (let k = base.tp; k < base.qHeads; k += base.tp) {
        if (k > 1 && base.qHeads % k === 0) {
          candidates.push(...withDecodeAlign({ model: 'gqa', kvHeads: k }))
        }
      }
      candidates.push(...withDecodeAlign({ model: 'mha', kvHeads: base.qHeads }))
    }
    candidates.push({
      model: 'mha',
      kvHeads: base.qHeads,
      dcp: 1,
      ...(base.split ? { decodeDCP: 1 } : {}),
    })
  }

  for (const cand of candidates) {
    const res = tryPutStepCandidate(base, cand, target)
    if (res) return res
  }
  return null
}
