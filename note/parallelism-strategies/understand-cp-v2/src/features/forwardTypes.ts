import type { Side, WeightName } from '../core/layout.ts'

export type RankTrackKind = 'embed' | 'x0' | 'x' | 'q' | 'kv' | 'cache' | 'o' | 'y'
export type LayerCacheTrack = 'cache' | `cache-${number}`
export type LayerPoolTrack = 'pool' | `pool-${number}`
export type LayerHostTrack = 'host' | `host-${number}`
export type TrackKind = Exclude<RankTrackKind, 'cache'> | LayerCacheTrack | LayerPoolTrack | LayerHostTrack
export type FlightSide = Side | 'POOL' | 'HOST'

export function cacheTrackName(layer: number): LayerCacheTrack {
  return layer === 0 ? 'cache' : `cache-${layer}`
}

export function poolTrackName(layer: number): LayerPoolTrack {
  return layer === 0 ? 'pool' : `pool-${layer}`
}

export function hostTrackName(layer: number): LayerHostTrack {
  return layer === 0 ? 'host' : `host-${layer}`
}

export function isCacheTrack(track: string): boolean {
  return track === 'cache' || track.startsWith('cache-')
}

export function isPoolTrack(track: string): boolean {
  return track === 'pool' || track.startsWith('pool-')
}

export function isHostTrack(track: string): boolean {
  return track === 'host' || track.startsWith('host-')
}

export function layerIndexOfTrack(track: string): number {
  const m = /-(\d+)$/.exec(track)
  return m ? Number(m[1]) : 0
}

export type CellPhase =
  | 'empty'
  | 'active'
  | 'resident'
  | 'released'
  | 'reading'
  | 'partial'
  | 'reducing'
  | 'receiving'
  | 'receiving-partial'
  | 'clearing'
  | 'clearing-solid'
  | 'temp-gather'
  | 'in-place'

export type EmbedLayoutMode = 'shard' | 'pcp-scattered' | 'pcp-row'
export type StepPhase = 'init' | 'prefill' | 'handoff' | 'replay' | 'decode' | 'done'

export type CommOpKind =
  | 'pcp-reducescatter-embed'
  | 'tp-allreduce-embed'
  | 'tp-allgather-sp'
  | 'tp-allgather-y'
  | 'pcp-allgather-kv'
  | 'dcp-allgather-prefix'
  | 'tp-allreduce-y'
  | 'tp-reducescatter-y'
  | 'pd-kv-transfer'
  | 'hisparse-push-host'
  | 'hisparse-push-indexer'
  | 'hisparse-pull-host'
  | 'hisparse-pull-indexer'
  | 'hisparse-host-fetch'
  | 'pool-put'
  | 'pool-load'
  | 'decode-allgather-q'
  | 'decode-alltoall'
  | 'decode-pcp-lse'
  | 'decode-lse-local'

export interface InPlaceOpAnnotation {
  side: Side
  domain: 'prefill' | 'replay' | 'decode'
  track: 'x' | 'y'
  /** Concise math expression rendered beside active SP blocks, e.g. "Y' = RMSNorm(Y + Res)". */
  formula: string
  /** Optional compact badge prefix, e.g. "SP". */
  tag?: string
  color: string
}

export interface StepCommOp {
  kind: CommOpKind
  side: Side
  domain: 'prefill' | 'replay' | 'decode'
  label: string
  /** When set, restricts KVCache / Pool flights to this single layer (layerwise mode or per-layer DCP AllGather). When omitted in bulk multi-layer mode, transfers all layers together. */
  layer?: number
}

export interface BlockFlight {
  id: string
  kind: 'copy' | 'reduce' | 'swap'
  allReduce?: boolean
  /** When true, renders the fixed collective dashed trajectory (e.g. Vocab Parallel 0-vector peer) without spawning a colored flying clone from an empty cell. */
  trailOnly?: boolean
  fromSide: FlightSide
  fromRank: number
  fromTrack: TrackKind
  toSide: FlightSide
  toRank: number
  toTrack: TrackKind
  pos: number
  fromColor: string
  toColor: string
}

export interface ProducedToken {
  pos: number
  char: string
  id?: number
  label: string
}

export interface DomainTracks {
  embed: CellPhase
  x0: CellPhase
  x: CellPhase
  q: CellPhase
  kv: CellPhase
  cache: CellPhase
  o: CellPhase
  y: CellPhase
  /** Per-layer KVCache phases when multiple layers are displayed (index 0..layers-1). */
  layerCaches?: CellPhase[]
  /** Per-layer DCP temporary prefix flag during Prefill DCP AllGather. */
  layerDcpTemp?: boolean[]
  /** Spatial layout of Embedding outputs: raw vocab shard hits, after PCP ReduceScatter, or full per-PCP-row (after TP AllReduce). */
  embedLayout?: EmbedLayoutMode
  spExpanded?: boolean
  /** When true, KV cells span all PCP rows in the column during PCP AllGather KV. */
  kvExpanded?: boolean
  /** When true, Y cells span the full PCP row (e.g. after W_O before SP ReduceScatter). */
  yExpanded?: boolean
  /** When true, KVCache also shows temporary DCP-gathered prefix positions for Prefill (layer 0 shorthand). */
  dcpTempPrefix?: boolean
  /** When set on Decode HiSparse, `kv` track displays only the Top-K historical positions fetched from Host Source. */
  hisparseFetchPositions?: number[]
}

export interface StageStepState {
  prefill: DomainTracks
  replay: DomainTracks
  decode: DomainTracks
  activeWeights: WeightName[]
  embedActive: boolean
}

export interface PoolStepState {
  /** Phase of stored prompt positions `[0, plan.prefill)` in one layer's KV Pool Store lane. */
  prefill: CellPhase
  /** Optional override for positions `[0, plan.prefix)` during D Load when `plan.prefix < plan.prefill`. */
  prefixPhase?: CellPhase
}

export interface HostStepState {
  /** Phase of MemFabric-pushed prefix positions `[0, plan.prefix)` in Decode HiSparse Host Source. */
  prefix: CellPhase
  /** Phase of D-replayed position `plan.last` (written via eager Host mirroring when `plan.prefix < plan.prompt`). */
  replay: CellPhase
  /** Phase of newly decoded position `plan.prompt` in Decode HiSparse Host Source. */
  decode: CellPhase
  /** Top-K historical token positions currently being loaded from Host Source (CPU) into NPU HBM. */
  fetchingPositions?: number[]
}

export interface ForwardStep {
  id: string
  phase: StepPhase
  phaseLabel: string
  title: string
  description: string
  /** Active Transformer layer index (0..layerCount-1) when executing a layer step. */
  layer?: number
  layerCount: number
  stages: Partial<Record<Side, StageStepState>>
  pool?: PoolStepState
  /** Per-layer Pool Store lane states (length = layerCount when kvPool is enabled). */
  poolLayers?: PoolStepState[]
  /** Per-layer Decode HiSparse Shared Host Source states (length = layerCount when hisparse is enabled). */
  hostLayers?: HostStepState[]
  commOp?: StepCommOp
  /** In-place operator annotation (e.g. SP RMSNorm / MoE / FFN) shown right beside active blocks without cross-rank flights. */
  inPlaceOp?: InPlaceOpAnnotation
  handoff: 'pending' | 'active' | 'done'
  nextTokenReady: boolean
  justSampledNext: boolean
  producedToken?: ProducedToken
  focusPos?: number
}
