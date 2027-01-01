import { defaultReqEndToken, limits, stages, validate, type Config, type Side } from '../core/layout.ts'
import { corpusLength, sampleTokens } from '../core/tokens.ts'
import { bound, pageSize } from '../format.ts'
import { defaultExample, examples, preset, type State } from '../state.ts'

const STATE_KEY = 'visualize-inference:state:v1'
const LEGACY_STATE_KEY = 'understand-cp-v2:state:v1'
const CHAPTERS_KEY = 'visualize-inference:chapters:v1'
const LEGACY_CHAPTERS_KEY = 'understand-cp-v2:chapters:v1'
const RANKS_UI_KEY = 'visualize-inference:ranks-ui:v1'
const LEGACY_RANKS_UI_KEY = 'understand-cp-v2:ranks-ui:v1'
const PAGE_KEY = 'visualize-inference:page:v1'

export type AppPage =
  | 'parallelism'
  | 'hisparse'
  | 'architecture-main'
  | 'architecture-sparse'
  | 'kvcache-manager'

export interface SavedStatePayload {
  v: 1
  example: string
  config: Partial<Config>
  token: number
  head: number
  focus: { side: Side; id: number }
  editedIds?: number[]
}

export interface SavedRanksUI {
  playback: { index: number; id: string; overview: boolean }
  poolDetailsOpen: boolean
  hisparseDetailsOpen: boolean
  kvCompare: boolean
  compareRefs: Record<Side, number>
}

function getStorage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage
    }
  } catch {
    // Ignore restricted/private storage errors
  }
  return null
}

/** Convert runtime `State` into a compact JSON-serializable snapshot. */
export function serializeState(state: State): SavedStatePayload {
  const payload: SavedStatePayload = {
    v: 1,
    example: state.example,
    config: state.config,
    token: state.token,
    head: state.head,
    focus: state.focus,
  }
  if (state.input.edited) {
    payload.editedIds = state.input.ids
  }
  return payload
}

/**
 * Restore and strictly sanitize a saved snapshot onto the default preset.
 * Falls back cleanly to `preset(defaultExample)` on missing, corrupted, or invalid configs.
 */
export function deserializeState(raw: unknown): State {
  const fallback = preset(defaultExample)
  if (!raw || typeof raw !== 'object') return fallback
  const data = raw as Partial<SavedStatePayload>
  if (!data.config || typeof data.config !== 'object') return fallback

  const baseConfig = fallback.config
  const merged = { ...baseConfig } as Record<string, unknown>
  const src = data.config as Record<string, unknown>

  for (const key of Object.keys(baseConfig)) {
    if (!(key in src)) continue
    const expected = typeof (baseConfig as Record<string, unknown>)[key]
    const val = src[key]
    if (expected === 'number') {
      if (typeof val === 'number' && Number.isFinite(val)) merged[key] = val
    } else if (expected === 'boolean') {
      if (typeof val === 'boolean') merged[key] = val
    } else if (expected === 'string') {
      if (typeof val === 'string') merged[key] = val
    }
  }

  const config = merged as unknown as Config
  if (!['mla', 'mha', 'gqa', 'mqa'].includes(config.model)) return fallback
  if ((config.corpus as string) === 'jiu') config.corpus = 'yue'
  if (!['yue', 'tao'].includes(config.corpus)) return fallback
  if (!['ignore', 'mla', 'linear'].includes(config.recompute)) return fallback
  config.layers = bound(Math.round(config.layers), 1, 3)
  config.hisparseLayers = bound(Math.round(config.hisparseLayers ?? 8), 1, 30)
  config.hisparseIndexGroupSize = config.hisparseIndexGroupSize === 1 ? 1 : 4
  config.hisparseGpuSpareBlocks = bound(Math.round(config.hisparseGpuSpareBlocks ?? 1), 0, 32)
  config.hisparseHostPrefixBlocks = bound(Math.round(config.hisparseHostPrefixBlocks ?? 0), 0, 32)
  config.hisparseTopK = bound(Math.round(config.hisparseTopK ?? 3), 1, 8)
  config.hisparseHotCapacity = Math.max(
    config.hisparseTopK,
    bound(Math.round(config.hisparseHotCapacity ?? 6), 2, 12),
  )
  config.csaCompressRatio = bound(Math.round(config.csaCompressRatio ?? 2), 2, limits.csaCompressRatio)
  config.csaTopK = bound(Math.round(config.csaTopK ?? 4), 1, limits.csaTopK)
  config.csaCandidateTopKBlocks = bound(Math.round(config.csaCandidateTopKBlocks ?? 3), 1, limits.csaCandidateTopKBlocks)
  config.csaCandidateBlockSize = bound(Math.round(config.csaCandidateBlockSize ?? 2), 1, limits.csaCandidateBlockSize)
  config.csaSlidingWindow = bound(Math.round(config.csaSlidingWindow ?? 4), 0, limits.csaSlidingWindow)
  config.gqaKvHeads = bound(Math.round(config.gqaKvHeads ?? 2), 1, Math.max(1, config.qHeads))
  config.realContextLen = bound(Math.round(config.realContextLen ?? 32768), 64, 2097152)
  config.realBlockSize = bound(Math.round(config.realBlockSize ?? 128), 16, 65536)
  config.realQHeads = bound(Math.round(config.realQHeads ?? 64), 2, 256)
  config.realGqaKvHeads = bound(Math.round(config.realGqaKvHeads ?? 8), 1, config.realQHeads)
  config.realHeadDim = bound(Math.round(config.realHeadDim ?? 128), 32, 256)
  config.realTpSize = bound(Math.round(config.realTpSize ?? 8), 1, 32)
  config.realAttnLayers = bound(Math.round(config.realAttnLayers ?? 78), 1, 128)
  config.realIndexerLayers = bound(Math.round(config.realIndexerLayers ?? 21), 0, 128)
  config.realCandidateTopKBlocks = bound(Math.round(config.realCandidateTopKBlocks ?? 2048), 1, 65536)
  config.realCandidateBlockSize = bound(Math.round(config.realCandidateBlockSize ?? 8), 1, 64)
  config.realKdaLayers = bound(Math.round(config.realKdaLayers ?? 34), 0, 128)
  if (config.realKvDtype !== 'bf16' && config.realKvDtype !== 'fp8') config.realKvDtype = 'bf16'
  config.tokens = bound(Math.round(config.tokens), 1, corpusLength(config.corpus))
  if (config.tp === 1) config.sp = false
  if (config.decodeTP === 1) config.decodeSP = false
  if (!('blockSize' in src)) config.blockSize = config.interleave
  if (!('decodeBlockSize' in src)) config.decodeBlockSize = config.decodeInterleave
  if (!('reqStartToken' in src)) config.reqStartToken = 0
  if (!('reqEndToken' in src)) config.reqEndToken = defaultReqEndToken(config)

  // Reject any invalid/inconsistent saved config so the page can never get wedged on reload.
  if (validate(config)) return fallback

  const sides = stages(config)
  const input = sampleTokens(config.vocabSize, config.corpus)
  if (Array.isArray(data.editedIds) && data.editedIds.length === input.ids.length) {
    const validIds = data.editedIds.every(n => typeof n === 'number' && Number.isInteger(n) && n >= 0 && n < config.vocabSize)
    if (validIds) {
      input.ids = data.editedIds.slice()
      input.edited = true
    }
  }

  const token = typeof data.token === 'number' && Number.isFinite(data.token)
    ? bound(Math.round(data.token), 0, config.tokens)
    : Math.min(fallback.token, config.tokens)
  const head = typeof data.head === 'number' && Number.isFinite(data.head)
    ? bound(Math.round(data.head), 0, config.qHeads - 1)
    : Math.min(fallback.head, config.qHeads - 1)

  const requestedSide = data.focus?.side
  const matchedStage = sides.find(s => s.side === requestedSide)
  const focusStage = matchedStage ?? sides[0]
  const maxRankId = focusStage.tp * focusStage.pcp - 1
  const focusId = matchedStage && typeof data.focus?.id === 'number' && Number.isFinite(data.focus.id)
    ? bound(Math.round(data.focus.id), 0, maxRankId)
    : 0
  const focus = { side: focusStage.side, id: focusId }
  const pages: Record<Side, number> = { P: 0, D: 0, R: 0 }
  pages[focus.side] = Math.floor(focus.id / pageSize)

  const example = typeof data.example === 'string' && (data.example === '' || data.example in examples)
    ? data.example
    : ''

  return {
    config,
    example,
    notice: '',
    token,
    input,
    head,
    focus,
    pages,
  }
}

export function loadInitialState(): State {
  const storage = getStorage()
  if (!storage) return preset(defaultExample)
  try {
    const text = storage.getItem(STATE_KEY) ?? storage.getItem(LEGACY_STATE_KEY)
    if (!text) return preset(defaultExample)
    return deserializeState(JSON.parse(text))
  } catch {
    return preset(defaultExample)
  }
}

export function saveState(state: State): void {
  // Never overwrite a valid cached config with a half-typed invalid config.
  if (validate(state.config)) return
  const storage = getStorage()
  if (!storage) return
  try {
    storage.setItem(STATE_KEY, JSON.stringify(serializeState(state)))
  } catch {
    // Quota / private mode
  }
}

export function loadSavedChapters<T extends string>(valid: readonly T[]): T[] {
  const storage = getStorage()
  if (!storage) return [...valid]
  try {
    const text = storage.getItem(CHAPTERS_KEY) ?? storage.getItem(LEGACY_CHAPTERS_KEY)
    if (!text) return [...valid]
    const parsed = JSON.parse(text)
    const validSet = new Set<string>(valid)
    if (Array.isArray(parsed)) {
      const shown = new Set(parsed.filter((item): item is T => typeof item === 'string' && validSet.has(item)))
      // Legacy array predates newly introduced chapters (e.g. dcpBounds): auto-enable new ones unless all were hidden.
      const legacyKnown = new Set(['ranks', 'kvPool', 'studyNotes', 'embedding', 'weights', 'attention', 'notes'])
      if (shown.size > 0) {
        for (const key of valid) {
          if (!legacyKnown.has(key)) shown.add(key)
        }
      }
      return valid.filter(k => shown.has(k))
    }
    if (parsed && typeof parsed === 'object' && Array.isArray((parsed as { shown?: unknown }).shown)) {
      const obj = parsed as { shown: unknown[]; known?: unknown[] }
      const shown = new Set(obj.shown.filter((item): item is T => typeof item === 'string' && validSet.has(item)))
      const known = new Set(Array.isArray(obj.known) ? obj.known.filter((k): k is string => typeof k === 'string') : [])
      if (shown.size > 0) {
        for (const key of valid) {
          if (!known.has(key)) shown.add(key)
        }
      }
      return valid.filter(k => shown.has(k))
    }
    return [...valid]
  } catch {
    return [...valid]
  }
}

export function saveChapters(chapters: readonly string[], known?: readonly string[]): void {
  const storage = getStorage()
  if (!storage) return
  try {
    const payload = known ? { shown: chapters, known } : chapters
    storage.setItem(CHAPTERS_KEY, JSON.stringify(payload))
  } catch {
    // Ignore
  }
}

const defaultRanksUI: SavedRanksUI = {
  playback: { index: 0, id: 'init', overview: false },
  poolDetailsOpen: true,
  hisparseDetailsOpen: true,
  kvCompare: false,
  compareRefs: { P: 0, D: 0, R: 0 },
}

export function deserializeRanksUI(raw: unknown): SavedRanksUI {
  if (!raw || typeof raw !== 'object') {
    return { ...defaultRanksUI, compareRefs: { ...defaultRanksUI.compareRefs } }
  }
  const parsed = raw as Partial<SavedRanksUI>
  const pb = parsed.playback
  const playback =
    pb && typeof pb.index === 'number' && Number.isFinite(pb.index) && typeof pb.id === 'string' && typeof pb.overview === 'boolean'
      ? { index: Math.max(0, Math.round(pb.index)), id: pb.id, overview: pb.overview }
      : defaultRanksUI.playback
  const poolDetailsOpen = typeof parsed.poolDetailsOpen === 'boolean' ? parsed.poolDetailsOpen : true
  const hisparseDetailsOpen = typeof parsed.hisparseDetailsOpen === 'boolean' ? parsed.hisparseDetailsOpen : true
  const kvCompare = typeof parsed.kvCompare === 'boolean' ? parsed.kvCompare : false
  const refsRaw = parsed.compareRefs as Partial<Record<Side, unknown>> | undefined
  const sanitizeRef = (v: unknown) =>
    typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.round(v)) : 0
  const compareRefs: Record<Side, number> = {
    P: sanitizeRef(refsRaw?.P),
    D: sanitizeRef(refsRaw?.D),
    R: sanitizeRef(refsRaw?.R),
  }
  return { playback, poolDetailsOpen, hisparseDetailsOpen, kvCompare, compareRefs }
}

export function loadSavedRanksUI(): SavedRanksUI {
  const storage = getStorage()
  if (!storage) return { ...defaultRanksUI, compareRefs: { ...defaultRanksUI.compareRefs } }
  try {
    const text = storage.getItem(RANKS_UI_KEY) ?? storage.getItem(LEGACY_RANKS_UI_KEY)
    if (!text) return { ...defaultRanksUI, compareRefs: { ...defaultRanksUI.compareRefs } }
    return deserializeRanksUI(JSON.parse(text))
  } catch {
    return { ...defaultRanksUI, compareRefs: { ...defaultRanksUI.compareRefs } }
  }
}

export function saveRanksUI(ui: SavedRanksUI): void {
  const storage = getStorage()
  if (!storage) return
  try {
    storage.setItem(RANKS_UI_KEY, JSON.stringify(ui))
  } catch {
    // Ignore
  }
}

export function pageToHash(page: AppPage): string {
  if (page === 'architecture-main') return '#/architecture/main-kv'
  if (page === 'architecture-sparse') return '#/architecture/sparse'
  return `#/${page}`
}

export function parsePageHash(hash: string): AppPage | null {
  const clean = hash.replace(/^#\/?/, '').split('?')[0].replace(/\/+$/, '').toLowerCase()
  if (clean === 'hisparse') return 'hisparse'
  if (
    clean === 'architecture/sparse' ||
    clean === 'architecture-sparse' ||
    clean === 'sparse' ||
    clean === 'sparse-attention'
  ) {
    return 'architecture-sparse'
  }
  if (
    clean === 'architecture/main-kv' ||
    clean === 'architecture-main' ||
    clean === 'architecture' ||
    clean === 'model'
  ) {
    return 'architecture-main'
  }
  if (clean === 'kvcache-manager' || clean === 'kvmanager' || clean === 'kv-manager' || clean === 'kv') {
    return 'kvcache-manager'
  }
  if (clean === 'parallelism' || clean === 'cp') return 'parallelism'
  return null
}

export function loadInitialPage(): AppPage {
  if (typeof window !== 'undefined') {
    const fromHash = parsePageHash(window.location.hash)
    if (fromHash) return fromHash
  }
  const storage = getStorage()
  if (!storage) return 'parallelism'
  try {
    const saved = storage.getItem(PAGE_KEY)
    if (saved === 'kvmanager') return 'kvcache-manager'
    if (saved === 'architecture') return 'architecture-main'
    if (
      saved === 'hisparse' ||
      saved === 'parallelism' ||
      saved === 'architecture-main' ||
      saved === 'architecture-sparse' ||
      saved === 'kvcache-manager'
    ) {
      return saved
    }
  } catch {
    // Ignore
  }
  return 'parallelism'
}

export function saveActivePage(page: AppPage): void {
  const storage = getStorage()
  if (storage) {
    try {
      storage.setItem(PAGE_KEY, page)
    } catch {
      // Ignore
    }
  }
  if (typeof window !== 'undefined') {
    const targetHash = pageToHash(page)
    if (window.location.hash !== targetHash) {
      try {
        window.history.replaceState(null, '', targetHash)
      } catch {
        // Ignore restricted history API in sandboxed/file origins
      }
    }
  }
}

export function clearSavedSession(): void {
  const storage = getStorage()
  if (!storage) return
  try {
    storage.removeItem(STATE_KEY)
    storage.removeItem(LEGACY_STATE_KEY)
    storage.removeItem(CHAPTERS_KEY)
    storage.removeItem(LEGACY_CHAPTERS_KEY)
    storage.removeItem(RANKS_UI_KEY)
    storage.removeItem(LEGACY_RANKS_UI_KEY)
  } catch {
    // Ignore
  }
}
