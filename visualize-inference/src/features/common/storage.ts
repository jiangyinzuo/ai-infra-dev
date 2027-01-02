import * as v from 'valibot'
import { defaultReqEndToken, limits, stages, validate, type Config, type Side } from '../../core/layout.ts'
import { corpusLength, sampleTokens } from '../../core/tokens.ts'
import { bound, pageSize } from '../../format.ts'
import { defaultExample, examples, preset, type State } from '../../state.ts'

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

// Reusable valibot helpers: finite clamped integers & booleans with graceful defaults
const finiteNum = () => v.pipe(v.number(), v.finite())
const clampedInt = (min: number, max: number, fallback: number) =>
  v.fallback(
    v.pipe(finiteNum(), v.transform(n => bound(Math.round(n), min, max))),
    fallback,
  )
const nonNegInt = (fallback = 0) =>
  v.fallback(
    v.pipe(finiteNum(), v.transform(n => Math.max(0, Math.round(n)))),
    fallback,
  )
const safeBool = (fallback: boolean) => v.fallback(v.boolean(), fallback)

const SavedRanksUISchema = v.object({
  playback: v.fallback(
    v.object({
      index: nonNegInt(0),
      id: v.string(),
      overview: v.boolean(),
    }),
    { index: 0, id: 'init', overview: false },
  ),
  poolDetailsOpen: safeBool(true),
  hisparseDetailsOpen: safeBool(true),
  kvCompare: safeBool(false),
  compareRefs: v.fallback(
    v.object({
      P: nonNegInt(0),
      D: nonNegInt(0),
      R: nonNegInt(0),
    }),
    { P: 0, D: 0, R: 0 },
  ),
})

const RawPayloadSchema = v.object({
  example: v.optional(v.unknown()),
  config: v.record(v.string(), v.unknown()),
  token: v.optional(v.unknown()),
  head: v.optional(v.unknown()),
  focus: v.optional(v.unknown()),
  editedIds: v.optional(v.unknown()),
})

const ModelSchema = v.picklist(['mla', 'mha', 'gqa', 'mqa'])
const CorpusSchema = v.pipe(
  v.string(),
  v.transform(s => (s === 'jiu' ? 'yue' : s)),
  v.picklist(['yue', 'tao']),
)
const RecomputeSchema = v.picklist(['ignore', 'mla', 'linear'])
const KvDtypeSchema = v.fallback(v.picklist(['bf16', 'fp8']), 'bf16')
const IndexGroupSizeSchema = v.fallback(
  v.pipe(finiteNum(), v.transform(n => (n === 1 ? 1 : 4))),
  4,
)

function buildConfigClamps(base: Config) {
  return v.object({
    layers: clampedInt(1, 3, base.layers),
    hisparseLayers: clampedInt(1, limits.hisparseLayers, base.hisparseLayers),
    hisparseIndexGroupSize: IndexGroupSizeSchema,
    hisparseGpuSpareBlocks: clampedInt(0, limits.hisparseGpuSpareBlocks, base.hisparseGpuSpareBlocks),
    hisparseHostPrefixBlocks: clampedInt(0, limits.hisparseHostPrefixBlocks, base.hisparseHostPrefixBlocks),
    hisparseTopK: clampedInt(1, limits.hisparseTopK, base.hisparseTopK),
    hisparseHotCapacity: clampedInt(2, limits.hisparseHotCapacity, base.hisparseHotCapacity),
    csaCompressRatio: clampedInt(2, limits.csaCompressRatio, base.csaCompressRatio),
    csaTopK: clampedInt(1, limits.csaTopK, base.csaTopK),
    csaCandidateTopKBlocks: clampedInt(1, limits.csaCandidateTopKBlocks, base.csaCandidateTopKBlocks),
    csaCandidateBlockSize: clampedInt(1, limits.csaCandidateBlockSize, base.csaCandidateBlockSize),
    csaSlidingWindow: clampedInt(0, limits.csaSlidingWindow, base.csaSlidingWindow),
    realContextLen: clampedInt(64, limits.realContextLen, base.realContextLen),
    realBlockSize: clampedInt(16, limits.realBlockSize, base.realBlockSize),
    realQHeads: clampedInt(2, limits.realQHeads, base.realQHeads),
    realHeadDim: clampedInt(32, limits.realHeadDim, base.realHeadDim),
    realTpSize: clampedInt(1, limits.realTpSize, base.realTpSize),
    realAttnLayers: clampedInt(1, limits.realAttnLayers, base.realAttnLayers),
    realIndexerLayers: clampedInt(0, limits.realIndexerLayers, base.realIndexerLayers),
    realCandidateTopKBlocks: clampedInt(1, limits.realCandidateTopKBlocks, base.realCandidateTopKBlocks),
    realCandidateBlockSize: clampedInt(1, limits.realCandidateBlockSize, base.realCandidateBlockSize),
    realKdaLayers: clampedInt(0, limits.realKdaLayers, base.realKdaLayers),
    realKvDtype: KvDtypeSchema,
  })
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
  const payloadRes = v.safeParse(RawPayloadSchema, raw)
  if (!payloadRes.success) return fallback
  const data = payloadRes.output

  const baseConfig = fallback.config
  const merged = { ...baseConfig } as Record<string, unknown>
  const src = data.config

  for (const key of Object.keys(baseConfig)) {
    if (!(key in src)) continue
    const expected = typeof (baseConfig as Record<string, unknown>)[key]
    const val = src[key]
    if (expected === 'number' && typeof val === 'number' && Number.isFinite(val)) merged[key] = val
    else if (expected === 'boolean' && typeof val === 'boolean') merged[key] = val
    else if (expected === 'string' && typeof val === 'string') merged[key] = val
  }

  // Strict enum checks + automatic legacy corpus migration (`jiu` -> `yue`)
  const modelRes = v.safeParse(ModelSchema, merged.model)
  const corpusRes = v.safeParse(CorpusSchema, merged.corpus)
  const recomputeRes = v.safeParse(RecomputeSchema, merged.recompute)
  if (!modelRes.success || !corpusRes.success || !recomputeRes.success) return fallback

  const clamped = v.parse(buildConfigClamps(baseConfig), merged)
  const config: Config = {
    ...(merged as unknown as Config),
    ...clamped,
    model: modelRes.output,
    corpus: corpusRes.output,
    recompute: recomputeRes.output,
  }

  // Cross-field invariants
  config.hisparseHotCapacity = Math.max(config.hisparseTopK, config.hisparseHotCapacity)
  config.gqaKvHeads = bound(Math.round(config.gqaKvHeads ?? 2), 1, Math.max(1, config.qHeads))
  config.realGqaKvHeads = bound(Math.round(config.realGqaKvHeads ?? 8), 1, config.realQHeads)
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
  const editedIdsSchema = v.array(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(config.vocabSize - 1)))
  const editedRes = v.safeParse(editedIdsSchema, data.editedIds)
  if (editedRes.success && editedRes.output.length === input.ids.length) {
    input.ids = editedRes.output.slice()
    input.edited = true
  }

  const token = v.parse(clampedInt(0, config.tokens, Math.min(fallback.token, config.tokens)), data.token)
  const head = v.parse(clampedInt(0, config.qHeads - 1, Math.min(fallback.head, config.qHeads - 1)), data.head)

  const focusRes = v.safeParse(v.object({ side: v.picklist(['P', 'D', 'R']), id: finiteNum() }), data.focus)
  const matchedStage = focusRes.success ? sides.find(s => s.side === focusRes.output.side) : undefined
  const focusStage = matchedStage ?? sides[0]
  const maxRankId = focusStage.tp * focusStage.pcp - 1
  const focusId = matchedStage && focusRes.success ? bound(Math.round(focusRes.output.id), 0, maxRankId) : 0
  const focus = { side: focusStage.side, id: focusId }
  const pages: Record<Side, number> = { P: 0, D: 0, R: 0 }
  pages[focus.side] = Math.floor(focus.id / pageSize)

  const example =
    typeof data.example === 'string' && (data.example === '' || data.example in examples) ? data.example : ''

  return { config, example, notice: '', token, input, head, focus, pages }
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
      const legacyKnown = new Set(['ranks', 'kvPool', 'studyNotes', 'embedding', 'weights', 'attention', 'notes'])
      if (shown.size > 0) {
        for (const key of valid) {
          if (!legacyKnown.has(key)) shown.add(key)
        }
      }
      return valid.filter(k => shown.has(k))
    }
    const objRes = v.safeParse(
      v.object({ shown: v.array(v.unknown()), known: v.optional(v.array(v.unknown())) }),
      parsed,
    )
    if (objRes.success) {
      const shown = new Set(objRes.output.shown.filter((item): item is T => typeof item === 'string' && validSet.has(item)))
      const known = new Set(
        (objRes.output.known ?? []).filter((k): k is string => typeof k === 'string'),
      )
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
  const res = v.safeParse(SavedRanksUISchema, raw)
  if (!res.success) {
    return { ...defaultRanksUI, compareRefs: { ...defaultRanksUI.compareRefs } }
  }
  return res.output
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

function pageToHash(page: AppPage): string {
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
    const pageRes = v.safeParse(
      v.picklist(['hisparse', 'parallelism', 'architecture-main', 'architecture-sparse', 'kvcache-manager']),
      saved,
    )
    if (pageRes.success) return pageRes.output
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
