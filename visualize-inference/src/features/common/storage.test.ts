import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { defaultExample, preset, update } from '../../state.ts'
import { deserializeRanksUI, deserializeState, parsePageHash, serializeState } from './storage.ts'

describe('localStorage config persistence helpers', () => {
  it('round-trips customized config, kvPool, layerwise, layers, focus, and edited token IDs', () => {
    let state = preset(defaultExample)
    state = update(state, {
      type: 'configure',
      changes: { kvPool: true, layerwise: true, layers: 3, tp: 4, pcp: 1, dcp: 2, sp: true, reqStartToken: 3, reqEndToken: 13 },
    })
    state = update(state, { type: 'token', value: 6 })
    state = update(state, { type: 'head', value: 3 })
    state = update(state, { type: 'select', side: 'P', id: 2 })
    state = update(state, { type: 'id', value: 42 })

    const raw = JSON.parse(JSON.stringify(serializeState(state)))
    const restored = deserializeState(raw)

    assert.equal(restored.config.kvPool, true)
    assert.equal(restored.config.layerwise, true)
    assert.equal(restored.config.layers, 3)
    assert.equal(restored.config.tp, 4)
    assert.equal(restored.config.pcp, 1)
    assert.equal(restored.config.dcp, 2)
    assert.equal(restored.config.sp, true)
    assert.equal(restored.config.reqStartToken, 3)
    assert.equal(restored.config.reqEndToken, 13)
    assert.equal(restored.token, 6)
    assert.equal(restored.head, 3)
    assert.deepEqual(restored.focus, { side: 'P', id: 2 })
    assert.equal(restored.input.edited, true)
    assert.equal(restored.input.ids[6], 42)
  })

  it('falls back safely to default preset on corrupted or invalid saved configs', () => {
    const fallback = preset(defaultExample)

    assert.deepEqual(deserializeState(null).config, fallback.config)
    assert.deepEqual(deserializeState('bad').config, fallback.config)
    assert.deepEqual(deserializeState({ config: { model: 'bogus' } }).config, fallback.config)

    // Invalid GQA TP=2, PCP=1, DCP=2 config must not wedge the page
    const invalid = {
      v: 1,
      example: '',
      config: { ...fallback.config, model: 'gqa', kvHeads: 2, tp: 2, pcp: 1, dcp: 2 },
      token: 0,
      head: 0,
      focus: { side: 'P', id: 0 },
    }
    assert.deepEqual(deserializeState(invalid).config, fallback.config)
  })

  it('clamps out-of-range focus rank, head, and layers cleanly when schema partially changes', () => {
    const base = preset(defaultExample)
    const restored = deserializeState({
      v: 1,
      example: 'full',
      config: { kvPool: true, layers: 99 },
      token: 999,
      head: 999,
      focus: { side: 'R', id: 999 },
    })

    assert.equal(restored.config.kvPool, true)
    assert.equal(restored.config.layers, 3)
    assert.equal(restored.config.reqStartToken, 0)
    assert.equal(restored.config.reqEndToken, 15)
    assert.equal(restored.token, base.config.tokens)
    assert.equal(restored.head, base.config.qHeads - 1)
    assert.equal(restored.focus.side, 'P')
    assert.equal(restored.focus.id, 0)
  })

  it('persists and sanitizes kvCompare toggle and per-stage compareRefs in Ranks UI state', () => {
    const restored = deserializeRanksUI({
      playback: { index: 3, id: 'step-3', overview: true },
      poolDetailsOpen: false,
      kvCompare: true,
      compareRefs: { P: 2, D: 1, R: -5 },
    })
    assert.equal(restored.kvCompare, true)
    assert.deepEqual(restored.compareRefs, { P: 2, D: 1, R: 0 })
    assert.equal(restored.poolDetailsOpen, false)

    // Legacy payload without kvCompare/compareRefs falls back cleanly
    const legacy = deserializeRanksUI({
      playback: { index: 1, id: 'init', overview: false },
      poolDetailsOpen: true,
    })
    assert.equal(legacy.kvCompare, false)
    assert.deepEqual(legacy.compareRefs, { P: 0, D: 0, R: 0 })
  })

  it('parses URL hash routes for top-level pages cleanly', () => {
    assert.equal(parsePageHash('#/hisparse'), 'hisparse')
    assert.equal(parsePageHash('#hisparse'), 'hisparse')
    assert.equal(parsePageHash('#/architecture'), 'architecture-main')
    assert.equal(parsePageHash('#/architecture/main-kv'), 'architecture-main')
    assert.equal(parsePageHash('#model'), 'architecture-main')
    assert.equal(parsePageHash('#/architecture/sparse'), 'architecture-sparse')
    assert.equal(parsePageHash('#/sparse'), 'architecture-sparse')
    assert.equal(parsePageHash('#/kvcache-manager'), 'kvcache-manager')
    assert.equal(parsePageHash('#/kvmanager'), 'kvcache-manager')
    assert.equal(parsePageHash('#/kv-manager'), 'kvcache-manager')
    assert.equal(parsePageHash('#/parallelism'), 'parallelism')
    assert.equal(parsePageHash('#/cp'), 'parallelism')
    assert.equal(parsePageHash('#/unknown'), null)
    assert.equal(parsePageHash(''), null)
  })

  it('round-trips global architecture head/CSA and real-scale KV fields cleanly', () => {
    let state = preset(defaultExample)
    state = update(state, {
      type: 'configure',
      changes: {
        qHeads: 12,
        gqaKvHeads: 4,
        csaCompressRatio: 3,
        csaTopK: 6,
        csaCandidateTopKBlocks: 3,
        csaCandidateBlockSize: 2,
        csaSlidingWindow: 5,
        realContextLen: 1048576,
        realBlockSize: 11776,
        realQHeads: 64,
        realGqaKvHeads: 8,
        realHeadDim: 128,
        realTpSize: 16,
        realAttnLayers: 78,
        realIndexerLayers: 21,
        realCandidateTopKBlocks: 1024,
        realCandidateBlockSize: 8,
        realKdaLayers: 34,
        realKvDtype: 'fp8',
      },
    })
    const restored = deserializeState(JSON.parse(JSON.stringify(serializeState(state))))
    assert.equal(restored.config.qHeads, 12)
    assert.equal(restored.config.gqaKvHeads, 4)
    assert.equal(restored.config.csaCompressRatio, 3)
    assert.equal(restored.config.csaTopK, 6)
    assert.equal(restored.config.csaCandidateTopKBlocks, 3)
    assert.equal(restored.config.csaCandidateBlockSize, 2)
    assert.equal(restored.config.csaSlidingWindow, 5)
    assert.equal(restored.config.realContextLen, 1048576)
    assert.equal(restored.config.realBlockSize, 11776)
    assert.equal(restored.config.realTpSize, 16)
    assert.equal(restored.config.realAttnLayers, 78)
    assert.equal(restored.config.realIndexerLayers, 21)
    assert.equal(restored.config.realCandidateTopKBlocks, 1024)
    assert.equal(restored.config.realCandidateBlockSize, 8)
    assert.equal(restored.config.realKdaLayers, 34)
    assert.equal(restored.config.realKvDtype, 'fp8')
  })
})
