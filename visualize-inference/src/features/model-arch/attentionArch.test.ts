import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import katex from 'katex'
import { validate } from '../../core/layout.ts'
import { defaultExample, preset, update } from '../../state.ts'
import {
  ARCH_ORDER,
  ATTENTION_ARCH_META,
  DEFAULT_ARCH_PARAMS,
  MAX_GRID_DISPLAY_TOKENS,
  buildRealScaleFormulas,
  buildTeachingGridBundle,
  computeAttentionMetrics,
  defaultCsaSelectedSlots,
  formatBytes,
  normalizeParams,
  safeQHeadChangeset,
  validGqaKvHeadOptions,
} from './attentionArch.ts'

describe('attentionArch calculations and teaching matrix grids', () => {
  it('computes exact KV cache bytes per token and compression ratios across all 5 architectures', () => {
    const metrics = computeAttentionMetrics({
      qHeads: 64,
      gqaKvHeads: 8,
      headDim: 128,
      mlaLatentDim: 512,
      mlaRopeDim: 64,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 2048,
      contextLen: 32768,
      dtype: 'bf16',
    })

    assert.equal(metrics.mha.bytesPerTokenPerLayer, 32768)
    assert.equal(metrics.mha.kvCompressionVsMha, 1)
    assert.equal(metrics.mha.storedSlots, 32768)

    assert.equal(metrics.gqa.bytesPerTokenPerLayer, 4096)
    assert.equal(metrics.gqa.kvCompressionVsMha, 8)

    assert.equal(metrics.mqa.bytesPerTokenPerLayer, 512)
    assert.equal(metrics.mqa.kvCompressionVsMha, 64)

    assert.equal(metrics.mla.bytesPerTokenPerLayer, 1152)
    assert.equal(metrics.mla.storedSlots, 32768)
    assert.ok(Math.abs(metrics.mla.kvCompressionVsMha - 32768 / 1152) < 1e-9)

    assert.equal(metrics.csa.bytesPerTokenPerLayer, 640)
    assert.equal(metrics.csa.compressedSlots, 16384)
    assert.equal(metrics.csa.tailSlots, 0)
    assert.equal(metrics.csa.storedSlots, 16384)
    assert.equal(metrics.csa.totalKvBytesPerLayer, 16384 * 640 * 2)

    assert.equal(metrics.csa.decodeMainReadBytes, 2048 * 512 * 2)
    assert.equal(metrics.csa.decodeIndexerReadBytes, 16384 * 128 * 2)
    assert.equal(metrics.csa.decodeReadBytesPerLayer, 6 * 1024 * 1024)
    assert.ok(metrics.csa.decodeReadBytesPerLayer < metrics.mla.decodeReadBytesPerLayer)

    // CSA2: FP4 Main (288B) + MXFP4 Indexer (68B) + FP8 SWA (4096 * 528B) -> strictly smaller than CSA BF16
    assert.equal(metrics.csa2.totalKvBytesPerLayer, 16384 * (288 + 68) + 4096 * 528)
    assert.ok(metrics.csa2.totalKvBytesPerLayer < metrics.csa.totalKvBytesPerLayer)
    assert.ok(metrics.csa2.decodeReadBytesPerLayer < metrics.csa.decodeReadBytesPerLayer)

    // KDA: constant O(1) recurrent FP32 state + short conv state independent of L
    const expectedKdaBytes = 64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 2
    assert.equal(metrics.kda.totalKvBytesPerLayer, expectedKdaBytes)
    const metricsLong = computeAttentionMetrics({
      ...DEFAULT_ARCH_PARAMS,
      qHeads: 64,
      headDim: 128,
      contextLen: 131072,
    })
    assert.equal(metricsLong.kda.totalKvBytesPerLayer, expectedKdaBytes)
    assert.ok(metricsLong.kda.kvCompressionVsMha > metrics.kda.kvCompressionVsMha)
  })

  it('tracks CSA unpaired tail slots accurately when contextLen is not divisible by r', () => {
    const metrics = computeAttentionMetrics({
      ...DEFAULT_ARCH_PARAMS,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 4096,
      contextLen: 1001,
      dtype: 'fp8',
    })

    assert.equal(metrics.csa.compressedSlots, 500)
    assert.equal(metrics.csa.tailSlots, 1)
    assert.equal(metrics.csa.storedSlots, 501)
    assert.equal(metrics.csa.decodeReadSlots, 501)
    assert.equal(metrics.csa.decodeMainReadBytes, 501 * 512)
    assert.equal(metrics.csa.decodeIndexerReadBytes, 500 * 128)
    assert.equal(metrics.csa.totalKvBytesPerLayer, 500 * (512 + 128) + 1 * 512)
  })

  it('builds exact teaching matrix grids from global state with Q->KV mapping, KV merge status, and CSA token compression', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: { tokens: 15, qHeads: 8, gqaKvHeads: 2, csaCompressRatio: 2, csaTopK: 4 },
    })

    const bundle = buildTeachingGridBundle(state.config, state.input.characters, 14, 5, 'prefill')

    // Token 14 out of 15 (0..14) with r=2 is the unpaired Tail token
    assert.equal(bundle.displayedTokens, 15)
    assert.equal(bundle.activeToken, 14)
    assert.equal(bundle.activeHead, 5)
    assert.equal(bundle.activeIsTail, true)
    assert.equal(bundle.activeCsaSlot, null)

    // MHA: 8Q -> 8KV, split K+V, 15 rows
    assert.equal(bundle.specs.mha.kvHeads, 8)
    assert.equal(bundle.specs.mha.kvStorageKind, 'split')
    assert.equal(bundle.specs.mha.kvRows, 15)
    assert.equal(bundle.specs.mha.trace.targetKvHead, 5)
    assert.equal(bundle.specs.mha.trace.kvMerged, false)
    assert.equal(bundle.specs.mha.trace.tokenCompressed, false)

    // GQA: 8Q -> 2KV, Q5 belongs to group 1 (Q4..Q7)
    assert.equal(bundle.specs.gqa.kvHeads, 2)
    assert.equal(bundle.specs.gqa.trace.targetKvHead, 1)
    assert.deepEqual(bundle.specs.gqa.trace.siblingQHeads, [4, 5, 6, 7])
    assert.equal(bundle.specs.gqa.kvRows, 15)
    assert.equal(bundle.specs.gqa.kvCellCompressionVsMha, 4)

    // MQA: 8Q -> 1KV, all Q heads share KV0, split K+V, 15 rows
    assert.equal(bundle.specs.mqa.kvHeads, 1)
    assert.equal(bundle.specs.mqa.kvStorageKind, 'split')
    assert.equal(bundle.specs.mqa.trace.targetKvHead, 0)
    assert.equal(bundle.specs.mqa.trace.siblingQHeads.length, 8)
    assert.equal(bundle.specs.mqa.kvCellCompressionVsMha, 8)

    // MLA: merged [C^KV | k^R], still 15 rows (NOT token-compressed)
    assert.equal(bundle.specs.mla.kvStorageKind, 'merged_mla')
    assert.equal(bundle.specs.mla.trace.kvMerged, true)
    assert.equal(bundle.specs.mla.trace.tokenCompressed, false)
    assert.equal(bundle.specs.mla.kvRows, 15)

    // CSA: merged [KV~ | k_idx], token-compressed 2:1 -> 7 compressed rows + 1 Tail row
    assert.equal(bundle.specs.csa.kvStorageKind, 'merged_csa')
    assert.equal(bundle.specs.csa.trace.kvMerged, true)
    assert.equal(bundle.specs.csa.trace.tokenCompressed, true)
    assert.equal(bundle.specs.csa.kvRows, 7)
    assert.equal(bundle.specs.csa.csaSlots.length, 7)
    assert.equal(bundle.specs.csa.csaTailSlots.length, 1)
    assert.equal(bundle.specs.csa.csaTailSlots[0].tokenIndex, 14)
    assert.ok(bundle.specs.csa.totalKvCells < bundle.specs.mla.totalKvCells)

    // CSA2: FP4 half-width far compressed KV + MXFP4 idx + near FP8 SWA window
    assert.equal(bundle.specs.csa2.kvStorageKind, 'merged_csa2')
    assert.equal(bundle.specs.csa2.kvRows, 7)
    assert.equal(bundle.specs.csa2.csa2SwaWindow, 4)
    assert.equal(bundle.specs.csa2.trace.kvMerged, true)
    assert.equal(bundle.specs.csa2.trace.tokenCompressed, true)
    assert.ok(bundle.specs.csa2.totalKvCells < bundle.specs.csa.totalKvCells)

    // KDA: fixed O(1) recurrent state (headDim rows x qHeads*valueDim cols) independent of token length
    assert.equal(bundle.specs.kda.kvStorageKind, 'recurrent_kda')
    assert.equal(bundle.specs.kda.kvRows, state.config.headDim)
    assert.equal(bundle.specs.kda.trace.kvMerged, true)
    assert.equal(bundle.specs.kda.trace.tokenCompressed, true)
    assert.equal(bundle.specs.kda.trace.targetKvHead, 5)
    const longerState = update(state, { type: 'configure', changes: { tokens: 20 } })
    const longerBundle = buildTeachingGridBundle(longerState.config, longerState.input.characters, 19, 5, 'prefill')
    assert.equal(longerBundle.specs.kda.totalKvCells, bundle.specs.kda.totalKvCells)
    assert.equal(longerBundle.specs.kda.kvRows, bundle.specs.kda.kvRows)

    // Decode phase switches Q rows from 15 to 1 while keeping full KV cache rows
    const decodeBundle = buildTeachingGridBundle(state.config, state.input.characters, 4, 2, 'decode')
    assert.equal(decodeBundle.activeIsTail, false)
    assert.equal(decodeBundle.activeCsaSlot, 2)
    for (const id of ARCH_ORDER) {
      assert.equal(decodeBundle.specs[id].qRows, 1)
    }
  })

  it('caps displayed matrix rows cleanly for long global token sequences while preserving exact full totals', () => {
    const state = preset('poem')
    const bundle = buildTeachingGridBundle(state.config, state.input.characters, 3, 0, 'prefill')
    assert.equal(bundle.truncated, true)
    assert.equal(bundle.displayedTokens, MAX_GRID_DISPLAY_TOKENS)
    assert.equal(bundle.specs.mha.fullStoredRows, state.config.tokens)
    assert.equal(bundle.specs.csa.fullCompressedRows, Math.floor(state.config.tokens / state.config.csaCompressRatio))
  })

  it('keeps global Config valid across all pages when changing qHeads via safeQHeadChangeset', () => {
    const base = preset(defaultExample)
    for (const qHeads of [2, 3, 4, 6, 8, 12, 16]) {
      const next = update(base, { type: 'configure', changes: safeQHeadChangeset(base.config, qHeads) })
      assert.equal(next.config.qHeads, qHeads)
      assert.equal(validate(next.config), '')
    }
  })

  it('selects deterministic Top-K CSA slots including active slot when within budget', () => {
    const picked = defaultCsaSelectedSlots(8, 3, 4)
    assert.equal(picked.length, 3)
    assert.ok(picked.includes(7)) // latest
    assert.ok(picked.includes(0)) // sink/prefix anchor
    assert.ok(picked.includes(4)) // active token's compressed slot
  })

  it('normalizes GQA KV heads and formats byte sizes cleanly', () => {
    assert.deepEqual(validGqaKvHeadOptions(8), [2, 4])
    assert.deepEqual(validGqaKvHeadOptions(12), [2, 3, 4, 6])
    const normalized = normalizeParams({ ...DEFAULT_ARCH_PARAMS, qHeads: 8, gqaKvHeads: 16 })
    assert.equal(normalized.gqaKvHeads, 4)
    assert.equal(formatBytes(512), '512 B')
    assert.equal(formatBytes(4096), '4.0 KiB')
    assert.equal(formatBytes(6 * 1024 * 1024), '6.0 MiB')
    assert.equal(formatBytes(1024 ** 3), '1.00 GiB')
    for (const id of ARCH_ORDER) {
      assert.ok(ATTENTION_ARCH_META[id].shortName.length > 0)
    }
  })

  it('renders every display and inline LaTeX expression in metadata and grid traces cleanly via KaTeX', () => {
    const base = preset(defaultExample)
    const bundle = buildTeachingGridBundle(base.config, base.input.characters, 5, 3, 'decode')
    const inlineTexts: string[] = []
    for (const id of ARCH_ORDER) {
      const m = ATTENTION_ARCH_META[id]
      assert.ok(m.kvPerTokenFormulaCode.includes('='))
      for (const expr of [m.attentionFormulaPrefillTex, m.attentionFormulaDecodeTex]) {
        const html = katex.renderToString(expr, { output: 'mathml', displayMode: true })
        assert.ok(html.includes('<math'))
      }
      const realFormulas = buildRealScaleFormulas(DEFAULT_ARCH_PARAMS)[id]
      assert.ok(realFormulas.kvPerTokenNumeric.startsWith('= '))
      assert.ok(realFormulas.totalKvNumeric.startsWith('= '))
      assert.ok(realFormulas.decodeReadNumeric.startsWith('= '))
      inlineTexts.push(
        m.tagline,
        m.compressionAxis,
        m.headMappingSummary,
        m.needsAbsorption,
        m.kvWriteStatefulness,
        m.outputProjection,
        m.highlights.essence,
        m.highlights.phaseBehavior,
        m.highlights.systemImpact,
        bundle.specs[id].trace.ratioLabel,
        bundle.specs[id].trace.kvMergedLabel,
        bundle.specs[id].trace.tokenCompressedLabel,
        bundle.specs[id].trace.summaryText,
      )
    }
    let inlineCount = 0
    for (const text of inlineTexts) {
      for (const match of text.matchAll(/\$([^$]+)\$/g)) {
        const html = katex.renderToString(match[1], { output: 'mathml', displayMode: false })
        assert.ok(html.includes('<math'))
        inlineCount += 1
      }
    }
    assert.ok(inlineCount > 40)
  })
})
