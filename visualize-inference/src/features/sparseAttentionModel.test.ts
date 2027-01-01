import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { defaultExample, preset, update } from '../state.ts'
import {
  DEEPSEEK_V32_LAYERS,
  DEEPSEEK_V41_FLASH_TOTAL_LAYERS,
  DEEPSEEK_V4_FLASH_TOTAL_LAYERS,
  DSV41_FLASH_PURE_SWA_LAYERS,
  DSV41_FLASH_QLI_GROUP_STRIDE,
  DSV41_FLASH_QSLI_GROUP_STRIDE,
  GLM53_FLASH_TOTAL_LAYERS,
  GLM53_LAYERS,
  GLM_INDEX_SKIP_TOPK_OFFSET,
  GLM_INDEX_TOPK_FREQ,
  SPARSE_ARCH_ORDER,
  buildSparseAllLayersBundle,
  buildSparseRealScaleMetrics,
  deepseekV41FlashTopology,
  deepseekV4FlashTopology,
  glm53FlashKPoolLayerIds,
  glmIndexLeaderLayerIds,
  glmShouldReuseTopK,
} from './sparseAttentionModel.ts'

describe('sparseAttentionModel per-model real topologies and real-scale indexer metrics', () => {
  it('follows the real fixed 1:3 GLM-5.3 IndexShare schedule (index_topk_freq=4, offset=2)', () => {
    assert.equal(GLM_INDEX_TOPK_FREQ, 4)
    assert.equal(GLM_INDEX_SKIP_TOPK_OFFSET, 2)
    const leaders78 = glmIndexLeaderLayerIds(GLM53_LAYERS)
    assert.equal(leaders78.length, 21)
    assert.equal(leaders78[0], 0)
    assert.equal(leaders78[1], 1)
    assert.equal(leaders78[2], 5)
    assert.equal(leaders78[leaders78.length - 1], 77)
    assert.equal(glmShouldReuseTopK(0), false)
    assert.equal(glmShouldReuseTopK(1), false)
    assert.equal(glmShouldReuseTopK(2), true)
    assert.equal(glmShouldReuseTopK(5), false)
  })

  it('matches exact real per-model layer topologies for GLM-5.3-Flash, DeepSeek-V4-Flash, and DeepSeek-V4.1-Flash', () => {
    // GLM-5.3-Flash: 45 layers = 11 Sparse MLA + KPool (layer % 4 === 3) + 34 KDA
    const kpoolIds = glm53FlashKPoolLayerIds()
    assert.equal(GLM53_FLASH_TOTAL_LAYERS, 45)
    assert.deepEqual(kpoolIds, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43])

    // DeepSeek-V4-Flash: 40 layers = 2 pure SWA + 19 C4 QLI + 19 C128
    const v4 = deepseekV4FlashTopology()
    assert.equal(DEEPSEEK_V4_FLASH_TOTAL_LAYERS, 40)
    assert.deepEqual(v4.pureSwaLayerIds, [0, 1])
    assert.equal(v4.c4QliLayerIds.length, 19)
    assert.equal(v4.c128LayerIds.length, 19)

    // DeepSeek-V4.1-Flash: 40 layers exact config
    assert.equal(DSV41_FLASH_PURE_SWA_LAYERS, 2)
    assert.equal(DSV41_FLASH_QLI_GROUP_STRIDE, 6)
    assert.equal(DSV41_FLASH_QSLI_GROUP_STRIDE, 4)
    const v41 = deepseekV41FlashTopology(DEEPSEEK_V41_FLASH_TOTAL_LAYERS)
    assert.deepEqual(v41.pureSwaLayerIds, [0, 1])
    assert.deepEqual(v41.kvSourceLayerIds, [2, 8, 14, 20])
    assert.deepEqual(v41.qsliLayerIds, [24, 28, 32, 36])
    assert.deepEqual(v41.indexSourceLayerIds, [2, 8, 14, 20, 24, 28, 32, 36])
    assert.equal(v41.candidateSourceLayer, 20)
  })

  it('builds each architecture with its own real layer count, switches GLM-5.3 vs DeepSeek-V3.2, and naturally includes Block 0 in CSA2 default selection', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: {
        tokens: 16,
        csaCompressRatio: 2,
        csaTopK: 3,
        csaCandidateTopKBlocks: 3,
        csaCandidateBlockSize: 2,
        csaSlidingWindow: 4,
      },
    })

    const bundleGlm = buildSparseAllLayersBundle(state.config, state.input.characters, undefined, 'glm53')
    assert.equal(bundleGlm.matrices.dsa_sfa.rows.length, GLM53_LAYERS)
    assert.equal(bundleGlm.dsaIndexerLayers, 21)
    assert.equal(bundleGlm.matrices.dsa_sfa.rows[0].role, 'leader')
    assert.equal(bundleGlm.matrices.dsa_sfa.rows[2].role, 'follower')
    assert.equal(bundleGlm.matrices.dsa_sfa.rows[2].indexSourceLayer, 1)

    const bundleV32 = buildSparseAllLayersBundle(state.config, state.input.characters, undefined, 'deepseek_v32')
    assert.equal(bundleV32.matrices.dsa_sfa.rows.length, DEEPSEEK_V32_LAYERS)
    assert.equal(bundleV32.dsaIndexerLayers, 61)
    assert.ok(bundleV32.matrices.dsa_sfa.rows.every(r => r.role === 'independent'))

    // KPool (GLM-5.3-Flash): 45 layers total, 11 KPool + 34 KDA
    const kpool = bundleGlm.matrices.kpool
    assert.equal(kpool.rows.length, 45)
    assert.equal(kpool.defaultLayerIndex, 3)
    assert.equal(kpool.rows[0].role, 'kda_linear')
    assert.equal(kpool.rows[3].role, 'independent')
    assert.equal(kpool.rows[3].cells.filter(c => c === 'selected').length, 3 * 2)

    // CSA (DeepSeek-V4-Flash): 40 layers total = 2 pure SWA + 19 C4 QLI + 19 C128
    const csa = bundleGlm.matrices.csa_qli
    assert.equal(csa.rows.length, 40)
    assert.equal(csa.defaultLayerIndex, 2)
    assert.equal(csa.rows[0].role, 'swa_only')
    assert.equal(csa.rows[2].role, 'independent')
    assert.equal(csa.rows[3].role, 'c128_dense')
    assert.equal(csa.rows[3].compressRatio, 128)
    assert.deepEqual(csa.rows[3].selectedIndices, [])
    assert.equal(csa.rows[2].cells.filter(c => c === 'selected').length, 3)

    // When num_tokens >= 128, C128 layers actually emit ⌊num_tokens/128⌋ Main KV states
    const longState = update(state, { type: 'configure', changes: { tokens: 140 } })
    const longBundle = buildSparseAllLayersBundle(longState.config, longState.input.characters, undefined, 'glm53')
    assert.deepEqual(longBundle.matrices.csa_qli.rows[3].selectedIndices, [0])
    assert.match(longBundle.matrices.csa_qli.rows[3].roleBadge, /1 行直读/)
    assert.match(longBundle.matrices.csa_qli.rows[3].summaryLine, /12\/128/)

    // CSA2 (DeepSeek-V4.1-Flash): 40 layers, exact compress_ratios = [0,0] + [2]*18 + [1]*20
    const csa2 = bundleGlm.matrices.csa2_qsli
    assert.equal(csa2.rows.length, 40)
    assert.equal(csa2.defaultLayerIndex, 24)
    assert.ok(csa2.selectedBlockIds?.includes(0), `expected Block 0 in default CSA2 candidate blocks, got ${csa2.selectedBlockIds}`)
    assert.equal(csa2.rows[0].role, 'swa_only')
    assert.equal(csa2.rows[0].compressRatio, 0)
    assert.equal(csa2.rows[2].role, 'qli_source')
    assert.equal(csa2.rows[2].compressRatio, 2)
    assert.equal(csa2.rows[2].usesCandidateFilter, false)
    assert.equal(csa2.rows[20].role, 'candidate_source')
    assert.equal(csa2.rows[20].compressRatio, 1)
    assert.equal(csa2.rows[20].usesCandidateFilter, false) // Layer 20 FULL-SCANS all blocks!
    assert.equal(csa2.rows[21].usesCandidateFilter, false) // Layers 21..23 reuse Layer 20 Top-K
    assert.equal(csa2.rows[24].role, 'qsli_refine')
    assert.equal(csa2.rows[24].compressRatio, 1)
    assert.equal(csa2.rows[24].usesCandidateFilter, true) // Stage-2 QSLI skips pruned blocks!
    assert.equal(csa2.rows[26].role, 'follower')
    assert.equal(csa2.rows[26].kvSourceLayer, 20)
    assert.equal(csa2.rows[26].indexSourceLayer, 24)
    assert.equal(csa2.rows[26].usesCandidateFilter, true)
    assert.notDeepEqual(csa2.rows[24].selectedIndices, csa2.rows[28].selectedIndices)

    for (const id of SPARSE_ARCH_ORDER) {
      const mat = bundleGlm.matrices[id]
      assert.equal(mat.tokenHeaders.length, mat.totalGridUnits)
      assert.equal(mat.columns.reduce((acc, col) => acc + col.span, 0), mat.totalGridUnits)
    }
  })

  it('computes real-scale NPU indexer memory and Decode scan using each production model own layer count', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: {
        realContextLen: 131072,
        realCandidateTopKBlocks: 2048,
        realCandidateBlockSize: 8,
        csaCompressRatio: 2,
        realKvDtype: 'fp8',
      },
    })

    const snapGlm = buildSparseRealScaleMetrics(state.config, 512, 'glm53')
    assert.deepEqual(
      snapGlm.chartItems.map(item => item.key),
      ['deepseek_v32', 'glm53', 'kpool', 'csa_qli', 'csa2_qsli'],
    )
    assert.equal(snapGlm.chartItems[0].totalIndexerBytes, 61 * 131072 * 132)
    assert.equal(snapGlm.chartItems[1].totalIndexerBytes, 21 * 131072 * 132)
    assert.equal(snapGlm.items.dsa_sfa.totalIndexerBytes, 21 * 131072 * 132)
    assert.equal(snapGlm.items.kpool.totalIndexerBytes, 11 * (65536 * 132 + 2048))
    assert.equal(snapGlm.items.csa_qli.totalIndexerBytes, 19 * 65536 * 128)
    assert.equal(snapGlm.items.csa2_qsli.totalIndexerBytes, (3 * 65536 + 131072) * 68)
    assert.equal(snapGlm.items.csa2_qsli.decodeIndexScanBytes, (3 * 65536 + 131072 + 4 * 16384) * 68)

    const snapV32 = buildSparseRealScaleMetrics(state.config, 512, 'deepseek_v32')
    assert.equal(snapV32.items.dsa_sfa.totalIndexerBytes, 61 * 131072 * 132)
    assert.equal(snapV32.chartItems.length, 5)

    for (const item of snapGlm.chartItems) {
      assert.ok(item.memoryFormulaNumeric.startsWith('= '))
      assert.ok(item.scanFormulaNumeric.startsWith('= '))
      assert.ok(!item.memoryFormulaSymbolic.includes('cdiv'))
    }
  })
})
