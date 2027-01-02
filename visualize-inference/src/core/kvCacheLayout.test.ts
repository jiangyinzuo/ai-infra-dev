import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  ALL_KV_CACHE_LAYOUTS,
  computeLayoutAxisDetails,
  getKVCacheLayoutSpec,
  getModeLayoutPolicy,
} from './kvCacheLayout.ts'

describe('vLLM KVCacheLayout 5D axis permutations and mode eligibility', () => {
  it('defines all 6 RFC #42082 layouts with exact compactness and outermost flags', () => {
    assert.equal(ALL_KV_CACHE_LAYOUTS.length, 6)

    const lbnhc = getKVCacheLayoutSpec('LBNHC')
    assert.deepEqual(lbnhc.physicalAxes, ['L', 'B', 'N', 'H', 'C'])
    assert.deepEqual(lbnhc.layerViewAxes, ['B', 'N', 'H', 'C'])
    assert.equal(lbnhc.isLayerCompact, true)
    assert.equal(lbnhc.isBlockCompact, true)
    assert.equal(lbnhc.isBlockOutermost, false)

    const blhnc = getKVCacheLayoutSpec('BLHNC')
    assert.deepEqual(blhnc.physicalAxes, ['B', 'L', 'H', 'N', 'C'])
    assert.deepEqual(blhnc.layerViewAxes, ['B', 'H', 'N', 'C'])
    assert.equal(blhnc.isLayerCompact, false)
    assert.equal(blhnc.isBlockCompact, true)
    assert.equal(blhnc.isBlockOutermost, true)

    const lhbnc = getKVCacheLayoutSpec('LHBNC')
    assert.equal(lhbnc.isBlockCompact, false)
    assert.equal(lhbnc.isLayerCompact, true)

    const bhlnc = getKVCacheLayoutSpec('BHLNC')
    assert.equal(bhlnc.isBlockCompact, false)
    assert.equal(bhlnc.isBlockOutermost, true)
  })

  it('enforces real vLLM / vLLM-Ascend layout restrictions per mode', () => {
    assert.equal(getModeLayoutPolicy('paged').allowedLayouts.length, 6)
    assert.equal(getModeLayoutPolicy('paged').defaultLayout, 'LBNHC')

    // PA_NZ GQA formats require is_block_compact (reject LHBNC / BHLNC) and default to LBHNC
    for (const fmt of ['int8_c8', 'c8_mxfp'] as const) {
      const nzPolicy = getModeLayoutPolicy('paged', fmt)
      assert.deepEqual(nzPolicy.allowedLayouts, ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC'])
      assert.equal(nzPolicy.defaultLayout, 'LBHNC')
      assert.ok(nzPolicy.disabledReason(getKVCacheLayoutSpec('LHBNC')) !== null)
      assert.ok(nzPolicy.disabledReason(getKVCacheLayoutSpec('BHLNC')) !== null)
    }

    // Mixed HNC requires is_block_compact
    const glm53 = getModeLayoutPolicy('glm53')
    assert.deepEqual(glm53.allowedLayouts, ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC'])
    assert.ok(glm53.disabledReason(getKVCacheLayoutSpec('LHBNC')) !== null)
    assert.ok(glm53.disabledReason(getKVCacheLayoutSpec('BHLNC')) !== null)

    // Kimi K3.1 without HiSparse: all groups HBM-resident, default BLHNC (950DT), allows any block-compact layout
    const kimiNoHisparse = getModeLayoutPolicy('kimi_k31')
    assert.deepEqual(kimiNoHisparse.allowedLayouts, ['LBNHC', 'LBHNC', 'BLHNC', 'BLNHC'])
    assert.equal(kimiNoHisparse.defaultLayout, 'BLHNC')
    assert.equal(kimiNoHisparse.hostFixedLayout, null)

    // HiSparse device pool requires is_block_outermost + fixed LBNHC host pool
    const kimi = getModeLayoutPolicy('kimi_k31_hisparse')
    assert.deepEqual(kimi.allowedLayouts, ['BLHNC', 'BLNHC'])
    assert.equal(kimi.defaultLayout, 'BLHNC')
    assert.equal(kimi.hostFixedLayout, 'LBNHC')
    assert.ok(kimi.disabledReason(getKVCacheLayoutSpec('LBNHC')) !== null)

    const flashHisparse = getModeLayoutPolicy('hisparse')
    assert.deepEqual(flashHisparse.allowedLayouts, ['BLHNC'])
    assert.equal(flashHisparse.hostFixedLayout, 'LBNHC')
  })

  it('computes exact byte strides for both layer-outermost (LBNHC/LBHNC) and block-outermost (BLHNC/BLNHC)', () => {
    // GQA example: L=32, B=20, H=8, N=128, C=512 B -> 1 layer page = 8*128*512 = 512 KiB
    const gqaDims = { L: 32, B: 20, H: 8, N: 128, C: 512, sharedSlabStrideBytes: 32 * 512 * 1024 }

    const lbnhc = computeLayoutAxisDetails(getKVCacheLayoutSpec('LBNHC'), gqaDims)
    assert.equal(lbnhc.headStrideBytes, 512)
    assert.equal(lbnhc.tokenStrideBytes, 8 * 512) // NHD: token stride skips H heads
    assert.equal(lbnhc.blockStrideBytes, 512 * 1024)
    assert.equal(lbnhc.layerStrideBytes, 20 * 512 * 1024)

    const lbhnc = computeLayoutAxisDetails(getKVCacheLayoutSpec('LBHNC'), gqaDims)
    assert.equal(lbhnc.tokenStrideBytes, 512)
    assert.equal(lbhnc.headStrideBytes, 128 * 512) // HND: head stride skips N tokens
    assert.equal(lbhnc.blockStrideBytes, 512 * 1024)
    assert.equal(lbhnc.layerStrideBytes, 20 * 512 * 1024)

    // HiSparse shared slab example: Kimi K3.1 Indexer (L=24, B=24, H=1, N=128, C=132 B, sharedSlab=820 KiB)
    const kimiDims = { L: 24, B: 24, H: 1, N: 128, C: 132, sharedSlabStrideBytes: 820 * 1024 }
    const blhnc = computeLayoutAxisDetails(getKVCacheLayoutSpec('BLHNC'), kimiDims)
    const blnhc = computeLayoutAxisDetails(getKVCacheLayoutSpec('BLNHC'), kimiDims)
    assert.equal(blhnc.layerStrideBytes, 128 * 132)
    assert.equal(blhnc.blockStrideBytes, 820 * 1024)
    // When H=1, BLHNC and BLNHC have identical byte strides for L and B
    assert.equal(blnhc.layerStrideBytes, blhnc.layerStrideBytes)
    assert.equal(blnhc.blockStrideBytes, blhnc.blockStrideBytes)
  })
})
