import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../state.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot, type KvManagerMode } from './kvManagerModel.ts'
import { buildMemoryAnatomyView, getSupportedKernelBlockSizes } from './kvMemoryAnatomy.ts'

describe('kvMemoryAnatomy physical slab, FreeQueue, 5D Layout, and Kernel Block invariants', () => {
  const modes: readonly KvManagerMode[] = [
    'paged',
    'glm53',
    'glm53_c8_hisparse',
    'glm53_flash',
    'hisparse',
    'kimi_k31',
    'kimi_k31_hisparse',
  ]

  for (const mode of modes) {
    it(`builds consistent Slab segments, FreeQueue, and Kernel Blocks in "${mode}" mode`, () => {
      const base = preset(defaultExample)
      const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS[mode] })
      const snap = buildKvManagerSnapshot(mode, state.config)
      const view = buildMemoryAnatomyView(snap, null, null)

      assert.equal(view.strideBytes, snap.strideBytes)
      const segSum = view.slabSegments.reduce((s, seg) => s + seg.bytes, 0)
      assert.equal(segSum, snap.strideBytes)
      assert.ok(view.kernelBlocks.length >= 1)

      const fq = view.freeQueueSummary
      assert.equal(fq.nullCount + fq.pinnedCount + fq.cachedEvictableCount + fq.cleanFreeCount, snap.physicalBlocks.length)
      assert.equal(fq.nullCount, 1)
      assert.equal(fq.cachedEvictableCount, 2)
      assert.ok(fq.cleanFreeCount >= 6)
      assert.equal(fq.pinnedBlocks.length, fq.pinnedCount)
      assert.equal(fq.cleanFreeIds.length, fq.cleanFreeCount)
      assert.equal(fq.cachedFreeBlocks.length, fq.cachedEvictableCount)
      assert.deepEqual([...fq.cleanFreeIds, ...fq.cachedFreeBlocks.map(b => b.blockId)], snap.freeQueueIds)
      for (const id of fq.cleanFreeIds) {
        const blk = snap.physicalBlocks.find(b => b.blockId === id)!
        assert.equal(blk.refCount, 0)
        assert.equal(blk.blockHash, null)
      }
      for (const cb of fq.cachedFreeBlocks) {
        const blk = snap.physicalBlocks.find(b => b.blockId === cb.blockId)!
        assert.equal(blk.refCount, 0)
        assert.notEqual(blk.blockHash, null)
      }
      assert.equal(snap.physicalBlocks.length % 4, 0)
      const firstFreeId = snap.physicalBlocks.find(b => b.state === 'free')!.blockId
      const lastActiveId = [...snap.physicalBlocks].reverse().find(b => b.state === 'shared' || b.state === 'active')!.blockId
      assert.ok(firstFreeId < lastActiveId, `Expected scattered free slabs (${firstFreeId} < ${lastActiveId})`)
    })
  }

  it('expands 1 Physical Block into M contiguous Kernel Blocks when kernel_block_size < block_size', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 128 } })
    const snap = buildKvManagerSnapshot('paged', state.config)

    assert.deepEqual(getSupportedKernelBlockSizes(128), [128, 64, 32, 16])

    const targetPhysId = snap.requests[0].tables['full-attn'][0].physicalBlockId
    const view16 = buildMemoryAnatomyView(snap, targetPhysId, 16)
    assert.equal(view16.subBlocksPerLogicalPage, 8)
    assert.equal(view16.kernelBlocks.length, 8)
    assert.equal(view16.kernelBlocks[0].kernelBlockId, targetPhysId * 8)
    assert.equal(view16.kernelBlocks[7].kernelBlockId, targetPhysId * 8 + 7)
    assert.equal(view16.kernelBlocks[0].layerKernelBytes * 8, snap.deviceColumns[0].layerBytes)
  })

  it('models PR #28665 packed Slab -> 2 native Kernel Blocks and disallows BL* sub-block split', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.kimi_k31_hisparse })
    const snap = buildKvManagerSnapshot('kimi_k31_hisparse', state.config, 'fp8_950dt', 'packed')

    const packedPhysId = snap.requests[0].tables.indexer[0].physicalBlockId
    const viewPacked = buildMemoryAnatomyView(snap, packedPhysId, 128)
    assert.equal(viewPacked.isPackedSlab, true)
    assert.equal(viewPacked.packedPagesCount, 2)
    assert.equal(viewPacked.kernelBlocks.length, 2)
    assert.equal(viewPacked.kernelBlocks[0].kernelBlockId, packedPhysId * 2)
    assert.equal(viewPacked.kernelBlocks[1].kernelBlockId, packedPhysId * 2 + 1)
    assert.equal(viewPacked.kernelBlocks[0].parentPageSlot, 0)
    assert.equal(viewPacked.kernelBlocks[1].parentPageSlot, 1)

    const viewBlSubReq = buildMemoryAnatomyView(snap, packedPhysId, 64)
    assert.equal(viewBlSubReq.canSplitSubBlocks, false)
    assert.equal(viewBlSubReq.effectiveKernelBlockSize, 128)
    assert.equal(viewBlSubReq.kernelBlocks.length, 2)

    const viewNull = buildMemoryAnatomyView(snap, 0, null)
    assert.equal(viewNull.inspectedBlockState, 'null')
  })

  it('exposes separate MLA & Indexer views (L, C formulas, single-layer BL* zoom anchors) in GLM-5.3', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: { ...KV_MODE_DEFAULTS.glm53, realKvDtype: 'fp8' } })
    const snap = buildKvManagerSnapshot('glm53', state.config)
    const physId = snap.requests[0].tables['mla-indexer'][0].physicalBlockId

    const viewBl = buildMemoryAnatomyView(snap, physId, null, 'BLNHC', 'glm53-indexer')
    assert.equal(viewBl.specViews.length, 2)
    const [mlaBl, idxBl] = viewBl.specViews
    assert.equal(mlaBl.layers, snap.attnLayers)
    assert.equal(mlaBl.contentBytes, 576)
    assert.equal(mlaBl.offsetBytes, 0)
    assert.equal(idxBl.layers, snap.indexerLayers)
    assert.equal(idxBl.contentBytes, 132)
    assert.equal(idxBl.offsetBytes, mlaBl.regionBytes)
    assert.equal(mlaBl.blockStrideBytes, snap.strideBytes)
    assert.equal(idxBl.blockStrideBytes, snap.strideBytes)

    // BL* multi-layer regions split into a concrete layer 0 zoom anchor + collapsed tail preserving total bytes
    const mlaAnchor = viewBl.slabSegments.find(s => s.isZoomAnchor && s.specId === 'glm53-mla')!
    const idxAnchor = viewBl.slabSegments.find(s => s.isZoomAnchor && s.specId === 'glm53-indexer')!
    assert.equal(mlaAnchor.bytes, mlaBl.pageBytes)
    assert.equal(idxAnchor.bytes, idxBl.pageBytes)
    assert.equal(viewBl.slabSegments.reduce((sum, s) => sum + s.bytes, 0), snap.strideBytes)

    const axisL = viewBl.layoutAxes.find(a => a.axis === 'L')!
    const axisC = viewBl.layoutAxes.find(a => a.axis === 'C')!
    assert.equal(axisL.sizeLabel, `${snap.attnLayers}+${snap.indexerLayers} 层`)
    assert.equal(axisC.sizeLabel, '512+64=576 B / 128+4=132 B')
    assert.ok(axisC.detailTip?.includes('kv_lora_rank'))
    assert.ok(axisC.detailTip?.includes('index_head_dim'))

    assert.equal(viewBl.isSplitComponentPlanes, false)
    assert.equal(idxBl.contiguousComponents, false)
    assert.equal(idxBl.canSetContiguousTrue, false)
    assert.equal(idxBl.activePacking, 'page_local')
    assert.equal(idxBl.intraBlockChoices.find(c => c.id === 'page_local')?.allowed, true)
    assert.equal(idxBl.intraBlockChoices.find(c => c.id === 'token_interleaved')?.allowed, false)

    const viewLbIdx = buildMemoryAnatomyView(snap, physId, null, 'LBNHC', 'glm53-indexer', 'block_planar')
    assert.equal(viewLbIdx.isSplitComponentPlanes, true)
    assert.equal(viewLbIdx.activeSpecView?.contiguousComponents, true)
    assert.equal(viewLbIdx.activeSpecView?.canSetContiguousTrue, true)
    assert.equal(viewLbIdx.activeSpecView?.canSetContiguousFalse, true)
    assert.equal(viewLbIdx.layoutLayerCount, snap.indexerLayers)
    assert.equal(viewLbIdx.layoutContentBytes, 132)
    assert.equal(viewLbIdx.activeSpecView?.offsetBytes, snap.attnLayers * snap.physicalBlocks.length * mlaBl.pageBytes)
    assert.equal(viewLbIdx.activeSpecView?.activePacking, 'block_planar')

    const viewLbNull = buildMemoryAnatomyView(snap, 0, null, 'LBNHC', 'glm53-mla', 'block_planar')
    assert.equal(viewLbNull.isSplitComponentPlanes, true)
    assert.equal(viewLbNull.inspectedBlockState, 'null')
  })

  it('contrasts HiSparse C8 Main (token-interleaved 656B) vs C8 Indexer (page-local Key+Scale 132B / 130B)', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.glm53_c8_hisparse, realKvDtype: 'fp8' },
    })
    const snap = buildKvManagerSnapshot('glm53_c8_hisparse', state.config)

    const idxPhys = snap.physicalBlocks.find(b => b.groupId === 'indexer')!.blockId
    const idxView = buildMemoryAnatomyView(snap, idxPhys, null, 'BLHNC')
    assert.equal(idxView.activeSpecView?.contentBytes, 132)
    assert.equal(idxView.activeSpecView?.activePacking, 'page_local')
    assert.deepEqual(
      idxView.activeSpecView?.parts.map(p => [p.id, p.rowBytes]),
      [
        ['key', 128],
        ['scale', 4],
      ],
    )

    const resPhys = snap.physicalBlocks.find(b => b.groupId?.startsWith('resident'))!.blockId
    const resView = buildMemoryAnatomyView(snap, resPhys, null, 'BLHNC')
    assert.equal(resView.activeSpecView?.contentBytes, 656)
    assert.equal(resView.activeSpecView?.activePacking, 'token_interleaved')
    assert.equal(resView.activeSpecView?.intraBlockChoices.find(c => c.id === 'page_local')?.allowed, false)
    assert.deepEqual(
      resView.activeSpecView?.parts.map(p => [p.id, p.rowBytes]),
      [
        ['nope', 512],
        ['rope', 128],
        ['scale', 16],
      ],
    )

    const stateKimi = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.kimi_k31_hisparse })
    const snapKimiA3 = buildKvManagerSnapshot('kimi_k31_hisparse', stateKimi.config, 'int8_a3', 'packed')
    const kimiIdxPhys = snapKimiA3.requests[0].tables.indexer[0].physicalBlockId
    const kimiIdxView = buildMemoryAnatomyView(snapKimiA3, kimiIdxPhys, null, 'BLHNC')
    assert.equal(kimiIdxView.activeSpecView?.contentBytes, 130)
    assert.deepEqual(
      kimiIdxView.activeSpecView?.parts.map(p => [p.id, p.rowBytes]),
      [
        ['key', 128],
        ['scale', 2],
      ],
    )
  })

  it('models GLM-5.3 main KV quantization formats (BF16 / HIF8 / C8 / TQ4) with static scales & packing notes', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })

    const snapBf16 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'bf16')
    const physId = snapBf16.requests[0].tables['mla-indexer'][0].physicalBlockId
    const viewBf16 = buildMemoryAnatomyView(snapBf16, physId, null, 'LBNHC', 'glm53-mla', 'block_planar')
    assert.equal(viewBf16.activeSpecView?.contentBytes, 1152)
    assert.equal(viewBf16.activeSpecView?.contiguousComponents, true)
    assert.equal(viewBf16.activeSpecView?.staticWeightScale, null)

    const snapHif8 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'hif8')
    const viewHif8 = buildMemoryAnatomyView(snapHif8, physId, null, 'LBNHC', 'glm53-mla', 'block_planar')
    assert.equal(viewHif8.activeSpecView?.contentBytes, 576)
    assert.equal(viewHif8.activeSpecView?.staticWeightScale?.items[0].label, 'kv_scale')

    const snapC8 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'c8')
    const viewC8 = buildMemoryAnatomyView(snapC8, physId, null, 'LBNHC', 'glm53-mla', 'block_planar')
    assert.equal(viewC8.activeSpecView?.contentBytes, 656)
    assert.equal(viewC8.layoutAxes.find(a => a.axis === 'C')?.sizeLabel, '512+128+16=656 B')
    assert.equal(viewC8.activeSpecView?.activePacking, 'token_interleaved')
    assert.ok(viewC8.activeSpecView?.packingNote?.includes('16 B'))

    const snapTq4 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'tq4')
    const viewTq4 = buildMemoryAnatomyView(snapTq4, physId, null, 'LBNHC', 'glm53-mla', 'block_planar')
    assert.equal(viewTq4.activeSpecView?.contentBytes, 386)
    assert.equal(viewTq4.activeSpecView?.activePacking, 'token_interleaved')
    assert.ok(viewTq4.activeSpecView?.packingNote?.includes('2 B'))
  })

  it('models Qwen3-8B GQA formats (BF16 / FP8 / INT8 C8 PA_NZ / C8_MXFP PA_NZ) and non-compact LHBNC', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 128, realGqaKvHeads: 8, realHeadDim: 128 },
    })

    const snapBf16 = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'bf16')
    const physId = snapBf16.requests[0].tables['full-attn'][0].physicalBlockId
    const viewBf16 = buildMemoryAnatomyView(snapBf16, physId, null, 'LBNHC', 'full-attn', 'block_planar')
    assert.equal(viewBf16.layoutHeadCount, 8)
    assert.equal(viewBf16.activeSpecView?.contentBytes, 512)
    assert.equal(viewBf16.activeSpecView?.cacheMode, 'PA_BSND')
    assert.equal(viewBf16.canInspectComponents, true)

    const viewLhbnc = buildMemoryAnatomyView(snapBf16, physId, null, 'LHBNC', 'full-attn', null)
    assert.equal(viewLhbnc.canInspectComponents, false)

    const viewBf16Hnd = buildMemoryAnatomyView(snapBf16, physId, null, 'LBHNC', 'full-attn', 'block_planar')
    assert.equal(viewBf16Hnd.activeSpecView?.cacheMode, 'PA_BNSD')

    const snapFp8 = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'fp8_per_tensor')
    const viewFp8 = buildMemoryAnatomyView(snapFp8, physId, null, 'LBNHC', 'full-attn', 'block_planar')
    assert.deepEqual(viewFp8.activeSpecView?.staticWeightScale?.items.map(i => i.label), ['k_scale', 'v_scale'])

    const snapInt8 = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'int8_c8')
    const viewInt8Default = buildMemoryAnatomyView(snapInt8, physId, null, 'LBNHC', 'full-attn', null)
    assert.equal(viewInt8Default.activeSpecView?.activePacking, 'page_local')
    assert.equal(viewInt8Default.activeSpecView?.cacheMode, 'PA_NZ')
    assert.equal(viewInt8Default.effectiveInnerOrderTag, 'HND')
    assert.equal(viewInt8Default.isPaNzOverridesInnerOrder, true)
    assert.deepEqual(
      viewInt8Default.layoutAxes.map(a => a.axis),
      ['L', 'B', 'H', 'N', 'C'],
    )
    assert.equal(viewInt8Default.layoutChoices.find(c => c.spec.name === 'LHBNC')?.allowed, false)
    assert.equal(viewInt8Default.layoutChoices.find(c => c.spec.name === 'BHLNC')?.allowed, false)

    // INT8 C8 QFA must disallow contiguous_cache_components=True (block_planar)
    const viewInt8 = buildMemoryAnatomyView(snapInt8, physId, null, 'LBNHC', 'full-attn', 'block_planar')
    assert.equal(viewInt8.isSplitComponentPlanes, false)
    assert.equal(viewInt8.activeSpecView?.canSetContiguousTrue, false)
    assert.equal(viewInt8.activeSpecView?.activePacking, 'page_local')
    assert.deepEqual(viewInt8.supportedKernelBlockSizes, [128])
    assert.equal(viewInt8.layoutAxes.find(a => a.axis === 'C')?.sizeLabel, '128+4+128=260 B')
    assert.deepEqual(
      viewInt8.activeSpecView?.parts.map(p => [p.id, p.rowBytes]),
      [
        ['k_nz', 128],
        ['k_scale', 4],
        ['v_nz', 128],
      ],
    )

    // INT8 C8 constraint violations: non-pow2 num_kv_heads or head_size // 32
    const badInt8State = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 64, realGqaKvHeads: 6, realHeadDim: 96 },
    })
    const badInt8Snap = buildKvManagerSnapshot('paged', badInt8State.config, 'fp8_950dt', 'packed', 'int8_c8')
    const badInt8View = buildMemoryAnatomyView(badInt8Snap, physId, null, 'LBHNC', 'full-attn', null)
    const badInt8Ids = badInt8View.constraints.filter(c => c.severity === 'warning').map(c => c.id)
    assert.ok(badInt8Ids.includes('int8-head-dim'))
    assert.ok(badInt8Ids.includes('int8-kv-heads'))
    assert.ok(badInt8Ids.includes('int8-block-size'))

    // C8_MXFP at real 512-token block_size locks kernel_block_size=[512] with zero warnings
    const state512 = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 512, realGqaKvHeads: 8, realHeadDim: 128 },
    })
    const snapMxfp512 = buildKvManagerSnapshot('paged', state512.config, 'fp8_950dt', 'packed', 'c8_mxfp')
    const viewMxfp512 = buildMemoryAnatomyView(snapMxfp512, physId, null, 'LBNHC', 'full-attn', 'block_planar')
    assert.equal(viewMxfp512.activeSpecView?.contentBytes, 264)
    assert.equal(viewMxfp512.activeSpecView?.cacheMode, 'PA_NZ')
    assert.equal(viewMxfp512.effectiveInnerOrderTag, 'HND')
    assert.equal(viewMxfp512.isPaNzOverridesInnerOrder, true)
    assert.equal(viewMxfp512.layoutAxes.find(a => a.axis === 'C')?.sizeLabel, '128+4+128+4=264 B')
    assert.equal(viewMxfp512.isSplitComponentPlanes, false)
    assert.equal(viewMxfp512.activeSpecView?.canSetContiguousTrue, false)
    assert.equal(viewMxfp512.activeSpecView?.activePacking, 'page_local')
    assert.deepEqual(viewMxfp512.supportedKernelBlockSizes, [512])
    assert.equal(viewMxfp512.constraints.filter(c => c.severity === 'warning').length, 0)

    // C8_MXFP at 1024-token block_size under LB* splits into 2 × 512-token kernel blocks
    const state1024 = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 1024, realGqaKvHeads: 8, realHeadDim: 128 },
    })
    const snapMxfp1024 = buildKvManagerSnapshot('paged', state1024.config, 'fp8_950dt', 'packed', 'c8_mxfp')
    const viewMxfp1024 = buildMemoryAnatomyView(snapMxfp1024, physId, null, 'LBHNC', 'full-attn', null)
    assert.deepEqual(viewMxfp1024.supportedKernelBlockSizes, [512])
    assert.equal(viewMxfp1024.subBlocksPerLogicalPage, 2)

    // C8_MXFP constraint warnings when block_size < 512 or head_size % 64 !== 0
    const badMxfpState = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 128, realGqaKvHeads: 8, realHeadDim: 96 },
    })
    const badMxfpSnap = buildKvManagerSnapshot('paged', badMxfpState.config, 'fp8_950dt', 'packed', 'c8_mxfp')
    const badMxfpView = buildMemoryAnatomyView(badMxfpSnap, physId, null, 'LBHNC', 'full-attn', null)
    const badMxfpIds = badMxfpView.constraints.filter(c => c.severity === 'warning').map(c => c.id)
    assert.ok(badMxfpIds.includes('mxfp-block-size'))
    assert.ok(badMxfpIds.includes('mxfp-head-dim'))
  })
})
