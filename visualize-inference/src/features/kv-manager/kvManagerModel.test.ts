import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { defaultExample, preset, update } from '../../state.ts'
import {
  INDEXER_FORMAT_SPECS,
  KV_MODE_DEFAULTS,
  PR_28665_URL,
  buildKvManagerSnapshot,
  formatByteSize,
  getModeIndexerFormats,
  getModeMainKvFormats,
  type IndexerKvFormat,
  type KvManagerMode,
  type KvManagerSnapshot,
} from './kvManagerModel.ts'

function assertColumnsAndRegions(snap: KvManagerSnapshot): void {
  for (const col of snap.deviceColumns) {
    assert.equal(col.payloadBytes + col.padBytes, snap.strideBytes)
    assert.ok(col.regions.length >= 1)
    const regionSum = col.regions.reduce((s, r) => s + r.regionBytes, 0)
    assert.equal(regionSum, col.payloadBytes)
    for (const r of col.regions) {
      assert.ok(r.layerFormulaSymbolic.includes('_page_bytes =') || r.layerFormulaSymbolic.includes('page_size_bytes ='))
      assert.ok(r.layerFormulaNumeric.startsWith('= '))
      assert.ok(r.layerFormulaTooltip.length > 0)
    }
    assert.ok(col.blocksFormulaNumeric.startsWith('blocks_per_request ='))
    assert.ok(col.padFormulaNumeric.startsWith('pad_bytes ='))
    if (!col.isTailGroup) {
      assert.ok((snap.requests[0].tables[col.id]?.length ?? 0) > 0, `Missing BlockTable entries for ${col.id}`)
    }
  }
}

function assertRequestHashesAndSections(mode: KvManagerMode, snap: KvManagerSnapshot): void {
  assert.ok(snap.totalDeviceBlocksTooltip.includes('total_blocks ='))
  assert.ok(snap.totalPadTooltip.length > 0)
  for (const req of snap.requests) {
    assert.ok(req.tokensTooltip.includes('blocks_per_request ='))
    for (const entry of Object.values(req.tables)[0] ?? []) {
      if (entry.blockHash !== null) {
        assert.match(entry.blockHash, /^0x[0-9a-f]{14}…$/)
        assert.match(entry.blockHashFull ?? '', /^[0-9a-f]{64}$/)
      }
    }
  }

  const sectionColIds = snap.layoutSections.flatMap(sec => sec.columns.map(c => c.id))
  assert.deepEqual([...sectionColIds].sort(), snap.deviceColumns.map(c => c.id).sort())
  for (const sec of snap.layoutSections) assert.ok(sec.title.length > 0)

  if (mode === 'glm53_c8_hisparse') {
    assert.deepEqual(snap.layoutSections.map(s => s.id), ['hisparse', 'mla_indexer'])
    assert.ok(snap.layoutSections[0].hostColumn !== null)
  } else if (mode === 'glm53_flash') {
    assert.deepEqual(snap.layoutSections.map(s => s.id), ['mla', 'kda'])
    assert.ok(snap.layoutSections[1].title.includes('3:1'))
    assert.ok(snap.numStatesFormula?.includes('num_states = ⌈'))
  } else if (mode === 'hisparse') {
    assert.deepEqual(snap.layoutSections.map(s => s.id), ['hisparse', 'mla_indexer', 'kda'])
    assert.ok(snap.layoutSections[0].hostColumn !== null)
    assert.ok(snap.layoutSections[2].title.includes('3:1'))
    assert.ok(snap.numStatesFormula?.includes('indexer_states = ⌈'))
    assert.ok(snap.indexerMergeFormula?.includes('indexer_block_size ='))
    assert.ok(snap.hostFormula?.includes('host_bytes_per_block ='))
  } else if (mode === 'kimi_k31') {
    assert.deepEqual(snap.layoutSections.map(s => s.id), ['mla', 'kda'])
    assert.equal(snap.hostColumn, null)
  }
}

function assertPhysicalRefCounts(snap: KvManagerSnapshot): void {
  const refCounts = new Map<number, number>()
  for (const req of snap.requests) {
    for (const entries of Object.values(req.tables)) {
      for (const e of entries) {
        assert.ok(e.physicalBlockId > 0 && e.physicalBlockId < snap.physicalBlocks.length)
        refCounts.set(e.physicalBlockId, (refCounts.get(e.physicalBlockId) ?? 0) + 1)
      }
    }
  }
  for (const blk of snap.physicalBlocks) {
    assert.equal(blk.refCount, refCounts.get(blk.blockId) ?? 0, `Block #${blk.blockId} refCount mismatch`)
    const slotCount = blk.packedPages?.length ?? 1
    if (blk.state === 'shared') assert.equal(blk.refCount, 2 * slotCount)
    if (blk.state === 'active') assert.equal(blk.refCount, slotCount)
    if (blk.state === 'free' || blk.state === 'cached_free') {
      assert.equal(blk.refCount, 0)
      assert.ok(snap.freeQueueIds.includes(blk.blockId))
    }
  }
}

describe('kvManagerModel real-formula snapshot invariants', () => {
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
    it(`maintains exact refCounts, BlockTable mappings, stride padding, and substituted formulas in "${mode}" mode`, () => {
      const base = preset(defaultExample)
      const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS[mode] })
      const snap = buildKvManagerSnapshot(mode, state.config)

      assert.equal(snap.physicalBlocks[0].blockId, 0)
      assert.equal(snap.physicalBlocks[0].state, 'null')
      assert.equal(snap.physicalBlocks[0].refCount, 0)

      assertColumnsAndRegions(snap)
      assertRequestHashesAndSections(mode, snap)

      assert.ok(snap.logicalBlocksFormula.includes('blocks_per_request = ⌈'))
      assert.ok(!snap.logicalBlocksFormula.includes('cdiv'))
      assert.ok(snap.strideFormulaSymbolic.includes('bytes_per_block ='))
      assert.ok(!snap.strideFormulaSymbolic.includes('round_up'))
      assert.ok(snap.strideFormulaNumeric.startsWith('= '))
      assert.ok(snap.padFormula.includes('pad_bytes ='))
      if (snap.layersPerGroupFormula) {
        assert.ok(snap.layersPerGroupFormula.includes('⌊') || snap.layersPerGroupFormula.includes('⌈'))
        assert.ok(!snap.layersPerGroupFormula.includes('//'))
        assert.ok(!snap.layersPerGroupFormula.includes('cdiv'))
      }

      assertPhysicalRefCounts(snap)
    })
  }

  it('derives exact Qwen3-8B GQA layer bytes in paged mode with zero magic numbers', () => {
    const base = preset(defaultExample)
    const stateQwen3 = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.paged })
    const snap128 = buildKvManagerSnapshot('paged', stateQwen3.config)
    assert.equal(snap128.attnLayers, 36)
    assert.equal(snap128.gqaKvHeads, 8)
    assert.equal(snap128.headDim, 128)
    assert.equal(snap128.deviceColumns[0].layerBytes, 512 * 1024)
    assert.equal(snap128.strideBytes, 36 * 512 * 1024)
    assert.equal(snap128.totalPadBytesPerReq, 0)

    const state64 = update(stateQwen3, { type: 'configure', changes: { realBlockSize: 64 } })
    const snap64 = buildKvManagerSnapshot('paged', state64.config)
    assert.equal(snap64.deviceColumns[0].layerBytes, 256 * 1024)
  })

  it('models real GLM-5.3 (78 MLA + 21 IndexShare Indexer) sharing 1 BlockTable with 0% stride PAD', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const snap = buildKvManagerSnapshot('glm53', state.config)

    assert.equal(snap.deviceColumns.length, 1)
    assert.equal(snap.deviceColumns[0].regions.length, 2)
    assert.equal(snap.deviceColumns[0].regions[0].layerBytes, 82 * 1024)
    assert.equal(snap.deviceColumns[0].regions[1].layerBytes, 128 * 132)
    assert.equal(snap.strideBytes, 78 * 82 * 1024 + 21 * 128 * 132)
    assert.equal(snap.totalPadBytesPerReq, 0)
    assert.equal(Object.keys(snap.requests[0].tables).length, 1)
  })

  it('models real GLM-5.3 + HiSparse in both 8-bit (C8 656 B/row) and 16-bit (BF16 1152 B/row) modes', () => {
    const base = preset(defaultExample)
    const stateC8 = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53_c8_hisparse })

    // 1) 8-bit (C8): main = 128 * 656 B = 82 KiB/layer; Host = 78 * 82 KiB = 6396 KiB;
    //    Indexer = 21 * (128 * 132 B) = 21 * 16.5 KiB = 346.5 KiB -> stride = 346.5 KiB;
    //    Resident & Hot pack floor(346.5 / 82) = 4 layers/group -> 19 full groups (328 KiB) + 1 tail group (2 layers = 164 KiB)
    const snapC8 = buildKvManagerSnapshot('glm53_c8_hisparse', stateC8.config)
    assert.ok(snapC8.hostColumn !== null)
    assert.equal(snapC8.hostColumn.layerBytes, 128 * 656)
    assert.equal(snapC8.hostColumn.payloadBytes, 78 * 128 * 656)
    assert.equal(snapC8.strideBytes, 21 * 128 * 132)
    assert.ok(snapC8.hostBlocks.length > 0)

    const idxCol = snapC8.deviceColumns.find(c => c.id === 'indexer')!
    const resFull = snapC8.deviceColumns.find(c => c.id === 'resident-full')!
    const resTail = snapC8.deviceColumns.find(c => c.id === 'resident-tail')!
    const hotFull = snapC8.deviceColumns.find(c => c.id === 'hot-full')!
    const hotTail = snapC8.deviceColumns.find(c => c.id === 'hot-tail')!
    assert.equal(idxCol.padBytes, 0)
    assert.equal(idxCol.blocksPerRequest, 256)
    assert.equal(resFull.groupCount, 19)
    assert.equal(resFull.layersPerGroup, 4)
    assert.equal(resFull.blocksPerRequest, 19 * 2)
    assert.equal(resTail.layersPerGroup, 2)
    assert.equal(resTail.blocksPerRequest, 2)
    assert.equal(hotFull.groupCount, 19)
    assert.equal(hotFull.layersPerGroup, 4)
    assert.equal(hotFull.blocksPerRequest, 19 * 32) // ceil(4096 / 128) = 32
    assert.equal(hotTail.blocksPerRequest, 32)

    // 2) 16-bit (BF16): main = 128 * 576 * 2 B = 144 KiB/layer; Host = 78 * 144 KiB = 11232 KiB;
    //    Indexer = 21 * (128 * 128 * 2 B) = 21 * 32 KiB = 672 KiB -> stride = 672 KiB;
    //    Resident & Hot pack floor(672 / 144) = 4 layers/group -> 19 full groups (576 KiB) + 1 tail group (288 KiB)
    const stateBf16 = update(stateC8, { type: 'configure', changes: { realKvDtype: 'bf16' } })
    const snapBf16 = buildKvManagerSnapshot('glm53_c8_hisparse', stateBf16.config)
    assert.equal(snapBf16.hostColumn!.layerBytes, 128 * 576 * 2)
    assert.equal(snapBf16.hostColumn!.payloadBytes, 78 * 128 * 576 * 2)
    assert.equal(snapBf16.strideBytes, 21 * 128 * 128 * 2)
    assert.equal(snapBf16.deviceColumns.find(c => c.id === 'resident-full')!.layersPerGroup, 4)
  })

  it('models real GLM-5.3-Flash (TP8: 11 Sparse MLA + 11 KPool + 34 KDA + 11 FP32 Tail Ring)', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53_flash })
    const snap = buildKvManagerSnapshot('glm53_flash', state.config)

    assert.equal(Object.keys(snap.requests[0].tables).length, 3)
    const mlaCol = snap.deviceColumns.find(c => c.id === 'mla-kpool')!
    const kdaCol = snap.deviceColumns.find(c => c.id === 'kda-state')!
    const tailCol = snap.deviceColumns.find(c => c.id === 'kpool-tail')!

    // TP8: local_num_heads = 64 / 8 = 8 -> KDA = 8 * 128^2 * 4 + 9 * 8 * 128 * 2 = 530 KiB
    // MLA + KPool = 11 * (64 KiB + 32 * 132 B) = 749.375 KiB -> dominates bytes_per_block (0% Group 1 PAD)
    // Ascend FP32 Tail Ring = 11 * (2 * 4 * 128 * 4 B) = 44 KiB
    assert.equal(mlaCol.payloadBytes, 11 * (64 * 1024 + 32 * 132))
    assert.equal(kdaCol.layerBytes, 530 * 1024)
    assert.equal(kdaCol.groupCount, 34)
    assert.equal(tailCol.payloadBytes, 44 * 1024)
    assert.equal(snap.strideBytes, mlaCol.payloadBytes)
    assert.equal(mlaCol.padBytes, 0)
  })

  it('models real GLM-5.3-Flash + HiSparse (PooledSFAHiSparseLayout PR #23263): 950DT TP8, A3 TP16 KDA packing, and TP1 CANN 2048 ceiling', () => {
    const base = preset(defaultExample)
    // 1) 950DT FP8, TP8, B=128, r=4
    const stTp8 = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.hisparse })
    const snapTp8 = buildKvManagerSnapshot('hisparse', stTp8.config, 'fp8_950dt')

    // Host Source (NoPE C8 528 B/tok): 11 * (128 * 528 B) = 11 * 66 KiB = 726 KiB
    assert.ok(snapTp8.hostColumn !== null)
    assert.equal(snapTp8.hostColumn.payloadBytes, 726 * 1024)
    assert.equal(snapTp8.strideBytes, 726 * 1024)
    // KPool Indexer merges 16x -> 2048 tokens (512 pooled rows) -> 11 * 512 * 132 B = 726 KiB exact (0% PAD!)
    assert.equal(snapTp8.indexerBlockSize, 2048)
    const idxTp8 = snapTp8.deviceColumns.find(c => c.id === 'indexer')!
    assert.equal(idxTp8.padBytes, 0)
    assert.equal(idxTp8.blocksPerRequest, 16) // 32768 / 2048
    // 5 HBM BlockTable families: indexer, resident, hot, kda-state, kpool-tail
    assert.equal(Object.keys(snapTp8.requests[0].tables).length, 5)

    // 2) A3 INT8, TP16 -> local_num_heads=4 -> KDA=265 KiB -> dynamic packing puts 2 KDA layers/group (17 groups x 2)
    const stTp16 = update(stTp8, { type: 'configure', changes: { realTpSize: 16 } })
    const snapTp16 = buildKvManagerSnapshot('hisparse', stTp16.config, 'int8_a3')
    const kdaTp16 = snapTp16.deviceColumns.find(c => c.id === 'kda-state')!
    assert.equal(kdaTp16.layerBytes, 265 * 1024)
    assert.equal(kdaTp16.layersPerGroup, 2)
    assert.equal(kdaTp16.groupCount, 17)
    const idxTp16 = snapTp16.deviceColumns.find(c => c.id === 'indexer')!
    assert.equal(idxTp16.payloadBytes, 11 * 512 * 130) // INT8 + FP16 scale = 130 B/state

    // 3) Pure DP / TP1 -> KDA=4240 KiB -> CANN 2048 pooled-row ceiling clamps indexer_block_size at 8192 tokens
    const stTp1 = update(stTp8, { type: 'configure', changes: { realTpSize: 1 } })
    const snapTp1 = buildKvManagerSnapshot('hisparse', stTp1.config, 'fp8_950dt')
    assert.equal(snapTp1.strideBytes, 4240 * 1024)
    assert.equal(snapTp1.indexerBlockSize, 8192) // 2048 * 4
    const idxTp1 = snapTp1.deviceColumns.find(c => c.id === 'indexer')!
    assert.equal(idxTp1.payloadBytes, 11 * 2048 * 132)
  })

  it('models real Kimi K3.1 without HiSparse (paired_sfa_cache.py: block_size=1536, 24 MLA + 24 Indexer + 3×23 KDA)', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.kimi_k31 })
    const snap = buildKvManagerSnapshot('kimi_k31', state.config)

    assert.equal(snap.blockSize, 1536)
    assert.equal(snap.mainKvFormat, 'c8')
    assert.equal(snap.hostColumn, null)
    assert.equal(Object.keys(snap.requests[0].tables).length, 2)

    const mlaIdxCol = snap.deviceColumns.find(c => c.id === 'mla-indexer')!
    const kdaCol = snap.deviceColumns.find(c => c.id === 'kda-state')!
    assert.equal(mlaIdxCol.regions.length, 2)
    assert.equal(mlaIdxCol.regions[0].layerBytes, 1536 * 656) // 984 KiB >= 795 KiB KDA
    assert.equal(mlaIdxCol.regions[1].layerBytes, 1536 * 132) // 198 KiB
    assert.equal(mlaIdxCol.payloadBytes, 24 * 1536 * (656 + 132))
    assert.equal(kdaCol.groupCount, 3)
    assert.equal(kdaCol.layersPerGroup, 23) // make_kimi_cache_groups balanced 69 / 3 = 23
    assert.equal(kdaCol.layerBytes, 795 * 1024)
    assert.equal(snap.strideBytes, mlaIdxCol.payloadBytes)
  })

  it('models real Kimi K3.1 + HiSparse PR #28665 packing (A5 FP8, A3 INT8, TP16 fallback, TP4 4-page pack)', () => {
    const base = preset(defaultExample)
    const st128k = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.kimi_k31_hisparse, realContextLen: 130048 },
    })

    // 1) A5 FP8 @ TP8: 24 C8 Indexer layers = 396 KiB/page; 69 KDA layers = 795 KiB/layer -> 820 KiB stride
    const snapBase = buildKvManagerSnapshot('kimi_k31_hisparse', st128k.config, 'fp8_950dt', 'baseline')
    const snapPack = buildKvManagerSnapshot('kimi_k31_hisparse', st128k.config, 'fp8_950dt', 'packed')

    assert.equal(snapBase.strideBytes, 820 * 1024)
    assert.equal(snapPack.strideBytes, 820 * 1024)
    assert.ok(snapPack.indexerPackingComparison !== null)
    const cmp = snapPack.indexerPackingComparison
    assert.equal(cmp.prNumber, 28665)
    assert.equal(cmp.prUrl, PR_28665_URL)
    assert.equal(cmp.maxFeasiblePagesPerSlab, 2)
    assert.equal(cmp.baseline.payloadBytes, 396 * 1024)
    assert.equal(cmp.baseline.padBytes, 424 * 1024)
    assert.equal(cmp.baseline.blocksPerRequest, 1016)
    assert.equal(cmp.packed.payloadBytes, 792 * 1024)
    assert.equal(cmp.packed.padBytes, 28 * 1024)
    assert.equal(cmp.packed.blocksPerRequest, 508)
    assert.equal(cmp.savedIndexerBlocksPerReq, 508)
    assert.ok(cmp.deviceKvReductionPercent > 35 && cmp.deviceKvReductionPercent < 45)

    // Diagram 1: Packed Indexer collapses physical slabs in half while keeping 128-token logical entries
    const baseIdxSlabs = snapBase.physicalBlocks.filter(b => b.groupId === 'indexer' && b.state !== 'cached_free')
    const packIdxSlabs = snapPack.physicalBlocks.filter(b => b.groupId === 'indexer' && b.state !== 'cached_free')
    assert.equal(baseIdxSlabs.length, 14)
    assert.equal(packIdxSlabs.length, 7)
    assert.equal(packIdxSlabs[0].packedPages?.length, 2)
    assert.equal(snapPack.requests[0].tables.indexer[0].packedSlotIndex, 0)
    assert.equal(snapPack.requests[0].tables.indexer[1].packedSlotIndex, 1)
    assert.equal(
      snapPack.requests[0].tables.indexer[0].physicalBlockId,
      snapPack.requests[0].tables.indexer[1].physicalBlockId,
    )

    // 2) A3 INT8 @ TP8: 24 layers * 16.25 KiB = 390 KiB/page -> Baseline PAD 430 KiB, Packed PAD 40 KiB
    const snapA3 = buildKvManagerSnapshot('kimi_k31_hisparse', st128k.config, 'int8_a3', 'packed')
    assert.equal(snapA3.strideBytes, 820 * 1024)
    assert.equal(snapA3.indexerPackingComparison!.baseline.padBytes, 430 * 1024)
    assert.equal(snapA3.indexerPackingComparison!.packed.padBytes, 40 * 1024)
    assert.equal(snapA3.indexerPackingComparison!.maxFeasiblePagesPerSlab, 2)

    // 3) TP16 fallback: KDA = 397.5 KiB -> stride = 410 KiB -> only 1 page fits -> single-page fallback
    const stTp16 = update(st128k, { type: 'configure', changes: { realTpSize: 16 } })
    const snapTp16 = buildKvManagerSnapshot('kimi_k31_hisparse', stTp16.config, 'int8_a3', 'packed')
    assert.equal(snapTp16.strideBytes, 410 * 1024)
    assert.equal(snapTp16.indexerPackingComparison!.maxFeasiblePagesPerSlab, 1)
    assert.equal(snapTp16.indexerPackingComparison!.savedIndexerBlocksPerReq, 0)

    // 4) TP4: KDA = 1590 KiB -> stride = 1640 KiB -> 4 aligned 396 KiB pages pack into 1 slab
    const stTp4 = update(st128k, { type: 'configure', changes: { realTpSize: 4 } })
    const snapTp4 = buildKvManagerSnapshot('kimi_k31_hisparse', stTp4.config, 'fp8_950dt', 'packed')
    assert.equal(snapTp4.strideBytes, 1640 * 1024)
    assert.equal(snapTp4.indexerPackingComparison!.maxFeasiblePagesPerSlab, 4)
    assert.equal(snapTp4.indexerPackingComparison!.packed.padBytes, (1640 - 4 * 396) * 1024)
  })

  it('exposes exact real vLLM-Ascend Indexer format specs and per-mode eligibility', () => {
    assert.equal(INDEXER_FORMAT_SPECS.fp8_fp32.rowBytes, 132)
    assert.equal(INDEXER_FORMAT_SPECS.int8_fp16.rowBytes, 130)
    assert.equal(INDEXER_FORMAT_SPECS.mxfp4_e8m0.rowBytes, 68)
    assert.equal(INDEXER_FORMAT_SPECS.bf16.rowBytes, 256)
    assert.equal(INDEXER_FORMAT_SPECS.mxfp4_e8m0.isC4Quant, true)
    assert.equal(INDEXER_FORMAT_SPECS.mxfp4_e8m0.isC8Quant, false)

    assert.deepEqual(getModeIndexerFormats('paged'), [])
    assert.deepEqual(
      getModeIndexerFormats('glm53').map(o => o.id),
      ['fp8_fp32', 'int8_fp16', 'mxfp4_e8m0', 'bf16'],
    )
    assert.deepEqual(
      getModeIndexerFormats('kimi_k31').map(o => o.id),
      ['fp8_fp32', 'int8_fp16', 'mxfp4_e8m0', 'bf16'],
    )
    assert.deepEqual(
      getModeIndexerFormats('glm53_c8_hisparse').map(o => o.id),
      ['fp8_fp32', 'int8_fp16', 'bf16'],
    )
    assert.deepEqual(
      getModeIndexerFormats('kimi_k31_hisparse').map(o => o.id),
      ['fp8_fp32', 'int8_fp16', 'bf16'],
    )
    assert.deepEqual(
      getModeIndexerFormats('glm53_flash').map(o => o.id),
      ['fp8_fp32', 'int8_fp16', 'bf16'],
    )
    assert.deepEqual(
      getModeIndexerFormats('hisparse').map(o => o.id),
      ['fp8_fp32', 'int8_fp16'],
    )

    // GLM-5.3 + HiSparse main format tips should describe only MLA without hardcoding Indexer bytes
    for (const opt of getModeMainKvFormats('glm53_c8_hisparse')) {
      assert.ok(!opt.tip.includes('Indexer'), `Main format tip "${opt.id}" should not hardcode Indexer`)
    }
  })

  it('switches Indexer KV format independently across GLM-5.3, Flash, Kimi, and HiSparse modes', () => {
    const base = preset(defaultExample)

    // 1) GLM-5.3: MXFP4+E8M0 (68 B), INT8+FP16 (130 B), BF16 (256 B)
    const stGlm = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const glmC4 = buildKvManagerSnapshot('glm53', stGlm.config, 'fp8_950dt', 'packed', 'hif8', 'mxfp4_e8m0')
    assert.equal(glmC4.indexerFormat, 'mxfp4_e8m0')
    assert.equal(glmC4.deviceColumns[0].regions[1].layerBytes, 128 * 68)
    assert.equal(glmC4.strideBytes, 78 * 72 * 1024 + 21 * 128 * 68)
    assertColumnsAndRegions(glmC4)

    const glmInt8 = buildKvManagerSnapshot('glm53', stGlm.config, 'fp8_950dt', 'packed', 'hif8', 'int8_fp16')
    assert.equal(glmInt8.deviceColumns[0].regions[1].layerBytes, 128 * 130)

    // 2) GLM-5.3 + HiSparse: C8 main + INT8+FP16 / BF16 indexer; unsupported mxfp4_e8m0 falls back
    const stGlmHs = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53_c8_hisparse })
    const glmHsInt8 = buildKvManagerSnapshot('glm53_c8_hisparse', stGlmHs.config, 'fp8_950dt', 'packed', 'c8', 'int8_fp16')
    assert.equal(glmHsInt8.indexerFormat, 'int8_fp16')
    assert.equal(glmHsInt8.strideBytes, 21 * 128 * 130)
    const glmHsRejectC4 = buildKvManagerSnapshot(
      'glm53_c8_hisparse',
      stGlmHs.config,
      'fp8_950dt',
      'packed',
      'c8',
      'mxfp4_e8m0',
    )
    assert.equal(glmHsRejectC4.indexerFormat, 'fp8_fp32')

    // 3) GLM-5.3-Flash: KPool Indexer supports int8_fp16 (32 * 130) and bf16 (32 * 256)
    const stFlash = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53_flash })
    const flashInt8 = buildKvManagerSnapshot('glm53_flash', stFlash.config, 'fp8_950dt', 'packed', 'hif8', 'int8_fp16')
    assert.equal(flashInt8.compressedRowsPerBlock, 32)
    assert.equal(flashInt8.deviceColumns[0].regions[1].layerBytes, 32 * 130)
    const flashBf16 = buildKvManagerSnapshot('glm53_flash', stFlash.config, 'fp8_950dt', 'packed', 'hif8', 'bf16')
    assert.equal(flashBf16.deviceColumns[0].regions[1].layerBytes, 32 * 256)

    // 4) GLM-5.3-Flash + HiSparse: explicit requestedIndexerFormat overrides hisparseProfile
    const stHs = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.hisparse })
    const hsInt8 = buildKvManagerSnapshot('hisparse', stHs.config, 'fp8_950dt', 'packed', null, 'int8_fp16')
    assert.equal(hsInt8.indexerFormat, 'int8_fp16')
    assert.equal(hsInt8.deviceColumns.find(c => c.id === 'indexer')!.payloadBytes, 11 * 512 * 130)

    // 5) Kimi K3.1 without HiSparse: MXFP4+E8M0 uses 1536 * 68 B per Indexer layer
    const stKimi = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.kimi_k31 })
    const kimiC4 = buildKvManagerSnapshot('kimi_k31', stKimi.config, 'fp8_950dt', 'packed', 'c8', 'mxfp4_e8m0')
    assert.equal(kimiC4.indexerFormat, 'mxfp4_e8m0')
    assert.equal(kimiC4.deviceColumns[0].regions[1].layerBytes, 1536 * 68)
    assertColumnsAndRegions(kimiC4)

    // 6) Kimi K3.1 + HiSparse with BF16 Indexer disables PR #28665 packing even at TP4 (stride=1640 KiB > 2 * 768 KiB)
    const stKimiHsTp4 = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.kimi_k31_hisparse, realContextLen: 130048, realTpSize: 4 },
    })
    const kimiBf16Tp4 = buildKvManagerSnapshot(
      'kimi_k31_hisparse',
      stKimiHsTp4.config,
      'fp8_950dt',
      'packed',
      null,
      'bf16',
    )
    assert.equal(kimiBf16Tp4.indexerFormat, 'bf16')
    assert.equal(kimiBf16Tp4.strideBytes, 1640 * 1024)
    assert.equal(kimiBf16Tp4.indexerPackingComparison!.indexerRowBytes, 256)
    assert.equal(kimiBf16Tp4.indexerPackingComparison!.baseline.nativePageBytes, 24 * 128 * 256)
    assert.equal(kimiBf16Tp4.indexerPackingComparison!.maxFeasiblePagesPerSlab, 1)
    assert.equal(kimiBf16Tp4.indexerPackingComparison!.savedIndexerBlocksPerReq, 0)
    assertColumnsAndRegions(kimiBf16Tp4)
    assertPhysicalRefCounts(kimiBf16Tp4)

    // Verify paged mode reports null indexerFormat even if one is requested
    const stPaged = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.paged })
    const pagedSnap = buildKvManagerSnapshot('paged', stPaged.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32' as IndexerKvFormat)
    assert.equal(pagedSnap.indexerFormat, null)
  })

  it('formats byte sizes cleanly', () => {
    assert.equal(formatByteSize(512), '512 B')
    assert.equal(formatByteSize(512 * 1024), '512 KiB')
    assert.equal(formatByteSize(17664 * 1024), '17.25 MiB')
  })
})
