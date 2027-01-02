import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../../state.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot, type KvManagerMode } from './kvManagerModel.ts'
import { buildMemoryAnatomyView } from './kvMemoryAnatomy.ts'
import { WALKTHROUGH_STEPS, WALKTHROUGH_TOTAL_STEPS, buildWalkthroughFrame } from './kvWalkthrough.ts'

describe('kvWalkthrough 3-level Request C + Request D allocation, LRU reuse, free split, and eviction', () => {
  const modes: readonly KvManagerMode[] = ['paged', 'glm53', 'hisparse', 'kimi_k31', 'kimi_k31_hisparse']

  it('defines a contiguous 3-level step hierarchy covering init, Request C, and Request D', () => {
    assert.equal(WALKTHROUGH_STEPS.length, WALKTHROUGH_TOTAL_STEPS)
    assert.equal(WALKTHROUGH_TOTAL_STEPS, 18)
    WALKTHROUGH_STEPS.forEach((meta, idx) => {
      assert.equal(meta.index, idx)
      assert.ok(meta.l1Label.length > 0 && meta.l2Label.length > 0 && meta.l3Label.length > 0)
    })
    assert.deepEqual(
      [...new Set(WALKTHROUGH_STEPS.map(s => s.l1Id))],
      ['init', 'req_c', 'req_d'],
    )
  })

  for (const mode of modes) {
    it(`executes all 18 atomic steps with exact ref_cnt, HashMap, and FreeQueue invariants in "${mode}" mode`, () => {
      const base = preset(defaultExample)
      const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS[mode] })
      const baseSnap = buildKvManagerSnapshot(mode, state.config)

      const baseClean = baseSnap.freeQueueIds.filter(
        id => baseSnap.physicalBlocks.find(b => b.blockId === id)?.state === 'free',
      )
      const baseCached = baseSnap.freeQueueIds.filter(
        id => baseSnap.physicalBlocks.find(b => b.blockId === id)?.state === 'cached_free',
      )
      const [f0, f1, ...restClean] = baseClean
      const [c0, c1] = baseCached

      // Step 0: untouched baseline
      const s0 = buildWalkthroughFrame(baseSnap, 0)
      assert.equal(s0.snapshot, baseSnap)
      assert.equal(s0.snapshot.requests.length, 2)

      // Step 1-2: Request C created & HashMap hits #c0
      const s2 = buildWalkthroughFrame(baseSnap, 2)
      assert.equal(s2.snapshot.requests.length, 3)
      const g1 = Object.keys(s2.snapshot.requests[2].tables)[0]
      assert.equal(s2.connectorArrows[0].label, 'BlockPool.get_cached_block()')

      // Step 3 (atomic remove) -> Step 4 (atomic touch + bind BlockTable[0])
      const s3 = buildWalkthroughFrame(baseSnap, 3)
      assert.equal(s3.snapshot.freeQueueIds.includes(c0), false)
      assert.equal(s3.snapshot.requests[2].tables[g1][0].physicalBlockId, -1)
      assert.equal(s3.connectorArrows[0].label, 'FreeKVCacheBlockQueue.remove()')

      const s4 = buildWalkthroughFrame(baseSnap, 4)
      assert.equal(s4.snapshot.physicalBlocks.find(b => b.blockId === c0)?.refCount, 1)
      assert.equal(s4.snapshot.requests[2].tables[g1][0].physicalBlockId, c0)
      assert.equal(s4.connectorArrows[0].label, 'BlockPool.touch()')

      // Step 5 (popleft f0) -> Step 6 (get_new_blocks, hash=None) -> Step 7 (cache_full_blocks adds hash)
      const s5 = buildWalkthroughFrame(baseSnap, 5)
      assert.equal(s5.snapshot.freeQueueIds.includes(f0), false)
      assert.equal(s5.connectorArrows[0].label, 'FreeKVCacheBlockQueue.popleft_n()')

      const s6 = buildWalkthroughFrame(baseSnap, 6)
      assert.equal(s6.snapshot.physicalBlocks.find(b => b.blockId === f0)?.refCount, 1)
      assert.equal(s6.snapshot.physicalBlocks.find(b => b.blockId === f0)?.blockHash, null)
      assert.equal(s6.snapshot.requests[2].tables[g1][1].physicalBlockId, f0)

      const s7 = buildWalkthroughFrame(baseSnap, 7)
      assert.notEqual(s7.snapshot.physicalBlocks.find(b => b.blockId === f0)?.blockHash, null)
      assert.equal(s7.connectorArrows[0].label, 'BlockPool.cache_full_blocks()')

      // Step 8-9: tail block f1 popped & bound with block_hash=None
      const s9 = buildWalkthroughFrame(baseSnap, 9)
      assert.equal(s9.snapshot.physicalBlocks.find(b => b.blockId === f1)?.blockHash, null)
      assert.deepEqual(
        s9.snapshot.requests[2].tables[g1].map(e => e.physicalBlockId),
        [c0, f0, f1],
      )

      // Step 10 (prepend f1 to head) -> Step 11 (append f0, c0 to tail behind c1)
      const s10 = buildWalkthroughFrame(baseSnap, 10)
      assert.equal(s10.snapshot.freeQueueIds[0], f1)
      assert.equal(s10.connectorArrows[0].label, 'FreeKVCacheBlockQueue.prepend_n()')

      const s11 = buildWalkthroughFrame(baseSnap, 11)
      assert.equal(s11.snapshot.freeQueueIds[0], f1)
      assert.deepEqual(s11.snapshot.freeQueueIds.slice(-3), [c1, f0, c0])
      assert.equal(s11.connectorArrows[0].label, 'FreeKVCacheBlockQueue.append_n()')

      // Step 12-14: Request D drains ALL remaining clean free blocks (no synthetic burst!)
      const freeCountD = 1 + restClean.length
      const s13 = buildWalkthroughFrame(baseSnap, 13)
      assert.deepEqual(s13.snapshot.freeQueueIds, [c1, f0, c0])

      const s14 = buildWalkthroughFrame(baseSnap, 14)
      for (const id of [f1, ...restClean]) {
        const blk = s14.snapshot.physicalBlocks.find(b => b.blockId === id)!
        assert.equal(blk.refCount, 1)
        assert.deepEqual(blk.owners, ['请求 D'])
      }
      const reqD14 = s14.snapshot.requests[2]
      assert.equal(reqD14.totalLogicalBlocks, freeCountD + 1)
      assert.equal(reqD14.tables[g1][reqD14.tables[g1].length - 1].physicalBlockId, -1)

      // Step 15 (pop coldest c1) -> Step 16 (evict old hash) -> Step 17 (overwrite & map last block, c0 survives)
      const s15 = buildWalkthroughFrame(baseSnap, 15)
      assert.deepEqual(s15.snapshot.freeQueueIds, [f0, c0])

      const s16 = buildWalkthroughFrame(baseSnap, 16)
      assert.equal(s16.snapshot.physicalBlocks.find(b => b.blockId === c1)?.blockHash, null)
      assert.equal(s16.connectorArrows[0].label, 'BlockPool._maybe_evict_cached_block()')

      const s17 = buildWalkthroughFrame(baseSnap, 17)
      const c1Blk17 = s17.snapshot.physicalBlocks.find(b => b.blockId === c1)!
      assert.equal(c1Blk17.refCount, 1)
      assert.deepEqual(c1Blk17.owners, ['请求 D'])
      assert.equal(s17.snapshot.requests[2].tables[g1].at(-1)?.physicalBlockId, c1)
      const anatomy17 = buildMemoryAnatomyView(s17.snapshot, c1, null)
      assert.equal(anatomy17.freeQueueSummary.cleanFreeCount, 0)
      assert.deepEqual(
        anatomy17.freeQueueSummary.cachedFreeBlocks.map(b => b.blockId),
        [f0, c0],
      )
    })
  }
})
