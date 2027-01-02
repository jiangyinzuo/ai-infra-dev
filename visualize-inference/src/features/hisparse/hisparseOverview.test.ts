import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { validate } from '../../core/layout.ts'
import { defaultExample, preset } from '../../state.ts'
import {
  ACTIVE_TAIL_PAGES,
  SIM_PRESETS,
  buildCoreFlows,
  buildDiagramNodeMap,
  buildHiSparseTopology,
  buildOperatorCards,
  buildShardedPhysicalBlocks,
  defaultGpuCopyBlocks,
  defaultSparseSequence,
  resolveHotStep,
  simulateHotTrajectory,
  simulateResidencyStep,
  ubHashSlot,
} from './hisparseOverview.ts'

describe('HiSparse config-driven topology, block/token layout, flows, and residency model', () => {
  it('shards Prefill physical blocks by DCP interleave and reassembles continuous Decode Host blocks', () => {
    // 16 tokens, DCP=4, block_size=2, interleave=2 -> each shard owns 2 physical blocks of 2 tokens
    const shards = buildShardedPhysicalBlocks(16, 2, 4, 2)
    assert.equal(shards.length, 4)
    assert.deepEqual(shards[0].map(b => b.slots.map(s => s.token)), [[0, 1], [8, 9]])
    assert.deepEqual(shards[1].map(b => b.slots.map(s => s.token)), [[2, 3], [10, 11]])
    assert.deepEqual(shards[2].map(b => b.slots.map(s => s.token)), [[4, 5], [12, 13]])
    assert.deepEqual(shards[3].map(b => b.slots.map(s => s.token)), [[6, 7], [14, 15]])

    // block_size=4, interleave=2 -> 2 stripes fit into 1 physical block per shard
    const wide = buildShardedPhysicalBlocks(16, 4, 4, 2)
    assert.deepEqual(wide[0].map(b => b.slots.map(s => s.token)), [[0, 1, 8, 9]])
  })

  it('models exact granularity per HiSparse memory region (Block vs Released Tail vs Flat Token Hot)', () => {
    const base = preset(defaultExample).config
    const topo = buildHiSparseTopology({
      ...base,
      split: true,
      tokens: 16,
      blockSize: 4,
      decodeBlockSize: 4,
      decodeDP: 2,
      decodeTP: 2,
    })

    // Prompt=16, B=4 -> Decode Step 1 appends Query=Token 16 (seq_len=17 -> 5 blocks: 0..4)
    assert.equal(topo.prefillBlockSize, 4)
    assert.equal(topo.blockSize, 4)
    assert.equal(topo.decodeSeqLen, 17)
    assert.equal(topo.indexerBlocks.length, 5)
    assert.equal(topo.hostBlocks.length, 5)
    assert.equal(topo.residentBlocks.length, 5)

    // Resident holds surviving prefix GPU Copy (Block 0) + ACTIVE_TAIL_PAGES=2 pinned tail blocks (Block 3, 4)
    assert.equal(ACTIVE_TAIL_PAGES, 2)
    assert.deepEqual(
      topo.residentBlocks.map(b => b.state),
      ['gpu_copy', 'released', 'released', 'pinned', 'pinned'],
    )
    assert.deepEqual(topo.residentBlocks[3].slots.map(s => s.token), [12, 13, 14, 15])
    assert.deepEqual(topo.residentBlocks[4].slots.map(s => s.token), [16, null, null, null])

    // Default Step 1 (K=3, C=6=2*K) starts from empty Hot [-1..-1] and fills 2 non-Resident tokens (from evicted Block 1..2)
    assert.equal(topo.topK, 3)
    assert.equal(topo.hotSlots.length, 6)
    assert.equal(topo.sparseStep.occupiedBefore, 0)
    assert.equal(topo.sparseStep.occupiedAfter, 2)
    assert.equal(topo.sparseStep.evictionCount, 0)

    // vLLM invariant: C (device_buffer_size) must be >= K (index_topk)
    assert.match(
      validate({ ...preset(defaultExample).config, hisparseTopK: 5, hisparseHotCapacity: 4 }),
      /Hot 容量 C/,
    )

    // Host blocks mark filled Hot tokens with inHot=true and Resident (GPU Copy + Pinned tail) blocks with inResident=true
    const hotMarked = topo.hostBlocks.flatMap(b => b.slots).filter(s => s.inHot).map(s => s.token)
    assert.deepEqual(
      hotMarked,
      topo.hotSlots.map(s => s.token).filter((t): t is number => t !== null),
    )
    assert.equal(topo.hostBlocks[0].slots.every(s => s.inResident), true)
    assert.equal(topo.hostBlocks[1].slots.every(s => !s.inResident), true)
    assert.equal(topo.hostBlocks[3].slots.every(s => s.inResident), true)
  })

  it('keeps Hot slots empty when all tokens fit in Resident ACTIVE_TAIL_PAGES', () => {
    const base = preset(defaultExample).config
    // Prompt=2, B=2 -> Step 1 seq_len=3 -> 2 blocks (<= ACTIVE_TAIL_PAGES=2) -> all Resident, 0 cold tokens
    const topo = buildHiSparseTopology({ ...base, split: false, tokens: 2, blockSize: 2 })
    assert.equal(topo.residentBlocks.every(b => b.state === 'pinned'), true)
    assert.equal(topo.hotSlots.every(s => s.token === null), true)
  })

  it('handles shared vs private Host DRAM and GQA KV head tags cleanly', () => {
    const base = preset(defaultExample).config
    const pdMla = buildHiSparseTopology({ ...base, split: true, model: 'mla', decodeDP: 3, decodeTP: 2 })
    assert.equal(pdMla.sharedHostInDp, true)
    assert.equal(pdMla.ranks[0].isHostOwner, true)
    assert.equal(pdMla.ranks[1].isHostOwner, false)

    const gqa = buildHiSparseTopology({ ...base, split: true, model: 'gqa', kvHeads: 2, decodeDP: 2, decodeTP: 2 })
    assert.equal(gqa.sharedHostInDp, false)
    assert.equal(gqa.ranks[0].kvHeadTag, 'KV Head 0')
    assert.equal(gqa.ranks[1].kvHeadTag, 'KV Head 1')

    const pcpMulti = buildHiSparseTopology({ ...base, split: false, model: 'mla', dp: 2, tp: 2, pcp: 2, hisparseSharedHost: true })
    assert.equal(pcpMulti.sharedHostInDp, false)
    assert.equal(pcpMulti.canToggleSharedHost, false)
  })

  it('handles NaN mid-typing inputs safely without crashing topology generation', () => {
    const base = preset(defaultExample).config
    const topo = buildHiSparseTopology({ ...base, tokens: Number.NaN, blockSize: Number.NaN, dp: Number.NaN })
    assert.ok(topo.numTokens >= 1)
    assert.ok(topo.hostBlocks.length >= 1)
    assert.ok(buildDiagramNodeMap(topo).host_source.granularityBadge.length > 0)
    assert.equal(buildCoreFlows(topo).length, 2)
    assert.ok(buildOperatorCards(topo).length >= 8)
  })

  it('simulates mixed hits, LRU eviction, and speculative request-union protection', () => {
    const mixed = simulateResidencyStep(SIM_PRESETS[0].input)
    assert.equal(mixed.hitStats.residentHits, 2)
    assert.equal(mixed.hitStats.hotHits, 2)
    assert.equal(mixed.hitStats.hostMisses, 2)
    assert.deepEqual(mixed.finalHotSlots, [2, 10, 7, 4])

    const spec = simulateResidencyStep(SIM_PRESETS[2].input)
    assert.deepEqual(spec.protectedHotSlots, [0, 1, 2])
    assert.equal(spec.finalHotSlots[1], 5)
  })

  it('evolves Hot LRU across unbounded autoregressive Decode steps with sliding ACTIVE_TAIL_PAGES and GPU Copy', () => {
    const gpuCopies = defaultGpuCopyBlocks(16, 2)
    assert.deepEqual(gpuCopies, [0])
    const seq = defaultSparseSequence(16, 2, gpuCopies, 0, 5, 3)
    assert.equal(seq.length, 5)
    assert.equal(seq.every(s => s.tokens.length === 3), true)
    const traj = simulateHotTrajectory(16, 2, seq, gpuCopies, 6, 3)

    // Step 1: Query=Token 16 (seqLen=17, Block 0 GPU Copy + Block 7,8 Pinned) -> 1 Res (16) + 2 cold (2, 5) -> 2/6
    assert.equal(traj[0].queryToken, 16)
    assert.equal(traj[0].seqLen, 17)
    assert.equal(traj[0].topK, 3)
    assert.equal(traj[0].capacity, 6)
    assert.deepEqual(traj[0].residentHits, [16])
    assert.deepEqual(traj[0].initialHotTags, [null, null, null, null, null, null])
    assert.deepEqual(traj[0].finalHotTags, [2, 5, null, null, null, null])
    assert.deepEqual(traj[0].finalLruSlots, [2, 3, 4, 5, 0, 1])
    assert.equal(traj[0].evictionCount, 0)

    // Step 2: Query=Token 17 (seqLen=18) -> 3 fresh cold (8, 10, 12) -> 5/6
    assert.equal(traj[1].queryToken, 17)
    assert.deepEqual(traj[1].finalHotTags, [2, 5, 8, 10, 12, null])
    assert.deepEqual(traj[1].finalLruSlots, [5, 0, 1, 2, 3, 4])
    assert.equal(traj[1].evictionCount, 0)

    // Step 3: Query=Token 18 (seqLen=19, Block 9 allocated -> Block 7 slides out!)
    // Rescues slot 0 (2 -> MRU), fills last empty slot 5 (3), evicts slot 1 (5 -> 11) -> 6/6 full!
    assert.equal(traj[2].queryToken, 18)
    assert.deepEqual(traj[2].residentBlockIds, [0, 8, 9])
    assert.deepEqual(traj[2].finalHotTags, [2, 11, 8, 10, 12, 3])
    assert.deepEqual(traj[2].finalLruSlots, [2, 3, 4, 5, 1, 0])
    assert.equal(traj[2].evictionCount, 1)

    // Step 4: Query=Token 19 (seqLen=20) -> all-hit (Res 19 + Hot 2, 10; 2 & 10 collide in H=8 UB hash table!)
    assert.equal(traj[3].queryToken, 19)
    assert.deepEqual(traj[3].finalHotTags, [2, 11, 8, 10, 12, 3])
    assert.equal(traj[3].swapEntries.length, 0)
    assert.equal(traj[3].ubHashTable[2].key, 2)
    assert.equal(traj[3].ubHashTable[3].key, 10)
    assert.equal(traj[3].ubHashTable[3].probeSteps, 1)

    // Step 5: Query=Token 20 (seqLen=21, Block 10 allocated -> Block 8 slides out!) -> evicts 3 LRU victims
    assert.equal(traj[4].queryToken, 20)
    assert.deepEqual(traj[4].residentBlockIds, [0, 9, 10])
    assert.equal(traj[4].evictionCount, 3)

    // Unbounded: Step 12 (Decode Token 27, seqLen=28) works without any cap
    const extended = [...seq, ...Array.from({ length: 7 }, (_, k) => ({ title: '续写', tokens: [16 + 5 + k] }))]
    const longTraj = simulateHotTrajectory(16, 2, extended, gpuCopies, 6, 3)
    assert.equal(longTraj.length, 12)
    assert.equal(longTraj[11].queryToken, 27)
    assert.equal(longTraj[11].seqLen, 28)

    // Overflow when > C cold tokens are selected in a single step
    const over = resolveHotStep(17, 2, new Set([0, 7, 8]), 7, [2, 3, 4, 5, 6], 4)
    assert.equal(over.hostMisses.length, 4)
    assert.deepEqual(over.overflowTokens, [6])
  })

  it('lays out all 30 layers x N Decode tokens with independent per-IndexGroup LRU trajectories', () => {
    const base = preset(defaultExample).config
    const topo30 = buildHiSparseTopology(
      { ...base, hisparseLayers: 30, hisparseIndexGroupSize: 4 },
      { stepCount: 6, stepIndex: 2, layerIndex: 5 },
    )
    assert.equal(topo30.numLayers, 30)
    assert.equal(topo30.sparseTrajectory.layerRows.length, 30)
    assert.equal(topo30.sparseTrajectory.numGroups, 8)
    // Layer 5 belongs to IndexGroup 1 (Leader = Layer 4, Follower = Layer 5,6,7)
    assert.equal(topo30.layerIndex, 5)
    assert.equal(topo30.groupId, 1)
    assert.equal(topo30.leaderLayerIndex, 4)
    assert.equal(topo30.layerRole, 'follower')
    assert.equal(topo30.sparseTrajectory.layerRows[0].role, 'leader')
    assert.equal(topo30.sparseTrajectory.layerRows[4].role, 'leader')
    assert.equal(topo30.sparseTrajectory.layerRows[28].role, 'leader')
    assert.equal(topo30.sparseTrajectory.layerRows[29].role, 'follower')
    assert.equal(topo30.sparseTrajectory.layerRows[29].stepResults.length, 6)

    // Independent per-layer Indexer mode (groupSize = 1 -> 30 independent groups)
    const perLayer = buildHiSparseTopology({ ...base, hisparseLayers: 30, hisparseIndexGroupSize: 1 })
    assert.equal(perLayer.sparseTrajectory.numGroups, 30)
    assert.equal(perLayer.sparseTrajectory.layerRows.every(r => r.role === 'leader'), true)
  })

  it('models HiSparse internal inputs (BlockPool spare, Host prefix hit revive, Hot capacity C)', () => {
    const base = preset('full').config

    // 1) gpuSpareBlocks = 0 -> Block 0 is evicted to null, only ACTIVE_TAIL_PAGES=2 remain Pin
    const tight = buildHiSparseTopology({
      ...base,
      tokens: 16,
      blockSize: 2,
      hisparseGpuSpareBlocks: 0,
      hisparseHostPrefixBlocks: 0,
      hisparseTopK: 2,
      hisparseHotCapacity: 3,
    })
    assert.equal(tight.residentBlocks[0].state, 'released')
    assert.equal(tight.residentBlocks[6].state, 'released')
    assert.equal(tight.residentBlocks[7].state, 'pinned')
    assert.equal(tight.residentBlocks[8].state, 'pinned')
    assert.equal(tight.allOnDevice, false)
    assert.equal(tight.topK, 2)
    assert.equal(tight.sparseStep.topK, 2)
    assert.equal(tight.sparseStep.capacity, 3)
    assert.equal(tight.hotPaddingRows, 1)
    assert.equal(tight.hotSlots.length, 3)

    // 2) gpuSpareBlocks = 3 + hostPrefixBlocks = 2 -> Block 0,1 are Revived Copies, Block 2 is Copy, Block 3..6 null
    const revived = buildHiSparseTopology({
      ...base,
      tokens: 16,
      blockSize: 2,
      hisparseGpuSpareBlocks: 3,
      hisparseHostPrefixBlocks: 2,
      hisparseHotCapacity: 6,
    })
    assert.equal(revived.residentBlocks[0].state, 'gpu_copy')
    assert.equal(revived.residentBlocks[0].isRevivedCopy, true)
    assert.equal(revived.residentBlocks[1].state, 'gpu_copy')
    assert.equal(revived.residentBlocks[1].isRevivedCopy, true)
    assert.equal(revived.residentBlocks[2].state, 'gpu_copy')
    assert.equal(revived.residentBlocks[2].isRevivedCopy, false)
    assert.equal(revived.residentBlocks[3].state, 'released')
    assert.equal(revived.hostBlocks[0].isPrefixHit, true)
    assert.equal(revived.hostBlocks[1].isPrefixHit, true)
    assert.equal(revived.hostBlocks[2].isPrefixHit, false)
    assert.equal(revived.sparseStep.capacity, 6)

    // 3) gpuSpareBlocks >= non-tail -> all_context_pages_on_device = true, zero Hot traffic
    const allDev = buildHiSparseTopology({
      ...base,
      tokens: 16,
      blockSize: 2,
      hisparseGpuSpareBlocks: 10,
    })
    assert.equal(allDev.allOnDevice, true)
    assert.equal(allDev.sparseStep.hostMisses.length, 0)
    assert.equal(allDev.sparseStep.occupiedAfter, 0)

    // 4) On-chip UB open-addressing hash table uses exact Knuth hash + linear probing
    assert.equal(ubHashSlot(2, 8), 2)
    assert.equal(ubHashSlot(10, 8), 2)
    const collision = resolveHotStep(17, 2, new Set([7, 8]), 7, [2, 10], 4)
    assert.equal(collision.ubHashSize, 8)
    assert.equal(collision.ubHashTable[2].key, 2)
    assert.equal(collision.ubHashTable[2].probeSteps, 0)
    assert.equal(collision.ubHashTable[3].key, 10)
    assert.equal(collision.ubHashTable[3].homeBucket, 2)
    assert.equal(collision.ubHashTable[3].probeSteps, 1)
    assert.equal(collision.ubHashTable[3].kind, 'miss')
  })
})
