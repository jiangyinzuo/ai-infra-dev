import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { stages as buildStages, validate } from '../../core/layout.ts'
import { preset, update } from '../../state.ts'
import { indices } from '../../format.ts'
import {
  buildHiSparseTransferPlan,
  hisparsePushSourceAt,
  hisparseSummary,
  hisparseTopKPages,
  pushDcpStripeBounds,
} from './hisparse.ts'
import {
  buildForwardSteps,
  buildStepFlights,
  isCacheTrack,
  isHostTrack,
  isPoolTrack,
  layerIndexOfTrack,
  resolveHostCellPhase,
} from '../parallelism/forward.ts'
import { deserializeState, serializeState } from '../common/storage.ts'

describe('HiSparse Push/Pull model: _PushDcpStripe, replica ownership, RDMA granularity & forward steps', () => {
  it('pushDcpStripeBounds matches all 10 cases of vllm-ascend test_push_dcp_stripe_page_row_bounds', () => {
    const cases: Array<[number, number, number, number, number, [number, number]]> = [
      [1, 0, 1, 1, 21, [1, 1]], // Unsharded default: owns both global boundary pages
      [1, 2, 0, 1, 21, [1, 1]], // Replicated layer on non-zero DCP rank still owns both boundaries
      [2, 0, 4, 1, 21, [1, 4]], // Owns global first page [1, 4), interior last page full
      [2, 1, 4, 1, 21, [0, 1]], // Interior first page full, owns global last page [0, 1)
      [4, 1, 4, 1, 21, [0, 1]], // Global block 5 -> rank 1 owns global last page [0, 1)
      [4, 2, 4, 1, 21, [0, 4]], // Owns neither global boundary page (only block 2)
      [4, 0, 4, 1, 3, [1, 3]],  // Single global page owned by rank 0
      [2, 0, 8, 1, 21, [1, 1]], // Multi-block stripe: rank 0 owns both block 0 and block 5
      [2, 1, 8, 1, 21, [0, 4]], // Multi-block stripe: rank 1 owns only interior blocks 2, 3
      [2, 0, 4, 0, 16, [0, 4]], // Block-aligned boundaries
    ]
    for (const [dcpSize, dcpRank, interleave, startToken, endToken, [expStart, expStop]] of cases) {
      const b = pushDcpStripeBounds(dcpSize, dcpRank, interleave, 4, startToken, endToken)
      assert.deepEqual(
        [b.firstPageStartRow, b.lastPageStopRow],
        [expStart, expStop],
        `Mismatch for dcpSize=${dcpSize}, dcpRank=${dcpRank}, interleave=${interleave}, [${startToken}, ${endToken})`,
      )
    }
  })

  it('selects distinct P replica groups for D0 vs D1 Indexer under DCP=PCP while Host Source always uses g0 (D0 MR)', () => {
    const base = update(preset('hisparse'), { type: 'configure', changes: { dcp: 2 } })
    assert.equal(validate(base.config), '')
    const [p, d] = buildStages(base.config)
    const summary = hisparseSummary(p, d)
    assert.equal(summary.replicas, 2)
    assert.deepEqual(summary.hostPushRanks, [0, 2]) // dcp_group 0: P0, P2
    assert.deepEqual(summary.indexerPushRanksByD, [[0, 2], [1, 3]]) // D0 <- g0, D1 <- g1

    // Page 0 (pos 0..3, shard 0): Host <- P0, D0 Idx <- P0, D1 Idx <- P1
    assert.equal(hisparsePushSourceAt(p, d, 0, 0, 'host'), 0)
    assert.equal(hisparsePushSourceAt(p, d, 0, 0, 'indexer'), 0)
    assert.equal(hisparsePushSourceAt(p, d, 1, 0, 'indexer'), 1)
    // Page 1 (pos 4..7, shard 1): Host <- P2, D0 Idx <- P2, D1 Idx <- P3
    assert.equal(hisparsePushSourceAt(p, d, 0, 4, 'host'), 2)
    assert.equal(hisparsePushSourceAt(p, d, 0, 4, 'indexer'), 2)
    assert.equal(hisparsePushSourceAt(p, d, 1, 4, 'indexer'), 3)
  })

  it('distinguishes Push vs Pull RDMA granularity (whole-page, row-slice, per-token-row, and Pull CPU reorder)', () => {
    const [p, d] = buildStages(preset('hisparse').config)

    // 1) Push + Token-Fused + Packed Key-Scale on [0, 15): 4 Host WRITEs (3 full + 1 tail slice), 5*2=10 Indexer WRITEs
    const pushFused = buildHiSparseTransferPlan(p, d, {
      protocol: 'push',
      mainLayout: 'token-fused',
      indexerLayout: 'packed-key-scale',
      startToken: 0,
      endToken: 15,
    })
    assert.equal(pushFused.mainGranularityTag, 'mixed')
    assert.equal(pushFused.hostTotalOps, 4)
    assert.equal(pushFused.hostPages[3].granularity, 'page-row-slice')
    assert.equal(pushFused.hostPages[3].stopRow, 3)
    assert.equal(pushFused.indexerPagesD0[0].opCount, 1) // Full packed Key+Scale = 1 WRITE
    assert.equal(pushFused.indexerPagesD0[3].opCount, 2) // Clipped packed Key+Scale = 2 slices (Key + Scale)
    assert.equal(pushFused.indexerTotalOpsAllD, 10)
    assert.equal(pushFused.needsHostReorder, false)

    // 2) Push + Component-Major on [1, 15): 14 valid tokens * 2 components = 28 per-token WRITEs!
    const pushComp = buildHiSparseTransferPlan(p, d, {
      protocol: 'push',
      mainLayout: 'component-major',
      indexerLayout: 'packed-key-scale',
      startToken: 1,
      endToken: 15,
    })
    assert.equal(pushComp.mainGranularityTag, 'token')
    assert.equal(pushComp.hostTotalOps, 28)
    assert.ok(pushComp.hostPages.every(pg => pg.granularity === 'per-token-row'))
    assert.equal(pushComp.hostPages[0].clippedFirst, true)
    assert.equal(pushComp.hostPages[3].clippedLast, true)

    // 3) Pull + Component-Major on [0, 16): 4 pages * 2 whole component READs = 8 ops + CPU reorder (NOT per-token!)
    const pullComp = buildHiSparseTransferPlan(p, d, {
      protocol: 'pull',
      mainLayout: 'component-major',
      indexerLayout: 'packed-key-scale',
      startToken: 0,
      endToken: 16,
    })
    assert.equal(pullComp.mainGranularityTag, 'block')
    assert.equal(pullComp.hostTotalOps, 8)
    assert.equal(pullComp.needsHostReorder, true)
    assert.ok(pullComp.hostPages.every(pg => pg.granularity === 'component-block' && !pg.clippedFirst && !pg.clippedLast))
  })

  it('builds HiSparse forward steps with Pool Put + MemFabric Host/Indexer Push + Top-K Host Fetch and zero Decode Pool Load', () => {
    const state = preset('hisparse')
    const stages = buildStages(state.config)
    const steps = buildForwardSteps(stages, state.input, true, true, true)
    const visible = indices([0, state.config.tokens])

    // Decode must NOT load from Pool Store in HiSparse mode
    assert.equal(steps.some(s => s.commOp?.kind === 'pool-load'), false)
    // Prefill performs per-layer Pool Put + Push Host + Push Indexer for L0 and L1
    for (const l of [0, 1]) {
      const put = steps.find(s => s.id === `p-l${l}-pool-put`)!
      const pushHost = steps.find(s => s.id === `p-l${l}-hisparse-push-host`)!
      const pushIdx = steps.find(s => s.id === `p-l${l}-hisparse-push-indexer`)!
      const replayFetch = steps.find(s => s.id === `d-replay-hisparse-fetch-l${l}`)!
      const decodeFetch = steps.find(s => s.id === `d-hisparse-fetch-l${l}`)!
      assert.ok(put && pushHost && pushIdx && replayFetch && decodeFetch)

      // Host Push transfers strictly positions [0, 15) into HOST (pos 15 clipped!)
      const hostFlights = buildStepFlights(pushHost, stages, state.input, visible, 'push')
      assert.equal(hostFlights.length, 15)
      assert.ok(hostFlights.every(f => f.fromSide === 'P' && f.toSide === 'HOST' && isHostTrack(f.toTrack) && layerIndexOfTrack(f.toTrack) === l))
      assert.equal(hostFlights.some(f => f.pos === 15), false)
      assert.equal(resolveHostCellPhase(pushHost, stages[0].plan, 14, l), 'receiving')
      assert.equal(resolveHostCellPhase(pushHost, stages[0].plan, 15, l), 'empty')

      // Indexer Push transfers positions [0, 15) to BOTH D0 and D1 (30 flights)
      const idxFlights = buildStepFlights(pushIdx, stages, state.input, visible, 'push')
      assert.equal(idxFlights.length, 30)
      assert.ok(idxFlights.every(f => f.fromSide === 'P' && f.toSide === 'D' && isCacheTrack(f.toTrack) && layerIndexOfTrack(f.toTrack) === l))

      // Pool Put still writes all 16 Prefill positions into POOL
      const poolFlights = buildStepFlights(put, stages, state.input, visible, 'push')
      assert.equal(poolFlights.length, 16)
      assert.ok(poolFlights.every(f => f.toSide === 'POOL' && isPoolTrack(f.toTrack) && layerIndexOfTrack(f.toTrack) === l))

      // Top-K Host Fetch loads only selected sparse pages from HOST -> D kv track
      const topK = hisparseTopKPages(16, 4, l)
      assert.ok(topK.selectedPages.includes(0) && topK.selectedPages.includes(3))
      assert.ok(topK.skippedPages.length > 0)
      const fetchFlights = buildStepFlights(replayFetch, stages, state.input, visible, 'push')
      assert.equal(fetchFlights.length, topK.selectedPositions.length * 2) // 2 D ranks
      assert.ok(fetchFlights.every(f => f.fromSide === 'HOST' && f.toSide === 'D' && f.toTrack === 'kv'))
    }
  })

  it('supports all 4 combinations of {Push, Pull} x {kvPool=false, kvPool=true} independently of KV pooling', () => {
    const base = preset('hisparse')
    const visible = indices([0, base.config.tokens])

    // 1) Pure Layerwise Push (kvPool=false, layerwise=true): NO pool-put, HAS per-layer Host & Indexer Push
    const purePush = update(base, { type: 'configure', changes: { kvPool: false } })
    assert.equal(purePush.config.hisparse, true)
    assert.equal(purePush.config.kvPool, false)
    assert.equal(validate(purePush.config), '')
    const purePushStages = buildStages(purePush.config)
    const purePushSteps = buildForwardSteps(purePushStages, purePush.input, false, true, true)
    assert.equal(purePushSteps.some(s => s.commOp?.kind === 'pool-put' || s.commOp?.kind === 'pool-load'), false)
    assert.ok(purePushSteps.some(s => s.id === 'p-l0-hisparse-push-host'))
    assert.ok(purePushSteps.some(s => s.id === 'p-l1-hisparse-push-indexer'))
    assert.ok(purePushSteps.some(s => s.id === 'd-hisparse-fetch-l1'))

    // 2) Pure MemFabric Pull (kvPool=false, layerwise=false): supports unequal P/D TP! Bulk Pull Host + Indexer
    const purePull = update(purePush, {
      type: 'configure',
      changes: { layerwise: false, tp: 4, pcp: 1, dcp: 2, decodeTP: 2 },
    })
    assert.equal(purePull.config.hisparse, true)
    assert.equal(validate(purePull.config), '')
    const purePullStages = buildStages(purePull.config)
    const purePullSteps = buildForwardSteps(purePullStages, purePull.input, false, false, true)
    const pullHost = purePullSteps.find(s => s.id === 'd-hisparse-pull-host')!
    const pullIdx = purePullSteps.find(s => s.id === 'd-hisparse-pull-indexer')!
    assert.ok(pullHost && pullIdx)
    assert.equal(purePullSteps.some(s => s.commOp?.kind === 'pool-put' || s.commOp?.kind === 'pool-load'), false)
    // Bulk Pull across 2 layers: 15 positions * 2 layers = 30 Host flights; 15 * 2 layers * 2 D ranks = 60 Indexer flights
    const pullHostFlights = buildStepFlights(pullHost, purePullStages, purePull.input, visible, 'pull')
    const pullIdxFlights = buildStepFlights(pullIdx, purePullStages, purePull.input, visible, 'pull')
    assert.equal(pullHostFlights.length, 30)
    assert.equal(pullIdxFlights.length, 60)

    // 3) Bulk Pool Put + MemFabric Pull (kvPool=true, layerwise=false): P writes Pool, D Pulls from P (no Pool Load)
    const poolPull = update(base, { type: 'configure', changes: { layerwise: false } })
    assert.equal(poolPull.config.hisparse, true)
    assert.equal(poolPull.config.kvPool, true)
    assert.equal(validate(poolPull.config), '')
    const poolPullStages = buildStages(poolPull.config)
    const poolPullSteps = buildForwardSteps(poolPullStages, poolPull.input, true, false, true)
    assert.ok(poolPullSteps.some(s => s.id === 'p-pool-put'))
    assert.ok(poolPullSteps.some(s => s.id === 'd-hisparse-pull-host'))
    assert.ok(poolPullSteps.some(s => s.id === 'd-hisparse-pull-indexer'))
    assert.equal(poolPullSteps.some(s => s.commOp?.kind === 'pool-load'), false)
  })

  it('auto-normalizes when toggling HiSparse ON without forcing kvPool or layerwise, and persists cleanly', () => {
    // Start from GQA (kvPool=false, layerwise=false) and toggle HiSparse ON -> keeps kvPool=false & layerwise=false!
    const gqa = preset('gqa')
    const enabled = update(gqa, { type: 'configure', changes: { hisparse: true } })
    assert.equal(validate(enabled.config), '')
    assert.equal(enabled.config.hisparse, true)
    assert.equal(enabled.config.split, true)
    assert.equal(enabled.config.model, 'mla')
    assert.equal(enabled.config.kvPool, false)
    assert.equal(enabled.config.layerwise, false)
    assert.equal(enabled.config.decodePCP, 1)
    assert.equal(enabled.config.decodeDCP, 1)

    // Storage round-trip preserves hisparse=true
    const restored = deserializeState(JSON.parse(JSON.stringify(serializeState(enabled))))
    assert.equal(restored.config.hisparse, true)

    // Switching to colocated (split=false) auto-disables hisparse cleanly
    const colocated = update(enabled, { type: 'configure', changes: { split: false } })
    assert.equal(colocated.config.hisparse, false)
    assert.equal(validate(colocated.config), '')
    assert.ok(colocated.notice.includes('HiSparse'))
  })

  it('distinguishes virtual block (B_v), manager physical block (B_m), DCP stripe (I), and kernel block (B_k) via map_push_blocks', () => {
    // 1) P.dcp=2, I=4, B_k=4, B_m=4 (scale=1) on [0, 15):
    //    P virtual block B_v = 2 * 4 = 8 -> P needs 2 virtual/physical blocks (#3, #1) per rank
    //    D Host (DCP=1) needs 4 physical blocks (#5, #2, #1, #6)
    const stateDcp2 = update(preset('hisparse'), { type: 'configure', changes: { dcp: 2, interleave: 4, decodeInterleave: 4 } })
    const [p2, d2] = buildStages(stateDcp2.config)
    const planBasic = buildHiSparseTransferPlan(p2, d2, {
      protocol: 'push',
      mainLayout: 'token-fused',
      indexerLayout: 'packed-key-scale',
      startToken: 0,
      endToken: 15,
    })
    assert.equal(planBasic.blocks.kernelBlockSize, 4)
    assert.equal(planBasic.blocks.interleave, 4)
    assert.equal(planBasic.blocks.managerBlockSize, 4)
    assert.equal(planBasic.blocks.blockSizeScale, 1)
    assert.equal(planBasic.blocks.prefillVirtualBlockSize, 8)
    assert.equal(planBasic.blocks.prefillNumVirtualBlocks, 2)
    assert.equal(planBasic.blocks.totalGlobalKernelBlocks, 4)
    assert.ok(planBasic.blocks.prefillMgrPhysBlocks.every(id => id > 0))
    assert.ok(planBasic.blocks.decodeHostPhysBlocks.every(id => id > 0))
    // Both r=0 (K0) and r=1 (K1) read V0 -> p_blocks[0] (#3), writing to distinct D Host blocks (#5 vs #2)!
    assert.equal(planBasic.hostPages[0].prefillVirtualBlock, 0)
    assert.equal(planBasic.hostPages[0].prefillPhysKernelId, 3)
    assert.equal(planBasic.hostPages[0].decodeHostPhysBlock, 5)
    assert.equal(planBasic.hostPages[1].prefillVirtualBlock, 0)
    assert.equal(planBasic.hostPages[1].prefillPhysKernelId, 3)
    assert.equal(planBasic.hostPages[1].decodeHostPhysBlock, 2)
    assert.equal(planBasic.hostPages[2].prefillVirtualBlock, 1)
    assert.equal(planBasic.hostPages[2].prefillPhysKernelId, 1)
    assert.equal(planBasic.hostPages[2].decodeHostPhysBlock, 1)

    // 2) Multi-kernel-block stripe + virtual block splitting:
    //    P.dcp=2, I=8, B_k=4, B_m=8 (scale=2, B_v=16) on [1, 21) (mirrors test_hisparse_pd.py case 8 & 9!)
    const stateMulti = update(preset('hisparse'), {
      type: 'configure',
      changes: { tokens: 22, dcp: 2, interleave: 8, decodeInterleave: 8 },
    })
    const [pm, dm] = buildStages(stateMulti.config)
    const planMulti = buildHiSparseTransferPlan(pm, dm, {
      protocol: 'push',
      mainLayout: 'token-fused',
      indexerLayout: 'key-only',
      startToken: 1,
      endToken: 21,
      kernelBlockSize: 4,
      managerBlockSize: 8,
    })
    assert.equal(planMulti.blocks.kernelBlockSize, 4)
    assert.equal(planMulti.blocks.interleave, 8)
    assert.equal(planMulti.blocks.managerBlockSize, 8)
    assert.equal(planMulti.blocks.blockSizeScale, 2)
    assert.equal(planMulti.blocks.kernelBlocksPerStripe, 2)
    assert.equal(planMulti.blocks.prefillVirtualBlockSize, 16)
    assert.equal(planMulti.blocks.prefillNumVirtualBlocks, 2) // V0 [0..15], V1 [16..20]
    assert.equal(planMulti.blocks.totalGlobalKernelBlocks, 6) // K0..K5
    // K0, K1 belong to stripe 0 (r=0, V0 -> #3*2+0=#6, #3*2+1=#7); K0 is head-clipped [1,4), K1 is full [0,4)
    assert.equal(planMulti.hostPages[0].dcpRank, 0)
    assert.equal(planMulti.hostPages[0].prefillPhysKernelId, 6)
    assert.equal(planMulti.hostPages[0].startRow, 1)
    assert.equal(planMulti.hostPages[1].dcpRank, 0)
    assert.equal(planMulti.hostPages[1].prefillPhysKernelId, 7)
    assert.equal(planMulti.hostPages[1].startRow, 0)
    // K2, K3 belong to stripe 1 (r=1, V0 -> #3*2+0=#6, #3*2+1=#7); neither clipped!
    assert.equal(planMulti.hostPages[2].dcpRank, 1)
    assert.equal(planMulti.hostPages[2].clippedFirst, false)
    assert.equal(planMulti.hostPages[3].dcpRank, 1)
    assert.equal(planMulti.hostPages[3].clippedLast, false)
    // K4, K5 belong to stripe 2 (r=0, V1 -> #1*2+0=#2, #1*2+1=#3); K5 is tail-clipped [0,1)!
    assert.equal(planMulti.hostPages[4].prefillVirtualBlock, 1)
    assert.equal(planMulti.hostPages[4].prefillPhysKernelId, 2)
    assert.equal(planMulti.hostPages[5].prefillPhysKernelId, 3)
    assert.equal(planMulti.hostPages[5].stopRow, 1)
    assert.equal(planMulti.hostPages[5].clippedLast, true)
  })
})
