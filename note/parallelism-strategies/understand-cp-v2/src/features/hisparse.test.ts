import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { stages as buildStages, validate } from '../core/layout.ts'
import { preset, update } from '../state.ts'
import { indices } from '../format.ts'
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
} from './forward.ts'
import { deserializeState, serializeState } from './storage.ts'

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

  it('auto-normalizes when toggling HiSparse ON and persists cleanly through storage round-trip', () => {
    // Start from colocated GQA and toggle HiSparse ON -> snaps cleanly to valid PD + MLA + Offload + HiSparse
    const gqa = preset('gqa')
    const enabled = update(gqa, { type: 'configure', changes: { hisparse: true } })
    assert.equal(validate(enabled.config), '')
    assert.equal(enabled.config.hisparse, true)
    assert.equal(enabled.config.split, true)
    assert.equal(enabled.config.model, 'mla')
    assert.equal(enabled.config.kvPool, true)
    assert.equal(enabled.config.layerwise, true)
    assert.equal(enabled.config.decodePCP, 1)
    assert.equal(enabled.config.decodeDCP, 1)
    assert.equal(enabled.config.decodeTP, enabled.config.tp)

    // Storage round-trip preserves hisparse=true
    const restored = deserializeState(JSON.parse(JSON.stringify(serializeState(enabled))))
    assert.equal(restored.config.hisparse, true)

    // Switching off kvPool auto-disables hisparse with notice instead of wedging
    const disabled = update(enabled, { type: 'configure', changes: { kvPool: false } })
    assert.equal(disabled.config.hisparse, false)
    assert.equal(validate(disabled.config), '')
    assert.ok(disabled.notice.includes('HiSparse'))
  })
})
