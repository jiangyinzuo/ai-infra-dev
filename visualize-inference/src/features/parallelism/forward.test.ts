import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { stages as buildStages, validate } from '../../core/layout.ts'
import { examples, preset, update } from '../../state.ts'
import { indices } from '../../format.ts'
import {
  buildForwardSteps,
  buildStepFlights,
  isCacheTrack,
  isPoolTrack,
  layerIndexOfTrack,
  resolveCellPhase,
  resolveHostCellPhase,
  resolvePoolCellPhase,
} from './forward.ts'
import { buildHiSparseTransferPlan } from '../hisparse/hisparse.ts'
import { rankLayout } from '../../core/layout.ts'
import { poolKeyHeadGroups, poolReadersAt, poolWriterCounts, poolWritersAt } from './kvPool.ts'

describe('forward step machine & KV Pooling invariants across all presets', () => {
  for (const name of Object.keys(examples)) {
    for (const kvPool of [false, true]) {
      it(`preset "${name}" (kvPool=${kvPool}): valid steps, strict track invariants, non-empty commOps`, () => {
        const base = preset(name)
        const config = { ...base.config, kvPool }
        const stages = buildStages(config)
        const steps = buildForwardSteps(stages, base.input, kvPool)
        const visible = indices([0, config.tokens])

        // Unique step IDs, proper init -> done lifecycle
        const ids = new Set(steps.map(s => s.id))
        assert.equal(ids.size, steps.length, `Duplicate step id in ${name}`)
        assert.equal(steps[0].id, 'init')
        assert.equal(steps.at(-1)!.id, 'd-sample')

        // Pool steps presence matches kvPool toggle
        const hasPoolPut = steps.some(s => s.commOp?.kind === 'pool-put')
        const hasPoolLoad = steps.some(s => s.commOp?.kind === 'pool-load')
        const hasP2P = steps.some(s => s.commOp?.kind === 'pd-kv-transfer')
        assert.equal(hasPoolPut, kvPool)
        assert.equal(hasPoolLoad, kvPool)
        if (kvPool) {
          assert.equal(hasP2P, false, 'P2P transfer should be replaced by Pool Store Put/Load when kvPool=true')
        }

        // Check every step's flights and invariants
        for (const step of steps) {
          const flights = buildStepFlights(step, stages, base.input, visible, 'push')
          if (step.commOp && step.commOp.kind !== 'decode-lse-local') {
            assert.ok(
              flights.length > 0,
              `Expected flights for ${name} (kvPool=${kvPool}) step ${step.id} (${step.commOp.kind})`,
            )
          }

          for (const f of flights) {
            if (step.commOp?.kind === 'pool-put') {
              assert.ok(f.fromSide === 'P' || f.fromSide === 'R')
              assert.ok(isCacheTrack(f.fromTrack))
              assert.equal(f.toSide, 'POOL')
              assert.ok(isPoolTrack(f.toTrack))
            } else if (step.commOp?.kind === 'pool-load') {
              assert.equal(f.fromSide, 'POOL')
              assert.ok(isPoolTrack(f.fromTrack))
              assert.ok(f.toSide === 'D' || f.toSide === 'R')
              assert.ok(isCacheTrack(f.toTrack))
            } else {
              assert.equal(
                f.fromTrack,
                f.toTrack,
                `Collective flight must stay on same track: ${step.id} ${f.fromTrack} -> ${f.toTrack}`,
              )
            }
          }
        }
      })
    }
  }

  it('Step 9 (DCP AllGather) gathers ALL 16 prompt positions onto every rank in full preset', () => {
    const base = preset('full')
    const stages = buildStages(base.config)
    const steps = buildForwardSteps(stages, base.input, false)
    const step9 = steps.find(s => s.id === 'p-dcp-gather')
    assert.ok(step9)
    const visible = indices([0, 16])
    const flights = buildStepFlights(step9, stages, base.input, visible, 'push')
    // 16 positions * 3 destination ranks per position = 48 flights
    assert.equal(flights.length, 48)
    for (let pos = 0; pos < 16; pos++) {
      const forPos = flights.filter(f => f.pos === pos)
      assert.equal(forPos.length, 3, `Expected 3 incoming DCP AllGather flights for pos ${pos}`)
      const sources = new Set(forPos.map(f => f.fromRank))
      assert.equal(sources.size, 1, `Each pos has exactly 1 owning DCP shard source`)
    }
  })

  it('KV Pool deduplication matches vllm-ascend put_step & dcp_write_layout across topologies', () => {
    // 1. MLA dcp=2 (2 replica groups): each pos has 1 writer, balanced across all 4 cards (4 each out of 16)
    const pcpStages = buildStages({ ...preset('pcp').config, kvPool: true })
    const pcpCounts = poolWriterCounts(pcpStages[0])
    assert.deepEqual(pcpCounts, [4, 4, 4, 4])

    // 2. MLA dcp=4 (1 group, 4 distinct shards): each pos has 1 writer, 4 each out of 16
    const fullStages = buildStages({ ...preset('full').config, kvPool: true })
    assert.deepEqual(poolWriterCounts(fullStages[0]), [4, 4, 4, 4])

    // 3. GQA (tp=4, pcp=2, dcp=1, kvHeads=2): put_step=2, 2 KV head groups -> 2 writers/pos, balanced across 8 cards
    const gqaStages = buildStages({ ...preset('gqa').config, kvPool: true })
    assert.equal(poolKeyHeadGroups(gqaStages[0]), 2)
    for (let pos = 0; pos < 16; pos++) {
      assert.equal(poolWritersAt(gqaStages[0], pos).length, 2)
    }
    assert.deepEqual(poolWriterCounts(gqaStages[0]), [4, 4, 4, 4, 4, 4, 4, 4])

    // 4. MQA (tp=4, pcp=1, dcp=1, kvHeads=1): put_step=4 -> 1 writer/pos, balanced across 4 cards
    const mqaStages = buildStages({ ...preset('mqa').config, kvPool: true })
    assert.equal(poolKeyHeadGroups(mqaStages[0]), 1)
    assert.deepEqual(poolWriterCounts(mqaStages[0]), [4, 4, 4, 4])

    // 5. MHA (tp=2, pcp=2, dcp=1, kvHeads=8): put_step=1, 2 TP head shards, PCP deduplicated -> 2 writers/pos
    const mhaStages = buildStages({ ...preset('mha').config, kvPool: true })
    assert.equal(poolKeyHeadGroups(mhaStages[0]), 2)
    assert.deepEqual(poolWriterCounts(mhaStages[0]), [8, 8, 8, 8])
  })

  it('KV Pool Store lifecycle handles recompute=ignore, mla, and linear accurately', () => {
    for (const recompute of ['ignore', 'mla', 'linear'] as const) {
      const base = preset('full')
      const { config } = update(base, { type: 'configure', changes: { kvPool: true, recompute } })
      const stages = buildStages(config)
      const plan = stages[0].plan
      const steps = buildForwardSteps(stages, base.input, true)

      const initStep = steps[0]
      const putStep = steps.find(s => s.id === 'p-pool-put')!
      const loadStep = steps.find(s => s.id === 'd-pool-load')!
      const doneStep = steps.at(-1)!

      assert.equal(resolvePoolCellPhase(initStep, plan, 0), 'empty')
      assert.equal(resolvePoolCellPhase(putStep, plan, 0), 'receiving')
      assert.equal(resolvePoolCellPhase(loadStep, plan, 0), 'reading')
      assert.equal(resolvePoolCellPhase(doneStep, plan, 0), 'resident')
      assert.equal(resolvePoolCellPhase(doneStep, plan, plan.prompt), 'empty')

      if (recompute === 'mla') {
        // Position 15 was written by P (prefill=16) but not loaded by D (prefix=15, D replays pos 15)
        assert.equal(resolvePoolCellPhase(putStep, plan, 15), 'receiving')
        assert.equal(resolvePoolCellPhase(loadStep, plan, 15), 'resident')
        assert.equal(poolReadersAt(stages[1], 15).length, 0)
      } else if (recompute === 'linear') {
        // Position 15 truncated on P (prefill=15), so Store slot 15 stays empty
        assert.equal(resolvePoolCellPhase(putStep, plan, 15), 'empty')
        assert.equal(resolvePoolCellPhase(doneStep, plan, 15), 'empty')
      } else {
        // ignore: all 16 positions written and read
        assert.equal(resolvePoolCellPhase(loadStep, plan, 15), 'reading')
        assert.ok(poolReadersAt(stages[1], 15).length > 0)
      }
    }
  })

  it('PD Layerwise Push (use_layerwise=True, 3 layers) pushes each layer independently and respects MLA vs GQA hook order', () => {
    // 1. MLA (3 layers): save_kv_layer fires AFTER W_O -> Y, and D L0 turns resident while P computes L1!
    const mlaBase = preset('full')
    const mlaConfig = { ...mlaBase.config, kvPool: false, layerwise: true, layers: 3 }
    const mlaStages = buildStages(mlaConfig)
    const mlaSteps = buildForwardSteps(mlaStages, mlaBase.input, false, true)
    const visible = indices([0, 16])

    const l0YIdx = mlaSteps.findIndex(s => s.id === 'p-y-l0')
    const l0PushIdx = mlaSteps.findIndex(s => s.id === 'p-l0-push')
    const l1QkvIdx = mlaSteps.findIndex(s => s.id === 'p-qkv-l1')
    const l1PushIdx = mlaSteps.findIndex(s => s.id === 'p-l1-push')
    const l2PushIdx = mlaSteps.findIndex(s => s.id === 'p-l2-push')
    assert.ok(l0YIdx > 0 && l0PushIdx === l0YIdx + 1, 'MLA L0 Push must fire right after L0 W_O')
    assert.ok(l1QkvIdx > l0PushIdx && l1PushIdx > l1QkvIdx && l2PushIdx > l1PushIdx)

    // While P computes L1 QKV, D already has L0 KVCache resident, while D L1 & L2 are still empty!
    const d0 = rankLayout(mlaStages[1], 0)
    assert.equal(resolveCellPhase(mlaSteps[l1QkvIdx], mlaStages[1], d0, mlaBase.input, 'cache', 0, true, true, 0).phase, 'resident')
    assert.equal(resolveCellPhase(mlaSteps[l1QkvIdx], mlaStages[1], d0, mlaBase.input, 'cache', 0, true, true, 1).phase, 'empty')
    assert.equal(resolveCellPhase(mlaSteps[l1QkvIdx], mlaStages[1], d0, mlaBase.input, 'cache', 0, true, true, 2).phase, 'empty')

    // Each layerwise push step ONLY transfers that single layer's cache track
    for (const [l, idx] of [[0, l0PushIdx], [1, l1PushIdx], [2, l2PushIdx]] as const) {
      const flights = buildStepFlights(mlaSteps[idx], mlaStages, mlaBase.input, visible, 'push')
      assert.ok(flights.length > 0)
      for (const f of flights) {
        assert.equal(f.fromSide, 'P')
        assert.equal(f.toSide, 'D')
        assert.ok(isCacheTrack(f.fromTrack) && f.fromTrack === f.toTrack)
        assert.equal(layerIndexOfTrack(f.fromTrack), l)
      }
    }

    // 2. GQA (2 layers): @maybe_transfer_kv_layer fires right AFTER Attention (O), BEFORE W_O!
    const gqaBase = preset('gqa')
    const gqaConfig = { ...gqaBase.config, kvPool: false, layerwise: true, layers: 2 }
    const gqaStages = buildStages(gqaConfig)
    const gqaSteps = buildForwardSteps(gqaStages, gqaBase.input, false, true)
    const gqaAttn0 = gqaSteps.findIndex(s => s.id === 'p-attn-l0')
    const gqaPush0 = gqaSteps.findIndex(s => s.id === 'p-l0-push')
    const gqaY0 = gqaSteps.findIndex(s => s.id === 'p-y-l0')
    assert.ok(gqaAttn0 > 0 && gqaPush0 === gqaAttn0 + 1 && gqaY0 === gqaPush0 + 1, 'GQA L0 Push must fire between Attention and W_O')
  })

  it('Pool Store Layerwise (use_layerwise=True, 2 layers) pipelines per-layer Put & Load on both P/D and Colocated', () => {
    // 1. P/D MLA (2 layers, kvPool=true, layerwise=true)
    const base = preset('full')
    const config = { ...base.config, kvPool: true, layerwise: true, layers: 2 }
    const stages = buildStages(config)
    const steps = buildForwardSteps(stages, base.input, true, true)
    const visible = indices([0, 16])

    const put0 = steps.find(s => s.id === 'p-l0-pool-put')!
    const put1 = steps.find(s => s.id === 'p-l1-pool-put')!
    const load0 = steps.find(s => s.id === 'd-replay-l0-pool-load')!
    const load1 = steps.find(s => s.id === 'd-replay-l1-pool-load')!
    assert.ok(put0 && put1 && load0 && load1)

    // During L0 Put: Pool L0 is receiving, Pool L1 is still empty
    assert.equal(resolvePoolCellPhase(put0, stages[0].plan, 0, 0), 'receiving')
    assert.equal(resolvePoolCellPhase(put0, stages[0].plan, 0, 1), 'empty')
    // During L1 Put: Pool L0 is resident, Pool L1 is receiving
    assert.equal(resolvePoolCellPhase(put1, stages[0].plan, 0, 0), 'resident')
    assert.equal(resolvePoolCellPhase(put1, stages[0].plan, 0, 1), 'receiving')

    // Verify flights strictly match layer index
    for (const [step, l] of [[put0, 0], [put1, 1]] as const) {
      const fl = buildStepFlights(step, stages, base.input, visible, 'push')
      assert.ok(fl.length > 0)
      for (const f of fl) {
        assert.ok(isCacheTrack(f.fromTrack) && isPoolTrack(f.toTrack))
        assert.equal(layerIndexOfTrack(f.fromTrack), l)
        assert.equal(layerIndexOfTrack(f.toTrack), l)
      }
    }
    for (const [step, l] of [[load0, 0], [load1, 1]] as const) {
      const fl = buildStepFlights(step, stages, base.input, visible, 'push')
      assert.ok(fl.length > 0)
      for (const f of fl) {
        assert.ok(isPoolTrack(f.fromTrack) && isCacheTrack(f.toTrack))
        assert.equal(layerIndexOfTrack(f.fromTrack), l)
        assert.equal(layerIndexOfTrack(f.toTrack), l)
      }
    }

    // 2. Bulk multi-layer (use_layerwise=False, layers=3, kvPool=true): single Put transfers ALL 3 layers at once
    const bulkCfg = { ...base.config, kvPool: true, layerwise: false, layers: 3 }
    const bulkStages = buildStages(bulkCfg)
    const bulkSteps = buildForwardSteps(bulkStages, base.input, true, false)
    const bulkPut = bulkSteps.find(s => s.id === 'p-pool-put')!
    const bulkFlights = buildStepFlights(bulkPut, bulkStages, base.input, visible, 'push')
    const putLayers = new Set(bulkFlights.map(f => layerIndexOfTrack(f.toTrack)))
    assert.deepEqual([...putLayers].sort(), [0, 1, 2])

    // 3. Colocated MHA (2 layers, kvPool=true, layerwise=true): Put fires before W_O, Load fires in Decode per layer
    const mhaBase = preset('mha')
    const mhaCfg = { ...mhaBase.config, kvPool: true, layerwise: true, layers: 2 }
    const mhaStages = buildStages(mhaCfg)
    const mhaSteps = buildForwardSteps(mhaStages, mhaBase.input, true, true)
    assert.ok(mhaSteps.findIndex(s => s.id === 'p-l0-pool-put') < mhaSteps.findIndex(s => s.id === 'p-y-l0'))
    assert.ok(mhaSteps.some(s => s.id === 'd-l0-pool-load'))
    assert.ok(mhaSteps.some(s => s.id === 'd-l1-pool-load'))
  })

  it('auto-bumps layers from 1 to 2 when enabling use_layerwise and clamps layers to 1..3', () => {
    const s0 = preset('full')
    assert.equal(s0.config.layers, 1)
    const s1 = update(s0, { type: 'configure', changes: { layerwise: true } })
    assert.equal(s1.config.layerwise, true)
    assert.equal(s1.config.layers, 2)
    const s2 = update(s1, { type: 'configure', changes: { layers: 5 } })
    assert.equal(s2.config.layers, 3)
    const s3 = update(s2, { type: 'configure', changes: { layers: 0 } })
    assert.equal(s3.config.layers, 1)
  })

  it('SP-zone operators (Post-Attn Norm, MoE/FFN, L>0 Input Norm, Exit AllGather) animate strictly on SP shards', () => {
    const base = preset('sp')
    const cfg = { ...base.config, layers: 2 }
    const stages = buildStages(cfg)
    const steps = buildForwardSteps(stages, base.input, false, false)
    const visible = indices([0, cfg.tokens])

    const l0Norm = steps.find(s => s.id === 'p-l0-sp-post-norm')!
    const l0Mlp = steps.find(s => s.id === 'p-l0-sp-mlp')!
    const l1InNorm = steps.find(s => s.id === 'p-l1-x')!
    const l1Exit = steps.find(s => s.id === 'p-l1-sp-exit')!
    const dReplayExit = steps.find(s => s.id === 'd-replay-l1-sp-exit')!
    const dDecodeNorm = steps.find(s => s.id === 'd-l1-sp-post-norm')!
    const dDecodeExit = steps.find(s => s.id === 'd-l1-sp-exit')!

    assert.ok(l0Norm && l0Mlp && l1InNorm && l1Exit && dReplayExit && dDecodeNorm && dDecodeExit)
    // Pure SP operators have inPlaceOp formulas and ZERO cross-rank flights
    for (const s of [l0Norm, l0Mlp, l1InNorm, dDecodeNorm]) {
      assert.ok(s.inPlaceOp && s.inPlaceOp.formula.includes('='))
      assert.equal(s.commOp, undefined)
      assert.equal(buildStepFlights(s, stages, base.input, visible, 'push').length, 0)
    }
    assert.equal(l0Norm.inPlaceOp!.formula, "Y' = RMSNorm(Y + Res)")
    assert.equal(l0Mlp.inPlaceOp!.formula, "Y'' = MoE(Y')")
    assert.equal(l1InNorm.inPlaceOp!.formula, "X' = RMSNorm(Y'' + Res)")

    // On P0 (tp_rank 0, owns tokens 0..3) vs P1 (tp_rank 1, owns tokens 12..15):
    const p0 = rankLayout(stages[0], 0)
    const p1 = rankLayout(stages[0], 1)
    assert.equal(resolveCellPhase(l0Norm, stages[0], p0, base.input, 'y', 0, true, true).phase, 'in-place')
    assert.equal(resolveCellPhase(l0Norm, stages[0], p0, base.input, 'y', 12, false, true).phase, 'empty')
    assert.equal(resolveCellPhase(l0Norm, stages[0], p1, base.input, 'y', 12, true, true).phase, 'in-place')
    assert.equal(resolveCellPhase(l0Norm, stages[0], p1, base.input, 'y', 0, false, true).phase, 'empty')

    // Last-layer exit performs TP AllGather on track y across tp_group
    const exitFlights = buildStepFlights(l1Exit, stages, base.input, visible, 'push')
    assert.ok(exitFlights.length > 0)
    for (const f of exitFlights) {
      assert.equal(f.fromTrack, 'y')
      assert.equal(f.toTrack, 'y')
    }
    // D Replay unlocks nextTokenReady on final SP exit step rather than before SP operators
    const dReplayY = steps.find(s => s.id === 'd-replay-y-l1')!
    assert.equal(dReplayY.nextTokenReady, false)
    assert.equal(dReplayExit.nextTokenReady, true)
    assert.equal(dReplayExit.justSampledNext, true)

    // Decode SP only activates D0 (tp_rank 0), D1 (tp_rank 1) stays empty during SP Post-Attn Norm
    const d0 = rankLayout(stages[1], 0)
    const d1 = rankLayout(stages[1], 1)
    assert.equal(resolveCellPhase(dDecodeNorm, stages[1], d0, base.input, 'y', 16, true, true).phase, 'in-place')
    assert.equal(resolveCellPhase(dDecodeNorm, stages[1], d1, base.input, 'y', 16, false, true).phase, 'empty')
    const dExitFlights = buildStepFlights(dDecodeExit, stages, base.input, visible, 'push')
    assert.equal(dExitFlights.length, 1)
    assert.equal(dExitFlights[0].fromRank, 0)
    assert.equal(dExitFlights[0].toRank, 1)
    assert.equal(dExitFlights[0].toTrack, 'y')
  })

  it('req.start_token & req.end_token drive pre-cached prefix, active flights, chunk completion, and HiSparse clipping', () => {
    // 1. Prefix cache hit [0, 4) with active transfer [4, 15) on full MLA preset
    const base = preset('full')
    const stHit = update(base, { type: 'configure', changes: { reqStartToken: 4, reqEndToken: 15, kvPool: true } })
    assert.equal(validate(stHit.config), '')
    const hitStages = buildStages(stHit.config)
    const [pStage, dStage] = hitStages
    const hitSteps = buildForwardSteps(hitStages, stHit.input, true, false, false)
    const visible = indices([0, 16])

    const initStep = hitSteps[0]
    const pKvCacheStep = hitSteps.find(s => s.id === 'p-kv-cache')!
    const pDcpGatherStep = hitSteps.find(s => s.id === 'p-dcp-gather')!
    const poolPutStep = hitSteps.find(s => s.id === 'p-pool-put')!
    const poolLoadStep = hitSteps.find(s => s.id === 'd-pool-load')!

    // At init: [0, 4) is already resident on P/D/Pool, while pos 4 is empty
    const p0 = rankLayout(pStage, 0)
    const d0 = rankLayout(dStage, 0)
    assert.equal(resolveCellPhase(initStep, pStage, p0, stHit.input, 'cache', 0, true, true).phase, 'resident')
    assert.equal(resolveCellPhase(initStep, dStage, d0, stHit.input, 'cache', 0, true, true).phase, 'resident')
    assert.equal(resolveCellPhase(initStep, dStage, d0, stHit.input, 'cache', 4, true, true).phase, 'empty')
    assert.equal(resolvePoolCellPhase(initStep, pStage.plan, 0), 'resident')
    assert.equal(resolvePoolCellPhase(initStep, pStage.plan, 4), 'empty')

    // During p-kv-cache: pre-cached pos 0 stays resident (not re-written); pos 8 (owned by P0) is active
    assert.equal(resolveCellPhase(pKvCacheStep, pStage, p0, stHit.input, 'cache', 0, true, true).phase, 'resident')
    assert.equal(resolveCellPhase(pKvCacheStep, pStage, p0, stHit.input, 'cache', 8, true, true).phase, 'active')

    // DCP AllGather still gathers full [0, 16) history including pre-cached [0, 4)
    const dcpFlights = buildStepFlights(pDcpGatherStep, hitStages, stHit.input, visible, 'push')
    assert.equal(new Set(dcpFlights.map(f => f.pos)).size, 16)

    // Pool Put only transfers [4, 16); Pool Load only transfers [4, 15) (zero flights on [0, 4))
    const putPositions = [...new Set(buildStepFlights(poolPutStep, hitStages, stHit.input, visible, 'push').map(f => f.pos))].sort((a, b) => a - b)
    const loadPositions = [...new Set(buildStepFlights(poolLoadStep, hitStages, stHit.input, visible, 'push').map(f => f.pos))].sort((a, b) => a - b)
    assert.deepEqual(putPositions, [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    assert.deepEqual(loadPositions, [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    assert.equal(resolveCellPhase(poolLoadStep, dStage, d0, stHit.input, 'cache', 0, true, true).phase, 'resident')
    assert.equal(resolveCellPhase(poolLoadStep, dStage, d0, stHit.input, 'cache', 4, true, true).phase, 'receiving')

    // 2. Chunked prefill / tail truncation [4, 12) out of 16 tokens: stops cleanly at chunk-done
    const stChunk = update(base, { type: 'configure', changes: { reqStartToken: 4, reqEndToken: 12 } })
    assert.equal(validate(stChunk.config), '')
    const chunkStages = buildStages(stChunk.config)
    const chunkSteps = buildForwardSteps(chunkStages, stChunk.input, false, false, false)
    assert.equal(chunkSteps.at(-1)!.id, 'chunk-done')
    assert.equal(chunkSteps.some(s => s.phase === 'replay' || s.phase === 'decode'), false)
    const handoffStep = chunkSteps.find(s => s.id === 'pd-handoff')!
    const handoffPositions = [...new Set(buildStepFlights(handoffStep, chunkStages, stChunk.input, visible, 'push').map(f => f.pos))].sort((a, b) => a - b)
    assert.deepEqual(handoffPositions, [4, 5, 6, 7, 8, 9, 10, 11])
    // Tail positions 12..15 and next pos 16 remain empty on D in both playback and overview mode
    const chunkD0 = rankLayout(chunkStages[1], 0)
    assert.equal(resolveCellPhase(chunkSteps.at(-1), chunkStages[1], chunkD0, stChunk.input, 'cache', 12, true, true).phase, 'empty')
    assert.equal(resolveCellPhase(undefined, chunkStages[1], chunkD0, stChunk.input, 'cache', 12, true, true).phase, 'empty')
    assert.equal(resolveCellPhase(undefined, chunkStages[1], chunkD0, stChunk.input, 'cache', 16, true, true).phase, 'empty')

    // 3. HiSparse with [2, 14) on interleave=4 triggers BOTH head clip [2,4) AND tail clip [0,2) + Host pre-cached [0, 2)
    const hsState = update(preset('hisparse'), { type: 'configure', changes: { reqStartToken: 2, reqEndToken: 14 } })
    const hsStages = buildStages(hsState.config)
    const hsSteps = buildForwardSteps(hsStages, hsState.input, true, true, true)
    assert.equal(resolveHostCellPhase(hsSteps[0], hsStages[0].plan, 0, 0), 'resident')
    assert.equal(resolveHostCellPhase(hsSteps[0], hsStages[0].plan, 2, 0), 'empty')
    assert.equal(resolveHostCellPhase(hsSteps.at(-1), hsStages[0].plan, 14, 0), 'empty')
    const hsPlan = buildHiSparseTransferPlan(hsStages[0], hsStages[1], {
      protocol: 'push',
      mainLayout: 'token-fused',
      indexerLayout: 'packed-key-scale',
      startToken: hsStages[0].plan.startToken,
      endToken: hsStages[0].plan.endToken,
    })
    assert.equal(hsPlan.hostPages[0].clippedFirst, true)
    assert.equal(hsPlan.hostPages[0].startRow, 2)
    assert.equal(hsPlan.hostPages.at(-1)!.clippedLast, true)
    assert.equal(hsPlan.hostPages.at(-1)!.stopRow, 2)

    // 4. Full prefix cache hit (start === end === prefill under linear mode): skips Prefill cleanly
    const fullHit = update(base, {
      type: 'configure',
      changes: { recompute: 'linear', reqStartToken: 15, reqEndToken: 15 },
    })
    assert.equal(validate(fullHit.config), '')
    const fullHitStages = buildStages(fullHit.config)
    const fullHitSteps = buildForwardSteps(fullHitStages, fullHit.input, false, false, false)
    assert.equal(fullHitSteps.some(s => s.phase === 'prefill'), false)
    assert.equal(fullHitSteps.some(s => s.phase === 'replay'), true)
    assert.equal(fullHitSteps.at(-1)!.id, 'd-sample')

    // 5. Validation rejects inverted or out-of-range reqStartToken / reqEndToken
    assert.notEqual(validate({ ...base.config, reqStartToken: 10, reqEndToken: 6 }), '')
    assert.notEqual(validate({ ...base.config, reqStartToken: -1, reqEndToken: 10 }), '')
    assert.notEqual(validate({ ...base.config, reqStartToken: 0, reqEndToken: 17 }), '')
  })
})
