import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../../state.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot, type KvManagerMode } from './kvManagerModel.ts'
import { resolvePdSideModes } from './kvModelRegistry.ts'
import { DEFAULT_PARALLEL_CONFIG } from './kvParallelism.ts'
import { DEFAULT_PD_CONFIG } from './kvPdBridge.ts'
import { PD_PULL_STEPS, PD_PUSH_STEPS, buildPdWalkthroughFrame, type PdWalkthroughFrame } from './kvPdWalkthrough.ts'

function assertPullStepInvariants(frame: PdWalkthroughFrame, dHiSparse: boolean) {
  const s = frame.step
  const hasReqP = frame.pSnap.requests.some(r => r.id === 'req-p')
  const hasReqD = frame.dSnap.requests.some(r => r.id === 'req-d')

  const expectedStage =
    s === 0 ? 'idle' : s <= 2 ? 'sent' : s <= 6 ? 'ttft' : s === 7 ? 'streaming' : 'done'
  assert.equal(frame.clientIngress.stage, expectedStage)
  assert.equal(hasReqP, s >= 2 && s <= 6)
  assert.equal(hasReqD, s >= 4)

  if (s === 1) {
    assert.equal(Object.keys(frame.pBlockBadges).length, 0)
    assert.equal(Object.keys(frame.dBlockBadges).length, 0)
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-client-req-c' && a.toAnchor === 'pd-coord'))
  }
  if (s === 2) {
    assert.equal(frame.pRequestStatuses['req-p']?.tone, 'active')
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'p-req-box-req-p'))
  }
  if (s === 3) {
    assert.equal(frame.pRequestStatuses['req-p']?.tone, 'lease')
    assert.equal(Object.values(frame.pBlockBadges).filter(b => b.tone === 'pending').length, 3)
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'p-req-box-req-p' && a.toAnchor === 'pd-coord'))
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'pd-client-req-c'))
  }
  if (s === 4) {
    // Both req_P (leased) and req_D (waiting) overlap in Pull mode.
    assert.equal(frame.pRequestStatuses['req-p']?.tone, 'lease')
    assert.equal(frame.dRequestStatuses['req-d']?.tone, 'waiting')
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'd-req-box-req-d'))
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'd-bt-req-d-0' && a.toAnchor.startsWith('slab-')))
  }
  if (s === 5) {
    assert.ok(frame.connectorArrows.some(a => a.toAnchor.startsWith('slab-')))
    assert.ok(frame.connectorArrows.every(a => a.fromAnchor !== 'pd-coord' && a.toAnchor !== 'pd-coord'))
    if (dHiSparse) assert.ok(frame.connectorArrows.some(a => a.toAnchor.startsWith('d-host-')))
  }
  if (s === 6) {
    assert.equal(frame.pRequestStatuses['req-p']?.tone, 'destroyed')
    assert.equal(frame.pIsReleasedStep, true)
    assert.ok(frame.connectorArrows.some(a => a.dashed && a.toAnchor.startsWith('p-slab-')))
    assert.ok(Object.values(frame.pBlockBadges).some(b => b.tone === 'freed_mru'))
  }
  if (s === 7) {
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'd-req-box-req-d' && a.toAnchor === 'pd-coord'))
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'pd-client-req-c'))
    if (dHiSparse) {
      assert.ok(frame.apiBadge.includes('hisparse_gather_compact'))
      assert.ok(frame.connectorArrows.some(a => a.fromAnchor.startsWith('d-host-')))
    }
  }
  if (s === PD_PULL_STEPS.length - 1) {
    const reqD = frame.dSnap.requests.find(r => r.id === 'req-d')!
    const primaryId = frame.dSnap.deviceColumns.find(c => !c.isTailGroup)!.id
    assert.equal(frame.dRequestStatuses['req-d']?.tone, 'destroyed')
    assert.equal(frame.dIsReleasedStep, true)
    assert.ok(reqD.tables[primaryId].every(e => e.physicalBlockId === -1))
    assert.ok(Object.values(frame.dBlockBadges).some(b => b.tone === 'freed_lifo'))
    assert.ok(Object.values(frame.dBlockBadges).some(b => b.tone === 'freed_mru'))
  }
}

describe('kvPdWalkthrough Pull & Push disaggregated request steps', () => {
  it('executes full Pull lifecycle across all 4 base models and HiSparse combinations', () => {
    const cases: readonly { base: KvManagerMode; dHiSparse: boolean }[] = [
      { base: 'paged', dHiSparse: false },
      { base: 'glm53', dHiSparse: false },
      { base: 'glm53', dHiSparse: true },
      { base: 'glm53_flash', dHiSparse: false },
      { base: 'glm53_flash', dHiSparse: true },
      { base: 'kimi_k31', dHiSparse: false },
      { base: 'kimi_k31', dHiSparse: true },
    ]

    for (const tc of cases) {
      const sideModes = resolvePdSideModes(tc.base, tc.dHiSparse)
      const state = update(preset(defaultExample), { type: 'configure', changes: KV_MODE_DEFAULTS[sideModes.dMode] })
      const pSnap = buildKvManagerSnapshot(sideModes.pMode, state.config)
      const dSnap = buildKvManagerSnapshot(sideModes.dMode, state.config)
      const pdConfig = { ...DEFAULT_PD_CONFIG, enabled: true, transferMode: 'pull' as const, dHiSparse: tc.dHiSparse }

      for (let s = 0; s < PD_PULL_STEPS.length; s++) {
        const frame = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: s })
        assert.equal(frame.step, s)
        assert.equal(frame.totalSteps, PD_PULL_STEPS.length)
        assertPullStepInvariants(frame, tc.dHiSparse)
      }
    }
  })

  it('executes Push lifecycle (D creates req_D before P creates req_P -> WRITE + KVTransform -> immediate P free)', () => {
    const sideModes = resolvePdSideModes('glm53', false)
    const state = update(preset(defaultExample), { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const pSnap = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32')
    const dSnap = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'c8', 'fp8_fp32')
    const pdConfig = { ...DEFAULT_PD_CONFIG, enabled: true, transferMode: 'push' as const, dHiSparse: false }

    const s1 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 1 })
    assert.equal(s1.pSnap.requests.some(r => r.id === 'req-p'), false)
    assert.equal(s1.dSnap.requests.some(r => r.id === 'req-d'), false)
    assert.ok(s1.connectorArrows.some(a => a.fromAnchor === 'pd-client-req-c' && a.toAnchor === 'pd-coord'))

    const s2 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 2 })
    assert.equal(s2.pSnap.requests.some(r => r.id === 'req-p'), false)
    assert.equal(s2.dSnap.requests.some(r => r.id === 'req-d'), true)
    assert.equal(s2.dRequestStatuses['req-d']?.tone, 'waiting')
    assert.ok(Object.values(s2.dBlockBadges).some(b => b.tone === 'pending'))

    const s3 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 3 })
    assert.ok(s3.apiBadge.includes('metaserver_client.submit'))
    assert.equal(s3.pSnap.requests.some(r => r.id === 'req-p'), true)
    assert.equal(s3.dSnap.requests.some(r => r.id === 'req-d'), true)
    assert.equal(Object.keys(s3.pBlockBadges).length, 3)
    assert.ok(s3.connectorArrows.some(a => a.fromAnchor === 'd-req-box-req-d' && a.toAnchor === 'pd-coord'))
    assert.ok(s3.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'p-req-box-req-p'))

    const s4 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 4 })
    assert.ok(s4.apiBadge.includes('TransformExecutor(BF16ToC8)'))
    assert.ok(s4.connectorArrows.some(a => a.label.includes('BF16ToC8')))

    const s5 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 5 })
    assert.ok(s5.apiBadge.includes('wait_for_save'))
    assert.equal(s5.pRequestStatuses['req-p']?.tone, 'destroyed')
    assert.equal(s5.pIsReleasedStep, true)
    assert.equal(s5.clientIngress.stage, 'ttft')
    assert.ok(s5.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'pd-client-req-c'))
    assert.ok(Object.values(s5.pBlockBadges).some(b => b.tone === 'freed_mru'))

    const s6 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 6 })
    assert.equal(s6.pSnap.requests.some(r => r.id === 'req-p'), false)
    assert.equal(s6.dSnap.requests.some(r => r.id === 'req-d'), true)
    assert.equal(s6.clientIngress.stage, 'streaming')
    assert.ok(s6.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor === 'pd-client-req-c'))
    assert.equal(s6.totalSteps, PD_PUSH_STEPS.length)
  })

  it('slices req_P and req_D with distinct logical_block_size when P uses DCP=4 and D uses DCP=1', () => {
    const sideModes = resolvePdSideModes('glm53', true)
    const state = update(preset(defaultExample), { type: 'configure', changes: KV_MODE_DEFAULTS[sideModes.dMode] })
    const pParallel = { ...DEFAULT_PARALLEL_CONFIG, tpSize: 4 as const, dcpSize: 4 as const }
    const dParallel = { ...DEFAULT_PARALLEL_CONFIG, tpSize: 1 as const, dcpSize: 1 as const }
    const pSnap = buildKvManagerSnapshot(sideModes.pMode, state.config, 'fp8_950dt', 'packed', null, null, pParallel)
    const dSnap = buildKvManagerSnapshot(sideModes.dMode, state.config, 'fp8_950dt', 'packed', null, null, dParallel)
    const pdConfig = {
      ...DEFAULT_PD_CONFIG,
      enabled: true,
      transferMode: 'pull' as const,
      dHiSparse: true,
      pParallel,
      dParallel,
    }

    const s5 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 5 })
    const reqP = s5.pSnap.requests.find(r => r.id === 'req-p')!
    const reqD = s5.dSnap.requests.find(r => r.id === 'req-d')!
    assert.equal(reqP.tokens, reqD.tokens)
    assert.equal(reqP.totalLogicalBlocks, 1)
    assert.equal(reqD.totalLogicalBlocks, 3)
    assert.equal(Object.keys(s5.pBlockBadges).length, 1)
    assert.ok(s5.connectorArrows.some(a => a.toAnchor.startsWith('d-host-')))

    const s6 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 6 })
    assert.equal(Object.values(s6.pBlockBadges).filter(b => b.tone === 'freed_lifo').length, 1)
  })
})
