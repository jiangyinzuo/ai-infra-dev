import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../../state.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot, type KvManagerMode } from './kvManagerModel.ts'
import { resolvePdSideModes } from './kvModelRegistry.ts'
import { DEFAULT_PD_CONFIG } from './kvPdBridge.ts'
import { PD_PULL_STEPS, PD_PUSH_STEPS, buildPdWalkthroughFrame, type PdWalkthroughFrame } from './kvPdWalkthrough.ts'

function assertPullStepInvariants(frame: PdWalkthroughFrame, dHiSparse: boolean) {
  const s = frame.step
  assert.equal(frame.dSnap.requests.some(r => r.id === 'req-c'), s > 0)
  if (s === 1) {
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor.startsWith('p-slab-')))
  }
  if (s === 2) {
    assert.equal(Object.values(frame.pBlockBadges).filter(b => b.tone === 'pending').length, 3)
    assert.ok(frame.connectorArrows.some(a => a.toAnchor === 'pd-coord'))
  }
  if (s === 4) {
    assert.ok(frame.connectorArrows.some(a => a.toAnchor.startsWith('slab-')))
    assert.ok(frame.connectorArrows.every(a => a.fromAnchor !== 'pd-coord' && a.toAnchor !== 'pd-coord'))
    if (dHiSparse) assert.ok(frame.connectorArrows.some(a => a.toAnchor.startsWith('d-host-')))
  }
  if (s === 5) {
    assert.ok(frame.connectorArrows.some(a => a.dashed && a.toAnchor.startsWith('p-slab-')))
    assert.ok(Object.values(frame.pBlockBadges).some(b => b.tone === 'freed_mru'))
  }
  if (s === 6 && dHiSparse) {
    assert.ok(frame.apiBadge.includes('hisparse_gather_compact'))
    assert.ok(frame.connectorArrows.some(a => a.fromAnchor.startsWith('d-host-')))
  }
  if (s === PD_PULL_STEPS.length - 1) {
    const reqC = frame.dSnap.requests.find(r => r.id === 'req-c')!
    const primaryId = frame.dSnap.deviceColumns.find(c => !c.isTailGroup)!.id
    assert.ok(reqC.tables[primaryId].every(e => e.physicalBlockId === -1))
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

  it('executes Push lifecycle (D pre-alloc -> Metaserver dispatch -> P layerwise WRITE + KVTransform -> immediate P free)', () => {
    const sideModes = resolvePdSideModes('glm53', false)
    const state = update(preset(defaultExample), { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const pSnap = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32')
    const dSnap = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'c8', 'fp8_fp32')
    const pdConfig = { ...DEFAULT_PD_CONFIG, enabled: true, transferMode: 'push' as const, dHiSparse: false }

    const s1 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 1 })
    assert.equal(Object.keys(s1.pBlockBadges).length, 0)
    assert.ok(Object.values(s1.dBlockBadges).some(b => b.tone === 'pending'))

    const s2 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 2 })
    assert.ok(s2.apiBadge.includes('metaserver_client.submit'))
    assert.equal(Object.keys(s2.pBlockBadges).length, 3)
    assert.ok(s2.connectorArrows.some(a => a.toAnchor === 'pd-coord'))
    assert.ok(s2.connectorArrows.some(a => a.fromAnchor === 'pd-coord' && a.toAnchor.startsWith('p-slab-')))

    const s3 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 3 })
    assert.ok(s3.apiBadge.includes('TransformExecutor(BF16ToC8)'))
    assert.ok(s3.connectorArrows.some(a => a.label.includes('BF16ToC8')))

    const s4 = buildPdWalkthroughFrame({ pSnap, dSnap, sideModes, pdConfig, step: 4 })
    assert.ok(s4.apiBadge.includes('wait_for_save'))
    assert.ok(Object.values(s4.pBlockBadges).some(b => b.tone === 'freed_mru'))
    assert.equal(s4.totalSteps, PD_PUSH_STEPS.length)
  })
})
