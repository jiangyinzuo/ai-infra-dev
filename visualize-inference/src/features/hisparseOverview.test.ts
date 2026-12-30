import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  SIM_PRESETS,
  buildArchNodes,
  buildCoreFlows,
  buildModeHeader,
  buildOperatorCards,
  defaultHiSparseConfig,
  simulateResidencyStep,
} from './hisparseOverview.ts'

describe('HiSparse concise learning model (colocated vs disaggregated)', () => {
  it('distinguishes colocated single-node vs disaggregated P/D connector order', () => {
    const col = buildModeHeader({ ...defaultHiSparseConfig, mode: 'colocated' })
    assert.equal(col.connectorChain.length, 1)
    assert.equal(col.connectorChain[0].hasHiSparse, true)

    const dis = buildModeHeader({ mode: 'disaggregated', pdTransport: 'push' })
    assert.equal(dis.connectorChain.length, 2)
    assert.equal(dis.connectorChain[0].hasHiSparse, false)
    assert.equal(dis.connectorChain[1].hasHiSparse, true)
    assert.ok(dis.connectorChain[1].items[0].name.includes('HiSparseConnector'))
    assert.ok(dis.connectorChain[1].items[1].name.includes('MooncakeConnectorV2'))
  })

  it('produces valid architecture nodes and flow highlights across all deployment modes', () => {
    const variants = [
      { mode: 'colocated' as const, pdTransport: 'push' as const },
      { mode: 'disaggregated' as const, pdTransport: 'push' as const },
      { mode: 'disaggregated' as const, pdTransport: 'pull' as const },
    ]
    for (const cfg of variants) {
      const nodes = buildArchNodes(cfg)
      const ids = new Set(nodes.map(n => n.id))
      const flows = buildCoreFlows(cfg)
      assert.equal(flows.length, 2)
      for (const flow of flows) {
        assert.ok(flow.steps.length >= 3)
        for (const step of flow.steps) {
          for (const target of step.highlightIds) {
            assert.ok(ids.has(target), `flow step ${step.id} references unknown node ${target}`)
          }
        }
      }
    }
  })

  it('toggles prefill staging and P/D transfer core operators by deployment mode', () => {
    const colOps = buildOperatorCards({ mode: 'colocated', pdTransport: 'push' })
    const pdPushOps = buildOperatorCards({ mode: 'disaggregated', pdTransport: 'push' })
    const pdPullOps = buildOperatorCards({ mode: 'disaggregated', pdTransport: 'pull' })

    const get = (ops: typeof colOps, id: string) => ops.find(o => o.id === id)!
    assert.equal(get(colOps, 'prefill_staging_kernels').active, true)
    assert.equal(get(colOps, 'pd_memfabric_transfer').active, false)

    assert.equal(get(pdPushOps, 'prefill_staging_kernels').active, false)
    assert.equal(get(pdPushOps, 'pd_memfabric_transfer').active, true)
    assert.ok(get(pdPushOps, 'pd_memfabric_transfer').name.includes('Push'))

    assert.equal(get(pdPullOps, 'pd_memfabric_transfer').active, true)
    assert.ok(get(pdPullOps, 'pd_memfabric_transfer').name.includes('Pull'))
  })

  it('simulates mixed hits and LRU eviction deterministically', () => {
    const preset = SIM_PRESETS.find(p => p.id === 'mixed_miss')!
    const res = simulateResidencyStep(preset.input)
    assert.equal(res.hitStats.residentHits, 2)
    assert.equal(res.hitStats.hotHits, 2)
    assert.equal(res.hitStats.hostMisses, 2)
    assert.equal(res.compactSwapList.length, 2)
    // Oldest unprotected slots in [2, 5, 7, 9] with 2 and 7 protected are slot 3 (tok 9) and slot 1 (tok 5)
    assert.deepEqual(res.compactSwapList.map(s => s.hotSlot), [3, 1])
    assert.deepEqual(res.finalHotSlots, [2, 10, 7, 4])
  })

  it('protects request-union Hot slots across multiple speculative queries', () => {
    const spec = SIM_PRESETS.find(p => p.id === 'spec_union')!
    const res = simulateResidencyStep(spec.input)
    assert.deepEqual(res.protectedHotSlots, [0, 1, 2])
    assert.equal(res.finalHotSlots[1], 5)
    assert.equal(res.finalHotSlots[3], 3)
    assert.equal(res.overflowCount, 1)
  })
})
