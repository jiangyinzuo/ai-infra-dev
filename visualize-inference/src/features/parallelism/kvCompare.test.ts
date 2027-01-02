import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { rankLayout, stages } from '../../core/layout.ts'
import { preset } from '../../state.ts'
import { buildTpHeadFormulaExamples, compareRankKvCache } from './kvCompare.ts'

describe('compareRankKvCache: explains identical vs distinct KVCache across topologies', () => {
  it('MLA DCP = PCP (TP=2, PCP=2, DCP=2): same PCP -> same KV, different PCP -> diff-shard', () => {
    const base = preset('pcp').config
    const [stage] = stages({ ...base, split: false, model: 'mla', tp: 2, pcp: 2, dcp: 2 })
    const r0 = rankLayout(stage, 0) // p=0, t=0, dcp=0
    const r1 = rankLayout(stage, 1) // p=0, t=1, dcp=0
    const r2 = rankLayout(stage, 2) // p=1, t=0, dcp=1
    const r3 = rankLayout(stage, 3) // p=1, t=1, dcp=1

    assert.equal(compareRankKvCache(stage, r0, r0).kind, 'ref')

    const c1 = compareRankKvCache(stage, r1, r0)
    assert.equal(c1.kind, 'same')
    assert.equal(c1.badge, 'KVCache 相同')
    assert.equal(c1.dcpShardTag, 'dcp_rank=0, 相同')
    assert.equal(c1.kvHeadTag, 'KVHead=共享(MLA), 相同')
    assert.equal(c1.pcpTone, 'match')
    assert.equal(c1.dcpTone, 'match')
    assert.equal(c1.kvHeadTone, 'match')

    for (const r of [r2, r3]) {
      const c = compareRankKvCache(stage, r, r0)
      assert.equal(c.kind, 'diff-shard')
      assert.equal(c.badge, 'KVCache 不同')
      assert.equal(c.dcpShardTag, 'dcp_rank=1, 不同')
      assert.equal(c.kvHeadTag, 'KVHead=共享(MLA), 相同')
      assert.equal(c.pcpTone, 'diff-shard')
      assert.equal(c.dcpTone, 'diff-shard')
      assert.equal(c.kvHeadTone, 'match')
    }
  })

  it('MLA DCP = PCP * TP (TP=2, PCP=2, DCP=4): every other rank differs in shard', () => {
    const base = preset('pcp').config
    const [stage] = stages({ ...base, split: false, model: 'mla', tp: 2, pcp: 2, dcp: 4 })
    const r0 = rankLayout(stage, 0)
    const r1 = rankLayout(stage, 1) // p=0, t=1, dcp=1
    const r2 = rankLayout(stage, 2) // p=1, t=0, dcp=2

    const c1 = compareRankKvCache(stage, r1, r0)
    assert.equal(c1.kind, 'diff-shard')
    assert.equal(c1.pcpTone, 'match')
    assert.equal(c1.tpTone, 'diff-shard')
    assert.equal(c1.dcpTone, 'diff-shard')

    const c2 = compareRankKvCache(stage, r2, r0)
    assert.equal(c2.kind, 'diff-shard')
    assert.equal(c2.pcpTone, 'diff-shard')
    assert.equal(c2.tpTone, 'match')
    assert.equal(c2.dcpTone, 'diff-shard')
  })

  it('GQA DCP = PCP (kvHeads=2, TP=4, PCP=2, DCP=2): distinguishes same, diff-head, diff-shard, and diff-both', () => {
    const base = preset('gqa').config
    const [stage] = stages({ ...base, split: false, model: 'gqa', qHeads: 8, kvHeads: 2, tp: 4, pcp: 2, dcp: 2 })
    const r0 = rankLayout(stage, 0) // p=0, t=0 (head 0), dcp=0
    const r1 = rankLayout(stage, 1) // p=0, t=1 (head 0), dcp=0 -> same
    const r2 = rankLayout(stage, 2) // p=0, t=2 (head 1), dcp=0 -> diff-head
    const r4 = rankLayout(stage, 4) // p=1, t=0 (head 0), dcp=1 -> diff-shard
    const r6 = rankLayout(stage, 6) // p=1, t=2 (head 1), dcp=1 -> diff-both

    assert.equal(compareRankKvCache(stage, r1, r0).kind, 'same')
    const c2 = compareRankKvCache(stage, r2, r0)
    assert.equal(c2.kind, 'diff-head')
    assert.equal(c2.headGroupExpr, 'head_or_tp_rank = tp_rank // put_step = 1')
    assert.equal(c2.replicaExpr, 'tp_rank % put_step = 0')
    assert.equal(c2.tpTone, 'diff-head')
    assert.equal(c2.kvHeadTone, 'diff-head')
    assert.equal(c2.dcpTone, 'match')

    const ex = buildTpHeadFormulaExamples(stage)
    assert.equal(ex.numGroups, 2)
    assert.equal(ex.putStep, 2)
    assert.match(ex.headGroupExample, /tp=0,1 → 0/)
    assert.match(ex.headGroupExample, /tp=2,3 → 1/)
    assert.match(ex.replicaExample, /组0\(tp=0,1\)→0,1/)

    assert.equal(compareRankKvCache(stage, r4, r0).kind, 'diff-shard')
    const c6 = compareRankKvCache(stage, r6, r0)
    assert.equal(c6.kind, 'diff-both')
    assert.equal(c6.dcpTone, 'diff-shard')
    assert.equal(c6.kvHeadTone, 'diff-head')
  })

  it('Standalone DCP (MLA TP=4, PCP=1, DCP=2): tp=0 and tp=2 match, tp=1 and tp=3 differ in shard', () => {
    const base = preset('pcp').config
    const [stage] = stages({ ...base, split: false, model: 'mla', tp: 4, pcp: 1, dcp: 2 })
    const r0 = rankLayout(stage, 0)
    assert.equal(compareRankKvCache(stage, rankLayout(stage, 1), r0).kind, 'diff-shard')
    assert.equal(compareRankKvCache(stage, rankLayout(stage, 2), r0).kind, 'same')
    assert.equal(compareRankKvCache(stage, rankLayout(stage, 3), r0).kind, 'diff-shard')
  })
})
