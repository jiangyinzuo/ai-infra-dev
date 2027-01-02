import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { stages as buildStages, validate } from '../../core/layout.ts'
import { examples, preset, update } from '../../state.ts'
import {
  buildLayerPoolKeySegments,
  buildLayerwiseLeaderMatrix,
  buildStackedLeaderMatrix,
  findNearestPutStepConfig,
  formatKeySegments,
  memcacheKeyMode,
  poolBlockEntries,
  poolCellTooltip,
  poolKeyHeadGroups,
  poolKeysAtPosition,
  poolPutStep,
  poolReadersAt,
  poolStoreSummary,
  poolWriterCounts,
  poolWritersAt,
  previewGroupMemcacheEntries,
  stackedLeaderDecision,
} from './kvPool.ts'

describe('MemCache backend KV Pool key generation & layout', () => {
  it('use_layerwise=False emits exact PoolKey strings for every block/shard/head', () => {
    const base = preset('full') // MLA, tp=2, pcp=2, dcp=4, interleave=2, tokens=16
    const [writer, reader] = buildStages({ ...base.config, kvPool: true, layerwise: false })
    assert.equal(memcacheKeyMode(writer, false), 'bulk-pool-key')

    const entries = poolBlockEntries(writer, reader, false)
    // 16 tokens / (4*2) = 2 logical blocks, 4 dcp_ranks each, 1 KV head group -> 8 entries
    assert.equal(entries.length, 8)
    assert.equal(new Set(entries.map(e => e.key)).size, 8)

    assert.equal(
      entries[0].key,
      'DeepSeek-V3@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@hash(0..7)',
    )
    assert.deepEqual(entries[0].positions, [0, 1])
    assert.equal(
      entries[7].key,
      'DeepSeek-V3@dcp:3@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@hash(0..15)',
    )
    assert.deepEqual(entries[7].positions, [14, 15])
  })

  it('use_layerwise=True standalone PCP=1 DCP>1 shares one GVA/Key across dcp_ranks', () => {
    const base = preset('full')
    const [writer, reader] = buildStages({
      ...base.config,
      tp: 4,
      pcp: 1,
      dcp: 2,
      interleave: 2,
      kvPool: true,
      layerwise: true,
    })
    assert.equal(memcacheKeyMode(writer, true), 'gva-shared-dcp')

    const entries = poolBlockEntries(writer, reader, true, { activeLayer: 0 })
    // 4 blocks * 2 dcp_ranks = 8 shard writes, sharing 4 GVA keys (no @layer_id)
    assert.equal(entries.length, 8)
    assert.equal(new Set(entries.map(e => e.key)).size, 4)

    const [b0d0, b0d1] = entries
    assert.equal(b0d0.key, 'DeepSeek-V3@group:0@pp_rank:0@hash(0..3)@head_or_tp_rank:0@dcp:shared(0..1)')
    assert.equal(b0d1.key, 'DeepSeek-V3@group:0@pp_rank:0@hash(0..3)@head_or_tp_rank:0@dcp:shared(0..1)')
    assert.equal(b0d0.sharedAcrossDcp, true)
    assert.equal(b0d1.sharedAcrossDcp, true)
    assert.match(b0d0.offsetBadge, /共享 Key\/GVA · 分片 0 偏移 \(L0\)/)
    assert.match(b0d1.offsetBadge, /共享 Key\/GVA · 分片 1 偏移 \(L0\)/)
    assert.equal(b0d0.writer.id, 0)
    assert.equal(b0d1.writer.id, 1)
    assert.ok(!b0d0.key.includes('@layer_id'))
  })

  it('use_layerwise=True stacked PCP>1 DCP>1 isolates every shard under memcache-cp-v3 at offset 0', () => {
    // 1) DCP = PCP (tp=2, pcp=2, dcp=2) -> elects balanced TP leader per shard: P0 (tp=0,dcp=0) & P3 (tp=1,dcp=1)
    const pcpBase = preset('pcp')
    const [pcpWriter, pcpReader] = buildStages({ ...pcpBase.config, kvPool: true, layerwise: true })
    assert.equal(memcacheKeyMode(pcpWriter, true), 'gva-stacked-cp-v3')
    assert.deepEqual(poolWriterCounts(pcpWriter, true), [8, 0, 0, 8])

    const pcpEntries = poolBlockEntries(pcpWriter, pcpReader, true, { activeLayer: 1 })
    assert.equal(pcpEntries.length, 8)
    assert.equal(new Set(pcpEntries.map(e => e.key)).size, 8)
    assert.equal(
      pcpEntries[0].key,
      'DeepSeek-V3@group:0@pp_rank:0@hash(0..3)@head_or_tp_rank:0@layout:memcache-cp-v3:<digest>@dcp_size:2@dcp_rank:0',
    )
    assert.equal(pcpEntries[0].sharedAcrossDcp, false)
    assert.match(pcpEntries[0].offsetBadge, /独立 GVA · 0 \+ L1/)

    // 2) DCP = PCP * TP (tp=2, pcp=2, dcp=4) -> all 4 ranks own distinct shards
    const fullBase = preset('full')
    const [fullWriter, fullReader] = buildStages({ ...fullBase.config, kvPool: true, layerwise: true })
    assert.equal(memcacheKeyMode(fullWriter, true), 'gva-stacked-cp-v3')
    assert.deepEqual(poolWriterCounts(fullWriter, true), [4, 4, 4, 4])

    const fullEntries = poolBlockEntries(fullWriter, fullReader, true)
    assert.equal(fullEntries.length, 8)
    assert.equal(new Set(fullEntries.map(e => e.key)).size, 8)
    assert.equal(
      fullEntries[2].key,
      'DeepSeek-V3@group:0@pp_rank:0@hash(0..7)@head_or_tp_rank:0@layout:memcache-cp-v3:<digest>@dcp_size:4@dcp_rank:2',
    )

    // 3) Stacked leader matrix & per-rank decision match exact TP-balanced diagonal & full-write modes
    const pcpMatrix = buildStackedLeaderMatrix(pcpWriter)
    assert.ok(pcpMatrix !== null)
    assert.equal(pcpMatrix.mode, 'dcp-eq-pcp')
    assert.equal(pcpMatrix.isBalanced, true)
    assert.deepEqual(pcpMatrix.tpLeaderCounts, [1, 1])
    assert.equal(pcpMatrix.rows[0].cells[0].isLeader, true)
    assert.equal(pcpMatrix.rows[0].cells[0].laneExpr, '0%2(0) == 0%2(0)')
    assert.equal(pcpMatrix.rows[0].cells[0].cellExpr, '0%2 == 0%2')
    assert.equal(pcpMatrix.rows[0].cells[1].isLeader, false)
    assert.equal(pcpMatrix.rows[0].cells[1].laneExpr, '1%2(1) ≠ 0%2(0)')
    assert.equal(pcpMatrix.rows[0].cells[1].cellExpr, '1%2 ≠ 0%2')
    assert.equal(pcpMatrix.rows[1].cells[1].isLeader, true)

    const fullMatrix = buildStackedLeaderMatrix(fullWriter)
    assert.ok(fullMatrix !== null)
    assert.equal(fullMatrix.mode, 'dcp-eq-pcp-tp')
    assert.equal(fullMatrix.totalLeaders, 4)
    assert.deepEqual(fullMatrix.tpLeaderCounts, [2, 2])
    const d0 = stackedLeaderDecision(fullWriter, fullMatrix.rows[1].cells[0].rank)
    assert.ok(d0 !== null && d0.isLeader)

    // 4) Generalized buildLayerwiseLeaderMatrix covers all 4 stacked group kinds + non-stacked regimes
    const mainDcpPcp = buildLayerwiseLeaderMatrix(pcpWriter, 'main-dcp')
    const mainDcpFull = buildLayerwiseLeaderMatrix(fullWriter, 'main-dcp')
    assert.equal(mainDcpPcp.usesBlockMask, false)
    assert.equal(mainDcpPcp.savePipeline.ownerStage.state, 'active')
    assert.equal(mainDcpPcp.savePipeline.maskStage.state, 'bypass')

    const draftGroup = buildLayerwiseLeaderMatrix(pcpWriter, 'non-dcp-attn')
    const pcpBlocks = Math.ceil(pcpWriter.plan.prefill / Math.max(1, pcpWriter.interleave))
    assert.equal(draftGroup.regime, 'stacked-non-dcp-attn')
    assert.equal(draftGroup.usesBlockMask, true)
    assert.equal(draftGroup.savePipeline.ownerStage.state, 'pass')
    assert.equal(draftGroup.savePipeline.maskStage.state, 'active')
    assert.equal(draftGroup.totalLeaders, 4) // 8 blocks across 4 rotation slots -> all 4 cards hit 2 blocks each
    assert.deepEqual(draftGroup.tpLeaderCounts, [4, 4])
    assert.equal(draftGroup.footUnit, '块')
    assert.equal(draftGroup.rows[0].cells[0].cellExpr, '槽 0/4')
    assert.equal(draftGroup.rows[0].cells[1].cellExpr, '槽 1/4')
    assert.equal(draftGroup.rows[1].cells[0].cellExpr, '槽 2/4')
    assert.equal(draftGroup.rows[1].cells[1].cellExpr, '槽 3/4')
    // Each real prompt block B0..B(pcpBlocks-1) is colored (written) on exactly 1 of the 4 cards
    for (let b = 0; b < pcpBlocks; b++) {
      const writers = draftGroup.rows.flatMap(r => r.cells).filter(c => c.blockSlots?.[b]?.writes)
      assert.equal(writers.length, 1)
    }

    const alignGroup = buildLayerwiseLeaderMatrix(pcpWriter, 'non-dcp-align')
    assert.equal(alignGroup.regime, 'stacked-non-dcp-align')
    assert.equal(alignGroup.usesBlockMask, true)
    assert.equal(alignGroup.savePipeline.ownerStage.state, 'pass')
    assert.equal(alignGroup.savePipeline.maskStage.state, 'active')
    assert.equal(alignGroup.totalLeaders, 4) // each TP column rotates pcpBlocks across 2 PCP ranks
    assert.deepEqual(alignGroup.tpLeaderCounts, [pcpBlocks, pcpBlocks])
    assert.equal(alignGroup.rows[0].cells[0].cellExpr, '槽 0/2')
    assert.equal(alignGroup.rows[0].cells[1].cellExpr, '槽 0/2')
    assert.equal(alignGroup.rows[1].cells[0].cellExpr, '槽 1/2')
    assert.equal(alignGroup.rows[1].cells[1].cellExpr, '槽 1/2')
    // Within each TP column, each real block is colored (written) on exactly 1 PCP rank
    for (let t = 0; t < 2; t++) {
      for (let b = 0; b < pcpBlocks; b++) {
        const writers = alignGroup.rows.map(r => r.cells[t]).filter(c => c.blockSlots?.[b]?.writes)
        assert.equal(writers.length, 1)
      }
    }

    const mambaGroup = buildLayerwiseLeaderMatrix(pcpWriter, 'sharded-mamba')
    assert.equal(mambaGroup.regime, 'stacked-sharded-mamba')
    assert.equal(mambaGroup.usesBlockMask, false)
    assert.equal(mambaGroup.savePipeline.ownerStage.state, 'active')
    assert.equal(mambaGroup.savePipeline.maskStage.state, 'bypass')
    assert.equal(mambaGroup.totalLeaders, 4)

    // 5) Linked MemCache Key preview entries for non-main Cache Groups match block rotation & key format
    const expectedBlocks = Math.ceil(pcpWriter.plan.prefill / Math.max(1, pcpWriter.interleave))
    const draftEntries = previewGroupMemcacheEntries(pcpWriter, pcpReader, 'non-dcp-attn')
    assert.equal(draftEntries.length, expectedBlocks)
    assert.deepEqual(
      draftEntries.slice(0, 4).map(e => e.writer.id),
      [0, 1, 2, 3],
    )
    assert.ok(draftEntries.every(e => e.key.includes('@group:1@') && !e.key.includes('@dcp_rank:') && !e.sharedAcrossDcp))
    assert.equal(new Set(draftEntries.map(e => e.key)).size, expectedBlocks)

    const alignEntries = previewGroupMemcacheEntries(pcpWriter, pcpReader, 'non-dcp-align')
    assert.equal(alignEntries.length, expectedBlocks * pcpWriter.tp)
    assert.deepEqual(
      alignEntries.filter(e => e.headOrTpRank === 0).slice(0, 4).map(e => e.writer.id),
      [0, 2, 0, 2],
    )
    assert.deepEqual(
      alignEntries.filter(e => e.headOrTpRank === 1).slice(0, 4).map(e => e.writer.id),
      [1, 3, 1, 3],
    )
    assert.ok(alignEntries.every(e => e.key.includes('@group:1@') && !e.key.includes('@dcp_rank:')))

    const shardedEntries = previewGroupMemcacheEntries(pcpWriter, pcpReader, 'sharded-mamba')
    assert.equal(shardedEntries.length, expectedBlocks * pcpWriter.pcp * pcpWriter.tp)
    assert.ok(shardedEntries.every(e => e.key.includes('@pcp_size:2@pcp_rank:') && !e.key.includes('@dcp_rank:')))

    // 6) Real prompt-linked block count: on an 8-block prompt with writerCount=16 (PCP=4, TP=4),
    //    exactly 8 cards write 1/8 block each (matching the 8 rows in MemCache Key table) and 8 cards write 0/8.
    const [bigWriter] = buildStages({ ...pcpBase.config, tp: 4, pcp: 4, dcp: 4, kvPool: true, layerwise: true })
    const bigBlocks = Math.ceil(bigWriter.plan.prefill / Math.max(1, bigWriter.interleave))
    const bigDraft = buildLayerwiseLeaderMatrix(bigWriter, 'non-dcp-attn')
    const bigCells = bigDraft.rows.flatMap(r => r.cells)
    assert.equal(bigCells.length, 16)
    assert.ok(bigCells.every(c => c.blockSlots?.length === bigBlocks))
    assert.equal(bigDraft.totalLeaders, Math.min(bigBlocks, 16))
    for (let b = 0; b < bigBlocks; b++) {
      assert.equal(bigCells.filter(c => c.blockSlots?.[b]?.writes).length, 1)
    }

    const [pcpOnlyWriter] = buildStages({ ...pcpBase.config, dcp: 1, kvPool: true, layerwise: true })
    const pcpMaskMatrix = buildLayerwiseLeaderMatrix(pcpOnlyWriter)
    assert.equal(pcpMaskMatrix.regime, 'pcp-block-mask')
    assert.equal(pcpMaskMatrix.usesBlockMask, true)
    assert.equal(pcpMaskMatrix.savePipeline.ownerStage.state, 'pass')
    assert.equal(pcpMaskMatrix.savePipeline.maskStage.state, 'active')
    assert.equal(pcpMaskMatrix.rows[0].cells[0].cellExpr, '槽 0/4')
    assert.equal(pcpMaskMatrix.footUnit, '块')

    const [standaloneWriter] = buildStages({ ...pcpBase.config, tp: 4, pcp: 1, dcp: 2, kvPool: true, layerwise: true })
    const standaloneMatrix = buildLayerwiseLeaderMatrix(standaloneWriter)
    assert.equal(standaloneMatrix.regime, 'standalone-dcp')
    assert.equal(standaloneMatrix.totalLeaders, 2) // P0 (dcp0) and P1 (dcp1)

    const [plainTpWriter] = buildStages({ ...pcpBase.config, tp: 4, pcp: 1, dcp: 1, kvPool: true, layerwise: true })
    const plainMatrix = buildLayerwiseLeaderMatrix(plainTpWriter)
    assert.equal(plainMatrix.regime, 'plain-tp')
    assert.equal(plainMatrix.totalLeaders, 1) // only tp_rank=0 writes

    for (const m of [
      mainDcpPcp,
      mainDcpFull,
      draftGroup,
      alignGroup,
      mambaGroup,
      pcpMaskMatrix,
      standaloneMatrix,
      plainMatrix,
    ]) {
      assert.ok(m.keyCoord.length > 0, `${m.regime}: missing keyCoord`)
      assert.ok(m.exampleBullets.length >= 2, `${m.regime}: expected structured exampleBullets`)
      assert.ok(m.blockUnitDesc.includes('Physical Block') && m.blockUnitDesc.includes('Logical Block'), `${m.regime}: missing blockUnitDesc`)
      assert.ok(m.blockSizeLegend.effectiveBlockMeaning.length > 0 && m.blockSizeLegend.physicalBlockMeaning.length > 0, `${m.regime}: missing blockSizeLegend`)
      for (const cell of m.rows.flatMap(r => r.cells)) {
        assert.ok(cell.blockSlots && cell.blockSlots.length > 0, `${m.regime}: missing blockSlots`)
        assert.equal(cell.blockSlots[0].label, 'Physical Block 0', `${m.regime}: expected full Physical Block label`)
        assert.ok(cell.blockSlots[0].logicalLabel.startsWith('Logical Block 0'), `${m.regime}: expected Logical Block subtitle`)
      }
    }
    assert.equal(mainDcpPcp.rows[0].cells[0].blockSlots?.[0].logicalLabel, 'Logical Block 0 · shard 0')
    assert.equal(mainDcpPcp.rows[1].cells[1].blockSlots?.[0].logicalLabel, 'Logical Block 0 · shard 1')
    assert.equal(draftGroup.rows[0].cells[0].blockSlots?.[0].logicalLabel, 'Logical Block 0 · 整块')

    // 7) Decoupled block_size > cp_kv_cache_interleave_size:
    //    block_size=4, interleave=2, dcp=2, tokens=16 ->
    //    - DCP-sharded main group: effective_block_size=8, num_blocks=2, non-contiguous tokens [0,1,4,5] / [2,3,6,7]
    //    - Non-DCP group: effective_block_size=4, num_blocks=4, contiguous tokens [0,1,2,3]
    const decoupledCfg = { ...pcpBase.config, blockSize: 4, interleave: 2, kvPool: true, layerwise: true }
    assert.equal(validate(decoupledCfg), '')
    const [decoupledWriter, decoupledReader] = buildStages(decoupledCfg)
    const decoupledMain = buildLayerwiseLeaderMatrix(decoupledWriter, 'main-dcp')
    assert.equal(decoupledMain.rows[0].cells[0].blockSlots?.length, 2)
    assert.deepEqual(decoupledMain.rows[0].cells[0].blockSlots?.[0].positions, [0, 1, 4, 5])
    assert.equal(decoupledMain.rows[0].cells[0].blockSlots?.[0].writes, true)
    assert.deepEqual(decoupledMain.rows[0].cells[1].blockSlots?.[0].positions, [0, 1, 4, 5])
    assert.equal(decoupledMain.rows[0].cells[1].blockSlots?.[0].writes, false)
    assert.deepEqual(decoupledMain.rows[1].cells[1].blockSlots?.[0].positions, [2, 3, 6, 7])
    assert.equal(decoupledMain.rows[1].cells[1].blockSlots?.[0].writes, true)
    assert.deepEqual(decoupledMain.rows[1].cells[1].blockSlots?.[1].positions, [10, 11, 14, 15])

    const decoupledMainEntries = poolBlockEntries(decoupledWriter, decoupledReader, true)
    assert.equal(decoupledMainEntries.length, 4) // 2 logical blocks * 2 dcp_ranks
    assert.deepEqual(decoupledMainEntries[0].positions, [0, 1, 4, 5])
    assert.deepEqual(decoupledMainEntries[1].positions, [2, 3, 6, 7])

    const decoupledDraft = buildLayerwiseLeaderMatrix(decoupledWriter, 'non-dcp-attn')
    assert.equal(decoupledDraft.rows[0].cells[0].blockSlots?.length, 4)
    assert.deepEqual(decoupledDraft.rows[0].cells[0].blockSlots?.[0].positions, [0, 1, 2, 3])
    assert.equal(decoupledDraft.rows[0].cells[0].blockSlots?.[0].writes, true)
    assert.equal(decoupledDraft.rows[0].cells[0].blockSlots?.[1].writes, false)
    const decoupledDraftEntries = previewGroupMemcacheEntries(decoupledWriter, decoupledReader, 'non-dcp-attn')
    assert.equal(decoupledDraftEntries.length, 4)
    assert.deepEqual(decoupledDraftEntries[0].positions, [0, 1, 2, 3])

    // 8) VllmConfig.validate_block_size constraint when dcp > 1
    assert.notEqual(validate({ ...decoupledCfg, blockSize: 3, interleave: 2 }), '')
    assert.notEqual(validate({ ...decoupledCfg, blockSize: 1, interleave: 2 }), '')

    assert.equal(mainDcpPcp.keyHeadMode.code, 'KeyHeadMode.TP_STEP')
    assert.equal(mainDcpPcp.keyHeadMode.formula, 'head_or_tp_rank = tp_rank // put_step')
    assert.equal(draftGroup.keyHeadMode.code, 'KeyHeadMode.TP_STEP')
    assert.equal(alignGroup.keyHeadMode.code, 'KeyHeadMode.TP_RANK')
    assert.equal(alignGroup.keyHeadMode.formula, 'head_or_tp_rank = tp_rank')
    assert.equal(mambaGroup.keyHeadMode.code, 'KeyHeadMode.TP_RANK')
  })

  it('GQA multi-head emits one MemCache key per distinct head_or_tp_rank in both bulk and layerwise modes', () => {
    const base = preset('gqa') // tp=4, pcp=2, dcp=1, kvHeads=2 -> 2 head groups
    const [writer, reader] = buildStages({ ...base.config, kvPool: true, layerwise: true })
    assert.equal(memcacheKeyMode(writer, true), 'gva-single')
    assert.equal(poolKeyHeadGroups(writer), 2)

    const posKeysLw = poolKeysAtPosition(writer, reader, 0, true, 0)
    assert.equal(posKeysLw.length, 2)
    assert.deepEqual(
      posKeysLw.map(e => e.key),
      [
        'Model-GQA@group:0@pp_rank:0@hash(0..1)@head_or_tp_rank:0@dcp:0',
        'Model-GQA@group:0@pp_rank:0@hash(0..1)@head_or_tp_rank:1@dcp:0',
      ],
    )

    const posKeysBulk = poolKeysAtPosition(writer, reader, 0, false)
    assert.equal(posKeysBulk.length, 2)
    assert.deepEqual(
      posKeysBulk.map(e => e.key),
      [
        'Model-GQA@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@hash(0..1)',
        'Model-GQA@dcp:0@head_or_tp_rank:1@pp_rank:0@group:0@cache_role:kv@cache_family:default@hash(0..1)',
      ],
    )
  })

  it('covers every prompt position with exact kvGroups writers and no duplicates across all presets', () => {
    for (const name of Object.keys(examples)) {
      const base = preset(name)
      for (const layerwise of [false, true]) {
        const st = buildStages({ ...base.config, kvPool: true, layerwise })
        const [writer, decode] = st
        const reader = decode ?? writer
        const expectedHeads = poolKeyHeadGroups(writer)
        const entries = poolBlockEntries(writer, reader, layerwise)

        for (let pos = 0; pos < writer.plan.prefill; pos++) {
          const covering = entries.filter(e => e.positions.includes(pos))
          assert.equal(
            covering.length,
            expectedHeads,
            `preset=${name} layerwise=${layerwise} pos=${pos}: expected ${expectedHeads} entries, got ${covering.length}`,
          )
          const heads = covering.map(e => e.headOrTpRank)
          assert.equal(new Set(heads).size, expectedHeads, `duplicate head_or_tp_rank in ${name} pos=${pos}`)
        }

        const summary = poolStoreSummary(st, layerwise)
        assert.ok(summary.keyTemplate.length > 0)
        assert.ok(summary.objectLayoutNote.length > 0)

        const writers0 = poolWritersAt(writer, 0, layerwise)
        const readers0 = poolReadersAt(reader, 0)
        const tip = poolCellTooltip(writer, reader, 0, base.input.characters[0], writers0, readers0, 'receiving', layerwise, 0)
        for (const e of poolKeysAtPosition(writer, reader, 0, layerwise, 0)) {
          assert.ok(tip.includes(e.key), `tooltip missing exact MemCache key ${e.key}`)
        }
      }
    }
  })

  it('buildLayerPoolKeySegments matches LayerPoolKey wire format for comparison display', () => {
    const base = preset('full')
    const [writer] = buildStages({ ...base.config, kvPool: true, layerwise: true })
    const key = formatKeySegments(
      buildLayerPoolKeySegments(writer, {
        blockEnd: 7,
        dcpRank: 2,
        headOrTpRank: 0,
        layerLabel: '0..2',
      }),
    )
    assert.equal(
      key,
      'DeepSeek-V3@dcp:2@head_or_tp_rank:0@group:0@cache_role:kv@cache_family:default@layer_id:0..2@hash(0..7)',
    )
  })

  it('findNearestPutStepConfig finds minimal valid eq1/gt1 adjustments across all presets', () => {
    // 1) GQA preset (tp=4, kvHeads=2, qHeads=16) toggles cleanly between kvHeads=4 (eq1) and kvHeads=2 (gt1)
    const gqaState = preset('gqa')
    assert.equal(findNearestPutStepConfig(gqaState.config, 'gt1'), null)
    const toEq1 = findNearestPutStepConfig(gqaState.config, 'eq1')
    assert.ok(toEq1 !== null)
    assert.deepEqual(toEq1.changes, { kvHeads: 4 })
    const gqaEq1State = update(gqaState, { type: 'configure', changes: toEq1.changes })
    assert.equal(validate(gqaEq1State.config), '')
    assert.equal(poolPutStep(buildStages(gqaEq1State.config)[0]), 1)

    const backToGt1 = findNearestPutStepConfig(gqaEq1State.config, 'gt1')
    assert.ok(backToGt1 !== null)
    assert.deepEqual(backToGt1.changes, { kvHeads: 2 })
    const gqaGt1State = update(gqaEq1State, { type: 'configure', changes: backToGt1.changes })
    assert.equal(validate(gqaGt1State.config), '')
    assert.equal(poolPutStep(buildStages(gqaGt1State.config)[0]), 2)

    // 2) MLA stacked PCP+DCP (pcp=2, dcp=2, tp=2) -> eq1 keeps MLA + PCP + DCP and sets tp=1; gt1 restores tp=2
    const pcpState = preset('pcp')
    const mlaToEq1 = findNearestPutStepConfig(pcpState.config, 'eq1')
    assert.ok(mlaToEq1 !== null)
    assert.deepEqual(mlaToEq1.changes, { tp: 1 })
    const mlaTp1 = update(pcpState, { type: 'configure', changes: mlaToEq1.changes })
    assert.equal(mlaTp1.config.model, 'mla')
    assert.equal(mlaTp1.config.pcp, 2)
    assert.equal(mlaTp1.config.dcp, 2)
    assert.equal(poolPutStep(buildStages(mlaTp1.config)[0]), 1)

    const mlaGt1 = findNearestPutStepConfig(mlaTp1.config, 'gt1')
    assert.ok(mlaGt1 !== null)
    assert.deepEqual(mlaGt1.changes, { tp: 2 })

    // 2b) MLA full preset (pcp=2, dcp=4, tp=2) -> eq1 stays MLA + stacked PCP+DCP (tp=1, dcp=2)
    const fullToEq1 = findNearestPutStepConfig(preset('full').config, 'eq1')
    assert.ok(fullToEq1 !== null)
    assert.deepEqual(fullToEq1.changes, { tp: 1, dcp: 2 })

    // 3) Every built-in preset cleanly transitions to the opposite put_step regime via state update()
    for (const name of Object.keys(examples)) {
      const st = preset(name)
      const cur = poolPutStep(buildStages(st.config)[0])
      const target = cur === 1 ? 'gt1' : 'eq1'
      const patch = findNearestPutStepConfig(st.config, target)
      assert.ok(patch !== null, `preset=${name} should find patch for ${target}`)
      const next = update(st, { type: 'configure', changes: patch.changes })
      assert.equal(validate(next.config), '', `preset=${name} -> ${target} produced invalid config`)
      const nextPs = poolPutStep(buildStages(next.config)[0])
      assert.ok(
        target === 'eq1' ? nextPs === 1 : nextPs > 1,
        `preset=${name} -> ${target} got put_step=${nextPs}`,
      )
    }
  })
})
