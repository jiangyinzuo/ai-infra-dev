import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../../state.ts'
import {
  resolveDcpIndexerFormatDisabled,
  resolveEffectiveHiSparseFlags,
  resolveExtraHiSparseDisabledReason,
  resolveModeMainFormatDisabled,
  resolveParallelConstraints,
  sanitizeParallelConfig,
} from './kvConstraints.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot } from './kvManagerModel.ts'
import { buildMemoryAnatomyView } from './kvMemoryAnatomy.ts'
import { KV_BASE_MODELS, getModeProfile } from './kvModelRegistry.ts'
import { DEFAULT_PARALLEL_CONFIG, DEFAULT_RANK_CURSOR, computeWorkerDcpRank, computeWorkerSlice } from './kvParallelism.ts'
import { buildOpticalZoomPlan } from './kvZoomContract.ts'

describe('kvParallelism exact vLLM & vLLM-Ascend TP/PCP/DCP/PP rules and 5D worker slice math', () => {
  it('enforces parallel.py:893-895, feature_validation.py:154,172, sfa_hisparse.py:261, indexer.py:1241, flashmla.py:198', () => {
    // SFA (glm53) with pcp_size=1: feature_validation.py:154 requires dcp_size == 1 or dcp_size == tp_size
    const c1 = resolveParallelConstraints({
      mode: 'glm53',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
    })
    assert.equal(c1.dcpDisabled[1], undefined)
    assert.ok(c1.dcpDisabled[2]?.includes('feature_validation.py:154'))
    assert.equal(c1.dcpDisabled[4], undefined)
    assert.ok(c1.dcpDisabled[8]?.includes('feature_validation.py:154'))

    // GQA (paged) forbids DCP>1 entirely (feature_validation.py:172), and HiSparse forbids DCP>1 (sfa_hisparse.py:261)
    const cGqa = resolveParallelConstraints({
      mode: 'paged',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 36,
      totalGqaKvHeads: 8,
      totalQHeads: 32,
    })
    assert.ok(cGqa.dcpDisabled[2]?.includes('feature_validation.py:172'))
    const cHs = resolveParallelConstraints({
      mode: 'glm53_c8_hisparse',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
    })
    assert.ok(cHs.dcpDisabled[4]?.includes('sfa_hisparse.py:261'))

    // Kimi K3.1 sharded indexer with DCP>1 forbids bf16/mxfp4_e8m0 (indexer.py:1241)
    const kimiIdxDis = resolveDcpIndexerFormatDisabled('kimi_k31', 4)
    assert.ok(kimiIdxDis.bf16?.includes('indexer.py:1241'))
    assert.ok(kimiIdxDis.mxfp4_e8m0?.includes('indexer.py:1241'))
    const cKimiBf16 = resolveParallelConstraints({
      mode: 'kimi_k31',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 61,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
      activeIndexerFormat: 'bf16',
    })
    assert.ok(cKimiBf16.dcpDisabled[4]?.includes('indexer.py:1241'))

    // QuantFlashMLA local_q_heads constraint (flashmla.py:198): 40 / 4 = 10 is unsupported
    const cQmla = resolveParallelConstraints({
      mode: 'glm53',
      parallel: { tpSize: 1, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 40,
      activeMainKvFormat: 'c8',
    })
    assert.ok(cQmla.tpDisabled[4]?.includes('flashmla.py:198'))

    // pcp_size=2, tp_size=4: dcp_size in {1, 2, 8}, so 4 is disabled
    const c2 = resolveParallelConstraints({
      mode: 'glm53',
      parallel: { tpSize: 4, pcpSize: 2, dcpSize: 2, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
    })
    assert.equal(c2.dcpDisabled[1], undefined)
    assert.equal(c2.dcpDisabled[2], undefined)
    assert.ok(c2.dcpDisabled[4]?.includes('parallel.py:895'))
    assert.equal(c2.dcpDisabled[8], undefined)

    // Decode-only node locks pcp_size=1, and Layerwise HiSparse Push locks D PP=1
    const cDec = resolveParallelConstraints({
      mode: 'glm53_c8_hisparse',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
      isDecodeOnlyNode: true,
      forbidPpReason: 'hisparse_pd.py:1130 requires PP=1 on Decode',
    })
    assert.ok(cDec.pcpDisabled[2])
    assert.ok(cDec.pcpDisabled[4])
    assert.ok(cDec.dcpDisabled[4]?.includes('sfa_hisparse.py:261'))
    assert.ok(cDec.ppDisabled[2]?.includes('hisparse_pd.py:1130'))
    assert.equal(
      sanitizeParallelConfig({
        mode: 'glm53_c8_hisparse',
        parallel: { tpSize: 4, pcpSize: 2, dcpSize: 4, ppSize: 2 },
        totalAttnLayers: 78,
        totalGqaKvHeads: 8,
        totalQHeads: 64,
        isDecodeOnlyNode: true,
        forbidPpReason: 'hisparse_pd.py:1130 requires PP=1 on Decode',
      }).ppSize,
      1,
    )
  })

  it('computes exact 5D cuts across PP (L), TP (H), DCP (N), and PCP (world_size)', () => {
    // GLM-5.3: TP=4, PCP=2, DCP=8 (spans TP*PCP), PP=2 -> world_size=16, each PP stage has 39 layers
    const mlaSlice = computeWorkerSlice({
      mode: 'glm53',
      parallel: { tpSize: 4, pcpSize: 2, dcpSize: 8, ppSize: 2 },
      cursor: { tpRank: 3, pcpRank: 1, ppRank: 1 },
      totalAttnLayers: 78,
      totalIndexerLayers: 21,
      totalKdaLayers: 0,
      totalGqaKvHeads: 8,
      physicalBlockSize: 128,
    })
    assert.equal(mlaSlice.worldSize, 16)
    assert.equal(mlaSlice.stageAttnLayers, 39)
    assert.equal(mlaSlice.stageLayerStart, 39)
    assert.equal(mlaSlice.stageLayerEnd, 77)
    assert.equal(mlaSlice.stageIndexerLayers, 10)
    assert.equal(mlaSlice.logicalBlockSize, 1024)
    assert.equal(mlaSlice.physicalBlockSize, 128)
    assert.equal(mlaSlice.dcpRank, 7)
    assert.equal(mlaSlice.kvTpReplicas, 1)

    // Qwen3-8B GQA: 8 KV heads, TP=4, PP=2 -> 2 KV heads per rank, 18 layers per PP stage
    const gqaSlice = computeWorkerSlice({
      mode: 'paged',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 2 },
      cursor: { tpRank: 2, pcpRank: 0, ppRank: 1 },
      totalAttnLayers: 36,
      totalIndexerLayers: 0,
      totalKdaLayers: 0,
      totalGqaKvHeads: 8,
      physicalBlockSize: 128,
    })
    assert.equal(gqaSlice.worldSize, 8)
    assert.equal(gqaSlice.localKvHeads, 2)
    assert.equal(gqaSlice.kvHeadStart, 4)
    assert.equal(gqaSlice.kvHeadEnd, 5)
    assert.equal(gqaSlice.stageAttnLayers, 18)
    assert.equal(gqaSlice.stageLayerStart, 18)
    assert.equal(gqaSlice.stageLayerEnd, 35)
    assert.equal(gqaSlice.kvTpReplicas, 1)

    // Sanitizer snaps invalid DCP cleanly when changing PCP/TP
    const san = sanitizeParallelConfig({
      mode: 'glm53',
      parallel: { tpSize: 4, pcpSize: 2, dcpSize: 4, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
    })
    assert.equal(san.dcpSize, 2)
    assert.equal(computeWorkerDcpRank(san, DEFAULT_RANK_CURSOR), 0)
    assert.equal(mlaSlice.globalRank, 1 * (2 * 4) + 1 * 4 + 3)
    assert.equal(gqaSlice.globalRank, 1 * (1 * 4) + 0 * 4 + 2)
  })

  it('enforces HiSparse PP=1, HIF8/TQ4 format gates, and GLM-5.3 replicated-indexer DCP scaling + zoom conservation', () => {
    // HiSparse globally forbids PP>1 (vllm/config/vllm.py:2237) even in Pull / colocated
    const cHsColoc = resolveParallelConstraints({
      mode: 'glm53_c8_hisparse',
      parallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      totalAttnLayers: 78,
      totalGqaKvHeads: 8,
      totalQHeads: 64,
    })
    assert.ok(cHsColoc.ppDisabled[2]?.includes('vllm/config/vllm.py:2237'))

    // Format disables: HIF8 disabled on RoPE models & Flash+DCP>1; TQ4 disabled on Flash & HiSparse
    assert.ok(resolveModeMainFormatDisabled('glm53', 1).hif8?.includes('sfa_v1.py:1255'))
    assert.ok(resolveModeMainFormatDisabled('glm53_c8_hisparse', 1).tq4?.includes('sfa_hisparse.py:252'))
    assert.ok(resolveModeMainFormatDisabled('glm53_flash', 1).tq4?.includes('turboquant/config.py:52'))
    assert.equal(resolveModeMainFormatDisabled('glm53_flash', 1).hif8, undefined)
    assert.ok(resolveModeMainFormatDisabled('glm53_flash', 4).hif8?.includes('hif8_c8.py:30'))

    // GLM-5.3 replicated Indexer under DCP=4 scales physical indexer page by 4x and conserves optical zoom bytes
    const st = update(preset(defaultExample), { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const snapDcp1 = buildKvManagerSnapshot('glm53', st.config, 'fp8_950dt', 'packed', 'c8', 'fp8_fp32', {
      tpSize: 4,
      pcpSize: 1,
      dcpSize: 1,
      ppSize: 1,
    })
    const snapDcp4 = buildKvManagerSnapshot('glm53', st.config, 'fp8_950dt', 'packed', 'c8', 'fp8_fp32', {
      tpSize: 4,
      pcpSize: 1,
      dcpSize: 4,
      ppSize: 1,
    })
    const idx1 = snapDcp1.deviceColumns[0].regions.find(r => r.id === 'glm53-indexer')!
    const idx4 = snapDcp4.deviceColumns[0].regions.find(r => r.id === 'glm53-indexer')!
    assert.equal(idx4.layerBytes, idx1.layerBytes * 4)

    const physId = snapDcp4.requests[0].tables['mla-indexer'][0].physicalBlockId
    const anatomy = buildMemoryAnatomyView(snapDcp4, physId, 128, 'LBNHC', 'glm53-indexer', 'page_local')
    const zoom = buildOpticalZoomPlan({
      anatomy,
      selectedPhysId: physId,
      showComponentZoom: true,
      activePart: anatomy.activeSpecView!.parts[0],
      revision: 'glm53-dcp4-idx',
    })
    assert.ok(zoom.edges.length >= 2)
  })

  it('derives bidirectional HiSparse <-> PD mutual exclusion from declarative KV_BASE_MODELS registry', () => {
    assert.equal(KV_BASE_MODELS.length, 4)
    assert.equal(getModeProfile('kimi_k31_hisparse').isHiSparse, true)

    const kimiPdDis = resolveExtraHiSparseDisabledReason({
      baseModel: 'kimi_k31',
      hisparseEnabled: false,
      pdEnabled: true,
      colocParallel: DEFAULT_PARALLEL_CONFIG,
      dParallel: DEFAULT_PARALLEL_CONFIG,
      mainKvFormat: 'c8',
      indexerFormat: 'fp8_fp32',
    })
    assert.ok(kimiPdDis?.includes('hisparse_pd.py:1379'))

    const kimiHsFlags = resolveEffectiveHiSparseFlags('kimi_k31', true, false)
    assert.ok(kimiHsFlags.pdDisabledReason?.includes('hisparse_pd.py:1379'))
  })
})
