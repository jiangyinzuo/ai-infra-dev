import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { defaultExample, preset, update } from '../../state.ts'
import { KV_MODE_DEFAULTS, buildKvManagerSnapshot } from './kvManagerModel.ts'
import { buildMemoryAnatomyView } from './kvMemoryAnatomy.ts'
import { resolvePdSideModes } from './kvModelRegistry.ts'
import {
  DEFAULT_PD_CONFIG,
  buildPdTransferBridge,
  resolveEffectivePdDecodeInputs,
  resolveEffectivePdPrefillInputs,
  resolvePdUiConstraints,
} from './kvPdBridge.ts'
import { buildOpticalZoomPlan } from './kvZoomContract.ts'

describe('kvPdBridge real vLLM-Ascend P/D layout bridge & button constraints', () => {
  it('resolves P normal / DCP <-> D HiSparse (LBNHC -> Host LBNHC + HBM BLHNC) with clear conversion attribution', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53_c8_hisparse })
    const sideModes = resolvePdSideModes('glm53', true)
    assert.equal(sideModes.pMode, 'glm53')
    assert.equal(sideModes.dMode, 'glm53_c8_hisparse')
    assert.equal(sideModes.dcpIndexerMode, 'replicated')

    const pSnap = buildKvManagerSnapshot(
      sideModes.pMode,
      state.config,
      'fp8_950dt',
      'packed',
      'c8',
      'fp8_fp32',
      { tpSize: 4, pcpSize: 1, dcpSize: 2, ppSize: 1 },
    )
    const dSnap = buildKvManagerSnapshot(
      sideModes.dMode,
      state.config,
      'fp8_950dt',
      'packed',
      'c8',
      'fp8_fp32',
      { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
    )
    const pPhysId = pSnap.requests[0].tables['mla-indexer'][0].physicalBlockId
    const pAnatomy = buildMemoryAnatomyView(pSnap, pPhysId, null, 'LBNHC')
    const dAnatomy = buildMemoryAnatomyView(dSnap, null, null, 'BLHNC')

    const bridge = buildPdTransferBridge({
      pSnap,
      pAnatomy,
      dSnap,
      dAnatomy,
      sideModes,
      pdConfig: {
        ...DEFAULT_PD_CONFIG,
        enabled: true,
        dHiSparse: true,
        pParallel: { tpSize: 4, pcpSize: 1, dcpSize: 2, ppSize: 1 },
        dParallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      },
      inspectedSide: 'prefill',
      selectedPhysId: pPhysId,
    })

    assert.equal(bridge.errors.length, 0)
    assert.ok(bridge.channels.some(c => c.id === 'hisparse-main-d2h' && c.detail.includes('Mooncake') && c.detail.includes('TP rank 0')))
    assert.ok(bridge.channels.some(c => c.id === 'hisparse-idx-d2d' && c.detail.includes('Mooncake') && c.detail.includes('remote_scale=2')))
    assert.ok(bridge.channels.some(c => c.id === 'hisparse-res-hot' && c.pathTag.includes('HiSparse') && c.pathTag.includes('0 B')))
    assert.ok(bridge.arrows.some(a => a.fromAnchor === `p-slab-${pPhysId}` && a.toAnchor.startsWith('d-host-')))
    assert.equal(pSnap.workerSlice.logicalBlockSize, pSnap.blockSize * 2)
    assert.equal(dSnap.workerSlice.logicalBlockSize, dSnap.blockSize)

    // BF16 component-major HiSparse must explicitly attribute CPU reorder to HiSparse _reorder_host_pages
    const pBf16 = buildKvManagerSnapshot(sideModes.pMode, state.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32')
    const dBf16 = buildKvManagerSnapshot(sideModes.dMode, state.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32')
    const bf16Bridge = buildPdTransferBridge({
      pSnap: pBf16,
      pAnatomy: buildMemoryAnatomyView(pBf16, null, null, 'LBNHC'),
      dSnap: dBf16,
      dAnatomy: buildMemoryAnatomyView(dBf16, null, null, 'BLHNC'),
      sideModes,
      pdConfig: {
        ...DEFAULT_PD_CONFIG,
        enabled: true,
        dHiSparse: true,
        pParallel: { tpSize: 4, pcpSize: 1, dcpSize: 2, ppSize: 1 },
        dParallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 1 },
      },
      inspectedSide: 'prefill',
      selectedPhysId: null,
    })
    assert.ok(bf16Bridge.channels[0].detail.includes('HiSparse (_reorder_host_pages)'))

    // P-side optical zoom plan with 'p-' prefix must conserve bytes
    const zoom = buildOpticalZoomPlan({
      anatomy: pAnatomy,
      selectedPhysId: pPhysId,
      showComponentZoom: true,
      activePart: pAnatomy.activeSpecView!.parts[0],
      revision: 'pd-p-zoom',
      anchorPrefix: 'p-',
    })
    assert.equal(zoom.edges[0].fromAnchor, `p-slab-${pPhysId}`)
  })

  it('models Mooncake KVTransform (BF16ToC8 / BF16ToTQ4 / C8ToTQ4) and button-disables impossible pairs', () => {
    const base = preset(defaultExample)
    const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS.glm53 })
    const sideModes = resolvePdSideModes('glm53', false)

    const pBf16 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'bf16', 'fp8_fp32')
    const dTq4 = buildKvManagerSnapshot('glm53', state.config, 'fp8_950dt', 'packed', 'tq4', 'fp8_fp32')
    const pAnatomy = buildMemoryAnatomyView(pBf16, null, null, 'LBNHC')
    const dAnatomy = buildMemoryAnatomyView(dTq4, null, null, 'BLHNC')

    const bridgePush = buildPdTransferBridge({
      pSnap: pBf16,
      pAnatomy,
      dSnap: dTq4,
      dAnatomy,
      sideModes,
      pdConfig: { ...DEFAULT_PD_CONFIG, enabled: true, transferMode: 'push', dHiSparse: false },
      inspectedSide: 'prefill',
      selectedPhysId: null,
    })
    assert.equal(bridgePush.errors.length, 0)
    const tfChan = bridgePush.channels.find(c => c.id === 'mla-kv-transform')!
    assert.ok(tfChan.pathTag.includes('Mooncake KVTransform (BF16ToTQ4)'))
    assert.ok(tfChan.detail.includes('Mooncake TransformExecutor') && tfChan.detail.includes('1152 B → 386 B'))
    assert.ok(bridgePush.channels.some(c => c.id === 'mla-idx-d2d' && c.pathTag.includes('旁路转码')))

    // Button-level UI constraints: P=BF16 allows D=BF16/C8/TQ4 and disables HIF8; P=TQ4 disables BF16/HIF8/C8
    const cFromBf16 = resolvePdUiConstraints({
      sideModes,
      pdConfig: { ...DEFAULT_PD_CONFIG, enabled: true, dHiSparse: false },
      pMainFormat: 'bf16',
      pIndexerFormat: 'fp8_fp32',
      pLayoutName: 'LBNHC',
    })
    assert.equal(cFromBf16.dMainDisabled.bf16, undefined)
    assert.equal(cFromBf16.dMainDisabled.c8, undefined)
    assert.equal(cFromBf16.dMainDisabled.tq4, undefined)
    assert.ok(cFromBf16.dMainDisabled.hif8?.includes('sfa_v1.py:1255'))
    // Indexer: D disables every format different from P
    assert.equal(cFromBf16.dIndexerDisabled.fp8_fp32, undefined)
    assert.ok(cFromBf16.dIndexerDisabled.int8_fp16?.includes('kv_converters.py:30'))
    assert.ok(cFromBf16.dIndexerDisabled.bf16?.includes('kv_converters.py:30'))

    const cFromTq4 = resolvePdUiConstraints({
      sideModes,
      pdConfig: { ...DEFAULT_PD_CONFIG, enabled: true, dHiSparse: false },
      pMainFormat: 'tq4',
      pIndexerFormat: 'fp8_fp32',
      pLayoutName: 'LBNHC',
    })
    assert.ok(cFromTq4.dMainDisabled.bf16)
    assert.ok(cFromTq4.dMainDisabled.c8)
    assert.ok(cFromTq4.dMainDisabled.hif8)
    assert.equal(cFromTq4.dMainDisabled.tq4, undefined)

    // With D HiSparse enabled: P disables HIF8 (intrinsic NoPE rule) & TQ4 (HiSparse rule) & MXFP4+E8M0;
    // D disables all cross-format main_kv_format
    const hsModes = resolvePdSideModes('glm53', true)
    const cHiSparse = resolvePdUiConstraints({
      sideModes: hsModes,
      pdConfig: { ...DEFAULT_PD_CONFIG, enabled: true, dHiSparse: true },
      pMainFormat: 'bf16',
      pIndexerFormat: 'fp8_fp32',
      pLayoutName: 'LBNHC',
    })
    assert.ok(cHiSparse.pMainDisabled.hif8?.includes('sfa_v1.py:1255'))
    assert.ok(cHiSparse.pMainDisabled.tq4?.includes('HiSparse'))
    assert.ok(cHiSparse.pIndexerDisabled.mxfp4_e8m0?.includes('hisparse/binding.py:289'))
    assert.ok(cHiSparse.dMainDisabled.c8?.includes('store_on_host=True'))
    assert.ok(cHiSparse.dMainDisabled.tq4?.includes('sfa_hisparse.py:252'))
    assert.equal(cHiSparse.pushDisabledReason, null)

    // With D HiSparse + D PP>1, Push button is disabled (hisparse_pd.py:1130)
    const cHiSparsePp = resolvePdUiConstraints({
      sideModes: hsModes,
      pdConfig: {
        ...DEFAULT_PD_CONFIG,
        enabled: true,
        dHiSparse: true,
        dParallel: { tpSize: 4, pcpSize: 1, dcpSize: 1, ppSize: 2 },
      },
      pMainFormat: 'c8',
      pIndexerFormat: 'fp8_fp32',
      pLayoutName: 'LBNHC',
    })
    assert.ok(cHiSparsePp.pushDisabledReason?.includes('hisparse_pd.py:1130'))

    // Effective input sanitization prevents landing on disabled combinations
    const sanP = resolveEffectivePdPrefillInputs({
      sideModes: hsModes,
      pdConfig: { ...DEFAULT_PD_CONFIG, enabled: true, dHiSparse: true },
      requestedPMain: 'hif8',
      requestedPIndexer: 'mxfp4_e8m0',
      requestedPLayout: 'LBNHC',
    })
    assert.equal(sanP.pMainFormat, 'c8')
    assert.equal(sanP.pIndexerFormat, 'fp8_fp32')
  })

  it('enforces GQA unequal-TP HND button-disabling vs PA_NZ cross-outer-layout D2D', () => {
    const base = preset(defaultExample)
    const state = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 128, realGqaKvHeads: 8, realHeadDim: 128 },
    })
    const sideModes = resolvePdSideModes('paged', false)
    const pSnap = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'bf16', null, {
      tpSize: 4,
      pcpSize: 1,
      dcpSize: 1,
      ppSize: 1,
    })
    const dSnap = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'bf16', null, {
      tpSize: 8,
      pcpSize: 1,
      dcpSize: 1,
      ppSize: 1,
    })
    const gqaPdCfg = {
      ...DEFAULT_PD_CONFIG,
      enabled: true,
      pParallel: { tpSize: 4 as const, pcpSize: 1 as const, dcpSize: 1 as const, ppSize: 1 as const },
      dParallel: { tpSize: 8 as const, pcpSize: 1 as const, dcpSize: 1 as const, ppSize: 1 as const },
    }

    // Button-level layout constraints: unequal TP disables LBNHC/BLNHC on both P and D
    const cGqaTp = resolvePdUiConstraints({
      sideModes,
      pdConfig: gqaPdCfg,
      pMainFormat: 'bf16',
      pIndexerFormat: null,
      pLayoutName: 'LBHNC',
    })
    assert.ok(cGqaTp.pLayoutDisabled.LBNHC?.includes('_validate_nhd_tp'))
    assert.ok(cGqaTp.dLayoutDisabled.BLNHC?.includes('_validate_nhd_tp'))
    assert.equal(cGqaTp.pLayoutDisabled.LBHNC, undefined)
    assert.ok(cGqaTp.dMainDisabled.int8_c8?.includes('GQA 无在线 KVTransform'))

    // Sanitizer migrates NHD -> HND when tp_size > 1
    const sanGqaD = resolveEffectivePdDecodeInputs({
      sideModes,
      pdConfig: gqaPdCfg,
      pSnap,
      requestedDMain: 'int8_c8',
      requestedDIndexer: null,
      requestedDLayout: 'BLNHC',
      pActiveLayout: 'LBHNC',
    })
    assert.equal(sanGqaD.dMainFormat, 'bf16')
    assert.equal(sanGqaD.dLayout, 'BLHNC')

    // HND LBHNC -> BLHNC under TP=4 -> TP=8 succeeds cleanly with Mooncake head-slice attribution
    const okBridge = buildPdTransferBridge({
      pSnap,
      pAnatomy: buildMemoryAnatomyView(pSnap, null, null, 'LBHNC'),
      dSnap,
      dAnatomy: buildMemoryAnatomyView(dSnap, null, null, 'BLHNC'),
      sideModes,
      pdConfig: gqaPdCfg,
      inspectedSide: 'prefill',
      selectedPhysId: null,
    })
    assert.equal(okBridge.errors.length, 0)
    assert.ok(okBridge.channels[0].detail.includes('Mooncake (_get_head_interval)'))
    assert.ok(okBridge.channels[0].detail.includes('tp_size=4(2头/rank) → tp_size=8(1头/rank)'))

    // PA_NZ INT8 C8: outer LBNHC -> BLHNC remains enabled even under unequal TP=4 -> TP=8
    const cGqaNz = resolvePdUiConstraints({
      sideModes,
      pdConfig: gqaPdCfg,
      pMainFormat: 'int8_c8',
      pIndexerFormat: null,
      pLayoutName: 'LBNHC',
    })
    assert.equal(cGqaNz.pLayoutDisabled.LBNHC, undefined)
    assert.equal(cGqaNz.dLayoutDisabled.BLNHC, undefined)

    const pNz = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'int8_c8', null, gqaPdCfg.pParallel)
    const dNz = buildKvManagerSnapshot('paged', state.config, 'fp8_950dt', 'packed', 'int8_c8', null, gqaPdCfg.dParallel)
    const nzBridge = buildPdTransferBridge({
      pSnap: pNz,
      pAnatomy: buildMemoryAnatomyView(pNz, null, null, 'LBNHC'),
      dSnap: dNz,
      dAnatomy: buildMemoryAnatomyView(dNz, null, null, 'BLHNC'),
      sideModes,
      pdConfig: gqaPdCfg,
      inspectedSide: 'prefill',
      selectedPhysId: null,
    })
    assert.equal(nzBridge.errors.length, 0)
    assert.ok(nzBridge.channels[0].detail.includes('K_descale 锁 HND'))
  })
})
