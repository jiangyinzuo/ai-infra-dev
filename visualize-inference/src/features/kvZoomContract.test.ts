import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { getModeLayoutPolicy, type KVCacheLayoutName } from '../core/kvCacheLayout.ts'
import { defaultExample, preset, update } from '../state.ts'
import type { ComponentPackingId } from './kvFormatSpecs.ts'
import {
  KV_MODE_DEFAULTS,
  buildKvManagerSnapshot,
  getModeMainKvFormats,
  type KvManagerMode,
  type KvManagerSnapshot,
  type MainKvFormat,
} from './kvManagerModel.ts'
import { buildMemoryAnatomyView } from './kvMemoryAnatomy.ts'
import {
  assertOpticalZoomConservation,
  buildOpticalZoomPlan,
  type OpticalZoomEdge,
} from './kvZoomContract.ts'

const ALL_PACKINGS: readonly ComponentPackingId[] = ['block_planar', 'page_local', 'token_interleaved']

function verifyZoomForSpecPacking(args: {
  snap: KvManagerSnapshot
  physId: number
  kbSize: number
  layout: KVCacheLayoutName
  specId: string
  packing: ComponentPackingId
  isAllocated: boolean
  tag: string
}): number {
  const { snap, physId, kbSize, layout, specId, packing, isAllocated, tag } = args
  const anatomy = buildMemoryAnatomyView(snap, physId, kbSize, layout, specId, packing)
  const activeSv = anatomy.activeSpecView
  const showComponentZoom =
    isAllocated && !anatomy.isSplitComponentPlanes && anatomy.canInspectComponents && activeSv !== null

  if (!isAllocated || !activeSv) {
    const plan = buildOpticalZoomPlan({
      anatomy,
      selectedPhysId: physId,
      showComponentZoom: false,
      activePart: null,
      revision: `${tag}-${physId}`,
    })
    assert.ok(plan.edges.length >= 1)
    return 1
  }

  let count = 0
  const canZoomPart = anatomy.isSplitComponentPlanes || showComponentZoom
  for (const part of activeSv.parts) {
    const plan = buildOpticalZoomPlan({
      anatomy,
      selectedPhysId: physId,
      showComponentZoom,
      activePart: canZoomPart ? part : null,
      revision: `${tag}-${kbSize}-${specId}-${packing}-${part.id}`,
    })
    assert.ok(plan.edges.length >= 1)
    if (canZoomPart) {
      assert.ok(plan.partDetail !== null)
      const expectedBytes: number =
        !anatomy.isSplitComponentPlanes && activeSv.activePacking === 'token_interleaved'
          ? part.rowBytes
          : part.pageBytes
      assert.equal(plan.partDetail.totalBytes, expectedBytes)
    }
    count += 1
  }
  return count
}

function verifyLayoutBlockMatrix(snap: KvManagerSnapshot, layout: KVCacheLayoutName, tag: string): number {
  const sampleBlocks = new Map<string, number>()
  for (const blk of snap.physicalBlocks) {
    const key = blk.groupId ?? blk.state
    if (!sampleBlocks.has(key)) sampleBlocks.set(key, blk.blockId)
  }

  let total = 0
  for (const physId of sampleBlocks.values()) {
    const baseAnatomy = buildMemoryAnatomyView(snap, physId, null, layout, null, null)
    const sizes = baseAnatomy.supportedKernelBlockSizes
    const kbSizes = sizes.length > 2 ? [sizes[0], sizes[sizes.length - 1]] : sizes
    const isAllocated = baseAnatomy.inspectedBlockState !== 'null' && baseAnatomy.inspectedBlockState !== 'free'

    for (const kbSize of kbSizes) {
      for (const sv of baseAnatomy.specViews) {
        for (const packing of ALL_PACKINGS) {
          total += verifyZoomForSpecPacking({
            snap,
            physId,
            kbSize,
            layout,
            specId: sv.id,
            packing,
            isAllocated,
            tag: `${tag}-${layout}`,
          })
        }
      }
    }
  }
  return total
}

describe('kvZoomContract business-side byte conservation invariant', () => {
  it('throws immediately when any optical zoom edge violates sourceBytes === targetBytes', () => {
    const badEdge: OpticalZoomEdge = {
      id: 'bad-edge',
      stage: 'slab_to_component',
      fromAnchor: 'comp-zoom-src',
      toAnchor: 'comp-zoom-box',
      fromLabel: 'MLA 78 layers',
      toLabel: 'MLA 1 layer',
      sourceBytes: 6396 * 1024,
      targetBytes: 82 * 1024,
      color: '#2d62c6',
    }
    assert.throws(() => assertOpticalZoomConservation([badEdge]), /Optical zoom byte conservation violated/)
  })

  it('strictly conserves bytes across ALL modes, main_kv_formats, 5D layouts, kernel_block_sizes, packings, and Stage-3 parts', () => {
    const modes: readonly KvManagerMode[] = [
      'paged',
      'glm53',
      'glm53_c8_hisparse',
      'glm53_flash',
      'hisparse',
      'kimi_k31',
      'kimi_k31_hisparse',
    ]
    let verifiedPlans = 0

    for (const mode of modes) {
      const base = preset(defaultExample)
      const state = update(base, { type: 'configure', changes: KV_MODE_DEFAULTS[mode] })
      const formatList: (MainKvFormat | null)[] =
        getModeMainKvFormats(mode).length > 0 ? getModeMainKvFormats(mode).map(o => o.id) : [null]
      for (const fmt of formatList) {
        const cfgForFmt =
          mode === 'paged' && fmt === 'c8_mxfp'
            ? update(state, { type: 'configure', changes: { realBlockSize: 512 } }).config
            : state.config
        const snap = buildKvManagerSnapshot(mode, cfgForFmt, 'fp8_950dt', 'packed', fmt)
        const layouts = getModeLayoutPolicy(mode, fmt).allowedLayouts
        for (const layout of layouts) {
          verifiedPlans += verifyLayoutBlockMatrix(snap, layout, `${mode}-${fmt ?? 'def'}`)
        }
      }
    }

    assert.ok(verifiedPlans > 800, `Expected exhaustive Cartesian sweep > 800 plans, got ${verifiedPlans}`)
  })

  it('conserves bytes on Qwen3-8B PA_NZ (C8_MXFP 512-token & INT8 C8 fixed-HND K_descale)', () => {
    const base = preset(defaultExample)
    const state512 = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 512, realGqaKvHeads: 8, realHeadDim: 128 },
    })
    const snap = buildKvManagerSnapshot('paged', state512.config, 'fp8_950dt', 'packed', 'c8_mxfp')
    const physId = snap.requests[0].tables['full-attn'][0].physicalBlockId
    const anatomy = buildMemoryAnatomyView(snap, physId, 512, 'LBNHC', 'full-attn', 'page_local')
    const sv = anatomy.activeSpecView!

    const kPart = sv.parts.find(p => p.id === 'k_mxfp')!
    const kPlan = buildOpticalZoomPlan({
      anatomy,
      selectedPhysId: physId,
      showComponentZoom: true,
      activePart: kPart,
      revision: 'mxfp-k',
    })
    assert.equal(kPlan.partDetail!.totalBytes, 512 * 1024)
    assert.equal(kPlan.partDetail!.outerHeadStrip!.headCount, 8)
    assert.equal(kPlan.partDetail!.outerHeadStrip!.headBytes, 64 * 1024)
    assert.equal(kPlan.partDetail!.innerTotalBytes, 64 * 1024)

    const kScalePart = sv.parts.find(p => p.id === 'k_scale_mxfp')!
    const ksPlan = buildOpticalZoomPlan({
      anatomy,
      selectedPhysId: physId,
      showComponentZoom: true,
      activePart: kScalePart,
      revision: 'mxfp-ks',
    })
    assert.equal(ksPlan.partDetail!.totalBytes, 16 * 1024)
    assert.equal(ksPlan.partDetail!.outerHeadStrip!.headCount, 8)
    assert.equal(ksPlan.partDetail!.outerHeadStrip!.headBytes, 2 * 1024)
    assert.equal(ksPlan.partDetail!.innerTotalBytes, 2 * 1024)

    // INT8 C8 K_descale must stay fixed HND even when outer pool layout is LBNHC (NHD)
    const state128 = update(base, {
      type: 'configure',
      changes: { ...KV_MODE_DEFAULTS.paged, realBlockSize: 128, realGqaKvHeads: 8, realHeadDim: 128 },
    })
    const snapInt8 = buildKvManagerSnapshot('paged', state128.config, 'fp8_950dt', 'packed', 'int8_c8')
    const int8Anatomy = buildMemoryAnatomyView(snapInt8, physId, 128, 'LBNHC', 'full-attn', 'page_local')
    const kDescalePart = int8Anatomy.activeSpecView!.parts.find(p => p.id === 'k_scale')!
    const kdPlan = buildOpticalZoomPlan({
      anatomy: int8Anatomy,
      selectedPhysId: physId,
      showComponentZoom: true,
      activePart: kDescalePart,
      revision: 'int8-kd',
    })
    assert.equal(kdPlan.partDetail!.totalBytes, 4 * 1024)
    assert.ok(kdPlan.partDetail!.scopeLabel.includes('固定 HND'))
    assert.equal(kdPlan.partDetail!.cells[0].title, 'head 0')
  })
})
