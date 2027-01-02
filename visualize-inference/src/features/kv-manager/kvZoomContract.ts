import type { ComponentPart, SpecViewDetail } from './kvFormatSpecs.ts'
import { formatByteSize } from './kvManagerModel.ts'
import type { MemoryAnatomyView } from './kvMemoryAnatomy.ts'

export interface DetailCell {
  id: string
  title: string
  sub: string
  offsetLabel: string
  ellipsis?: boolean
}

interface OuterHeadStrip {
  headCount: number
  headBytes: number
  totalBytes: number
  cells: DetailCell[]
}

export interface PartDetailModel {
  scopeLabel: string
  cells: DetailCell[]
  footerText: string
  footerTip: string
  nzVisualKind?: 'kv_5d' | 'k_scale_6d' | 'v_scale_6d'
  /** Explicit outer H-head strip for multi-head PA_NZ so outer (H × headBytes) and inner (1 head) both conserve bytes. */
  outerHeadStrip?: OuterHeadStrip
  /** Exact byte total represented by `cells` (equals `outerHeadStrip.headBytes` for multi-head PA_NZ, else `totalBytes`). */
  innerTotalBytes: number
  /** Exact byte total represented by the Stage-3 zoom box (MUST equal Stage-2/Stage-1 source bytes). */
  totalBytes: number
}

export interface OpticalZoomEdge {
  id: string
  stage: 'pool_to_slab' | 'slab_to_component' | 'component_to_detail'
  fromAnchor: string
  toAnchor: string
  fromLabel: string
  toLabel: string
  sourceBytes: number
  targetBytes: number
  color: string
}

function buildCompactSeries(
  count: number,
  makeCell: (idx: number) => DetailCell,
  ellipsisSub: string,
): DetailCell[] {
  if (count <= 4) {
    return Array.from({ length: count }, (_, i) => makeCell(i))
  }
  return [
    makeCell(0),
    makeCell(1),
    { id: 'ellipsis', title: '···', sub: ellipsisSub, offsetLabel: '', ellipsis: true },
    makeCell(count - 1),
  ]
}

function buildOuterHeadStrip(heads: number, headBytes: number): OuterHeadStrip | undefined {
  if (heads <= 1) return undefined
  return {
    headCount: heads,
    headBytes,
    totalBytes: heads * headBytes,
    cells: buildCompactSeries(
      heads,
      h => ({
        id: `oh-${h}`,
        title: `head ${h}`,
        sub: formatByteSize(headBytes),
        offsetLabel: h === 0 ? '+0 B' : `+${formatByteSize(h * headBytes)}`,
      }),
      `${heads - 3} 头`,
    ),
  }
}

function buildNzDetailModel(spec: SpecViewDetail, part: ComponentPart): PartDetailModel | null {
  const headBytes = Math.round(part.pageBytes / Math.max(1, spec.heads))
  const outerHeadStrip = buildOuterHeadStrip(spec.heads, headBytes)
  const totalBytes = outerHeadStrip ? outerHeadStrip.totalBytes : headBytes

  if (part.id === 'k_mxfp' || part.id === 'v_mxfp' || part.id === 'k_nz' || part.id === 'v_nz') {
    const isInt8 = part.id === 'k_nz' || part.id === 'v_nz'
    const headDim = part.rowBytes
    const nzChunks = Math.max(1, Math.floor(headDim / 32))
    const chunkBytes = Math.round(headBytes / nzChunks)
    const dtypeTag = isInt8 ? 'INT8' : 'FP8 E4M3'
    const srcTag = isInt8 ? 'attention_int8_gqa.py（QFA INT8 PA_NZ）' : 'attention_c8_mxfp.py（QFA MXFP8 PA_NZ）'
    return {
      scopeLabel: `PA_NZ 5D [H=${spec.heads}, D/32=${nzChunks}, N=${spec.tokenSlots}, 32]`,
      nzVisualKind: 'kv_5d',
      outerHeadStrip,
      innerTotalBytes: nzChunks * chunkBytes,
      totalBytes,
      cells: buildCompactSeries(
        nzChunks,
        c => ({
          id: `nz-${c}`,
          title: `NZ ${c}`,
          sub: `dim ${c * 32}–${Math.min(headDim - 1, c * 32 + 31)}`,
          offsetLabel: c === 0 ? '+0 B' : `+${formatByteSize(c * chunkBytes)}`,
        }),
        `${nzChunks - 3} 块`,
      ),
      footerText: `每 NZ 块 ${spec.tokenSlots}×32 B=${formatByteSize(chunkBytes)}, head_stride=${formatByteSize(headBytes)}, total=${formatByteSize(totalBytes)}`,
      footerTip:
        `${srcTag}：\n` +
        `单头内按 Cube 通道宽 C0 = 32 B 切成 ${nzChunks} 个分形 NZ 块，每个 NZ 块连续存 [N=${spec.tokenSlots}, 32] 个 ${dtypeTag} 值（${formatByteSize(chunkBytes)}）`,
    }
  }

  if (part.id === 'k_scale_mxfp') {
    const headDim = part.rowBytes * 32
    const tokFrags = Math.max(1, Math.floor(spec.tokenSlots / 16))
    const dimPairs = Math.max(1, Math.floor(headDim / 64))
    const fragBytes = Math.round(headBytes / tokFrags)
    return {
      scopeLabel: `PA_NZ 6D [H=${spec.heads}, N/16=${tokFrags}, D/64=${dimPairs}, 16, 2]`,
      nzVisualKind: 'k_scale_6d',
      outerHeadStrip,
      innerTotalBytes: tokFrags * fragBytes,
      totalBytes,
      cells: buildCompactSeries(
        tokFrags,
        f => ({
          id: `ks-${f}`,
          title: `frag ${f}`,
          sub: `token ${f * 16}–${Math.min(spec.tokenSlots - 1, f * 16 + 15)}`,
          offsetLabel: f === 0 ? '+0 B' : `+${formatByteSize(f * fragBytes)}`,
        }),
        `${tokFrags - 3} 段`,
      ),
      footerText: `沿 dim 每 32 维 1 B E8M0 (末尾 2=奇偶组), frag=${fragBytes} B, head=${formatByteSize(headBytes)}, total=${formatByteSize(totalBytes)}`,
      footerTip:
        `attention_c8_mxfp.py::mxfp_k_scale_cache_shape：\n` +
        `单头内每 16 个 token 组成 1 个 NZ frag，内部存 D/64=${dimPairs} 组 × (16 tokens × 2 奇偶 E8M0) = ${fragBytes} B`,
    }
  }

  if (part.id === 'k_scale') {
    return {
      scopeLabel: `ND 4D 固定 HND [H=${spec.heads}, N=${spec.tokenSlots}, 1] (FP32)`,
      innerTotalBytes: totalBytes,
      totalBytes,
      cells: buildCompactSeries(
        spec.heads,
        h => ({
          id: `kd-h-${h}`,
          title: `head ${h}`,
          sub: `token 0–${spec.tokenSlots - 1} (${formatByteSize(headBytes)})`,
          offsetLabel: h === 0 ? '+0 B' : `+${formatByteSize(h * headBytes)}`,
        }),
        `${Math.max(0, spec.heads - 3)} 头`,
      ),
      footerText: `固定 HND (忽略外层 NHD), head_stride=${formatByteSize(headBytes)}, token_stride=4 B, total=${formatByteSize(totalBytes)}`,
      footerTip:
        'attention_int8_gqa.py::qfa_int8_packet_shapes_and_dtypes &\n' +
        'mooncake/base_worker.py::_get_transfer_block_shape：\n' +
        `FP32 K_descale 物理形状固定为 [B, H=${spec.heads}, N=${spec.tokenSlots}, 1]（HND），每 (head, token) 4 B，即使外层池设为 LBNHC / BLNHC 也不改为 NHD`,
    }
  }

  if (part.id === 'v_scale_mxfp') {
    const headDim = part.rowBytes * 32
    const dimFrags = Math.max(1, Math.floor(headDim / 16))
    const tokPairs = Math.max(1, Math.floor(spec.tokenSlots / 64))
    const fragBytes = Math.round(headBytes / dimFrags)
    return {
      scopeLabel: `PA_NZ 6D [H=${spec.heads}, D/16=${dimFrags}, N/64=${tokPairs}, 16, 2]`,
      nzVisualKind: 'v_scale_6d',
      outerHeadStrip,
      innerTotalBytes: dimFrags * fragBytes,
      totalBytes,
      cells: buildCompactSeries(
        dimFrags,
        f => ({
          id: `vs-${f}`,
          title: `frag ${f}`,
          sub: `dim ${f * 16}–${Math.min(headDim - 1, f * 16 + 15)}`,
          offsetLabel: f === 0 ? '+0 B' : `+${formatByteSize(f * fragBytes)}`,
        }),
        `${dimFrags - 3} 段`,
      ),
      footerText: `沿 token 每 32 token 1 B E8M0 (末尾 2=奇偶组), frag=${fragBytes} B, head=${formatByteSize(headBytes)}, total=${formatByteSize(totalBytes)}`,
      footerTip:
        `attention_c8_mxfp.py::mxfp_v_scale_cache_shape & mxfp_v_scale.py::MXFPVScale.bind：\n` +
        `由层权重静态 per-channel E8M0（layer.v_cache_scale）广播预填进第 4 段 KV Cache；单头内每 16 维组成 1 个 NZ frag，内部存 N/64=${tokPairs} 组 × (16 dims × 2 奇偶 E8M0) = ${fragBytes} B`,
    }
  }
  return null
}

function buildTokenInterleavedDetailModel(spec: SpecViewDetail, part: ComponentPart): PartDetailModel {
  const partIdx = spec.parts.findIndex(p => p.id === part.id)
  const rowOffset = partIdx > 0 ? spec.parts.slice(0, partIdx).reduce((s, p) => s + p.rowBytes, 0) : 0
  const rowTotal = spec.parts.reduce((s, p) => s + p.rowBytes, 0)

  if (part.id === 'scale' && part.rowBytes === 16) {
    return {
      scopeLabel: '单 token 内 4 个 128-dim tile scale',
      innerTotalBytes: 16,
      totalBytes: 16,
      cells: [0, 1, 2, 3].map(t => ({
        id: `sc-${t}`,
        title: `tile ${t}`,
        sub: `dim ${t * 128}–${t * 128 + 127}`,
        offsetLabel: `+${t * 4} B (FP32)`,
      })),
      footerText: `4 × FP32 = 16 B/token, 行内 +${rowOffset} B, row_stride=${rowTotal} B`,
      footerTip:
        'vllm_ascend/hisparse/c8.py::pack_c8_components\n每个 token 的 512 维 NoPE 分为 4 个 128 维 tile，对应 4 个连续 FP32 scale（共 16 B）',
    }
  }

  if (part.id === 'nope' && part.rowBytes === 256) {
    return {
      scopeLabel: '单 token 内 4 组 128-dim INT4 打包（2×4-bit/B）',
      innerTotalBytes: 256,
      totalBytes: 256,
      cells: [0, 1, 2, 3].map(t => ({
        id: `tq-${t}`,
        title: `group ${t}`,
        sub: `dim ${t * 128}–${t * 128 + 127}`,
        offsetLabel: `+${t * 64} B (64 B)`,
      })),
      footerText: `512 dim × 4 bit = 256 B/token (2×INT4/B), row_stride=${rowTotal} B`,
      footerTip:
        'vllm_ascend/attention/utils.py::get_tq_fused_slot_bytes\n512 维 NoPE 每 2 个 4-bit 打包进 1 字节，共 256 B，与行尾 2 B FP16 scale 配对',
    }
  }

  if (part.id === 'scale' && part.rowBytes === 2) {
    return {
      scopeLabel: '单 token 共享 1 个 FP16 scale（2 B）',
      innerTotalBytes: 2,
      totalBytes: 2,
      cells: [{ id: 'tq-sc-0', title: 'FP16 scale', sub: 'dim 0–511', offsetLabel: `行内 +${rowOffset} B (2 B)` }],
      footerText: `1 × FP16 = 2 B/token, 行内 +${rowOffset} B, row_stride=${rowTotal} B`,
      footerTip:
        'vllm_ascend/attention/utils.py::get_tq_fused_slot_bytes\n每个 token 行尾仅 1 个 FP16 scale（2 B），供全 512 维 INT4 NoPE 反量化使用',
    }
  }

  const isNope = part.id === 'nope'
  const totalDims = isNope ? 512 : 64
  const is8BitNope = isNope && part.rowBytes === 512
  const dimsPerChunk = Math.max(1, Math.round(totalDims / 4))
  const bytesPerChunk = Math.max(1, Math.round(part.rowBytes / 4))
  return {
    scopeLabel: `单 token 内连续 ${totalDims} 维（${part.dtypeLabel}）`,
    innerTotalBytes: 4 * bytesPerChunk,
    totalBytes: 4 * bytesPerChunk,
    cells: [0, 1, 2, 3].map(t => ({
      id: `tk-${t}`,
      title: is8BitNope ? `tile ${t}` : `dim ${t * dimsPerChunk}–${(t + 1) * dimsPerChunk - 1}`,
      sub: is8BitNope ? `dim ${t * dimsPerChunk}–${(t + 1) * dimsPerChunk - 1}` : `${bytesPerChunk} B`,
      offsetLabel: `+${t * bytesPerChunk} B`,
    })),
    footerText: `单 token 连续 ${part.rowBytes} B, 行内 +${rowOffset} B, 跨 token 步长 row_stride=${rowTotal} B`,
    footerTip: `${part.tip}\ntoken_interleaved 下相邻 token 同组件间距为整行宽 row_stride = ${rowTotal} B。`,
  }
}

function buildMultiHeadDetailModel(
  spec: SpecViewDetail,
  part: ComponentPart,
  innerOrderTag: 'HND' | 'NHD' | 'Head-Split',
): PartDetailModel {
  if (spec.tokenSlots === 1) {
    const total = spec.heads * part.rowBytes
    return {
      scopeLabel: `O(1) 连续头切片（${spec.heads} 本地头）`,
      innerTotalBytes: total,
      totalBytes: total,
      cells: buildCompactSeries(
        spec.heads,
        h => ({
          id: `h-${h}`,
          title: `head ${h}`,
          sub: formatByteSize(part.rowBytes),
          offsetLabel: h === 0 ? '+0 B' : `+${formatByteSize(h * part.rowBytes)}`,
        }),
        `${Math.max(0, spec.heads - 3)} 头`,
      ),
      footerText: `head_stride=${formatByteSize(part.rowBytes)}, total=${formatByteSize(total)}`,
      footerTip: `${part.label} 为 O(1) 定长状态，按本地头连续排布，每头 ${formatByteSize(part.rowBytes)}`,
    }
  }

  const isHnd = innerOrderTag === 'HND'
  const outerCount = isHnd ? spec.heads : spec.tokenSlots
  const innerLabel = isHnd ? `token 0–${spec.tokenSlots - 1}` : `head 0–${spec.heads - 1}`
  const unitBytes = isHnd ? spec.tokenSlots * part.rowBytes : spec.heads * part.rowBytes
  const total = outerCount * unitBytes
  const prefix = isHnd ? 'head' : 'token'
  return {
    scopeLabel: `${innerOrderTag} 连续切片（${spec.heads} 头 × ${spec.tokenSlots} 槽）`,
    innerTotalBytes: total,
    totalBytes: total,
    cells: buildCompactSeries(
      outerCount,
      i => ({
        id: `mh-${i}`,
        title: `${prefix} ${i}`,
        sub: innerLabel,
        offsetLabel: i === 0 ? '+0 B' : `+${formatByteSize(i * unitBytes)}`,
      }),
      `${Math.max(0, outerCount - 3)} 项`,
    ),
    footerText: `unit_stride=${formatByteSize(unitBytes)}, total=${formatByteSize(total)}`,
    footerTip: `${part.label} 页内按 ${innerOrderTag} 连续排布：每个 ${prefix} 占 ${formatByteSize(unitBytes)}`,
  }
}

function buildStandardTokenDetailModel(spec: SpecViewDetail, part: ComponentPart): PartDetailModel {
  const n = spec.tokenSlots
  const total = n * part.rowBytes
  const partIdx = spec.parts.findIndex(p => p.id === part.id)
  const pageOffset = partIdx > 0 ? spec.parts.slice(0, partIdx).reduce((s, p) => s + p.pageBytes, 0) : 0
  const baseNote = spec.contiguousComponents
    ? `${part.id}_base, `
    : spec.activePacking === 'page_local' && partIdx > 0
      ? `page_offset=${formatByteSize(pageOffset)} (align ${spec.scaleAlignmentBytes} B), `
      : ''

  const isIndexerC4Key = spec.contentBytes === 68 && part.id === 'key' && part.rowBytes === 64
  const isIndexerC4Scale = spec.contentBytes === 68 && part.id === 'scale' && part.rowBytes === 4

  if (isIndexerC4Key) {
    return {
      scopeLabel: `${n} 个连续 token 槽（FP4x2 uint8, 64 B/token）`,
      innerTotalBytes: total,
      totalBytes: total,
      cells: buildCompactSeries(
        n,
        i => ({
          id: `t-${i}`,
          title: `token ${i}`,
          sub: '64 B (FP4x2)',
          offsetLabel: i === 0 ? '+0 B' : `+${formatByteSize(i * 64)}`,
        }),
        `${n - 3} token`,
      ),
      footerText: `${baseNote}FP4x2 uint8 (128 维 / 2), token_stride=64 B, total=${formatByteSize(total)}`,
      footerTip: `${part.tip}\n每相邻两个 token 步长恒为 64 B（每字节打包 2 个 4-bit FP4 值），零间隙连续存放。`,
    }
  }

  if (isIndexerC4Scale) {
    return {
      scopeLabel: `${n} 个连续 token 槽（4×E8M0 [2, 2], 4 B/token）`,
      innerTotalBytes: total,
      totalBytes: total,
      cells: buildCompactSeries(
        n,
        i => ({
          id: `t-${i}`,
          title: `token ${i}`,
          sub: '4×E8M0 [2, 2] (4 B)',
          offsetLabel: i === 0 ? '+0 B' : `+${formatByteSize(i * 4)}`,
        }),
        `${n - 3} token`,
      ),
      footerText: `${baseNote}4×E8M0 [..., 2, 2] (每 32 维 1 B), token_stride=4 B, total=${formatByteSize(total)}`,
      footerTip: `${part.tip}\n每相邻两个 token 步长恒为 4 B（4 个 E8M0 字节按 [2, 2] 视角排布），零间隙连续存放。`,
    }
  }

  return {
    scopeLabel: `${n} 个连续 token 槽（${part.dtypeLabel}）`,
    innerTotalBytes: total,
    totalBytes: total,
    cells: buildCompactSeries(
      n,
      i => ({
        id: `t-${i}`,
        title: `token ${i}`,
        sub: `${part.rowBytes} B`,
        offsetLabel: i === 0 ? '+0 B' : `+${formatByteSize(i * part.rowBytes)}`,
      }),
      `${n - 3} token`,
    ),
    footerText: `${baseNote}token_stride=${part.rowBytes} B, total=${formatByteSize(total)}`,
    footerTip: `${part.tip}\n每相邻两个 token 步长恒为 ${part.rowBytes} B，零间隙连续存放。`,
  }
}

function buildPartDetailModel(
  spec: SpecViewDetail,
  part: ComponentPart,
  innerOrderTag: 'HND' | 'NHD' | 'Head-Split',
): PartDetailModel {
  const nz = buildNzDetailModel(spec, part)
  if (nz) return nz
  if (spec.activePacking === 'token_interleaved') return buildTokenInterleavedDetailModel(spec, part)
  if (spec.heads > 1) return buildMultiHeadDetailModel(spec, part, innerOrderTag)
  return buildStandardTokenDetailModel(spec, part)
}

/**
 * Business-side hard invariant: every optical zoom edge MUST conserve bytes (`sourceBytes === targetBytes`),
 * and multi-head PA_NZ inner fractal breakdown MUST conserve bytes against its outer head cell.
 */
export function assertOpticalZoomConservation(
  edges: readonly OpticalZoomEdge[],
  partDetail: PartDetailModel | null = null,
): void {
  for (const edge of edges) {
    if (edge.sourceBytes !== edge.targetBytes) {
      throw new Error(
        `Optical zoom byte conservation violated [${edge.stage} / ${edge.id}]: ` +
          `${edge.fromLabel} (${edge.sourceBytes} B) !== ${edge.toLabel} (${edge.targetBytes} B)`,
      )
    }
  }
  if (partDetail?.outerHeadStrip) {
    if (partDetail.outerHeadStrip.totalBytes !== partDetail.totalBytes) {
      throw new Error(
        `PA_NZ outer head strip byte mismatch: ${partDetail.outerHeadStrip.totalBytes} B !== ${partDetail.totalBytes} B`,
      )
    }
    if (partDetail.innerTotalBytes !== partDetail.outerHeadStrip.headBytes) {
      throw new Error(
        `PA_NZ inner head byte mismatch: ${partDetail.innerTotalBytes} B !== ${partDetail.outerHeadStrip.headBytes} B`,
      )
    }
  }
}

function computeComponentBoxBytes(spec: SpecViewDetail): number {
  if (spec.activePacking === 'token_interleaved') {
    const rowSum = spec.parts.reduce((sum, p) => sum + p.rowBytes, 0)
    return spec.heads * spec.tokenSlots * rowSum
  }
  return spec.parts.reduce((sum, p) => sum + p.pageBytes, 0)
}

function buildUnifiedPoolZoomEdges(args: {
  anatomy: MemoryAnatomyView
  selectedPhysId: number
  showComponentZoom: boolean
  revision: string
  anchorPrefix: string
}): OpticalZoomEdge[] {
  const { anatomy, selectedPhysId, showComponentZoom, revision, anchorPrefix } = args
  const sv = anatomy.activeSpecView
  const subCount = Math.max(1, anatomy.subBlocksPerLogicalPage)
  const isBlockOuter = anatomy.activeLayout.isBlockOutermost
  const slabColor = !isBlockOuter && sv ? sv.color : anatomy.inspectedGroupColor
  const unitSourceBytes = isBlockOuter
    ? anatomy.strideBytes
    : subCount * (sv?.pageBytes ?? anatomy.layoutBlockStrideBytes)
  const unitTargetBytes = isBlockOuter
    ? anatomy.slabSegments.reduce((sum, s) => sum + s.bytes, 0)
    : !anatomy.activeLayout.isBlockCompact
      ? anatomy.layoutHeadCount * Math.round(unitSourceBytes / Math.max(1, anatomy.layoutHeadCount))
      : anatomy.kernelBlocks.reduce((sum, kb) => sum + kb.layerKernelBytes, 0)

  const edges: OpticalZoomEdge[] = [
    {
      id: `slab-zoom-${revision}`,
      stage: 'pool_to_slab',
      fromAnchor: `${anchorPrefix}slab-${selectedPhysId}`,
      toAnchor: 'slab-zoom-box',
      fromLabel: `${anatomy.isPackedSlab ? 'Slab' : 'Block'} #${selectedPhysId}`,
      toLabel: 'SlabZoomBox',
      sourceBytes: unitSourceBytes,
      targetBytes: unitTargetBytes,
      color: slabColor,
    },
  ]

  if (showComponentZoom && sv) {
    const anchorLayerSeg = isBlockOuter
      ? anatomy.slabSegments.find(s => s.isZoomAnchor && s.specId === sv.id)
      : null
    const compSourceBytes = isBlockOuter ? (anchorLayerSeg?.bytes ?? -1) : sv.pageBytes
    edges.push({
      id: `comp-zoom-${revision}`,
      stage: 'slab_to_component',
      fromAnchor: 'comp-zoom-src',
      toAnchor: 'comp-zoom-box',
      fromLabel: isBlockOuter ? `${sv.label} layer 0` : `${sv.label} Kernel Block`,
      toLabel: `ComponentZoomBox (${sv.activePacking})`,
      sourceBytes: compSourceBytes,
      targetBytes: computeComponentBoxBytes(sv),
      color: sv.color,
    })
  }
  return edges
}

export function buildOpticalZoomPlan(args: {
  anatomy: MemoryAnatomyView
  selectedPhysId: number | null
  showComponentZoom: boolean
  activePart: ComponentPart | null
  revision: string
  anchorPrefix?: string
}): { edges: OpticalZoomEdge[]; partDetail: PartDetailModel | null } {
  const { anatomy, selectedPhysId, showComponentZoom, activePart, revision, anchorPrefix = '' } = args
  if (selectedPhysId === null) return { edges: [], partDetail: null }

  const sv = anatomy.activeSpecView
  const subCount = Math.max(1, anatomy.subBlocksPerLogicalPage)
  const edges: OpticalZoomEdge[] =
    anatomy.isSplitComponentPlanes && sv && sv.parts.length >= 2
      ? sv.parts.map((part, pIdx) => ({
          id: `slab-zoom-p${pIdx}-${revision}`,
          stage: 'pool_to_slab',
          fromAnchor:
            pIdx === 0 ? `${anchorPrefix}slab-${selectedPhysId}` : `${anchorPrefix}slab-p${pIdx}-${selectedPhysId}`,
          toAnchor: `slab-zoom-p${pIdx}`,
          fromLabel: `${part.label} Block #${selectedPhysId}`,
          toLabel: `${part.label} Kernel Blocks (${anatomy.kernelBlocks.length})`,
          sourceBytes: subCount * part.pageBytes,
          targetBytes: anatomy.kernelBlocks.length * part.pageBytes,
          color: part.color,
        }))
      : buildUnifiedPoolZoomEdges({ anatomy, selectedPhysId, showComponentZoom, revision, anchorPrefix })

  let partDetail: PartDetailModel | null = null
  if (activePart && sv) {
    partDetail = buildPartDetailModel(sv, activePart, anatomy.effectiveInnerOrderTag)
    const partSourceBytes =
      !anatomy.isSplitComponentPlanes && sv.activePacking === 'token_interleaved'
        ? activePart.rowBytes
        : activePart.pageBytes
    edges.push({
      id: `part-zoom-${revision}`,
      stage: 'component_to_detail',
      fromAnchor: 'part-zoom-src',
      toAnchor: 'part-zoom-box',
      fromLabel: `${activePart.label} cell`,
      toLabel: `PartDetailZoomBox (${partDetail.scopeLabel})`,
      sourceBytes: partSourceBytes,
      targetBytes: partDetail.totalBytes,
      color: activePart.color,
    })
  }

  assertOpticalZoomConservation(edges, partDetail)
  return { edges, partDetail }
}
