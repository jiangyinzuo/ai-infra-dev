import { Fragment, useState } from 'react'
import { formatByteSize } from '../../features/kv-manager/kvManagerModel.ts'
import type { MemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import { StaticScaleWeightBox } from './ComponentZoomBox.tsx'
import { FormulaTip } from '../common/FormulaTip.tsx'
import kvShared from '../../styles/kvShared.module.css'
import styles from './SlabZoomBox.module.css'

interface Props {
  anatomy: MemoryAnatomyView
  componentZoomOpen: boolean
  activePartId: string | null
  sideBadge?: 'Prefill' | 'Decode' | null
  onSelectKernelBlockSize: (size: number) => void
  onClickSpecTarget: (specId: string) => void
  onClickSplitPart: (partId: string) => void
}

function InnerOrderMicroStrip({
  orderTag,
  cacheMode,
  headCount,
  headStart,
  tokenSlots,
  accent,
}: {
  orderTag: 'HND' | 'NHD' | 'Head-Split'
  cacheMode: 'PA_NZ' | 'PA_BSND' | 'PA_BNSD' | 'ND' | undefined
  headCount: number
  headStart: number
  tokenSlots: number
  accent: string
}) {
  if (headCount <= 1) return null
  if (cacheMode === 'PA_NZ') {
    return (
      <div
        className={styles.microMatrix}
        title={`PA_NZ 块内固定 H 外层：每头按 [D/32, N=${tokenSlots}, 32] 分形切块（不受外层 NHD 影响）`}
      >
        {Array.from({ length: Math.min(headCount, 2) }, (_, h) => (
          <div key={h} className={styles.microRow}>
            <span className={styles.microAxis}>head {headStart + h}</span>
            <div className={styles.microBand} style={{ background: `color-mix(in srgb, ${accent} ${24 + h * 16}%, white)` }}>
              [D/32, N={tokenSlots}, 32]
            </div>
          </div>
        ))}
      </div>
    )
  }
  const sampleCount = Math.min(headCount, 3)
  if (orderTag === 'NHD') {
    return (
      <div
        className={styles.microMatrix}
        title={`NHD（Token 优先）：每行 1 个 Token 连续存 head ${headStart}..${headStart + headCount - 1}`}
      >
        <div className={styles.microRow}>
          <span className={styles.microAxis}>token 0</span>
          <div className={styles.microCells} style={{ gridTemplateColumns: `repeat(${sampleCount}, 1fr)` }}>
            {Array.from({ length: sampleCount }, (_, h) => (
              <i key={h} style={{ background: `color-mix(in srgb, ${accent} ${22 + h * 14}%, white)` }}>
                head {headStart + h}
              </i>
            ))}
          </div>
        </div>
        <div className={styles.microRow}>
          <span className={styles.microAxis}>token 1</span>
          <div className={styles.microCells} style={{ gridTemplateColumns: `repeat(${sampleCount}, 1fr)` }}>
            {Array.from({ length: sampleCount }, (_, h) => (
              <i key={h} style={{ background: `color-mix(in srgb, ${accent} ${22 + h * 14}%, white)` }}>
                head {headStart + h}
              </i>
            ))}
          </div>
        </div>
      </div>
    )
  }
  return (
    <div className={styles.microMatrix} title={`HND（Head 优先）：每行 1 个 Head 连续存 token 0..${tokenSlots - 1}`}>
      {Array.from({ length: Math.min(headCount, 2) }, (_, h) => (
        <div key={h} className={styles.microRow}>
          <span className={styles.microAxis}>head {headStart + h}</span>
          <div className={styles.microBand} style={{ background: `color-mix(in srgb, ${accent} ${24 + h * 16}%, white)` }}>
            token 0..{tokenSlots - 1}
          </div>
        </div>
      ))}
    </div>
  )
}

function SlabBandRow({
  seg,
  idx,
  isLast,
  clickable,
  isActiveTarget,
  isNeutral,
  isMultiSpec,
  anatomy,
  onClickSpecTarget,
}: {
  seg: MemoryAnatomyView['slabSegments'][number]
  idx: number
  isLast: boolean
  clickable: boolean
  isActiveTarget: boolean
  isNeutral: boolean
  isMultiSpec: boolean
  anatomy: MemoryAnatomyView
  onClickSpecTarget: (specId: string) => void
}) {
  if (seg.isCollapsedTail) {
    return (
      <div
        className={`${styles.layerBandTail}${clickable ? ` ${styles.layerBandClickable}` : ''}`}
        style={{ borderBottom: isLast ? 'none' : `1px solid color-mix(in srgb, ${seg.color} 45%, white)` }}
        title={seg.detail}
        onClick={() => clickable && seg.specId && onClickSpecTarget(seg.specId)}
      >
        <span>··· {seg.label} ···</span>
        <span>{formatByteSize(seg.bytes)}</span>
      </div>
    )
  }

  const rowBg = seg.isPad
    ? undefined
    : isActiveTarget
      ? `color-mix(in srgb, ${seg.color} 15%, white)`
      : idx % 2 === 1
        ? `color-mix(in srgb, ${seg.color} 8%, white)`
        : '#ffffff'

  return (
    <div
      data-wt-anchor={isActiveTarget ? 'comp-zoom-src' : undefined}
      className={`${styles.layerBand}${seg.isPad ? ` ${styles.layerBandPad}` : ''}${
        clickable ? ` ${styles.layerBandClickable}` : ''
      }${isActiveTarget ? ` ${styles.layerBandActive}` : ''}`}
      style={{
        borderBottom: isLast ? 'none' : `1px solid color-mix(in srgb, ${seg.color} 45%, white)`,
        ...(rowBg ? { background: rowBg } : {}),
      }}
      title={seg.detail}
      onClick={() => clickable && seg.specId && onClickSpecTarget(seg.specId)}
    >
      <div className={styles.layerBandLeft}>
        <b style={{ color: seg.isPad ? '#64748b' : seg.color }}>{seg.label}</b>
        {seg.contentBytes !== null && <span>C={seg.contentBytes} B</span>}
        <span>{formatByteSize(seg.bytes)}</span>
      </div>
      {!seg.isPad &&
        !isNeutral &&
        (isMultiSpec && seg.offsetBytes !== null ? (
          <span className={styles.offsetTag}>offset={formatByteSize(seg.offsetBytes)}</span>
        ) : (
          <InnerOrderMicroStrip
            orderTag={anatomy.effectiveInnerOrderTag}
            cacheMode={anatomy.activeSpecView?.cacheMode}
            headCount={anatomy.layoutHeadCount}
            headStart={anatomy.kvHeadStart}
            tokenSlots={anatomy.layoutTokenSlots}
            accent={seg.color}
          />
        ))}
    </div>
  )
}

function BlockOuterBands({
  anatomy,
  componentZoomOpen,
  isNeutral,
  accent,
  onClickSpecTarget,
}: {
  anatomy: MemoryAnatomyView
  componentZoomOpen: boolean
  isNeutral: boolean
  accent: string
  onClickSpecTarget: (specId: string) => void
}) {
  const { slabSegments, activeSpecId, specViews } = anatomy
  const isMultiSpec = specViews.length > 1
  const [clickedSegId, setClickedSegId] = useState<string | null>(null)
  const activeSegId =
    clickedSegId !== null &&
    slabSegments.some(s => s.id === clickedSegId && !s.isCollapsedTail && s.specId === activeSpecId)
      ? clickedSegId
      : (slabSegments.find(s => s.isZoomAnchor && s.specId === activeSpecId)?.id ?? null)

  return (
    <div
      data-wt-anchor="slab-zoom-box"
      className={`${styles.slabStack}${isNeutral ? ` ${styles.slabRectNeutral}` : ''}`}
      style={{ borderColor: accent }}
    >
      {slabSegments.map((seg, idx) => {
        const clickable = !seg.isPad && !isNeutral && seg.specId !== null
        const isActiveTarget = clickable && !seg.isCollapsedTail && componentZoomOpen && seg.id === activeSegId

        return (
          <SlabBandRow
            key={seg.id}
            seg={seg}
            idx={idx}
            isLast={idx === slabSegments.length - 1}
            clickable={clickable}
            isActiveTarget={isActiveTarget}
            isNeutral={isNeutral}
            isMultiSpec={isMultiSpec}
            anatomy={anatomy}
            onClickSpecTarget={specId => {
              const targetAnchorId = seg.isCollapsedTail
                ? (slabSegments.find(s => s.isZoomAnchor && s.specId === specId)?.id ?? null)
                : seg.id
              if (componentZoomOpen && seg.specId === activeSpecId && targetAnchorId !== activeSegId) {
                setClickedSegId(targetAnchorId)
              } else {
                setClickedSegId(targetAnchorId)
                onClickSpecTarget(specId)
              }
            }}
          />
        )
      })}
    </div>
  )
}

function SplitPlanesBody({
  anatomy,
  isNeutral,
  activePartId,
  onClickSplitPart,
}: {
  anatomy: MemoryAnatomyView
  isNeutral: boolean
  activePartId: string | null
  onClickSplitPart: (partId: string) => void
}) {
  const [clickedKbIdx, setClickedKbIdx] = useState<number>(0)
  const spec = anatomy.activeSpecView
  if (!spec || spec.parts.length < 2) return null

  const blocks = anatomy.kernelBlocks
  const cols = blocks.length <= 1 ? 1 : 2
  const shownKb = blocks.slice(0, 16)
  const hiddenKb = Math.max(0, blocks.length - shownKb.length)
  const kbRows = Math.ceil(shownKb.length / cols)
  const activeKbIdx = clickedKbIdx < shownKb.length ? clickedKbIdx : 0
  const subCount = Math.max(1, anatomy.subBlocksPerLogicalPage)

  return (
    <div className={styles.splitPlanesStack}>
      {spec.parts.map((part, pIdx) => {
        const cutLine = `1px ${isNeutral ? 'dashed' : 'solid'} color-mix(in srgb, ${part.color} 42%, white)`
        const blockBytes = part.pageBytes * subCount
        return (
          <div key={part.id} className={styles.splitPlaneSection}>
            <div className={styles.splitPlaneHead}>
              <b style={{ color: part.color }}>{part.label}</b>
              <span>
                {part.id}_base, {formatByteSize(blockBytes)} ({part.dtypeLabel})
              </span>
            </div>
            <div
              data-wt-anchor={`slab-zoom-p${pIdx}`}
              className={`${styles.slabRect}${isNeutral ? ` ${styles.slabRectNeutral}` : ''}`}
              style={{ borderColor: part.color, gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
            >
              {shownKb.map((kb, idx) => {
                const colIdx = idx % cols
                const rowIdx = Math.floor(idx / cols)
                const isPartAnchor = !isNeutral && activePartId === part.id && idx === activeKbIdx
                return (
                  <div
                    key={`${part.id}-${kb.kernelBlockId}`}
                    data-wt-anchor={isPartAnchor ? 'part-zoom-src' : undefined}
                    className={`${styles.sliceCompact}${!isNeutral ? ` ${styles.sliceClickable}` : ''}${
                      isPartAnchor ? ` ${styles.sliceActive}` : ''
                    }`}
                    style={{
                      borderRight: colIdx === cols - 1 ? 'none' : cutLine,
                      borderBottom: rowIdx === kbRows - 1 && hiddenKb === 0 ? 'none' : cutLine,
                      background: isPartAnchor
                        ? `color-mix(in srgb, ${part.color} 18%, white)`
                        : (rowIdx + colIdx) % 2 === 1
                          ? `color-mix(in srgb, ${part.color} 8%, white)`
                          : '#ffffff',
                    }}
                    title={`${part.label} Kernel Block #${kb.kernelBlockId}（${kb.tokenSpanLabel}, ${formatByteSize(part.pageBytes)}）`}
                    onClick={() => {
                      if (isNeutral) return
                      if (activePartId === part.id && idx !== activeKbIdx) {
                        setClickedKbIdx(idx)
                      } else {
                        setClickedKbIdx(idx)
                        onClickSplitPart(part.id)
                      }
                    }}
                  >
                    <div className={styles.sliceTop}>
                      <b>Kernel Block #{kb.kernelBlockId}</b>
                    </div>
                    <span className={styles.sliceSub}>
                      {kb.tokenSpanLabel}, {formatByteSize(part.pageBytes)}
                    </span>
                  </div>
                )
              })}
              {hiddenKb > 0 && <div className={styles.moreRow}>··· 其余 {hiddenKb} 个 Kernel Block ···</div>}
            </div>
          </div>
        )
      })}
      {spec.staticWeightScale && <StaticScaleWeightBox scale={spec.staticWeightScale} />}
    </div>
  )
}

function ZoomBody({
  anatomy,
  componentZoomOpen,
  activePartId,
  onClickSpecTarget,
  onClickSplitPart,
}: {
  anatomy: MemoryAnatomyView
  componentZoomOpen: boolean
  activePartId: string | null
  onClickSpecTarget: (specId: string) => void
  onClickSplitPart: (partId: string) => void
}) {
  const [clickedKbIdx, setClickedKbIdx] = useState<number>(0)
  const { activeLayout, activeSpecId, activeSpecView } = anatomy
  const accent = activeSpecView?.color ?? anatomy.inspectedGroupColor
  const blocks = anatomy.kernelBlocks
  const isNeutral = anatomy.inspectedBlockState === 'null' || anatomy.inspectedBlockState === 'free'
  const isBlockOuter = activeLayout.isBlockOutermost

  if (!activeLayout.isBlockCompact) {
    const headSplitCount = Math.min(anatomy.layoutHeadCount, 4)
    return (
      <div
        data-wt-anchor="slab-zoom-box"
        className={`${styles.slabRect}${isNeutral ? ` ${styles.slabRectNeutral}` : ''}`}
        style={{ borderColor: accent, gridTemplateColumns: `repeat(${headSplitCount}, minmax(0, 1fr))` }}
      >
        {Array.from({ length: headSplitCount }, (_, h) => (
          <div
            key={`hs-${h}`}
            className={styles.slice}
            style={{
              borderRight:
                h === headSplitCount - 1 ? 'none' : `1px dashed color-mix(in srgb, ${accent} 55%, white)`,
              background: h % 2 === 1 ? `color-mix(in srgb, ${accent} 9%, white)` : '#ffffff',
            }}
          >
            <div className={styles.sliceTop}>
              <b>
                head {anatomy.kvHeadStart + h}
                {h === headSplitCount - 1 && anatomy.layoutHeadCount > headSplitCount
                  ? `..${anatomy.kvHeadStart + anatomy.layoutHeadCount - 1}`
                  : ''}
              </b>
            </div>
            <span className={styles.sliceSub}>
              {isBlockOuter
                ? `layer ${anatomy.stageLayerStart}..${anatomy.stageLayerStart + anatomy.layoutLayerCount - 1}, `
                : ''}
              token 0–{anatomy.layoutTokenSlots - 1}
            </span>
            <span className={styles.splitWarn}>跨 Head 不连续</span>
          </div>
        ))}
      </div>
    )
  }

  if (isBlockOuter) {
    return (
      <BlockOuterBands
        anatomy={anatomy}
        componentZoomOpen={componentZoomOpen}
        isNeutral={isNeutral}
        accent={anatomy.inspectedGroupColor}
        onClickSpecTarget={onClickSpecTarget}
      />
    )
  }

  if (anatomy.isSplitComponentPlanes) {
    return (
      <SplitPlanesBody
        anatomy={anatomy}
        isNeutral={isNeutral}
        activePartId={activePartId}
        onClickSplitPart={onClickSplitPart}
      />
    )
  }

  const cols = blocks.length <= 1 ? 1 : 2
  const shownKb = blocks.slice(0, 16)
  const hiddenKb = Math.max(0, blocks.length - shownKb.length)
  const kbRows = Math.ceil(shownKb.length / cols)
  const cutLine = `1px ${isNeutral ? 'dashed' : 'solid'} color-mix(in srgb, ${accent} 48%, white)`
  const canInspectComp = !isNeutral && activeSpecId !== null
  const activeKbIdx = clickedKbIdx < shownKb.length ? clickedKbIdx : 0

  return (
    <div
      data-wt-anchor="slab-zoom-box"
      className={`${styles.slabRect}${isNeutral ? ` ${styles.slabRectNeutral}` : ''}`}
      style={{ borderColor: accent, gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
    >
      {shownKb.map((kb, idx) => {
        const colIdx = idx % cols
        const rowIdx = Math.floor(idx / cols)
        const isCompAnchor = canInspectComp && componentZoomOpen && idx === activeKbIdx
        return (
          <div
            key={`${kb.kernelBlockId}-${kb.parentPageSlot ?? 's'}`}
            data-wt-anchor={isCompAnchor ? 'comp-zoom-src' : undefined}
            className={`${styles.slice}${canInspectComp ? ` ${styles.sliceClickable}` : ''}${
              isCompAnchor ? ` ${styles.sliceActive}` : ''
            }`}
            style={{
              borderRight: colIdx === cols - 1 ? 'none' : cutLine,
              borderBottom: rowIdx === kbRows - 1 && hiddenKb === 0 ? 'none' : cutLine,
              background: isCompAnchor
                ? `color-mix(in srgb, ${accent} 13%, white)`
                : (rowIdx + colIdx) % 2 === 1
                  ? `color-mix(in srgb, ${accent} 8%, white)`
                  : '#ffffff',
            }}
            title={`Kernel Block #${kb.kernelBlockId}（${kb.tokenSpanLabel}, 单层 ${formatByteSize(kb.layerKernelBytes)}）`}
            onClick={() => {
              if (!canInspectComp || !activeSpecId) return
              if (componentZoomOpen && idx !== activeKbIdx) {
                setClickedKbIdx(idx)
              } else {
                setClickedKbIdx(idx)
                onClickSpecTarget(activeSpecId)
              }
            }}
          >
            <div className={styles.sliceTop}>
              <b>Kernel Block #{kb.kernelBlockId}</b>
              {kb.parentPageSlot !== null && <em className={styles.slotTag}>Page {kb.parentPageSlot}</em>}
            </div>
            <span className={styles.sliceSub}>
              {kb.tokenSpanLabel}, {formatByteSize(kb.layerKernelBytes)}
            </span>
            {shownKb.length <= 4 && !isNeutral && (
              <InnerOrderMicroStrip
                orderTag={anatomy.effectiveInnerOrderTag}
                cacheMode={activeSpecView?.cacheMode}
                headCount={anatomy.layoutHeadCount}
                headStart={anatomy.kvHeadStart}
                tokenSlots={anatomy.layoutTokenSlots}
                accent={accent}
              />
            )}
          </div>
        )
      })}
      {hiddenKb > 0 && <div className={styles.moreRow}>··· 其余 {hiddenKb} 个 Kernel Block ···</div>}
    </div>
  )
}

function formatSlabStrideFooter(anatomy: MemoryAnatomyView): string {
  const { activeLayout, specViews, activeSpecView } = anatomy
  if (anatomy.isSplitComponentPlanes && activeSpecView && activeSpecView.parts.length >= 2) {
    return activeSpecView.parts.map(p => `${p.label} block_stride=${formatByteSize(p.pageBytes)}`).join(', ')
  }
  if (activeLayout.isBlockOutermost && specViews.length > 1) {
    return `${specViews.map(v => `${v.label.split(' ')[0]} layer_stride=${formatByteSize(v.layerStrideBytes)}`).join(', ')}, block_stride=${formatByteSize(anatomy.layoutBlockStrideBytes)}`
  }
  return `layer_stride=${formatByteSize(anatomy.layoutLayerStrideBytes)}, block_stride=${formatByteSize(anatomy.layoutBlockStrideBytes)}`
}

export function SlabZoomBox({
  anatomy,
  componentZoomOpen,
  activePartId,
  sideBadge = null,
  onSelectKernelBlockSize,
  onClickSpecTarget,
  onClickSplitPart,
}: Props) {
  const { activeLayout, specViews, activeSpecView } = anatomy
  const isBlockOuter = activeLayout.isBlockOutermost
  const isMultiSpec = specViews.length > 1
  const accent = !isBlockOuter && activeSpecView ? activeSpecView.color : anatomy.inspectedGroupColor
  const unitLabel = isBlockOuter ? `Slab #${anatomy.inspectedBlockId}` : `Block #${anatomy.inspectedBlockId}`
  const kernelBlockBytes = activeSpecView?.pageBytes ?? anatomy.layoutBlockStrideBytes
  const unitBytes = isBlockOuter
    ? anatomy.strideBytes
    : kernelBlockBytes * Math.max(1, anatomy.subBlocksPerLogicalPage)
  const isO1State =
    anatomy.inspectedGroupId !== null &&
    (anatomy.inspectedGroupId.startsWith('kda-state') || anatomy.inspectedGroupId === 'kpool-tail')
  const showTokens = !isO1State && anatomy.inspectedBlockState !== 'null' && anatomy.inspectedBlockState !== 'free'
  const unitTokensPrefix = showTokens
    ? anatomy.isPackedSlab
      ? `${anatomy.packedPagesCount}×${anatomy.groupLogicalBlockSize} tokens, `
      : `${anatomy.groupLogicalBlockSize} tokens, `
    : ''
  const strideFooterText = formatSlabStrideFooter(anatomy)

  return (
    <div className={kvShared.zoomWrap} aria-label={`${unitLabel} 放大视图与 5D Layout 切分`}>
      {/* Top Bar: Unit title + tiny kernel_block_size option box */}
      <div className={kvShared.zoomBar}>
        <div className={kvShared.zoomTitle}>
          {sideBadge && (
            <span
              className={`${styles.sideBadge}${
                sideBadge === 'Prefill' ? ` ${styles.sideBadgePrefill}` : ` ${styles.sideBadgeDecode}`
              }`}
            >
              {sideBadge}
            </span>
          )}
          <b style={{ color: accent }}>{unitLabel}</b>
          {!isBlockOuter && isMultiSpec && activeSpecView && (
            <span className={styles.specBadge} style={{ borderColor: activeSpecView.color, color: activeSpecView.color }}>
              {activeSpecView.label}
            </span>
          )}
          <span className={styles.layoutBadge}>{activeLayout.name}</span>
          {activeSpecView && (
            <FormulaTip tip={activeSpecView.cacheModeTip}>
              <span
                className={`${styles.cacheModeBadge}${
                  activeSpecView.cacheMode === 'PA_NZ' ? ` ${styles.cacheModeNz}` : ''
                }`}
              >
                {activeSpecView.cacheMode}
              </span>
            </FormulaTip>
          )}
          {anatomy.isPaNzOverridesInnerOrder && (
            <FormulaTip
              tip={
                `外层 BlockPool 使用 ${activeLayout.name}（NHD），但 PA_NZ 在 get_runtime_shapes_and_dtypes 中执行 del layout，` +
                '单个 packet 内部物理固定为 H 外层 [B, H, D/32, N, 32]'
              }
            >
              <span className={styles.overrideBadge}>块内固定 H 外层</span>
            </FormulaTip>
          )}
          <span className={styles.bytesMeta}>
            {unitTokensPrefix}
            {formatByteSize(unitBytes)}
          </span>
        </div>

        <div className={styles.controls}>
          <FormulaTip tip={anatomy.subBlockLockReason}>
            <label className={styles.selectLabel}>
              <code>kernel_block_size</code>
              <select
                className={styles.select}
                aria-label="选择 kernel_block_size"
                value={anatomy.effectiveKernelBlockSize}
                disabled={anatomy.supportedKernelBlockSizes.length <= 1}
                onChange={e => onSelectKernelBlockSize(Number(e.target.value))}
              >
                {anatomy.supportedKernelBlockSizes.map(size => (
                  <option key={size} value={size}>
                    {size} tokens
                  </option>
                ))}
              </select>
            </label>
          </FormulaTip>
        </div>
      </div>

      {/* Compact 5D Physical Axis Order Trail */}
      <div className={styles.axisTrail} aria-label="5D 物理轴顺序与步长">
        {anatomy.layoutAxes.map((ax, idx) => (
          <Fragment key={ax.axis}>
            {idx > 0 && <span className={styles.axisSep}>→</span>}
            <FormulaTip
              tip={ax.detailTip ?? `${ax.axis} (${ax.name}), ${ax.sizeLabel}\nstride = ${formatByteSize(ax.strideBytes)}`}
            >
              <span
                className={`${styles.axisChip}${ax.sizeLines && ax.sizeLines.length > 1 ? ` ${styles.axisChipMulti}` : ''}`}
                style={{ borderColor: ax.color, color: ax.color }}
              >
                <b>{ax.axis}</b>
                {ax.sizeLines && ax.sizeLines.length > 1 ? (
                  <span className={styles.axisChipLines}>
                    {ax.sizeLines.map(line => (
                      <small key={line}>{line}</small>
                    ))}
                  </span>
                ) : (
                  <small>{ax.sizeLabel.replace(/(\d+)\s+(层|块|头|B)/g, '$1$2')}</small>
                )}
              </span>
            </FormulaTip>
          </Fragment>
        ))}
      </div>

      <ZoomBody
        anatomy={anatomy}
        componentZoomOpen={componentZoomOpen}
        activePartId={activePartId}
        onClickSpecTarget={onClickSpecTarget}
        onClickSplitPart={onClickSplitPart}
      />

      {/* Compact 1-line physical stride + hash footer */}
      <div className={styles.foot}>
        <FormulaTip
          tip={
            anatomy.isSplitComponentPlanes && activeSpecView
              ? `${activeSpecView.viewFormula}\n${activeSpecView.viewNumeric}`
              : `${anatomy.addressFormula}\n${anatomy.addressNumeric}`
          }
        >
          <code className={styles.footStride}>{strideFooterText}</code>
        </FormulaTip>
        {anatomy.inspectedBlockHash && (
          <code
            className={styles.footHash}
            title={
              anatomy.inspectedBlockHashFull
                ? `完整 SHA-256：${anatomy.inspectedBlockHashFull}`
                : anatomy.inspectedBlockHash
            }
          >
            hash={anatomy.inspectedBlockHash}
          </code>
        )}
      </div>
    </div>
  )
}
