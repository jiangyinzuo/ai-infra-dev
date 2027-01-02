import { useState } from 'react'
import type { ComponentPackingId, SpecViewDetail, StaticWeightScaleSpec } from '../../features/kv-manager/kvFormatSpecs.ts'
import { formatByteSize } from '../../features/kv-manager/kvManagerModel.ts'
import { FormulaTip } from '../common/FormulaTip.tsx'
import kvShared from '../../styles/kvShared.module.css'
import styles from './ComponentZoomBox.module.css'

export function StaticScaleWeightBox({ scale }: { scale: StaticWeightScaleSpec }) {
  return (
    <div className={styles.staticWeightRow} aria-label={scale.scopeLabel}>
      <span className={styles.staticWeightTag}>{scale.scopeLabel}</span>
      <FormulaTip tip={scale.tip}>
        <div className={styles.staticWeightCells}>
          {scale.items.map((item, idx) => (
            <div
              key={item.label}
              className={styles.staticWeightCell}
              style={{ borderRight: idx === scale.items.length - 1 ? 'none' : '1px solid #94a3b8' }}
            >
              <b>{item.label}</b>
              <small>{item.bytesLabel}</small>
            </div>
          ))}
        </div>
      </FormulaTip>
    </div>
  )
}

interface Props {
  spec: SpecViewDetail
  activePartId: string | null
  onSelectPacking: (packing: ComponentPackingId) => void
  onClickPart: (partId: string) => void
}

function PageLocalDiagram({
  spec,
  activePartId,
  onClickPart,
}: {
  spec: SpecViewDetail
  activePartId: string | null
  onClickPart: (partId: string) => void
}) {
  const lastSlot = Math.max(0, spec.tokenSlots - 1)
  return (
    <div data-wt-anchor="comp-zoom-box" className={styles.pageStrip} style={{ borderColor: spec.color }}>
      {spec.parts.map((part, idx) => {
        const offsetBytes = spec.parts.slice(0, idx).reduce((s, p) => s + p.pageBytes, 0)
        const tip =
          idx === 0
            ? `${part.tip}\n页内偏移 offset = 0（一个 Kernel Block 即一个 subpage）`
            : `${part.tip}\n页内偏移 offset = ${formatByteSize(offsetBytes)}（对齐 ${spec.scaleAlignmentBytes} B，一个 Kernel Block 即一个 subpage）`
        const isActive = activePartId === part.id
        return (
          <div
            key={part.id}
            data-wt-anchor={isActive ? 'part-zoom-src' : undefined}
            className={`${styles.pageZone} ${styles.partClickable}${isActive ? ` ${styles.partActive}` : ''}`}
            style={{
              borderRight: idx === spec.parts.length - 1 ? 'none' : '1px solid #94a3b8',
              background: `color-mix(in srgb, ${part.color} ${isActive ? '22%' : '10%'}, white)`,
            }}
            onClick={() => onClickPart(part.id)}
          >
            <FormulaTip block tip={tip}>
              <div className={styles.partCellInner}>
                <b style={{ color: part.color }}>{part.label}</b>
                <span className={styles.partSize}>{formatByteSize(part.pageBytes)}</span>
                <span className={styles.partSub}>{part.subBadge ?? `token 0–${lastSlot}`}</span>
                <span className={styles.baseTag}>
                  {spec.parts.length >= 3
                    ? idx === 0
                      ? '+0'
                      : `+${formatByteSize(offsetBytes)}`
                    : idx === 0
                      ? 'base + 0'
                      : `base + ${formatByteSize(offsetBytes)}`}
                </span>
              </div>
            </FormulaTip>
          </div>
        )
      })}
    </div>
  )
}

function TokenInterleavedDiagram({
  spec,
  activePartId,
  onClickPart,
}: {
  spec: SpecViewDetail
  activePartId: string | null
  onClickPart: (partId: string) => void
}) {
  const rowTotal = spec.parts.reduce((sum, p) => sum + p.rowBytes, 0)
  const lastSlot = Math.max(0, spec.tokenSlots - 1)
  const shownRows = spec.tokenSlots <= 3 ? Array.from({ length: spec.tokenSlots }, (_, i) => i) : [0, 1, lastSlot]
  const lastShownIdx = shownRows.length - 1
  const hasEllipsis = shownRows.length > 1 && shownRows[lastShownIdx] > shownRows[lastShownIdx - 1] + 1
  const [clickedRowIdx, setClickedRowIdx] = useState<number>(lastShownIdx)
  const activeRowIdx = Math.min(clickedRowIdx, lastShownIdx)

  return (
    <div className={styles.interleavedLayout}>
      {/* External token row annotations — outside the contiguous memory rectangle */}
      <div className={styles.tokenGutter} aria-hidden="true">
        {shownRows.map((slotIdx, rIdx) => (
          <div key={`lbl-${slotIdx}`} className={styles.tokenGutterGroup}>
            {hasEllipsis && rIdx === lastShownIdx && <span className={styles.gutterEllipsis}>···</span>}
            <span className={styles.gutterLabel}>token {slotIdx}</span>
          </div>
        ))}
      </div>

      {/* Pure contiguous memory rectangle divided cleanly with zero gaps */}
      <div data-wt-anchor="comp-zoom-box" className={styles.interleavedBox} style={{ borderColor: spec.color }}>
        {shownRows.map((slotIdx, rIdx) => (
          <div key={slotIdx}>
            {hasEllipsis && rIdx === lastShownIdx && (
              <div className={styles.rowEllipsis}>
                其余 {spec.tokenSlots - 3} 个 token（{rowTotal} B/token）
              </div>
            )}
            <div
              className={styles.tokenParts}
              style={{ borderBottom: rIdx === lastShownIdx ? 'none' : '1px solid #cbd5e1' }}
            >
              {spec.parts.map((part, pIdx) => {
                const isCellActive = activePartId === part.id && rIdx === activeRowIdx
                return (
                  <div
                    key={part.id}
                    data-wt-anchor={isCellActive ? 'part-zoom-src' : undefined}
                    className={`${styles.tokenPartCell} ${styles.partClickable}${isCellActive ? ` ${styles.partActive}` : ''}`}
                    style={{
                      borderRight: pIdx === spec.parts.length - 1 ? 'none' : '1px solid #cbd5e1',
                      background: `color-mix(in srgb, ${part.color} ${isCellActive ? '24%' : '12%'}, white)`,
                      color: part.color,
                    }}
                    onClick={() => {
                      if (activePartId === part.id && rIdx !== activeRowIdx) {
                        setClickedRowIdx(rIdx)
                      } else {
                        setClickedRowIdx(rIdx)
                        onClickPart(part.id)
                      }
                    }}
                  >
                    <FormulaTip block tip={part.tip}>
                      <div className={styles.tokenPartInner}>
                        <b>{part.label}</b>
                        <small>{part.rowBytes} B</small>
                      </div>
                    </FormulaTip>
                  </div>
                )
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function SinglePartDiagram({
  spec,
  activePartId,
  onClickPart,
}: {
  spec: SpecViewDetail
  activePartId: string | null
  onClickPart: (partId: string) => void
}) {
  const part = spec.parts[0]
  const lastSlot = Math.max(0, spec.tokenSlots - 1)
  const isActive = activePartId === part.id
  return (
    <div data-wt-anchor="comp-zoom-box" className={styles.singleWrap} style={{ borderColor: spec.color }}>
      <div
        data-wt-anchor={isActive ? 'part-zoom-src' : undefined}
        className={`${styles.partCellInner} ${styles.partClickable}${isActive ? ` ${styles.partActive}` : ''}`}
        style={{ background: `color-mix(in srgb, ${part.color} ${isActive ? '22%' : '10%'}, white)` }}
        onClick={() => onClickPart(part.id)}
      >
        <b style={{ color: part.color }}>{part.label}</b>
        <span className={styles.partSize}>{formatByteSize(part.pageBytes)}</span>
        <span className={styles.partSub}>token 0–{lastSlot}</span>
        <span className={styles.partDtype}>{part.dtypeLabel}, scale_dim=0</span>
      </div>
    </div>
  )
}

export function ComponentZoomBox({ spec, activePartId, onSelectPacking, onClickPart }: Props) {
  const activeChoice = spec.intraBlockChoices.find(c => c.active)
  const offsetNote = (() => {
    if (!spec.hasMultipleParts || spec.activePacking !== 'page_local') return activeChoice?.codeTag ?? ''
    if (spec.parts.length === 2) {
      return `${spec.parts[1].label} offset=${formatByteSize(spec.parts[0].pageBytes)} (align ${spec.scaleAlignmentBytes} B)`
    }
    let cum = 0
    return spec.parts
      .map(p => {
        const label = `${p.label} +${cum === 0 ? '0' : formatByteSize(cum)}`
        cum += p.pageBytes
        return label
      })
      .join(' | ')
  })()

  return (
    <div className={kvShared.zoomWrap} aria-label={`${spec.label} 块内连续组件排布放大视图`}>
      <div className={kvShared.zoomBar}>
        <div className={kvShared.zoomTitle}>
          <b style={{ color: spec.color }}>{spec.label}</b>
          <FormulaTip tip={spec.contentFormulaTip}>
            <span className={styles.bytesMeta}>
              C={spec.contentFormulaInline}, {formatByteSize(spec.pageBytes)}/page
            </span>
          </FormulaTip>
        </div>

        {spec.hasMultipleParts && (
          <div className={styles.packPills} role="radiogroup" aria-label="选择块内组件排布">
            {spec.intraBlockChoices.map(choice => (
              <FormulaTip key={choice.id} tip={choice.disabledReason ?? `${choice.codeTag}\n${choice.tip}`}>
                <button
                  type="button"
                  role="radio"
                  aria-checked={choice.active}
                  disabled={!choice.allowed}
                  className={`${styles.packBtn}${choice.active ? ` ${styles.packBtnActive}` : ''}`}
                  onClick={() => choice.allowed && onSelectPacking(choice.id)}
                >
                  {choice.label}
                </button>
              </FormulaTip>
            ))}
          </div>
        )}
      </div>

      {!spec.hasMultipleParts ? (
        <SinglePartDiagram spec={spec} activePartId={activePartId} onClickPart={onClickPart} />
      ) : spec.activePacking === 'page_local' ? (
        <PageLocalDiagram spec={spec} activePartId={activePartId} onClickPart={onClickPart} />
      ) : (
        <TokenInterleavedDiagram spec={spec} activePartId={activePartId} onClickPart={onClickPart} />
      )}

      {spec.staticWeightScale && <StaticScaleWeightBox scale={spec.staticWeightScale} />}

      <div className={styles.foot}>
        <FormulaTip tip={`${spec.viewFormula}\n${spec.viewNumeric}`}>
          <code className={styles.footCode}>
            {offsetNote}, block_stride={formatByteSize(spec.blockStrideBytes)}
          </code>
        </FormulaTip>
        {spec.hasMultipleParts && spec.activePacking === 'page_local' && spec.subBlocksPerLogicalPage > 1 && (
          <div className={styles.footNote}>一个 Kernel Block 即一个 subpage</div>
        )}
        {spec.packingNote && <div className={styles.footNote}>{spec.packingNote}</div>}
      </div>
    </div>
  )
}
