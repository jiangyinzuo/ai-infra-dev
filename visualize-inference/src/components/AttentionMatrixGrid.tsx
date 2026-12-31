import { useEffect, useId, useRef, type ReactNode } from 'react'
import type {
  AttentionArchId,
  InferencePhase,
  TeachingArchGridSpec,
  TeachingGridBundle,
} from '../features/attentionArch.ts'
import { MathText } from './MathFormula.tsx'
import styles from './AttentionMatrixGrid.module.css'

/** Render compact mathematical labels inside SVG `<text>` using true `<tspan>` subscripts/superscripts. */
function SvgMathLabel({ label }: { label: string }) {
  // Handle patterns like `C^KV`, `k^R`, `k_idx`, `d_k`, `d=8`, `Q0`, `Q̃0`, `S0`, `K0`, `V0`, `k0`
  if (label === 'C^KV') {
    return (
      <>
        <tspan fontStyle="italic">C</tspan>
        <tspan dy="-0.34em" fontSize="68%">KV</tspan>
      </>
    )
  }
  if (label === 'k^R') {
    return (
      <>
        <tspan fontStyle="italic">k</tspan>
        <tspan dy="-0.34em" fontSize="72%">R</tspan>
      </>
    )
  }
  if (label === 'k_idx' || label === 'idx') {
    return (
      <>
        <tspan fontStyle="italic">k</tspan>
        <tspan dy="0.24em" fontSize="68%">idx</tspan>
      </>
    )
  }
  if (label === 'd_k') {
    return (
      <>
        <tspan fontStyle="italic">d</tspan>
        <tspan dy="0.24em" fontSize="72%">k</tspan>
      </>
    )
  }
  const subNum = /^([A-Za-z]|Q̃)(\d+)$/.exec(label)
  if (subNum) {
    return (
      <>
        <tspan fontStyle="italic">{subNum[1]}</tspan>
        <tspan dy="0.24em" fontSize="72%">{subNum[2]}</tspan>
      </>
    )
  }
  const explicitSub = /^([A-Za-z]+)_([A-Za-z0-9]+)$/.exec(label)
  if (explicitSub) {
    return (
      <>
        <tspan fontStyle="italic">{explicitSub[1]}</tspan>
        <tspan dy="0.24em" fontSize="72%">{explicitSub[2]}</tspan>
      </>
    )
  }
  return <>{label}</>
}

export interface MatrixColGroup {
  label: string
  cols: number
  color: string
  headIndex?: number
  highlighted?: boolean
  dimmed?: boolean
  /** When true, sparseSkipped rows do NOT hatch/dim this column group (e.g. CSA QLI k_idx is always scanned). */
  alwaysScanned?: boolean
  title?: string
  onClick?: () => void
}

export interface MatrixRowItem {
  label: string
  highlighted?: boolean
  dimmed?: boolean
  sparseSkipped?: boolean
  sparseSelected?: boolean
  isTail?: boolean
  title?: string
  onClick?: () => void
}

export interface ArchCellMatrixProps {
  title: ReactNode
  shapeText: string
  subtitle?: ReactNode
  cellPx: number
  rowLabelWidth: number
  colGroups: MatrixColGroup[]
  rowItems: MatrixRowItem[]
  /** Optional row group size (e.g. d_v in W_O) to draw bold horizontal head dividers. */
  rowGroupSize?: number
  /** Style as a learnable parameter weight matrix (`W_*`) with a distinct badge & frame. */
  isWeight?: boolean
  dashedOutline?: boolean
  onZoom?: () => void
}

/**
 * Interactive SVG cell-by-cell matrix grid with crisp cell borders, bold head/segment dividers,
 * clickable token row labels, clickable head column labels, sparse-skip hatching, and zoom support.
 */
export function ArchCellMatrix({
  title,
  shapeText,
  subtitle,
  cellPx,
  rowLabelWidth,
  colGroups,
  rowItems,
  rowGroupSize,
  isWeight = false,
  dashedOutline = false,
  onZoom,
}: ArchCellMatrixProps) {
  const uid = useId().replace(/:/g, '')
  const hatchId = `sparse-hatch-${uid}`

  const renderTitle = typeof title === 'string' ? <MathText text={title} /> : title
  const renderSubtitle = typeof subtitle === 'string' ? <MathText text={subtitle} /> : subtitle

  const rows = rowItems.length
  const totalCols = colGroups.reduce((sum, g) => sum + g.cols, 0)
  if (rows === 0 || totalCols === 0) {
    return (
      <div className={styles.matrixWrap}>
        <div className={styles.matrixHeader}>
          <span className={styles.matrixTitle}>{renderTitle}</span>
          <span className={styles.matrixShape}>{shapeText}</span>
        </div>
        <div className={styles.emptyBox}>∅（0 行）</div>
      </div>
    )
  }

  const colHeaderH = 20
  const padRight = 6
  const padBottom = 4
  const gridX = rowLabelWidth
  const gridY = colHeaderH
  const gridW = totalCols * cellPx
  const gridH = rows * cellPx
  const svgW = gridX + gridW + padRight
  const svgH = gridY + gridH + padBottom

  // Precompute column block offsets
  let cursor = 0
  const placedCols = colGroups.map(group => {
    const startCol = cursor
    cursor += group.cols
    return { ...group, startCol, x: gridX + startCol * cellPx, w: group.cols * cellPx }
  })

  // Vertical gridlines (fine inside a head, bold between heads/segments)
  const boundaryCols = new Set<number>()
  for (let i = 1; i < placedCols.length; i++) {
    boundaryCols.add(placedCols[i].startCol)
  }
  let fineV = ''
  let boldV = ''
  for (let c = 1; c < totalCols; c++) {
    const x = gridX + c * cellPx
    const seg = `M${x} ${gridY}v${gridH}`
    if (boundaryCols.has(c)) boldV += seg
    else fineV += seg
  }
  let fineH = ''
  let boldH = ''
  for (let r = 1; r < rows; r++) {
    const y = gridY + r * cellPx
    const seg = `M${gridX} ${y}h${gridW}`
    if (rowGroupSize && rowGroupSize > 0 && r % rowGroupSize === 0) boldH += seg
    else fineH += seg
  }

  const rowFontPx = Math.max(7.5, Math.min(10.5, cellPx * 0.86))
  const colFontPx = Math.max(8.5, Math.min(10.5, cellPx * 0.92))
  const denseRows = cellPx < 8.5 && rows > 8

  return (
    <div className={`${styles.matrixWrap}${isWeight ? ` ${styles.matrixWeight}` : ''}`}>
      <div className={styles.matrixHeader}>
        {isWeight && <span className={styles.weightBadge}>权重</span>}
        <span className={styles.matrixTitle}>{renderTitle}</span>
        <span className={styles.matrixShape}>{shapeText}</span>
        {onZoom && (
          <button
            type="button"
            className={styles.zoomBtn}
            onClick={onZoom}
            title="放大查看该格子矩阵"
          >
            放大
          </button>
        )}
      </div>

      <svg
        width={svgW}
        height={svgH}
        viewBox={`0 0 ${svgW} ${svgH}`}
        className={styles.gridSvg}
        role="img"
        aria-label={`${typeof title === 'string' ? title : '矩阵'} ${shapeText}`}
      >
        <defs>
          <pattern id={hatchId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="rgba(241, 245, 249, 0.86)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="#94a3b8" strokeWidth="1.6" />
          </pattern>
        </defs>

        {/* Column group headers */}
        {placedCols.map((g, idx) => {
          const cx = g.x + g.w / 2
          const clickable = Boolean(g.onClick)
          const estTextW = g.label.length * colFontPx * 0.62
          const fits = g.w >= estTextW - 1
          const showLabel = fits || g.highlighted || (placedCols.length <= 2) || (idx % 2 === 0 && g.w >= 11)
          const displayLabel = fits || placedCols.length <= 2 ? g.label : g.label.slice(0, 3)
          const thisFontPx = !fits && placedCols.length <= 2 ? Math.max(7.5, Math.min(colFontPx, (g.w / Math.max(1, g.label.length)) * 1.45)) : colFontPx
          return (
            <g
              key={`ch-${idx}`}
              className={clickable ? styles.clickableHead : undefined}
              onClick={g.onClick}
            >
              {g.title && <title>{g.title}</title>}
              {g.highlighted && (
                <rect
                  x={g.x + 1}
                  y={1}
                  width={Math.max(10, g.w - 2)}
                  height={colHeaderH - 4}
                  rx={3}
                  fill="#e7f0ff"
                  stroke={g.color}
                  strokeWidth="1"
                />
              )}
              {showLabel && (
                <text
                  x={cx}
                  y={colHeaderH - 6}
                  textAnchor="middle"
                  fontSize={thisFontPx}
                  fontWeight={g.highlighted ? 700 : 600}
                  fill={g.highlighted ? g.color : g.dimmed ? '#94a3b8' : '#475569'}
                >
                  <SvgMathLabel label={displayLabel} />
                </text>
              )}
            </g>
          )
        })}

        {/* Row background & colored cells per column block */}
        {placedCols.map((g, cIdx) => (
          <g
            key={`col-${cIdx}`}
            className={g.onClick ? styles.clickableCell : undefined}
            onClick={g.onClick}
          >
            {g.title && <title>{g.title}</title>}
            <rect
              x={g.x}
              y={gridY}
              width={g.w}
              height={gridH}
              fill={g.color}
              fillOpacity={g.dimmed ? 0.22 : g.highlighted ? 0.96 : 0.78}
            />
          </g>
        ))}

        {/* Row-level overlays: dimmed rows, sparse skipped hatch, active row highlight, clickable row labels */}
        {rowItems.map((row, rIdx) => {
          const y = gridY + rIdx * cellPx
          return (
            <g key={`row-${rIdx}`}>
              {row.dimmed && (
                <rect
                  x={gridX}
                  y={y}
                  width={gridW}
                  height={cellPx}
                  fill="rgba(255, 255, 255, 0.66)"
                  pointerEvents="none"
                />
              )}
              {row.sparseSkipped &&
                placedCols.map((g, cIdx) =>
                  g.alwaysScanned ? null : (
                    <rect
                      key={`sk-${rIdx}-${cIdx}`}
                      x={g.x}
                      y={y}
                      width={g.w}
                      height={cellPx}
                      fill={`url(#${hatchId})`}
                      pointerEvents="none"
                    />
                  ),
                )}

              {row.sparseSelected && (
                <rect
                  x={gridX}
                  y={y}
                  width={gridW}
                  height={cellPx}
                  fill="none"
                  stroke="#6d3fb3"
                  strokeWidth="1.2"
                  pointerEvents="none"
                />
              )}

              {/* Row label on the left */}
              {(!denseRows || row.highlighted || rIdx === 0 || rIdx === rows - 1 || rIdx % 2 === 0) && (
                <g
                  className={row.onClick ? styles.clickableRow : undefined}
                  onClick={row.onClick}
                >
                  {row.title && <title>{row.title}</title>}
                  {row.highlighted && (
                    <rect
                      x={2}
                      y={y}
                      width={rowLabelWidth - 6}
                      height={cellPx}
                      rx={3}
                      fill={row.isTail ? '#fef3c7' : '#1e3a5f'}
                    />
                  )}
                  <text
                    x={rowLabelWidth - 6}
                    y={y + cellPx / 2}
                    textAnchor="end"
                    dominantBaseline="central"
                    fontSize={rowFontPx}
                    fontWeight={row.highlighted || row.sparseSelected ? 700 : 500}
                    fill={
                      row.highlighted
                        ? row.isTail
                          ? '#92400e'
                          : '#ffffff'
                        : row.sparseSkipped
                          ? '#94a3b8'
                          : row.isTail
                            ? '#b45309'
                            : '#334155'
                    }
                  >
                    <SvgMathLabel label={row.label} />
                  </text>
                </g>
              )}
            </g>
          )
        })}

        {/* Crisp white cell gridlines + bold head/segment dividers */}
        {fineV && <path d={fineV} stroke="#ffffff" strokeWidth="0.8" strokeOpacity="0.72" pointerEvents="none" />}
        {fineH && <path d={fineH} stroke="#ffffff" strokeWidth="0.8" strokeOpacity="0.72" pointerEvents="none" />}
        {boldV && <path d={boldV} stroke="#ffffff" strokeWidth="2.2" pointerEvents="none" />}
        {boldH && <path d={boldH} stroke="#ffffff" strokeWidth="2.2" pointerEvents="none" />}

        {/* Active column group emphasis border */}
        {placedCols.map((g, idx) =>
          g.highlighted ? (
            <rect
              key={`hlc-${idx}`}
              x={g.x + 0.75}
              y={gridY + 0.75}
              width={g.w - 1.5}
              height={gridH - 1.5}
              fill="none"
              stroke="#102a43"
              strokeWidth="1.5"
              pointerEvents="none"
            />
          ) : null,
        )}

        {/* Active token row emphasis frame */}
        {rowItems.map((row, rIdx) =>
          row.highlighted ? (
            <rect
              key={`hlr-${rIdx}`}
              x={gridX - 0.5}
              y={gridY + rIdx * cellPx + 0.5}
              width={gridW + 1}
              height={cellPx - 1}
              fill="none"
              stroke={row.isTail ? '#d97706' : '#0f172a'}
              strokeWidth="1.8"
              pointerEvents="none"
            />
          ) : null,
        )}

        {/* Outer matrix border */}
        <rect
          x={gridX}
          y={gridY}
          width={gridW}
          height={gridH}
          fill="none"
          stroke={dashedOutline ? '#d97706' : isWeight ? '#9f1239' : '#334155'}
          strokeWidth={dashedOutline || isWeight ? '1.4' : '1'}
          strokeDasharray={dashedOutline ? '4 2.5' : undefined}
          pointerEvents="none"
        />
      </svg>

      {renderSubtitle && <div className={styles.matrixSub}>{renderSubtitle}</div>}
    </div>
  )
}

/**
 * Explicit SVG fan-in connector showing how all `qHeads` map to `kvHeadCount` KV head(s),
 * highlighting the currently selected Q head and its sibling Q heads.
 */
export function HeadToKvConnector({
  spec,
  phase,
}: {
  spec: TeachingArchGridSpec
  phase: InferencePhase
}) {
  const { qHeads, kvHeads, trace, arch } = spec
  const siblingSet = new Set(trace.siblingQHeads)
  const w = 138
  const h = Math.max(88, Math.min(138, qHeads * 12 + 18))
  const padY = 14
  const usableH = h - padY * 2
  const leftX = 22
  const rightX = w - 26

  const qY = (i: number) => (qHeads === 1 ? h / 2 : padY + (i * usableH) / (qHeads - 1))
  const kvY = (k: number) => (kvHeads === 1 ? h / 2 : padY + (k * usableH) / (kvHeads - 1))

  const kvForQ = (q: number): number => {
    if (arch === 'mha' || arch === 'kda') return q
    if (arch === 'gqa') return Math.floor(q / Math.max(1, qHeads / kvHeads))
    return 0
  }

  const kvColor =
    arch === 'mla'
      ? '#8353bb'
      : arch === 'csa'
        ? '#6d3fb3'
        : arch === 'csa2'
          ? '#bf4b6a'
          : arch === 'kda'
            ? '#b26219'
            : '#008368'

  const opNote =
    arch === 'mha'
      ? '$1:1$ 独占映射'
      : arch === 'gqa'
        ? `每 $${qHeads / kvHeads}$ 个 $Q$ 共享 $1$ 组 $KV$`
        : arch === 'mqa'
          ? `全部 $${qHeads}$ 个 $Q$ 共享 $1$ 组 $KV$`
          : arch === 'mla'
            ? phase === 'decode'
              ? '矩阵吸收 $\\widetilde{Q} = Q_N(W^{UK})^\\top$'
              : 'Prefill 乘 $W^{UK}, W^{UV}$ 展开'
            : arch === 'kda'
              ? '每头直乘定长状态 $S_h$（$O(1)$）'
              : arch === 'csa2'
                ? phase === 'decode'
                  ? '跨层共享 + QLI$\\to$QSLI + FP4'
                  : '跨层源层 $C_2$ + FP4 / SWA'
                : phase === 'decode'
                  ? '免吸收 MQA + QLI Top-$K$'
                  : '$r:1$ 压行 + 免吸收 MQA'

  return (
    <div className={styles.connectorBox}>
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} className={styles.connectorSvg} aria-hidden="true">
        {/* Wires: draw inactive first, then sibling, then active Q head on top */}
        {Array.from({ length: qHeads }, (_, q) => {
          const target = kvForQ(q)
          const isActive = q === trace.activeQHead
          const isSibling = siblingSet.has(q)
          if (isActive || isSibling) return null
          const y1 = qY(q)
          const y2 = kvY(target)
          const midX = (leftX + rightX) / 2
          return (
            <path
              key={`w-${q}`}
              d={`M${leftX} ${y1} C${midX} ${y1}, ${midX} ${y2}, ${rightX} ${y2}`}
              fill="none"
              stroke="#cbd5e1"
              strokeWidth="1.2"
            />
          )
        })}

        {Array.from({ length: qHeads }, (_, q) => {
          const target = kvForQ(q)
          const isActive = q === trace.activeQHead
          const isSibling = siblingSet.has(q)
          if (!isSibling || isActive) return null
          const y1 = qY(q)
          const y2 = kvY(target)
          const midX = (leftX + rightX) / 2
          return (
            <path
              key={`ws-${q}`}
              d={`M${leftX} ${y1} C${midX} ${y1}, ${midX} ${y2}, ${rightX} ${y2}`}
              fill="none"
              stroke="#7ca3e6"
              strokeWidth="1.7"
              strokeDasharray={arch === 'mla' && phase === 'prefill' ? '4 2.5' : undefined}
            />
          )
        })}

        {(() => {
          const q = trace.activeQHead
          const y1 = qY(q)
          const y2 = kvY(trace.targetKvHead)
          const midX = (leftX + rightX) / 2
          return (
            <path
              d={`M${leftX} ${y1} C${midX} ${y1}, ${midX} ${y2}, ${rightX} ${y2}`}
              fill="none"
              stroke="#1d4ed8"
              strokeWidth="2.4"
            />
          )
        })()}

        {/* Q head dots */}
        {Array.from({ length: qHeads }, (_, q) => {
          const y = qY(q)
          const isActive = q === trace.activeQHead
          const isSibling = siblingSet.has(q)
          return (
            <g key={`qd-${q}`}>
              <circle
                cx={leftX}
                cy={y}
                r={isActive ? 4.2 : isSibling ? 3.2 : 2.5}
                fill={isActive ? '#1d4ed8' : isSibling ? '#60a5fa' : '#94a3b8'}
              />
              {(qHeads <= 8 || isActive || q === 0 || q === qHeads - 1) && (
                <text
                  x={leftX - 6}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="central"
                  fontSize="8.5"
                  fontWeight={isActive ? 700 : 500}
                  fill={isActive ? '#1d4ed8' : '#64748b'}
                >
                  {q}
                </text>
              )}
            </g>
          )
        })}

        {/* KV head dots */}
        {Array.from({ length: kvHeads }, (_, k) => {
          const y = kvY(k)
          const isTarget = k === trace.targetKvHead
          return (
            <g key={`kvd-${k}`}>
              <rect
                x={rightX - (isTarget ? 4.5 : 3.2)}
                y={y - (isTarget ? 4.5 : 3.2)}
                width={isTarget ? 9 : 6.4}
                height={isTarget ? 9 : 6.4}
                rx={2}
                fill={isTarget ? kvColor : '#cbd5e1'}
              />
              {(kvHeads <= 8 || isTarget || k === 0 || k === kvHeads - 1) && (
                <text
                  x={rightX + 7}
                  y={y}
                  textAnchor="start"
                  dominantBaseline="central"
                  fontSize="8.5"
                  fontWeight={isTarget ? 700 : 500}
                  fill={isTarget ? kvColor : '#64748b'}
                >
                  <SvgMathLabel label={arch === 'mla' ? 'C^KV' : arch === 'csa' ? 'KṼ' : arch === 'csa2' ? 'FP4' : arch === 'kda' ? `S${k}` : String(k)} />
                </text>
              )}
            </g>
          )
        })}
      </svg>
      <span className={styles.connectorNote}>
        <MathText text={opNote} />
      </span>
    </div>
  )
}

export interface ZoomPayload {
  title: string
  shapeText: string
  subtitle?: string
  colGroups: MatrixColGroup[]
  rowItems: MatrixRowItem[]
  rowGroupSize?: number
  isWeight?: boolean
  dashedOutline?: boolean
}

export function MatrixZoomDialog({
  payload,
  onClose,
}: {
  payload: ZoomPayload | null
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (payload && !dialog.open) dialog.showModal()
    if (!payload && dialog.open) dialog.close()
  }, [payload])

  if (!payload) return null

  return (
    <dialog
      ref={ref}
      className={styles.zoomDialog}
      onClose={onClose}
      onClick={e => {
        if (e.target === e.currentTarget) e.currentTarget.close()
      }}
    >
      <div className={styles.zoomTop}>
        <div>
          <h3><MathText text={payload.title} /></h3>
          <span className={styles.zoomShape}><MathText text={payload.shapeText} /></span>
        </div>
        <button type="button" onClick={() => ref.current?.close()}>
          关闭
        </button>
      </div>
      {payload.subtitle && <p className={styles.zoomSub}><MathText text={payload.subtitle} /></p>}
      <div className={styles.zoomBody}>
        <ArchCellMatrix
          title={payload.title}
          shapeText={payload.shapeText}
          cellPx={22}
          rowLabelWidth={104}
          colGroups={payload.colGroups}
          rowItems={payload.rowItems}
          rowGroupSize={payload.rowGroupSize}
          isWeight={payload.isWeight}
          dashedOutline={payload.dashedOutline}
        />
      </div>
    </dialog>
  )
}

/**
 * End-to-end cell-matrix computation flow for a selected architecture, showing
 * Input X -> Projection / Compressor -> KV Cache -> Attention -> Output Projection.
 */
export function ArchDeepDiveFlow({
  arch,
  bundle,
  csaSelectedSet,
  onSelectToken,
  onSelectHead,
  onToggleCsaSlot,
  onZoom,
}: {
  arch: AttentionArchId
  bundle: TeachingGridBundle
  csaSelectedSet: ReadonlySet<number>
  onSelectToken: (token: number) => void
  onSelectHead: (head: number) => void
  onToggleCsaSlot: (slotIndex: number) => void
  onZoom: (payload: ZoomPayload) => void
}) {
  const spec = bundle.specs[arch]
  const isDecode = bundle.phase === 'decode'
  const cellPx = Math.max(7, Math.min(11, Math.floor(240 / Math.max(12, spec.qHeads * spec.qHeadDim))))

  const xRowItems: MatrixRowItem[] = isDecode
    ? [{ label: `${bundle.tokens} ${bundle.decodeTokenChar}`, highlighted: true }]
    : bundle.tokenChars.map((ch, idx) => ({
        label: `${idx} ${ch}`,
        highlighted: idx === bundle.activeToken,
        onClick: () => onSelectToken(idx),
      }))

  const kvRowItemsStandard: MatrixRowItem[] = bundle.tokenChars.map((ch, idx) => ({
    label: `${idx} ${ch}`,
    highlighted: idx === bundle.activeToken,
    onClick: () => onSelectToken(idx),
  }))

  const qColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
    label: `Q${h}`,
    cols: spec.qHeadDim,
    color: '#2d62c6',
    headIndex: h,
    highlighted: h === bundle.activeHead,
    dimmed: h !== bundle.activeHead,
    title: `Q 头 ${h}（点击切换追踪头）`,
    onClick: () => onSelectHead(h),
  }))

  const xColGroups: MatrixColGroup[] = [
    { label: `d=${bundle.hidden}`, cols: bundle.hidden, color: '#b26219' },
  ]

  const outRowItems = xRowItems
  const outColGroups: MatrixColGroup[] = [
    { label: `d=${bundle.hidden}`, cols: bundle.hidden, color: '#48617c' },
  ]

  // Shared helper rows for weight matrices (row index = input channel / head slice)
  const hiddenWeightRows: MatrixRowItem[] = Array.from({ length: bundle.hidden }, (_, r) => ({
    label: `h${r}`,
    title: `Hidden 输入通道第 ${r} 行`,
  }))

  const buildWoMatrix = (labelTitle: string, subtitleText?: string) => {
    const woRowItems: MatrixRowItem[] = Array.from({ length: spec.qHeads * bundle.valueDim }, (_, r) => {
      const headIdx = Math.floor(r / bundle.valueDim)
      const isHeadFirst = r % bundle.valueDim === 0
      return {
        label: isHeadFirst ? `H${headIdx}` : '',
        highlighted: headIdx === bundle.activeHead && isHeadFirst,
        dimmed: headIdx !== bundle.activeHead,
        title: `对应输出头 O_${headIdx} 的行切片（点击切换追踪头）`,
        onClick: () => onSelectHead(headIdx),
      }
    })
    const woColGroups: MatrixColGroup[] = [
      { label: `H=${bundle.hidden}`, cols: bundle.hidden, color: '#bf4b6a', highlighted: true },
    ]
    return (
      <ArchCellMatrix
        title={labelTitle}
        shapeText={`(${spec.qHeads}×${bundle.valueDim})×${bundle.hidden}`}
        subtitle={subtitleText}
        cellPx={cellPx}
        rowLabelWidth={34}
        colGroups={woColGroups}
        rowItems={woRowItems}
        rowGroupSize={bundle.valueDim}
        isWeight
        onZoom={() =>
          onZoom({
            title: `${arch.toUpperCase()}：${labelTitle}（按头切行）`,
            shapeText: `(${spec.qHeads} 头 × ${bundle.valueDim}) × ${bundle.hidden}`,
            subtitle: '每组粗横线对应一个注意力头的输出通道；点击左侧头标可切换追踪头',
            colGroups: woColGroups,
            rowItems: woRowItems,
            rowGroupSize: bundle.valueDim,
            isWeight: true,
          })
        }
      />
    )
  }

  const buildOOutMatrix = (dimPerHead: number, titleText: string) => {
    const oColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `O${h}`,
      cols: dimPerHead,
      color: '#2d62c6',
      headIndex: h,
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    return (
      <ArchCellMatrix
        title={titleText}
        shapeText={`${xRowItems.length}×(${spec.qHeads}×${dimPerHead})`}
        cellPx={cellPx}
        rowLabelWidth={46}
        colGroups={oColGroups}
        rowItems={xRowItems}
      />
    )
  }

  if (arch === 'mha' || arch === 'gqa' || arch === 'mqa') {
    const wqColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `Q${h}`,
      cols: spec.qHeadDim,
      color: '#3b5ba5',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      title: `W_Q 第 ${h} 个 Q 头权重列（点击切换追踪头）`,
      onClick: () => onSelectHead(h),
    }))
    const wkColGroups: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
      label: `K${k}`,
      cols: spec.kHeadDim,
      color: '#0f766e',
      highlighted: k === spec.trace.targetKvHead,
      dimmed: k !== spec.trace.targetKvHead,
      title: `W_K 第 ${k} 个 KV 头权重列`,
    }))
    const wvColGroups: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
      label: `V${k}`,
      cols: spec.vHeadDim,
      color: '#155e75',
      highlighted: k === spec.trace.targetKvHead,
      dimmed: k !== spec.trace.targetKvHead,
      title: `W_V 第 ${k} 个 KV 头权重列`,
    }))
    const kColGroups: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
      label: `K${k}`,
      cols: spec.kHeadDim,
      color: '#008368',
      highlighted: k === spec.trace.targetKvHead,
      dimmed: k !== spec.trace.targetKvHead,
    }))
    const vColGroups: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
      label: `V${k}`,
      cols: spec.vHeadDim,
      color: '#0e7490',
      highlighted: k === spec.trace.targetKvHead,
      dimmed: k !== spec.trace.targetKvHead,
    }))
    const scoreCols: MatrixColGroup[] = [
      { label: `T=${bundle.displayedTokens}`, cols: bundle.displayedTokens, color: '#62778a' },
    ]
    return (
      <div className={styles.flowWrap}>
        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text={`1. 输入投影（权重 $W_Q$ 保持 $${spec.qHeads}$ 头，$W_K / W_V$ 宽度缩至 $${spec.kvHeads}$ 头）`} />
          </span>
          <div className={styles.projectionRows}>
            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W_Q$"
                shapeText={`${bundle.hidden}×(${spec.qHeads}×${spec.qHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wqColGroups}
                rowItems={hiddenWeightRows}
                isWeight
                onZoom={() =>
                  onZoom({
                    title: `${arch.toUpperCase()}：权重 $W_Q$`,
                    shapeText: `${bundle.hidden} × (${spec.qHeads} × ${spec.qHeadDim})`,
                    colGroups: wqColGroups,
                    rowItems: hiddenWeightRows,
                    isWeight: true,
                  })
                }
              />
              <span className={styles.flowOp}>=</span>
              <ArchCellMatrix
                title="$Q$（按头排布）"
                shapeText={`${xRowItems.length}×(${spec.qHeads}×${spec.qHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={qColGroups}
                rowItems={xRowItems}
                onZoom={() =>
                  onZoom({
                    title: `${arch.toUpperCase()}：$Q$ 矩阵`,
                    shapeText: `${xRowItems.length} × (${spec.qHeads} × ${spec.qHeadDim})`,
                    colGroups: qColGroups,
                    rowItems: xRowItems,
                  })
                }
              />
            </div>

            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W_K$"
                shapeText={`${bundle.hidden}×(${spec.kvHeads}×${spec.kHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wkColGroups}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>写入</small>
                ⟶
              </span>
              <ArchCellMatrix
                title="$K$ Cache（独立）"
                shapeText={`${bundle.displayedTokens}×(${spec.kvHeads}×${spec.kHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={kColGroups}
                rowItems={kvRowItemsStandard}
              />
              <span className={styles.flowOp}>+</span>
              <ArchCellMatrix
                title="$W_V$"
                shapeText={`${bundle.hidden}×(${spec.kvHeads}×${spec.vHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wvColGroups}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>写入</small>
                ⟶
              </span>
              <ArchCellMatrix
                title="$V$ Cache（独立）"
                shapeText={`${bundle.displayedTokens}×(${spec.kvHeads}×${spec.vHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={vColGroups}
                rowItems={kvRowItemsStandard}
              />
            </div>
          </div>
        </div>

        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text={`2. 注意力打分（$Q_{${bundle.activeHead}} \\leftrightarrow K_{${spec.trace.targetKvHead}} / V_{${spec.trace.targetKvHead}}$）与输出投影 $W_O$`} />
          </span>
          <div className={styles.flowChain}>
            <ArchCellMatrix
              title={`注意力权重 $A$（$Q_{${bundle.activeHead}}$）`}
              shapeText={`${xRowItems.length}×${bundle.displayedTokens}`}
              subtitle="全部历史 Token 逐行打分"
              cellPx={Math.min(cellPx, 9)}
              rowLabelWidth={46}
              colGroups={scoreCols}
              rowItems={xRowItems}
            />
            <span className={styles.flowOp}>
              <small><MathText text={`$\\times V_{${spec.trace.targetKvHead}}$ 拼接`} /></small>
              ⟶
            </span>
            {buildOOutMatrix(bundle.valueDim, '多头输出 $O$')}
            <span className={styles.flowOp}>×</span>
            {buildWoMatrix('$W_O$', '标准 Dense 输出权重')}
            <span className={styles.flowOp}>=</span>
            <ArchCellMatrix
              title="输出 $Y$"
              shapeText={`${outRowItems.length}×${bundle.hidden}`}
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={outColGroups}
              rowItems={outRowItems}
            />
          </div>
        </div>
      </div>
    )
  }

  if (arch === 'mla') {
    const qRankRows: MatrixRowItem[] = Array.from({ length: bundle.qRank }, (_, r) => ({ label: `r${r}` }))
    const kvRankRows: MatrixRowItem[] = Array.from({ length: bundle.kvRank }, (_, r) => ({ label: `c${r}` }))
    const nopeRows: MatrixRowItem[] = Array.from({ length: bundle.nope }, (_, r) => ({ label: `n${r}` }))

    const wDqCols: MatrixColGroup[] = [
      { label: 'd_q', cols: bundle.qRank, color: '#3b5ba5', highlighted: true },
    ]
    const wUqCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `Q${h}`,
      cols: bundle.nope + bundle.rope,
      color: '#3b5ba5',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const wDkvCols: MatrixColGroup[] = [
      { label: 'C^KV', cols: bundle.kvRank, color: '#0f766e', highlighted: true },
      { label: 'k^R', cols: bundle.rope, color: '#6d28d9', highlighted: true },
    ]
    const mergedKvCols: MatrixColGroup[] = [
      { label: 'C^KV', cols: bundle.kvRank, color: '#008368', highlighted: true },
      { label: 'k^R', cols: bundle.rope, color: '#8353bb', highlighted: true },
    ]
    const wUkCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `K${h}`,
      cols: bundle.nope,
      color: '#7c3aed',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const wUvCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `V${h}`,
      cols: bundle.valueDim,
      color: '#0e7490',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const wUkTCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `H${h}`,
      cols: bundle.kvRank,
      color: '#7c3aed',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const expandedKCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `K${h}`,
      cols: bundle.nope + bundle.rope,
      color: '#8353bb',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
    }))
    const expandedVCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `V${h}`,
      cols: bundle.valueDim,
      color: '#0e7490',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
    }))
    const absorbedQCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `Q̃${h}`,
      cols: bundle.kvRank,
      color: '#2d62c6',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    return (
      <div className={styles.flowWrap}>
        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text="1. 低秩输入投影（权重 $W^{DQ} \to W^{UQ}$ 与 $W^{DKV}$：$K/V$ 合并进 $[C^{KV} \mid k^R]$，行数仍为 $T$）" />
          </span>
          <div className={styles.projectionRows}>
            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W^{DQ}$"
                shapeText={`${bundle.hidden}×${bundle.qRank}`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wDqCols}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>RMSNorm ×</small>
                ⟶
              </span>
              <ArchCellMatrix
                title="$[W^{UQ} \mid W^{QR}]$"
                shapeText={`${bundle.qRank}×(${spec.qHeads}×${bundle.nope + bundle.rope})`}
                cellPx={cellPx}
                rowLabelWidth={30}
                colGroups={wUqCols}
                rowItems={qRankRows}
                isWeight
              />
              <span className={styles.flowOp}>=</span>
              <ArchCellMatrix
                title="$Q = [Q_N \mid Q_R]$"
                shapeText={`${xRowItems.length}×(${spec.qHeads}×${bundle.nope + bundle.rope})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={qColGroups}
                rowItems={xRowItems}
              />
            </div>

            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W^{DKV}$"
                shapeText={`${bundle.hidden}×(${bundle.kvRank}+${bundle.rope})`}
                subtitle="将 $K_{\text{nope}}$ 与 $V$ 压至低秩潜维"
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wDkvCols}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>写入</small>
                ⟶
              </span>
              <ArchCellMatrix
                title="合并 KV Cache $[C^{KV} \mid k^R]$"
                shapeText={`${bundle.displayedTokens}×(${bundle.kvRank}+${bundle.rope})`}
                subtitle="$K_{\text{nope}}$ 与 $V$ 合并存入 $C^{KV}$；每 Token 仍占 $1$ 行"
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={mergedKvCols}
                rowItems={kvRowItemsStandard}
                onZoom={() =>
                  onZoom({
                    title: 'MLA：合并 KV Cache $[C^{KV} \\mid k^R]$',
                    shapeText: `${bundle.displayedTokens} × (${bundle.kvRank} + ${bundle.rope})`,
                    subtitle: '通道维合并压缩，但行数与 Token 序列 $1:1$ 对应（未按 Token 维压缩）',
                    colGroups: mergedKvCols,
                    rowItems: kvRowItemsStandard,
                  })
                }
              />
            </div>
          </div>
        </div>

        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText
              text={
                isDecode
                  ? '2. Decode 路径：矩阵吸收（$W^{UK}$ 吸进 $Q$，$W^{UV}$ 吸进输出端，免展开直查 $C^{KV}$）'
                  : '2. Prefill 路径：用升维权重 $W^{UK} / W^{UV}$ 临时还原多头 $K$、$V$ 再经 $W_O$ 输出'
              }
            />
          </span>
          <div className={styles.projectionRows}>
            {isDecode ? (
              <>
                <div className={styles.flowChain}>
                  <ArchCellMatrix
                    title="逐头吸收权重 $(W^{UK})^\top$"
                    shapeText={`${bundle.nope}×(${spec.qHeads}×${bundle.kvRank})`}
                    subtitle="直接乘 $Q_N$，无需展开 KV Cache"
                    cellPx={cellPx}
                    rowLabelWidth={30}
                    colGroups={wUkTCols}
                    rowItems={nopeRows}
                    isWeight
                  />
                  <span className={styles.flowOp}>
                    <small><MathText text="$Q_N \times (W^{UK})^\top$" /></small>
                    ⟶
                  </span>
                  <ArchCellMatrix
                    title="吸收后 $\widetilde{Q}$"
                    shapeText={`1×(${spec.qHeads}×${bundle.kvRank})`}
                    subtitle="直接查询缓存 $C^{KV}$"
                    cellPx={cellPx}
                    rowLabelWidth={46}
                    colGroups={absorbedQCols}
                    rowItems={xRowItems}
                  />
                </div>
                <div className={styles.flowChain}>
                  <span className={styles.flowOp}>
                    <small><MathText text="直查 $[C^{KV} \mid k^R] \to Z$" /></small>
                    ⟶
                  </span>
                  <ArchCellMatrix
                    title="逐头升维权重 $W^{UV}$"
                    shapeText={`${bundle.kvRank}×(${spec.qHeads}×${bundle.valueDim})`}
                    cellPx={cellPx}
                    rowLabelWidth={30}
                    colGroups={wUvCols}
                    rowItems={kvRankRows}
                    isWeight
                  />
                  <span className={styles.flowOp}>×</span>
                  {buildWoMatrix('$W_O$', '输出投影权重')}
                  <span className={styles.flowOp}>=</span>
                  <ArchCellMatrix
                    title="输出 $Y$"
                    shapeText={`1×${bundle.hidden}`}
                    cellPx={cellPx}
                    rowLabelWidth={46}
                    colGroups={outColGroups}
                    rowItems={outRowItems}
                  />
                </div>
              </>
            ) : (
              <>
                <div className={styles.flowChain}>
                  <ArchCellMatrix
                    title="升维权重 $W^{UK}$"
                    shapeText={`${bundle.kvRank}×(${spec.qHeads}×${bundle.nope})`}
                    cellPx={cellPx}
                    rowLabelWidth={30}
                    colGroups={wUkCols}
                    rowItems={kvRankRows}
                    isWeight
                  />
                  <span className={styles.flowOp}>
                    <small><MathText text="$C^{KV} W^{UK} \mid k^R$" /></small>
                    ⟶
                  </span>
                  <ArchCellMatrix
                    title="临时展开 $K$"
                    shapeText={`${bundle.displayedTokens}×(${spec.qHeads}×${bundle.nope + bundle.rope})`}
                    subtitle="仅计算时展开，不写回缓存"
                    cellPx={cellPx}
                    rowLabelWidth={46}
                    colGroups={expandedKCols}
                    rowItems={kvRowItemsStandard}
                  />
                  <span className={styles.flowOp}>+</span>
                  <ArchCellMatrix
                    title="升维权重 $W^{UV}$"
                    shapeText={`${bundle.kvRank}×(${spec.qHeads}×${bundle.valueDim})`}
                    cellPx={cellPx}
                    rowLabelWidth={30}
                    colGroups={wUvCols}
                    rowItems={kvRankRows}
                    isWeight
                  />
                  <span className={styles.flowOp}>⟶</span>
                  <ArchCellMatrix
                    title="临时展开 $V$"
                    shapeText={`${bundle.displayedTokens}×(${spec.qHeads}×${bundle.valueDim})`}
                    cellPx={cellPx}
                    rowLabelWidth={36}
                    colGroups={expandedVCols}
                    rowItems={kvRowItemsStandard.map(r => ({ ...r, label: r.label.split(' ')[0] }))}
                  />
                </div>
                <div className={styles.flowChain}>
                  {buildOOutMatrix(bundle.valueDim, '多头输出 $O$')}
                  <span className={styles.flowOp}>×</span>
                  {buildWoMatrix('$W_O$', '输出投影权重')}
                  <span className={styles.flowOp}>=</span>
                  <ArchCellMatrix
                    title="输出 $Y$"
                    shapeText={`${outRowItems.length}×${bundle.hidden}`}
                    cellPx={cellPx}
                    rowLabelWidth={46}
                    colGroups={outColGroups}
                    rowItems={outRowItems}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    )
  }

  if (arch === 'kda') {
    const wqColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `Q${h}`,
      cols: spec.qHeadDim,
      color: '#3b5ba5',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const wkColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `K${h}`,
      cols: spec.kHeadDim,
      color: '#0f766e',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
    }))
    const wGateCols: MatrixColGroup[] = [
      { label: 'α', cols: spec.kHeadDim, color: '#b45309', highlighted: true },
      { label: 'β', cols: 1, color: '#9a3412', highlighted: true },
    ]
    const convKernelRows: MatrixRowItem[] = Array.from({ length: spec.kdaConvWindow + 1 }, (_, i) => ({
      label: `w${i}`,
    }))
    const convKernelCols: MatrixColGroup[] = [
      { label: 'd_k', cols: spec.kHeadDim, color: '#b45309', highlighted: true },
    ]
    const stateColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `S${h}`,
      cols: spec.vHeadDim,
      color: '#b26219',
      headIndex: h,
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      title: `头 ${h} 的固定二维递推状态矩阵 S_${h}（${spec.kHeadDim}×${spec.vHeadDim}，不随 T 增长）`,
      onClick: () => onSelectHead(h),
    }))
    const stateRowItems: MatrixRowItem[] = Array.from({ length: spec.kHeadDim }, (_, r) => ({
      label: `k${r}`,
      title: `状态键维第 ${r} 行（属于特征维 d_k，并非 Token 行！）`,
    }))
    const convColGroups: MatrixColGroup[] = [
      { label: 'd_k', cols: spec.kHeadDim, color: '#d97706', highlighted: true },
    ]
    const convRowItems: MatrixRowItem[] = Array.from({ length: spec.kdaConvWindow }, (_, i) => {
      const tokIdx = bundle.displayedTokens - spec.kdaConvWindow + i
      const ch = tokIdx >= 0 ? bundle.tokenChars[tokIdx] ?? '·' : '·'
      return {
        label: tokIdx >= 0 ? `${tokIdx} ${ch}` : `pad`,
        isTail: true,
        highlighted: tokIdx === bundle.activeToken,
        title: `ShortConv1d 仅保留最近 ${spec.kdaConvWindow} 步局部滑窗状态`,
        onClick: tokIdx >= 0 ? () => onSelectToken(tokIdx) : undefined,
      }
    })

    return (
      <div className={styles.flowWrap}>
        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text={`1. 投影权重（$W_Q, W_K, W_V, W_{\\alpha,\\beta}$）与短卷积核（仅缓存末尾 $${spec.kdaConvWindow}$ 步 Conv State）`} />
          </span>
          <div className={styles.projectionRows}>
            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W_Q$"
                shapeText={`${bundle.hidden}×(${spec.qHeads}×${spec.qHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wqColGroups}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <ArchCellMatrix
                title="$W_K$"
                shapeText={`${bundle.hidden}×(${spec.qHeads}×${spec.kHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wkColGroups}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <ArchCellMatrix
                title="$W_{\alpha,\beta}$"
                shapeText={`${bundle.hidden}×(${spec.kHeadDim}+1)`}
                subtitle="通道衰减 $\alpha_t$ + 步长 $\beta_t$"
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={wGateCols}
                rowItems={hiddenWeightRows}
                isWeight
              />
            </div>

            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="卷积核 $W_{\text{conv}}$"
                shapeText={`${spec.kdaConvWindow + 1}×${spec.kHeadDim}`}
                subtitle="深度可分离短卷积"
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={convKernelCols}
                rowItems={convKernelRows}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>滑窗状态</small>
                +
              </span>
              <ArchCellMatrix
                title="Conv State（短滑窗）"
                shapeText={`${spec.kdaConvWindow}×${spec.kHeadDim}`}
                subtitle="只留最近 $w-1$ 步，常数大小"
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={convColGroups}
                rowItems={convRowItems}
                dashedOutline
              />
              <span className={styles.flowOp}>⟶</span>
              <ArchCellMatrix
                title={`$Q$（$${spec.qHeads}$ 头）`}
                shapeText={`${xRowItems.length}×(${spec.qHeads}×${spec.qHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={qColGroups}
                rowItems={xRowItems}
              />
            </div>
          </div>
        </div>

        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text="2. Delta-Rule 原地更新定长状态 $S_t$（$d_k \times d_v$）与门控输出权重 $W_O$" />
          </span>
          <div className={styles.flowChain}>
            <ArchCellMatrix
              title="递推状态 $S_t$（每头 $d_k \times d_v$）"
              shapeText={`${spec.kHeadDim}×(${spec.qHeads}×${spec.vHeadDim})`}
              subtitle="纵轴是特征维 $d_k$ 而非 Token 数 $T$"
              cellPx={cellPx}
              rowLabelWidth={38}
              colGroups={stateColGroups}
              rowItems={stateRowItems}
              onZoom={() =>
                onZoom({
                  title: 'KDA：递推状态矩阵 $S_t$（$O(1)$ 常数显存）',
                  shapeText: `$d_k=${spec.kHeadDim} \\times (${spec.qHeads}\\text{ 头} \\times d_v=${spec.vHeadDim})$`,
                  subtitle: '$K/V$ 历史全部经 $\\operatorname{Diag}(\\alpha_t)(I - \\beta_t k_t k_t^\\top)$ 擦除 $+ \\beta_t k_t v_t^\\top$ 写入折叠进固定维度 $S_t$',
                  colGroups: stateColGroups,
                  rowItems: stateRowItems,
                })
              }
            />
            <span className={styles.flowOp}>
              <small><MathText text="$o_t = S_t^\top q_t$ → Gated Norm" /></small>
              ⟶
            </span>
            {buildOOutMatrix(bundle.valueDim, '状态输出 $O$')}
            <span className={styles.flowOp}>×</span>
            {buildWoMatrix('$W_O$', '门控后线性输出权重')}
            <span className={styles.flowOp}>=</span>
            <ArchCellMatrix
              title="输出 $Y$"
              shapeText={`${outRowItems.length}×${bundle.hidden}`}
              subtitle="与上下文长度 $T$ 完全解耦"
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={outColGroups}
              rowItems={outRowItems}
            />
          </div>
        </div>
      </div>
    )
  }

  if (arch === 'csa2') {
    const csaRowLabelW = bundle.csaCompressRatio <= 2 ? 96 : 112
    const csa2WqCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `Q${h}`,
      cols: spec.qHeadDim,
      color: '#3b5ba5',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))
    const compInputRows = bundle.csaCompressRatio * bundle.hidden
    const compWeightRows: MatrixRowItem[] = Array.from({ length: compInputRows }, (_, r) => {
      const tokOffset = Math.floor(r / bundle.hidden)
      const isStart = r % bundle.hidden === 0
      return {
        label: isStart ? `词+${tokOffset}` : '',
        title: `源层单通道 Compressor 输入第 ${tokOffset} 个相邻 Token 的隐藏维`,
      }
    })
    const compWeightCols: MatrixColGroup[] = [
      { label: 'W_kv', cols: spec.kHeadDim, color: '#be185d', highlighted: true },
      { label: 'W_idx', cols: spec.vHeadDim, color: '#6d28d9', highlighted: true },
    ]
    const farCols: MatrixColGroup[] = [
      { label: 'FP4', cols: spec.kHeadDim, color: '#bf4b6a', highlighted: true },
      { label: 'idx', cols: spec.vHeadDim, color: '#6d3fb3', highlighted: true, alwaysScanned: true },
    ]
    const farRows: MatrixRowItem[] = spec.csaSlots.map(slot => {
      const isSel = csaSelectedSet.has(slot.slotIndex)
      return {
        label: slot.label,
        highlighted: bundle.activeCsaSlot === slot.slotIndex,
        sparseSkipped: isDecode && !isSel,
        sparseSelected: isDecode && isSel,
        title: `${slot.label}（源层 FP4 长程主 KV + MXFP4 索引，跨层共享）`,
        onClick: () => (isDecode ? onToggleCsaSlot(slot.slotIndex) : onSelectToken(slot.tokenIndices[0])),
      }
    })
    const swaCols: MatrixColGroup[] = [
      { label: 'FP8', cols: spec.kHeadDim, color: '#0e7490', highlighted: true },
    ]
    const swaStart = Math.max(0, bundle.displayedTokens - spec.csa2SwaWindow)
    const swaRows: MatrixRowItem[] = Array.from({ length: spec.csa2SwaWindow }, (_, i) => {
      const tokIdx = swaStart + i
      const ch = bundle.tokenChars[tokIdx] ?? '·'
      return {
        label: `${tokIdx} ${ch}`,
        isTail: true,
        highlighted: tokIdx === bundle.activeToken,
        title: `近端 FP8 SWA 无损窗口 Token ${tokIdx}「${ch}」`,
        onClick: () => onSelectToken(tokIdx),
      }
    })
    const wOaRows: MatrixRowItem[] = Array.from({ length: bundle.csaPrimaryCols }, (_, r) => ({ label: `c${r}` }))
    const wOaCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
      label: `H${h}`,
      cols: bundle.valueDim,
      color: '#be185d',
      highlighted: h === bundle.activeHead,
      dimmed: h !== bundle.activeHead,
      onClick: () => onSelectHead(h),
    }))

    return (
      <div className={styles.flowWrap}>
        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text="1. 跨层源层（kv_source）单通道压缩权重 + 远端 FP4 主 KV / MXFP4 索引 + 近端 FP8 SWA" />
          </span>
          <div className={styles.projectionRows}>
            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="输入 $X$"
                shapeText={`${xRowItems.length}×${bundle.hidden}`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={xColGroups}
                rowItems={xRowItems}
              />
              <span className={styles.flowOp}>×</span>
              <ArchCellMatrix
                title="$W_Q$"
                shapeText={`${bundle.hidden}×(${spec.qHeads}×${spec.qHeadDim})`}
                subtitle="无 $W^{UK}/W^{UV}$，直接免吸收查询"
                cellPx={cellPx}
                rowLabelWidth={32}
                colGroups={csa2WqCols}
                rowItems={hiddenWeightRows}
                isWeight
              />
              <span className={styles.flowOp}>=</span>
              <ArchCellMatrix
                title="$Q$（跨层复用共享 KV）"
                shapeText={`${xRowItems.length}×(${spec.qHeads}×${spec.qHeadDim})`}
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={qColGroups}
                rowItems={xRowItems}
              />
            </div>

            <div className={styles.flowChain}>
              <ArchCellMatrix
                title="仅源层 Compressor $[W_{kv} \odot \sigma(W_{\text{gate}}) \mid W_{\text{idx}}]$"
                shapeText={`(${bundle.csaCompressRatio}×${bundle.hidden})×(${spec.kHeadDim}+${spec.vHeadDim})`}
                subtitle="单通道无 overlap、无 APE；其余层直接共享"
                cellPx={Math.min(cellPx, 8)}
                rowLabelWidth={34}
                colGroups={compWeightCols}
                rowItems={compWeightRows}
                rowGroupSize={bundle.hidden}
                isWeight
              />
              <span className={styles.flowOp}>
                <small>FP4 / MXFP4</small>
                ⟶
              </span>
              <ArchCellMatrix
                title="远端 FP4 主 KV + MXFP4 索引"
                shapeText={`${spec.csaSlots.length}×(${spec.kHeadDim}+${spec.vHeadDim})`}
                subtitle={isDecode ? 'QLI 粗筛候选块 $\\to$ QSLI 精排 Top-$K$' : '$288$ B 主 KV + $68$ B 索引，跨层复用'}
                cellPx={cellPx}
                rowLabelWidth={csaRowLabelW}
                colGroups={farCols}
                rowItems={farRows}
                onZoom={() =>
                  onZoom({
                    title: 'CSA2：跨层共享远端 FP4 主 KV + MXFP4 索引',
                    shapeText: `${spec.csaSlots.length} 行 × (${spec.kHeadDim} FP4 + ${spec.vHeadDim} MXFP4)`,
                    subtitle: '仅少数 kv_source 层建表，其余层跨层复用；Decode 走 QLI 粗筛 $\\to$ QSLI 精排两级漏斗',
                    colGroups: farCols,
                    rowItems: farRows,
                  })
                }
              />
              <span className={styles.flowOp}>+</span>
              <ArchCellMatrix
                title="近端 FP8 SWA 窗口"
                shapeText={`${swaRows.length}×${spec.kHeadDim}`}
                subtitle="保近端无损精度（$528$ B/row）"
                cellPx={cellPx}
                rowLabelWidth={46}
                colGroups={swaCols}
                rowItems={swaRows}
                dashedOutline
              />
            </div>
          </div>
        </div>

        <div className={styles.flowStage}>
          <span className={styles.flowStageTag}>
            <MathText text="2. 两级漏斗稀疏 MQA（QLI $\to$ QSLI + 远端 FP4 + 近端 FP8 SWA）与分组低秩输出权重（$W_{O,a} \to W_{O,b}$）" />
          </span>
          <div className={styles.flowChain}>
            {buildOOutMatrix(bundle.csaPrimaryCols, '宽头输出 $O$')}
            <span className={styles.flowOp}>×</span>
            <ArchCellMatrix
              title="分组降维权重 $W_{O,a}$"
              shapeText={`${bundle.csaPrimaryCols}×(${spec.qHeads}×${bundle.valueDim})`}
              cellPx={cellPx}
              rowLabelWidth={30}
              colGroups={wOaCols}
              rowItems={wOaRows}
              isWeight
            />
            <span className={styles.flowOp}>×</span>
            {buildWoMatrix('$W_{O,b}$', '映射回隐藏维 $H$')}
            <span className={styles.flowOp}>=</span>
            <ArchCellMatrix
              title="输出 $Y$"
              shapeText={`${outRowItems.length}×${bundle.hidden}`}
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={outColGroups}
              rowItems={outRowItems}
            />
          </div>
        </div>
      </div>
    )
  }

  // CSA deep-dive flow with explicit weights: W_Q, Compressor [W_kv, W_gate | W_idx], and Grouped Low-Rank W_{O,a} -> W_{O,b}
  const csaRowLabelW = bundle.csaCompressRatio <= 2 ? 96 : 112
  const csaWqCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
    label: `Q${h}`,
    cols: spec.qHeadDim,
    color: '#3b5ba5',
    highlighted: h === bundle.activeHead,
    dimmed: h !== bundle.activeHead,
    onClick: () => onSelectHead(h),
  }))
  const compInputRows = bundle.csaCompressRatio * bundle.hidden
  const compWeightRows: MatrixRowItem[] = Array.from({ length: compInputRows }, (_, r) => {
    const tokOffset = Math.floor(r / bundle.hidden)
    const isStart = r % bundle.hidden === 0
    return {
      label: isStart ? `词+${tokOffset}` : '',
      title: `Compressor 输入第 ${tokOffset} 个相邻 Token 的隐藏维切片`,
    }
  })
  const compWeightCols: MatrixColGroup[] = [
    { label: 'W_kv', cols: bundle.csaPrimaryCols, color: '#0f766e', highlighted: true },
    { label: 'W_idx', cols: bundle.csaAuxCols, color: '#6d28d9', highlighted: true },
  ]
  const csaCols: MatrixColGroup[] = [
    { label: 'KṼ', cols: bundle.csaPrimaryCols, color: '#008368', highlighted: true },
    {
      label: 'idx',
      cols: bundle.csaAuxCols,
      color: '#6d3fb3',
      highlighted: true,
      alwaysScanned: true,
    },
  ]
  const csaRowItems: MatrixRowItem[] = spec.csaSlots.map(slot => {
    const isSel = csaSelectedSet.has(slot.slotIndex)
    return {
      label: slot.label,
      highlighted: bundle.activeCsaSlot === slot.slotIndex,
      sparseSkipped: isDecode && !isSel,
      sparseSelected: isDecode && isSel,
      title: `${slot.label}（由 ${bundle.csaCompressRatio} 个 Token 门控压缩而成；${isDecode ? '点击切换 QLI Top-K 选中状态' : '点击追踪首 Token'}）`,
      onClick: () => (isDecode ? onToggleCsaSlot(slot.slotIndex) : onSelectToken(slot.tokenIndices[0])),
    }
  })
  const tailCols: MatrixColGroup[] = [
    { label: 'Tail', cols: bundle.csaPrimaryCols, color: '#d97706', highlighted: true },
  ]
  const tailRowItems: MatrixRowItem[] = spec.csaTailSlots.map(t => ({
    label: t.label,
    highlighted: bundle.activeToken === t.tokenIndex,
    isTail: true,
    title: `未凑满 ${bundle.csaCompressRatio} 个的尾部原始 Token，暂存 Tail 缓存`,
    onClick: () => onSelectToken(t.tokenIndex),
  }))
  const wOaRows: MatrixRowItem[] = Array.from({ length: bundle.csaPrimaryCols }, (_, r) => ({ label: `c${r}` }))
  const wOaCols: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => ({
    label: `H${h}`,
    cols: bundle.valueDim,
    color: '#be185d',
    highlighted: h === bundle.activeHead,
    dimmed: h !== bundle.activeHead,
    onClick: () => onSelectHead(h),
  }))

  return (
    <div className={styles.flowWrap}>
      <div className={styles.flowStage}>
        <span className={styles.flowStageTag}>
          <MathText
            text={`1. 投影权重 $W_Q$ 与 $${bundle.csaCompressRatio}:1$ 门控压缩器权重（$T=${bundle.displayedTokens}$ 行 $\\to ${spec.csaSlots.length}$ 压缩行${
              spec.csaTailSlots.length > 0 ? ` $+ ${spec.csaTailSlots.length}$ Tail` : ''
            }）`}
          />
        </span>
        <div className={styles.projectionRows}>
          <div className={styles.flowChain}>
            <ArchCellMatrix
              title="输入 $X$"
              shapeText={`${xRowItems.length}×${bundle.hidden}`}
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={xColGroups}
              rowItems={xRowItems}
            />
            <span className={styles.flowOp}>×</span>
            <ArchCellMatrix
              title="$W_Q$"
              shapeText={`${bundle.hidden}×(${spec.qHeads}×${spec.qHeadDim})`}
              subtitle="直接投出宽头 $Q$（无 $W^{UK}/W^{UV}$）"
              cellPx={cellPx}
              rowLabelWidth={32}
              colGroups={csaWqCols}
              rowItems={hiddenWeightRows}
              isWeight
            />
            <span className={styles.flowOp}>=</span>
            <ArchCellMatrix
              title="$Q$（免吸收直连）"
              shapeText={`${xRowItems.length}×(${spec.qHeads}×${spec.qHeadDim})`}
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={qColGroups}
              rowItems={xRowItems}
            />
          </div>

          <div className={styles.flowChain}>
            <ArchCellMatrix
              title="原始序列 $X$"
              shapeText={`${bundle.displayedTokens}×${bundle.hidden}`}
              subtitle={`每 $${bundle.csaCompressRatio}$ 行拼接成组`}
              cellPx={cellPx}
              rowLabelWidth={46}
              colGroups={xColGroups}
              rowItems={kvRowItemsStandard}
            />
            <span className={styles.flowOp}>
              <small><MathText text={`$${bundle.csaCompressRatio}$ 行拼接 ×`} /></small>
              ⟶
            </span>
            <ArchCellMatrix
              title="Compressor 权重 $[W_{kv} \odot \sigma(W_{\text{gate}}) \mid W_{\text{idx}}]$"
              shapeText={`(${bundle.csaCompressRatio}×${bundle.hidden})×(${bundle.csaPrimaryCols}+${bundle.csaAuxCols})`}
              subtitle="粗横线分隔相邻 $r$ 个 Token 的输入权重"
              cellPx={Math.min(cellPx, 8)}
              rowLabelWidth={34}
              colGroups={compWeightCols}
              rowItems={compWeightRows}
              rowGroupSize={bundle.hidden}
              isWeight
              onZoom={() =>
                onZoom({
                  title: 'CSA：Compressor 门控压缩权重',
                  shapeText: `(${bundle.csaCompressRatio} × ${bundle.hidden}) × (${bundle.csaPrimaryCols} + ${bundle.csaAuxCols})`,
                  subtitle: '将相邻 $r$ 个 Token 联合压为 $1$ 行共享 $\\widetilde{KV}$ 与 QLI 索引键 $k_{\\text{idx}}$',
                  colGroups: compWeightCols,
                  rowItems: compWeightRows,
                  rowGroupSize: bundle.hidden,
                  isWeight: true,
                })
              }
            />
            <span className={styles.flowOp}>=</span>
            <div className={styles.csaCacheStack}>
              <ArchCellMatrix
                title="压缩 KV Cache $[\widetilde{KV}\,(K=V) \mid k_{\text{idx}}]$"
                shapeText={`${spec.csaSlots.length}×(${bundle.csaPrimaryCols}+${bundle.csaAuxCols})`}
                subtitle={
                  isDecode
                    ? `$k_{\\text{idx}}$ 全扫，$\\widetilde{KV}$ 仅读 Top-$${Math.min(bundle.csaTopK, spec.csaSlots.length)}$ 行（可点击行切换）`
                    : '$K=V$ 同源共享宽单头，高度缩为 $1/r$'
                }
                cellPx={cellPx}
                rowLabelWidth={csaRowLabelW}
                colGroups={csaCols}
                rowItems={csaRowItems}
                onZoom={() =>
                  onZoom({
                    title: 'CSA：压缩 KV Cache $[\\widetilde{KV}\\,(K=V) \\mid k_{\\text{idx}}]$',
                    shapeText: `${spec.csaSlots.length} × (${bundle.csaPrimaryCols} + ${bundle.csaAuxCols})`,
                    subtitle: `每 $${bundle.csaCompressRatio}$ 个相邻 Token 压为 $1$ 行，$K/V$ 同源共享，附带 QLI 索引键`,
                    colGroups: csaCols,
                    rowItems: csaRowItems,
                  })
                }
              />
              {tailRowItems.length > 0 && (
                <ArchCellMatrix
                  title="Tail 尾缓存（未配对原始 Token）"
                  shapeText={`${tailRowItems.length}×${bundle.csaPrimaryCols}`}
                  subtitle={`凑齐 $${bundle.csaCompressRatio}$ 个后触发 Compressor 写入上方主 Cache`}
                  cellPx={cellPx}
                  rowLabelWidth={csaRowLabelW}
                  colGroups={tailCols}
                  rowItems={tailRowItems}
                  dashedOutline
                />
              )}
            </div>
          </div>
        </div>
      </div>

      <div className={styles.flowStage}>
        <span className={styles.flowStageTag}>
          <MathText text="2. 免吸收原生单头 MQA（QLI Top-$K$ + Tail + $\text{attn\_sink}$）与分组低秩输出权重（$W_{O,a} \to W_{O,b}$）" />
        </span>
        <div className={styles.flowChain}>
          {buildOOutMatrix(bundle.csaPrimaryCols, '宽头输出 $O$')}
          <span className={styles.flowOp}>×</span>
          <ArchCellMatrix
            title="分组降维权重 $W_{O,a}$"
            shapeText={`${bundle.csaPrimaryCols}×(${spec.qHeads}×${bundle.valueDim})`}
            subtitle="按组压窄宽头输出维"
            cellPx={cellPx}
            rowLabelWidth={30}
            colGroups={wOaCols}
            rowItems={wOaRows}
            isWeight
          />
          <span className={styles.flowOp}>×</span>
          {buildWoMatrix('$W_{O,b}$', '映射回隐藏维 $H$')}
          <span className={styles.flowOp}>=</span>
          <ArchCellMatrix
            title="输出 $Y$"
            shapeText={`${outRowItems.length}×${bundle.hidden}`}
            subtitle="分组低秩输出控参"
            cellPx={cellPx}
            rowLabelWidth={46}
            colGroups={outColGroups}
            rowItems={outRowItems}
          />
        </div>
      </div>
    </div>
  )
}
