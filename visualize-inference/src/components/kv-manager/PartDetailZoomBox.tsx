import type { ComponentPart, SpecViewDetail } from '../../features/kv-manager/kvFormatSpecs.ts'
import { formatByteSize } from '../../features/kv-manager/kvManagerModel.ts'
import type { DetailCell, PartDetailModel } from '../../features/kv-manager/kvZoomContract.ts'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './PartDetailZoomBox.module.css'

interface Props {
  spec: SpecViewDetail
  part: ComponentPart
  detail: PartDetailModel
}

function NzKvComparisonDiagram({ spec, part }: { spec: SpecViewDetail; part: ComponentPart }) {
  const nzChunks = Math.max(1, Math.floor(part.rowBytes / 32))
  const cols = nzChunks <= 4 ? Array.from({ length: nzChunks }, (_, i) => i) : [0, 1, -1, nzChunks - 1]
  const n = spec.tokenSlots
  const lastTok = Math.max(0, n - 1)
  const rows = [
    { label: 'token 0', idx: 0 },
    { label: 'token 1', idx: 1 },
    { label: `token ${lastTok}`, idx: lastTok, afterEllipsis: true },
  ]
  const gridCols = { gridTemplateColumns: `repeat(${cols.length}, minmax(0, 1fr))` }

  return (
    <div className={styles.nzCompare} aria-label="Logical ND 与 Physical PA_NZ 物理访存顺序对比">
      <div className={styles.nzPanel}>
        <div className={styles.nzPanelHead}>
          <b>Logical ND</b>
          <span>[N={n}, D={part.rowBytes}]</span>
        </div>
        <div className={styles.nzMatrixWrap}>
          <div className={styles.nzRowWithLabel}>
            <span className={styles.nzCorner} />
            <div className={styles.nzColHeads} style={gridCols}>
              {cols.map((c, idx) => (
                <span key={`nd-h-${idx}`}>{c < 0 ? '···' : `d${c * 32}`}</span>
              ))}
            </div>
          </div>
          <div className={styles.nzRowWithLabel}>
            <div className={styles.nzRowGutter} aria-hidden="true">
              <span>token 0</span>
              <span>token 1</span>
              <span className={styles.nzGutterEllipsis}>···</span>
              <span>token {lastTok}</span>
            </div>
            <div className={styles.nzGrid} style={{ borderColor: part.color }}>
              {rows.map((r, rIdx) => (
                <div key={`nd-r-${r.idx}`}>
                  {r.afterEllipsis && <div className={styles.nzEllipsisRow}>···</div>}
                  <div
                    className={styles.nzRow}
                    style={{ ...gridCols, borderBottom: rIdx === rows.length - 1 ? 'none' : '1px solid #cbd5e1' }}
                  >
                    {cols.map((c, cIdx) => (
                      <span
                        key={`nd-c-${cIdx}`}
                        className={styles.nzCell}
                        style={{
                          borderRight: cIdx === cols.length - 1 ? 'none' : '1px solid #cbd5e1',
                          background:
                            c < 0
                              ? '#f8fafc'
                              : c % 2 === 1
                                ? `color-mix(in srgb, ${part.color} 15%, white)`
                                : `color-mix(in srgb, ${part.color} 6%, white)`,
                        }}
                      >
                        {c < 0 ? '·' : r.afterEllipsis ? '…' : r.idx * nzChunks + c}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
        <span className={styles.nzCaption}>行优先 (→)：先扫完 1 个 token 的 D 维</span>
      </div>

      <div className={styles.nzArrowCol} aria-hidden="true">
        <span>C0=32B</span>
        <b>→</b>
      </div>

      <div className={styles.nzPanel}>
        <div className={styles.nzPanelHead}>
          <b style={{ color: part.color }}>Physical PA_NZ</b>
          <span>[D/32={nzChunks}, N, 32]</span>
        </div>
        <div className={styles.nzMatrixWrap}>
          <div className={styles.nzColHeads} style={gridCols}>
            {cols.map((c, idx) => (
              <span key={`nz-h-${idx}`}>{c < 0 ? '···' : `NZ ${c}`}</span>
            ))}
          </div>
          <div className={styles.nzGrid} style={{ borderColor: part.color }}>
            {rows.map((r, rIdx) => (
              <div key={`nz-r-${r.idx}`}>
                {r.afterEllipsis && <div className={styles.nzEllipsisRow}>···</div>}
                <div
                  className={styles.nzRow}
                  style={{ ...gridCols, borderBottom: rIdx === rows.length - 1 ? 'none' : '1px solid #cbd5e1' }}
                >
                  {cols.map((c, cIdx) => (
                    <span
                      key={`nz-c-${cIdx}`}
                      className={styles.nzCell}
                      style={{
                        borderRight: cIdx === cols.length - 1 ? 'none' : `1px solid ${part.color}`,
                        background:
                          c < 0
                            ? '#f8fafc'
                            : c % 2 === 1
                              ? `color-mix(in srgb, ${part.color} 15%, white)`
                              : `color-mix(in srgb, ${part.color} 6%, white)`,
                      }}
                    >
                      {c < 0 ? '·' : c * n + r.idx}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
        <span className={styles.nzCaption}>NZ 分形 (↓)：每 32 B 先沿 N 连续攒满</span>
      </div>
    </div>
  )
}

function NzScaleFragDiagram({ kind, part }: { kind: 'k_scale_6d' | 'v_scale_6d'; part: ComponentPart }) {
  const isK = kind === 'k_scale_6d'
  const rowAxis = isK ? 'token' : 'dim'
  const colEven = isK ? 'even (dim 0–31)' : 'even (token 0–31)'
  const colOdd = isK ? 'odd (dim 32–63)' : 'odd (token 32–63)'
  const title = isK
    ? 'frag 0 内部 [16, 2] 分形块（沿 head_dim 每 32 维 1 B E8M0）'
    : 'frag 0 内部 [16, 2] 分形块（沿 token 维每 32 token 1 B E8M0）'

  return (
    <div className={styles.scaleFragWrap} aria-label={title}>
      <span className={styles.scaleFragTitle}>{title}</span>
      <div className={styles.scaleFragTable}>
        <div className={styles.scaleFragCorner} />
        <div className={styles.scaleFragColHead}>{colEven}</div>
        <div className={styles.scaleFragColHead}>{colOdd}</div>
        {[0, 1, -1, 15].map((idx, rIdx) =>
          idx < 0 ? (
            <div key="sf-e" className={styles.scaleFragEllipsis}>
              ··· 其余 13 行 ({rowAxis} 2–14) ···
            </div>
          ) : (
            <div key={`sf-${idx}`} className={styles.scaleFragRowGroup}>
              <span className={styles.scaleFragRowLabel}>
                {rowAxis} {idx}
              </span>
              <span
                className={styles.scaleFragCell}
                style={{
                  borderTop: rIdx === 0 ? `1px solid ${part.color}` : '1px solid #cbd5e1',
                  borderLeft: `1px solid ${part.color}`,
                  borderRight: 'none',
                  borderBottom: rIdx === 3 ? `1px solid ${part.color}` : 'none',
                  background: `color-mix(in srgb, ${part.color} 7%, white)`,
                }}
              >
                E8M0 (+{idx * 2} B)
              </span>
              <span
                className={styles.scaleFragCell}
                style={{
                  borderTop: rIdx === 0 ? `1px solid ${part.color}` : '1px solid #cbd5e1',
                  borderLeft: '1px solid #cbd5e1',
                  borderRight: `1px solid ${part.color}`,
                  borderBottom: rIdx === 3 ? `1px solid ${part.color}` : 'none',
                  background: `color-mix(in srgb, ${part.color} 15%, white)`,
                }}
              >
                E8M0 (+{idx * 2 + 1} B)
              </span>
            </div>
          ),
        )}
      </div>
    </div>
  )
}

function ContiguousCellStrip({
  cells,
  color,
  anchor,
  highlightFirst,
}: {
  cells: DetailCell[]
  color: string
  anchor?: string
  highlightFirst?: boolean
}) {
  return (
    <div data-wt-anchor={anchor} className={styles.cellStrip} style={{ borderColor: color }}>
      {cells.map((cell, idx) => (
        <div
          key={cell.id}
          className={`${styles.cell}${cell.ellipsis ? ` ${styles.cellEllipsis}` : ''}`}
          style={{
            borderRight: idx === cells.length - 1 ? 'none' : '1px solid #cbd5e1',
            background: cell.ellipsis
              ? '#f8fafc'
              : highlightFirst && idx === 0
                ? `color-mix(in srgb, ${color} 22%, white)`
                : idx % 2 === 1
                  ? `color-mix(in srgb, ${color} 14%, white)`
                  : `color-mix(in srgb, ${color} 6%, white)`,
          }}
        >
          <b style={cell.ellipsis ? undefined : { color }}>{cell.title}</b>
          <span>{cell.sub}</span>
          {cell.offsetLabel && <small>{cell.offsetLabel}</small>}
        </div>
      ))}
    </div>
  )
}

export function PartDetailZoomBox({ spec, part, detail }: Props) {
  const { scopeLabel, cells, footerText, footerTip, nzVisualKind, outerHeadStrip, totalBytes } = detail

  return (
    <div className={styles.wrap} aria-label={`${part.label} 内部连续字节排布`}>
      <div className={styles.bar}>
        <b style={{ color: part.color }}>
          {part.label} ({formatByteSize(totalBytes)})
        </b>
        <span className={styles.meta}>{scopeLabel}</span>
      </div>

      {outerHeadStrip ? (
        <>
          <ContiguousCellStrip
            cells={outerHeadStrip.cells}
            color={part.color}
            anchor="part-zoom-box"
            highlightFirst
          />
          <div className={styles.innerHeadCue}>
            ↓ 展开单个 head 0（{formatByteSize(outerHeadStrip.headBytes)}）：{outerHeadStrip.headCount} ×{' '}
            {formatByteSize(outerHeadStrip.headBytes)} = {formatByteSize(outerHeadStrip.totalBytes)}
          </div>
          {nzVisualKind === 'kv_5d' && <NzKvComparisonDiagram spec={spec} part={part} />}
          {(nzVisualKind === 'k_scale_6d' || nzVisualKind === 'v_scale_6d') && (
            <NzScaleFragDiagram kind={nzVisualKind} part={part} />
          )}
          <ContiguousCellStrip cells={cells} color={part.color} />
        </>
      ) : (
        <>
          {nzVisualKind === 'kv_5d' && <NzKvComparisonDiagram spec={spec} part={part} />}
          {(nzVisualKind === 'k_scale_6d' || nzVisualKind === 'v_scale_6d') && (
            <NzScaleFragDiagram kind={nzVisualKind} part={part} />
          )}
          <ContiguousCellStrip cells={cells} color={part.color} anchor="part-zoom-box" />
        </>
      )}

      <div className={styles.foot}>
        <FormulaTip tip={footerTip}>
          <code className={styles.footCode}>{footerText}</code>
        </FormulaTip>
      </div>
    </div>
  )
}
