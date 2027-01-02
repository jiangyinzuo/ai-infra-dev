import { formatByteSize, type IndexerPackMode, type KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import { FormulaTip } from '../common/FormulaTip.tsx'
import { IndexerPackComparison } from './IndexerPackComparison.tsx'
import kvShared from '../../styles/kvShared.module.css'
import shared from '../../styles/sharedControls.module.css'
import styles from './KvStrideSection.module.css'

type GroupColumn = KvManagerSnapshot['deviceColumns'][number]
type GroupRegion = GroupColumn['regions'][number]

interface Props {
  snap: KvManagerSnapshot
  selectedGroupId: string | null
  hasSelection: boolean
  onPickGroup: (groupId: string) => void
  onSelectPackMode: (mode: IndexerPackMode) => void
}

function RegionSlabVisual({
  region,
  strideBytes,
  multiRegion,
}: {
  region: GroupRegion
  strideBytes: number
  multiRegion: boolean
}) {
  const regionPct = (region.regionBytes / strideBytes) * 100
  const sliceBg = `color-mix(in srgb, ${region.color} 15%, white)`
  const sliceBorder = `color-mix(in srgb, ${region.color} 55%, white)`

  if (!multiRegion && region.layers <= 5) {
    const layerPct = (region.layerBytes / strideBytes) * 100
    return (
      <>
        {Array.from({ length: region.layers }, (_, lIdx) => (
          <div
            key={`${region.id}-${lIdx}`}
            className={styles.layerSlice}
            style={{ height: `${layerPct}%`, background: sliceBg, borderColor: sliceBorder, color: region.color }}
          >
            <span>层 {lIdx + 1}（{formatByteSize(region.layerBytes)}）</span>
          </div>
        ))}
      </>
    )
  }

  return (
    <div
      className={styles.payloadBlock}
      style={{ height: `${regionPct}%`, background: sliceBg, borderColor: sliceBorder, color: region.color }}
      title={`${region.label}：${region.layers} 层 × ${formatByteSize(region.layerBytes)} = ${formatByteSize(region.regionBytes)}`}
    >
      {!multiRegion && regionPct >= 26 ? (
        <>
          <div className={styles.compactSlice} style={{ borderColor: sliceBorder }}>
            层 1（{formatByteSize(region.layerBytes)}）
          </div>
          <div className={styles.compactEllipsis} style={{ borderColor: sliceBorder }}>
            ⋮ 共 {region.layers} 层
          </div>
          <div className={styles.compactSlice}>
            层 {region.layers}（{formatByteSize(region.layerBytes)}）
          </div>
        </>
      ) : regionPct >= 14 ? (
        <div className={styles.regionSlabInner}>
          <b>{region.label}</b>
          <span>
            {region.layers} 层 × {formatByteSize(region.layerBytes)} = {formatByteSize(region.regionBytes)}
          </span>
        </div>
      ) : (
        <div className={styles.compactEllipsis}>
          {region.label}，{region.layers} 层（{formatByteSize(region.regionBytes)}）
        </div>
      )}
    </div>
  )
}

function StrideGroupCard({
  col,
  strideBytes,
  active,
  dim,
  onPickGroup,
}: {
  col: GroupColumn
  strideBytes: number
  active: boolean
  dim: boolean
  onPickGroup: (groupId: string) => void
}) {
  const padPct = (col.padBytes / strideBytes) * 100
  const utilPct = Math.max(0, 100 - col.padPercent)
  const multiRegion = col.regions.length > 1
  const payloadTip =
    col.packFormulaNumeric ??
    `group_payload_bytes = ${col.regions.map(r => `${r.layers} × ${formatByteSize(r.layerBytes)}`).join(' + ')} = ${formatByteSize(col.payloadBytes)}`
  const padTip = `${col.padFormulaNumeric}\npad_ratio = ${formatByteSize(col.padBytes)} / ${formatByteSize(strideBytes)} = ${col.padPercent.toFixed(1)}%`
  const padInlineVisible = col.padBytes > 0 && padPct >= 10

  return (
    <div
      className={`${styles.groupCol}${active ? ` ${styles.groupColActive}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
      onClick={() => onPickGroup(col.id)}
    >
      <div className={styles.groupColHead}>
        <strong style={{ color: col.color }}>{col.label}</strong>
        <span>
          {col.groupCount > 1 ? `${col.groupCount} 组，` : ''}
          每块 {multiRegion ? col.regions.map(r => r.layers).join('+') : col.layersPerGroup} 层，
          <FormulaTip
            tip={col.blocksFormulaTooltip ? `${col.blocksFormulaNumeric}\n${col.blocksFormulaTooltip}` : col.blocksFormulaNumeric}
          >
            blocks_per_request={col.blocksPerRequest}块
          </FormulaTip>
        </span>
      </div>

      <div className={styles.colFormulaBlock}>
        {col.regions.map(region => (
          <FormulaTip key={region.id} tip={region.layerFormulaTooltip} block>
            <div className={styles.regionFormulaGroup}>
              <code className={styles.colFormulaLine}>
                {multiRegion && <i className={styles.regionDot} style={{ background: region.color }} />}
                {region.layerFormulaSymbolic}
              </code>
              <code className={styles.colFormulaNum}>{region.layerFormulaNumeric}</code>
            </div>
          </FormulaTip>
        ))}
        {col.packFormulaNumeric && <code className={styles.colFormulaNum}>{col.packFormulaNumeric}</code>}
        <FormulaTip tip={col.blocksFormulaTooltip} block>
          <code className={styles.colFormulaNum}>{col.blocksFormulaNumeric}</code>
        </FormulaTip>
      </div>

      <div className={styles.slabColumn}>
        {col.regions.map(region => (
          <RegionSlabVisual key={region.id} region={region} strideBytes={strideBytes} multiRegion={multiRegion} />
        ))}
        {col.padBytes > 0 && (
          <div className={styles.padSlice} style={{ height: `${padPct}%` }} title={padTip}>
            {padInlineVisible && (
              <span>
                PAD {formatByteSize(col.padBytes)}（{col.padPercent.toFixed(1)}%）
              </span>
            )}
          </div>
        )}
      </div>

      <div className={styles.groupColFootRow}>
        <FormulaTip tip={payloadTip}>
          <span>有效载荷 {formatByteSize(col.payloadBytes)}</span>
        </FormulaTip>
        <FormulaTip tip={padTip}>
          <span className={col.padBytes > 0 && !padInlineVisible ? styles.padThinText : undefined}>
            {col.padBytes > 0 && !padInlineVisible
              ? `PAD ${formatByteSize(col.padBytes)} (${col.padPercent.toFixed(1)}%)`
              : `利用率 ${col.padBytes === 0 ? '100%' : `${utilPct.toFixed(1)}%`}`}
          </span>
        </FormulaTip>
      </div>
    </div>
  )
}

export function KvStrideSection({ snap, selectedGroupId, hasSelection, onPickGroup, onSelectPackMode }: Props) {
  return (
    <section className={`${shared.card} ${styles.card}`} aria-labelledby="kv-stride-title">
      <div className={kvShared.cardHead}>
        <h2 id="kv-stride-title">统一池物理块步长与分组布局</h2>
        <div className={styles.strideSummary}>
          <FormulaTip tip={`${snap.strideFormulaSymbolic}\n${snap.strideFormulaNumeric}`}>
            <span>
              bytes_per_block=<b>{formatByteSize(snap.strideBytes)}</b>
            </span>
          </FormulaTip>
          <FormulaTip tip={snap.totalDeviceBlocksTooltip}>
            <span>
              单请求 <b>{snap.totalDeviceBlocksPerReq}</b> 块（{formatByteSize(snap.totalDeviceBytesPerReq)}）
            </span>
          </FormulaTip>
          <FormulaTip tip={`${snap.padFormula}\n${snap.totalPadTooltip}`}>
            <span className={snap.totalPadBytesPerReq > 0 ? styles.padWarn : styles.padZero}>
              步长 PAD <b>{formatByteSize(snap.totalPadBytesPerReq)}</b>（{snap.padPercent.toFixed(1)}%）
            </span>
          </FormulaTip>
        </div>
      </div>

      <div className={kvShared.formulaStrip}>
        <div className={`${kvShared.formulaChip} ${styles.formulaBlock}`}>
          <code>{snap.strideFormulaSymbolic}</code>
          <code className={styles.formulaSub}>{snap.strideFormulaNumeric}</code>
        </div>
        {snap.layersPerGroupFormula && (
          <FormulaTip tip={snap.layersPerGroupTooltip}>
            <code className={kvShared.formulaChip}>{snap.layersPerGroupFormula}</code>
          </FormulaTip>
        )}
      </div>

      <div className={styles.layoutSections}>
        {snap.layoutSections.map(sec => (
          <div
            key={sec.id}
            className={styles.layoutSection}
            style={{ borderColor: `color-mix(in srgb, ${sec.accentColor} 32%, #dce5ef)` }}
          >
            <div className={styles.layoutSectionHead}>
              <i className={styles.layoutSectionDot} style={{ background: sec.accentColor }} />
              <h3>{sec.title}</h3>
            </div>

            {sec.id === 'mla_indexer' && snap.indexerPackingComparison ? (
              <IndexerPackComparison comparison={snap.indexerPackingComparison} onSelectMode={onSelectPackMode} />
            ) : (
              <div className={styles.columnsGrid}>
                {sec.columns.map(col => {
                  const active = selectedGroupId === col.id
                  const dim = hasSelection && selectedGroupId !== null && !active
                  return (
                    <StrideGroupCard
                      key={col.id}
                      col={col}
                      strideBytes={snap.strideBytes}
                      active={active}
                      dim={dim}
                      onPickGroup={onPickGroup}
                    />
                  )
                })}
              </div>
            )}

            {sec.hostColumn && sec.hostFormula && (
              <div
                className={`${styles.hostFooter}${selectedGroupId === sec.hostColumn.id ? ` ${styles.groupColActive}` : ''}`}
                onClick={() => onPickGroup(sec.hostColumn!.id)}
              >
                <strong>{sec.hostColumn.label}（独立 Host 池，不占 HBM 步长）</strong>
                <span className={styles.hostFormulaRow}>
                  <FormulaTip tip={snap.hostFormulaTooltip}>
                    <code className={styles.hostFormulaCode}>{sec.hostFormula}</code>
                  </FormulaTip>
                  <code className={styles.hostFormulaCode}>{sec.hostColumn.blocksFormulaNumeric}</code>
                  <span>
                    每块 {sec.hostColumn.layersPerGroup} 层，
                    <FormulaTip tip={sec.hostColumn.blocksFormulaNumeric}>
                      blocks_per_request={sec.hostColumn.blocksPerRequest}块
                    </FormulaTip>
                    （
                    <FormulaTip
                      tip={`host_total_bytes = blocks_per_request × host_bytes_per_block = ${sec.hostColumn.blocksPerRequest} × ${formatByteSize(sec.hostColumn.payloadBytes)} = ${formatByteSize(sec.hostColumn.blocksPerRequest * sec.hostColumn.payloadBytes)}`}
                    >
                      {formatByteSize(sec.hostColumn.blocksPerRequest * sec.hostColumn.payloadBytes)}
                    </FormulaTip>
                    ）
                  </span>
                </span>
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  )
}
