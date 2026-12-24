import { Fragment, useState } from 'react'
import type { Side, Stage } from '../core/layout.ts'
import {
  buildLayerwiseLeaderMatrix,
  stackedLeaderDecision,
  type KeySegment,
  type LayerwiseGroupKind,
  type MemcacheBlockEntry,
  type PoolStoreSummary,
} from '../features/kvPool.ts'
import styles from './MemcacheKeyTable.module.css'

const STACKED_GROUP_TABS: { kind: LayerwiseGroupKind; label: string; mode: 'TP_STEP' | 'TP_RANK'; hint: string }[] = [
  { kind: 'main-dcp', label: '主 KV（DCP 切分）', mode: 'TP_STEP', hint: 'MLA / SFA 主注意力层（dcp_sharded=True，KeyHeadMode.TP_STEP）' },
  { kind: 'non-dcp-attn', label: 'DCP=1 普通组（Draft 层）', mode: 'TP_STEP', hint: '如 Eagle3/DSpark GQA Draft 层（DCP=1，align_state=False，KeyHeadMode.TP_STEP）' },
  { kind: 'non-dcp-align', label: 'DCP=1 Align-State（Mamba）', mode: 'TP_RANK', hint: '如 tp_replicated=True 的 Mamba / PLE 递归状态组（DCP=1，KeyHeadMode.TP_RANK）' },
  { kind: 'sharded-mamba', label: 'Sharded Mamba（按 PCP 切头）', mode: 'TP_RANK', hint: 'group_id in sharded_mamba_group_ids（Layerwise 下 KeyHeadMode.TP_RANK）' },
]

const segmentClass: Record<KeySegment['kind'], string> = {
  model: styles.segModel,
  dcp: styles.segDcp,
  head: styles.segHead,
  layout: styles.segLayout,
  meta: styles.segMeta,
  hash: styles.segHash,
  layer: styles.segLayer,
}

export function KeySegmentsView({ segments }: { segments: KeySegment[] }) {
  return (
    <span className={styles.keyCode}>
      {segments.map((seg, idx) => {
        const parts = seg.text.split(/(?=@)/)
        return (
          <span key={idx} className={segmentClass[seg.kind]}>
            {parts.map((part, pIdx) => (
              <Fragment key={pIdx}>
                {part.startsWith('@') && (idx > 0 || pIdx > 0) && <wbr />}
                {part}
              </Fragment>
            ))}
          </span>
        )
      })}
    </span>
  )
}

function formatPositions(positions: number[], chars: string[]): { range: string; text: string } {
  if (!positions.length) return { range: '', text: '' }
  const first = positions[0]
  const last = positions[positions.length - 1]
  const contiguous = positions.length === last - first + 1
  const range = first === last
    ? `${first}`
    : contiguous
      ? `${first}–${last}`
      : positions.join(',')
  const raw = positions.map(p => chars[p] ?? '').join('')
  const text = raw.length <= 6 ? raw : `${raw.slice(0, 5)}…`
  return { range, text }
}

export function MemcacheKeyTable({
  writerStage,
  readerStage,
  summary,
  entries,
  totalEntryCount,
  activePos,
  chars,
  activity,
  compact = false,
  focusedRankId,
  onSelectToken,
  onSelectRank,
}: {
  writerStage: Stage
  readerStage: Stage
  summary: PoolStoreSummary
  entries: MemcacheBlockEntry[]
  totalEntryCount?: number
  activePos: number
  chars: string[]
  activity?: 'writing' | 'reading' | 'resident' | 'pending'
  compact?: boolean
  focusedRankId?: number
  onSelectToken: (pos: number) => void
  onSelectRank?: (side: Side, id: number) => void
}) {
  const [groupKind, setGroupKind] = useState<LayerwiseGroupKind>('main-dcp')
  const uniqueKeys = new Set(entries.map(e => e.key)).size
  const showReaders = readerStage.side === 'D' || !compact
  const clipped = totalEntryCount !== undefined && totalEntryCount > entries.length
  const leaderMatrix = summary.mode !== 'bulk-pool-key'
    ? buildLayerwiseLeaderMatrix(writerStage, groupKind)
    : null

  const statusPill =
    activity === 'writing'
      ? { text: '正在写入', cls: styles.statusWriting }
      : activity === 'reading'
        ? { text: '正在读取', cls: styles.statusReading }
        : activity === 'resident'
          ? { text: '已驻留', cls: styles.statusResident }
          : activity === 'pending'
            ? { text: '待写入', cls: styles.statusPending }
            : null

  return (
    <div className={`${styles.panel}${compact ? ` ${styles.compact}` : ''}`} aria-label="MemCache KVCache Key 明细表">
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          {statusPill && <span className={`${styles.status} ${statusPill.cls}`}>{statusPill.text}</span>}
          <strong className={styles.title}>MemCache 后端 · {summary.modeTitle}</strong>
          <span className={styles.count}>
            {clipped ? `当前可见 ${entries.length} / 共 ${totalEntryCount} 条写入` : `${entries.length} 条分片写入`}
            {' → '}
            <b>{uniqueKeys} 个 MemCache Key</b>
            {uniqueKeys < entries.length && '（同块多 dcp_rank 共享 Key / GVA）'}
          </span>
        </div>
        <div className={styles.note}>{summary.objectLayoutNote}</div>
      </div>

      {leaderMatrix && (
        <div className={styles.leaderPanel} aria-label="Layerwise 写主选举矩阵">
          <div className={styles.leaderHeader}>
            <span className={styles.leaderTag}>写主选举 · _is_layerwise_save_owner / _leader</span>
            <span className={styles.leaderRule}>
              <b>{leaderMatrix.branchTitle}</b>
              {' ⇒ '}
              <code>{leaderMatrix.formulaText}</code>
            </span>
            <span className={styles.leaderStats}>
              共 <b>{leaderMatrix.totalLeaders}</b> / {writerStage.pcp * writerStage.tp} 卡参与写池
              {leaderMatrix.isBalanced && leaderMatrix.regime === 'stacked-dcp-eq-pcp' && (
                <em className={styles.balancedChip}>TP 均衡：每列 {leaderMatrix.tpLeaderCounts[0]} 次</em>
              )}
              {leaderMatrix.regime === 'pcp-block-mask' && (
                <em className={styles.balancedChip}>按 Block 哈希轮换</em>
              )}
            </span>
          </div>
          {leaderMatrix.isStackedPcpDcp && (
            <div className={styles.groupTabs} role="tablist" aria-label="Stacked PCP+DCP 下的 Cache Group 类型">
              <span className={styles.groupTabsLabel}>Cache Group 分支：</span>
              {STACKED_GROUP_TABS.map(tab => (
                <button
                  key={tab.kind}
                  type="button"
                  role="tab"
                  aria-selected={leaderMatrix.groupKind === tab.kind}
                  title={tab.hint}
                  className={`${styles.groupTab}${leaderMatrix.groupKind === tab.kind ? ` ${styles.groupTabOn}` : ''}`}
                  onClick={() => setGroupKind(tab.kind)}
                >
                  <span>{tab.label}</span>
                  <code className={`${styles.groupTabMode} ${tab.mode === 'TP_RANK' ? styles.modeRank : styles.modeStep}`}>
                    {tab.mode}
                  </code>
                </button>
              ))}
            </div>
          )}
          <div className={styles.leaderExample}>
            <div className={styles.leaderMetaRow}>
              <span className={styles.leaderMetaItem}>
                <span className={styles.leaderMetaLabel}>唯一 PoolKey</span>
                <code className={styles.leaderCoordCode}>{leaderMatrix.keyCoord}</code>
                {leaderMatrix.keyCoordNote && (
                  <span className={styles.leaderMetaSub}>{leaderMatrix.keyCoordNote}</span>
                )}
              </span>
              {leaderMatrix.isHybridPreview && (
                <em className={styles.previewNotice}>辅助组选主预览（下方 Key 明细表仍为主 KV）</em>
              )}
            </div>
            <div className={styles.leaderMetaRow}>
              <span className={styles.leaderMetaItem}>
                <span className={styles.leaderMetaLabel}>KeyHeadMode</span>
                <code
                  className={`${styles.keyHeadModeBadge} ${
                    leaderMatrix.keyHeadMode.mode === 'TP_RANK' ? styles.modeRank : styles.modeStep
                  }`}
                >
                  {leaderMatrix.keyHeadMode.code}
                </code>
                <code className={styles.leaderFormulaCode}>{leaderMatrix.keyHeadMode.formula}</code>
                <span className={styles.leaderReplicaRule}>· {leaderMatrix.keyHeadMode.tpReplicaNote}</span>
              </span>
            </div>
            <div className={styles.leaderMetaRow}>
              <span className={styles.leaderMetaItem}>
                <span className={styles.leaderMetaLabel}>典型例子</span>
                <span className={styles.leaderScenarioText}>{leaderMatrix.exampleNote}</span>
              </span>
            </div>
            <ul className={styles.leaderBullets}>
              {leaderMatrix.exampleBullets.map(item => (
                <li key={item.label}>
                  <span className={styles.leaderBulletDot} aria-hidden="true">•</span>
                  <span className={styles.leaderBulletAxis}>{item.label}</span>
                  <span className={styles.leaderBulletText}>{item.text}</span>
                </li>
              ))}
            </ul>
          </div>
          {leaderMatrix.showModExplain && (
            <div className={styles.leaderExplain}>
              <span className={styles.leaderExplainItem}>
                <code>tp_rank % put_step</code>
                <span>我是这组相同 KVCache 里的第几号 TP 副本？</span>
              </span>
              <span className={styles.leaderExplainEq} aria-hidden="true">==</span>
              <span className={styles.leaderExplainItem}>
                <code>dcp_rank % put_step</code>
                <span>当前这个 <code>dcp_rank</code> 分片，轮到第几号 TP 副本负责写池？</span>
              </span>
            </div>
          )}
          <div className={styles.leaderGridWrap}>
            <table className={styles.leaderGrid}>
              <thead>
                <tr>
                  <th className={styles.leaderCorner}>PCP \ TP</th>
                  {Array.from({ length: writerStage.tp }, (_, t) => (
                    <th key={t}>
                      <span>tp_rank={t}</span>
                      <small>
                        {leaderMatrix.keyHeadMode.mode === 'TP_RANK'
                          ? `head_or_tp_rank = tp_rank = ${t}`
                          : `head_or_tp_rank = tp_rank // put_step = ${Math.floor(t / leaderMatrix.putStep)}`}
                      </small>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {leaderMatrix.rows.map(row => (
                  <tr key={row.pcpRank}>
                    <th scope="row" className={styles.leaderRowHead}>
                      <span>pcp={row.pcpRank}</span>
                      {row.rowSub && <small>{row.rowSub}</small>}
                    </th>
                    {row.cells.map(cell => {
                      const isFocused = focusedRankId === cell.rank.id
                      const cls = [
                        styles.leaderCell,
                        cell.isLeader ? styles.leaderCellOn : styles.leaderCellSkip,
                        isFocused ? styles.leaderCellFocus : '',
                      ].filter(Boolean).join(' ')
                      return (
                        <td key={cell.rank.id}>
                          <button
                            type="button"
                            className={cls}
                            title={cell.tooltip}
                            onClick={() => onSelectRank?.(writerStage.side, cell.rank.id)}
                          >
                            <span className={styles.leaderCellTop}>
                              <span className={styles.leaderCellName}>
                                {cell.isLeader ? '★ ' : ''}{writerStage.side}{cell.rank.id}
                              </span>
                              <code className={styles.leaderCellExpr}>{cell.cellExpr}</code>
                            </span>
                            <span className={styles.leaderCellKey}>
                              (<span className={styles.segHead}>{cell.keyPrimary}</span>
                              {cell.keySecondary && (
                                <>, <span className={styles.segDcp}>{cell.keySecondary}</span></>
                              )})
                            </span>
                          </button>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr>
                  <th scope="row" className={styles.leaderFootHead}>
                    {leaderMatrix.footUnit === '块' ? '分摊块数' : '写主次数'}
                  </th>
                  {leaderMatrix.tpLeaderCounts.map((count, t) => (
                    <td key={t} className={leaderMatrix.isBalanced ? styles.leaderCountBalanced : styles.leaderCount}>
                      {count} {leaderMatrix.footUnit}
                    </td>
                  ))}
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
      )}

      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th>块 / Token</th>
              <th>写卡{showReaders ? ' → 读卡' : ''}</th>
              <th>MemCache 完整 Key</th>
              <th>对象布局 / 偏移</th>
            </tr>
          </thead>
          <tbody>
            {entries.map(entry => {
              const isFocused = entry.positions.includes(activePos)
              const posInfo = formatPositions(entry.positions, chars)
              const leaderInfo = summary.mode === 'gva-stacked-cp-v3'
                ? stackedLeaderDecision(writerStage, entry.writer)
                : null
              const readerText = entry.readers.length === 0
                ? '—'
                : entry.readers.length <= 4
                  ? entry.readers.map(r => `${readerStage.side}${r.id}`).join(',')
                  : `${readerStage.side}${entry.readers[0].id}..(${entry.readers.length}卡)`
              return (
                <tr
                  key={`${entry.blockIdx}-${entry.dcpRank}-${entry.headOrTpRank}`}
                  className={isFocused ? styles.rowFocus : undefined}
                  onClick={() => onSelectToken(entry.positions[0])}
                  title={`点击追踪位置 ${entry.positions[0]}「${chars[entry.positions[0]] ?? ''}」 · ${entry.valueNote}`}
                >
                  <td className={styles.colBlock}>
                    <span className={styles.blockBadge}>B{entry.blockIdx}</span>
                    <span className={styles.posRange}>{posInfo.range}</span>
                    {posInfo.text && <span className={styles.posChars}>「{posInfo.text}」</span>}
                  </td>
                  <td className={styles.colRank}>
                    <span className={styles.writerPill} title={leaderInfo?.tooltip}>
                      {writerStage.side}{entry.writer.id}
                    </span>
                    {showReaders && <span className={styles.readerText}>→ {readerText}</span>}
                  </td>
                  <td className={styles.colKey}>
                    <KeySegmentsView segments={entry.segments} />
                  </td>
                  <td className={styles.colOffset}>
                    <span className={`${styles.offsetPill}${entry.sharedAcrossDcp ? ` ${styles.offsetShared}` : ''}`}>
                      {entry.offsetBadge}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
