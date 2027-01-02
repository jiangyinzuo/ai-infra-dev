import { Fragment, useState, type ReactNode } from 'react'
import type { Config, Side, Stage } from '../../core/layout.ts'
import { rowLabel } from '../../format.ts'
import {
  buildLayerwiseLeaderMatrix,
  findNearestPutStepConfig,
  previewGroupMemcacheEntries,
  stackedLeaderDecision,
  type BlockWriteSlot,
  type KeySegment,
  type LayerwiseGroupKind,
  type MemcacheBlockEntry,
  type PoolStoreSummary,
  type PutStepTarget,
} from '../../features/parallelism/kvPool.ts'
import leaderStyles from './MemcacheLeaderMatrix.module.css'
import summaryStyles from './MemcacheLeaderSummary.module.css'
import styles from './MemcacheKeyTable.module.css'

const STACKED_GROUP_TABS: { kind: LayerwiseGroupKind; label: string; mode: 'TP_STEP' | 'TP_RANK'; hint: string }[] = [
  { kind: 'main-dcp', label: '主 KV（DCP 切分）', mode: 'TP_STEP', hint: 'MLA / SFA 主注意力层（dcp_sharded=True，KeyHeadMode.TP_STEP）' },
  { kind: 'non-dcp-attn', label: 'DCP=1 普通组（Draft 层）', mode: 'TP_STEP', hint: '如 Eagle3/DSpark GQA Draft 层（DCP=1，align_state=False，KeyHeadMode.TP_STEP）' },
  { kind: 'non-dcp-align', label: 'DCP=1 Align-State（Mamba）', mode: 'TP_RANK', hint: '如 tp_replicated=True 的 Mamba / PLE 递归状态组（DCP=1，KeyHeadMode.TP_RANK）' },
  { kind: 'sharded-mamba', label: 'Sharded Mamba（按 PCP 切头）', mode: 'TP_RANK', hint: 'group_id in sharded_mamba_group_ids（Layerwise 下 KeyHeadMode.TP_RANK）' },
]

interface LeaderSummaryNode {
  id: string
  text: ReactNode
  code?: string
  putStepAction?: PutStepTarget
  highlight?: string
  children?: LeaderSummaryNode[]
}

interface LeaderSummaryGroup {
  title: string
  modeBadge: 'TP_STEP' | 'TP_RANK'
  modeText: string
  modeFormula?: string
  modeNote?: string
  points: LeaderSummaryNode[]
}

const LEADER_SUMMARY_GROUPS: LeaderSummaryGroup[] = [
  {
    title: '传统 Attention',
    modeBadge: 'TP_STEP',
    modeText: 'KeyHeadMode = TP_STEP',
    modeFormula: 'head_or_tp_rank = tp_rank // put_step',
    modeNote: '每个 head_or_tp_rank 对应独立的池化 Key',
    points: [
      {
        id: 'tp-head',
        text: 'TP 同时切 Q Head 和 KV Head',
        children: [
          { id: 'tp-put1', text: '切得开 KV Head', code: 'put_step = 1', putStepAction: 'eq1' },
          {
            id: 'tp-putn',
            text: '切不开 KV Head（GQA KV Head 不够分需要复制 KV Head、MLA 等效 num_kv_head = 1 等）',
            code: 'put_step > 1',
            putStepAction: 'gt1',
          },
          {
            id: 'tp-groups',
            text: '每个逻辑块中，一个 dcp_rank 实际写的 KV 份数（head_or_tp_rank 组数）',
            code: 'TP // put_step',
          },
        ],
      },
      {
        id: 'dcp-token',
        text: 'DCP 切 token 序列',
        children: [
          {
            id: 'dcp-sharded',
            text: (
              <>
                所以不同的 DCP rank 永远不会有重复 KV。逻辑上每个 dcp_rank 都要写自己
                <strong>独立</strong>
                的 KV，但具体实现方式有两种情况：
              </>
            ),
            children: [
              {
                id: 'dcp-own',
                text: '常规情况：不同 dcp_rank 写不同池化 Key，',
                highlight: '独立 GVA 对象，offset 0',
                children: [
                  { id: 'dcp-own-copy', text: '传给 MemCache.batch_copy 时，各分片独立 GVA 基地址，offset = 0' },
                ],
              },
              {
                id: 'dcp-shared',
                text: '特例：MemCache Layerwise 且 PCP = 1、DCP > 1、put_step > 1，',
                highlight: '共享大 GVA 对象（共享同一个 Key，按 dcp_rank 偏移）',
                children: [
                  {
                    id: 'dcp-shared-legacy',
                    text: '历史包袱：老的 Key 格式是 model@group@hash@head_or_tp_rank，没有 dcp_rank；dcp_size > 1 且 put_step > 1（head_or_tp_rank = tp_rank // put_step）会撞 Key，临时用共享大 GVA 对象方案规避',
                  },
                  { id: 'dcp-shared-copy', text: '传给 MemCache.batch_copy 时，共享 GVA 基地址，offset 不同' },
                ],
              },
            ],
          },
          {
            id: 'dcp-draft-exception',
            text: '特例：模型开了 DCP、但局部 Attention 组（Draft 层）DCP=1（dcp_sharded=False）',
            code: '_is_layerwise_save_owner 全员放行 → _layerwise_save_mask 按 crc32(key) 跨 PCP×put_step 均摊',
          },
        ],
      },
    ],
  },
  {
    title: 'Mamba 等 Linear Attention',
    modeBadge: 'TP_RANK',
    modeText: 'KeyHeadMode = TP_RANK',
    modeFormula: 'head_or_tp_rank = tp_rank',
    modeNote: '每个 TP rank 对应独立的池化 Key',
    points: [
      {
        id: 'mamba-sharded',
        text: '常规情况（tp_replicated = False，标准 Mamba / 线性注意力 / KDA）',
        children: [
          {
            id: 'mamba-sharded-detail',
            text: '按 TP × PCP 切权重与状态头（Mamba 层矩阵乘法上 TP=1, PCP=2 与 TP=2, PCP=1 等价）',
            code: 'return True 全员写',
          },
        ],
      },
      {
        id: 'mamba-align',
        text: '特例（tp_replicated = True，如 PLE 的 align_state 组，dcp_sharded = False）',
        children: [
          {
            id: 'mamba-align-same',
            text: '实际上 PCP × TP 个 rank 存储的是同一份状态',
          },
          {
            id: 'mamba-align-key',
            text: '但池化层设置了 KeyHeadMode = TP_RANK，仍然按 tp_rank 独立创建 Key',
          },
          {
            id: 'mamba-align-dup',
            text: 'PCP rank 间去重，但 TP rank 间没去重，实际冗余存储 TP 份 Key',
            code: '_layerwise_save_mask 跨 PCP 按 Block 哈希均摊（tp_replicas = 1）',
            children: [
              {
                id: 'mamba-align-small',
                text: '小对象，冗余可以忽略',
              },
            ],
          },
        ],
      },
    ],
  },
]

function SummaryNodesList({
  nodes,
  depth = 0,
  config,
  currentPutStep,
  onConfigure,
}: {
  nodes: LeaderSummaryNode[]
  depth?: number
  config?: Config
  currentPutStep: number
  onConfigure?: (changes: Partial<Config>) => void
}) {
  const listCls = depth === 0 ? summaryStyles.leaderSummarySubList : summaryStyles.leaderSummaryLeafList
  return (
    <ul className={listCls}>
      {nodes.map(node => {
        const patch = node.putStepAction && config ? findNearestPutStepConfig(config, node.putStepAction) : null
        const isCurrentTarget =
          node.putStepAction === 'eq1'
            ? currentPutStep === 1
            : node.putStepAction === 'gt1'
              ? currentPutStep > 1
              : false
        return (
          <li key={node.id}>
            <span>{node.text}</span>
            {node.highlight && <span className={summaryStyles.summaryHighlight}>{node.highlight}</span>}
            {node.code && (
              <>
                {' → '}
                {node.putStepAction && onConfigure && config ? (
                  <button
                    type="button"
                    disabled={isCurrentTarget || !patch}
                    className={`${summaryStyles.summaryActionBtn}${isCurrentTarget ? ` ${summaryStyles.summaryActionBtnActive}` : ''}`}
                    title={
                      isCurrentTarget
                        ? `当前配置已满足（put_step = ${currentPutStep}）`
                        : patch
                          ? `点击快速切换至最接近配置：${patch.summary}`
                          : '无可用切换配置'
                    }
                    onClick={() => patch && onConfigure(patch.changes)}
                  >
                    <span>{node.code}</span>
                    <span className={summaryStyles.summaryActionCue} aria-hidden="true">
                      {isCurrentTarget ? '✓' : '↗'}
                    </span>
                  </button>
                ) : (
                  <code className={leaderStyles.leaderFormulaCode}>{node.code}</code>
                )}
              </>
            )}
            {node.children && (
              <SummaryNodesList
                nodes={node.children}
                depth={depth + 1}
                config={config}
                currentPutStep={currentPutStep}
                onConfigure={onConfigure}
              />
            )}
          </li>
        )
      })}
    </ul>
  )
}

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
  const range = rowLabel(positions)
  const raw = positions.map(p => chars[p] ?? '').join('')
  const text = raw.length <= 6 ? raw : `${raw.slice(0, 5)}…`
  return { range, text }
}

function formatSlotTooltip(slot: BlockWriteSlot, chars: string[]): string {
  if (slot.ellipsis) return slot.label
  const globalSpan = slot.blockStart <= slot.blockEnd ? `${slot.blockStart}–${slot.blockEnd}` : '—'
  if (!slot.positions.length) {
    return `${slot.label}（${slot.logicalLabel}，全局 token ${globalSpan}）· 本卡此尾块未分到 token`
  }
  const tokenText = slot.positions.map(p => chars[p] ?? '').join('')
  const stateText = slot.writes ? '实际写入 MemCache' : '本地持有但跳过写入'
  return `${slot.label}（${slot.logicalLabel}，全局 token ${globalSpan}）· 本卡物理块 token ${rowLabel(slot.positions)}「${tokenText}」· ${stateText}`
}

export function MemcacheKeyTable({
  config,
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
  onConfigure,
}: {
  config?: Config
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
  onConfigure?: (changes: Partial<Config>) => void
}) {
  const [groupKind, setGroupKind] = useState<LayerwiseGroupKind>('main-dcp')
  const showReaders = readerStage.side === 'D' || !compact
  const leaderMatrix = summary.mode !== 'bulk-pool-key'
    ? buildLayerwiseLeaderMatrix(writerStage, groupKind)
    : null
  const activeGroupKind: LayerwiseGroupKind = leaderMatrix?.groupKind ?? 'main-dcp'
  const displayedEntries =
    activeGroupKind === 'main-dcp'
      ? entries
      : previewGroupMemcacheEntries(writerStage, readerStage, activeGroupKind)
  const uniqueKeys = new Set(displayedEntries.map(e => e.key)).size
  const clipped = activeGroupKind === 'main-dcp' && totalEntryCount !== undefined && totalEntryCount > entries.length
  const activeTabLabel = STACKED_GROUP_TABS.find(t => t.kind === activeGroupKind)?.label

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
            {clipped
              ? `当前可见 ${displayedEntries.length} / 共 ${totalEntryCount} 条写入`
              : `${displayedEntries.length} 条分片写入`}
            {' → '}
            <b>{uniqueKeys} 个 MemCache Key</b>
            {uniqueKeys < displayedEntries.length && '（同块多 dcp_rank 共享 Key / GVA）'}
          </span>
        </div>
        <div className={styles.note}>{summary.objectLayoutNote}</div>
      </div>

      {leaderMatrix && (
        <div className={leaderStyles.leaderPanel} aria-label="Layerwise 写池分工与写主矩阵">
          <div className={leaderStyles.leaderHeader}>
            <span className={leaderStyles.leaderTag}>两级写池分工 · _is_layerwise_save_owner/leader + _layerwise_save_mask</span>
            <span className={leaderStyles.leaderRule}>
              <b>{leaderMatrix.branchTitle}</b>
              {' ⇒ '}
              <code>{leaderMatrix.formulaText}</code>
            </span>
            <span className={leaderStyles.leaderStats}>
              <b>{leaderMatrix.statsSummary}</b>
              {leaderMatrix.isBalanced && leaderMatrix.regime === 'stacked-dcp-eq-pcp' && (
                <em className={leaderStyles.balancedChip}>TP 均衡：每列 {leaderMatrix.tpLeaderCounts[0]} 次</em>
              )}
              {leaderMatrix.usesBlockMask && (
                <em className={leaderStyles.balancedChip}>按 Block 哈希轮换（_layerwise_save_mask）</em>
              )}
            </span>
          </div>
          {leaderMatrix.isStackedPcpDcp && (
            <div className={leaderStyles.groupTabs} role="tablist" aria-label="Stacked PCP+DCP 下的 Cache Group 类型">
              <span className={leaderStyles.groupTabsLabel}>Cache Group 分支：</span>
              {STACKED_GROUP_TABS.map(tab => (
                <button
                  key={tab.kind}
                  type="button"
                  role="tab"
                  aria-selected={leaderMatrix.groupKind === tab.kind}
                  title={tab.hint}
                  className={`${leaderStyles.groupTab}${leaderMatrix.groupKind === tab.kind ? ` ${leaderStyles.groupTabOn}` : ''}`}
                  onClick={() => setGroupKind(tab.kind)}
                >
                  <span>{tab.label}</span>
                  <code className={`${leaderStyles.groupTabMode} ${tab.mode === 'TP_RANK' ? leaderStyles.modeRank : leaderStyles.modeStep}`}>
                    {tab.mode}
                  </code>
                </button>
              ))}
            </div>
          )}
          <div className={summaryStyles.pipelineStrip} aria-label="两级写池决策流">
            <div
              className={`${summaryStyles.pipelineCard} ${
                leaderMatrix.savePipeline.ownerStage.state === 'active'
                  ? summaryStyles.pipelineCardOwnerActive
                  : summaryStyles.pipelineCardPass
              }`}
            >
              <div className={summaryStyles.pipelineCardHead}>
                <span className={summaryStyles.pipelineStepNum}>Stage 1 · 卡级筛选</span>
                <code className={summaryStyles.pipelineFn}>{leaderMatrix.savePipeline.ownerStage.fn}</code>
                <span
                  className={`${summaryStyles.pipelineStatePill} ${
                    leaderMatrix.savePipeline.ownerStage.state === 'active'
                      ? summaryStyles.pillOwnerActive
                      : summaryStyles.pillPass
                  }`}
                >
                  {leaderMatrix.savePipeline.ownerStage.role}
                </span>
              </div>
              <code className={summaryStyles.pipelineExpr}>{leaderMatrix.savePipeline.ownerStage.expr}</code>
              <div className={summaryStyles.pipelineDetail}>{leaderMatrix.savePipeline.ownerStage.detail}</div>
            </div>
            <div className={summaryStyles.pipelineArrow} aria-hidden="true">→</div>
            <div
              className={`${summaryStyles.pipelineCard} ${
                leaderMatrix.savePipeline.maskStage.state === 'active'
                  ? summaryStyles.pipelineCardMaskActive
                  : summaryStyles.pipelineCardBypass
              }`}
            >
              <div className={summaryStyles.pipelineCardHead}>
                <span className={summaryStyles.pipelineStepNum}>Stage 2 · 块级分摊</span>
                <code className={summaryStyles.pipelineFn}>{leaderMatrix.savePipeline.maskStage.fn}</code>
                <span
                  className={`${summaryStyles.pipelineStatePill} ${
                    leaderMatrix.savePipeline.maskStage.state === 'active'
                      ? summaryStyles.pillMaskActive
                      : summaryStyles.pillBypass
                  }`}
                >
                  {leaderMatrix.savePipeline.maskStage.role}
                </span>
              </div>
              <code className={summaryStyles.pipelineExpr}>{leaderMatrix.savePipeline.maskStage.expr}</code>
              <div className={summaryStyles.pipelineDetail}>{leaderMatrix.savePipeline.maskStage.detail}</div>
            </div>
          </div>
          <div className={leaderStyles.leaderExample}>
            <div className={leaderStyles.leaderMetaRow}>
              <span className={leaderStyles.leaderMetaItem}>
                <span className={leaderStyles.leaderMetaLabel}>唯一 PoolKey</span>
                <code className={leaderStyles.leaderCoordCode}>{leaderMatrix.keyCoord}</code>
                {leaderMatrix.keyCoordNote && (
                  <span className={leaderStyles.leaderMetaSub}>{leaderMatrix.keyCoordNote}</span>
                )}
              </span>
              {leaderMatrix.isHybridPreview && activeTabLabel && (
                <em className={leaderStyles.previewNotice}>下方 Key 明细表已联动切换为 Group 1 · {activeTabLabel}</em>
              )}
            </div>
            <div className={leaderStyles.leaderMetaRow}>
              <span className={leaderStyles.leaderMetaItem}>
                <span className={leaderStyles.leaderMetaLabel}>KeyHeadMode</span>
                <code
                  className={`${leaderStyles.keyHeadModeBadge} ${
                    leaderMatrix.keyHeadMode.mode === 'TP_RANK' ? leaderStyles.modeRank : leaderStyles.modeStep
                  }`}
                >
                  {leaderMatrix.keyHeadMode.code}
                </code>
                <code className={leaderStyles.leaderFormulaCode}>{leaderMatrix.keyHeadMode.formula}</code>
                <span className={leaderStyles.leaderReplicaRule}>· {leaderMatrix.keyHeadMode.tpReplicaNote}</span>
              </span>
            </div>
            <div className={leaderStyles.leaderMetaRow}>
              <span className={leaderStyles.leaderMetaItem}>
                <span className={leaderStyles.leaderMetaLabel}>典型例子</span>
                <span className={leaderStyles.leaderScenarioText}>{leaderMatrix.exampleNote}</span>
              </span>
            </div>
            <ul className={leaderStyles.leaderBullets}>
              {leaderMatrix.exampleBullets.map(item => (
                <li key={item.label}>
                  <span className={leaderStyles.leaderBulletDot} aria-hidden="true">•</span>
                  <span className={leaderStyles.leaderBulletAxis}>{item.label}</span>
                  <span className={leaderStyles.leaderBulletText}>{item.text}</span>
                </li>
              ))}
            </ul>
          </div>
          {leaderMatrix.showModExplain && (
            <div className={leaderStyles.leaderExplain}>
              <span className={leaderStyles.leaderExplainItem}>
                <code>tp_rank % put_step</code>
                <span>我是这组相同 KVCache 里的第几号 TP 副本？</span>
              </span>
              <span className={leaderStyles.leaderExplainEq} aria-hidden="true">==</span>
              <span className={leaderStyles.leaderExplainItem}>
                <code>dcp_rank % put_step</code>
                <span>当前这个 <code>dcp_rank</code> 分片，轮到第几号 TP 副本负责写池？</span>
              </span>
            </div>
          )}
          <div className={styles.blockMaskLegend}>
            <div className={styles.blockSizeDefinitions}>
              <div className={styles.blockSizeDefRow}>
                <code className={styles.blockSizeDefKey}>effective_block_size</code>
                <span className={styles.blockSizeDefEq}>= {leaderMatrix.blockSizeLegend.effectiveBlockFormula}</span>
                <span className={styles.blockSizeDefText}>→ {leaderMatrix.blockSizeLegend.effectiveBlockMeaning}</span>
              </div>
              <div className={styles.blockSizeDefRow}>
                <code className={styles.blockSizeDefKey}>block_size</code>
                <span className={styles.blockSizeDefEq}>= {leaderMatrix.blockSizeLegend.physicalBlockFormula}</span>
                <span className={styles.blockSizeDefText}>→ {leaderMatrix.blockSizeLegend.physicalBlockMeaning}</span>
              </div>
              <div className={styles.blockSizeDefRow}>
                <code className={styles.blockSizeDefKey}>num_blocks</code>
                <span className={styles.blockSizeDefEq}>= {leaderMatrix.blockSizeLegend.numBlocksFormula}</span>
                <span className={styles.blockSizeDefText}>→ {leaderMatrix.blockSizeLegend.numBlocksMeaning}</span>
              </div>
            </div>
            <div className={styles.blockLegendSwatches}>
              <span className={styles.legendChipWrite}>
                {leaderMatrix.blockSizeLegend.dcpSharded
                  ? 'Physical Block 0 / Logical Block 0 · shard 0 ✓'
                  : 'Physical Block 0 / Logical Block 0 · 整块 ✓'}
              </span>
              <span>染色块 = 本卡实际写入 MemCache（格内为本卡物理块实际存的 token）</span>
              <span className={styles.legendSep} aria-hidden="true">·</span>
              <span className={styles.legendChipSkip}>
                {leaderMatrix.blockSizeLegend.dcpSharded
                  ? 'Physical Block 1 / Logical Block 1 · shard 0'
                  : 'Physical Block 1 / Logical Block 1 · 整块'}
              </span>
              <span>未染色块 = 本卡本地持有但跳过写入</span>
            </div>
          </div>
          <div className={leaderStyles.leaderGridWrap}>
            <table className={leaderStyles.leaderGrid}>
              <thead>
                <tr>
                  <th className={leaderStyles.leaderCorner}>PCP \ TP</th>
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
                    <th scope="row" className={leaderStyles.leaderRowHead}>
                      <span>pcp={row.pcpRank}</span>
                      {row.rowSub && <small>{row.rowSub}</small>}
                    </th>
                    {row.cells.map(cell => {
                      const isFocused = focusedRankId === cell.rank.id
                      const hasBlockSlots = Boolean(cell.blockSlots?.length)
                      const cls = [
                        leaderStyles.leaderCell,
                        hasBlockSlots
                          ? cell.isLeader
                            ? leaderStyles.leaderCellMask
                            : leaderStyles.leaderCellSkip
                          : cell.isLeader
                            ? leaderStyles.leaderCellOn
                            : leaderStyles.leaderCellSkip,
                        isFocused ? leaderStyles.leaderCellFocus : '',
                      ].filter(Boolean).join(' ')
                      return (
                        <td key={cell.rank.id}>
                          <button
                            type="button"
                            className={cls}
                            title={cell.tooltip}
                            onClick={() => onSelectRank?.(writerStage.side, cell.rank.id)}
                          >
                            <span className={leaderStyles.leaderCellTop}>
                              <span className={leaderStyles.leaderCellName}>
                                {!leaderMatrix.usesBlockMask && cell.isLeader ? '★ ' : ''}{writerStage.side}{cell.rank.id}
                              </span>
                              <code className={leaderStyles.leaderCellExpr}>
                                {cell.writeShareBadge ?? cell.cellExpr}
                              </code>
                            </span>
                            {hasBlockSlots ? (
                              <span className={styles.blockSlotsRow} aria-label="逻辑 KV Block 与包含的 token">
                                {cell.blockSlots!.map((slot, idx) => {
                                  if (slot.ellipsis) {
                                    return (
                                      <span
                                        key={`${slot.label}-${idx}`}
                                        className={styles.blockSlotEllipsis}
                                        title={slot.label}
                                      >
                                        {slot.label}
                                      </span>
                                    )
                                  }
                                  const maxChips = slot.positions.some(p => p >= 100) ? 3 : 4
                                  const overflow = slot.positions.length > maxChips
                                  const visiblePositions = overflow
                                    ? slot.positions.slice(0, maxChips - 1)
                                    : slot.positions
                                  const hiddenCount = slot.positions.length - visiblePositions.length
                                  const globalRange = slot.blockStart <= slot.blockEnd ? `${slot.blockStart}–${slot.blockEnd}` : ''
                                  return (
                                    <span
                                      key={`${slot.label}-${idx}`}
                                      className={slot.writes ? styles.blockSlotWrite : styles.blockSlotSkip}
                                      title={formatSlotTooltip(slot, chars)}
                                    >
                                      <span className={styles.blockSlotHead}>
                                        <span className={styles.blockSlotTitle}>{slot.label}</span>
                                        {slot.writes && (
                                          <span className={styles.blockSlotCheck} aria-hidden="true">✓</span>
                                        )}
                                      </span>
                                      <span className={styles.blockSlotSub}>
                                        <span className={styles.blockSlotLogical}>{slot.logicalLabel}</span>
                                        {globalRange && (
                                          <span className={styles.blockSlotGlobalSpan}>{globalRange}</span>
                                        )}
                                      </span>
                                      <span className={styles.blockSlotTokens}>
                                        {visiblePositions.length > 0 ? (
                                          <>
                                            {visiblePositions.map(pos => (
                                              <span key={pos} className={styles.blockTokenChip}>
                                                <span className={styles.blockTokenIdx}>{pos}</span>
                                                <span className={styles.blockTokenChar}>{chars[pos] ?? ''}</span>
                                              </span>
                                            ))}
                                            {hiddenCount > 0 && (
                                              <span className={styles.blockTokenMore}>+{hiddenCount}</span>
                                            )}
                                          </>
                                        ) : (
                                          <span className={styles.blockSlotEmpty}>无分片 token</span>
                                        )}
                                      </span>
                                    </span>
                                  )
                                })}
                              </span>
                            ) : null}
                            <span className={leaderStyles.leaderCellKey}>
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
                  <th scope="row" className={leaderStyles.leaderFootHead}>
                    {leaderMatrix.usesBlockMask ? '写块数' : '写主次数'}
                  </th>
                  {leaderMatrix.tpLeaderCounts.map((count, t) => (
                    <td key={t} className={leaderMatrix.isBalanced ? leaderStyles.leaderCountBalanced : leaderStyles.leaderCount}>
                      {count} {leaderMatrix.footUnit}
                    </td>
                  ))}
                </tr>
              </tfoot>
            </table>
          </div>
          <div className={summaryStyles.leaderSummary} aria-label="KVCache 选主总结">
            <div className={summaryStyles.leaderSummaryTitle}>总结</div>
            <ul className={summaryStyles.leaderSummaryList}>
              {LEADER_SUMMARY_GROUPS.map(group => (
                <li key={group.title}>
                  <div className={summaryStyles.leaderSummaryGroupHead}>
                    <strong>{group.title}</strong>
                    <code
                      className={`${leaderStyles.keyHeadModeBadge} ${
                        group.modeBadge === 'TP_RANK' ? leaderStyles.modeRank : leaderStyles.modeStep
                      }`}
                    >
                      {group.modeText}
                    </code>
                    {group.modeFormula && (
                      <code className={leaderStyles.leaderFormulaCode}>{group.modeFormula}</code>
                    )}
                    {group.modeNote && <span className={leaderStyles.leaderMetaSub}>，{group.modeNote}</span>}
                  </div>
                  <SummaryNodesList
                    nodes={group.points}
                    config={config}
                    currentPutStep={leaderMatrix.putStep}
                    onConfigure={onConfigure}
                  />
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      <div className={styles.tableWrap}>
        <table className={styles.table}>
          <thead>
            <tr>
              <th>逻辑 / 物理 KV 块 &amp; Token</th>
              <th>写卡{showReaders ? ' → 读卡' : ''}</th>
              <th>MemCache 完整 Key</th>
              <th>对象布局 / 偏移</th>
            </tr>
          </thead>
          <tbody>
            {displayedEntries.map(entry => {
              const isFocused = entry.positions.includes(activePos)
              const posInfo = formatPositions(entry.positions, chars)
              const leaderInfo = activeGroupKind === 'main-dcp' && summary.mode === 'gva-stacked-cp-v3'
                ? stackedLeaderDecision(writerStage, entry.writer)
                : null
              const readerText = entry.readers.length === 0
                ? '—'
                : entry.readers.length <= 4
                  ? entry.readers.map(r => `${readerStage.side}${r.id}`).join(',')
                  : `${readerStage.side}${entry.readers[0].id}..(${entry.readers.length}卡)`
              return (
                <tr
                  key={`${activeGroupKind}-${entry.blockIdx}-${entry.dcpRank}-${entry.headOrTpRank}-${entry.writer.id}`}
                  className={isFocused ? styles.rowFocus : undefined}
                  onClick={() => onSelectToken(entry.positions[0])}
                  title={`点击追踪位置 ${entry.positions[0]}「${chars[entry.positions[0]] ?? ''}」 · ${entry.valueNote}`}
                >
                  <td className={styles.colBlock}>
                    <span className={styles.blockBadge}>
                      {activeGroupKind === 'main-dcp' && writerStage.dcp > 1
                        ? `Logical Block ${entry.blockIdx} · shard ${entry.dcpRank}`
                        : `Physical / Logical Block ${entry.blockIdx}`}
                    </span>
                    <span className={styles.posRange}>{posInfo.range}</span>
                    {posInfo.text && <span className={styles.posChars}>「{posInfo.text}」</span>}
                  </td>
                  <td className={styles.colRank}>
                    <span className={styles.writerPill} title={leaderInfo?.tooltip ?? entry.valueNote}>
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
