import { Fragment } from 'react'
import type { KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import type { KvWorkerSliceView } from '../../features/kv-manager/kvParallelism.ts'
import kvShared from '../../styles/kvShared.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './KvRequestColumns.module.css'

export function LogicalBlockCell({
  reqId,
  entry,
  isNewReq,
  hit,
  dim,
  workerSlice,
  anchorPrefix = '',
  compact = false,
  onPickPhys,
}: {
  reqId: string
  entry: KvManagerSnapshot['requests'][number]['tables'][string][number]
  isNewReq: boolean
  hit: boolean
  dim: boolean
  workerSlice: KvWorkerSliceView
  anchorPrefix?: string
  compact?: boolean
  onPickPhys: (blockId: number) => void
}) {
  const unmapped = entry.physicalBlockId < 0
  const dcpSize = workerSlice.parallel.dcpSize
  const hashTitle = entry.blockHashFull
    ? `vLLM 链式 SHA-256（32 B / 64 hex）：\nSHA-256(parent_block_hash, token_ids, extra_keys)\n= ${entry.blockHashFull}`
    : undefined
  const badge =
    dcpSize > 1 ? (
      <em
        className={styles.dcpChip}
        title={`DCP=${dcpSize}：每逻辑块含 ${workerSlice.logicalBlockSize} tokens，由全部 ${dcpSize} 个 dcp_rank 共享同一 block_id（每卡存 ${workerSlice.physicalBlockSize} tokens）`}
      >
        {entry.sharedPrefix ? `共享, ×${dcpSize} DCP` : `×${dcpSize} DCP分片`}
      </em>
    ) : entry.sharedPrefix ? (
      <em>{reqId === 'req-c' || reqId === 'req-d' ? 'LRU命中' : '共享'}</em>
    ) : null

  return (
    <div
      data-wt-anchor={`${anchorPrefix}log-${reqId}-${entry.logicalIndex}`}
      className={`${styles.logicalCell}${compact ? ` ${styles.logicalCellCompact}` : ''}${
        entry.sharedPrefix ? ` ${styles.logicalShared}` : ''
      }${unmapped ? ` ${styles.logicalPending}` : ''}${hit ? ` ${styles.cellSelected}` : ''}${
        dim ? ` ${styles.cellDim}` : ''
      }`}
      onClick={() => !unmapped && onPickPhys(entry.physicalBlockId)}
    >
      <span className={styles.cellTop}>
        <b>逻辑块{entry.logicalIndex}</b>
        {badge}
      </span>
      <span className={styles.cellMid}>
        Token {entry.tokenStart}–{entry.tokenEnd - 1}
      </span>
      <span className={styles.cellHash} title={hashTitle}>
        {entry.blockHash ?? (isNewReq ? 'hash=None' : '\u00A0')}
      </span>
    </div>
  )
}

function LogicalRequestCard({
  req,
  primaryGroupId,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  workerSlice,
  onPickPhys,
}: {
  req: KvManagerSnapshot['requests'][number]
  primaryGroupId: string
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  workerSlice: KvWorkerSliceView
  onPickPhys: (blockId: number) => void
}) {
  const seqBlocks = req.tables[primaryGroupId] ?? []
  const isNewReq = req.id === 'req-c' || req.id === 'req-d'

  return (
    <div
      data-wt-anchor={`req-box-${req.id}`}
      className={`${styles.reqBox}${isNewReq ? ` ${styles.reqBoxNew}` : ''}`}
    >
      <div className={styles.reqHeader}>
        <strong>{req.label}</strong>
        <FormulaTip tip={req.tokensTooltip}>
          <span>
            num_tokens={req.tokens}，blocks_per_request={req.totalLogicalBlocks}块
          </span>
        </FormulaTip>
      </div>
      <div className={styles.logicalRow}>
        {seqBlocks.map((entry, idx) => {
          const splitAt = Math.floor(seqBlocks.length / 2)
          const hit =
            (entry.physicalBlockId >= 0 && selectedPhysId === entry.physicalBlockId) ||
            (selectedHostId !== null && selectedHostId === entry.hostBlockId) ||
            selectedGroupId === entry.groupId
          return (
            <Fragment key={`${req.id}-${entry.logicalIndex}`}>
              {idx === splitAt && req.omittedMiddleBlocks > 0 && (
                <div
                  className={styles.ellipsisDivider}
                  role="separator"
                  title={`省略中间 ${req.omittedMiddleBlocks} 个逻辑块`}
                >
                  ···
                </div>
              )}
              <LogicalBlockCell
                reqId={req.id}
                entry={entry}
                isNewReq={isNewReq}
                hit={hit}
                dim={hasSelection && !hit}
                workerSlice={workerSlice}
                onPickPhys={onPickPhys}
              />
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}

export function BlockTableGroupRow({
  req,
  col,
  primaryGroupId,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  anchorPrefix = '',
  onPickPhys,
  onPickGroup,
}: {
  req: KvManagerSnapshot['requests'][number]
  col: KvManagerSnapshot['deviceColumns'][number]
  primaryGroupId: string
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  anchorPrefix?: string
  onPickPhys: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  const entries = req.tables[col.id] ?? []
  if (entries.length === 0) return null
  const isSeq =
    col.id.startsWith('full-attn') || col.id === 'mla-indexer' || col.id === 'mla-kpool' || col.id === 'indexer'
  const unmappedText = isReleasedStep ? '已释放' : '待映射'

  return (
    <div className={styles.btRow}>
      <span className={styles.btGroupTag} style={{ background: col.color }} onClick={() => onPickGroup(col.id)}>
        {col.shortLabel}
      </span>
      <div className={styles.btCells}>
        {entries.map((entry, idx) => {
          const splitAt = Math.floor(entries.length / 2)
          const unmapped = entry.physicalBlockId < 0
          const hit =
            (!unmapped && selectedPhysId === entry.physicalBlockId) ||
            selectedGroupId === col.id ||
            (selectedHostId !== null && selectedHostId === entry.hostBlockId)
          const dim = hasSelection && !hit
          return (
            <Fragment key={`${col.id}-${entry.logicalIndex}`}>
              {(isSeq || req.id === 'req-d') && idx === splitAt && req.omittedMiddleBlocks > 0 && (
                <span
                  className={styles.btEllipsisRow}
                  title={`省略中间 ${req.omittedMiddleBlocks} 个逻辑块`}
                  aria-hidden="true"
                >
                  ···
                </span>
              )}
              <span
                data-wt-anchor={col.id === primaryGroupId ? `${anchorPrefix}bt-${req.id}-${entry.logicalIndex}` : undefined}
                className={`${styles.btCell}${unmapped ? ` ${styles.btCellPending}` : ''}${
                  hit ? ` ${styles.cellSelected}` : ''
                }${dim ? ` ${styles.cellDim}` : ''}`}
                style={unmapped ? undefined : { borderColor: col.color }}
                onClick={() => !unmapped && onPickPhys(entry.physicalBlockId)}
              >
                {unmapped
                  ? `逻辑块${entry.logicalIndex}→${unmappedText}`
                  : `逻辑块${entry.logicalIndex}→#${entry.physicalBlockId}`}
                {!unmapped && entry.packedSlotIndex !== null && (
                  <em className={styles.btSlotTag}>[Page {entry.packedSlotIndex}]</em>
                )}
              </span>
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}

export function HostBlockTableRow({
  req,
  hostColumn,
  primaryEntries,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickHost,
  onPickGroup,
}: {
  req: KvManagerSnapshot['requests'][number]
  hostColumn: NonNullable<KvManagerSnapshot['hostColumn']>
  primaryEntries: KvManagerSnapshot['requests'][number]['tables'][string]
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickHost: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  return (
    <div className={styles.btRow}>
      <span
        className={styles.btGroupTag}
        style={{ background: hostColumn.color }}
        onClick={() => onPickGroup(hostColumn.id)}
      >
        {hostColumn.shortLabel}
      </span>
      <div className={styles.btCells}>
        {primaryEntries.map((entry, idx) => {
          const splitAt = Math.floor(primaryEntries.length / 2)
          const hid = entry.hostBlockId
          const hit =
            (selectedHostId !== null && selectedHostId === hid) ||
            selectedPhysId === entry.physicalBlockId ||
            selectedGroupId === hostColumn.id
          const dim = hasSelection && !hit
          return (
            <Fragment key={`h-${entry.logicalIndex}`}>
              {idx === splitAt && req.omittedMiddleBlocks > 0 && (
                <span
                  className={styles.btEllipsisRow}
                  title={`省略中间 ${req.omittedMiddleBlocks} 个逻辑块`}
                  aria-hidden="true"
                >
                  ···
                </span>
              )}
              <span
                className={`${styles.btCell}${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                style={{ borderColor: hostColumn.color }}
                onClick={() => hid !== null && onPickHost(hid)}
              >
                逻辑块{entry.logicalIndex}→Host#{hid}
              </span>
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}

function BlockTableRequestCard({
  req,
  hostColumn,
  diagramColumns,
  primaryGroupId,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
  onPickHost,
  onPickGroup,
}: {
  req: KvManagerSnapshot['requests'][number]
  hostColumn: KvManagerSnapshot['hostColumn']
  diagramColumns: KvManagerSnapshot['deviceColumns']
  primaryGroupId: string
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number) => void
  onPickHost: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  const isNewReq = req.id === 'req-c' || req.id === 'req-d'
  const primaryEntries = req.tables[primaryGroupId] ?? []
  const hasHostRows = primaryEntries.some(e => e.hostBlockId !== null)

  return (
    <div className={`${styles.btReqBox}${isNewReq ? ` ${styles.reqBoxNew}` : ''}`}>
      <div className={styles.btReqHead}>{req.label}</div>
      {hostColumn && hasHostRows && (
        <HostBlockTableRow
          req={req}
          hostColumn={hostColumn}
          primaryEntries={primaryEntries}
          selectedPhysId={selectedPhysId}
          selectedHostId={selectedHostId}
          selectedGroupId={selectedGroupId}
          hasSelection={hasSelection}
          onPickHost={onPickHost}
          onPickGroup={onPickGroup}
        />
      )}
      {diagramColumns.map(col => (
        <BlockTableGroupRow
          key={col.id}
          req={req}
          col={col}
          primaryGroupId={primaryGroupId}
          isReleasedStep={isReleasedStep}
          selectedPhysId={selectedPhysId}
          selectedHostId={selectedHostId}
          selectedGroupId={selectedGroupId}
          hasSelection={hasSelection}
          onPickPhys={onPickPhys}
          onPickGroup={onPickGroup}
        />
      ))}
    </div>
  )
}

export function LogicalBlockColumn({
  snap,
  primaryGroupId,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
}: {
  snap: KvManagerSnapshot
  primaryGroupId: string
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number | null) => void
}) {
  return (
    <div className={kvShared.column}>
      <div className={kvShared.colTitle}>Logical Block（逻辑块，调度视角）</div>
      <div className={styles.reqList}>
        {snap.requests.map(req => (
          <LogicalRequestCard
            key={req.id}
            req={req}
            primaryGroupId={primaryGroupId}
            selectedPhysId={selectedPhysId}
            selectedHostId={selectedHostId}
            selectedGroupId={selectedGroupId}
            hasSelection={hasSelection}
            workerSlice={snap.workerSlice}
            onPickPhys={onPickPhys}
          />
        ))}
      </div>
    </div>
  )
}

export function BlockTableColumn({
  snap,
  diagramColumns,
  primaryGroupId,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
  onPickHost,
  onPickGroup,
}: {
  snap: KvManagerSnapshot
  diagramColumns: KvManagerSnapshot['deviceColumns']
  primaryGroupId: string
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number | null) => void
  onPickHost: (blockId: number | null) => void
  onPickGroup: (groupId: string) => void
}) {
  return (
    <div className={kvShared.column}>
      <div className={kvShared.colTitle}>BlockTable（分组映射表，req_to_blocks）</div>
      <div className={styles.tableList}>
        {snap.requests.map(req => (
          <BlockTableRequestCard
            key={req.id}
            req={req}
            hostColumn={snap.hostColumn}
            diagramColumns={diagramColumns}
            primaryGroupId={primaryGroupId}
            isReleasedStep={isReleasedStep}
            selectedPhysId={selectedPhysId}
            selectedHostId={selectedHostId}
            selectedGroupId={selectedGroupId}
            hasSelection={hasSelection}
            onPickPhys={onPickPhys}
            onPickHost={onPickHost}
            onPickGroup={onPickGroup}
          />
        ))}
      </div>
    </div>
  )
}
