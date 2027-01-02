import { Fragment } from 'react'
import type { KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import type { PdRequestStatusBadge } from '../../features/kv-manager/kvPdWalkthrough.ts'
import kvShared from '../../styles/kvShared.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import { BlockTableGroupRow, HostBlockTableRow, LogicalBlockCell } from './KvRequestColumns.tsx'
import styles from './KvRequestColumns.module.css'

function resolveCardToneClass(
  reqId: string,
  status: PdRequestStatusBadge | undefined,
): string {
  const isWalkthroughReq = reqId === 'req-p' || reqId === 'req-d'
  if (!isWalkthroughReq) return ''
  if (status?.tone === 'lease') return ` ${styles.pdReqCardLease}`
  if (status?.tone === 'waiting') return ` ${styles.pdReqCardWaiting}`
  if (status?.tone === 'destroyed') return ` ${styles.pdReqCardDestroyed}`
  return ` ${styles.reqBoxNew}`
}

export function PdNodeRequestPanel({
  side,
  snap,
  requestStatuses,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
  onPickHost,
  onPickGroup,
}: {
  side: 'prefill' | 'decode'
  snap: KvManagerSnapshot
  requestStatuses: Record<string, PdRequestStatusBadge>
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number) => void
  onPickHost: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  const anchorPrefix = side === 'prefill' ? 'p-' : 'd-'
  const diagramColumns = snap.deviceColumns.filter(col => !col.isTailGroup)
  const primaryGroupId = diagramColumns[0].id
  const ws = snap.workerSlice
  const dcp = ws.parallel.dcpSize
  const stepChip =
    dcp > 1
      ? `logical_bs = ${ws.physicalBlockSize} × ${dcp} = ${ws.logicalBlockSize} tokens`
      : `logical_bs = ${ws.logicalBlockSize} tokens`

  return (
    <div className={styles.pdReqPanel} aria-label={`${side === 'prefill' ? 'Prefill' : 'Decode'} 端独立请求与页表`}>
      <div className={styles.pdPanelHead}>
        <span className={kvShared.colTitle}>
          Logical Block &amp; BlockTable（{side === 'prefill' ? 'P' : 'D'} 端 Scheduler.requests）
        </span>
        <FormulaTip
          tip={
            `SingleTypeKVCacheManager.block_size = kv_cache_group.block_size × dcp_world_size = ${ws.physicalBlockSize} × ${dcp} = ${ws.logicalBlockSize} tokens\n` +
            `（single_type_kv_cache_manager.py:221）\n` +
            `${side === 'prefill' ? 'Prefill' : 'Decode'} 节点独立切分 Logical Block 并维护本端 req_to_blocks 物理块映射表`
          }
        >
          <span className={kvShared.monoTag}>{stepChip}</span>
        </FormulaTip>
      </div>

      <div className={styles.reqList}>
        {snap.requests.map(req => {
          const status = requestStatuses[req.id]
          const isWalkthroughReq = req.id === 'req-p' || req.id === 'req-d'
          const primaryEntries = req.tables[primaryGroupId] ?? []
          const hasHostRows = primaryEntries.some(e => e.hostBlockId !== null)
          return (
            <div
              key={req.id}
              data-wt-anchor={`${anchorPrefix}req-box-${req.id}`}
              className={`${styles.pdReqCard}${resolveCardToneClass(req.id, status)}`}
            >
              <div className={styles.reqHeader}>
                <div className={styles.pdReqTitleRow}>
                  <strong>{req.label}</strong>
                  {status && (
                    <FormulaTip tip={status.tip}>
                      <span className={`${styles.pdStatusBadge} ${styles[`pdStatus_${status.tone}`]}`}>
                        {status.label}
                      </span>
                    </FormulaTip>
                  )}
                </div>
                <FormulaTip tip={req.tokensTooltip}>
                  <span>
                    num_tokens={req.tokens}，{req.totalLogicalBlocks}块
                  </span>
                </FormulaTip>
              </div>

              <div className={styles.pdLogicalRow}>
                {primaryEntries.map((entry, idx) => {
                  const splitAt = Math.floor(primaryEntries.length / 2)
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
                        isNewReq={isWalkthroughReq}
                        hit={hit}
                        dim={hasSelection && !hit}
                        workerSlice={ws}
                        anchorPrefix={anchorPrefix}
                        compact
                        onPickPhys={onPickPhys}
                      />
                    </Fragment>
                  )
                })}
              </div>

              <div className={styles.pdSubDivider}>
                <span className={styles.pdSubTag}>BlockTable (req_to_blocks)</span>
                {snap.hostColumn && hasHostRows && (
                  <HostBlockTableRow
                    req={req}
                    hostColumn={snap.hostColumn}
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
                    isReleasedStep={isReleasedStep && isWalkthroughReq}
                    selectedPhysId={selectedPhysId}
                    selectedHostId={selectedHostId}
                    selectedGroupId={selectedGroupId}
                    hasSelection={hasSelection}
                    anchorPrefix={anchorPrefix}
                    onPickPhys={onPickPhys}
                    onPickGroup={onPickGroup}
                  />
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
