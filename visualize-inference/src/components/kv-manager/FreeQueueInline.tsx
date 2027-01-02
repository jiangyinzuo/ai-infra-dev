import { Fragment } from 'react'
import type { MemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import type { WalkthroughBlockBadge } from '../../features/kv-manager/kvWalkthrough.ts'
import styles from './FreeQueueInline.module.css'

interface Props {
  anatomy: MemoryAnatomyView
  selectedPhysId: number | null
  blockBadges: Record<number, WalkthroughBlockBadge>
  anchorPrefix?: string
  onSelectPhys: (blockId: number) => void
}

export function FreeQueueInline({
  anatomy,
  selectedPhysId,
  blockBadges,
  anchorPrefix = '',
  onSelectPhys,
}: Props) {
  const { freeQueueSummary: fq } = anatomy
  const totalFree = fq.cleanFreeCount + fq.cachedEvictableCount
  const firstFreeId = fq.cleanFreeIds[0] ?? fq.cachedFreeBlocks[0]?.blockId ?? null
  const firstCachedId = fq.cachedFreeBlocks[0]?.blockId ?? null
  const lastNodeId =
    fq.cachedFreeBlocks[fq.cachedFreeBlocks.length - 1]?.blockId ??
    fq.cleanFreeIds[fq.cleanFreeIds.length - 1] ??
    null

  return (
    <div className={styles.wrap} aria-label="FreeKVCacheBlockQueue 双向链表">
      {/* Header */}
      <div className={styles.head}>
        <div className={styles.headLeft}>
          <strong>FreeKVCacheBlockQueue</strong>
        </div>
        <div className={styles.headChips}>
          <code>num_free_blocks={totalFree}</code>
        </div>
      </div>

      {/* Segment 1: head -> Clean Free Blocks */}
      <div className={styles.segFree}>
        <div className={styles.segTop}>
          <b>Free</b>
          <code>ref_cnt==0 and block_hash is None</code>
        </div>
        <div className={styles.chain}>
          <span
            className={styles.sentinel}
            data-wt-anchor={`${anchorPrefix}fq-head`}
            title={`队头（popleft_n 出口），next=${firstFreeId !== null ? `#${firstFreeId}` : 'tail'}`}
          >
            head
          </span>
          <i className={styles.link}>⇄</i>
          {fq.cleanFreeIds.length === 0 ? (
            <span className={styles.emptyNotice}>
              0 块（已耗尽，<code>head.next → #{firstCachedId ?? 'tail'}</code>）
            </span>
          ) : (
            fq.cleanFreeIds.map((id, idx) => {
              const prev = idx === 0 ? 'head' : `#${fq.cleanFreeIds[idx - 1]}`
              const next =
                idx + 1 < fq.cleanFreeIds.length
                  ? `#${fq.cleanFreeIds[idx + 1]}`
                  : firstCachedId !== null
                    ? `#${firstCachedId}`
                    : 'tail'
              const badge = blockBadges[id]
              const selected = selectedPhysId === id
              return (
                <Fragment key={`fq-f-${id}`}>
                  {idx > 0 && <i className={styles.link}>⇄</i>}
                  <button
                    type="button"
                    data-wt-anchor={`${anchorPrefix}fq-node-${id}`}
                    className={`${styles.nodeFree}${selected ? ` ${styles.nodeSelected}` : ''}`}
                    onClick={() => onSelectPhys(id)}
                    title={`KVCacheBlock(#${id}, ref_cnt=0, block_hash=None)\nprev_free_block=${prev}, next_free_block=${next}`}
                  >
                    {badge && <em className={`${styles.tag} ${styles[`t_${badge.tone}`]}`}>{badge.label}</em>}
                    #{id}
                  </button>
                </Fragment>
              )
            })
          )}
        </div>
      </div>

      {/* Segment 2: Cached Blocks -> tail */}
      <div className={styles.segCached} data-wt-anchor={`${anchorPrefix}fq-cached-seg`}>
        <div className={styles.segTop}>
          <b>Cached</b>
          <code>ref_cnt==0 and block_hash is not None</code>
        </div>
        <div className={styles.chain}>
          {fq.cachedFreeBlocks.map((cb, idx) => {
            const prev =
              idx === 0
                ? fq.cleanFreeIds.length > 0
                  ? `#${fq.cleanFreeIds[fq.cleanFreeIds.length - 1]}`
                  : 'head'
                : `#${fq.cachedFreeBlocks[idx - 1].blockId}`
            const next =
              idx + 1 < fq.cachedFreeBlocks.length ? `#${fq.cachedFreeBlocks[idx + 1].blockId}` : 'tail'
            const badge = blockBadges[cb.blockId]
            const selected = selectedPhysId === cb.blockId
            return (
              <Fragment key={`fq-c-${cb.blockId}`}>
                {idx > 0 && <i className={styles.link}>⇄</i>}
                <button
                  type="button"
                  data-wt-anchor={`${anchorPrefix}fq-node-${cb.blockId}`}
                  className={`${styles.nodeCached}${selected ? ` ${styles.nodeSelected}` : ''}`}
                  onClick={() => onSelectPhys(cb.blockId)}
                  title={`KVCacheBlock(#${cb.blockId}, ref_cnt=0, block_hash=${cb.blockHash})\nprev_free_block=${prev}, next_free_block=${next}\nHBM 数据与 HashMap 仍保留，可驱逐，也可随时被 touch() 复用`}
                >
                  {badge && <em className={`${styles.tag} ${styles[`t_${badge.tone}`]}`}>{badge.label}</em>}
                  <b>#{cb.blockId}</b>
                  <span>{cb.blockHash.slice(0, 6)}…</span>
                </button>
              </Fragment>
            )
          })}
          <i className={styles.link}>⇄</i>
          <span
            className={styles.sentinel}
            title={`队尾（append_n 入口），prev=${lastNodeId !== null ? `#${lastNodeId}` : 'head'}`}
          >
            tail
          </span>
        </div>
        <div className={styles.lruAxis}>
          <span>← LRU 先淘汰（删 hash）</span>
          <span>MRU 后淘汰 →</span>
        </div>
      </div>
    </div>
  )
}
