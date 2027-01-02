import type { Stage } from '../../core/layout.ts'
import {
  buildLayerPoolKeySegments,
  poolBlockEntries,
  poolKeysAtPosition,
  poolStoreSummary,
  poolWriterCounts,
} from '../../features/parallelism/kvPool.ts'
import type { Dispatch, State } from '../../state.ts'
import { MarkdownNotes } from '../common/MarkdownNotes.tsx'
import { KeySegmentsView, MemcacheKeyTable } from './MemcacheKeyTable.tsx'
import styles from './KvPoolDetail.module.css'

export function KvPoolBody({
  stages,
  state,
  dispatch,
  visible,
  activeLayer,
  activity,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
  visible?: number[]
  activeLayer?: number
  activity?: 'writing' | 'reading' | 'resident' | 'pending'
}) {
  const [writerStage, decodeStage] = stages
  const readerStage = decodeStage ?? writerStage
  const { layerwise, layers } = state.config
  const summary = poolStoreSummary(stages, layerwise)

  const pos = Math.min(state.token, Math.max(0, writerStage.plan.prefill - 1))
  const allEntries = poolBlockEntries(writerStage, readerStage, layerwise, { activeLayer })
  const displayEntries = visible
    ? poolBlockEntries(writerStage, readerStage, layerwise, { visible, activeLayer })
    : allEntries
  const sampleEntry = poolKeysAtPosition(writerStage, readerStage, pos, layerwise, activeLayer)[0]
  const layerLabel = activeLayer !== undefined ? `${activeLayer}` : layers > 1 ? `0..${layers - 1}` : '0'
  const layerPoolKeyComparison = sampleEntry
    ? buildLayerPoolKeySegments(writerStage, {
        blockEnd: sampleEntry.blockEnd,
        dcpRank: sampleEntry.dcpRank,
        headOrTpRank: sampleEntry.headOrTpRank,
        layerLabel,
      })
    : null

  return (
    <div className={styles.tableSection}>
      <MemcacheKeyTable
        config={state.config}
        writerStage={writerStage}
        readerStage={readerStage}
        summary={summary}
        entries={displayEntries}
        totalEntryCount={visible ? allEntries.length : undefined}
        activePos={pos}
        chars={state.input.characters}
        activity={activity}
        focusedRankId={state.focus.side === writerStage.side ? state.focus.id : undefined}
        onSelectToken={nextPos => dispatch({ type: 'token', value: nextPos })}
        onSelectRank={(side, id) => dispatch({ type: 'select', side, id })}
        onConfigure={changes => dispatch({ type: 'configure', changes })}
      />
      {layerwise && layerPoolKeyComparison && (
        <div className={styles.compareNote}>
          <span className={styles.compareTag}>对比 · LayerPoolKey</span>
          <span className={styles.compareCode}>
            <KeySegmentsView segments={layerPoolKeyComparison} />
          </span>
          <span className={styles.compareHint}>
            仅旧版 <code>_build_lookup_keys</code> 按层拆键使用；真实 MemCache 逐层走 <code>GvaDataPlane</code>，同块所有层共用上方 1 个块级 GVA Key。
          </span>
        </div>
      )}
      <MarkdownNotes chapter="kvPool" embedded />
    </div>
  )
}

export function kvPoolHeadingMeta(stages: Stage[], layerwise: boolean): string {
  const [writerStage] = stages
  const summary = poolStoreSummary(stages, layerwise)
  const counts = poolWriterCounts(writerStage, layerwise)
  const writerDist = counts.length <= 8
    ? counts.map((c, id) => `${writerStage.side}${id}:${c}`).join(' · ')
    : `${counts.length} 卡均衡分担`
  return `${layerwise ? `use_layerwise=True · ${summary.modeTitle}` : 'use_layerwise=False · PoolKey'} · put_step=${summary.putStep} · 写入行数 ${writerDist}`
}

export function KvPoolDetail({
  stages,
  state,
  dispatch,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
}) {
  const { kvPool, layerwise } = state.config
  const meta = kvPoolHeadingMeta(stages, layerwise)

  return (
    <section className="detail" id="kv-pool" aria-label="KV 池化 Store（MemCache 后端）">
      <div className="detail-heading">
        <span className="stage-badge POOL">POOL</span>
        <h2>KV 池化 Store（MemCache 后端）</h2>
        <span id="coordinate">{meta}</span>
        <button
          type="button"
          className={`${styles.toggleBtn}${kvPool ? ` ${styles.toggleBtnOn}` : ''}`}
          onClick={() => dispatch({ type: 'configure', changes: { kvPool: !kvPool } })}
        >
          {kvPool ? '已在逐卡分布中开启 ✓' : '在逐卡分布中开启池化演示'}
        </button>
      </div>
      <KvPoolBody stages={stages} state={state} dispatch={dispatch} />
    </section>
  )
}
