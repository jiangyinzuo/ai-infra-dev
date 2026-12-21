import { cachePosition, type Stage } from '../core/layout.ts'
import { poolReadersAt, poolStoreSummary, poolWriterCounts, poolWritersAt } from '../features/kvPool.ts'
import type { Dispatch, State } from '../state.ts'
import { MarkdownNotes } from './MarkdownNotes.tsx'
import styles from './KvPoolDetail.module.css'

export function KvPoolDetail({
  stages,
  state,
  dispatch,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
}) {
  const [writerStage, decodeStage] = stages
  const readerStage = decodeStage ?? writerStage
  const { kvPool, layerwise, layers } = state.config
  const summary = poolStoreSummary(stages)

  const pos = Math.min(state.token, Math.max(0, writerStage.plan.prefill - 1))
  const char = state.input.characters[pos]
  const writers = poolWritersAt(writerStage, pos)
  const readers = poolReadersAt(readerStage, pos)
  const sampleWriter = writers[0]
  const dcpRank = cachePosition(pos, writerStage.dcp, writerStage.interleave).shard
  const headOrTp = sampleWriter ? Math.floor(sampleWriter.t / summary.putStep) : 0
  const modelName = writerStage.model === 'mla' ? 'DeepSeek-V3' : `Model-${writerStage.model.toUpperCase()}`
  const counts = poolWriterCounts(writerStage)
  const writerDist = counts.length <= 8
    ? counts.map((c, id) => `${writerStage.side}${id}:${c}`).join(' · ')
    : `共 ${counts.length} 卡均衡分担`

  const writerNames = writers.map(r => `${writerStage.side}${r.id}`).join('、') || '无'
  const readerNames = readers.length <= 4
    ? readers.map(r => `${readerStage.side}${r.id}`).join('、') || '无'
    : `${readerStage.side}${readers[0].id} 等 ${readers.length} 卡`

  return (
    <section className="detail" id="kv-pool" aria-label="KV 池化 Store 详解与手写笔记">
      <div className="detail-heading">
        <span className="stage-badge POOL">POOL</span>
        <h2>KV 池化 Store</h2>
        <span id="coordinate">
          AscendStoreConnector · {layerwise ? 'use_layerwise=True（LayerPoolKey）' : 'use_layerwise=False（PoolKey）'} · {summary.dedupBadge}
        </span>
        <button
          type="button"
          className={`${styles.toggleBtn}${kvPool ? ` ${styles.toggleBtnOn}` : ''}`}
          onClick={() => dispatch({ type: 'configure', changes: { kvPool: !kvPool } })}
        >
          {kvPool ? '已在逐卡分布中开启 ✓' : '在逐卡分布中开启池化演示'}
        </button>
      </div>

      <div className={styles.keyBox}>
        <div className={styles.keyHead}>
          <span>
            当前位置 <b>{pos}「{char}」</b> 的池化 Key 示例（{layerwise ? `LayerPoolKey · 展示 ${layers} 层` : 'PoolKey · 整步块键'}）
          </span>
          <span>
            写入卡：<b>{writerNames}</b> · 读取卡：<b>{readerNames}</b>
          </span>
        </div>
        <div className={styles.keyString} role="code" aria-label="池化 Key 实例">
          <span className={styles.segModel}>{modelName}</span>
          <span className={styles.segDcp}>@dcp:{dcpRank}</span>
          <span className={styles.segHead}>@head_or_tp_rank:{headOrTp}</span>
          {layerwise ? null : <span className={styles.segMeta}>@pp_rank:0</span>}
          <span className={styles.segMeta}>@group:0@cache_role:kv@cache_family:default</span>
          {layerwise && <span className={styles.segLayer}>@layer_id:0{layers > 1 ? `..${layers - 1}` : ''}</span>}
          <span className={styles.segHash}>@hash(0..{pos})</span>
        </div>
      </div>

      <div className={styles.facts}>
        <div>
          <b className="pool">去重写入（put_step = {summary.putStep}）</b>
          <p>
            {summary.dedupBadge}。各卡写入行数：{writerDist}。
          </p>
        </div>
        <div>
          <b className="cache">并发读取（start_load_kv）</b>
          <p>
            {summary.shardingBadge}；多卡并发拉取时按 <code>tp_rank</code> 轮转 Key 顺序以分散池端读热点。
          </p>
        </div>
        <div>
          <b className="q">写入时机（use_layerwise）</b>
          <p>
            {layerwise
              ? writerStage.model === 'mla'
                ? '逐层模式：MLA 在每层 W_O 算完 Y 后触发 save_kv_layer，D 端在进入每层前触发 wait_for_layer_load。'
                : `逐层模式：${writerStage.model.toUpperCase()} 在每层 Attention 算出 O 后即触发 save_kv_layer（不等 W_O），与后续计算掩盖。`
              : '批量模式：整步 forward 完成后由 wait_for_save 一次性提交所有层 Put；切换 use_layerwise=True 可对比逐层流水。'}
          </p>
        </div>
      </div>

      <MarkdownNotes chapter="kvPool" embedded />
    </section>
  )
}
