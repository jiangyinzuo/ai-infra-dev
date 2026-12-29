import { useState } from 'react'
import type { Stage } from '../core/layout.ts'
import {
  allDcpStripeBounds,
  positiveDivisors,
  resolveKernelBlockSize,
  type HiSparsePageWrite,
} from '../features/hisparse.ts'
import { bound, sequence } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import styles from './DcpStripeBoundsDetail.module.css'

type RangePreset = 'prefix' | 'both' | 'full' | 'custom'

export function DcpStripeBoundsDetail({
  stages,
  state,
  dispatch,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
}) {
  const [sideChoice, setSideChoice] = useState<'P' | 'D'>('P')
  const [rangeMode, setRangeMode] = useState<RangePreset>('prefix')
  const [customStart, setCustomStart] = useState(0)
  const [customEnd, setCustomEnd] = useState(1)
  const [kernelBlockChoice, setKernelBlockChoice] = useState<number | undefined>(undefined)

  const hasDecode = stages.length > 1
  const stage = hasDecode && sideChoice === 'D' ? stages[1] : stages[0]
  const interleave = Math.max(1, stage.interleave)
  const effectiveBk = resolveKernelBlockSize(interleave, kernelBlockChoice)
  const bkChoices = positiveDivisors(interleave)

  const promptLen = Math.max(1, stage.plan.prompt)
  const defaultEnd = stage.plan.prefix > 0 ? stage.plan.prefix : promptLen
  const canBothClip = defaultEnd >= 2

  let startToken: number
  let endToken: number
  if (rangeMode === 'prefix') {
    startToken = 0
    endToken = defaultEnd
  } else if (rangeMode === 'both') {
    startToken = canBothClip ? 1 : 0
    endToken = defaultEnd
  } else if (rangeMode === 'full') {
    startToken = 0
    endToken = promptLen
  } else {
    endToken = bound(customEnd, 1, promptLen)
    startToken = bound(customStart, 0, Math.max(0, endToken - 1))
  }

  const hasRange = endToken > startToken
  const lastTok = Math.max(startToken, endToken - 1)
  const firstStripe = Math.floor(startToken / interleave)
  const lastStripe = Math.floor(lastTok / interleave)
  const firstOwner = stage.dcp === 1 ? 0 : firstStripe % stage.dcp
  const lastOwner = stage.dcp === 1 ? 0 : lastStripe % stage.dcp
  const ownerStartRow = hasRange ? startToken % effectiveBk : 0
  const ownerStopRow = hasRange ? (lastTok % effectiveBk) + 1 : effectiveBk

  const stripes = allDcpStripeBounds(stage, startToken, endToken, effectiveBk)
  const pages: { dcpRank: number; write: HiSparsePageWrite }[] = []
  for (const st of stripes) {
    for (const w of st.pageWrites) {
      pages.push({ dcpRank: st.dcpRank, write: w })
    }
  }
  pages.sort((a, b) => a.write.page - b.write.page)

  const maxVisualPages = 16
  const shownPages = pages.slice(0, maxVisualPages)
  const chars = state.input.characters
  const trackedPos = bound(state.token, 0, Math.max(0, promptLen - 1))
  const trackedChar = trackedPos < chars.length ? chars[trackedPos] : ''
  const trackedStripe = Math.floor(trackedPos / interleave)
  const trackedOwner = stage.dcp === 1 ? 0 : trackedStripe % stage.dcp

  const switchToCustom = (nextStart: number, nextEnd: number) => {
    setRangeMode('custom')
    setCustomStart(nextStart)
    setCustomEnd(nextEnd)
  }

  return (
    <section className="detail" id="dcp-stripe-bounds" aria-label="DCP 条带与边界页裁剪">
      <div className="detail-heading">
        <span className="stage-badge DCP">DCP</span>
        <h2>DCP 条带与边界页裁剪（_PushDcpStripe.page_row_bounds）</h2>
        <span id="coordinate">
          {stage.side} 端 · dcp_size={stage.dcp} · cp_kv_cache_interleave_size={interleave} · kernel_block_size={effectiveBk} · 搬运区间 [{startToken}, {endToken})
        </span>
      </div>

      <div className={styles.panel}>
        <div className={styles.coreFormulaBanner} role="region" aria-label="DCP 核心归属公式">
          <div className={styles.coreFormulaTop}>
            <span className={styles.coreFormulaBadge}>DCP 核心公式</span>
            <span className={styles.coreFormulaExpr}>
              <code>(pos // cp_kv_cache_interleave_size) % dcp_size</code>
            </span>
            <span className={styles.coreFormulaMeaning}>
              代表：<strong>全局第 <code>pos</code> 个 token 归属哪一个 DCP rank</strong>（即该 token 的 KV Cache 存放在哪个 <code>dcp_rank</code> 上）
            </span>
          </div>
          <div className={styles.coreFormulaBottom}>
            <span className={styles.coreFormulaSteps}>
              ① <code>pos // cp_kv_cache_interleave_size</code> = 第几条连续条带（stripe）
              {' · '}
              ② <code>% dcp_size</code> = 条带轮转落到哪个 <code>dcp_rank</code>
            </span>
            <span className={styles.coreFormulaLive}>
              当前追踪 <code>pos = {trackedPos}</code>{trackedChar ? `「${trackedChar}」` : ''} ⇒{' '}
              <code>({trackedPos} // {interleave}) % {stage.dcp}</code> ={' '}
              <code>{trackedStripe} % {stage.dcp}</code> ={' '}
              <strong className={styles.coreFormulaResult}>dcp_rank {trackedOwner}</strong>
            </span>
          </div>
        </div>

        <p className={styles.scopeNote}>
          <strong>边界页裁剪只是上述公式的特例（与 HiSparse 稀疏算法无关）：</strong>
          只要 <code>dcp_size &gt; 1</code> 且各 <code>dcp_rank</code> 按 <code>kernel_block_size</code> 独立推送非对齐区间 <code>[req.start_token, req.end_token)</code>（如留尾给 Decode replay 或跳过前缀缓存命中段），就分别把 <code>pos = req.start_token</code> 与 <code>pos = req.end_token - 1</code> 代入上面的 DCP 归属公式：<strong>只裁剪持有全局首/末 token 的那张分片，其余分片的首页/末页都在区间内部，整页 <code>[0, {effectiveBk})</code> 完整写入</strong>。
        </p>

        <div className={styles.toolbar}>
          {hasDecode && (
            <div className={styles.switchGroup} role="group" aria-label="查看端">
              <span className={styles.switchTitle}>查看端</span>
              <button
                type="button"
                className={`${styles.segBtn}${sideChoice === 'P' ? ` ${styles.segBtnOn}` : ''}`}
                onClick={() => setSideChoice('P')}
              >
                Prefill (DCP={stages[0].dcp})
              </button>
              <button
                type="button"
                className={`${styles.segBtn}${sideChoice === 'D' ? ` ${styles.segBtnOn}` : ''}`}
                onClick={() => setSideChoice('D')}
              >
                Decode (DCP={stages[1].dcp})
              </button>
            </div>
          )}

          <div className={styles.switchGroup} role="group" aria-label="搬运区间预设">
            <span className={styles.switchTitle}>搬运区间</span>
            <button
              type="button"
              className={`${styles.segBtn}${rangeMode === 'prefix' ? ` ${styles.segBtnOn}` : ''}`}
              onClick={() => setRangeMode('prefix')}
            >
              仅裁尾 [0, {defaultEnd})
            </button>
            {canBothClip && (
              <button
                type="button"
                className={`${styles.segBtn}${rangeMode === 'both' ? ` ${styles.segBtnOn}` : ''}`}
                onClick={() => setRangeMode('both')}
              >
                首尾双裁 [1, {defaultEnd})
              </button>
            )}
            <button
              type="button"
              className={`${styles.segBtn}${rangeMode === 'full' ? ` ${styles.segBtnOn}` : ''}`}
              onClick={() => setRangeMode('full')}
            >
              整段 [0, {promptLen})
            </button>
          </div>

          <div className={styles.rangeInputs}>
            <label>
              <span>req.start_token</span>
              <input
                type="number"
                min={0}
                max={Math.max(0, endToken - 1)}
                value={startToken}
                onChange={e => {
                  const v = e.target.valueAsNumber
                  if (!Number.isNaN(v)) switchToCustom(bound(Math.round(v), 0, Math.max(0, endToken - 1)), endToken)
                }}
              />
            </label>
            <label>
              <span>req.end_token</span>
              <input
                type="number"
                min={startToken + 1}
                max={promptLen}
                value={endToken}
                onChange={e => {
                  const v = e.target.valueAsNumber
                  if (!Number.isNaN(v)) switchToCustom(startToken, bound(Math.round(v), startToken + 1, promptLen))
                }}
              />
            </label>
          </div>

          <div className={styles.switchGroup} role="group" aria-label="kernel_block_size 选择">
            <span className={styles.switchTitle}>kernel_block_size</span>
            {bkChoices.map(bk => (
              <button
                key={bk}
                type="button"
                className={`${styles.segBtn}${effectiveBk === bk ? ` ${styles.segBtnOn}` : ''}`}
                onClick={() => setKernelBlockChoice(bk)}
                title={`kernel_block_size = ${bk}（每条 interleave 条带含 ${interleave / bk} 个 kernel block）`}
              >
                {bk}
              </button>
            ))}
          </div>
        </div>

        {hasRange && (
          <div className={styles.boundsRuleGrid}>
            <div className={styles.boundsRuleCard}>
              <div className={styles.boundsRuleTitle}>
                <span>① 首页起始行</span>
                <code>first_page_start_row</code>
              </div>
              <div className={styles.boundsRuleStep}>
                <span className={styles.boundsStepTag}>判归属</span>
                <span>
                  {stage.dcp === 1 ? (
                    <><code>dcp_size = 1</code> ⇒ 唯一分片 <code>dcp_rank = 0</code> 恒有 <code>owns_first = True</code></>
                  ) : (
                    <>
                      <code>(req.start_token // cp_kv_cache_interleave_size) % dcp_size</code> = <code>({startToken} // {interleave}) % {stage.dcp}</code> = <b><code>dcp_rank {firstOwner}</code></b>
                    </>
                  )}
                </span>
              </div>
              <ul className={styles.boundsBranchList}>
                <li className={ownerStartRow > 0 ? styles.boundsBranchActive : undefined}>
                  <span className={styles.yesTag}>owns_first = True</span>
                  <span>
                    （<code>dcp_rank={firstOwner}</code>）：<code>req.start_token % kernel_block_size</code> = <code>{startToken} % {effectiveBk}</code> = <b><code>{ownerStartRow}</code></b>
                    {ownerStartRow > 0 ? `（跳过首页前 ${ownerStartRow} 行）` : '（对齐页首，无需裁剪）'}
                  </span>
                </li>
                {stage.dcp > 1 && (
                  <li>
                    <span className={styles.noTag}>owns_first = False</span>
                    <span>（其余分片）：固定为 <b><code>0</code></b>（从页首第 0 行完整写入）</span>
                  </li>
                )}
              </ul>
            </div>

            <div className={styles.boundsRuleCard}>
              <div className={styles.boundsRuleTitle}>
                <span>② 末页截止行（不含）</span>
                <code>last_page_stop_row</code>
              </div>
              <div className={styles.boundsRuleStep}>
                <span className={styles.boundsStepTag}>判归属</span>
                <span>
                  {stage.dcp === 1 ? (
                    <><code>dcp_size = 1</code> ⇒ 唯一分片 <code>dcp_rank = 0</code> 恒有 <code>owns_last = True</code></>
                  ) : (
                    <>
                      <code>((req.end_token - 1) // cp_kv_cache_interleave_size) % dcp_size</code> = <code>({lastTok} // {interleave}) % {stage.dcp}</code> = <b><code>dcp_rank {lastOwner}</code></b>
                    </>
                  )}
                </span>
              </div>
              <ul className={styles.boundsBranchList}>
                <li className={ownerStopRow < effectiveBk ? styles.boundsBranchActive : undefined}>
                  <span className={styles.yesTag}>owns_last = True</span>
                  <span>
                    （<code>dcp_rank={lastOwner}</code>）：<code>(req.end_token - 1) % kernel_block_size + 1</code> = <code>{lastTok} % {effectiveBk} + 1</code> = <b><code>{ownerStopRow}</code></b>
                    {ownerStopRow < effectiveBk ? `（裁掉末页后 ${effectiveBk - ownerStopRow} 行）` : '（刚好填满整页，无需裁剪）'}
                  </span>
                </li>
                {stage.dcp > 1 && (
                  <li>
                    <span className={styles.noTag}>owns_last = False</span>
                    <span>（其余分片）：固定为 <code>kernel_block_size</code> = <b><code>{effectiveBk}</code></b>（整页写满）</span>
                  </li>
                )}
              </ul>
            </div>
          </div>
        )}

        {shownPages.length > 0 && (
          <div className={styles.pageStripWrap}>
            <div className={styles.pageStripHead}>
              <strong>按 kernel block 查看行裁剪结果</strong>
              <span>
                共 {pages.length} 个 kernel block{pages.length > maxVisualPages ? `（当前展示前 ${maxVisualPages} 个）` : ''} · 实心格 = 本页写入行，虚线格 = 裁剪跳过行
              </span>
            </div>
            <div className={styles.pageGrid}>
              {shownPages.map(({ dcpRank, write }) => {
                const clipped = write.clippedFirst || write.clippedLast
                const baseTok = write.page * effectiveBk
                return (
                  <div
                    key={write.page}
                    className={`${styles.pageCard}${clipped ? ` ${styles.pageCardClipped}` : ''}`}
                  >
                    <div className={styles.pageCardTop}>
                      <strong>kernel block {write.page}</strong>
                      <code className={styles.rankChip}>dcp_rank={dcpRank}</code>
                      <span className={styles.rowSpan}>
                        [{write.startRow}, {write.stopRow})
                        {write.clippedFirst && <em className={styles.clipMiniTag}>裁首</em>}
                        {write.clippedLast && <em className={styles.clipMiniTag}>裁尾</em>}
                      </span>
                    </div>
                    <div className={styles.tokenRows}>
                      {sequence(effectiveBk, row => {
                        const tok = baseTok + row
                        const valid = row >= write.startRow && row < write.stopRow
                        const isFocus = tok === state.token
                        const ch = tok < chars.length ? chars[tok] : ''
                        const reason = valid
                          ? `写入行：token ${tok}「${ch}」（kernel block ${write.page} 行 ${row}，dcp_rank=${dcpRank}）`
                          : row < write.startRow
                            ? `裁首跳过：token ${tok} < req.start_token(${startToken})`
                            : `裁尾跳过：token ${tok} ≥ req.end_token(${endToken})`
                        return (
                          <button
                            key={row}
                            type="button"
                            className={[
                              styles.tokenCell,
                              valid ? styles.tokenCellValid : styles.tokenCellClipped,
                              isFocus ? styles.tokenCellFocus : '',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                            title={reason}
                            onClick={() => tok < promptLen && dispatch({ type: 'token', value: tok })}
                          >
                            <span className={styles.tokenIdx}>{tok}</span>
                            <span className={styles.tokenChar}>{ch || '·'}</span>
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        )}

        <table className={styles.stripeTable}>
          <thead>
            <tr>
              <th>dcp_rank</th>
              <th>持有 kernel block</th>
              <th>owns_first</th>
              <th>owns_last</th>
              <th>首页有效行 [start, stop)</th>
              <th>末页有效行 [start, stop)</th>
              <th>本分片实际写入 token 区间</th>
            </tr>
          </thead>
          <tbody>
            {stripes.map(st => {
              const clipped = st.pageWrites.some(w => w.clippedFirst || w.clippedLast)
              const firstPage = st.ownedPages[0]
              const lastPage = st.ownedPages[st.ownedPages.length - 1]
              const firstWrite = st.pageWrites[0]
              const lastWrite = st.pageWrites[st.pageWrites.length - 1]
              const writtenSpans = st.pageWrites.map(w => `[${w.tokenStart}, ${w.tokenEnd})`).join('、')
              return (
                <tr key={st.dcpRank} className={clipped ? styles.stripeRowClipped : undefined}>
                  <td>
                    <code>{st.dcpRank}</code>
                  </td>
                  <td>
                    {st.ownedPages.length
                      ? `kernel block ${st.ownedPages.join('、')}`
                      : '空 stripe（无本区间页）'}
                  </td>
                  <td>
                    {st.ownsFirst ? <span className={styles.yesTag}>True</span> : <span className={styles.noTag}>False</span>}
                  </td>
                  <td>
                    {st.ownsLast ? <span className={styles.yesTag}>True</span> : <span className={styles.noTag}>False</span>}
                  </td>
                  <td>
                    {firstPage !== undefined && firstWrite ? (
                      <>
                        <code>
                          block {firstPage}: [{firstWrite.startRow}, {firstWrite.stopRow})
                        </code>
                        {firstWrite.clippedFirst && <span className={styles.clipMiniTag}>裁首</span>}
                      </>
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>
                    {lastPage !== undefined && lastWrite ? (
                      <>
                        <code>
                          block {lastPage}: [{lastWrite.startRow}, {lastWrite.stopRow})
                        </code>
                        {lastWrite.clippedLast && <span className={styles.clipMiniTag}>裁尾</span>}
                      </>
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>
                    <code>{writtenSpans || '—'}</code>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
