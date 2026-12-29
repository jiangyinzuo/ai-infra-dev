import { useEffect, useState } from 'react'
import type { Config, Stage } from '../core/layout.ts'
import { cachePosition, limits, validate } from '../core/layout.ts'
import { corpusLength } from '../core/tokens.ts'
import { stageBlockSize } from '../features/kvPool.ts'
import { bound, sequence } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import styles from './DcpStripeBoundsDetail.module.css'

const RANK_PALETTE = [
  { bg: '#e6f1fc', border: '#6ea1d6', text: '#123c63', badgeBg: '#1b5a96', badgeText: '#ffffff' },
  { bg: '#e3f5ef', border: '#57b093', text: '#0a5340', badgeBg: '#0b7a5e', badgeText: '#ffffff' },
  { bg: '#fbeec8', border: '#d4a644', text: '#5f3d00', badgeBg: '#a36c00', badgeText: '#ffffff' },
  { bg: '#efe8fb', border: '#9c7cd9', text: '#4a2687', badgeBg: '#6c42b8', badgeText: '#ffffff' },
  { bg: '#fce8e4', border: '#d98473', text: '#7d2817', badgeBg: '#b8422b', badgeText: '#ffffff' },
  { bg: '#e5f4f8', border: '#5ba8be', text: '#114d5e', badgeBg: '#18758f', badgeText: '#ffffff' },
  { bg: '#f5ecd9', border: '#c49b56', text: '#5c4110', badgeBg: '#8f6722', badgeText: '#ffffff' },
  { bg: '#fae8f1', border: '#d17ba6', text: '#751e49', badgeBg: '#ad3872', badgeText: '#ffffff' },
]

function rankColor(dcpRank: number) {
  return RANK_PALETTE[dcpRank % RANK_PALETTE.length]
}

interface DraftInputs {
  dcp: string
  blockSize: string
  interleave: string
  tokens: string
}

export function DcpStripeBoundsDetail({
  stages,
  state,
  dispatch,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
}) {
  const stage = stages[0]
  const c = state.config
  const dcpSize = stage.dcp
  const blockSize = stageBlockSize(stage)
  const interleave = Math.max(1, stage.interleave)
  const effectiveBlockSize = dcpSize > 1 ? blockSize * dcpSize : blockSize
  const maxTokens = corpusLength(c.corpus)
  const totalTokens = Math.max(1, stage.plan.prefill)
  const totalLogicalBlocks = Math.max(1, Math.ceil(totalTokens / effectiveBlockSize))
  const maxVisibleBlocks = 8
  const visibleBlocks = Math.min(totalLogicalBlocks, maxVisibleBlocks)
  const visibleTokenLimit = Math.min(totalTokens, visibleBlocks * effectiveBlockSize)

  const [draft, setDraft] = useState<DraftInputs>({
    dcp: String(dcpSize),
    blockSize: String(blockSize),
    interleave: String(interleave),
    tokens: String(c.tokens),
  })
  const [inputHint, setInputHint] = useState('')

  useEffect(() => {
    setDraft({
      dcp: String(dcpSize),
      blockSize: String(blockSize),
      interleave: String(interleave),
      tokens: String(c.tokens),
    })
    setInputHint('')
  }, [dcpSize, blockSize, interleave, c.tokens])

  const onFieldChange = (field: keyof DraftInputs, raw: string) => {
    const nextDraft = { ...draft, [field]: raw }
    setDraft(nextDraft)

    const parsedDcp = Number(nextDraft.dcp)
    const parsedBs = Number(nextDraft.blockSize)
    const parsedIv = Number(nextDraft.interleave)
    const parsedTok = Number(nextDraft.tokens)
    if (
      nextDraft.dcp.trim() === '' ||
      nextDraft.blockSize.trim() === '' ||
      nextDraft.interleave.trim() === '' ||
      nextDraft.tokens.trim() === '' ||
      !Number.isInteger(parsedDcp) ||
      !Number.isInteger(parsedBs) ||
      !Number.isInteger(parsedIv) ||
      !Number.isInteger(parsedTok)
    ) {
      setInputHint('请输入正整数')
      return
    }

    const changes: Partial<Config> = {}
    if (parsedDcp !== c.dcp) changes.dcp = parsedDcp
    if (parsedBs !== c.blockSize) changes.blockSize = parsedBs
    if (parsedIv !== c.interleave) {
      changes.interleave = parsedIv
      if (c.hisparse) changes.decodeInterleave = parsedIv
    }
    if (parsedTok !== c.tokens) changes.tokens = parsedTok

    const candidate: Config = { ...c, ...changes }
    const err = validate(candidate)
    if (err) {
      setInputHint(err)
      return
    }

    setInputHint('')
    if (Object.keys(changes).length > 0) {
      dispatch({ type: 'configure', changes })
    }
  }

  const chars = state.input.characters
  const trackedPos = bound(state.token, 0, totalTokens - 1)
  const trackedChar = trackedPos < chars.length ? chars[trackedPos] : ''
  const trackedStripe = Math.floor(trackedPos / interleave)
  const trackedOwner = dcpSize === 1 ? 0 : trackedStripe % dcpSize
  const trackedColor = rankColor(trackedOwner)

  const logicalBlocks = sequence(visibleBlocks, b => {
    const start = b * effectiveBlockSize
    const end = Math.min((b + 1) * effectiveBlockSize, totalTokens) - 1
    const tokens = start <= end ? sequence(end - start + 1, i => start + i) : []
    return { blockIdx: b, start, end, tokens }
  })

  return (
    <section className="detail" id="dcp-stripe-bounds" aria-label="DCP 序列切分与 Rank 分布">
      <div className="detail-heading">
        <span className="stage-badge DCP">DCP</span>
        <h2>DCP 序列切分与 Rank 分布</h2>
        <span id="coordinate">
          dcp_size={dcpSize} · block_size={blockSize} · cp_kv_cache_interleave_size={interleave} · effective_block_size={effectiveBlockSize} · 共 {totalLogicalBlocks} 个 Logical Block
        </span>
      </div>

      <div className={styles.panel}>
        <div className={styles.coreFormulaBanner} role="region" aria-label="DCP 核心归属公式">
          <div className={styles.coreFormulaTop}>
            <span className={styles.coreFormulaBadge}>DCP 核心公式</span>
            <code className={styles.coreFormulaExpr}>
              (pos // cp_kv_cache_interleave_size) % dcp_size
            </code>
            <span className={styles.coreFormulaMeaning}>
              代表：<strong>全局第 <code>pos</code> 个 token 归属哪一个 DCP rank</strong>（即该 token 的 KV Cache 存放在哪个 <code>dcp_rank</code> 上）
            </span>
          </div>
          <div className={styles.coreFormulaBottom}>
            <span className={styles.coreFormulaSteps}>
              ① <code>pos // cp_kv_cache_interleave_size</code> = 第几条连续条带
              {' · '}
              ② <code>% dcp_size</code> = 轮转落到哪个 <code>dcp_rank</code>
              {' · '}
              ③ <code>effective_block_size = block_size × dcp_size = {blockSize} × {dcpSize} = {effectiveBlockSize}</code>
            </span>
            <span className={styles.coreFormulaLive}>
              当前追踪 <code>pos = {trackedPos}</code>{trackedChar ? `「${trackedChar}」` : ''} ⇒{' '}
              <code>({trackedPos} // {interleave}) % {dcpSize}</code> ={' '}
              <strong
                className={styles.coreFormulaResult}
                style={{ background: trackedColor.badgeBg, color: trackedColor.badgeText }}
              >
                dcp_rank {trackedOwner}
              </strong>
            </span>
          </div>
        </div>

        <div className={styles.toolbar} role="group" aria-label="联动全局 DCP 参数">
          <span className={styles.globalTag}>联动全局</span>

          <label className={styles.numField} title={`当前 TP=${stage.tp}, PCP=${stage.pcp} 下的 DCP 并行度`}>
            <span>dcp_size</span>
            <input
              type="number"
              min={1}
              max={limits.dcp}
              value={draft.dcp}
              onChange={e => onFieldChange('dcp', e.target.value)}
            />
          </label>

          <label className={styles.numField} title="单张卡 HBM 上 1 个 Physical Block 容纳的 token 数；DCP > 1 时须 ≥ cp_kv_cache_interleave_size 且整除">
            <span>block_size</span>
            <input
              type="number"
              min={1}
              value={draft.blockSize}
              onChange={e => onFieldChange('blockSize', e.target.value)}
            />
          </label>

          <label className={styles.numField} title="连续分给同一 dcp_rank 的 token 条带长度（=1 为 token 级轮询，=block_size 为块级对齐）">
            <span>cp_kv_cache_interleave_size</span>
            <input
              type="number"
              min={1}
              value={draft.interleave}
              onChange={e => onFieldChange('interleave', e.target.value)}
            />
          </label>

          <label className={styles.numField} title={`全局序列长度（1..${maxTokens}）`}>
            <span>Num Tokens</span>
            <input
              type="number"
              min={1}
              max={maxTokens}
              value={draft.tokens}
              onChange={e => onFieldChange('tokens', e.target.value)}
            />
          </label>

          {inputHint && (
            <span className={styles.inputHint} role="status">
              {inputHint}
            </span>
          )}
        </div>

        <div className={styles.sectionBlock}>
          <div className={styles.sectionHead}>
            <strong>全局 Token 序列（按 Logical Block 分组）</strong>
            <span>
              每个 Logical Block 覆盖 <code>effective_block_size = {effectiveBlockSize}</code> 个全局 token，按颜色归属不同 <code>dcp_rank</code>
              {totalLogicalBlocks > visibleBlocks ? `（展示前 ${visibleBlocks} / ${totalLogicalBlocks} 块，共 ${visibleTokenLimit} / ${totalTokens} tokens）` : ''}
            </span>
          </div>
          <div className={styles.globalBlocksRow}>
            {logicalBlocks.map(lb => (
              <div key={lb.blockIdx} className={styles.logicalBlockBox}>
                <div className={styles.logicalBlockHead}>
                  <strong>Logical Block {lb.blockIdx}</strong>
                  <span>{lb.start}–{lb.end}</span>
                </div>
                <div className={styles.tokenStrip}>
                  {lb.tokens.map(pos => {
                    const { shard, stripe } = cachePosition(pos, dcpSize, interleave)
                    const col = rankColor(shard)
                    const isFocus = pos === trackedPos
                    const ch = pos < chars.length ? chars[pos] : ''
                    return (
                      <button
                        key={pos}
                        type="button"
                        className={`${styles.tokChip}${isFocus ? ` ${styles.tokChipFocus}` : ''}`}
                        style={{ background: col.bg, borderColor: col.border, color: col.text }}
                        title={`pos=${pos}「${ch}」 · stripe=${pos}//${interleave}=${stripe} · dcp_rank=${stripe}%${dcpSize}=${shard}`}
                        onClick={() => dispatch({ type: 'token', value: pos })}
                      >
                        <span className={styles.tokIdx}>{pos}</span>
                        <span className={styles.tokChar}>{ch}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className={styles.sectionBlock}>
          <div className={styles.sectionHead}>
            <strong>各 DCP Rank 本地物理块分布（Physical Block，每块容量 = block_size = {blockSize}）</strong>
            <span>
              同一列对应同一个全局 Logical Block；每张 <code>dcp_rank</code> 只存放公式命中的那 <code>block_size = {blockSize}</code> 个 token
            </span>
          </div>

          <div className={styles.rankLanes}>
            {sequence(dcpSize, dcpRank => {
              const col = rankColor(dcpRank)
              let totalOwned = 0
              for (let pos = 0; pos < totalTokens; pos++) {
                if (cachePosition(pos, dcpSize, interleave).shard === dcpRank) totalOwned++
              }
              return (
                <div key={dcpRank} className={styles.rankLane}>
                  <div className={styles.rankLaneLabel}>
                    <span
                      className={styles.rankBadge}
                      style={{ background: col.badgeBg, color: col.badgeText }}
                    >
                      dcp_rank = {dcpRank}
                    </span>
                    <span className={styles.rankCount}>{totalOwned} tok</span>
                  </div>
                  <div className={styles.rankBlocksRow}>
                    {logicalBlocks.map(lb => {
                      const owned = lb.tokens.filter(
                        pos => cachePosition(pos, dcpSize, interleave).shard === dcpRank,
                      )
                      const emptySlots = Math.max(0, blockSize - owned.length)
                      return (
                        <div
                          key={lb.blockIdx}
                          className={styles.physBlockBox}
                          style={{ borderColor: owned.length ? col.border : '#d7e1eb' }}
                        >
                          <div className={styles.physBlockHead}>
                            <span>Physical Block {lb.blockIdx}</span>
                            <small>Logical {lb.blockIdx}</small>
                          </div>
                          <div className={styles.tokenStrip}>
                            {owned.map(pos => {
                              const { local, stripe } = cachePosition(pos, dcpSize, interleave)
                              const isFocus = pos === trackedPos
                              const ch = pos < chars.length ? chars[pos] : ''
                              return (
                                <button
                                  key={pos}
                                  type="button"
                                  className={`${styles.tokChip}${isFocus ? ` ${styles.tokChipFocus}` : ''}`}
                                  style={{ background: col.bg, borderColor: col.border, color: col.text }}
                                  title={`全局 pos=${pos}「${ch}」→ stripe=${stripe} → dcp_rank=${dcpRank}，本卡本地行号 local=${local}`}
                                  onClick={() => dispatch({ type: 'token', value: pos })}
                                >
                                  <span className={styles.tokIdx}>{pos}</span>
                                  <span className={styles.tokChar}>{ch}</span>
                                </button>
                              )
                            })}
                            {sequence(emptySlots, i => (
                              <span key={`empty-${i}`} className={styles.tokSlotEmpty} title="未填满的物理槽空位">
                                ·
                              </span>
                            ))}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </section>
  )
}
