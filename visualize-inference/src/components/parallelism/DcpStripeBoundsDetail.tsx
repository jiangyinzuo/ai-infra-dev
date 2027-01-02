import { useState } from 'react'
import type { Config, Stage } from '../../core/layout.ts'
import { cachePosition, limits, validate } from '../../core/layout.ts'
import { corpusLength } from '../../core/tokens.ts'
import { stageBlockSize } from '../../features/parallelism/kvPool.ts'
import { bound, sequence } from '../../format.ts'
import type { Dispatch, State } from '../../state.ts'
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

function chunkPhysicalSlots(
  owned: number[],
  blockSize: number,
  interleave: number,
  dcpSize: number,
): (number | null)[][] {
  const slots: (number | null)[] = sequence(blockSize, i => (i < owned.length ? owned[i] : null))
  const chunkLen = dcpSize > 1 ? Math.max(1, Math.min(interleave, blockSize)) : blockSize
  const chunks: (number | null)[][] = []
  for (let i = 0; i < slots.length; i += chunkLen) {
    chunks.push(slots.slice(i, i + chunkLen))
  }
  return chunks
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
  const virtualBlockSize = dcpSize > 1 ? blockSize * dcpSize : blockSize
  const maxTokens = corpusLength(c.corpus)
  const totalTokens = Math.max(1, c.tokens)
  const reqStart = stage.plan.startToken
  const reqEnd = stage.plan.endToken
  const totalVirtualBlocks = Math.max(1, Math.ceil(totalTokens / virtualBlockSize))
  const maxVisibleBlocks = 8
  const visibleBlocks = Math.min(totalVirtualBlocks, maxVisibleBlocks)
  const visibleTokenLimit = Math.min(totalTokens, visibleBlocks * virtualBlockSize)

  const propsKey = `${dcpSize}:${blockSize}:${interleave}:${c.tokens}`
  const propsDraft: DraftInputs = {
    dcp: String(dcpSize),
    blockSize: String(blockSize),
    interleave: String(interleave),
    tokens: String(c.tokens),
  }
  const [editState, setEditState] = useState<{ key: string; draft: DraftInputs; hint: string } | null>(null)
  const draft = editState?.key === propsKey ? editState.draft : propsDraft
  const inputHint = editState?.key === propsKey ? editState.hint : ''

  const onFieldChange = (field: keyof DraftInputs, raw: string) => {
    const nextDraft = { ...draft, [field]: raw }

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
      setEditState({ key: propsKey, draft: nextDraft, hint: '请输入正整数' })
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
      setEditState({ key: propsKey, draft: nextDraft, hint: err })
      return
    }

    if (Object.keys(changes).length > 0) {
      setEditState(null)
      dispatch({ type: 'configure', changes })
    } else {
      setEditState({ key: propsKey, draft: nextDraft, hint: '' })
    }
  }

  const chars = state.input.characters
  const trackedPos = bound(state.token, 0, totalTokens - 1)
  const trackedChar = trackedPos < chars.length ? chars[trackedPos] : ''
  const trackedStripe = Math.floor(trackedPos / interleave)
  const trackedOwner = dcpSize === 1 ? 0 : trackedStripe % dcpSize
  const trackedColor = rankColor(trackedOwner)

  const virtualBlocks = sequence(visibleBlocks, b => {
    const start = b * virtualBlockSize
    const end = Math.min((b + 1) * virtualBlockSize, totalTokens) - 1
    const tokens = start <= end ? sequence(end - start + 1, i => start + i) : []
    return { blockIdx: b, start, end, tokens }
  })

  return (
    <section className="detail" id="dcp-stripe-bounds" aria-label="DCP 序列切分与 Rank 分布">
      <div className="detail-heading">
        <h2>DCP 序列切分与 Rank 分布</h2>
      </div>

      <div className={styles.panel}>
        <div className={styles.coreFormulaBanner} role="region" aria-label="DCP 核心归属公式">
          <div className={styles.coreFormulaTop}>
            <code className={styles.coreFormulaExpr}>
              (pos // cp_kv_cache_interleave_size) % dcp_size
            </code>
            <span className={styles.coreFormulaMeaning}>
              全局第 <code>pos</code> 个 token 的 KV Cache 归属哪个 <code>dcp_rank</code>
            </span>
            <span className={styles.coreFormulaLive}>
              <code>pos={trackedPos}</code>{trackedChar ? `「${trackedChar}」` : ''} ⇒{' '}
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

        <div className={styles.toolbar} role="group" aria-label="DCP 参数设置">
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

          <label className={styles.numField} title="单卡 1 个 Physical Block 容纳的 token 数；DCP > 1 时须 ≥ cp_kv_cache_interleave_size 且整除">
            <span>block_size</span>
            <input
              type="number"
              min={1}
              value={draft.blockSize}
              onChange={e => onFieldChange('blockSize', e.target.value)}
            />
          </label>

          <label className={styles.numField} title="连续分给同一 dcp_rank 的 token 条带长度">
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

        <ul className={styles.glossaryGrid} aria-label="块概念区分">
          <li>
            <code className={styles.glossaryKey}>Logical Block</code>
            <span>页表视角（开不开 DCP 都有）：请求内连续块号 <code>0,1,…</code> → 查 <code>block_table</code> 映射到显存池物理块 ID</span>
          </li>
          <li>
            <code className={styles.glossaryKey}>Virtual Block / virtual_block_size</code>
            <span>DCP 内核视角：跨 <code>dcp_size</code> 卡虚拟拼出的大块，<code>block_size × dcp_size = {virtualBlockSize}</code>（单卡不完整存在）</span>
          </li>
          <li>
            <code className={styles.glossaryKey}>Physical Block / block_size</code>
            <span>单卡 HBM 视角：每张卡实际分配的物理槽，容量 <code>block_size = {blockSize}</code>（只存本 <code>dcp_rank</code> 的 token）</span>
          </li>
          <li>
            <code className={styles.glossaryKey}>effective_block_size</code>
            <span>池化 / Scheduler 视角：每组对外生效的块跨度（<code>dcp_sharded=True</code> 时 <code>= virtual_block_size</code>，<code>False</code> 时 <code>= block_size</code>）</span>
          </li>
        </ul>

        <div className={styles.sectionBlock}>
          <div className={styles.sectionHead}>
            <strong>全局序列（Virtual Block）</strong>
            <span>
              <code>virtual_block_size = block_size × dcp_size = {blockSize} × {dcpSize} = {virtualBlockSize}</code>
              {totalVirtualBlocks > visibleBlocks ? ` · 展示前 ${visibleBlocks}/${totalVirtualBlocks} 块（${visibleTokenLimit}/${totalTokens} tokens）` : ''}
            </span>
          </div>
          <div className={styles.globalBlocksRow}>
            {virtualBlocks.map(vb => (
              <div key={vb.blockIdx} className={styles.logicalBlockBox}>
                <div className={styles.logicalBlockHead}>
                  <strong>Virtual Block {vb.blockIdx}</strong>
                  <span>{vb.start}–{vb.end}</span>
                </div>
                <div className={styles.virtualTokenStrip}>
                  {vb.tokens.map(pos => {
                    const { shard, stripe } = cachePosition(pos, dcpSize, interleave)
                    const col = rankColor(shard)
                    const isFocus = pos === trackedPos
                    const outsideRange = pos < reqStart || pos >= reqEnd
                    const rangeTag = pos < reqStart ? ` · < req.start_token(${reqStart}) 已缓存` : pos >= reqEnd ? ` · >= req.end_token(${reqEnd}) 区间外` : ''
                    const ch = pos < chars.length ? chars[pos] : ''
                    return (
                      <button
                        key={pos}
                        type="button"
                        className={`${styles.tokChip}${isFocus ? ` ${styles.tokChipFocus}` : ''}${outsideRange ? ` ${styles.tokChipOutside}` : ''}`}
                        style={{ background: col.bg, borderColor: col.border, color: col.text }}
                        title={`pos=${pos}「${ch}」 · stripe=${pos}//${interleave}=${stripe} · dcp_rank=${stripe}%${dcpSize}=${shard}${rangeTag}`}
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
            <strong>各 DCP Rank（Physical Block）</strong>
            <span>
              <code>block_size = {blockSize}</code>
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
                    <span className={styles.rankCount}>{totalOwned} tokens</span>
                  </div>
                  <div className={styles.rankBlocksRow}>
                    {virtualBlocks.map(vb => {
                      const owned = vb.tokens.filter(
                        pos => cachePosition(pos, dcpSize, interleave).shard === dcpRank,
                      )
                      const slotChunks = chunkPhysicalSlots(owned, blockSize, interleave, dcpSize)
                      return (
                        <div
                          key={vb.blockIdx}
                          className={styles.physBlockBox}
                          style={{ borderColor: owned.length ? col.border : '#d7e1eb' }}
                        >
                          <div className={styles.physBlockHead}>
                            <span>Physical Block {vb.blockIdx}</span>
                          </div>
                          <div className={styles.tokenStrip}>
                            {slotChunks.map((chunk, chunkIdx) => (
                              <div key={chunkIdx} className={styles.stripeGroup}>
                                {chunk.map((pos, slotIdx) => {
                                  if (pos === null) {
                                    return (
                                      <span
                                        key={`empty-${chunkIdx}-${slotIdx}`}
                                        className={styles.tokSlotEmpty}
                                        title="未填满的物理槽空位"
                                      >
                                        ·
                                      </span>
                                    )
                                  }
                                  const { local, stripe } = cachePosition(pos, dcpSize, interleave)
                                  const isFocus = pos === trackedPos
                                  const outsideRange = pos < reqStart || pos >= reqEnd
                                  const rangeTag = pos < reqStart ? ` · < req.start_token(${reqStart}) 已缓存` : pos >= reqEnd ? ` · >= req.end_token(${reqEnd}) 区间外` : ''
                                  const ch = pos < chars.length ? chars[pos] : ''
                                  return (
                                    <button
                                      key={pos}
                                      type="button"
                                      className={`${styles.tokChip}${isFocus ? ` ${styles.tokChipFocus}` : ''}${outsideRange ? ` ${styles.tokChipOutside}` : ''}`}
                                      style={{ background: col.bg, borderColor: col.border, color: col.text }}
                                      title={`全局 pos=${pos}「${ch}」→ stripe=${stripe} → dcp_rank=${dcpRank}，本卡本地行号 local=${local}${rangeTag}`}
                                      onClick={() => dispatch({ type: 'token', value: pos })}
                                    >
                                      <span className={styles.tokIdx}>{pos}</span>
                                      <span className={styles.tokChar}>{ch}</span>
                                    </button>
                                  )
                                })}
                              </div>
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
