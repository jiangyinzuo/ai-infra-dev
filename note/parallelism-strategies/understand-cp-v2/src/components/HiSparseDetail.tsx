import { useState, type CSSProperties } from 'react'
import type { Config, Stage } from '../core/layout.ts'
import {
  allDcpStripeBounds,
  buildHiSparseTransferPlan,
  hisparsePushSourceAt,
  hisparseSummary,
  positiveDivisors,
  resolveKernelBlockSize,
  type HiSparseTransferProtocol,
  type IndexerLayout,
  type MainKvLayout,
  type RdmaPagePlan,
} from '../features/hisparse.ts'
import {
  hostTrackName,
  resolveHostCellPhase,
  type CellPhase,
  type ForwardStep,
} from '../features/forward.ts'
import { indices, sequence } from '../format.ts'
import type { Dispatch, State } from '../state.ts'
import styles from './HiSparseDetail.module.css'

function isLivePhase(phase: CellPhase) {
  return (
    phase === 'active' ||
    phase === 'resident' ||
    phase === 'reading' ||
    phase === 'partial' ||
    phase === 'reducing' ||
    phase === 'receiving' ||
    phase === 'receiving-partial' ||
    phase === 'in-place'
  )
}

function PageSlotCard({
  hostPage,
  idxPage,
  mainLayout,
  indexerLayout,
  protocol,
  blockSizeScale,
}: {
  hostPage: RdmaPagePlan
  idxPage: RdmaPagePlan
  mainLayout: MainKvLayout
  indexerLayout: IndexerLayout
  protocol: HiSparseTransferProtocol
  blockSizeScale: number
}) {
  const B = hostPage.blockSize
  const baseTok = hostPage.page * B
  const clipped = hostPage.clippedFirst || hostPage.clippedLast
  const isPerToken = hostPage.granularity === 'per-token-row'
  const cardCls = [
    styles.pageCard,
    isPerToken ? styles.pageCardToken : clipped ? styles.pageCardClipped : '',
  ].filter(Boolean).join(' ')

  const physMapTitle =
    blockSizeScale > 1
      ? `map_push_blocks: P virtual block ${hostPage.prefillVirtualBlock} → Manager physical block #${hostPage.prefillMgrPhysBlock} × block_size_scale(${blockSizeScale}) + sub(${hostPage.prefillInnerKernel}) = physical kernel block #${hostPage.prefillPhysKernelId} → D Host physical block #${hostPage.decodeHostPhysBlock}`
      : `map_push_blocks: P virtual block ${hostPage.prefillVirtualBlock} → 查 local_block_ids[${hostPage.prefillVirtualBlock}] = physical block #${hostPage.prefillMgrPhysBlock} → D Host physical block #${hostPage.decodeHostPhysBlock}`

  const renderSlotRow = (label: string, validCls: string, perToken: boolean) => (
    <div className={styles.slotRow}>
      <span className={styles.slotRowLabel}>{label}</span>
      <div
        className={[
          styles.slotCells,
          !perToken ? styles.slotCellsContiguous : '',
          B >= 8 ? styles.slotCellsDense : '',
        ]
          .filter(Boolean)
          .join(' ')}
        style={{ '--b': B } as CSSProperties}
      >
        {sequence(B, row => {
          const valid = row >= hostPage.startRow && row < hostPage.stopRow
          const tok = baseTok + row
          const joinedCls =
            !perToken && valid
              ? [
                  styles.slotCellJoined,
                  row === hostPage.startRow ? styles.slotCellJoinedFirst : '',
                  row === hostPage.stopRow - 1 ? styles.slotCellJoinedLast : '',
                ]
                  .filter(Boolean)
                  .join(' ')
              : ''
          return (
            <span
              key={row}
              className={`${styles.slotCell} ${valid ? validCls : styles.slotClipped} ${joinedCls}`}
              title={
                valid
                  ? perToken
                    ? `位置 ${tok}（kernel block ${hostPage.page} 行 ${row}）：单独 1 条逐 token RDMA WRITE`
                    : `位置 ${tok}（kernel block ${hostPage.page} 行 ${row}）：合并在同一条连续块/切片 RDMA 内`
                  : `位置 ${tok}（kernel block ${hostPage.page} 行 ${row}）：被 _PushDcpStripe 裁剪跳过`
              }
            >
              {valid ? (perToken ? `↗${tok}` : tok) : '×'}
            </span>
          )
        })}
      </div>
    </div>
  )

  return (
    <div className={cardCls}>
      <div className={styles.pageTop}>
        <span className={styles.pageTag} title={`全局 kernel block ${hostPage.page}（kernel_block_size = ${B}）`}>
          kernel block {hostPage.page}
        </span>
        <span className={styles.rankTag}>P{hostPage.senderRank}</span>
        <span className={styles.shardTag}>dcp_rank={hostPage.dcpRank}</span>
        {clipped ? (
          <span className={styles.clipPill}>
            {hostPage.clippedFirst && hostPage.clippedLast
              ? `首尾裁 [${hostPage.startRow},${hostPage.stopRow})`
              : hostPage.clippedFirst
                ? `首裁 [${hostPage.startRow},${B})`
                : `尾裁 [0,${hostPage.stopRow})`}
          </span>
        ) : (
          <span className={styles.fullPill}>{protocol === 'pull' ? 'Pull 整页' : '整内核页'}</span>
        )}
      </div>

      <div className={styles.physMap} title={physMapTitle}>
        <span>
          P <span className={styles.vblkInline}>virtual block {hostPage.prefillVirtualBlock}</span> → physical <code>#{hostPage.prefillMgrPhysBlock}</code>
          {blockSizeScale > 1 && (
            <>
              {' '}
              (sub {hostPage.prefillInnerKernel} ⇒ kernel <code>#{hostPage.prefillPhysKernelId}</code>)
            </>
          )}
        </span>
        <span className={styles.physArrow}>→</span>
        <span>
          D Host physical <code>#{hostPage.decodeHostPhysBlock}</code>
        </span>
      </div>

      <div className={styles.slotLane}>
        {mainLayout === 'token-fused' ? (
          renderSlotRow('Main', protocol === 'pull' ? styles.slotValidPullBlock : styles.slotValidHost, false)
        ) : (
          <>
            {renderSlotRow('NoPE', isPerToken ? styles.slotValidToken : styles.slotValidPullBlock, isPerToken)}
            {renderSlotRow('RoPE', isPerToken ? styles.slotValidToken : styles.slotValidPullBlock, isPerToken)}
          </>
        )}
      </div>

      <div
        className={`${styles.opSummary}${isPerToken ? ` ${styles.opSummaryToken}` : hostPage.needsHostReorder ? ` ${styles.opSummaryReorder}` : ''}`}
      >
        Host: {hostPage.opLabel}
      </div>

      <div className={styles.slotLane}>
        {indexerLayout === 'key-only' ? (
          renderSlotRow('Idx K', styles.slotValidIdx, false)
        ) : (
          <>
            {renderSlotRow('Idx K', styles.slotValidIdx, false)}
            {renderSlotRow('Scale', styles.slotValidScale, false)}
          </>
        )}
      </div>
      <div className={styles.idxSummary}>Indexer: {idxPage.opLabel}</div>
    </div>
  )
}

function validDcpChoices(p: Stage): Array<{ value: number; label: string }> {
  if (p.pcp > 1) {
    if (p.tp === 1) {
      return [
        { value: 1, label: '1（关 DCP）' },
        { value: p.pcp, label: `${p.pcp}（PCP）` },
      ]
    }
    return [
      { value: 1, label: '1（关 DCP）' },
      { value: p.pcp, label: `${p.pcp}（PCP）` },
      { value: p.pcp * p.tp, label: `${p.pcp * p.tp}（PCP×TP）` },
    ]
  }
  const choices: Array<{ value: number; label: string }> = []
  for (let d = 1; d <= p.tp; d++) {
    if (p.tp % d === 0) {
      choices.push({ value: d, label: d === 1 ? '1（关 DCP）' : String(d) })
    }
  }
  return choices
}

function interleaveChoices(current: number, promptTokens: number): number[] {
  const base = [1, 2, 4, 8]
  if (promptTokens >= 16) base.push(16)
  if (!base.includes(current)) base.push(current)
  return base.sort((a, b) => a - b)
}

export function HiSparseTransferAnalysis({
  prefillStage,
  decodeStage,
  protocol,
  kvPool,
  onChangeProtocol,
  onConfigure,
}: {
  prefillStage: Stage
  decodeStage: Stage
  protocol: HiSparseTransferProtocol
  kvPool: boolean
  onChangeProtocol: (next: HiSparseTransferProtocol) => void
  onConfigure: (changes: Partial<Config>) => void
}) {
  const [mainLayout, setMainLayout] = useState<MainKvLayout>('token-fused')
  const [indexerLayout, setIndexerLayout] = useState<IndexerLayout>('packed-key-scale')
  const [nonZeroStart, setNonZeroStart] = useState(false)
  const [kernelBlockOverride, setKernelBlockOverride] = useState<number | null>(null)
  const [managerMult, setManagerMult] = useState<1 | 2>(1)

  const plan = prefillStage.plan
  const endToken = protocol === 'pull' ? plan.prompt : plan.prefix
  const canDemoHeadClip = protocol === 'push' && endToken >= 2
  const startToken = canDemoHeadClip && nonZeroStart ? 1 : 0
  const interleave = Math.max(1, prefillStage.interleave)
  const kernelChoices = positiveDivisors(interleave)
  const effectiveBk = resolveKernelBlockSize(interleave, kernelBlockOverride ?? interleave)
  const effectiveBm = managerMult * interleave

  const transferPlan = buildHiSparseTransferPlan(prefillStage, decodeStage, {
    protocol,
    mainLayout,
    indexerLayout,
    startToken,
    endToken,
    kernelBlockSize: effectiveBk,
    managerBlockSize: effectiveBm,
  })
  const blocks = transferPlan.blocks
  const summary = hisparseSummary(prefillStage, decodeStage, protocol)
  const stripes = allDcpStripeBounds(prefillStage, startToken, endToken, effectiveBk)
  const dcpChoices = validDcpChoices(prefillStage)
  const blockChoices = interleaveChoices(prefillStage.interleave, plan.prompt)
  const pagesByDcpRank = sequence(prefillStage.dcp, r =>
    transferPlan.hostPages.filter(pg => pg.dcpRank === r),
  )

  const mainBadgeCls =
    transferPlan.mainGranularityTag === 'token'
      ? styles.granToken
      : transferPlan.mainGranularityTag === 'mixed'
        ? styles.granMixed
        : styles.granBlock
  const mainBadgeText =
    transferPlan.mainGranularityTag === 'token'
      ? '逐 token 逐行 WRITE'
      : transferPlan.mainGranularityTag === 'mixed'
        ? '整内核页 + 边界行切片'
        : protocol === 'pull' && mainLayout === 'component-major'
          ? '整组件块 READ + CPU 重排'
          : '按整内核页传输'

  const idxBadgeCls = transferPlan.indexerGranularityTag === 'mixed' ? styles.granMixed : styles.granBlock
  const idxBadgeText =
    transferPlan.indexerGranularityTag === 'mixed' ? '满内核页 + 边界行切片' : '按整内核页/整组件块'

  const maxCards = 8
  const shownHostPages = transferPlan.hostPages.slice(0, maxCards)
  const shownIdxPages = transferPlan.indexerPagesD0.slice(0, maxCards)

  return (
    <div className={styles.panel} id="hisparse-analysis">
      <div className={styles.globalBar} role="group" aria-label="联动全局拓扑快捷切换">
        <span className={styles.globalTag}>联动全局</span>

        <div className={styles.switchGroup} role="group" aria-label="快捷切换 Prefill DCP">
          <span className={styles.switchTitle}>P DCP</span>
          {dcpChoices.map(opt => (
            <button
              key={opt.value}
              type="button"
              className={`${styles.segBtn}${prefillStage.dcp === opt.value ? ` ${styles.segBtnGlobalOn}` : ''}`}
              onClick={() => onConfigure({ dcp: opt.value })}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className={styles.switchGroup} role="group" aria-label="快捷切换 DCP interleave size">
          <span className={styles.switchTitle}>interleave</span>
          {blockChoices.map(b => (
            <button
              key={b}
              type="button"
              className={`${styles.segBtn}${prefillStage.interleave === b ? ` ${styles.segBtnGlobalOn}` : ''}`}
              onClick={() => onConfigure({ interleave: b, decodeInterleave: b })}
            >
              {b}
            </button>
          ))}
        </div>

        <div className={styles.switchGroup} role="group" aria-label="快捷切换 Prefill KV 池化">
          <span className={styles.switchTitle}>KV 池化</span>
          {([false, true] as const).map(on => (
            <button
              key={String(on)}
              type="button"
              className={`${styles.segBtn}${kvPool === on ? ` ${styles.segBtnGlobalOn}` : ''}`}
              onClick={() => onConfigure({ kvPool: on })}
            >
              {on ? '开启' : '关闭'}
            </button>
          ))}
        </div>
      </div>

      <div className={styles.blockStrip} role="region" aria-label="KV Cache 四层块粒度区分">
        <div className={styles.blockTier}>
          <div className={styles.blockTierHead}>
            <span className={styles.blockTierName}>kernel block</span>
            <code className={styles.blockSym}>size = {blocks.kernelBlockSize}</code>
            {kernelChoices.length > 1 && (
              <div className={styles.miniBtns} role="group" aria-label="选择 kernel_block_size">
                {kernelChoices.map(k => (
                  <button
                    key={k}
                    type="button"
                    className={`${styles.miniBtn}${effectiveBk === k ? ` ${styles.miniBtnOn}` : ''}`}
                    onClick={() => setKernelBlockOverride(k === interleave ? null : k)}
                    title={`kernel_block_size = ${k}（整除 interleave = ${interleave}）`}
                  >
                    {k}
                  </button>
                ))}
              </div>
            )}
          </div>
          <p className={styles.blockTierSub}>
            算子内核块 &amp; RDMA 传输页（P/D 必等）· 共 <b>{blocks.totalGlobalKernelBlocks}</b> 个
            {blocks.totalGlobalKernelBlocks === 1
              ? '（kernel block 0）'
              : blocks.totalGlobalKernelBlocks > 1
                ? `（kernel block 0..${blocks.totalGlobalKernelBlocks - 1}）`
                : ''}
          </p>
        </div>

        <div className={styles.blockTier}>
          <div className={styles.blockTierHead}>
            <span className={styles.blockTierName}>DCP stripe</span>
            <code className={styles.blockSym}>interleave = {blocks.interleave}</code>
          </div>
          <p className={styles.blockTierSub}>
            <code>cp_kv_cache_interleave_size</code> = {blocks.kernelBlocksPerStripe} × kernel block
            {prefillStage.dcp > 1
              ? ` · 每 ${blocks.interleave} tok 切 dcp_rank`
              : ' · P DCP=1 未切分'}
          </p>
        </div>

        <div className={styles.blockTier}>
          <div className={styles.blockTierHead}>
            <span className={styles.blockTierName}>physical block</span>
            <code className={styles.blockSym}>size = {blocks.managerBlockSize}</code>
            <div className={styles.miniBtns} role="group" aria-label="切换 P 端 physical block 倍率">
              {([1, 2] as const).map(mult => (
                <button
                  key={mult}
                  type="button"
                  className={`${styles.miniBtn}${managerMult === mult ? ` ${styles.miniBtnOn}` : ''}`}
                  onClick={() => setManagerMult(mult)}
                  title={`P 端 Manager physical block size = ${mult} × interleave = ${mult * interleave}（block_size_scale = ${(mult * interleave) / effectiveBk}）`}
                >
                  {mult}×interleave
                </button>
              ))}
            </div>
          </div>
          <p className={styles.blockTierSub}>
            单卡 BlockPool 物理块（<code>block_size_scale={blocks.blockSizeScale}</code>）· P 单卡占 <b>{blocks.prefillNumVirtualBlocks}</b> 块
            <code>[{blocks.prefillMgrPhysBlocks.slice(0, 4).map(id => `#${id}`).join(',')}{blocks.prefillNumVirtualBlocks > 4 ? ',…' : ''}]</code>，D Host 占 <b>{blocks.totalGlobalKernelBlocks}</b> 块
          </p>
        </div>

        <div className={`${styles.blockTier} ${styles.blockTierVirtual}`}>
          <div className={styles.blockTierHead}>
            <span className={styles.blockTierName}>virtual block</span>
            <code className={styles.blockSym}>size = {blocks.prefillVirtualBlockSize}</code>
          </div>
          <p className={styles.blockTierSub}>
            P 端 <code>DCP({prefillStage.dcp}) × physical block</code> → <b>{blocks.prefillNumVirtualBlocks}</b> 个
            {blocks.prefillNumVirtualBlocks === 1
              ? '（virtual block 0）'
              : blocks.prefillNumVirtualBlocks > 1
                ? `（virtual block 0..${blocks.prefillNumVirtualBlocks - 1}）`
                : ''}
            ；D 端 <code>DCP=1</code> 退化为 <code>virtual block = kernel block = {blocks.decodeVirtualBlockSize}</code>
          </p>
        </div>
      </div>

      <div className={styles.toolbar}>
        <div className={styles.switchGroup} role="group" aria-label="传输模式">
          <span className={styles.switchTitle}>传输模式</span>
          <button
            type="button"
            className={`${styles.segBtn}${protocol === 'push' ? ` ${styles.segBtnOn}` : ''}`}
            onClick={() => onChangeProtocol('push')}
          >
            Layerwise Push（P 主动 WRITE）
          </button>
          <button
            type="button"
            className={`${styles.segBtn}${protocol === 'pull' ? ` ${styles.segBtnOn}` : ''}`}
            onClick={() => onChangeProtocol('pull')}
          >
            MemFabric Pull（D 主动 READ）
          </button>
        </div>

        <div className={styles.switchGroup} role="group" aria-label="Prefill Main KV 排布">
          <span className={styles.switchTitle}>P Main KV 排布</span>
          <button
            type="button"
            className={`${styles.segBtn}${mainLayout === 'token-fused' ? ` ${styles.segBtnOn}` : ''}`}
            onClick={() => setMainLayout('token-fused')}
          >
            Token-Fused（单基址）
          </button>
          <button
            type="button"
            className={`${styles.segBtn}${mainLayout === 'component-major' ? ` ${styles.segBtnOn}` : ''}`}
            onClick={() => setMainLayout('component-major')}
          >
            Component-Major（NoPE / RoPE 分离）
          </button>
        </div>

        <div className={styles.switchGroup} role="group" aria-label="Indexer 排布">
          <span className={styles.switchTitle}>Indexer 排布</span>
          {(
            [
              ['key-only', 'Key-Only'],
              ['packed-key-scale', 'Packed Key-Scale'],
              ['split-key-scale', 'Split Key-Scale'],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              className={`${styles.segBtn}${indexerLayout === val ? ` ${styles.segBtnOn}` : ''}`}
              onClick={() => setIndexerLayout(val)}
            >
              {label}
            </button>
          ))}
        </div>

        {canDemoHeadClip && (
          <div className={styles.switchGroup} role="group" aria-label="边界演示区间">
            <span className={styles.switchTitle}>裁剪区间</span>
            <button
              type="button"
              className={`${styles.segBtn}${!nonZeroStart ? ` ${styles.segBtnOn}` : ''}`}
              onClick={() => setNonZeroStart(false)}
            >
              主图 [0, {endToken})
            </button>
            <button
              type="button"
              className={`${styles.segBtn}${nonZeroStart ? ` ${styles.segBtnOn}` : ''}`}
              onClick={() => setNonZeroStart(true)}
            >
              首尾双裁 [1, {endToken})
            </button>
          </div>
        )}
      </div>

      <div className={styles.verdictGrid}>
        <div className={styles.verdictCard}>
          <div className={styles.verdictHead}>
            <span className={styles.verdictTitle}>Main KV → Host Source（仅 D0 MR）</span>
            <span className={`${styles.granBadge} ${mainBadgeCls}`}>{mainBadgeText}</span>
          </div>
          <p className={styles.verdictText}>{transferPlan.mainVerdict}</p>
          <div className={styles.verdictMeta}>
            <span>
              单层 <code>{transferPlan.hostTotalOps}</code> 条 RDMA
            </span>
            <span>
              发送组 <code>g0</code>（{summary.hostPushRanks.map(id => `P${id}`).join(',')}）
            </span>
            {protocol === 'push' && kvPool && <span>栅栏 <code>wait_for_layer_reuse</code></span>}
          </div>
        </div>

        <div className={`${styles.verdictCard} ${styles.verdictCardIndexer}`}>
          <div className={styles.verdictHead}>
            <span className={styles.verdictTitle}>Indexer KV → D 各卡 NPU</span>
            <span className={`${styles.granBadge} ${idxBadgeCls}`}>{idxBadgeText}</span>
          </div>
          <p className={styles.verdictText}>{transferPlan.indexerVerdict}</p>
          <div className={styles.verdictMeta}>
            <span>
              单层共 <code>{transferPlan.indexerTotalOpsAllD}</code> 条 RDMA（{decodeStage.tp} 卡）
            </span>
            <span>
              {transferPlan.indexerSendersByD
                .map(item => `D${item.dRank}←g${item.ownerGroup}{${item.pRanks.map(id => `P${id}`).join(',')}}`)
                .join('；')}
            </span>
          </div>
        </div>
      </div>

      {transferPlan.hostPages.length > maxCards && (
        <div className={styles.sectionHeader}>
          <span className={styles.sectionSub}>
            展示前 {maxCards} / {transferPlan.hostPages.length} 页
          </span>
        </div>
      )}

      <div className={styles.pageGrid}>
        {shownHostPages.map((hp, i) => (
          <PageSlotCard
            key={hp.page}
            hostPage={hp}
            idxPage={shownIdxPages[i]}
            mainLayout={mainLayout}
            indexerLayout={indexerLayout}
            protocol={protocol}
            blockSizeScale={blocks.blockSizeScale}
          />
        ))}
      </div>

      {protocol === 'push' ? (() => {
        const hasRange = endToken > startToken
        const lastTok = Math.max(startToken, endToken - 1)
        const firstStripe = Math.floor(startToken / interleave)
        const lastStripe = Math.floor(lastTok / interleave)
        const firstOwner = prefillStage.dcp === 1 ? 0 : firstStripe % prefillStage.dcp
        const lastOwner = prefillStage.dcp === 1 ? 0 : lastStripe % prefillStage.dcp
        const ownerStartRow = hasRange ? startToken % effectiveBk : 0
        const ownerStopRow = hasRange ? (lastTok % effectiveBk) + 1 : effectiveBk
        return (
        <div className={styles.formulaBox}>
          <div className={styles.formulaHead}>
            <div className={styles.formulaTitleRow}>
              <strong>_PushDcpStripe.page_row_bounds</strong>
              <span className={styles.formulaBadge}>边界页裁剪规则</span>
              <span className={styles.formulaRange}>
                当前搬运全局 token 区间 <code>[{startToken}, {endToken})</code>
                {hasRange && (
                  <>
                    （首 token = <code>{startToken}</code>，末 token = <code>{lastTok}</code>；
                    <code>dcp_size={prefillStage.dcp}</code>, <code>interleave={interleave}</code>, <code>kernel_block_size={effectiveBk}</code>）
                  </>
                )}
              </span>
            </div>
            <p className={styles.formulaIntro}>
              <b>为什么不能对每张卡的首页/末页统一裁剪？</b>
              开启 DCP 后，各 <code>dcp_rank</code> 交错持有不同的 <code>kernel block</code>。只有真正持有全局首 token（<code>{startToken}</code>）或末 token（<code>{lastTok}</code>）的那张 <code>dcp_rank</code> 才需要裁剪边界页；其余 <code>dcp_rank</code> 的首页/末页落在全局区间内部，必须整页 <code>[0, {effectiveBk})</code> 完整写入。
            </p>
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
                    {prefillStage.dcp === 1 ? (
                      <><code>dcp_size = 1</code> ⇒ 唯一分片 <code>dcp_rank = 0</code> 必有 <code>owns_first = True</code></>
                    ) : (
                      <>
                        首 token 所属分片 = <code>(start // interleave) % dcp_size</code> = <code>({startToken} // {interleave}) % {prefillStage.dcp}</code> = <b><code>dcp_rank {firstOwner}</code></b>
                      </>
                    )}
                  </span>
                </div>
                <ul className={styles.boundsBranchList}>
                  <li className={ownerStartRow > 0 ? styles.boundsBranchActive : undefined}>
                    <span className={styles.yesTag}>owns_first = True</span>
                    <span>（<code>dcp_rank={firstOwner}</code>）：<code>start % kernel_block_size</code> = <code>{startToken} % {effectiveBk}</code> = <b><code>{ownerStartRow}</code></b>{ownerStartRow > 0 ? `（跳过首页前 ${ownerStartRow} 行）` : '（对齐页首，无需裁剪）'}</span>
                  </li>
                  {prefillStage.dcp > 1 && (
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
                    {prefillStage.dcp === 1 ? (
                      <><code>dcp_size = 1</code> ⇒ 唯一分片 <code>dcp_rank = 0</code> 必有 <code>owns_last = True</code></>
                    ) : (
                      <>
                        末 token 所属分片 = <code>((end - 1) // interleave) % dcp_size</code> = <code>({lastTok} // {interleave}) % {prefillStage.dcp}</code> = <b><code>dcp_rank {lastOwner}</code></b>
                      </>
                    )}
                  </span>
                </div>
                <ul className={styles.boundsBranchList}>
                  <li className={ownerStopRow < effectiveBk ? styles.boundsBranchActive : undefined}>
                    <span className={styles.yesTag}>owns_last = True</span>
                    <span>（<code>dcp_rank={lastOwner}</code>）：<code>(end - 1) % kernel_block_size + 1</code> = <code>{lastTok} % {effectiveBk} + 1</code> = <b><code>{ownerStopRow}</code></b>{ownerStopRow < effectiveBk ? `（裁掉末页后 ${effectiveBk - ownerStopRow} 行）` : '（刚好填满整页，无需裁剪）'}</span>
                  </li>
                  {prefillStage.dcp > 1 && (
                    <li>
                      <span className={styles.noTag}>owns_last = False</span>
                      <span>（其余分片）：固定为 <code>kernel_block_size</code> = <b><code>{effectiveBk}</code></b>（整页写满）</span>
                    </li>
                  )}
                </ul>
              </div>
            </div>
          )}

          <table className={styles.stripeTable}>
            <thead>
              <tr>
                <th>dcp_rank</th>
                <th>持有 kernel block</th>
                <th>P physical → D Host physical</th>
                <th>owns_first</th>
                <th>owns_last</th>
                <th>首页有效行 [start, stop)</th>
                <th>末页有效行 [start, stop)</th>
              </tr>
            </thead>
            <tbody>
              {stripes.map(st => {
                const clipped = st.pageWrites.some(w => w.clippedFirst || w.clippedLast)
                const firstPage = st.ownedPages[0]
                const lastPage = st.ownedPages[st.ownedPages.length - 1]
                const firstWrite = st.pageWrites[0]
                const lastWrite = st.pageWrites[st.pageWrites.length - 1]
                const rankPages = pagesByDcpRank[st.dcpRank] ?? []
                const physSummary =
                  rankPages.length === 0
                    ? '—'
                    : rankPages
                        .slice(0, 4)
                        .map(pg => `#${pg.prefillPhysKernelId}→#${pg.decodeHostPhysBlock}`)
                        .join(', ') + (rankPages.length > 4 ? ', …' : '')
                return (
                  <tr key={st.dcpRank} className={clipped ? styles.stripeRowClipped : undefined}>
                    <td>
                      <code>{st.dcpRank}</code>
                    </td>
                    <td>
                      {st.ownedPages.length
                        ? `kernel block ${st.ownedPages.join('、')}`
                        : '空 stripe（仍发 DONE）'}
                    </td>
                    <td>
                      <code>{physSummary}</code>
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
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        )
      })() : null}
    </div>
  )
}

export function HiSparseHostLane({
  stages,
  state,
  dispatch,
  visible,
  activeStep,
  onJumpToAnalysis,
}: {
  stages: Stage[]
  state: State
  dispatch: Dispatch
  visible: number[]
  activeStep?: ForwardStep
  onJumpToAnalysis: () => void
}) {
  const [prefillStage, decodeStage] = stages
  if (!decodeStage) return null
  const plan = prefillStage.plan
  const numLayers = prefillStage.layers
  const protocol: HiSparseTransferProtocol = state.config.layerwise ? 'push' : 'pull'
  const kvPool = state.config.kvPool
  const summary = hisparseSummary(prefillStage, decodeStage, protocol)
  const positions = indices([0, plan.prompt])
  const B = summary.blockSize

  let anyLive = false
  let anyWriting = false
  let anyReading = false
  for (let l = 0; l < numLayers; l++) {
    for (const i of [...positions, plan.prompt]) {
      const phase = resolveHostCellPhase(activeStep, plan, i, l)
      if (isLivePhase(phase)) anyLive = true
      if (phase === 'receiving' || phase === 'active') anyWriting = true
      if (phase === 'reading') anyReading = true
    }
  }

  const laneClass = [
    'host-lane',
    anyWriting ? 'host-lane-writing' : anyReading ? 'host-lane-reading' : activeStep && !anyLive ? 'host-lane-pending' : '',
  ]
    .filter(Boolean)
    .join(' ')

  const hostSendersText = summary.hostPushRanks.length <= 4
    ? summary.hostPushRanks.map(id => `P${id}`).join(',')
    : `P${summary.hostPushRanks[0]}..P${summary.hostPushRanks[summary.hostPushRanks.length - 1]}`
  const metaText =
    protocol === 'push'
      ? `仅 D0 注册 MR · g0(${hostSendersText}) 逐层 Push${kvPool ? ' · wait_for_layer_reuse' : ''}`
      : `仅 D0 注册 MR · D0 从 g0(${hostSendersText}) 整页 Pull`

  return (
    <div className={laneClass} id="hisparse-host-lane" aria-label="Decode HiSparse Shared Host Source（CPU 内存）">
      <div className="host-card-bar">
        <span className="stage-badge HOST">HOST</span>
        <strong>Decode HiSparse Host Source（CPU · Token-Fused Main KV）</strong>
        <span className="host-card-meta">{metaText}</span>
        <button
          type="button"
          className="host-jump"
          onClick={onJumpToAnalysis}
        >
          跨节点传输分析 ↓
        </button>
      </div>
      <div className="host-meta">
        <div className="host-head">
          <span className="host-lane-title">Host 主 KV 泳道</span>
          <small>全量历史常驻 CPU · 解码仅拉 Top-K 页</small>
        </div>
      </div>
      <div className="tracks">
        {sequence(numLayers, layerIdx => {
          let liveCount = 0
          let rowNew = false
          let rowReading = false
          for (const i of positions) {
            const phase = resolveHostCellPhase(activeStep, plan, i, layerIdx)
            if (isLivePhase(phase)) liveCount++
            if (phase === 'receiving' || phase === 'active') rowNew = true
            if (phase === 'reading') rowReading = true
          }
          const nextPhase = resolveHostCellPhase(activeStep, plan, plan.prompt, layerIdx)
          if (nextPhase === 'receiving' || nextPhase === 'active') rowNew = true
          if (nextPhase === 'reading') rowReading = true

          const multiCls =
            numLayers > 1
              ? ` layer-lane layer-lane-${layerIdx}${activeStep?.layer === layerIdx ? ' layer-lane-cur' : ''}`
              : ''
          const rowClass = `data-row host${multiCls}${rowNew ? ' row-active' : rowReading ? ' row-reading' : ''}`
          const anchor = `HOST-0-${hostTrackName(layerIdx)}`

          const renderCell = (i: number) => {
            const phase = resolveHostCellPhase(activeStep, plan, i, layerIdx)
            const on = isLivePhase(phase)
            const isPushed = i < plan.prefix
            const isReplay = i === plan.prefix && i < plan.prompt
            const isNext = i === plan.prompt
            const sender = isPushed ? hisparsePushSourceAt(prefillStage, decodeStage, 0, i, 'host', protocol) : null
            const tag = on ? (sender !== null ? `P${sender}` : 'D0') : ''
            const pageIdx = Math.floor(i / B)
            const pageBoundary = !isNext && (i + 1) % B === 0 && i < visible[visible.length - 1]
            const status = !on
              ? isReplay
                ? protocol === 'push'
                  ? '被 _PushDcpStripe 边界页裁剪跳过，待 D 首步 Replay 镜像写入 Host Source'
                  : '待 D 首步 Replay 镜像写入 Host Source'
                : '尚未写入 Host Source'
              : phase === 'receiving'
                ? protocol === 'push'
                  ? `正由 P${sender} 经 MemFabric Layerwise Push 写入 Host Source（kernel block ${pageIdx}）`
                  : `正由 D0 经 MemFabric Pull (RDMA READ) 从 P${sender} 整页拉入 Host Source（kernel block ${pageIdx}）`
                : phase === 'reading'
                  ? `HiSparse Top-K 命中 kernel block ${pageIdx}：正从 CPU Host Source 加载至 D NPU`
                  : phase === 'active'
                    ? '由 D 本地 Eager Host Mirroring 写入 Host Source'
                    : isPushed
                      ? `已驻留 Host Source（${protocol === 'push' ? `由 P${sender} 推送` : `从 P${sender} Pull 拉取`}，kernel block ${pageIdx}）`
                      : `已驻留 Host Source（由 D0 镜像写入，kernel block ${pageIdx}）`
            const title = `[L${layerIdx}] Decode Host Source · 位置 ${i}「${state.input.characters[i]}」 · kernel block ${pageIdx} · ${status}`
            const phaseCls =
              phase === 'receiving'
                ? 'receiving'
                : phase === 'reading'
                  ? 'step-reading'
                  : phase === 'active'
                    ? 'step-new'
                    : ''
            const classes = [
              isNext ? '' : 'tok',
              on ? 'on' : '',
              phaseCls,
              on && state.token === i ? 'focus' : '',
              pageBoundary ? 'page-edge' : '',
            ]
              .filter(Boolean)
              .join(' ')
            return (
              <button
                key={i}
                tabIndex={-1}
                data-pos={i}
                data-source={sender !== null ? `P${sender}` : undefined}
                data-local-replay={isReplay || undefined}
                data-tag-slot={(!isNext && (isPushed || isReplay)) || undefined}
                title={title}
                aria-label={title}
                className={classes}
                onClick={() => dispatch({ type: 'token', value: i })}
              >
                {tag}
              </button>
            )
          }

          return (
            <div className={rowClass} key={layerIdx} data-anchor={anchor}>
              <span className="row-label" title={`L${layerIdx} · Decode Shared Host Source (CPU Main KV · Token-Fused)`}>
                {numLayers > 1 && <span className={`layer-tag l${layerIdx}`}>L{layerIdx}</span>}
                Host Main KV
                {layerIdx === 0 && <small>CPU · 仅 D0 MR</small>}
              </span>
              <div className="blocks">{visible.map(renderCell)}</div>
              <span className={`count${activeStep && liveCount === 0 ? ' count-zero' : ''}`}>{liveCount}</span>
              <span className="next-cell">{renderCell(plan.prompt)}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}
