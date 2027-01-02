import { useState, type CSSProperties } from 'react'
import type { Stage } from '../../core/layout.ts'
import {
  buildHiSparseTransferPlan,
  hisparsePushSourceAt,
  hisparseSummary,
  positiveDivisors,
  resolveKernelBlockSize,
  type HiSparseTransferProtocol,
  type IndexerLayout,
  type MainKvLayout,
  type RdmaPagePlan,
} from '../../features/hisparse/hisparse.ts'
import {
  hostTrackName,
  resolveHostCellPhase,
  type CellPhase,
  type ForwardStep,
} from '../../features/parallelism/forward.ts'
import { indices, sequence } from '../../format.ts'
import type { Dispatch, State } from '../../state.ts'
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

export function HiSparseTransferAnalysis({
  prefillStage,
  decodeStage,
  protocol,
  kvPool,
  onChangeProtocol,
}: {
  prefillStage: Stage
  decodeStage: Stage
  protocol: HiSparseTransferProtocol
  kvPool: boolean
  onChangeProtocol: (next: HiSparseTransferProtocol) => void
}) {
  const [mainLayout, setMainLayout] = useState<MainKvLayout>('token-fused')
  const [indexerLayout, setIndexerLayout] = useState<IndexerLayout>('packed-key-scale')
  const [kernelBlockOverride, setKernelBlockOverride] = useState<number | null>(null)
  const [managerMult, setManagerMult] = useState<1 | 2>(1)

  const plan = prefillStage.plan
  const startToken = plan.startToken
  const endToken = plan.endToken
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
      <div className={styles.toolbar}>
        <div className={styles.switchGroup} role="group" aria-label="传输模式">
          <span className={styles.switchTitle}>传输模式</span>
          <button
            type="button"
            className={`${styles.segBtn}${protocol === 'push' ? ` ${styles.segBtnOn}` : ''}`}
            title="Prefill 逐层主动 RDMA WRITE"
            onClick={() => onChangeProtocol('push')}
          >
            Layerwise Push
          </button>
          <button
            type="button"
            className={`${styles.segBtn}${protocol === 'pull' ? ` ${styles.segBtnOn}` : ''}`}
            title="Decode 主动 RDMA READ"
            onClick={() => onChangeProtocol('pull')}
          >
            MemFabric Pull
          </button>
        </div>

        <div className={styles.switchGroup} role="group" aria-label="Prefill Main KV 排布">
          <span className={styles.switchTitle}>Main KV</span>
          <button
            type="button"
            className={`${styles.segBtn}${mainLayout === 'token-fused' ? ` ${styles.segBtnOn}` : ''}`}
            title="Token-Fused 单基址"
            onClick={() => setMainLayout('token-fused')}
          >
            Token-Fused
          </button>
          <button
            type="button"
            className={`${styles.segBtn}${mainLayout === 'component-major' ? ` ${styles.segBtnOn}` : ''}`}
            title="Component-Major（NoPE / RoPE 分离）"
            onClick={() => setMainLayout('component-major')}
          >
            Component-Major
          </button>
        </div>

        <div className={styles.switchGroup} role="group" aria-label="Indexer 排布">
          <span className={styles.switchTitle}>Indexer</span>
          {(
            [
              ['key-only', 'Key-Only'],
              ['packed-key-scale', 'Packed'],
              ['split-key-scale', 'Split'],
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

        {kernelChoices.length > 1 && (
          <div className={styles.switchGroup} role="group" aria-label="kernel_block_size">
            <span className={styles.switchTitle}>kernel_block</span>
            {kernelChoices.map(k => (
              <button
                key={k}
                type="button"
                className={`${styles.segBtn}${effectiveBk === k ? ` ${styles.segBtnOn}` : ''}`}
                onClick={() => setKernelBlockOverride(k === interleave ? null : k)}
              >
                {k}
              </button>
            ))}
          </div>
        )}

        <div className={styles.switchGroup} role="group" aria-label="block_size_scale">
          <span className={styles.switchTitle}>physical</span>
          {([1, 2] as const).map(mult => (
            <button
              key={mult}
              type="button"
              className={`${styles.segBtn}${managerMult === mult ? ` ${styles.segBtnOn}` : ''}`}
              title={`P 端 Manager physical block = ${mult} × interleave = ${mult * interleave}（block_size_scale = ${(mult * interleave) / effectiveBk}）`}
              onClick={() => setManagerMult(mult)}
            >
              {mult}×interleave
            </button>
          ))}
        </div>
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
              区间 <code>[{startToken}, {endToken})</code>
            </span>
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
            const isPreCached = on && i < plan.startToken
            const isPushed = i >= plan.startToken && i < plan.prefix
            const isReplay = plan.reachesPromptEnd && i === plan.last && plan.prefix < plan.prompt
            const isNext = i === plan.prompt
            const isTruncated = !isNext && !isReplay && i >= plan.prefix
            const sender = isPushed ? hisparsePushSourceAt(prefillStage, decodeStage, 0, i, 'host', protocol) : null
            const tag = isPreCached ? '缓' : on ? (sender !== null ? `P${sender}` : 'D0') : ''
            const pageIdx = Math.floor(i / B)
            const pageBoundary = !isNext && (i + 1) % B === 0 && i < visible[visible.length - 1]
            const status = !on
              ? isTruncated
                ? `超出 req.end_token（${plan.endToken}），未进入本轮传输`
                : isReplay
                  ? protocol === 'push'
                    ? '被 _PushDcpStripe 边界页裁剪跳过，待 D 首步 Replay 镜像写入 Host Source'
                    : '待 D 首步 Replay 镜像写入 Host Source'
                  : '尚未写入 Host Source'
              : isPreCached
                ? phase === 'reading'
                  ? `已命中缓存（< req.start_token=${plan.startToken}）· HiSparse Top-K 正加载至 D NPU`
                  : `已驻留 Host Source（< req.start_token=${plan.startToken}，前置缓存跳过重传，kernel block ${pageIdx}）`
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
                type="button"
                tabIndex={-1}
                data-pos={i}
                data-source={isPreCached ? undefined : sender !== null ? `P${sender}` : undefined}
                data-precached={isPreCached || undefined}
                data-local-replay={isReplay || undefined}
                data-p-skipped={isTruncated || undefined}
                data-tag-slot={(!isNext && (isPreCached || isPushed || isReplay)) || undefined}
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
