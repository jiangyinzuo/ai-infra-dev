import { useState, type CSSProperties } from 'react'
import type { Stage } from '../core/layout.ts'
import {
  allDcpStripeBounds,
  buildHiSparseTransferPlan,
  hisparsePushSourceAt,
  hisparseSummary,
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
}: {
  hostPage: RdmaPagePlan
  idxPage: RdmaPagePlan
  mainLayout: MainKvLayout
  indexerLayout: IndexerLayout
  protocol: HiSparseTransferProtocol
}) {
  const B = hostPage.blockSize
  const baseTok = hostPage.page * B
  const clipped = hostPage.clippedFirst || hostPage.clippedLast
  const isPerToken = hostPage.granularity === 'per-token-row'
  const cardCls = [
    styles.pageCard,
    isPerToken ? styles.pageCardToken : clipped ? styles.pageCardClipped : '',
  ].filter(Boolean).join(' ')

  const renderSlotRow = (label: string, validCls: string, perToken: boolean) => (
    <div className={styles.slotRow}>
      <span className={styles.slotRowLabel}>{label}</span>
      <div className={`${styles.slotCells}${!perToken ? ` ${styles.slotCellsContiguous}` : ''}`} style={{ '--b': B } as CSSProperties}>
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
                    ? `位置 ${tok}（页内行 ${row}）：单独 1 条逐 token RDMA WRITE`
                    : `位置 ${tok}（页内行 ${row}）：合并在同一条连续块/切片 RDMA 内`
                  : `位置 ${tok}（页内行 ${row}）：被 _PushDcpStripe 裁剪跳过`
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
        <span className={styles.pageTag}>页 B{hostPage.page}</span>
        <span className={styles.rankTag}>P{hostPage.senderRank}</span>
        <span className={styles.shardTag}>dcp_rank={hostPage.dcpRank}</span>
        {clipped ? (
          <span className={styles.clipPill}>
            {hostPage.clippedFirst && hostPage.clippedLast
              ? `首尾裁剪 [${hostPage.startRow},${hostPage.stopRow})`
              : hostPage.clippedFirst
                ? `首裁 [${hostPage.startRow},${B})`
                : `尾裁 [0,${hostPage.stopRow})`}
          </span>
        ) : (
          <span className={styles.fullPill}>{protocol === 'pull' ? 'Pull 整页' : '整页'}</span>
        )}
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
}: {
  prefillStage: Stage
  decodeStage: Stage
}) {
  const [protocol, setProtocol] = useState<HiSparseTransferProtocol>('push')
  const [mainLayout, setMainLayout] = useState<MainKvLayout>('token-fused')
  const [indexerLayout, setIndexerLayout] = useState<IndexerLayout>('packed-key-scale')
  const [nonZeroStart, setNonZeroStart] = useState(false)

  const plan = prefillStage.plan
  const endToken = protocol === 'pull' ? plan.prompt : plan.prefix
  const canDemoHeadClip = protocol === 'push' && endToken >= 2
  const startToken = canDemoHeadClip && nonZeroStart ? 1 : 0
  const transferPlan = buildHiSparseTransferPlan(prefillStage, decodeStage, {
    protocol,
    mainLayout,
    indexerLayout,
    startToken,
    endToken,
  })
  const summary = hisparseSummary(prefillStage, decodeStage)
  const stripes = allDcpStripeBounds(prefillStage, startToken, endToken)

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
        ? '按整页块 + 边界页行切片'
        : protocol === 'pull' && mainLayout === 'component-major'
          ? '按整组件块 READ + CPU 重排'
          : '按整页块传输'

  const idxBadgeCls = transferPlan.indexerGranularityTag === 'mixed' ? styles.granMixed : styles.granBlock
  const idxBadgeText =
    transferPlan.indexerGranularityTag === 'mixed' ? '满页整块 + 边界页切片' : '按整页/整组件块'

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
            onClick={() => setProtocol('push')}
          >
            Layerwise Push（P 主动 WRITE）
          </button>
          <button
            type="button"
            className={`${styles.segBtn}${protocol === 'pull' ? ` ${styles.segBtnOn}` : ''}`}
            onClick={() => setProtocol('pull')}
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
            <span className={styles.verdictTitle}>Main MLA KV → Decode Shared Host Source（CPU）</span>
            <span className={`${styles.granBadge} ${mainBadgeCls}`}>{mainBadgeText}</span>
          </div>
          <p className={styles.verdictText}>{transferPlan.mainVerdict}</p>
          <div className={styles.verdictMeta}>
            <span>
              单层 RDMA 描述符：<code>{transferPlan.hostTotalOps}</code> 条
            </span>
            <span>
              仅 D0 注册共享 Host MR，发送副本组：<code>dcp_group 0</code>（
              {summary.hostPushRanks.map(id => `P${id}`).join('、')}）
            </span>
          </div>
        </div>

        <div className={`${styles.verdictCard} ${styles.verdictCardIndexer}`}>
          <div className={styles.verdictHead}>
            <span className={styles.verdictTitle}>Indexer KV → Decode 各卡 NPU Indexer</span>
            <span className={`${styles.granBadge} ${idxBadgeCls}`}>{idxBadgeText}</span>
          </div>
          <p className={styles.verdictText}>{transferPlan.indexerVerdict}</p>
          <div className={styles.verdictMeta}>
            <span>
              单层全 D 卡总描述符：<code>{transferPlan.indexerTotalOpsAllD}</code> 条（{decodeStage.tp} 张 D 卡）
            </span>
            <span>
              副本选主：
              {transferPlan.indexerSendersByD
                .map(item => `D${item.dRank}←g${item.ownerGroup}{${item.pRanks.map(id => `P${id}`).join(',')}}`)
                .join('；')}
            </span>
          </div>
        </div>
      </div>

      <div className={styles.sectionHeader}>
        <strong>
          逐页跨节点传输拆解（区间 [{startToken}, {endToken}) · 页大小 B = interleave = {transferPlan.blockSize} · P DCP = {prefillStage.dcp}）
        </strong>
        <span className={styles.sectionSub}>
          {transferPlan.hostPages.length > maxCards
            ? `展示前 ${maxCards} / ${transferPlan.hostPages.length} 页`
            : `共 ${transferPlan.hostPages.length} 页`}
          {' · '}
          {protocol === 'push'
            ? 'Prefill 复用缓冲在 wait_for_layer_reuse 等待 WRITE 完成后才可覆盖'
            : 'Pull 模式下不支持 Prefill Layerwise 复用缓冲，由 Decode 整页 READ 后按需在 Host CPU 本地重排'}
        </span>
      </div>

      <div className={styles.pageGrid}>
        {shownHostPages.map((hp, i) => (
          <PageSlotCard
            key={hp.page}
            hostPage={hp}
            idxPage={shownIdxPages[i]}
            mainLayout={mainLayout}
            indexerLayout={indexerLayout}
            protocol={protocol}
          />
        ))}
      </div>

      {protocol === 'push' ? (
        <div className={styles.formulaBox}>
          <div className={styles.sectionHeader}>
            <strong>_PushDcpStripe.page_row_bounds 边界页行裁剪公式（hisparse_pd.py）</strong>
            <span className={styles.sectionSub}>
              因 B 整除 I，<code>(t // I) % D</code> 与 <code>map_push_blocks</code> 的 block 归属严格等价
            </span>
          </div>
          <div className={styles.formulaLine}>
            <span>
              <code>owns_first = (start // I) % D == r</code> → 首页起始行{' '}
              <code>owns_first ? start % B : 0</code>
            </span>
            <span>
              <code>owns_last = ((end - 1) // I) % D == r</code> → 末页结束行{' '}
              <code>owns_last ? (end - 1) % B + 1 : B</code>
            </span>
          </div>
          <table className={styles.stripeTable}>
            <thead>
              <tr>
                <th>dcp_rank (r)</th>
                <th>持有全局页</th>
                <th>owns_first</th>
                <th>owns_last</th>
                <th>映射首页有效行</th>
                <th>映射末页有效行</th>
              </tr>
            </thead>
            <tbody>
              {stripes.map(st => {
                const clipped = st.pageWrites.some(w => w.clippedFirst || w.clippedLast)
                const firstPage = st.ownedPages[0]
                const lastPage = st.ownedPages[st.ownedPages.length - 1]
                return (
                  <tr key={st.dcpRank} className={clipped ? styles.stripeRowClipped : undefined}>
                    <td>
                      <code>r = {st.dcpRank}</code>
                    </td>
                    <td>{st.ownedPages.length ? st.ownedPages.map(p => `B${p}`).join('、') : '空 stripe（仍发 DONE）'}</td>
                    <td>
                      {st.ownsFirst ? <span className={styles.yesTag}>True</span> : <span className={styles.noTag}>False</span>}
                    </td>
                    <td>
                      {st.ownsLast ? <span className={styles.yesTag}>True</span> : <span className={styles.noTag}>False</span>}
                    </td>
                    <td>
                      {firstPage !== undefined ? (
                        <code>
                          B{firstPage}: [{st.firstPageStartRow}, {st.ownedPages.length === 1 ? st.lastPageStopRow : st.kernelBlockSize})
                        </code>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td>
                      {lastPage !== undefined ? (
                        <code>
                          B{lastPage}: [{st.ownedPages.length === 1 ? st.firstPageStartRow : 0}, {st.lastPageStopRow})
                        </code>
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
      ) : (
        <p className={styles.pullNote}>
          <strong>Pull vs Push 核心差异：</strong>
          MemFabric Pull（<code>_HiSparsePullThread</code>）始终以<strong>整页 / 整组件块</strong>发起 RDMA READ，不做边界页行裁剪。即使 Prefill 是 <code>Component-Major</code>（NoPE/RoPE 分离），Pull 也只需要每页 2 次整块 READ，随后在 Decode CPU 本地执行 <code>_reorder_host_pages</code> 原地重排成 Token-Fused；而 Layerwise Push 无法在远端 CPU 重排，因此 <code>Component-Major</code> 退化为逐 token 行 WRITE（<code>Token-Fused</code> 则仍按整页块合并 + 边界页切片）。
        </p>
      )}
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
  const summary = hisparseSummary(prefillStage, decodeStage)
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
  const metaText = `仅 D0 注册共享 MR · g0(${hostSendersText}) Push · B=${B} · wait_for_layer_reuse`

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
          查看 Push/Pull 按块 vs 逐 token 分析 ↓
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
            const sender = isPushed ? hisparsePushSourceAt(prefillStage, decodeStage, 0, i, 'host') : null
            const tag = on ? (sender !== null ? `P${sender}` : 'D0') : ''
            const pageIdx = Math.floor(i / B)
            const pageBoundary = !isNext && (i + 1) % B === 0 && i < visible[visible.length - 1]
            const status = !on
              ? isReplay
                ? '被 _PushDcpStripe 边界页裁剪跳过，待 D 首步 Replay 镜像写入 Host Source'
                : '尚未写入 Host Source'
              : phase === 'receiving'
                ? `正由 P${sender} 经 MemFabric Layerwise Push 写入 Host Source（页 B${pageIdx}）`
                : phase === 'reading'
                  ? `HiSparse Top-K 命中页 B${pageIdx}：正从 CPU Host Source 加载至 D NPU`
                  : phase === 'active'
                    ? '由 D 本地 Eager Host Mirroring 写入 Host Source'
                    : isPushed
                      ? `已驻留 Host Source（由 P${sender} 推送，页 B${pageIdx}）`
                      : `已驻留 Host Source（由 D0 镜像写入，页 B${pageIdx}）`
            const title = `[L${layerIdx}] Decode Host Source · 位置 ${i}「${state.input.characters[i]}」 · 页 B${pageIdx} · ${status}`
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
