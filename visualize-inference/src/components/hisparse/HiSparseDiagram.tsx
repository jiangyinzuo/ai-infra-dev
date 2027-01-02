import type {
  DiagramNodeId,
  DiagramNodeInfo,
  DiagramRankSlot,
  HiSparseTopology,
  HotTokenSlot,
  MemoryBlock,
} from '../../features/hisparse/hisparseOverview.ts'
import { HotLruPaperFigure } from './HotLruPaperFigure.tsx'
import matrixStyles from './HiSparseExecMatrix.module.css'
import blockStyles from './HiSparseBlockStrip.module.css'
import styles from './HiSparseDiagram.module.css'

interface Props {
  topo: HiSparseTopology
  nodeMap: Record<DiagramNodeId, DiagramNodeInfo>
  selectedId: DiagramNodeId
  onSelect: (id: DiagramNodeId) => void
  onToggleToken: (token: number) => void
  onSelectCell: (layerIndex: number, stepIndex: number) => void
  onStepLayer: (delta: -1 | 1) => void
  onStepToken: (delta: -1 | 1) => void
  onAddToken: () => void
  onResetSequence: () => void
  isCustomSequence: boolean
}

const MAX_INLINE_BLOCKS = 10
const MAX_INLINE_TOKENS_PER_BLOCK = 16

function extraDpLabels(dp: number, prefix: string): (string | 'ellipsis')[] {
  if (dp <= 1) return []
  if (dp <= 4) {
    return Array.from({ length: dp - 1 }, (_, i) => `${prefix} ${i + 1}`)
  }
  return [`${prefix} 1`, 'ellipsis', `${prefix} ${dp - 1}`]
}

function gridColumnsForRanks(tp: number, pcp: number, total: number, sharedHost: boolean): number {
  if (sharedHost) return total
  if (pcp > 1) return Math.min(tp, 4)
  return Math.min(total, 4)
}

function visibleBlocks(blocks: MemoryBlock[]): (MemoryBlock | { ellipsis: number })[] {
  if (blocks.length <= MAX_INLINE_BLOCKS) return blocks
  return [
    ...blocks.slice(0, 5),
    { ellipsis: blocks.length - 9 },
    ...blocks.slice(blocks.length - 4),
  ]
}

function BlockStrip({
  blocks,
  tone,
  onToggleToken,
}: {
  blocks: MemoryBlock[]
  tone: 'prefill' | 'indexer' | 'resident' | 'host'
  onToggleToken: (token: number) => void
}) {
  const items = visibleBlocks(blocks)
  return (
    <div className={blockStyles.blockStrip}>
      {items.map((item, idx) => {
        if ('ellipsis' in item) {
          return (
            <span key={`el-${idx}`} className={blockStyles.blockEllipsis}>
              … +{item.ellipsis} Blocks …
            </span>
          )
        }
        const b = item
        if (b.state === 'released') {
          return (
            <div key={b.blockId} className={blockStyles.blockReleased} title={`Block ${b.blockId}：已被 BlockPool 驱逐（null_block=0），需走 Hot / Host`}>
              <span className={blockStyles.blockTitleMuted}>Block {b.blockId}</span>
              <span className={blockStyles.nullTag}>null</span>
            </div>
          )
        }
        const overCap = b.slots.length > MAX_INLINE_TOKENS_PER_BLOCK
        const shownSlots = overCap
          ? [...b.slots.slice(0, 8), null, ...b.slots.slice(b.slots.length - 4)]
          : b.slots
        const isGpuCopy = b.state === 'gpu_copy'
        const isPinned = b.state === 'pinned'
        const isRevived = isGpuCopy && Boolean(b.isRevivedCopy)
        const isHostPrefix = tone === 'host' && Boolean(b.isPrefixHit)
        const boxClass = isGpuCopy
          ? `${blockStyles.blockBox} ${blockStyles.blockGpuCopy}`
          : isPinned
            ? `${blockStyles.blockBox} ${blockStyles.blockPinned}`
            : `${blockStyles.blockBox} ${blockStyles[`block_${tone}`]}`
        return (
          <div key={b.blockId} className={boxClass}>
            <span
              className={blockStyles.blockTitle}
              title={
                isRevived
                  ? `Block ${b.blockId}：Host 前缀命中并经 _revive_gpu_copies 复活的存活 GPU Copy`
                  : isGpuCopy
                    ? `Block ${b.blockId}：BlockPool 尾优先 unpin 留存 / _promote_imported_pages 晋升的存活 GPU Copy`
                    : isPinned
                      ? `Block ${b.blockId}：ACTIVE_TAIL_PAGES (=2) 硬 Pin 活跃尾页（不可驱逐）`
                      : isHostPrefix
                        ? `Block ${b.blockId}：本地 Host 前缀缓存命中（record_host_prefix_hit，免 Prefill 重算）`
                        : `Block ${b.blockId}`
              }
            >
              Block {b.blockId}
              {isPinned && <i className={blockStyles.blkStateTag}>Pin</i>}
              {isRevived && <i className={blockStyles.blkStateTagCopy}>Revive</i>}
              {isGpuCopy && !isRevived && <i className={blockStyles.blkStateTagCopy}>Copy</i>}
              {isHostPrefix && <i className={blockStyles.blkStateTagPre}>Pre</i>}
            </span>
            <div className={blockStyles.tokenRow}>
              {shownSlots.map((slot, sIdx) => {
                if (slot === null) {
                  return <span key={`ts-${sIdx}`} className={blockStyles.tokEllipsis}>…</span>
                }
                if (slot.token === null) {
                  return <span key={`pad-${sIdx}`} className={blockStyles.tokPad} title="未填满槽位">·</span>
                }
                const tok = slot.token
                const res = slot.resolution ?? 'unselected'
                let stateClass = ''
                if (tone === 'host') {
                  if (res === 'host_miss') stateClass = ` ${blockStyles.tokHostMiss}`
                  else if (res === 'overflow') stateClass = ` ${blockStyles.tokOverflow}`
                  else if (res === 'hot_hit') stateClass = ` ${blockStyles.tokHostInHot}`
                  else if (res === 'resident_hit') stateClass = ` ${blockStyles.tokHostInRes}`
                  else if (slot.inHot) stateClass = ` ${blockStyles.tokHostCachedDim}`
                  else if (slot.inResident) stateClass = ` ${blockStyles.tokHostResDim}`
                  else stateClass = ` ${blockStyles.tokDim}`
                } else {
                  if (res === 'host_miss') stateClass = ` ${blockStyles.tokSelMiss}`
                  else if (res === 'overflow') stateClass = ` ${blockStyles.tokOverflow}`
                  else if (res === 'resident_hit') stateClass = ` ${blockStyles.tokSelRes}`
                  else if (res === 'hot_hit') stateClass = ` ${blockStyles.tokSelHit}`
                  else stateClass = ` ${blockStyles.tokDim}`
                }
                const newClass = slot.isNewDecodeToken ? ` ${blockStyles.tokNewQuery}` : ''
                const statusLabel =
                  res === 'resident_hit'
                    ? 'Resident Hit'
                    : res === 'hot_hit'
                      ? 'Hot Hit'
                      : res === 'host_miss'
                        ? 'Host Miss → 回填 Hot'
                        : res === 'overflow'
                          ? '超出 Hot 容量'
                          : '未选中'
                return (
                  <span
                    key={`t-${tok}`}
                    role="button"
                    tabIndex={0}
                    aria-pressed={slot.selected}
                    className={`${blockStyles.tokCell} ${blockStyles[`tok_${tone}`]}${stateClass}${newClass}`}
                    title={`Token ${tok}${slot.isNewDecodeToken ? '（本步新写 Query）' : ''} · ${statusLabel}（点击切换稀疏注意力选中）`}
                    onClick={e => {
                      e.stopPropagation()
                      onToggleToken(tok)
                    }}
                    onKeyDown={e => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        e.stopPropagation()
                        onToggleToken(tok)
                      }
                    }}
                  >
                    {tok}
                  </span>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}

function HotTokenStrip({
  slots,
  lruSlots,
  lruSegmentCounts,
  blockSize,
}: {
  slots: HotTokenSlot[]
  lruSlots: number[]
  lruSegmentCounts: { untouched: number; refilled: number; hits: number }
  blockSize: number
}) {
  const hotPages = Math.max(1, Math.ceil(slots.length / blockSize))
  return (
    <div className={blockStyles.hotPaperWrap}>
      <table className={blockStyles.hotMiniTable}>
        <tbody>
          <tr>
            <th scope="row" title="1D 稠密数组下标 [0..C-1]（device_global_indices 非哈希表）">[slot]</th>
            {slots.map(s => (
              <td key={`si-${s.slotIndex}`} className={blockStyles.hotMiniHead}>[{s.slotIndex}]</td>
            ))}
          </tr>
          <tr>
            <th scope="row" title="device_global_indices[slot] (int32 1D 数组)：按槽位下标存缓存的 host_row，-1 表示空槽">dgi[]</th>
            {slots.map(s => {
              const cls =
                s.token === null
                  ? blockStyles.hotMiniEmpty
                  : s.status === 'refilled'
                    ? blockStyles.hotMiniRefill
                    : s.status === 'hit'
                      ? blockStyles.hotMiniVal
                      : blockStyles.hotMiniIdle
              const tip =
                s.token === null
                  ? `Slot ${s.slotIndex}：-1 (空)`
                  : s.status === 'refilled'
                    ? `Slot ${s.slotIndex}：Host Miss 回填 host_row ${s.token}${s.prevToken !== null ? `（淘汰 ${s.prevToken}）` : ''}`
                    : s.status === 'hit'
                      ? `Slot ${s.slotIndex}：Hot Hit（host_row ${s.token}）`
                      : `Slot ${s.slotIndex}：未触及缓存（host_row ${s.token}）`
              return (
                <td key={`st-${s.slotIndex}`} className={cls} title={tip}>
                  {s.token === null ? '-1' : s.token}
                </td>
              )
            })}
          </tr>
        </tbody>
      </table>
      <div className={blockStyles.hotLruRow} title="lru_slots[0..C-1] (int16)：pos 0 为 LRU 优先淘汰队头，末尾为 MRU">
        <span className={blockStyles.hotLruEnd}>LRU→</span>
        <span className={blockStyles.hotLruCells}>
          {lruSlots.map((slotId, idx) => {
            const isUntouched = idx < lruSegmentCounts.untouched
            const isRefilled =
              idx >= lruSegmentCounts.untouched &&
              idx < lruSegmentCounts.untouched + lruSegmentCounts.refilled
            const cls = isRefilled
              ? blockStyles.hotLruMiss
              : !isUntouched
                ? blockStyles.hotLruTail
                : idx === 0
                  ? blockStyles.hotLruHead
                  : blockStyles.hotLruMid
            return (
              <span key={`lr-${idx}-${slotId}`} className={cls}>
                {slotId}
              </span>
            )
          })}
        </span>
        <span className={blockStyles.hotLruEnd}>←MRU</span>
        <span className={blockStyles.hotBackingNote}>
          hot_block_table → {hotPages} HMA {hotPages > 1 ? 'pages' : 'page'}
        </span>
      </div>
    </div>
  )
}

function RegionBox({
  title,
  granularity,
  tone,
  selected,
  onClick,
  children,
}: {
  title: string
  granularity: string
  tone: 'prefill' | 'indexer' | 'resident' | 'hot' | 'host'
  selected: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <div
      role="button"
      tabIndex={0}
      className={`${styles.regionBox} ${styles[`region_${tone}`]}${selected ? ` ${styles.regionSelected}` : ''}`}
      onClick={onClick}
      onKeyDown={e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          onClick()
        }
      }}
    >
      <div className={styles.regionHead}>
        <strong className={styles.regionTitle}>{title}</strong>
        <span className={styles.regionMeta}>{granularity}</span>
      </div>
      {children}
    </div>
  )
}

function HiSparseDpDetail({
  title,
  topo,
  selectedId,
  onSelect,
  onToggleToken,
}: {
  title: string
  topo: HiSparseTopology
  selectedId: DiagramNodeId
  onSelect: (id: DiagramNodeId) => void
  onToggleToken: (token: number) => void
}) {
  const {
    ranks,
    tp,
    pcp,
    sharedHostInDp,
    blockSize,
    indexerBlocks,
    residentBlocks,
    hotSlots,
    hostBlocks,
    sparseStep,
    layerIndex,
    layerRole,
    groupId,
    leaderLayerIndex,
  } = topo
  const cols = gridColumnsForRanks(tp, pcp, ranks.length, sharedHostInDp)
  const swapCount = sparseStep.swapEntries.length

  const renderNpuCard = (r: DiagramRankSlot) => (
    <div className={styles.npuCard}>
      <div className={styles.npuHead}>
        <b>{r.label}</b>
        {sharedHostInDp && r.isHostOwner && <span className={styles.ownerPill}>Owner</span>}
        {r.kvHeadTag && <span className={styles.headPill}>{r.kvHeadTag}</span>}
      </div>

      <div className={styles.npuRegions}>
        <RegionBox
          title="Indexer KV"
          granularity={`Block=${blockSize} · 0..${sparseStep.seqLen - 1} 全量`}
          tone="indexer"
          selected={selectedId === 'npu_indexer'}
          onClick={() => onSelect('npu_indexer')}
        >
          <BlockStrip blocks={indexerBlocks} tone="indexer" onToggleToken={onToggleToken} />
        </RegionBox>

        <RegionBox
          title={`Resident KV (Layer ${layerIndex})`}
          granularity={
            topo.allOnDevice
              ? '全部在 Resident（all_context_pages_on_device=True，跳过 Hot）'
              : `尾页 Pin(2块) + BlockPool 留存/晋升 ${topo.gpuCopyBlockIds.length} 块`
          }
          tone="resident"
          selected={selectedId === 'npu_resident'}
          onClick={() => onSelect('npu_resident')}
        >
          <BlockStrip blocks={residentBlocks} tone="resident" onToggleToken={onToggleToken} />
        </RegionBox>

        <RegionBox
          title={`Hot KV (Layer ${layerIndex} · ${layerRole === 'leader' ? 'Leader' : 'Follower'})`}
          granularity={
            layerRole === 'leader'
              ? `${topo.hotCapacity} 槽 · 更新 IndexGroup ${groupId} LRU`
              : `${topo.hotCapacity} 槽 · 复用 Layer ${leaderLayerIndex} LRU`
          }
          tone="hot"
          selected={selectedId === 'npu_hot'}
          onClick={() => onSelect('npu_hot')}
        >
          <HotTokenStrip
            slots={hotSlots}
            lruSlots={sparseStep.finalLruSlots}
            lruSegmentCounts={sparseStep.lruSegmentCounts}
            blockSize={blockSize}
          />
        </RegionBox>
      </div>
    </div>
  )

  return (
    <div className={styles.dpDetail}>
      <div className={styles.dpHeader}>
        <strong>{title}</strong>
      </div>

      {sharedHostInDp ? (
        <div className={styles.sharedBlock}>
          <div className={styles.rankGrid} style={{ ['--cols' as string]: cols }}>
            {ranks.map(r => (
              <div key={r.id}>{renderNpuCard(r)}</div>
            ))}
          </div>

          {cols > 1 && (
            <div className={styles.syncTrack} aria-hidden="true">
              <span>TP 0 Broadcast Sync</span>
            </div>
          )}

          <div className={styles.arrowGrid} style={{ ['--cols' as string]: cols }} aria-hidden="true">
            {ranks.map((r, idx) => (
              <div key={r.id} className={styles.arrowCell}>
                {idx === 0 && (
                  <span className={styles.connD2h}>
                    <i className={styles.stemDown} />
                    <em>D2H</em>
                  </span>
                )}
                <span className={swapCount > 0 ? styles.connDvaMiss : styles.connDvaIdle}>
                  <i className={styles.stemUp} />
                  <em>{swapCount > 0 ? `DVA 回填 ${swapCount} 行` : 'DVA 0 miss（跳过）'}</em>
                </span>
              </div>
            ))}
          </div>

          <RegionBox
            title="Shared Host DRAM"
            granularity={`DP 内 TP 共池 · Host Block = ${blockSize}（按块管 / 按 Token 读）`}
            tone="host"
            selected={selectedId === 'host_source'}
            onClick={() => onSelect('host_source')}
          >
            <BlockStrip blocks={hostBlocks} tone="host" onToggleToken={onToggleToken} />
          </RegionBox>
        </div>
      ) : (
        <div className={styles.rankGrid} style={{ ['--cols' as string]: cols }}>
          {ranks.map((r, idx) => (
            <div key={r.id} className={styles.privateCol}>
              {renderNpuCard(r)}
              <div className={styles.arrowCell} aria-hidden="true">
                <span className={styles.connD2h}>
                  <i className={styles.stemDown} />
                  <em>D2H</em>
                </span>
                <span className={swapCount > 0 ? styles.connDvaMiss : styles.connDvaIdle}>
                  <i className={styles.stemUp} />
                  <em>{swapCount > 0 ? `H2D 回填 ${swapCount} 行` : 'H2D 0 miss（跳过）'}</em>
                </span>
              </div>
              <RegionBox
                title={`Host DRAM ${idx}`}
                granularity={`单卡私有 · Host Block = ${blockSize}`}
                tone="host"
                selected={selectedId === 'host_source'}
                onClick={() => onSelect('host_source')}
              >
                <BlockStrip blocks={hostBlocks} tone="host" onToggleToken={onToggleToken} />
              </RegionBox>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function HiSparseDpCompact({
  label,
  rankCount,
  sharedHostInDp,
  selectedId,
  onSelect,
}: {
  label: string
  rankCount: number
  sharedHostInDp: boolean
  selectedId: DiagramNodeId
  onSelect: (id: DiagramNodeId) => void
}) {
  const n = Math.min(rankCount, 4)
  return (
    <div className={styles.dpCompact} title={`${label}（独立副本，不共享内存）`}>
      <div className={styles.dpCompactHead}>{label}</div>
      <div className={styles.compactNpuRow} style={{ ['--cols' as string]: n }}>
        {Array.from({ length: n }, (_, i) => (
          <div key={i} className={styles.compactNpu}>
            <span className={`${styles.miniStrip} ${styles.miniIndexer}`} onClick={() => onSelect('npu_indexer')} />
            <span className={`${styles.miniStrip} ${styles.miniResident}`} onClick={() => onSelect('npu_resident')} />
            <span className={`${styles.miniStrip} ${styles.miniHot}`} onClick={() => onSelect('npu_hot')} />
          </div>
        ))}
      </div>
      <div className={styles.compactArrow} aria-hidden="true">↕</div>
      {sharedHostInDp ? (
        <div
          role="button"
          tabIndex={0}
          className={`${styles.compactHostBar}${selectedId === 'host_source' ? ` ${styles.regionSelected}` : ''}`}
          onClick={() => onSelect('host_source')}
          onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect('host_source') } }}
        >
          Host DRAM
        </div>
      ) : (
        <div className={styles.compactPrivateRow} style={{ ['--cols' as string]: n }}>
          {Array.from({ length: n }, (_, i) => (
            <div
              key={i}
              role="button"
              tabIndex={0}
              className={`${styles.compactHostBar}${selectedId === 'host_source' ? ` ${styles.regionSelected}` : ''}`}
              onClick={() => onSelect('host_source')}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect('host_source') } }}
            />
          ))}
        </div>
      )}
    </div>
  )
}

function PrefillTier({
  topo,
  selectedId,
  onSelect,
  onToggleToken,
}: {
  topo: HiSparseTopology
  selectedId: DiagramNodeId
  onSelect: (id: DiagramNodeId) => void
  onToggleToken: (token: number) => void
}) {
  const extras = extraDpLabels(topo.prefillDP, 'Prefill DP')
  const cols = gridColumnsForRanks(topo.prefillTP, topo.prefillPCP, topo.prefillRanks.length, false)

  return (
    <div className={styles.instancePrefill}>
      <div className={styles.instanceBar}>
        <span className={styles.badgePrefill}>Prefill · Prompt 0..{topo.numTokens - 1}</span>
        {topo.prefillDCP > 1 && (
          <span className={styles.dcpFormula}>
            Logical Block = {topo.prefillBlockSize} × {topo.prefillDCP} = {topo.prefillEffectiveBlockSize} · Physical Block = {topo.prefillBlockSize}
          </span>
        )}
      </div>

      <div className={styles.dpRow}>
        <div className={styles.dpDetail}>
          <div className={styles.dpHeader}>
            <strong>Prefill DP 0</strong>
          </div>
          <div className={styles.rankGrid} style={{ ['--cols' as string]: cols }}>
            {topo.prefillRanks.map(r => {
              const shardBlocks = topo.prefillBlocksByDcpRank[r.dcpRank] ?? []
              return (
                <div key={r.id} className={styles.npuCard}>
                  <div className={styles.npuHead}>
                    <b>{r.label}</b>
                    {r.showDcpTag && <span className={styles.dcpMini}>DCP {r.dcpRank}</span>}
                    {r.kvHeadTag && <span className={styles.headPill}>{r.kvHeadTag}</span>}
                  </div>
                  <div className={styles.npuRegions}>
                    <RegionBox
                      title="Main KV"
                      granularity={`Physical Block = ${topo.prefillBlockSize}`}
                      tone="prefill"
                      selected={selectedId === 'prefill_kv'}
                      onClick={() => onSelect('prefill_kv')}
                    >
                      <BlockStrip blocks={shardBlocks} tone="prefill" onToggleToken={onToggleToken} />
                    </RegionBox>
                    <RegionBox
                      title="Indexer KV"
                      granularity={`Physical Block = ${topo.prefillBlockSize}`}
                      tone="indexer"
                      selected={selectedId === 'prefill_kv'}
                      onClick={() => onSelect('prefill_kv')}
                    >
                      <BlockStrip blocks={shardBlocks} tone="indexer" onToggleToken={onToggleToken} />
                    </RegionBox>
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {extras.length > 0 && <div className={styles.dpDivider} aria-hidden="true" />}

        {extras.map((item, idx) =>
          item === 'ellipsis' ? (
            <div key={`pe-${idx}`} className={styles.dpEllipsis}>···</div>
          ) : (
            <div key={item} className={styles.dpCompactPrefill} title={`${item}（独立副本）`}>
              <div className={styles.dpCompactHead}>{item}</div>
              <div className={styles.compactNpuRow} style={{ ['--cols' as string]: Math.min(topo.prefillRanks.length, 4) }}>
                {Array.from({ length: Math.min(topo.prefillRanks.length, 4) }, (_, i) => (
                  <div key={i} className={styles.compactNpu}>
                    <span className={`${styles.miniStrip} ${styles.miniPrefill}`} onClick={() => onSelect('prefill_kv')} />
                    <span className={`${styles.miniStrip} ${styles.miniIndexer}`} onClick={() => onSelect('prefill_kv')} />
                  </div>
                ))}
              </div>
            </div>
          ),
        )}
      </div>
    </div>
  )
}

export function HiSparseDiagram({
  topo,
  nodeMap,
  selectedId,
  onSelect,
  onToggleToken,
  onSelectCell,
  onStepLayer,
  onStepToken,
  onAddToken,
  onResetSequence,
  isCustomSequence,
}: Props) {
  const extras = extraDpLabels(topo.dp, topo.split ? 'Decode DP' : 'DP')
  const info = nodeMap[selectedId] ?? nodeMap.host_source
  const {
    sparseStep,
    sparseTrajectory,
    layerRole,
    layerIndex,
    groupId,
    leaderLayerIndex,
    numLayers,
    indexGroupSize,
  } = topo
  const { steps, activeStepIndex, stepResults, layerRows, numGroups } = sparseTrajectory
  const visibleTokenLimit = Math.min(sparseStep.seqLen, 48)
  const groupEndLayer = Math.min(numLayers - 1, leaderLayerIndex + indexGroupSize - 1)
  const canPrevLayer = activeStepIndex > 0 || layerIndex > 0
  const canNextLayer = activeStepIndex < steps.length - 1 || layerIndex < numLayers - 1
  const canPrevToken = activeStepIndex > 0
  const canNextToken = activeStepIndex < steps.length - 1

  const renderHiSparseTier = () => (
    <div className={topo.split ? styles.instanceDecode : styles.instanceUnified}>
      <div className={styles.instanceBar}>
        <span className={topo.split ? styles.badgeDecode : styles.badgeUnified}>
          {topo.split ? 'Decode · HiSparse' : '混部 · HiSparse'}
        </span>
        <span className={styles.dcpFormula}>
          Decode 第 {sparseStep.decodeStepNum} 步（Query = Token {sparseStep.queryToken}，seq_len = {sparseStep.seqLen}）· Layer {layerIndex}（IndexGroup {groupId} {layerRole === 'leader' ? 'Leader' : `Follower ← Layer ${leaderLayerIndex}`}）
        </span>
        {topo.dp > 1 && (
          <span className={styles.noDpPoolTag}>无跨 DP 共池（Host 池按 DP 隔离）</span>
        )}
      </div>

      <div className={styles.dpRow}>
        <HiSparseDpDetail
          title={topo.split ? 'Decode DP 0' : 'DP 0'}
          topo={topo}
          selectedId={selectedId}
          onSelect={onSelect}
          onToggleToken={onToggleToken}
        />

        {extras.length > 0 && (
          <div className={styles.dpDividerLabeled} aria-hidden="true">
            <span>隔离</span>
          </div>
        )}

        {extras.map((item, idx) =>
          item === 'ellipsis' ? (
            <div key={`de-${idx}`} className={styles.dpEllipsis}>···</div>
          ) : (
            <HiSparseDpCompact
              key={item}
              label={item}
              rankCount={topo.ranks.length}
              sharedHostInDp={topo.sharedHostInDp}
              selectedId={selectedId}
              onSelect={onSelect}
            />
          ),
        )}
      </div>
    </div>
  )

  const renderMemFabricBand = () => (
    <div
      role="button"
      tabIndex={0}
      className={`${styles.memfabricBand}${selectedId === 'memfabric_link' ? ` ${styles.regionSelected}` : ''}`}
      onClick={() => onSelect('memfabric_link')}
      onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect('memfabric_link') } }}
    >
      <span className={styles.bridgeTitle}>MemFabric</span>
      <span className={styles.bridgeProto}>{topo.pdTransport === 'push' ? 'Layerwise Push' : 'MemFabric Pull'}</span>
      <span className={styles.routeIndexer}>↓ Indexer KV → Decode NPU</span>
      <span className={styles.routeMain}>↓ Main KV → {topo.sharedHostInDp ? 'Decode Shared Host DRAM' : 'Decode Host DRAM'}</span>
    </div>
  )

  const renderGlobalStoreRail = () => (
    <div
      role="button"
      tabIndex={0}
      className={`${styles.globalStoreRail}${selectedId === 'ascend_store' ? ` ${styles.regionSelected}` : ''}`}
      onClick={() => onSelect('ascend_store')}
      onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect('ascend_store') } }}
    >
      <div className={styles.storeRailTop}>
        <span className={styles.storeScope}>最外层 · 全局共池</span>
        <strong className={styles.storeRailTitle}>AscendStore</strong>
        <span className={styles.storeRailSub}>MemCache / Mooncake</span>
        <span className={styles.storeRailSub}>跨 P / D · 跨 DP</span>
      </div>

      <div className={styles.storeRailBlocks}>
        <span className={styles.storeRailSecLabel}>前缀 Block 池</span>
        <div className={styles.storeMiniBlocks}>
          {topo.hostBlocks.slice(0, 4).map(b => (
            <span key={b.blockId} className={styles.storeMiniBlock}>
              Block {b.blockId}
            </span>
          ))}
          {topo.hostBlocks.length > 4 && (
            <span className={styles.storeMiniMore}>+{topo.hostBlocks.length - 4}</span>
          )}
        </div>
      </div>

      <div className={styles.storeRailRules}>
        <span className={styles.ruleOk}>✓ Prefill 读写</span>
        <span className={styles.ruleCap}>✓ Decode 贡献 DRAM</span>
        <span className={styles.ruleNo}>✕ Decode 读写</span>
        <span className={styles.ruleNo}>✕ store_tp_size</span>
      </div>
    </div>
  )

  return (
    <div className={matrixStyles.wrap}>
      {/* Full Layers x Decode Tokens Execution Matrix + Editable Top-K Bar */}
      <div className={matrixStyles.timelinePanel}>
        <div className={matrixStyles.coordHeader}>
          <div className={matrixStyles.coordText}>
            <strong>
              Decode 第 {sparseStep.decodeStepNum} 步（Query = Token {sparseStep.queryToken} → 预测 Token {sparseStep.predictedToken}，seq_len = {sparseStep.seqLen}）· Layer {layerIndex}（IndexGroup {groupId}{' '}
              {layerRole === 'leader' ? 'Leader' : `Follower ← 复用 Layer ${leaderLayerIndex}`}）
            </strong>
            <span className={matrixStyles.coordMeta}>
              Prompt: 0..{topo.numTokens - 1} · Decode 已写入: {topo.numTokens}..{sparseStep.queryToken} · 展开 {numLayers} Layers × {steps.length} Tokens（{numGroups} 个 IndexGroup）
            </span>
          </div>
          <div className={matrixStyles.stepActions}>
            <span
              role="button"
              tabIndex={canPrevLayer ? 0 : -1}
              aria-disabled={!canPrevLayer}
              className={`${matrixStyles.navAction}${!canPrevLayer ? ` ${matrixStyles.navActionDisabled}` : ''}`}
              title="按真实执行顺序退回上一 Layer（Layer 0 退至上一步末层）"
              onClick={() => canPrevLayer && onStepLayer(-1)}
              onKeyDown={e => {
                if ((e.key === 'Enter' || e.key === ' ') && canPrevLayer) {
                  e.preventDefault()
                  onStepLayer(-1)
                }
              }}
            >
              ← 上一 Layer
            </span>
            <span
              role="button"
              tabIndex={canNextLayer ? 0 : -1}
              aria-disabled={!canNextLayer}
              className={`${matrixStyles.navAction}${!canNextLayer ? ` ${matrixStyles.navActionDisabled}` : ''}`}
              title="按真实执行顺序前进到下一 Layer（末层进入下一个 Decode Token 的 Layer 0）"
              onClick={() => canNextLayer && onStepLayer(1)}
              onKeyDown={e => {
                if ((e.key === 'Enter' || e.key === ' ') && canNextLayer) {
                  e.preventDefault()
                  onStepLayer(1)
                }
              }}
            >
              下一 Layer →
            </span>
            <span
              role="button"
              tabIndex={canPrevToken ? 0 : -1}
              aria-disabled={!canPrevToken}
              className={`${matrixStyles.navAction}${!canPrevToken ? ` ${matrixStyles.navActionDisabled}` : ''}`}
              title="同一 Layer 退回上一个 Decode Token"
              onClick={() => canPrevToken && onStepToken(-1)}
              onKeyDown={e => {
                if ((e.key === 'Enter' || e.key === ' ') && canPrevToken) {
                  e.preventDefault()
                  onStepToken(-1)
                }
              }}
            >
              ← 上一 Token
            </span>
            <span
              role="button"
              tabIndex={canNextToken ? 0 : -1}
              aria-disabled={!canNextToken}
              className={`${matrixStyles.navAction}${!canNextToken ? ` ${matrixStyles.navActionDisabled}` : ''}`}
              title="同一 Layer 前进到下一个 Decode Token"
              onClick={() => canNextToken && onStepToken(1)}
              onKeyDown={e => {
                if ((e.key === 'Enter' || e.key === ' ') && canNextToken) {
                  e.preventDefault()
                  onStepToken(1)
                }
              }}
            >
              下一 Token →
            </span>
            <span
              role="button"
              tabIndex={0}
              className={matrixStyles.navAction}
              title="无上限追加下一个 Decode Token 列"
              onClick={onAddToken}
              onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  onAddToken()
                }
              }}
            >
              + 下一个 Token
            </span>
            {isCustomSequence && (
              <span
                role="button"
                tabIndex={0}
                className={matrixStyles.resetLink}
                onClick={onResetSequence}
                onKeyDown={e => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    onResetSequence()
                  }
                }}
              >
                重置
              </span>
            )}
          </div>
        </div>

        <div className={matrixStyles.sparseBar}>
          <span className={matrixStyles.sparseBarTitle}>
            Decode #{sparseStep.decodeStepNum} · IndexGroup {groupId}（Layer {leaderLayerIndex}
            {groupEndLayer > leaderLayerIndex ? `..${groupEndLayer}` : ''}）Top-K {sparseStep.selectedTokens.length}/{topo.topK}
          </span>
          <div className={matrixStyles.sparseTokenList}>
            {Array.from({ length: visibleTokenLimit }, (_, tok) => {
              const st = sparseStep.tokenStatusMap[tok] ?? 'unselected'
              const cls =
                st === 'resident_hit'
                  ? matrixStyles.spTokRes
                  : st === 'hot_hit'
                    ? matrixStyles.spTokHit
                    : st === 'host_miss'
                      ? matrixStyles.spTokMiss
                      : st === 'overflow'
                        ? matrixStyles.spTokOver
                        : matrixStyles.spTokOff
              const isBoundary = tok === topo.numTokens
              const isQuery = tok === sparseStep.queryToken
              return (
                <span key={tok} className={matrixStyles.spTokWrap}>
                  {isBoundary && <span className={matrixStyles.promptDecodeSep} title="左侧为 Prompt，右侧为 Decode 生成 Token">|</span>}
                  <span
                    role="button"
                    tabIndex={0}
                    aria-pressed={st !== 'unselected'}
                    className={`${matrixStyles.spTok} ${cls}${isQuery ? ` ${matrixStyles.spTokQuery}` : ''}`}
                    title={isQuery ? `Token ${tok}（本步新写入 Query Token）` : `Token ${tok}`}
                    onClick={() => onToggleToken(tok)}
                    onKeyDown={e => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        onToggleToken(tok)
                      }
                    }}
                  >
                    {tok}
                  </span>
                </span>
              )
            })}
            {sparseStep.seqLen > visibleTokenLimit && (
              <span className={matrixStyles.spTokMore}>
                … 至 Token {sparseStep.seqLen - 1}（图中 Token 均可直接点选）
              </span>
            )}
          </div>
          <div className={matrixStyles.sparseStats}>
            <span className={matrixStyles.statOcc}>
              Hot {sparseStep.occupiedBefore}→{sparseStep.occupiedAfter}/{sparseStep.capacity}
            </span>
            <span className={matrixStyles.statRes}>Resident {sparseStep.residentHits.length}</span>
            <span className={matrixStyles.statHit}>Hot {sparseStep.hotHits.length}</span>
            <span className={matrixStyles.statMiss}>
              Miss {sparseStep.hostMisses.length}
              {sparseStep.evictionCount > 0 ? `（踢${sparseStep.evictionCount}）` : ''}
            </span>
            {sparseStep.overflowTokens.length > 0 && (
              <span className={matrixStyles.statOver}>溢出 {sparseStep.overflowTokens.length}</span>
            )}
          </div>
        </div>

        <div className={matrixStyles.matrixWrap}>
          <table className={matrixStyles.matrixTable} aria-label={`${numLayers} Layers × ${steps.length} Decode Tokens 执行矩阵`}>
            <thead>
              <tr>
                <th scope="col" className={matrixStyles.mxCorner}>
                  Layer \ Decode
                </th>
                {stepResults.map((colRes, colIdx) => (
                  <th
                    key={`col-${colIdx}`}
                    scope="col"
                    className={`${matrixStyles.mxColHead}${colIdx === activeStepIndex ? ` ${matrixStyles.mxColHeadActive}` : ''}`}
                    onClick={() => onSelectCell(layerIndex, colIdx)}
                  >
                    <span>Decode #{colRes.decodeStepNum}</span>
                    <small>Q=Token {colRes.queryToken}</small>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {layerRows.map(row => {
                const isGroupBoundary = row.layerIndex > 0 && row.layerIndex % indexGroupSize === 0
                const isActiveRow = row.layerIndex === layerIndex
                return (
                  <tr
                    key={`layer-${row.layerIndex}`}
                    className={`${isGroupBoundary ? matrixStyles.mxGroupStart : ''}${isActiveRow ? ` ${styles.mxRowActive}` : ''}`}
                  >
                    <th
                      scope="row"
                      className={`${matrixStyles.mxRowHead}${isActiveRow ? ` ${matrixStyles.mxRowHeadActive}` : ''}`}
                      onClick={() => onSelectCell(row.layerIndex, activeStepIndex)}
                    >
                      <span className={matrixStyles.mxLayerName}>Layer {row.layerIndex}</span>
                      <span className={row.role === 'leader' ? matrixStyles.mxTagLeader : matrixStyles.mxTagFollower}>
                        G{row.groupId} {row.role === 'leader' ? 'Leader' : 'Follower'}
                      </span>
                    </th>
                    {row.stepResults.map((cellRes, colIdx) => {
                      const isActive = row.layerIndex === layerIndex && colIdx === activeStepIndex
                      const isSharedPeer =
                        !isActive && row.groupId === groupId && colIdx === activeStepIndex
                      const isLeader = row.role === 'leader'
                      let cellStateClass = matrixStyles.mxCellFollower
                      if (isActive) {
                        cellStateClass = matrixStyles.mxCellActive
                      } else if (isLeader) {
                        cellStateClass =
                          cellRes.evictionCount > 0
                            ? matrixStyles.mxCellEvict
                            : cellRes.hostMisses.length === 0
                              ? matrixStyles.mxCellAllHit
                              : matrixStyles.mxCellLeader
                      } else if (isSharedPeer) {
                        cellStateClass = matrixStyles.mxCellPeer
                      }

                      const tagsText = cellRes.finalHotTags.map(t => (t === null ? '-' : String(t))).join(',')
                      const lruText = cellRes.finalLruSlots.join(',')
                      const cellTip = isLeader
                        ? `Layer ${row.layerIndex}（IndexGroup ${row.groupId} Leader）· Decode #${cellRes.decodeStepNum}（Q=Token ${cellRes.queryToken}）\nTopK: [${cellRes.selectedTokens.join(', ')}]\ntag: [${tagsText}] · lru(LRU→MRU): [${lruText}]\nHot ${cellRes.occupiedBefore}→${cellRes.occupiedAfter}/${cellRes.capacity}，Miss ${cellRes.hostMisses.length}，淘汰 ${cellRes.evictionCount}`
                        : `Layer ${row.layerIndex}（IndexGroup ${row.groupId} Follower）· Decode #${cellRes.decodeStepNum}\n复用 Layer ${row.leaderLayerIndex} 的 _SharedTopKState（不改 LRU），本层搬运 ${cellRes.swapEntries.length} 行`

                      return (
                        <td
                          key={`c-${row.layerIndex}-${colIdx}`}
                          role="button"
                          tabIndex={0}
                          aria-pressed={isActive}
                          className={`${matrixStyles.mxCell} ${cellStateClass}${isSharedPeer && isLeader ? ` ${matrixStyles.mxCellPeerLeader}` : ''}`}
                          title={cellTip}
                          onClick={() => onSelectCell(row.layerIndex, colIdx)}
                          onKeyDown={e => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault()
                              onSelectCell(row.layerIndex, colIdx)
                            }
                          }}
                        >
                          {isLeader ? (
                            <div className={matrixStyles.mxLeaderLine}>
                              <span className={matrixStyles.mxMono}>
                                tag:[{tagsText}] lru:[{lruText}]
                              </span>
                              <span
                                className={
                                  isActive
                                    ? matrixStyles.mxBadgeActive
                                    : cellRes.evictionCount > 0 || cellRes.hostMisses.length > 0
                                      ? matrixStyles.mxBadgeMiss
                                      : matrixStyles.mxBadgeHit
                                }
                              >
                                {cellRes.evictionCount > 0
                                  ? `踢${cellRes.evictionCount}`
                                  : cellRes.hostMisses.length > 0
                                    ? `填${cellRes.hostMisses.length}`
                                    : '0 miss'}
                              </span>
                            </div>
                          ) : (
                            <div className={matrixStyles.mxFollowerLine}>
                              <span>↑ 复用 Layer {row.leaderLayerIndex}</span>
                              <span className={isActive ? matrixStyles.mxBadgeActive : matrixStyles.mxBadgeMuted}>
                                {cellRes.swapEntries.length > 0 ? `搬 ${cellRes.swapEntries.length} 行` : '0 miss'}
                              </span>
                            </div>
                          )}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {topo.split ? (
        topo.hasExternalStore ? (
          <div className={styles.pdWithStoreGrid}>
            <div className={styles.pdCellPrefill}>
              <PrefillTier topo={topo} selectedId={selectedId} onSelect={onSelect} onToggleToken={onToggleToken} />
            </div>

            <div className={styles.storeChannelPrefill} aria-hidden="true">
              <span className={styles.chArrowRw}>◄═══►</span>
              <b className={styles.chLabelRw}>前缀读写</b>
              <small className={styles.chSub}>enable_lookup=true</small>
            </div>

            <div className={styles.pdCellBridge}>
              {renderMemFabricBand()}
            </div>

            <div className={styles.storeChannelGap} aria-hidden="true" />

            <div className={styles.pdCellDecode}>
              {renderHiSparseTier()}
            </div>

            <div className={styles.storeChannelDecode} aria-hidden="true">
              <span className={styles.chArrowCap}>────▶</span>
              <b className={styles.chLabelCap}>仅贡献 DRAM</b>
              <small className={styles.chSubNo}>禁止读写 KV</small>
            </div>

            <div className={styles.pdCellGlobalStore}>
              {renderGlobalStoreRail()}
            </div>
          </div>
        ) : (
          <div className={styles.pdStack}>
            <PrefillTier topo={topo} selectedId={selectedId} onSelect={onSelect} onToggleToken={onToggleToken} />
            {renderMemFabricBand()}
            {renderHiSparseTier()}
          </div>
        )
      ) : (
        <div className={styles.colocatedStack}>
          {renderHiSparseTier()}

          {topo.hasExternalStore && (
            <div className={styles.storeWrap}>
              <div className={styles.storeLinks} aria-hidden="true">
                <span>↕ Host + Indexer 整块读写</span>
                {topo.dp > 1 && <span>↕ Host + Indexer 整块读写</span>}
              </div>
              <div
                role="button"
                tabIndex={0}
                className={`${styles.storeBar}${selectedId === 'ascend_store' ? ` ${styles.regionSelected}` : ''}`}
                onClick={() => onSelect('ascend_store')}
                onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect('ascend_store') } }}
              >
                <span className={styles.storeScope}>最外层 · 全局共池</span>
                <strong>AscendStore</strong>
                <span className={styles.storeMetaTag}>跨 DP / 跨实例 · MemCache / Mooncake</span>
                <span className={styles.storeMetaTag}>整块同步（Block = {topo.blockSize}）</span>
                <span className={styles.ruleNo}>✕ use_layerwise / store_tp_size</span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Compact Click Inspector */}
      <div className={blockStyles.inspector}>
        <div className={blockStyles.inspectorTop}>
          <strong>{info.name}</strong>
          <span className={blockStyles.scopeBadge}>{info.scopeBadge}</span>
          <span className={blockStyles.granularityBadge}>{info.granularityBadge}</span>
        </div>
        <div className={blockStyles.inspectorGrid}>
          <div><span>作用</span><p>{info.shortDesc}</p></div>
          <div><span>范围</span><p>{info.where}</p></div>
          <div><span>管理方式</span><p>{info.owner}</p></div>
        </div>
        <details className={blockStyles.moreDetails}>
          <summary>源码与细节</summary>
          <p className={blockStyles.detailBody}>{info.detail}</p>
          <div className={blockStyles.sourceList}>
            {info.sourceFiles.map(src => <code key={src}>{src}</code>)}
          </div>
        </details>
      </div>

      {/* Systems-paper style Hot Buffer Pool & LRU Metadata Figure */}
      <HotLruPaperFigure topo={topo} />
    </div>
  )
}
