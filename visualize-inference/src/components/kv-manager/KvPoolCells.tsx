import { formatByteSize, type KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import type { MemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import type { WalkthroughBlockBadge } from '../../features/kv-manager/kvWalkthrough.ts'
import kvShared from '../../styles/kvShared.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './KvPoolCells.module.css'

type PhysBlk = KvManagerSnapshot['physicalBlocks'][number]

const NULL_BLOCK_TITLE =
  '全0（不存元数据）：给滑窗/Mamba/HiSparse 空位读 0 防越界；warmup 和 graph capture 时也把假请求的 KV 临时写这里，跑完清 0'

function getCellTintStyle(
  state: PhysBlk['state'],
  refCount: number,
  color: string | null,
): { background: string } | undefined {
  if (!color) return undefined
  if (state === 'shared') {
    return { background: `color-mix(in srgb, ${color} ${refCount >= 3 ? '52%' : '38%'}, white)` }
  }
  if (state === 'active') return { background: `color-mix(in srgb, ${color} 18%, white)` }
  if (state === 'cached_free') return { background: `color-mix(in srgb, ${color} 6%, white)` }
  return undefined
}

function getRefClassName(state: PhysBlk['state'] | 'free'): string {
  if (state === 'shared') return styles.refShared
  if (state === 'active') return styles.refOne
  return styles.refZero
}

function buildPhysCellClassName(args: {
  state: string
  wtBadge?: WalkthroughBlockBadge
  hit: boolean
  paired: boolean
  dim: boolean
}): string {
  const { state, wtBadge, hit, paired, dim } = args
  const parts = [styles.physCell]
  if (styles[`p_${state}`]) parts.push(styles[`p_${state}`])
  if (wtBadge) parts.push(styles[`wtRing_${wtBadge.tone}`])
  if (hit) parts.push(styles.cellSelected)
  if (paired) parts.push(styles.cellPaired)
  if (dim) parts.push(styles.cellDim)
  return parts.join(' ')
}

function HostPoolCell({
  hb,
  hostColor,
  hostAnchorPrefix,
  wtBadge,
  hit,
  paired,
  dim,
  onPickHost,
}: {
  hb: KvManagerSnapshot['hostBlocks'][number]
  hostColor: string
  hostAnchorPrefix: string
  wtBadge: WalkthroughBlockBadge | undefined
  hit: boolean
  paired: boolean
  dim: boolean
  onPickHost: (blockId: number) => void
}) {
  const bg =
    hb.state === 'shared'
      ? { background: `color-mix(in srgb, ${hostColor} ${hb.refCount >= 3 ? '50%' : '38%'}, white)` }
      : hb.state === 'active'
        ? { background: `color-mix(in srgb, ${hostColor} 18%, white)` }
        : undefined
  const refText = hb.state === 'null' ? '全0' : hb.state === 'free' ? 'ref_cnt=0' : `ref_cnt=${hb.refCount}`

  return (
    <div
      data-wt-anchor={hostAnchorPrefix ? `${hostAnchorPrefix}${hb.blockId}` : undefined}
      className={buildPhysCellClassName({ state: hb.state, wtBadge, hit, paired, dim })}
      style={bg}
      onClick={() => hb.state !== 'null' && onPickHost(hb.blockId)}
    >
      {wtBadge && <em className={`${styles.physWtRibbon} ${styles[`wtBg_${wtBadge.tone}`]}`}>{wtBadge.label}</em>}
      <b>Host #{hb.blockId}</b>
      <span className={`${styles.physRef} ${getRefClassName(hb.state)}`}>{refText}</span>
    </div>
  )
}

export function HostPoolSection({
  snap,
  selectedHostId,
  selectedGroupId,
  pairedHostId = null,
  hasSelection,
  hostAnchorPrefix = '',
  hostSubNote = null,
  hostBadges,
  onPickHost,
}: {
  snap: KvManagerSnapshot
  selectedHostId: number | null
  selectedGroupId: string | null
  pairedHostId?: number | null
  hasSelection: boolean
  hostAnchorPrefix?: string
  hostSubNote?: string | null
  hostBadges?: Record<number, WalkthroughBlockBadge>
  onPickHost: (blockId: number | null) => void
}) {
  const hostCol = snap.hostColumn
  if (!hostCol) return null
  return (
    <div className={styles.poolBoxHost}>
      <div className={kvShared.poolHeader}>
        <strong>Host DRAM 源池（HiSparseHostManager，独立 Host ID）</strong>
        <FormulaTip tip={snap.hostFormula ? `${snap.hostFormula}\n${snap.hostFormulaTooltip ?? ''}`.trim() : null}>
          <span>host_bytes_per_block={formatByteSize(hostCol.payloadBytes)}</span>
        </FormulaTip>
      </div>
      {hostSubNote && <div className={styles.hostSubNote}>{hostSubNote}</div>}
      <div className={styles.physGridHost}>
        {snap.hostBlocks.map(hb => {
          const hit = selectedHostId === hb.blockId || selectedGroupId === hostCol.id
          return (
            <HostPoolCell
              key={`hb-${hb.blockId}`}
              hb={hb}
              hostColor={hostCol.color}
              hostAnchorPrefix={hostAnchorPrefix}
              wtBadge={hostBadges?.[hb.blockId]}
              hit={hit}
              paired={!hit && pairedHostId === hb.blockId}
              dim={hasSelection && !hit}
              onPickHost={onPickHost}
            />
          )
        })}
      </div>
    </div>
  )
}

function SplitPlaneCell({
  blk,
  partLabel,
  partColor,
  planeIdx,
  blockBytes,
  wtBadge,
  anchorPrefix,
  hit,
  paired,
  dim,
  onPickPhys,
}: {
  blk: PhysBlk
  partLabel: string
  partColor: string
  planeIdx: number
  blockBytes: number
  wtBadge: WalkthroughBlockBadge | undefined
  anchorPrefix: string
  hit: boolean
  paired: boolean
  dim: boolean
  onPickPhys: (blockId: number) => void
}) {
  const tintColor = blk.state === 'active' && !blk.groupId ? null : partColor
  const refLabel =
    blk.state === 'null'
      ? '全0'
      : blk.state === 'free' || blk.state === 'cached_free'
        ? 'ref_cnt=0'
        : `ref_cnt=${blk.refCount}`
  return (
    <div
      data-wt-anchor={
        planeIdx === 0 ? `${anchorPrefix}slab-${blk.blockId}` : `${anchorPrefix}slab-p${planeIdx}-${blk.blockId}`
      }
      className={buildPhysCellClassName({ state: blk.state, wtBadge, hit, paired, dim })}
      style={getCellTintStyle(blk.state, blk.refCount, tintColor)}
      onClick={() => onPickPhys(blk.blockId)}
      title={
        blk.state === 'null' ? NULL_BLOCK_TITLE : `${partLabel} Block #${blk.blockId}（${formatByteSize(blockBytes)}）`
      }
    >
      {wtBadge && <em className={`${styles.physWtRibbon} ${styles[`wtBg_${wtBadge.tone}`]}`}>{wtBadge.label}</em>}
      <b>Block #{blk.blockId}</b>
      <span className={`${styles.physRef} ${getRefClassName(blk.state)}`}>{refLabel}</span>
    </div>
  )
}

export function SplitPoolPlanes({
  snap,
  memoryAnatomy,
  blockBadges,
  anchorPrefix,
  selectedPhysId,
  pairedPhysId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
}: {
  snap: KvManagerSnapshot
  memoryAnatomy: MemoryAnatomyView
  blockBadges?: Record<number, WalkthroughBlockBadge>
  anchorPrefix: string
  selectedPhysId: number | null
  pairedPhysId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number) => void
}) {
  const sv = memoryAnatomy.activeSpecView
  if (!sv || sv.parts.length < 2) return null
  const subCount = Math.max(1, memoryAnatomy.subBlocksPerLogicalPage)
  const totalBlocks = snap.physicalBlocks.length
  const planes: { part: (typeof sv.parts)[number]; blockBytes: number; planeBytes: number; baseText: string }[] = []
  let cumPlaneOffset = 0
  for (let pIdx = 0; pIdx < sv.parts.length; pIdx++) {
    const part = sv.parts[pIdx]
    const blockBytes = subCount * part.pageBytes
    const planeBytes = totalBlocks * blockBytes
    const baseText =
      pIdx === 0 ? `${part.id}_base` : `${part.id}_base = ${sv.parts[0].id}_base + ${formatByteSize(cumPlaneOffset)}`
    planes.push({ part, blockBytes, planeBytes, baseText })
    cumPlaneOffset += planeBytes
  }

  return (
    <div className={styles.splitPoolStack}>
      {planes.map(({ part, blockBytes, planeBytes, baseText }, pIdx) => (
        <div key={part.id} className={styles.splitPoolPlane}>
          <div className={styles.splitPoolHead}>
            <b style={{ color: part.color }}>{part.label} 连续平面</b>
            <span>
              {baseText}, {formatByteSize(planeBytes)} ({formatByteSize(blockBytes)}/块)
            </span>
          </div>
          <div className={styles.physGridSplit}>
            {snap.physicalBlocks.map(blk => {
              const hit =
                selectedPhysId === blk.blockId || (selectedGroupId !== null && selectedGroupId === blk.groupId)
              const paired = !hit && pairedPhysId === blk.blockId
              return (
                <SplitPlaneCell
                  key={`${part.id}-${blk.blockId}`}
                  blk={blk}
                  partLabel={part.label}
                  partColor={part.color}
                  planeIdx={pIdx}
                  blockBytes={blockBytes}
                  wtBadge={pIdx === 0 ? blockBadges?.[blk.blockId] : undefined}
                  anchorPrefix={anchorPrefix}
                  hit={hit}
                  paired={paired}
                  dim={hasSelection && !hit}
                  onPickPhys={onPickPhys}
                />
              )
            })}
          </div>
        </div>
      ))}
    </div>
  )
}

function UnifiedPoolCell({
  blk,
  isBlockOuter,
  gColor,
  groupLabel,
  wtBadge,
  anchorPrefix,
  hit,
  paired,
  dim,
  onPickPhys,
}: {
  blk: PhysBlk
  isBlockOuter: boolean
  gColor: string
  groupLabel: string
  wtBadge: WalkthroughBlockBadge | undefined
  anchorPrefix: string
  hit: boolean
  paired: boolean
  dim: boolean
  onPickPhys: (blockId: number) => void
}) {
  const tintColor = blk.groupId ? gColor : null
  const hasPacked = Boolean(blk.packedPages && blk.packedPages.length > 0)
  const refLabel =
    blk.state === 'free' || blk.state === 'cached_free'
      ? 'ref_cnt=0'
      : hasPacked
        ? `${blk.packedPages!.length}页, ref_cnt=${blk.refCount}`
        : `ref_cnt=${blk.refCount}`

  return (
    <div
      data-wt-anchor={`${anchorPrefix}slab-${blk.blockId}`}
      className={buildPhysCellClassName({ state: blk.state, wtBadge, hit, paired, dim })}
      style={getCellTintStyle(blk.state, blk.refCount, tintColor)}
      onClick={() => onPickPhys(blk.blockId)}
      title={blk.state === 'null' ? NULL_BLOCK_TITLE : undefined}
    >
      {wtBadge && <em className={`${styles.physWtRibbon} ${styles[`wtBg_${wtBadge.tone}`]}`}>{wtBadge.label}</em>}
      <b>
        {isBlockOuter ? 'Slab' : 'Block'} #{blk.blockId}
      </b>
      <span className={styles.physGroup} style={{ color: blk.groupId ? gColor : '#94a3b8' }}>
        {groupLabel}
      </span>
      {hasPacked && (
        <div className={styles.physPackedSlots}>
          {blk.packedPages!.slice(0, 2).map(p => (
            <span
              key={p.slotIndex}
              className={`${styles.physPackedPill}${p.shared ? ` ${styles.physPackedShared}` : ''}`}
              title={`Slot P${p.slotIndex} -> 逻辑块${p.logicalIndex}（ref_cnt=${p.refCount}）`}
            >
              P{p.slotIndex}:{p.logicalIndex}
            </span>
          ))}
          {blk.packedPages!.length > 2 && (
            <span className={styles.physPackedPill}>+{blk.packedPages!.length - 2}</span>
          )}
        </div>
      )}
      {blk.state !== 'null' && <span className={`${styles.physRef} ${getRefClassName(blk.state)}`}>{refLabel}</span>}
      {isBlockOuter && blk.groupId && (
        <span className={styles.slabLayerStripe} style={{ background: gColor }} aria-hidden="true" />
      )}
    </div>
  )
}

export function UnifiedHbmPoolGrid({
  snap,
  isBlockOuter,
  blockBadges,
  anchorPrefix,
  selectedPhysId,
  pairedPhysId,
  selectedGroupId,
  hasSelection,
  groupColorMap,
  groupShortLabelMap,
  onPickPhys,
}: {
  snap: KvManagerSnapshot
  isBlockOuter: boolean
  blockBadges?: Record<number, WalkthroughBlockBadge>
  anchorPrefix: string
  selectedPhysId: number | null
  pairedPhysId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  groupColorMap: Map<string, string>
  groupShortLabelMap: Map<string, string>
  onPickPhys: (blockId: number) => void
}) {
  return (
    <div className={styles.physGridHbm}>
      {snap.physicalBlocks.map(blk => {
        const gColor = blk.groupId ? (groupColorMap.get(blk.groupId) ?? '#64748b') : '#cbd5e1'
        const groupLabel = blk.groupId
          ? (groupShortLabelMap.get(blk.groupId) ?? blk.groupId)
          : blk.state === 'null'
            ? '全0'
            : '空闲'
        const hit = selectedPhysId === blk.blockId || (selectedGroupId !== null && selectedGroupId === blk.groupId)
        const paired = !hit && pairedPhysId === blk.blockId
        return (
          <UnifiedPoolCell
            key={blk.blockId}
            blk={blk}
            isBlockOuter={isBlockOuter}
            gColor={gColor}
            groupLabel={groupLabel}
            wtBadge={blockBadges?.[blk.blockId]}
            anchorPrefix={anchorPrefix}
            hit={hit}
            paired={paired}
            dim={hasSelection && !hit}
            onPickPhys={onPickPhys}
          />
        )
      })}
    </div>
  )
}
