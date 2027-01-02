import { useState } from 'react'
import type { KVCacheLayoutName } from '../core/kvCacheLayout.ts'
import type { ComponentPackingId, KvConstraintFixPatch, KvConstraintItem } from '../features/kvFormatSpecs.ts'
import {
  formatByteSize,
  getModeIndexerFormats,
  getModeMainKvFormats,
  type IndexerKvFormat,
  type KvManagerMode,
  type KvManagerSnapshot,
  type MainKvFormat,
} from '../features/kvManagerModel.ts'
import type { MemoryAnatomyView } from '../features/kvMemoryAnatomy.ts'
import type { KvParallelRankCursor, KvWorkerSliceView } from '../features/kvParallelism.ts'
import type {
  PdBridgeSummary,
  PdConfig,
  PdFixAction,
  PdInspectedSide,
  PdUiConstraints,
} from '../features/kvPdBridge.ts'
import type { WalkthroughBlockBadge, WalkthroughFrame } from '../features/kvWalkthrough.ts'
import { FormulaTip } from './FormulaTip.tsx'
import { FreeQueueInline } from './FreeQueueInline.tsx'
import { PdBridgeStrip } from './KvPdControls.tsx'
import styles from './KvPoolColumn.module.css'

type PhysBlk = KvManagerSnapshot['physicalBlocks'][number]

interface PoolPanelProps {
  mode: KvManagerMode
  snap: KvManagerSnapshot
  mainKvFormat: MainKvFormat
  indexerFormat?: IndexerKvFormat | null
  memoryAnatomy: MemoryAnatomyView
  walkthroughFrame?: WalkthroughFrame
  blockBadges?: Record<number, WalkthroughBlockBadge>
  hostBadges?: Record<number, WalkthroughBlockBadge>
  selectedPhysId: number | null
  effectiveSelectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  isSplitPlanes: boolean
  groupColorMap: Map<string, string>
  groupShortLabelMap: Map<string, string>
  nodeBadge?: { side: 'prefill' | 'decode'; title: string }
  anchorPrefix?: string
  hostAnchorPrefix?: string
  hostSubNote?: string | null
  pairedPhysId?: number | null
  pairedHostId?: number | null
  showFreeQueue?: boolean
  disabledLayouts?: Partial<Record<KVCacheLayoutName, string>>
  disabledMainFormats?: Partial<Record<MainKvFormat, string>>
  disabledIndexerFormats?: Partial<Record<IndexerKvFormat, string>>
  onSelectRankCursor?: (patch: Partial<KvParallelRankCursor>) => void
  onSelectLayout: (layout: KVCacheLayoutName) => void
  onSelectMainKvFormat: (fmt: MainKvFormat) => void
  onSelectIndexerFormat?: (fmt: IndexerKvFormat) => void
  onSelectPacking: (packing: ComponentPackingId) => void
  onSelectSpec: (specId: string) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickPhys: (blockId: number | null) => void
  onPickHost: (blockId: number | null) => void
}

interface KvPdPoolColumnProps {
  pdConfig: PdConfig
  pdConstraints: PdUiConstraints
  bridge: PdBridgeSummary
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  walkthroughFrame: WalkthroughFrame
  pBlockBadges?: Record<number, WalkthroughBlockBadge>
  dBlockBadges?: Record<number, WalkthroughBlockBadge>
  dHostBadges?: Record<number, WalkthroughBlockBadge>
  inspectedSide: PdInspectedSide
  selectedPhysId: number | null
  effectiveSelectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  dGroupColorMap: Map<string, string>
  dGroupShortLabelMap: Map<string, string>
  onSelectPLayout: (layout: KVCacheLayoutName) => void
  onSelectPMainFormat: (fmt: MainKvFormat) => void
  onSelectPIndexerFormat: (fmt: IndexerKvFormat) => void
  onSelectPPacking: (packing: ComponentPackingId) => void
  onSelectPSpec: (specId: string) => void
  onSelectDLayout: (layout: KVCacheLayoutName) => void
  onSelectDMainFormat: (fmt: MainKvFormat) => void
  onSelectDIndexerFormat: (fmt: IndexerKvFormat) => void
  onSelectDPacking: (packing: ComponentPackingId) => void
  onSelectDSpec: (specId: string) => void
  onSelectPRankCursor?: (patch: Partial<KvParallelRankCursor>) => void
  onSelectDRankCursor?: (patch: Partial<KvParallelRankCursor>) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickSideBlock: (side: PdInspectedSide, blockId: number) => void
  onPickDHost: (blockId: number | null) => void
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}

const MODE_LABELS: Record<KvManagerMode, string> = {
  paged: 'Qwen3-8B (GQA)',
  glm53: 'GLM-5.3',
  glm53_c8_hisparse: 'GLM-5.3 + HiSparse',
  glm53_flash: 'GLM-5.3-Flash',
  hisparse: 'GLM-5.3-Flash + HiSparse',
  kimi_k31: 'Kimi K3.1',
  kimi_k31_hisparse: 'Kimi K3.1 + HiSparse',
}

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

function getRefClassName(state: PhysBlk['state']): string {
  if (state === 'shared') return styles.refShared
  if (state === 'active') return styles.refOne
  return styles.refZero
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
      className={`${styles.physCell} ${styles[`p_${hb.state}`]}${
        wtBadge ? ` ${styles[`wtRing_${wtBadge.tone}`]}` : ''
      }${hit ? ` ${styles.cellSelected}` : ''}${paired ? ` ${styles.cellPaired}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
      style={bg}
      onClick={() => hb.state !== 'null' && onPickHost(hb.blockId)}
    >
      {wtBadge && <em className={`${styles.physWtRibbon} ${styles[`wtBg_${wtBadge.tone}`]}`}>{wtBadge.label}</em>}
      <b>Host #{hb.blockId}</b>
      <span className={`${styles.hostRef} ${getRefClassName(hb.state)}`}>{refText}</span>
    </div>
  )
}

function HostPoolSection({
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
      <div className={styles.poolHeader}>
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
  partId,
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
  partId: string
  partLabel: string
  partColor: string
  planeIdx: number
  blockBytes: number
  wtBadge: WalkthroughFrame['blockBadges'][number] | undefined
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
      key={`${partId}-${blk.blockId}`}
      data-wt-anchor={
        planeIdx === 0 ? `${anchorPrefix}slab-${blk.blockId}` : `${anchorPrefix}slab-p${planeIdx}-${blk.blockId}`
      }
      className={`${styles.physCell} ${styles[`p_${blk.state}`]}${
        wtBadge ? ` ${styles[`wtRing_${wtBadge.tone}`]}` : ''
      }${hit ? ` ${styles.cellSelected}` : ''}${paired ? ` ${styles.cellPaired}` : ''}${
        dim ? ` ${styles.cellDim}` : ''
      }`}
      style={getCellTintStyle(blk.state, blk.refCount, tintColor)}
      onClick={() => onPickPhys(blk.blockId)}
      title={
        blk.state === 'null'
          ? NULL_BLOCK_TITLE
          : `${partLabel} Block #${blk.blockId}（${formatByteSize(blockBytes)}）`
      }
    >
      {wtBadge && <em className={`${styles.physWtRibbon} ${styles[`wtBg_${wtBadge.tone}`]}`}>{wtBadge.label}</em>}
      <b>Block #{blk.blockId}</b>
      <span className={`${styles.physRef} ${getRefClassName(blk.state)}`}>{refLabel}</span>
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
  wtBadge: WalkthroughFrame['blockBadges'][number] | undefined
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
      className={`${styles.physCell} ${styles[`p_${blk.state}`]}${
        wtBadge ? ` ${styles[`wtRing_${wtBadge.tone}`]}` : ''
      }${hit ? ` ${styles.cellSelected}` : ''}${paired ? ` ${styles.cellPaired}` : ''}${
        dim ? ` ${styles.cellDim}` : ''
      }`}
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

function OptionPillButton({
  label,
  active,
  disabledReason,
  tip,
  onSelect,
  onReject,
}: {
  label: string
  active: boolean
  disabledReason: string | null
  tip: string
  onSelect: () => void
  onReject: (label: string, reason: string) => void
}) {
  const isDisabled = disabledReason !== null
  return (
    <FormulaTip tip={disabledReason ?? tip}>
      <button
        type="button"
        role="radio"
        aria-checked={active}
        aria-disabled={isDisabled}
        className={`${styles.layoutBtn}${active ? ` ${styles.layoutBtnActive}` : ''}${
          isDisabled ? ` ${styles.layoutBtnDisabled}` : ''
        }`}
        onClick={() => {
          if (disabledReason) {
            onReject(label, disabledReason)
            return
          }
          onSelect()
        }}
      >
        {label}
      </button>
    </FormulaTip>
  )
}

function ContiguousComponentsStrip({
  sv,
  onSelectPacking,
  onReject,
  onClearReject,
}: {
  sv: NonNullable<MemoryAnatomyView['activeSpecView']>
  onSelectPacking: (packing: ComponentPackingId) => void
  onReject: (label: string, reason: string) => void
  onClearReject: () => void
}) {
  const trueDisabled = sv.canSetContiguousTrue ? null : (sv.contiguousTrueReason ?? '当前配置不支持分平面')
  const falseDisabled = sv.canSetContiguousFalse ? null : (sv.contiguousFalseReason ?? '当前配置不支持页内合装')
  return (
    <div className={styles.layoutStrip} role="radiogroup" aria-label="选择 contiguous_cache_components">
      <FormulaTip
        tip={
          'contiguous_cache_components（同层多组件拆分开关）\n' +
          'True：整层按组件拆为独立连续平面\n' +
          'False：组件合装在每个 Block / Slab 内部\n' +
          '- GQA：Key, Value（INT8 C8 与 C8_MXFP 为页内 PA_NZ packet，不拆平面）\n' +
          '- MLA：NoPE, RoPE（C8 / TQ4 为逐 token 密排行，不拆平面）\n' +
          '- Indexer：Key, Scale'
        }
      >
        <span className={styles.layoutStripTag}>contiguous_cache_components</span>
      </FormulaTip>
      <div className={styles.layoutPills}>
        <OptionPillButton
          label="True"
          active={sv.contiguousComponents}
          disabledReason={trueDisabled}
          tip="contiguous_cache_components=True：整层按组件拆分为独立连续平面（仅 L 外层且无 Padding 可用）"
          onSelect={() => {
            onClearReject()
            onSelectPacking('block_planar')
          }}
          onReject={(_, reason) => onReject('contiguous_cache_components=True', reason)}
        />
        <OptionPillButton
          label="False"
          active={!sv.contiguousComponents}
          disabledReason={falseDisabled}
          tip="contiguous_cache_components=False：组件合装在统一 Block / Slab 池内"
          onSelect={() => {
            onClearReject()
            const firstIntra = sv.intraBlockChoices.find(item => item.allowed)
            if (firstIntra) onSelectPacking(firstIntra.id)
          }}
          onReject={(_, reason) => onReject('contiguous_cache_components=False', reason)}
        />
      </div>
    </div>
  )
}

function KvConstraintsStrip({
  constraints,
  onApplyFix,
}: {
  constraints: readonly KvConstraintItem[]
  onApplyFix: (patch: KvConstraintFixPatch) => void
}) {
  if (constraints.length === 0) return null
  return (
    <div className={styles.constraintStack} aria-label="vLLM-Ascend 源码约束校验">
      {constraints.map(item => (
        <div
          key={item.id}
          className={`${styles.constraintItem}${
            item.severity === 'warning' ? ` ${styles.constraintWarn}` : ` ${styles.constraintInfo}`
          }`}
        >
          <FormulaTip tip={`${item.sourceRef}\n${item.detail}`}>
            <span className={styles.constraintText}>
              {item.severity === 'warning' ? '⚠ ' : '约束: '}
              {item.label}
            </span>
          </FormulaTip>
          {item.fix && (
            <button
              type="button"
              className={styles.constraintFixBtn}
              onClick={() => onApplyFix(item.fix!.patch)}
            >
              {item.fix.buttonLabel}
            </button>
          )}
        </div>
      ))}
    </div>
  )
}

function CpuBlockPoolLedgerBox({
  snap,
  memoryAnatomy,
  effectiveSelectedPhysId,
  walkthroughFrame,
  activeBlockBadges,
  showFreeQueue,
  onPickPhys,
}: {
  snap: KvManagerSnapshot
  memoryAnatomy: MemoryAnatomyView
  effectiveSelectedPhysId: number | null
  walkthroughFrame?: WalkthroughFrame
  activeBlockBadges?: Record<number, WalkthroughBlockBadge>
  showFreeQueue: boolean
  onPickPhys: (id: number | null) => void
}) {
  const { worldSize } = snap.workerSlice
  const numBlocks = snap.physicalBlocks.length
  return (
    <div className={styles.poolBoxCpu} aria-label="EngineCore CPU 逻辑账本 BlockPool">
      <div className={styles.poolHeader}>
        <strong>EngineCore (CPU) 逻辑账本：BlockPool</strong>
        <FormulaTip
          tip={
            'vllm/v1/core/kv_cache_planning.py:1290-1317 & block_pool.py:216：\n' +
            'scheduler_kv_cache_config.kv_cache_tensors = []（CPU 调度器不存任何 KV 字节载荷）；\n' +
            'num_blocks = min_stage(stage_memory // stage_bytes_per_block)，仅维护 KVCacheBlock(block_id, ref_cnt, block_hash) 与双向链表 FreeKVCacheBlockQueue'
          }
        >
          <span>num_blocks={numBlocks}, 0 B 载荷</span>
        </FormulaTip>
      </div>
      <div className={styles.cpuLedgerNote}>
        {worldSize > 1
          ? `全组仅 1 份整数账本，向 ${worldSize} 张 NPU 锁步广播同号 block_id（跨卡零共享物理 HBM；Null Block #0 永久出队）`
          : '仅维护 block_id / ref_cnt / SHA-256 Hash 指针账本（Null Block #0 永久出队，不进 FreeQueue）'}
      </div>
      {showFreeQueue && walkthroughFrame && (
        <FreeQueueInline
          anatomy={memoryAnatomy}
          selectedPhysId={effectiveSelectedPhysId}
          walkthroughFrame={
            activeBlockBadges ? { ...walkthroughFrame, blockBadges: activeBlockBadges } : walkthroughFrame
          }
          onSelectPhys={id => onPickPhys(id)}
        />
      )}
    </div>
  )
}

function WorkerRankStrip({
  slice,
  onSelectCursor,
}: {
  slice: KvWorkerSliceView
  onSelectCursor?: (patch: Partial<KvParallelRankCursor>) => void
}) {
  const { parallel, cursor, worldSize, globalRank, dcpRank, axisCutSummary } = slice
  if (worldSize <= 1 && parallel.dcpSize <= 1) return null

  const renderRankPills = (label: string, count: number, activeRank: number, onPick: (r: number) => void) => {
    if (count <= 1) return null
    return (
      <div className={styles.rankAxis}>
        <span className={styles.rankAxisLabel}>{label}</span>
        <div className={styles.layoutPills} role="radiogroup" aria-label={`选择 ${label}`}>
          {Array.from({ length: count }, (_, r) => (
            <button
              key={r}
              type="button"
              role="radio"
              aria-checked={activeRank === r}
              className={`${styles.layoutBtn}${activeRank === r ? ` ${styles.layoutBtnActive}` : ''}`}
              onClick={() => onPick(r)}
            >
              {r}
            </button>
          ))}
        </div>
      </div>
    )
  }

  return (
    <div className={styles.workerStrip} aria-label="切换观察的单张 NPU Worker 独立物理池">
      <div className={styles.workerStripTop}>
        <FormulaTip
          tip={
            `global_rank = pp_rank × (pcp_size × tp_size) + pcp_rank × tp_size + tp_rank = ${globalRank}（parallel_state.py:2316）；\n` +
            `每张 NPU 各自 torch.empty 独立分配本地 HBM kv_caches[0..num_blocks-1]，用同一套 block_id 寻址本卡切片`
          }
        >
          <span className={styles.workerBadge}>
            当前检视：Worker #{globalRank} / {worldSize} 本地独立 HBM
          </span>
        </FormulaTip>
        <div className={styles.workerRankSelectors}>
          {renderRankPills('pp_rank', parallel.ppSize, cursor.ppRank, ppRank => onSelectCursor?.({ ppRank }))}
          {renderRankPills('pcp_rank', parallel.pcpSize, cursor.pcpRank, pcpRank => onSelectCursor?.({ pcpRank }))}
          {renderRankPills('tp_rank', parallel.tpSize, cursor.tpRank, tpRank => onSelectCursor?.({ tpRank }))}
          {parallel.dcpSize > 1 && (
            <span className={styles.dcpRankTag} title="由 (pcp_rank, tp_rank) 推导的当前 Worker dcp_rank">
              dcp_rank={dcpRank}
            </span>
          )}
        </div>
      </div>
      <div className={styles.workerCutLine}>{axisCutSummary}</div>
    </div>
  )
}

function PoolControlStrips({
  mode,
  snap,
  mainKvFormat,
  indexerFormat,
  memoryAnatomy,
  disabledLayouts,
  disabledMainFormats,
  disabledIndexerFormats,
  onSelectLayout,
  onSelectMainKvFormat,
  onSelectIndexerFormat,
  onSelectPacking,
  onApplyConstraintFix,
  onReject,
  onClearReject,
}: {
  mode: KvManagerMode
  snap: KvManagerSnapshot
  mainKvFormat: MainKvFormat
  indexerFormat?: IndexerKvFormat | null
  memoryAnatomy: MemoryAnatomyView
  disabledLayouts?: Partial<Record<KVCacheLayoutName, string>>
  disabledMainFormats?: Partial<Record<MainKvFormat, string>>
  disabledIndexerFormats?: Partial<Record<IndexerKvFormat, string>>
  onSelectLayout: (layout: KVCacheLayoutName) => void
  onSelectMainKvFormat: (fmt: MainKvFormat) => void
  onSelectIndexerFormat?: (fmt: IndexerKvFormat) => void
  onSelectPacking: (packing: ComponentPackingId) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onReject: (label: string, reason: string) => void
  onClearReject: () => void
}) {
  const modeFormatOptions = getModeMainKvFormats(mode)
  const modeIndexerFormatOptions = getModeIndexerFormats(mode)
  const activeIndexerFormat = indexerFormat ?? snap.indexerFormat

  return (
    <>
      <div className={styles.layoutStrip} role="radiogroup" aria-label="选择 5D KVCacheLayout">
        <span className={styles.layoutStripTag}>5D Layout</span>
        <div className={styles.layoutPills}>
          {memoryAnatomy.layoutChoices.map(item => {
            const disabledReason = item.disabledReason ?? disabledLayouts?.[item.spec.name] ?? null
            return (
              <OptionPillButton
                key={item.spec.name}
                label={item.spec.name}
                active={item.active}
                disabledReason={disabledReason}
                tip={`${item.spec.name}（[${item.spec.physicalAxes.join(', ')}]）\n${item.spec.brief}`}
                onSelect={() => {
                  onClearReject()
                  onSelectLayout(item.spec.name)
                }}
                onReject={onReject}
              />
            )
          })}
        </div>
      </div>

      {modeFormatOptions.length > 0 && (
        <div className={styles.layoutStrip} role="radiogroup" aria-label="选择主缓存量化格式">
          <span className={styles.layoutStripTag}>main_kv_format</span>
          <div className={styles.layoutPills}>
            {modeFormatOptions.map(opt => (
              <OptionPillButton
                key={opt.id}
                label={opt.label}
                active={mainKvFormat === opt.id}
                disabledReason={disabledMainFormats?.[opt.id] ?? null}
                tip={opt.tip}
                onSelect={() => {
                  onClearReject()
                  onSelectMainKvFormat(opt.id)
                }}
                onReject={onReject}
              />
            ))}
          </div>
        </div>
      )}

      {modeIndexerFormatOptions.length > 0 && onSelectIndexerFormat && (
        <div className={styles.layoutStrip} role="radiogroup" aria-label="选择 Indexer 量化格式">
          <span className={styles.layoutStripTag}>indexer_format</span>
          <div className={styles.layoutPills}>
            {modeIndexerFormatOptions.map(opt => (
              <OptionPillButton
                key={opt.id}
                label={opt.label}
                active={activeIndexerFormat === opt.id}
                disabledReason={disabledIndexerFormats?.[opt.id] ?? null}
                tip={opt.tip}
                onSelect={() => {
                  onClearReject()
                  onSelectIndexerFormat(opt.id)
                }}
                onReject={onReject}
              />
            ))}
          </div>
        </div>
      )}

      {memoryAnatomy.activeSpecView?.hasMultipleParts && (
        <ContiguousComponentsStrip
          sv={memoryAnatomy.activeSpecView}
          onSelectPacking={onSelectPacking}
          onReject={onReject}
          onClearReject={onClearReject}
        />
      )}

      <KvConstraintsStrip constraints={memoryAnatomy.constraints} onApplyFix={onApplyConstraintFix} />
    </>
  )
}

function SplitPoolPlanes({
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
                  partId={part.id}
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

function resolveDefaultHostSubNote(snap: KvManagerSnapshot): string | null {
  if (!snap.hostColumn) return null
  if (snap.workerSlice.parallel.pcpSize > 1) {
    return `固定 LBNHC, hisparse_shared_host_pool=False（PCP=${snap.workerSlice.parallel.pcpSize}>1 时每张 Worker 私有独立 Host 池，PCPHiSparseConnector AllGather 同步，hisparse/pcp.py:72）`
  }
  if (snap.workerSlice.parallel.tpSize > 1) {
    return '固定 LBNHC, 默认每卡私有 pinned Host 池（仅显式配置 MemFabric 时跨 TP 物理共享 1 份 Host SHM，host_pool.py:403）'
  }
  return '固定 LBNHC, 单卡私有 pinned Host DRAM 源池（与设备 HBM 拥有相互独立的 Block ID 空间）'
}

function resolveHbmPoolTitle(snap: KvManagerSnapshot, isBlockOuter: boolean): string {
  const outerTag = isBlockOuter ? 'B 外层，1 Slab 跨本卡全层' : 'L 外层，每层独立连续块'
  if (snap.workerSlice.worldSize > 1 || snap.workerSlice.parallel.dcpSize > 1) {
    return `Worker #${snap.workerSlice.globalRank} 本地独立 HBM：kv_caches（${outerTag}）`
  }
  return isBlockOuter
    ? 'NPU 本地 HBM：kv_caches（B 外层，1 Slab 跨全层）'
    : 'NPU 本地 HBM：kv_caches（L 外层，每层独立连续块）'
}

function PoolInstancePanel({
  mode,
  snap,
  mainKvFormat,
  indexerFormat,
  memoryAnatomy,
  walkthroughFrame,
  blockBadges,
  hostBadges,
  selectedPhysId,
  effectiveSelectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  isSplitPlanes,
  groupColorMap,
  groupShortLabelMap,
  nodeBadge,
  anchorPrefix = '',
  hostAnchorPrefix = '',
  hostSubNote = null,
  pairedPhysId = null,
  pairedHostId = null,
  showFreeQueue = true,
  disabledLayouts,
  disabledMainFormats,
  disabledIndexerFormats,
  onSelectRankCursor,
  onSelectLayout,
  onSelectMainKvFormat,
  onSelectIndexerFormat,
  onSelectPacking,
  onSelectSpec,
  onApplyConstraintFix,
  onPickPhys,
  onPickHost,
}: PoolPanelProps) {
  const isBlockOuter = memoryAnatomy.activeLayout.isBlockOutermost
  const activeBlockBadges = blockBadges ?? walkthroughFrame?.blockBadges
  const scopeKey = `${mode}-${mainKvFormat}-${indexerFormat ?? ''}-${memoryAnatomy.activeLayout.name}-${
    memoryAnatomy.activeSpecView?.activePacking ?? ''
  }`
  const [rejected, setRejected] = useState<{ scopeKey: string; label: string; reason: string } | null>(null)
  const visibleRejected = rejected && rejected.scopeKey === scopeKey ? rejected : null

  const effectiveHostSubNote = hostSubNote ?? resolveDefaultHostSubNote(snap)
  const hbmTitle = resolveHbmPoolTitle(snap, isBlockOuter)

  const body = (
    <>
      {nodeBadge && (
        <div className={styles.nodeBanner}>
          <span className={nodeBadge.side === 'prefill' ? styles.nodeTagP : styles.nodeTagD}>
            {nodeBadge.side === 'prefill' ? 'Prefill 节点' : 'Decode 节点'}
          </span>
          <span className={styles.nodeTitle}>{nodeBadge.title}</span>
        </div>
      )}

      <CpuBlockPoolLedgerBox
        snap={snap}
        memoryAnatomy={memoryAnatomy}
        effectiveSelectedPhysId={effectiveSelectedPhysId}
        walkthroughFrame={walkthroughFrame}
        activeBlockBadges={activeBlockBadges}
        showFreeQueue={showFreeQueue}
        onPickPhys={onPickPhys}
      />

      <HostPoolSection
        snap={snap}
        selectedHostId={selectedHostId}
        selectedGroupId={selectedGroupId}
        pairedHostId={pairedHostId}
        hasSelection={hasSelection}
        hostAnchorPrefix={hostAnchorPrefix}
        hostSubNote={effectiveHostSubNote}
        hostBadges={hostBadges}
        onPickHost={onPickHost}
      />

      <div className={styles.poolBoxHbm}>
        <div className={styles.poolHeader}>
          <strong>{hbmTitle}</strong>
          <FormulaTip tip={`${snap.strideFormulaSymbolic}\n${snap.strideFormulaNumeric}`}>
            <span>
              {isBlockOuter
                ? `block_stride=${formatByteSize(memoryAnatomy.layoutBlockStrideBytes)}`
                : `layer_stride=${formatByteSize(memoryAnatomy.layoutLayerStrideBytes)}`}
            </span>
          </FormulaTip>
        </div>

        <WorkerRankStrip slice={snap.workerSlice} onSelectCursor={onSelectRankCursor} />

        <PoolControlStrips
          mode={mode}
          snap={snap}
          mainKvFormat={mainKvFormat}
          indexerFormat={indexerFormat}
          memoryAnatomy={memoryAnatomy}
          disabledLayouts={disabledLayouts}
          disabledMainFormats={disabledMainFormats}
          disabledIndexerFormats={disabledIndexerFormats}
          onSelectLayout={onSelectLayout}
          onSelectMainKvFormat={onSelectMainKvFormat}
          onSelectIndexerFormat={onSelectIndexerFormat}
          onSelectPacking={onSelectPacking}
          onApplyConstraintFix={onApplyConstraintFix}
          onReject={(label, reason) => setRejected({ scopeKey, label, reason })}
          onClearReject={() => setRejected(null)}
        />

        {visibleRejected && (
          <div className={styles.rejectBanner} role="alert">
            <span className={styles.rejectText}>
              已禁用 <code>{visibleRejected.label}</code>：{visibleRejected.reason}
            </span>
            <button
              type="button"
              className={styles.rejectClose}
              onClick={() => setRejected(null)}
              aria-label="关闭禁用提示"
            >
              ×
            </button>
          </div>
        )}

        {memoryAnatomy.activeLayout.isLayerCompact && (
          <div className={styles.layerDeck} aria-label="Layer-outermost 独立连续层区域">
            {memoryAnatomy.specViews.length > 1 ? (
              memoryAnatomy.specViews.map(sv => {
                const active = sv.id === memoryAnatomy.activeSpecId
                return (
                  <FormulaTip
                    key={sv.id}
                    tip={`${sv.label}：独立连续区（${sv.layers} 层, C=${sv.contentBytes} B）\noffset = ${formatByteSize(sv.offsetBytes)}, layer_stride = ${formatByteSize(sv.layerStrideBytes)}`}
                  >
                    <button
                      type="button"
                      className={active ? styles.layerDeckBtnActive : styles.layerDeckBtn}
                      style={active ? { borderColor: sv.color, color: sv.color } : undefined}
                      onClick={() => onSelectSpec(sv.id)}
                    >
                      {sv.label} ({sv.layers}层)
                    </button>
                  </FormulaTip>
                )
              })
            ) : (
              <>
                <span className={styles.layerDeckTabActive}>Layer {memoryAnatomy.stageLayerStart}</span>
                {memoryAnatomy.layoutLayerCount > 1 && (
                  <span className={styles.layerDeckTab}>Layer {memoryAnatomy.stageLayerStart + 1}</span>
                )}
                {memoryAnatomy.layoutLayerCount > 2 && <span className={styles.layerDeckTab}>···</span>}
                {memoryAnatomy.layoutLayerCount > 2 && (
                  <span className={styles.layerDeckTab}>
                    Layer {memoryAnatomy.stageLayerStart + memoryAnatomy.layoutLayerCount - 1}
                  </span>
                )}
              </>
            )}
          </div>
        )}

        {isSplitPlanes ? (
          <SplitPoolPlanes
            snap={snap}
            memoryAnatomy={memoryAnatomy}
            blockBadges={activeBlockBadges}
            anchorPrefix={anchorPrefix}
            selectedPhysId={selectedPhysId}
            pairedPhysId={pairedPhysId}
            selectedGroupId={selectedGroupId}
            hasSelection={hasSelection}
            onPickPhys={id => onPickPhys(id)}
          />
        ) : (
          <div className={styles.physGridHbm}>
            {snap.physicalBlocks.map(blk => {
              const gColor = blk.groupId ? (groupColorMap.get(blk.groupId) ?? '#64748b') : '#cbd5e1'
              const groupLabel = blk.groupId
                ? (groupShortLabelMap.get(blk.groupId) ?? blk.groupId)
                : blk.state === 'null'
                  ? '全0'
                  : '空闲'
              const hit =
                selectedPhysId === blk.blockId || (selectedGroupId !== null && selectedGroupId === blk.groupId)
              const paired = !hit && pairedPhysId === blk.blockId
              return (
                <UnifiedPoolCell
                  key={blk.blockId}
                  blk={blk}
                  isBlockOuter={isBlockOuter}
                  gColor={gColor}
                  groupLabel={groupLabel}
                  wtBadge={activeBlockBadges?.[blk.blockId]}
                  anchorPrefix={anchorPrefix}
                  hit={hit}
                  paired={paired}
                  dim={hasSelection && !hit}
                  onPickPhys={id => onPickPhys(id)}
                />
              )
            })}
          </div>
        )}
      </div>
    </>
  )

  return nodeBadge ? <div className={styles.nodePanel}>{body}</div> : body
}

export function KvPoolColumn(props: PoolPanelProps) {
  return (
    <div className={styles.column}>
      <div className={styles.colTitle}>3. BlockPool &amp; Physical Block / Slab（物理池）</div>
      <PoolInstancePanel {...props} />
    </div>
  )
}

export function KvPdPoolColumn({
  pdConfig,
  pdConstraints,
  bridge,
  pSnap,
  pAnatomy,
  dSnap,
  dAnatomy,
  walkthroughFrame,
  pBlockBadges,
  dBlockBadges,
  dHostBadges,
  inspectedSide,
  selectedPhysId,
  effectiveSelectedPhysId,
  selectedHostId,
  selectedGroupId,
  dGroupColorMap,
  dGroupShortLabelMap,
  onSelectPLayout,
  onSelectPMainFormat,
  onSelectPIndexerFormat,
  onSelectPPacking,
  onSelectPSpec,
  onSelectDLayout,
  onSelectDMainFormat,
  onSelectDIndexerFormat,
  onSelectDPacking,
  onSelectDSpec,
  onSelectPRankCursor,
  onSelectDRankCursor,
  onApplyConstraintFix,
  onPickSideBlock,
  onPickDHost,
  onSelectTransferMode,
  onApplyGuardFix,
}: KvPdPoolColumnProps) {
  const { pMode, dMode } = bridge.sideModes
  const pGroupColorMap = new Map(pSnap.deviceColumns.map(col => [col.id, col.color]))
  const pGroupShortLabelMap = new Map(pSnap.deviceColumns.map(col => [col.id, col.shortLabel]))

  const fmtPar = (p: PdConfig['pParallel']) => {
    const parts = [`TP=${p.tpSize}`]
    if (p.pcpSize > 1) parts.push(`PCP=${p.pcpSize}`)
    if (p.dcpSize > 1) parts.push(`DCP=${p.dcpSize}`)
    if (p.ppSize > 1) parts.push(`PP=${p.ppSize}`)
    return parts.join(', ')
  }
  const pNodeTitle = `${MODE_LABELS[pMode]} (${fmtPar(pdConfig.pParallel)})`
  const dNodeTitle = `${MODE_LABELS[dMode]} (${fmtPar(pdConfig.dParallel)})${dSnap.hostColumn ? '，Host + HBM' : ''}`

  const dHostSubNote = dSnap.hostColumn
    ? pdConfig.dParallel.tpSize > 1
      ? `固定 LBNHC, hisparse_shared_host_pool=True（同机 ${pdConfig.dParallel.tpSize} 个 TP rank 物理共享 1 份 MemFabric Host SHM，仅 tp_rank=0 写入，host_pool.py:421）`
      : '固定 LBNHC, 单卡 MemFabric Host DRAM 源池（独立 Host Block ID 空间）'
    : null

  const pSelectedPhysId = inspectedSide === 'prefill' ? selectedPhysId : null
  const dSelectedPhysId = inspectedSide === 'decode' ? selectedPhysId : null
  const pHasSelection = pSelectedPhysId !== null
  const dHasSelection = dSelectedPhysId !== null || selectedHostId !== null || selectedGroupId !== null

  return (
    <div className={styles.column}>
      <div className={styles.colTitle}>3. BlockPool &amp; Physical Block / Slab（物理池：Prefill → Mooncake P2P → Decode）</div>

      <div className={styles.pdPoolGrid}>
        <PoolInstancePanel
          mode={pMode}
          snap={pSnap}
          mainKvFormat={pSnap.mainKvFormat}
          indexerFormat={pSnap.indexerFormat}
          memoryAnatomy={pAnatomy}
          blockBadges={pBlockBadges}
          selectedPhysId={pSelectedPhysId}
          effectiveSelectedPhysId={pSelectedPhysId}
          selectedHostId={null}
          selectedGroupId={null}
          hasSelection={pHasSelection}
          isSplitPlanes={pAnatomy.isSplitComponentPlanes}
          groupColorMap={pGroupColorMap}
          groupShortLabelMap={pGroupShortLabelMap}
          nodeBadge={{ side: 'prefill', title: pNodeTitle }}
          anchorPrefix="p-"
          pairedPhysId={inspectedSide === 'decode' ? bridge.pairedPBlockId : null}
          showFreeQueue={false}
          disabledLayouts={pdConstraints.pLayoutDisabled}
          disabledMainFormats={pdConstraints.pMainDisabled}
          disabledIndexerFormats={pdConstraints.pIndexerDisabled}
          onSelectRankCursor={onSelectPRankCursor}
          onSelectLayout={onSelectPLayout}
          onSelectMainKvFormat={onSelectPMainFormat}
          onSelectIndexerFormat={onSelectPIndexerFormat}
          onSelectPacking={onSelectPPacking}
          onSelectSpec={onSelectPSpec}
          onApplyConstraintFix={onApplyConstraintFix}
          onPickPhys={id => id !== null && onPickSideBlock('prefill', id)}
          onPickHost={() => undefined}
        />

        <PdBridgeStrip
          transferMode={pdConfig.transferMode}
          pushDisabledReason={pdConstraints.pushDisabledReason}
          bridge={bridge}
          onSelectTransferMode={onSelectTransferMode}
          onApplyGuardFix={onApplyGuardFix}
        />

        <PoolInstancePanel
          mode={dMode}
          snap={dSnap}
          mainKvFormat={dSnap.mainKvFormat}
          indexerFormat={dSnap.indexerFormat}
          memoryAnatomy={dAnatomy}
          walkthroughFrame={walkthroughFrame}
          blockBadges={dBlockBadges}
          hostBadges={dHostBadges}
          selectedPhysId={dSelectedPhysId}
          effectiveSelectedPhysId={inspectedSide === 'decode' ? effectiveSelectedPhysId : null}
          selectedHostId={selectedHostId}
          selectedGroupId={selectedGroupId}
          hasSelection={dHasSelection}
          isSplitPlanes={dAnatomy.isSplitComponentPlanes}
          groupColorMap={dGroupColorMap}
          groupShortLabelMap={dGroupShortLabelMap}
          nodeBadge={{ side: 'decode', title: dNodeTitle }}
          anchorPrefix=""
          hostAnchorPrefix="d-host-"
          hostSubNote={dHostSubNote}
          pairedPhysId={inspectedSide === 'prefill' ? bridge.pairedDBlockId : null}
          pairedHostId={inspectedSide === 'prefill' ? bridge.pairedDHostId : null}
          showFreeQueue={true}
          disabledLayouts={pdConstraints.dLayoutDisabled}
          disabledMainFormats={pdConstraints.dMainDisabled}
          disabledIndexerFormats={pdConstraints.dIndexerDisabled}
          onSelectRankCursor={onSelectDRankCursor}
          onSelectLayout={onSelectDLayout}
          onSelectMainKvFormat={onSelectDMainFormat}
          onSelectIndexerFormat={onSelectDIndexerFormat}
          onSelectPacking={onSelectDPacking}
          onSelectSpec={onSelectDSpec}
          onApplyConstraintFix={onApplyConstraintFix}
          onPickPhys={id => id !== null && onPickSideBlock('decode', id)}
          onPickHost={onPickDHost}
        />
      </div>
    </div>
  )
}
