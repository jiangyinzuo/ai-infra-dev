import type { KVCacheLayoutName } from '../core/kvCacheLayout.ts'
import type { ComponentPackingId, KvConstraintFixPatch, KvConstraintItem } from '../features/kvFormatSpecs.ts'
import {
  formatByteSize,
  getModeMainKvFormats,
  type KvManagerMode,
  type KvManagerSnapshot,
  type MainKvFormat,
} from '../features/kvManagerModel.ts'
import type { MemoryAnatomyView } from '../features/kvMemoryAnatomy.ts'
import type { WalkthroughFrame } from '../features/kvWalkthrough.ts'
import { FormulaTip } from './FormulaTip.tsx'
import { FreeQueueInline } from './FreeQueueInline.tsx'
import styles from './KvPoolColumn.module.css'

type PhysBlk = KvManagerSnapshot['physicalBlocks'][number]

interface Props {
  mode: KvManagerMode
  snap: KvManagerSnapshot
  mainKvFormat: MainKvFormat
  memoryAnatomy: MemoryAnatomyView
  walkthroughFrame: WalkthroughFrame
  selectedPhysId: number | null
  effectiveSelectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  isSplitPlanes: boolean
  groupColorMap: Map<string, string>
  groupShortLabelMap: Map<string, string>
  onSelectLayout: (layout: KVCacheLayoutName) => void
  onSelectMainKvFormat: (fmt: MainKvFormat) => void
  onSelectPacking: (packing: ComponentPackingId) => void
  onSelectSpec: (specId: string) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickPhys: (blockId: number | null) => void
  onPickHost: (blockId: number | null) => void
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

function HostPoolSection({
  snap,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickHost,
}: {
  snap: KvManagerSnapshot
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickHost: (blockId: number | null) => void
}) {
  const hostCol = snap.hostColumn
  if (!hostCol) return null
  return (
    <div className={styles.poolBoxHost}>
      <div className={styles.poolHeader}>
        <strong>Host DRAM 源池</strong>
        <FormulaTip tip={snap.hostFormula ? `${snap.hostFormula}\n${snap.hostFormulaTooltip ?? ''}`.trim() : null}>
          <span>host_bytes_per_block={formatByteSize(hostCol.payloadBytes)}</span>
        </FormulaTip>
      </div>
      <div className={styles.physGridHost}>
        {snap.hostBlocks.map(hb => {
          const hit = selectedHostId === hb.blockId || selectedGroupId === hostCol.id
          const dim = hasSelection && !hit
          const bg =
            hb.state === 'shared'
              ? { background: `color-mix(in srgb, ${hostCol.color} ${hb.refCount >= 3 ? '50%' : '38%'}, white)` }
              : hb.state === 'active'
                ? { background: `color-mix(in srgb, ${hostCol.color} 18%, white)` }
                : undefined
          return (
            <div
              key={`hb-${hb.blockId}`}
              className={`${styles.physCell} ${styles[`p_${hb.state}`]}${hit ? ` ${styles.cellSelected}` : ''}${
                dim ? ` ${styles.cellDim}` : ''
              }`}
              style={bg}
              onClick={() => hb.state !== 'null' && onPickHost(hb.blockId)}
            >
              <b>Host #{hb.blockId}</b>
              <span className={`${styles.hostRef} ${getRefClassName(hb.state)}`}>
                {hb.state === 'null' ? '全0' : hb.state === 'free' ? 'ref_cnt=0' : `ref_cnt=${hb.refCount}`}
              </span>
            </div>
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
  hit,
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
  hit: boolean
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
      data-wt-anchor={planeIdx === 0 ? `slab-${blk.blockId}` : `slab-p${planeIdx}-${blk.blockId}`}
      className={`${styles.physCell} ${styles[`p_${blk.state}`]}${
        wtBadge ? ` ${styles[`wtRing_${wtBadge.tone}`]}` : ''
      }${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
      style={getCellTintStyle(blk.state, blk.refCount, tintColor)}
      onClick={() => onPickPhys(blk.blockId)}
      title={blk.state === 'null' ? NULL_BLOCK_TITLE : `${partLabel} Block #${blk.blockId}（${formatByteSize(blockBytes)}）`}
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
  hit,
  dim,
  onPickPhys,
}: {
  blk: PhysBlk
  isBlockOuter: boolean
  gColor: string
  groupLabel: string
  wtBadge: WalkthroughFrame['blockBadges'][number] | undefined
  hit: boolean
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
      data-wt-anchor={`slab-${blk.blockId}`}
      className={`${styles.physCell} ${styles[`p_${blk.state}`]}${
        wtBadge ? ` ${styles[`wtRing_${wtBadge.tone}`]}` : ''
      }${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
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

function ContiguousComponentsStrip({
  sv,
  onSelectPacking,
}: {
  sv: NonNullable<MemoryAnatomyView['activeSpecView']>
  onSelectPacking: (packing: ComponentPackingId) => void
}) {
  return (
    <div className={styles.layoutStrip} role="radiogroup" aria-label="选择 contiguous_cache_components">
      <FormulaTip
        tip={
          'contiguous_cache_components（同层多组件拆分开关）\n' +
          'True：整层按组件拆为独立连续平面\n' +
          'False：组件合装在每个 Block / Slab 内部\n' +
          '各架构对应组件（components）：\n' +
          '- GQA：Key, Value（INT8 C8 与 C8_MXFP 为页内 PA_NZ packet，不拆跨块平面）\n' +
          '- MLA：NoPE, RoPE（C8 / TQ4 为逐 token 密排行，不拆平面）\n' +
          '- Indexer：Key, Scale'
        }
      >
        <span className={styles.layoutStripTag}>contiguous_cache_components</span>
      </FormulaTip>
      <div className={styles.layoutPills}>
        <FormulaTip
          tip={
            sv.contiguousTrueReason ??
            'contiguous_cache_components=True：\n' +
              '整层按组件拆分为独立连续平面（仅 L 外层且无 Padding 可用）：\n' +
              '- GQA（BF16 / FP8）：Key, Value\n' +
              '- MLA（BF16 / HIF8）：NoPE, RoPE\n' +
              '- Indexer：Key, Scale'
          }
        >
          <button
            type="button"
            role="radio"
            aria-checked={sv.contiguousComponents}
            disabled={!sv.canSetContiguousTrue}
            className={`${styles.layoutBtn}${sv.contiguousComponents ? ` ${styles.layoutBtnActive}` : ''}`}
            onClick={() => sv.canSetContiguousTrue && onSelectPacking('block_planar')}
          >
            True
          </button>
        </FormulaTip>
        <FormulaTip
          tip={
            sv.contiguousFalseReason ??
            'contiguous_cache_components=False：\n' +
              '组件合装在统一 Block / Slab 池内（块内支持 page_local 或 token_interleaved）：\n' +
              '- GQA：Key, Value（INT8 C8：K, K_descale, V；C8_MXFP：K, K_scale, V, V_scale）\n' +
              '- MLA：NoPE, RoPE（C8 / TQ4 含 Scale）\n' +
              '- Indexer：Key, Scale'
          }
        >
          <button
            type="button"
            role="radio"
            aria-checked={!sv.contiguousComponents}
            disabled={!sv.canSetContiguousFalse}
            className={`${styles.layoutBtn}${!sv.contiguousComponents ? ` ${styles.layoutBtnActive}` : ''}`}
            onClick={() => {
              if (!sv.canSetContiguousFalse) return
              const firstIntra = sv.intraBlockChoices.find(item => item.allowed)
              if (firstIntra) onSelectPacking(firstIntra.id)
            }}
          >
            False
          </button>
        </FormulaTip>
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

function SplitPoolPlanes({
  snap,
  memoryAnatomy,
  walkthroughFrame,
  selectedPhysId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
}: {
  snap: KvManagerSnapshot
  memoryAnatomy: MemoryAnatomyView
  walkthroughFrame: WalkthroughFrame
  selectedPhysId: number | null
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
                return (
                  <SplitPlaneCell
                    key={`${part.id}-${blk.blockId}`}
                    blk={blk}
                    partId={part.id}
                    partLabel={part.label}
                    partColor={part.color}
                    planeIdx={pIdx}
                    blockBytes={blockBytes}
                    wtBadge={pIdx === 0 ? walkthroughFrame.blockBadges[blk.blockId] : undefined}
                    hit={hit}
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

export function KvPoolColumn({
  mode,
  snap,
  mainKvFormat,
  memoryAnatomy,
  walkthroughFrame,
  selectedPhysId,
  effectiveSelectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  isSplitPlanes,
  groupColorMap,
  groupShortLabelMap,
  onSelectLayout,
  onSelectMainKvFormat,
  onSelectPacking,
  onSelectSpec,
  onApplyConstraintFix,
  onPickPhys,
  onPickHost,
}: Props) {
  const modeFormatOptions = getModeMainKvFormats(mode)
  const isBlockOuter = memoryAnatomy.activeLayout.isBlockOutermost

  return (
    <div className={styles.column}>
      <div className={styles.colTitle}>3. BlockPool &amp; Physical Block / Slab（物理池）</div>

      <HostPoolSection
        snap={snap}
        selectedHostId={selectedHostId}
        selectedGroupId={selectedGroupId}
        hasSelection={hasSelection}
        onPickHost={onPickHost}
      />

      <div className={styles.poolBoxHbm}>
        <div className={styles.poolHeader}>
          <strong>
            {isBlockOuter ? 'HBM 统一 BlockPool（B 外层，1 Slab 跨全层）' : 'HBM BlockPool（L 外层，每层独立连续块）'}
          </strong>
          <FormulaTip tip={`${snap.strideFormulaSymbolic}\n${snap.strideFormulaNumeric}`}>
            <span>
              {isBlockOuter
                ? `block_stride=${formatByteSize(memoryAnatomy.layoutBlockStrideBytes)}`
                : `layer_stride=${formatByteSize(memoryAnatomy.layoutLayerStrideBytes)}`}
            </span>
          </FormulaTip>
        </div>

        <div className={styles.layoutStrip} role="radiogroup" aria-label="选择 5D KVCacheLayout">
          <span className={styles.layoutStripTag}>5D Layout</span>
          <div className={styles.layoutPills}>
            {memoryAnatomy.layoutChoices.map(item => (
              <FormulaTip
                key={item.spec.name}
                tip={item.disabledReason ?? `${item.spec.name}（[${item.spec.physicalAxes.join(', ')}]）\n${item.spec.brief}`}
              >
                <button
                  type="button"
                  role="radio"
                  aria-checked={item.active}
                  disabled={!item.allowed}
                  className={`${styles.layoutBtn}${item.active ? ` ${styles.layoutBtnActive}` : ''}`}
                  onClick={() => item.allowed && onSelectLayout(item.spec.name)}
                >
                  {item.spec.name}
                </button>
              </FormulaTip>
            ))}
          </div>
        </div>

        {modeFormatOptions.length > 0 && (
          <div className={styles.layoutStrip} role="radiogroup" aria-label="选择主缓存量化格式">
            <span className={styles.layoutStripTag}>main_kv_format</span>
            <div className={styles.layoutPills}>
              {modeFormatOptions.map(opt => (
                <FormulaTip key={opt.id} tip={opt.tip}>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={mainKvFormat === opt.id}
                    className={`${styles.layoutBtn}${mainKvFormat === opt.id ? ` ${styles.layoutBtnActive}` : ''}`}
                    onClick={() => onSelectMainKvFormat(opt.id)}
                  >
                    {opt.label}
                  </button>
                </FormulaTip>
              ))}
            </div>
          </div>
        )}

        {memoryAnatomy.activeSpecView?.hasMultipleParts && (
          <ContiguousComponentsStrip sv={memoryAnatomy.activeSpecView} onSelectPacking={onSelectPacking} />
        )}

        <KvConstraintsStrip constraints={memoryAnatomy.constraints} onApplyFix={onApplyConstraintFix} />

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
                <span className={styles.layerDeckTabActive}>Layer 0</span>
                <span className={styles.layerDeckTab}>Layer 1</span>
                <span className={styles.layerDeckTab}>···</span>
                <span className={styles.layerDeckTab}>Layer {Math.max(1, memoryAnatomy.layoutLayerCount - 1)}</span>
              </>
            )}
          </div>
        )}

        {isSplitPlanes ? (
          <SplitPoolPlanes
            snap={snap}
            memoryAnatomy={memoryAnatomy}
            walkthroughFrame={walkthroughFrame}
            selectedPhysId={selectedPhysId}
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
              return (
                <UnifiedPoolCell
                  key={blk.blockId}
                  blk={blk}
                  isBlockOuter={isBlockOuter}
                  gColor={gColor}
                  groupLabel={groupLabel}
                  wtBadge={walkthroughFrame.blockBadges[blk.blockId]}
                  hit={hit}
                  dim={hasSelection && !hit}
                  onPickPhys={id => onPickPhys(id)}
                />
              )
            })}
          </div>
        )}

        <FreeQueueInline
          anatomy={memoryAnatomy}
          selectedPhysId={effectiveSelectedPhysId}
          walkthroughFrame={walkthroughFrame}
          onSelectPhys={id => onPickPhys(id)}
        />
      </div>
    </div>
  )
}
