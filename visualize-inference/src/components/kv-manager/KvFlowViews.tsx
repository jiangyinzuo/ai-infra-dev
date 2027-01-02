import type { KVCacheLayoutName } from '../../core/kvCacheLayout.ts'
import type { Config } from '../../core/layout.ts'
import type { KvConstraintFixPatch } from '../../features/kv-manager/kvConstraints.ts'
import type { ComponentPackingId } from '../../features/kv-manager/kvFormatSpecs.ts'
import type { KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import type { buildMemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import {
  INDEXER_FORMAT_SPECS,
  getBaseModelSpec,
  getModeMainKvFormats,
  type BaseKvModel,
  type HisparseProfile,
  type IndexerKvFormat,
  type KvManagerMode,
  type MainKvFormat,
} from '../../features/kv-manager/kvModelRegistry.ts'
import type { KvParallelConfig, KvParallelRankCursor } from '../../features/kv-manager/kvParallelism.ts'
import type {
  PdBridgeSummary,
  PdConfig,
  PdFixAction,
  PdInspectedSide,
  PdUiConstraints,
} from '../../features/kv-manager/kvPdBridge.ts'
import type { PdWalkthroughFrame } from '../../features/kv-manager/kvPdWalkthrough.ts'
import type { WalkthroughFrame } from '../../features/kv-manager/kvWalkthrough.ts'
import type { buildOpticalZoomPlan } from '../../features/kv-manager/kvZoomContract.ts'
import kvShared from '../../styles/kvShared.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import { ComponentZoomBox } from './ComponentZoomBox.tsx'
import type { DockWalkthroughView } from './KvFloatingDock.tsx'
import styles from './KvManagerPage.module.css'
import { KvPdClusterView, type PdSidePoolHandlers } from './KvPdClusterView.tsx'
import { KvPoolColumn } from './KvPoolColumn.tsx'
import { BlockTableColumn, LogicalBlockColumn } from './KvRequestColumns.tsx'
import { PartDetailZoomBox } from './PartDetailZoomBox.tsx'
import { SlabZoomBox } from './SlabZoomBox.tsx'

function formatParallelBrief(p: KvParallelConfig): string {
  const items: string[] = []
  if (p.tpSize > 1) items.push(`TP=${p.tpSize}`)
  if (p.pcpSize > 1) items.push(`PCP=${p.pcpSize}`)
  if (p.dcpSize > 1) items.push(`DCP=${p.dcpSize}`)
  if (p.ppSize > 1) items.push(`PP=${p.ppSize}`)
  return items.join(', ')
}

export function buildGlobalSummary(args: {
  baseModel: BaseKvModel
  hisparseEnabled: boolean
  mode: KvManagerMode
  config: Config
  hisparseProfile: HisparseProfile
  mainKvFormat: MainKvFormat
  indexerFormat: IndexerKvFormat | null
  pdEnabled: boolean
  colocParallel: KvParallelConfig
  pParallel: KvParallelConfig
  dParallel: KvParallelConfig
}): string {
  const {
    baseModel,
    hisparseEnabled,
    mode,
    config,
    hisparseProfile,
    mainKvFormat,
    indexerFormat,
    pdEnabled,
    colocParallel,
    pParallel,
    dParallel,
  } = args
  const baseLabel = getBaseModelSpec(baseModel).label
  const modeLabel = hisparseEnabled ? `${baseLabel} + HiSparse` : baseLabel
  const formatOpt = getModeMainKvFormats(mode).find(opt => opt.id === mainKvFormat)
  let precisionLabel = formatOpt?.label ?? config.realKvDtype.toUpperCase()
  if (mode === 'hisparse' || mode === 'kimi_k31_hisparse') {
    precisionLabel = hisparseProfile === 'fp8_950dt' ? (mode === 'kimi_k31_hisparse' ? 'A5 FP8' : '950DT FP8') : 'A3 INT8'
  }
  const idxSuffix = indexerFormat ? `, Indexer ${INDEXER_FORMAT_SPECS[indexerFormat].label}` : ''
  const parSuffix = pdEnabled
    ? `, PD 分离 (P: ${formatParallelBrief(pParallel) || 'TP=1'} → D: ${formatParallelBrief(dParallel) || 'TP=1'})`
    : formatParallelBrief(colocParallel)
      ? `, ${formatParallelBrief(colocParallel)}`
      : ''
  return `${modeLabel}, ${config.realContextLen} tokens, block_size=${config.realBlockSize} tokens, ${precisionLabel}${idxSuffix}${parSuffix}`
}

export function dispatchPdFix(
  action: PdFixAction,
  handlers: {
    patchPd: (patch: Partial<PdConfig>) => void
    setPLayout: (layout: KVCacheLayoutName | null) => void
    setDLayout: (layout: KVCacheLayoutName | null) => void
    syncMainFormat: () => void
    syncIndexerFormat: () => void
  },
): void {
  switch (action.kind) {
    case 'pd':
      handlers.patchPd(action.patch)
      return
    case 'p_layout':
      handlers.setPLayout(action.layout)
      return
    case 'd_layout':
      handlers.setDLayout(action.layout)
      return
    case 'both_hnd':
      handlers.setPLayout('LBHNC')
      handlers.setDLayout('BLHNC')
      return
    case 'sync_main_format':
      handlers.syncMainFormat()
      return
    case 'sync_indexer_format':
      handlers.syncIndexerFormat()
      return
  }
}

export function buildZoomRevision(args: {
  mode: KvManagerMode
  pdEnabled: boolean
  inspectedSide: PdInspectedSide
  snap: KvManagerSnapshot
  anatomy: ReturnType<typeof buildMemoryAnatomyView>
  activePartId: string | null
  isSplitPlanes: boolean
}): string {
  const { mode, pdEnabled, inspectedSide, snap, anatomy, activePartId, isSplitPlanes } = args
  const sv = anatomy.activeSpecView
  const ws = snap.workerSlice
  const parKey = `${ws.parallel.tpSize}-${ws.parallel.pcpSize}-${ws.parallel.dcpSize}-${ws.parallel.ppSize}-${ws.cursor.ppRank}-${ws.cursor.pcpRank}-${ws.cursor.tpRank}`
  return `${mode}-${pdEnabled ? inspectedSide : 'coloc'}-${parKey}-${snap.mainKvFormat}-${snap.indexerFormat ?? ''}-${
    anatomy.activeLayout.name
  }-${anatomy.activeSpecId ?? ''}-${sv?.activePacking ?? ''}-${anatomy.effectiveKernelBlockSize}-${
    activePartId ?? ''
  }-${isSplitPlanes ? 's' : 'u'}`
}

export function resolveActivePart(args: {
  sv: ReturnType<typeof buildMemoryAnatomyView>['activeSpecView']
  selectedPhysId: number | null
  isInspectedAllocated: boolean
  isSplitPlanes: boolean
  componentZoomOpen: boolean
  showComponentZoom: boolean
  selectedPartId: string | null
}) {
  const { sv, selectedPhysId, isInspectedAllocated, isSplitPlanes, componentZoomOpen, showComponentZoom, selectedPartId } =
    args
  if (!sv || selectedPhysId === null || !isInspectedAllocated) return null
  if (isSplitPlanes) {
    return componentZoomOpen ? (sv.parts.find(p => p.id === selectedPartId) ?? sv.parts[0] ?? null) : null
  }
  return showComponentZoom && selectedPartId !== null ? (sv.parts.find(p => p.id === selectedPartId) ?? null) : null
}

export function resolveOverlayState(args: {
  pdEnabled: boolean
  walkthroughStep: number
  pdWalkthroughFrame: PdWalkthroughFrame
  pdBridge: PdBridgeSummary
  colocWalkthroughFrame: WalkthroughFrame
}) {
  const { pdEnabled, walkthroughStep, pdWalkthroughFrame, pdBridge, colocWalkthroughFrame } = args
  if (!pdEnabled) {
    return {
      isReleasedStep: walkthroughStep === 10 || walkthroughStep === 11,
      overlayArrows: colocWalkthroughFrame.connectorArrows,
    }
  }
  return {
    isReleasedStep: pdWalkthroughFrame.step === pdWalkthroughFrame.totalSteps - 1,
    overlayArrows: pdWalkthroughFrame.step > 0 ? pdWalkthroughFrame.connectorArrows : pdBridge.arrows,
  }
}

export function KvFlowCardHeader({ globalSummary }: { globalSummary: string }) {
  return (
    <div className={kvShared.cardHead}>
      <div className={styles.cardTitleGroup}>
        <h2 id="kv-flow-title">
          KVCache 内存管理：Logical Block → BlockTable → BlockPool / Physical Block (Slab) → Kernel Block
        </h2>
        <span className={styles.activeConfigChip}>{globalSummary}</span>
      </div>
      <div className={styles.legend}>
        <span>
          <i style={{ background: 'color-mix(in srgb, #2d62c6 42%, white)', border: '1px solid #2d62c6' }} />
          共享前缀（ref_cnt≥2）
        </span>
        <span>
          <i style={{ background: 'color-mix(in srgb, #2d62c6 18%, white)', border: '1px solid #93c5fd' }} />
          独占使用（ref_cnt=1）
        </span>
        <span>
          <i style={{ background: 'color-mix(in srgb, #2d62c6 6%, white)', border: '1px dashed #64748b' }} />
          可驱逐，也可随时被复用（ref_cnt=0）
        </span>
        <span>
          <i style={{ background: '#ffffff', border: '1px solid #cbd5e1' }} />
          Free Queue（ref_cnt=0）
        </span>
      </div>
    </div>
  )
}

export function KvFormulaStrip({ snap, pSnap = null }: { snap: KvManagerSnapshot; pSnap?: KvManagerSnapshot | null }) {
  const showSplitLogical = pSnap !== null && pSnap.logicalBlocksFormula !== snap.logicalBlocksFormula
  return (
    <div className={kvShared.formulaStrip}>
      {showSplitLogical ? (
        <>
          <code className={kvShared.formulaChip}>P 端: {pSnap.logicalBlocksFormula}</code>
          <code className={kvShared.formulaChip}>D 端: {snap.logicalBlocksFormula}</code>
        </>
      ) : (
        <code className={kvShared.formulaChip}>{snap.logicalBlocksFormula}</code>
      )}
      {snap.numStatesFormula && (
        <FormulaTip tip={snap.numStatesTooltip}>
          <code className={kvShared.formulaChip}>{snap.numStatesFormula}</code>
        </FormulaTip>
      )}
      {snap.indexerMergeFormula && (
        <FormulaTip tip={snap.indexerMergeTooltip}>
          <code className={kvShared.formulaChip}>{snap.indexerMergeFormula}</code>
        </FormulaTip>
      )}
    </div>
  )
}

export function WalkthroughStepBanner({ walkthroughFrame }: { walkthroughFrame: DockWalkthroughView }) {
  if (walkthroughFrame.step <= 0) return null
  return (
    <div className={styles.wtBanner}>
      <span className={styles.wtStepTag}>
        {walkthroughFrame.meta.l1Label} › {walkthroughFrame.meta.l2Label} ({walkthroughFrame.step}/
        {walkthroughFrame.totalSteps - 1})
      </span>
      <code className={styles.wtApiBadge}>{walkthroughFrame.apiBadge}</code>
      <span className={styles.wtSummary}>{walkthroughFrame.summary}</span>
    </div>
  )
}

export interface FlowDiagramCommonProps {
  zoomPlan: ReturnType<typeof buildOpticalZoomPlan>
  snap: KvManagerSnapshot
  diagramColumns: KvManagerSnapshot['deviceColumns']
  primaryGroupId: string
  isReleasedStep: boolean
  decodeSelectedPhysId: number | null
  decodeSelectedHostId: number | null
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  activeAnatomy: ReturnType<typeof buildMemoryAnatomyView>
  showComponentZoom: boolean
  activePart: NonNullable<ReturnType<typeof buildMemoryAnatomyView>['activeSpecView']>['parts'][number] | null
  onPickPhys: (blockId: number | null) => void
  onPickHost: (blockId: number | null) => void
  onPickGroup: (groupId: string) => void
  onSelectKernelBlockSize: (size: number | null) => void
  onClickSpecTarget: (specId: string) => void
  onClickSplitPart: (partId: string) => void
  onSelectZoomPacking: (packing: ComponentPackingId) => void
  onTogglePartId: (partId: string) => void
}

function ComponentAndPartZoomPair({ common }: { common: FlowDiagramCommonProps }) {
  const sv = common.activeAnatomy.activeSpecView
  return (
    <>
      {common.showComponentZoom && sv && (
        <ComponentZoomBox
          spec={sv}
          activePartId={common.activePart?.id ?? null}
          onSelectPacking={common.onSelectZoomPacking}
          onClickPart={common.onTogglePartId}
        />
      )}
      {common.activePart && sv && common.zoomPlan.partDetail && (
        <PartDetailZoomBox spec={sv} part={common.activePart} detail={common.zoomPlan.partDetail} />
      )}
    </>
  )
}

export function PdFlowDiagram({
  common,
  activePdConfig,
  pdConstraints,
  pdBridge,
  pdWalkthroughFrame,
  walkthroughFrame,
  pSnap,
  pAnatomy,
  memoryAnatomy,
  inspectedSide,
  effectiveSelectedPhysId,
  groupColorMap,
  groupShortLabelMap,
  pHandlers,
  dHandlers,
  onApplyConstraintFix,
  onPickSideBlock,
  onSelectTransferMode,
  onApplyGuardFix,
}: {
  common: FlowDiagramCommonProps
  activePdConfig: PdConfig
  pdConstraints: PdUiConstraints
  pdBridge: PdBridgeSummary
  pdWalkthroughFrame: PdWalkthroughFrame
  walkthroughFrame: WalkthroughFrame
  pSnap: KvManagerSnapshot
  pAnatomy: ReturnType<typeof buildMemoryAnatomyView>
  memoryAnatomy: ReturnType<typeof buildMemoryAnatomyView>
  inspectedSide: PdInspectedSide
  effectiveSelectedPhysId: number | null
  groupColorMap: Map<string, string>
  groupShortLabelMap: Map<string, string>
  pHandlers: PdSidePoolHandlers
  dHandlers: PdSidePoolHandlers
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickSideBlock: (side: PdInspectedSide, blockId: number) => void
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}) {
  return (
    <>
      <KvPdClusterView
        pdConfig={activePdConfig}
        pdConstraints={pdConstraints}
        bridge={pdBridge}
        pSnap={pSnap}
        pAnatomy={pAnatomy}
        dSnap={common.snap}
        dAnatomy={memoryAnatomy}
        walkthroughFrame={walkthroughFrame}
        pdWalkthroughFrame={pdWalkthroughFrame}
        inspectedSide={inspectedSide}
        selectedPhysId={common.selectedPhysId}
        effectiveSelectedPhysId={effectiveSelectedPhysId}
        selectedHostId={common.selectedHostId}
        selectedGroupId={common.selectedGroupId}
        dGroupColorMap={groupColorMap}
        dGroupShortLabelMap={groupShortLabelMap}
        pHandlers={pHandlers}
        dHandlers={dHandlers}
        onApplyConstraintFix={onApplyConstraintFix}
        onPickSideBlock={onPickSideBlock}
        onPickDHost={common.onPickHost}
        onPickDGroup={common.onPickGroup}
        onSelectTransferMode={onSelectTransferMode}
        onApplyGuardFix={onApplyGuardFix}
      />

      {common.selectedPhysId !== null && (
        <div className={styles.pdZoomRow}>
          <SlabZoomBox
            anatomy={common.activeAnatomy}
            componentZoomOpen={common.showComponentZoom}
            activePartId={common.activePart?.id ?? null}
            sideBadge={inspectedSide === 'prefill' ? 'Prefill' : 'Decode'}
            onSelectKernelBlockSize={common.onSelectKernelBlockSize}
            onClickSpecTarget={common.onClickSpecTarget}
            onClickSplitPart={common.onClickSplitPart}
          />
          <ComponentAndPartZoomPair common={common} />
        </div>
      )}
    </>
  )
}

export function ColocatedFlowDiagram({
  common,
  mode,
  baseSnap,
  memoryAnatomy,
  walkthroughFrame,
  effectiveSelectedPhysId,
  isSplitPlanes,
  groupColorMap,
  groupShortLabelMap,
  disabledMainFormats,
  disabledIndexerFormats,
  onSelectRankCursor,
  onSelectLayout,
  onSelectMainKvFormat,
  onSelectIndexerFormat,
  onSelectPacking,
  onSelectSpec,
  onApplyConstraintFix,
}: {
  common: FlowDiagramCommonProps
  mode: KvManagerMode
  baseSnap: KvManagerSnapshot
  memoryAnatomy: ReturnType<typeof buildMemoryAnatomyView>
  walkthroughFrame: WalkthroughFrame
  effectiveSelectedPhysId: number | null
  isSplitPlanes: boolean
  groupColorMap: Map<string, string>
  groupShortLabelMap: Map<string, string>
  disabledMainFormats: Partial<Record<MainKvFormat, string>>
  disabledIndexerFormats: Partial<Record<IndexerKvFormat, string>>
  onSelectRankCursor: (patch: Partial<KvParallelRankCursor>) => void
  onSelectLayout: (layout: KVCacheLayoutName) => void
  onSelectMainKvFormat: (fmt: MainKvFormat) => void
  onSelectIndexerFormat: (fmt: IndexerKvFormat) => void
  onSelectPacking: (packing: ComponentPackingId) => void
  onSelectSpec: (specId: string) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
}) {
  return (
    <>
      <div className={styles.colLeftStack}>
        <LogicalBlockColumn
          snap={common.snap}
          primaryGroupId={common.primaryGroupId}
          selectedPhysId={common.decodeSelectedPhysId}
          selectedHostId={common.decodeSelectedHostId}
          selectedGroupId={common.selectedGroupId}
          hasSelection={common.hasSelection}
          onPickPhys={common.onPickPhys}
        />
        <ComponentAndPartZoomPair common={common} />
      </div>

      <div className={styles.arrowCol} aria-hidden="true">
        →
      </div>

      <div className={styles.colMidStack}>
        <BlockTableColumn
          snap={common.snap}
          diagramColumns={common.diagramColumns}
          primaryGroupId={common.primaryGroupId}
          isReleasedStep={common.isReleasedStep}
          selectedPhysId={common.decodeSelectedPhysId}
          selectedHostId={common.decodeSelectedHostId}
          selectedGroupId={common.selectedGroupId}
          hasSelection={common.hasSelection}
          onPickPhys={common.onPickPhys}
          onPickHost={common.onPickHost}
          onPickGroup={common.onPickGroup}
        />
        {common.selectedPhysId !== null && (
          <SlabZoomBox
            anatomy={common.activeAnatomy}
            componentZoomOpen={common.showComponentZoom}
            activePartId={common.activePart?.id ?? null}
            sideBadge={null}
            onSelectKernelBlockSize={common.onSelectKernelBlockSize}
            onClickSpecTarget={common.onClickSpecTarget}
            onClickSplitPart={common.onClickSplitPart}
          />
        )}
      </div>

      <div className={styles.arrowCol} aria-hidden="true">
        →
      </div>

      <KvPoolColumn
        mode={mode}
        snap={common.snap}
        mainKvFormat={baseSnap.mainKvFormat}
        indexerFormat={baseSnap.indexerFormat}
        memoryAnatomy={memoryAnatomy}
        walkthroughFrame={walkthroughFrame}
        selectedPhysId={common.selectedPhysId}
        effectiveSelectedPhysId={effectiveSelectedPhysId}
        selectedHostId={common.selectedHostId}
        selectedGroupId={common.selectedGroupId}
        hasSelection={common.hasSelection}
        isSplitPlanes={isSplitPlanes}
        groupColorMap={groupColorMap}
        groupShortLabelMap={groupShortLabelMap}
        disabledMainFormats={disabledMainFormats}
        disabledIndexerFormats={disabledIndexerFormats}
        onSelectRankCursor={onSelectRankCursor}
        onSelectLayout={onSelectLayout}
        onSelectMainKvFormat={onSelectMainKvFormat}
        onSelectIndexerFormat={onSelectIndexerFormat}
        onSelectPacking={onSelectPacking}
        onSelectSpec={onSelectSpec}
        onApplyConstraintFix={onApplyConstraintFix}
        onPickPhys={common.onPickPhys}
        onPickHost={common.onPickHost}
      />
    </>
  )
}
