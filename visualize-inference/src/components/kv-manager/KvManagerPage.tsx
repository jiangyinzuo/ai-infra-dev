import { useEffect, useMemo, useRef, useState } from 'react'
import type { KVCacheLayoutName } from '../../core/kvCacheLayout.ts'
import { limits, type Config } from '../../core/layout.ts'
import {
  buildPagedFormatAlignmentPatch,
  resolveDcpIndexerFormatDisabled,
  resolveEffectiveHiSparseFlags,
  resolveExtraHiSparseDisabledReason,
  resolveModeMainFormatDisabled,
  resolveParallelConstraints,
  sanitizeModeMainFormat,
  sanitizeParallelConfig,
  type KvConstraintFixPatch,
} from '../../features/kv-manager/kvConstraints.ts'
import type { ComponentPackingId } from '../../features/kv-manager/kvFormatSpecs.ts'
import { buildKvManagerSnapshot, type KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import { buildMemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import {
  INDEXER_FORMAT_SPECS,
  KV_MODE_DEFAULTS,
  getBaseModelSpec,
  getModeMainKvFormats,
  resolveModeFromBaseModel,
  resolvePdSideModes,
  type BaseKvModel,
  type HisparseProfile,
  type IndexerKvFormat,
  type IndexerPackMode,
  type KvManagerMode,
  type MainKvFormat,
} from '../../features/kv-manager/kvModelRegistry.ts'
import {
  DEFAULT_PARALLEL_CONFIG,
  DEFAULT_RANK_CURSOR,
  clampRankCursor,
  type KvParallelConfig,
  type KvParallelRankCursor,
} from '../../features/kv-manager/kvParallelism.ts'
import {
  DEFAULT_PD_CONFIG,
  alignLayoutInnerOrder,
  buildPdTransferBridge,
  canPdUseMainFormatPair,
  resolveEffectivePdDecodeInputs,
  resolveEffectivePdPrefillInputs,
  resolvePdUiConstraints,
  type PdBridgeSummary,
  type PdConfig,
  type PdFixAction,
  type PdInspectedSide,
  type PdUiConstraints,
} from '../../features/kv-manager/kvPdBridge.ts'
import { buildPdWalkthroughFrame, type PdWalkthroughFrame } from '../../features/kv-manager/kvPdWalkthrough.ts'
import { buildWalkthroughFrame, type WalkthroughFrame } from '../../features/kv-manager/kvWalkthrough.ts'
import { buildOpticalZoomPlan } from '../../features/kv-manager/kvZoomContract.ts'
import type { Dispatch, State } from '../../state.ts'
import kvShared from '../../styles/kvShared.module.css'
import shared from '../../styles/sharedControls.module.css'
import { ComponentZoomBox } from './ComponentZoomBox.tsx'
import { FormulaTip } from '../common/FormulaTip.tsx'
import { type DockWalkthroughView, KvFloatingDock } from './KvFloatingDock.tsx'
import { KvGlobalSettingsPanel } from './KvGlobalSettingsPanel.tsx'
import styles from './KvManagerPage.module.css'
import { PdCoordinatorBox } from './KvPdControls.tsx'
import { KvPdPoolColumn, KvPoolColumn } from './KvPoolColumn.tsx'
import { BlockTableColumn, LogicalBlockColumn } from './KvRequestColumns.tsx'
import { KvStrideSection } from './KvStrideSection.tsx'
import { PartDetailZoomBox } from './PartDetailZoomBox.tsx'
import { SlabZoomBox } from './SlabZoomBox.tsx'
import { WalkthroughFlowOverlay } from './WalkthroughFlowOverlay.tsx'

function formatParallelBrief(p: KvParallelConfig): string {
  const items: string[] = []
  if (p.tpSize > 1) items.push(`TP=${p.tpSize}`)
  if (p.pcpSize > 1) items.push(`PCP=${p.pcpSize}`)
  if (p.dcpSize > 1) items.push(`DCP=${p.dcpSize}`)
  if (p.ppSize > 1) items.push(`PP=${p.ppSize}`)
  return items.join(', ')
}

function buildGlobalSummary(args: {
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

function dispatchPdFix(
  action: PdFixAction,
  handlers: {
    patchPd: (patch: Partial<PdConfig>) => void
    setPLayout: (layout: KVCacheLayoutName | null) => void
    setDLayout: (layout: KVCacheLayoutName | null) => void
    syncMainFormat: () => void
    syncIndexerFormat: () => void
  },
) {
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

function buildZoomRevision(args: {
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

function resolveActivePart(args: {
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

function KvFlowCardHeader({ globalSummary }: { globalSummary: string }) {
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

function KvFormulaStrip({ snap }: { snap: KvManagerSnapshot }) {
  return (
    <div className={kvShared.formulaStrip}>
      <code className={kvShared.formulaChip}>{snap.logicalBlocksFormula}</code>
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

function resolveOverlayState(args: {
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

function WalkthroughStepBanner({ walkthroughFrame }: { walkthroughFrame: DockWalkthroughView }) {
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

interface FlowDiagramCommonProps {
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

function PdFlowDiagram({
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
  onSelectPRankCursor: (patch: Partial<KvParallelRankCursor>) => void
  onSelectDRankCursor: (patch: Partial<KvParallelRankCursor>) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickSideBlock: (side: PdInspectedSide, blockId: number) => void
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}) {
  return (
    <>
      <div className={styles.pdTopRow}>
        <div className={styles.colLeftStack}>
          <PdCoordinatorBox transferMode={activePdConfig.transferMode} activeStep={pdWalkthroughFrame.step} />
          <LogicalBlockColumn
            snap={common.snap}
            primaryGroupId={common.primaryGroupId}
            selectedPhysId={common.decodeSelectedPhysId}
            selectedHostId={common.decodeSelectedHostId}
            selectedGroupId={common.selectedGroupId}
            hasSelection={common.hasSelection}
            onPickPhys={common.onPickPhys}
          />
        </div>

        <div className={styles.arrowCol} aria-hidden="true">
          →
        </div>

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
      </div>

      <KvPdPoolColumn
        pdConfig={activePdConfig}
        pdConstraints={pdConstraints}
        bridge={pdBridge}
        pSnap={pSnap}
        pAnatomy={pAnatomy}
        dSnap={common.snap}
        dAnatomy={memoryAnatomy}
        walkthroughFrame={walkthroughFrame}
        pBlockBadges={pdWalkthroughFrame.pBlockBadges}
        dBlockBadges={pdWalkthroughFrame.dBlockBadges}
        dHostBadges={pdWalkthroughFrame.dHostBadges}
        inspectedSide={inspectedSide}
        selectedPhysId={common.selectedPhysId}
        effectiveSelectedPhysId={effectiveSelectedPhysId}
        selectedHostId={common.selectedHostId}
        selectedGroupId={common.selectedGroupId}
        dGroupColorMap={groupColorMap}
        dGroupShortLabelMap={groupShortLabelMap}
        onSelectPLayout={onSelectPLayout}
        onSelectPMainFormat={onSelectPMainFormat}
        onSelectPIndexerFormat={onSelectPIndexerFormat}
        onSelectPPacking={onSelectPPacking}
        onSelectPSpec={onSelectPSpec}
        onSelectDLayout={onSelectDLayout}
        onSelectDMainFormat={onSelectDMainFormat}
        onSelectDIndexerFormat={onSelectDIndexerFormat}
        onSelectDPacking={onSelectDPacking}
        onSelectDSpec={onSelectDSpec}
        onSelectPRankCursor={onSelectPRankCursor}
        onSelectDRankCursor={onSelectDRankCursor}
        onApplyConstraintFix={onApplyConstraintFix}
        onPickSideBlock={onPickSideBlock}
        onPickDHost={common.onPickHost}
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

function ColocatedFlowDiagram({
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

export function KvManagerPage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const c = state.config
  const change = (changes: Partial<Config>) => dispatch({ type: 'configure', changes })

  const [baseModel, setBaseModel] = useState<BaseKvModel>('glm53')
  const [hisparseEnabled, setHisparseEnabled] = useState<boolean>(false)
  const [hisparseProfile, setHisparseProfile] = useState<HisparseProfile>('fp8_950dt')
  const [indexerPackMode, setIndexerPackMode] = useState<IndexerPackMode>('packed')
  const [mainKvFormat, setMainKvFormat] = useState<MainKvFormat | null>(null)
  const [indexerFormat, setIndexerFormat] = useState<IndexerKvFormat | null>(null)
  const [kernelBlockSize, setKernelBlockSize] = useState<number | null>(null)
  const [kvCacheLayout, setKvCacheLayout] = useState<KVCacheLayoutName | null>(null)
  const [selectedSpecId, setSelectedSpecId] = useState<string | null>(null)
  const [componentPacking, setComponentPacking] = useState<ComponentPackingId | null>(null)
  const [componentZoomOpen, setComponentZoomOpen] = useState<boolean>(true)
  const [selectedPartId, setSelectedPartId] = useState<string | null>(null)
  const [selectedPhysId, setSelectedPhysId] = useState<number | null>(null)
  const [selectedHostId, setSelectedHostId] = useState<number | null>(null)
  const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null)
  const [walkthroughStep, setWalkthroughStep] = useState<number>(0)
  const [isFlowVisible, setIsFlowVisible] = useState<boolean>(true)
  const flowGridRef = useRef<HTMLDivElement | null>(null)

  const [colocParallel, setColocParallel] = useState<KvParallelConfig>(DEFAULT_PARALLEL_CONFIG)
  const [colocCursor, setColocCursor] = useState<KvParallelRankCursor>(DEFAULT_RANK_CURSOR)
  const [pCursor, setPCursor] = useState<KvParallelRankCursor>(DEFAULT_RANK_CURSOR)
  const [dCursor, setDCursor] = useState<KvParallelRankCursor>(DEFAULT_RANK_CURSOR)

  const [pdConfig, setPdConfig] = useState<PdConfig>(DEFAULT_PD_CONFIG)
  const [inspectedSide, setInspectedSide] = useState<PdInspectedSide>('decode')
  const [pLayout, setPLayout] = useState<KVCacheLayoutName | null>(null)
  const [pMainKvFormat, setPMainKvFormat] = useState<MainKvFormat | null>(null)
  const [pIndexerFormat, setPIndexerFormat] = useState<IndexerKvFormat | null>(null)
  const [pPacking, setPPacking] = useState<ComponentPackingId | null>(null)
  const [pSpecId, setPSpecId] = useState<string | null>(null)

  const { effectiveHiSparse, dHiSparseActive, mode, pdDisabledReason } = resolveEffectiveHiSparseFlags(
    baseModel,
    hisparseEnabled,
    pdConfig.enabled,
  )
  const pdSideModes = useMemo(() => resolvePdSideModes(baseModel, dHiSparseActive), [baseModel, dHiSparseActive])

  const sanitizedColocParallel = useMemo(
    () =>
      sanitizeParallelConfig({
        mode,
        parallel: colocParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        activeMainKvFormat: mainKvFormat,
        activeIndexerFormat: indexerFormat,
      }),
    [mode, colocParallel, c.realAttnLayers, c.realGqaKvHeads, c.realQHeads, mainKvFormat, indexerFormat],
  )
  const sanitizedPParallel = useMemo(
    () =>
      sanitizeParallelConfig({
        mode: pdSideModes.pMode,
        parallel: pdConfig.pParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        activeMainKvFormat: pMainKvFormat ?? mainKvFormat,
        activeIndexerFormat: pIndexerFormat ?? indexerFormat,
      }),
    [
      pdSideModes.pMode,
      pdConfig.pParallel,
      c.realAttnLayers,
      c.realGqaKvHeads,
      c.realQHeads,
      pMainKvFormat,
      mainKvFormat,
      pIndexerFormat,
      indexerFormat,
    ],
  )
  const dForbidPpReason =
    dHiSparseActive && pdConfig.transferMode === 'push'
      ? 'Layerwise HiSparse Push 要求 D 端 PP=1, DCP=1, PCP=1（hisparse_pd.py:1130）'
      : null
  const sanitizedDParallel = useMemo(
    () =>
      sanitizeParallelConfig({
        mode: pdSideModes.dMode,
        parallel: pdConfig.dParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        isDecodeOnlyNode: true,
        forbidPpReason: dForbidPpReason,
        activeMainKvFormat: mainKvFormat,
        activeIndexerFormat: indexerFormat,
      }),
    [
      pdSideModes.dMode,
      pdConfig.dParallel,
      c.realAttnLayers,
      c.realGqaKvHeads,
      c.realQHeads,
      dForbidPpReason,
      mainKvFormat,
      indexerFormat,
    ],
  )

  const activePdConfig = useMemo<PdConfig>(
    () => ({
      ...pdConfig,
      transferMode: dHiSparseActive && sanitizedDParallel.ppSize > 1 ? 'pull' : pdConfig.transferMode,
      dHiSparse: dHiSparseActive,
      pParallel: sanitizedPParallel,
      dParallel: sanitizedDParallel,
    }),
    [pdConfig, dHiSparseActive, sanitizedPParallel, sanitizedDParallel],
  )

  useEffect(() => {
    const el = flowGridRef.current
    if (!el || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(
      entries => {
        if (entries[0]) setIsFlowVisible(entries[0].isIntersecting)
      },
      { threshold: 0.12, rootMargin: '-48px 0px -80px 0px' },
    )
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const effectivePInputs = useMemo(
    () =>
      resolveEffectivePdPrefillInputs({
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        requestedPMain: pMainKvFormat ?? mainKvFormat,
        requestedPIndexer: pIndexerFormat ?? indexerFormat,
        requestedPLayout: pLayout,
      }),
    [pdSideModes, activePdConfig, pMainKvFormat, mainKvFormat, pIndexerFormat, indexerFormat, pLayout],
  )

  const effectivePCursor = useMemo(() => clampRankCursor(sanitizedPParallel, pCursor), [sanitizedPParallel, pCursor])
  const effectiveMainParallel = activePdConfig.enabled ? sanitizedDParallel : sanitizedColocParallel
  const effectiveMainCursor = useMemo(
    () => clampRankCursor(effectiveMainParallel, activePdConfig.enabled ? dCursor : colocCursor),
    [effectiveMainParallel, activePdConfig.enabled, dCursor, colocCursor],
  )

  const basePSnap = useMemo(
    () =>
      buildKvManagerSnapshot(
        pdSideModes.pMode,
        c,
        hisparseProfile,
        indexerPackMode,
        effectivePInputs.pMainFormat,
        effectivePInputs.pIndexerFormat,
        sanitizedPParallel,
        effectivePCursor,
      ),
    [pdSideModes.pMode, c, hisparseProfile, indexerPackMode, effectivePInputs, sanitizedPParallel, effectivePCursor],
  )
  const sanitizedMainRequest = sanitizeModeMainFormat(mode, mainKvFormat, effectiveMainParallel.dcpSize)
  const effectiveDInputs = useMemo(
    () =>
      resolveEffectivePdDecodeInputs({
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        pSnap: basePSnap,
        requestedDMain: sanitizedMainRequest,
        requestedDIndexer: indexerFormat,
        requestedDLayout: kvCacheLayout,
        pActiveLayout: effectivePInputs.pLayout ?? 'LBNHC',
      }),
    [pdSideModes, activePdConfig, basePSnap, sanitizedMainRequest, indexerFormat, kvCacheLayout, effectivePInputs.pLayout],
  )

  const baseSnap = useMemo(
    () =>
      buildKvManagerSnapshot(
        mode,
        c,
        hisparseProfile,
        indexerPackMode,
        effectiveDInputs.dMainFormat,
        effectiveDInputs.dIndexerFormat,
        effectiveMainParallel,
        effectiveMainCursor,
      ),
    [mode, c, hisparseProfile, indexerPackMode, effectiveDInputs, effectiveMainParallel, effectiveMainCursor],
  )
  const colocParallelConstraints = useMemo(
    () =>
      resolveParallelConstraints({
        mode,
        parallel: sanitizedColocParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        activeMainKvFormat: baseSnap.mainKvFormat,
        activeIndexerFormat: baseSnap.indexerFormat,
      }),
    [
      mode,
      sanitizedColocParallel,
      c.realAttnLayers,
      c.realGqaKvHeads,
      c.realQHeads,
      baseSnap.mainKvFormat,
      baseSnap.indexerFormat,
    ],
  )
  const pParallelConstraints = useMemo(
    () =>
      resolveParallelConstraints({
        mode: pdSideModes.pMode,
        parallel: sanitizedPParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        activeMainKvFormat: basePSnap.mainKvFormat,
        activeIndexerFormat: basePSnap.indexerFormat,
        peerDcpSize: sanitizedDParallel.dcpSize,
      }),
    [
      pdSideModes.pMode,
      sanitizedPParallel,
      sanitizedDParallel.dcpSize,
      c.realAttnLayers,
      c.realGqaKvHeads,
      c.realQHeads,
      basePSnap.mainKvFormat,
      basePSnap.indexerFormat,
    ],
  )
  const dParallelConstraints = useMemo(
    () =>
      resolveParallelConstraints({
        mode: pdSideModes.dMode,
        parallel: sanitizedDParallel,
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        isDecodeOnlyNode: true,
        forbidPpReason: dForbidPpReason,
        activeMainKvFormat: baseSnap.mainKvFormat,
        activeIndexerFormat: baseSnap.indexerFormat,
        peerDcpSize: sanitizedPParallel.dcpSize,
      }),
    [
      pdSideModes.dMode,
      sanitizedDParallel,
      sanitizedPParallel.dcpSize,
      c.realAttnLayers,
      c.realGqaKvHeads,
      c.realQHeads,
      dForbidPpReason,
      baseSnap.mainKvFormat,
      baseSnap.indexerFormat,
    ],
  )
  const colocMainDisabled = useMemo(
    () => resolveModeMainFormatDisabled(mode, sanitizedColocParallel.dcpSize),
    [mode, sanitizedColocParallel.dcpSize],
  )
  const colocIndexerDisabled = useMemo(
    () => resolveDcpIndexerFormatDisabled(mode, sanitizedColocParallel.dcpSize),
    [mode, sanitizedColocParallel.dcpSize],
  )
  const extraHiSparseDisabledReason = resolveExtraHiSparseDisabledReason({
    baseModel,
    hisparseEnabled,
    pdEnabled: activePdConfig.enabled,
    colocParallel: sanitizedColocParallel,
    dParallel: sanitizedDParallel,
    mainKvFormat: baseSnap.mainKvFormat,
    indexerFormat: baseSnap.indexerFormat,
  })

  const walkthroughFrame = useMemo(
    () => buildWalkthroughFrame(baseSnap, activePdConfig.enabled ? 0 : walkthroughStep),
    [baseSnap, activePdConfig.enabled, walkthroughStep],
  )
  const pdWalkthroughFrame = useMemo(
    () =>
      buildPdWalkthroughFrame({
        pSnap: basePSnap,
        dSnap: baseSnap,
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        step: activePdConfig.enabled ? walkthroughStep : 0,
      }),
    [basePSnap, baseSnap, pdSideModes, activePdConfig, walkthroughStep],
  )

  const pSnap = activePdConfig.enabled ? pdWalkthroughFrame.pSnap : basePSnap
  const snap = activePdConfig.enabled ? pdWalkthroughFrame.dSnap : walkthroughFrame.snapshot
  const activeDockWalkthrough: DockWalkthroughView = activePdConfig.enabled ? pdWalkthroughFrame : walkthroughFrame
  const effectiveSelectedPhysId = selectedPhysId ?? walkthroughFrame.focusBlockId
  const pAnatomy = useMemo(
    () =>
      buildMemoryAnatomyView(
        pSnap,
        inspectedSide === 'prefill' ? selectedPhysId : null,
        kernelBlockSize,
        effectivePInputs.pLayout,
        pSpecId,
        pPacking,
      ),
    [pSnap, inspectedSide, selectedPhysId, kernelBlockSize, effectivePInputs.pLayout, pSpecId, pPacking],
  )
  const memoryAnatomy = useMemo(
    () =>
      buildMemoryAnatomyView(
        snap,
        effectiveSelectedPhysId,
        kernelBlockSize,
        effectiveDInputs.dLayout,
        selectedSpecId,
        componentPacking,
      ),
    [snap, effectiveSelectedPhysId, kernelBlockSize, effectiveDInputs.dLayout, selectedSpecId, componentPacking],
  )

  const pdConstraints = useMemo(
    () =>
      resolvePdUiConstraints({
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        pMainFormat: pSnap.mainKvFormat,
        pIndexerFormat: pSnap.indexerFormat,
        pLayoutName: pAnatomy.activeLayout.name,
      }),
    [pdSideModes, activePdConfig, pSnap.mainKvFormat, pSnap.indexerFormat, pAnatomy.activeLayout.name],
  )
  const pdBridge = useMemo(
    () =>
      buildPdTransferBridge({
        pSnap,
        pAnatomy,
        dSnap: snap,
        dAnatomy: memoryAnatomy,
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        inspectedSide,
        selectedPhysId,
      }),
    [pSnap, pAnatomy, snap, memoryAnatomy, pdSideModes, activePdConfig, inspectedSide, selectedPhysId],
  )

  const isInspectingPrefill = activePdConfig.enabled && inspectedSide === 'prefill'
  const activeAnatomy = isInspectingPrefill ? pAnatomy : memoryAnatomy
  const zoomAnchorPrefix = isInspectingPrefill ? 'p-' : ''

  const resetPdOverrides = () => {
    setPLayout(null)
    setPMainKvFormat(null)
    setPIndexerFormat(null)
    setPPacking(null)
    setPSpecId(null)
    setInspectedSide('decode')
  }

  const resetViewSelections = () => {
    setWalkthroughStep(0)
    setKernelBlockSize(null)
    setKvCacheLayout(null)
    setSelectedSpecId(null)
    setComponentPacking(null)
    setComponentZoomOpen(true)
    setSelectedPartId(null)
    setSelectedPhysId(null)
    setSelectedHostId(null)
    setSelectedGroupId(null)
  }

  const switchBaseModel = (next: BaseKvModel) => {
    const nextHiSparse = getBaseModelSpec(next).supportsHiSparse && hisparseEnabled
    const nextMode = resolveModeFromBaseModel(next, nextHiSparse)
    setBaseModel(next)
    setHisparseEnabled(nextHiSparse)
    setMainKvFormat(null)
    setIndexerFormat(null)
    resetViewSelections()
    resetPdOverrides()
    change(KV_MODE_DEFAULTS[nextMode])
  }

  const toggleHisparse = (next: boolean) => {
    if (!getBaseModelSpec(baseModel).supportsHiSparse && next) return
    const nextMode = resolveModeFromBaseModel(baseModel, next)
    setHisparseEnabled(next)
    resetViewSelections()
    setPPacking(null)
    setPSpecId(null)
    change(KV_MODE_DEFAULTS[nextMode])
  }

  const togglePdEnabled = (nextEnabled: boolean) => {
    setWalkthroughStep(0)
    setSelectedPartId(null)
    setSelectedHostId(null)
    setSelectedGroupId(null)
    if (nextEnabled) {
      const isGqa = getBaseModelSpec(baseModel).attentionFamily === 'gqa'
      setPdConfig(prev => ({ ...prev, enabled: true }))
      setPLayout(isGqa ? 'LBHNC' : 'LBNHC')
      if (isGqa) setKvCacheLayout('BLHNC')
      setInspectedSide('prefill')
      const firstPBlk = pSnap.physicalBlocks.find(b => b.state === 'shared' || b.state === 'active')?.blockId ?? 1
      setSelectedPhysId(firstPBlk)
    } else {
      setPdConfig(prev => ({ ...prev, enabled: false }))
      resetPdOverrides()
      setSelectedPhysId(null)
    }
  }

  const patchPdConfig = (patch: Partial<PdConfig>) => {
    setPdConfig(prev => ({ ...prev, ...patch }))
    setSelectedPartId(null)
  }

  const patchColocParallel = (patch: Partial<KvParallelConfig>) => {
    setColocParallel(prev =>
      sanitizeParallelConfig({
        mode,
        parallel: { ...prev, ...patch },
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
      }),
    )
    setSelectedPartId(null)
  }

  const patchPParallel = (patch: Partial<KvParallelConfig>) => {
    setPdConfig(prev => ({
      ...prev,
      pParallel: sanitizeParallelConfig({
        mode: pdSideModes.pMode,
        parallel: { ...prev.pParallel, ...patch },
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
      }),
    }))
    setSelectedPartId(null)
  }

  const patchDParallel = (patch: Partial<KvParallelConfig>) => {
    setPdConfig(prev => ({
      ...prev,
      dParallel: sanitizeParallelConfig({
        mode: pdSideModes.dMode,
        parallel: { ...prev.dParallel, ...patch },
        totalAttnLayers: c.realAttnLayers,
        totalGqaKvHeads: c.realGqaKvHeads,
        totalQHeads: c.realQHeads,
        isDecodeOnlyNode: true,
        forbidPpReason: dForbidPpReason,
        activeIndexerFormat: indexerFormat,
      }),
    }))
    setSelectedPartId(null)
  }

  const handleApplyPdFix = (action: PdFixAction) =>
    dispatchPdFix(action, {
      patchPd: patchPdConfig,
      setPLayout,
      setDLayout: setKvCacheLayout,
      syncMainFormat: () => {
        setMainKvFormat(pSnap.mainKvFormat)
        setPMainKvFormat(pSnap.mainKvFormat)
      },
      syncIndexerFormat: () => {
        setIndexerFormat(pSnap.indexerFormat)
        setPIndexerFormat(pSnap.indexerFormat)
      },
    })

  const selectMainKvFormat = (next: MainKvFormat) => {
    setMainKvFormat(next)
    setKernelBlockSize(null)
    setComponentPacking(null)
    setSelectedPartId(null)
    const alignPatch =
      mode === 'paged'
        ? buildPagedFormatAlignmentPatch({
            prevFormat: baseSnap.mainKvFormat,
            nextFormat: next,
            blockSize: c.realBlockSize,
            headDim: c.realHeadDim,
            gqaKvHeads: c.realGqaKvHeads,
            maxHeadDim: limits.realHeadDim,
            maxKvHeads: limits.realGqaKvHeads,
          })
        : {}
    change({ realKvDtype: next === 'bf16' ? 'bf16' : 'fp8', ...alignPatch })
  }

  const selectHisparseProfile = (next: HisparseProfile) => {
    const nextIdx = next === 'int8_a3' ? 'int8_fp16' : 'fp8_fp32'
    setHisparseProfile(next)
    setIndexerFormat(nextIdx)
    setPIndexerFormat(nextIdx)
    setSelectedPartId(null)
  }

  const selectIndexerFormat = (next: IndexerKvFormat) => {
    setIndexerFormat(next)
    setPIndexerFormat(next)
    setSelectedPartId(null)
    if (next === 'int8_fp16') setHisparseProfile('int8_a3')
    else if (next === 'fp8_fp32') setHisparseProfile('fp8_950dt')
  }

  const selectGlobalMainKvFormat = (next: MainKvFormat) => {
    selectMainKvFormat(next)
    if (activePdConfig.enabled && !canPdUseMainFormatPair(pSnap.mainKvFormat, next, pdSideModes, activePdConfig.dHiSparse)) {
      setPMainKvFormat(next)
    }
  }

  const selectPMainKvFormat = (next: MainKvFormat) => {
    setPMainKvFormat(next)
    setSelectedPartId(null)
    if (!canPdUseMainFormatPair(next, baseSnap.mainKvFormat, pdSideModes, activePdConfig.dHiSparse)) {
      selectMainKvFormat(next)
    }
  }

  const selectPLayout = (next: KVCacheLayoutName) => {
    setPLayout(next)
    if (
      pdSideModes.pMode === 'paged' &&
      activePdConfig.pParallel.tpSize === 1 &&
      activePdConfig.dParallel.tpSize === 1
    ) {
      setKvCacheLayout(alignLayoutInnerOrder(kvCacheLayout, next))
    }
  }

  const stepWalkthrough = (next: number) => {
    setWalkthroughStep(Math.max(0, Math.min(activeDockWalkthrough.totalSteps - 1, next)))
    setSelectedPhysId(null)
    setSelectedHostId(null)
    setSelectedGroupId(null)
  }

  const pickPhys = (blockId: number | null) => {
    setSelectedHostId(null)
    setSelectedGroupId(null)
    setInspectedSide('decode')
    setSelectedPhysId(prev => {
      if (prev === blockId && inspectedSide === 'decode') return null
      setSelectedSpecId(null)
      setSelectedPartId(null)
      setComponentZoomOpen(true)
      return blockId
    })
  }

  const pickPdSideBlock = (side: PdInspectedSide, blockId: number) => {
    setSelectedHostId(null)
    setSelectedGroupId(null)
    if (selectedPhysId === blockId && inspectedSide === side) {
      setSelectedPhysId(null)
      return
    }
    setInspectedSide(side)
    setSelectedPartId(null)
    setComponentZoomOpen(true)
    setSelectedPhysId(blockId)
  }

  const handleClickSpecTarget = (specId: string) => {
    if (componentZoomOpen && activeAnatomy.activeSpecId === specId) {
      setComponentZoomOpen(false)
      setSelectedPartId(null)
      return
    }
    if (isInspectingPrefill) setPSpecId(specId)
    else setSelectedSpecId(specId)
    setSelectedPartId(null)
    setComponentZoomOpen(true)
  }

  const pickHost = (blockId: number | null) => {
    setSelectedPhysId(null)
    setSelectedGroupId(null)
    setSelectedHostId(prev => (prev === blockId ? null : blockId))
  }

  const pickGroup = (groupId: string) => {
    setSelectedPhysId(null)
    setSelectedHostId(null)
    setSelectedGroupId(prev => (prev === groupId ? null : groupId))
  }

  const updateInt = (key: keyof Config, min: number, max: number, raw: number) => {
    if (!Number.isFinite(raw)) return
    change({ [key]: Math.max(min, Math.min(max, Math.round(raw))) } as Partial<Config>)
  }

  const selectPackMode = (next: IndexerPackMode) => {
    setIndexerPackMode(next)
    setWalkthroughStep(0)
    setSelectedPhysId(null)
    setSelectedHostId(null)
  }

  const diagramColumns = snap.deviceColumns.filter(col => !col.isTailGroup)
  const primaryGroupId = diagramColumns[0].id
  const groupColorMap = new Map(snap.deviceColumns.map(col => [col.id, col.color]))
  const groupShortLabelMap = new Map(snap.deviceColumns.map(col => [col.id, col.shortLabel]))
  const decodeSelectedPhysId = isInspectingPrefill ? pdBridge.pairedDBlockId : selectedPhysId
  const decodeSelectedHostId = selectedHostId ?? (isInspectingPrefill ? pdBridge.pairedDHostId : null)
  const hasSelection = selectedPhysId !== null || selectedHostId !== null || selectedGroupId !== null
  const globalSummary = buildGlobalSummary({
    baseModel,
    hisparseEnabled,
    mode,
    config: c,
    hisparseProfile,
    mainKvFormat: baseSnap.mainKvFormat,
    indexerFormat: baseSnap.indexerFormat,
    pdEnabled: activePdConfig.enabled,
    colocParallel: sanitizedColocParallel,
    pParallel: sanitizedPParallel,
    dParallel: sanitizedDParallel,
  })

  const isInspectedAllocated =
    activeAnatomy.inspectedBlockState !== 'null' && activeAnatomy.inspectedBlockState !== 'free'
  const isSplitPlanes = activeAnatomy.isSplitComponentPlanes
  const showComponentZoom =
    selectedPhysId !== null &&
    isInspectedAllocated &&
    componentZoomOpen &&
    !isSplitPlanes &&
    activeAnatomy.canInspectComponents &&
    activeAnatomy.activeSpecView !== null

  const activeSnap = isInspectingPrefill ? pSnap : baseSnap
  const activePart = useMemo(
    () =>
      resolveActivePart({
        sv: activeAnatomy.activeSpecView,
        selectedPhysId,
        isInspectedAllocated,
        isSplitPlanes,
        componentZoomOpen,
        showComponentZoom,
        selectedPartId,
      }),
    [
      activeAnatomy.activeSpecView,
      selectedPhysId,
      isInspectedAllocated,
      isSplitPlanes,
      componentZoomOpen,
      showComponentZoom,
      selectedPartId,
    ],
  )

  const handleClickSplitPart = (partId: string) => {
    if (componentZoomOpen && activePart?.id === partId) {
      setComponentZoomOpen(false)
      setSelectedPartId(null)
      return
    }
    setSelectedPartId(partId)
    setComponentZoomOpen(true)
  }

  const zoomPlan = useMemo(
    () =>
      buildOpticalZoomPlan({
        anatomy: activeAnatomy,
        selectedPhysId,
        showComponentZoom,
        activePart,
        revision: buildZoomRevision({
          mode,
          pdEnabled: pdConfig.enabled,
          inspectedSide,
          snap: activeSnap,
          anatomy: activeAnatomy,
          activePartId: activePart?.id ?? null,
          isSplitPlanes,
        }),
        anchorPrefix: zoomAnchorPrefix,
      }),
    [
      mode,
      pdConfig.enabled,
      inspectedSide,
      activeSnap,
      activeAnatomy,
      selectedPhysId,
      showComponentZoom,
      activePart,
      isSplitPlanes,
      zoomAnchorPrefix,
    ],
  )

  const constraintWarnings = activeAnatomy.constraints.filter(item => item.severity === 'warning')
  const globalPanelContent = (
    <KvGlobalSettingsPanel
      baseModel={baseModel}
      hisparseEnabled={effectiveHiSparse}
      extraHiSparseDisabledReason={extraHiSparseDisabledReason}
      pdDisabledReason={pdDisabledReason}
      mode={mode}
      config={c}
      pdEnabled={activePdConfig.enabled}
      colocParallel={sanitizedColocParallel}
      colocConstraints={colocParallelConstraints}
      pParallel={sanitizedPParallel}
      pConstraints={pParallelConstraints}
      dParallel={sanitizedDParallel}
      dConstraints={dParallelConstraints}
      hisparseProfile={hisparseProfile}
      indexerPackMode={indexerPackMode}
      mainKvFormat={baseSnap.mainKvFormat}
      disabledMainFormats={activePdConfig.enabled ? pdConstraints.dMainDisabled : colocMainDisabled}
      warnings={constraintWarnings}
      onSwitchBaseModel={switchBaseModel}
      onToggleHisparse={toggleHisparse}
      onTogglePd={togglePdEnabled}
      onPatchColocParallel={patchColocParallel}
      onPatchPParallel={patchPParallel}
      onPatchDParallel={patchDParallel}
      onUpdateInt={updateInt}
      onApplyConstraintFix={change}
      onSelectHisparseProfile={selectHisparseProfile}
      onSelectPackMode={selectPackMode}
      onSelectMainKvFormat={selectGlobalMainKvFormat}
      onSelectDtype={dt => change({ realKvDtype: dt })}
    />
  )

  const { isReleasedStep, overlayArrows } = resolveOverlayState({
    pdEnabled: activePdConfig.enabled,
    walkthroughStep,
    pdWalkthroughFrame,
    pdBridge,
    colocWalkthroughFrame: walkthroughFrame,
  })

  const flowCommon: FlowDiagramCommonProps = {
    zoomPlan,
    snap,
    diagramColumns,
    primaryGroupId,
    isReleasedStep,
    decodeSelectedPhysId,
    decodeSelectedHostId,
    selectedPhysId,
    selectedHostId,
    selectedGroupId,
    hasSelection,
    activeAnatomy,
    showComponentZoom,
    activePart,
    onPickPhys: pickPhys,
    onPickHost: pickHost,
    onPickGroup: pickGroup,
    onSelectKernelBlockSize: setKernelBlockSize,
    onClickSpecTarget: handleClickSpecTarget,
    onClickSplitPart: handleClickSplitPart,
    onSelectZoomPacking: p =>
      activePdConfig.enabled && inspectedSide === 'prefill' ? setPPacking(p) : setComponentPacking(p),
    onTogglePartId: partId => setSelectedPartId(prev => (prev === partId ? null : partId)),
  }

  return (
    <div className={shared.page}>
      <KvFloatingDock
        globalSummary={globalSummary}
        globalPanelContent={globalPanelContent}
        showStepsButton={isFlowVisible}
        walkthroughFrame={activeDockWalkthrough}
        onStepChange={stepWalkthrough}
      />

      <section className={`${shared.card} ${styles.card}`} aria-labelledby="kv-flow-title">
        <KvFlowCardHeader globalSummary={globalSummary} />

        <WalkthroughStepBanner walkthroughFrame={activeDockWalkthrough} />

        <KvFormulaStrip snap={snap} />

        <div className={activePdConfig.enabled ? styles.pdFlowLayout : styles.flowGrid} ref={flowGridRef}>
          <WalkthroughFlowOverlay containerRef={flowGridRef} arrows={overlayArrows} zoomLinks={zoomPlan.edges} />
          {activePdConfig.enabled ? (
            <PdFlowDiagram
              common={flowCommon}
              activePdConfig={activePdConfig}
              pdConstraints={pdConstraints}
              pdBridge={pdBridge}
              pdWalkthroughFrame={pdWalkthroughFrame}
              walkthroughFrame={walkthroughFrame}
              pSnap={pSnap}
              pAnatomy={pAnatomy}
              memoryAnatomy={memoryAnatomy}
              inspectedSide={inspectedSide}
              effectiveSelectedPhysId={effectiveSelectedPhysId}
              groupColorMap={groupColorMap}
              groupShortLabelMap={groupShortLabelMap}
              onSelectPLayout={selectPLayout}
              onSelectPMainFormat={selectPMainKvFormat}
              onSelectPIndexerFormat={selectIndexerFormat}
              onSelectPPacking={setPPacking}
              onSelectPSpec={setPSpecId}
              onSelectDLayout={setKvCacheLayout}
              onSelectDMainFormat={selectMainKvFormat}
              onSelectDIndexerFormat={selectIndexerFormat}
              onSelectDPacking={setComponentPacking}
              onSelectDSpec={setSelectedSpecId}
              onSelectPRankCursor={patch => setPCursor(prev => ({ ...prev, ...patch }))}
              onSelectDRankCursor={patch => setDCursor(prev => ({ ...prev, ...patch }))}
              onApplyConstraintFix={change}
              onPickSideBlock={pickPdSideBlock}
              onSelectTransferMode={transferMode => patchPdConfig({ transferMode })}
              onApplyGuardFix={handleApplyPdFix}
            />
          ) : (
            <ColocatedFlowDiagram
              common={flowCommon}
              mode={mode}
              baseSnap={baseSnap}
              memoryAnatomy={memoryAnatomy}
              walkthroughFrame={walkthroughFrame}
              effectiveSelectedPhysId={effectiveSelectedPhysId}
              isSplitPlanes={isSplitPlanes}
              groupColorMap={groupColorMap}
              groupShortLabelMap={groupShortLabelMap}
              disabledMainFormats={colocMainDisabled}
              disabledIndexerFormats={colocIndexerDisabled}
              onSelectRankCursor={patch => setColocCursor(prev => ({ ...prev, ...patch }))}
              onSelectLayout={setKvCacheLayout}
              onSelectMainKvFormat={selectMainKvFormat}
              onSelectIndexerFormat={selectIndexerFormat}
              onSelectPacking={setComponentPacking}
              onSelectSpec={setSelectedSpecId}
              onApplyConstraintFix={change}
            />
          )}
        </div>
      </section>

      <KvStrideSection
        snap={snap}
        selectedGroupId={selectedGroupId}
        hasSelection={hasSelection}
        onPickGroup={pickGroup}
        onSelectPackMode={selectPackMode}
      />
    </div>
  )
}
