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
} from '../../features/kv-manager/kvConstraints.ts'
import type { ComponentPackingId } from '../../features/kv-manager/kvFormatSpecs.ts'
import { buildKvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import { buildMemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import {
  KV_MODE_DEFAULTS,
  getBaseModelSpec,
  resolveModeFromBaseModel,
  resolvePdSideModes,
  type BaseKvModel,
  type HisparseProfile,
  type IndexerKvFormat,
  type IndexerPackMode,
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
  type PdConfig,
  type PdFixAction,
  type PdInspectedSide,
} from '../../features/kv-manager/kvPdBridge.ts'
import { buildPdWalkthroughFrame } from '../../features/kv-manager/kvPdWalkthrough.ts'
import { buildWalkthroughFrame } from '../../features/kv-manager/kvWalkthrough.ts'
import { buildOpticalZoomPlan } from '../../features/kv-manager/kvZoomContract.ts'
import type { Dispatch, State } from '../../state.ts'
import shared from '../../styles/sharedControls.module.css'
import { type DockWalkthroughView, KvFloatingDock } from './KvFloatingDock.tsx'
import {
  ColocatedFlowDiagram,
  KvFlowCardHeader,
  KvFormulaStrip,
  PdFlowDiagram,
  WalkthroughStepBanner,
  buildGlobalSummary,
  buildZoomRevision,
  dispatchPdFix,
  resolveActivePart,
  resolveOverlayState,
  type FlowDiagramCommonProps,
} from './KvFlowViews.tsx'
import { KvGlobalSettingsPanel } from './KvGlobalSettingsPanel.tsx'
import styles from './KvManagerPage.module.css'
import { KvStrideSection } from './KvStrideSection.tsx'
import { WalkthroughFlowOverlay } from './WalkthroughFlowOverlay.tsx'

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

        <KvFormulaStrip snap={snap} pSnap={activePdConfig.enabled ? pSnap : null} />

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
              pHandlers={{
                onSelectLayout: selectPLayout,
                onSelectMainFormat: selectPMainKvFormat,
                onSelectIndexerFormat: selectIndexerFormat,
                onSelectPacking: setPPacking,
                onSelectSpec: setPSpecId,
                onSelectRankCursor: patch => setPCursor(prev => ({ ...prev, ...patch })),
              }}
              dHandlers={{
                onSelectLayout: setKvCacheLayout,
                onSelectMainFormat: selectMainKvFormat,
                onSelectIndexerFormat: selectIndexerFormat,
                onSelectPacking: setComponentPacking,
                onSelectSpec: setSelectedSpecId,
                onSelectRankCursor: patch => setDCursor(prev => ({ ...prev, ...patch })),
              }}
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
