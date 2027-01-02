import type { KVCacheLayoutName } from '../core/kvCacheLayout.ts'
import {
  INDEXER_FORMAT_SPECS,
  formatByteSize,
  getModeIndexerFormats,
  getModeMainKvFormats,
  type IndexerKvFormat,
  type KvManagerMode,
  type KvManagerSnapshot,
  type MainKvFormat,
} from './kvManagerModel.ts'
import type { MemoryAnatomyView } from './kvMemoryAnatomy.ts'
import {
  resolveDcpIndexerFormatDisabled,
  resolveModeMainFormatDisabled,
  sanitizeModeMainFormat,
  type KvParallelConfig,
} from './kvParallelism.ts'
import type { WalkthroughConnectorArrow } from './kvWalkthrough.ts'

type PdTransferMode = 'pull' | 'push'
export type PdInspectedSide = 'prefill' | 'decode'

export interface PdConfig {
  enabled: boolean
  transferMode: PdTransferMode
  dHiSparse: boolean
  pParallel: KvParallelConfig
  dParallel: KvParallelConfig
}

export const DEFAULT_PD_CONFIG: PdConfig = {
  enabled: false,
  transferMode: 'pull',
  dHiSparse: false,
  pParallel: { tpSize: 4, pcpSize: 1, dcpSize: 4, ppSize: 1 },
  dParallel: { tpSize: 8, pcpSize: 1, dcpSize: 1, ppSize: 1 },
}

export interface PdSideModes {
  pMode: KvManagerMode
  dMode: KvManagerMode
  supportsHiSparse: boolean
  supportsDcp: boolean
  supportsTpSplit: boolean
  dcpIndexerMode: 'replicated' | 'sharded' | null
}

interface PdTransferChannel {
  id: string
  label: string
  pathTag: string
  detail: string
  tip: string
  tone: 'd2h' | 'd2d' | 'transform' | 'local' | 'warn'
}

export type PdFixAction =
  | { kind: 'pd'; patch: Partial<PdConfig> }
  | { kind: 'p_layout'; layout: KVCacheLayoutName }
  | { kind: 'd_layout'; layout: KVCacheLayoutName }
  | { kind: 'sync_main_format' }
  | { kind: 'sync_indexer_format' }
  | { kind: 'both_hnd' }

interface PdGuardError {
  id: string
  errorTitle: string
  detail: string
  sourceRef: string
  fixLabel: string
  fixAction: PdFixAction
}

export interface PdUiConstraints {
  pMainDisabled: Partial<Record<MainKvFormat, string>>
  dMainDisabled: Partial<Record<MainKvFormat, string>>
  pIndexerDisabled: Partial<Record<IndexerKvFormat, string>>
  dIndexerDisabled: Partial<Record<IndexerKvFormat, string>>
  pLayoutDisabled: Partial<Record<KVCacheLayoutName, string>>
  dLayoutDisabled: Partial<Record<KVCacheLayoutName, string>>
  pushDisabledReason: string | null
}

export interface PdBridgeSummary {
  sideModes: PdSideModes
  channels: PdTransferChannel[]
  errors: PdGuardError[]
  arrows: WalkthroughConnectorArrow[]
  bridgeHeadline: string
  pairedPBlockId: number | null
  pairedDBlockId: number | null
  pairedDHostId: number | null
}

export function resolvePdSideModes(mode: KvManagerMode, dHiSparse: boolean): PdSideModes {
  if (mode === 'paged') {
    return {
      pMode: 'paged',
      dMode: 'paged',
      supportsHiSparse: false,
      supportsDcp: false,
      supportsTpSplit: true,
      dcpIndexerMode: null,
    }
  }
  if (mode === 'glm53' || mode === 'glm53_c8_hisparse') {
    return {
      pMode: 'glm53',
      dMode: dHiSparse ? 'glm53_c8_hisparse' : 'glm53',
      supportsHiSparse: true,
      supportsDcp: true,
      supportsTpSplit: false,
      dcpIndexerMode: 'replicated',
    }
  }
  if (mode === 'glm53_flash' || mode === 'hisparse') {
    return {
      pMode: 'glm53_flash',
      dMode: dHiSparse ? 'hisparse' : 'glm53_flash',
      supportsHiSparse: true,
      supportsDcp: true,
      supportsTpSplit: false,
      dcpIndexerMode: 'sharded',
    }
  }
  return {
    pMode: 'kimi_k31',
    dMode: dHiSparse ? 'kimi_k31_hisparse' : 'kimi_k31',
    supportsHiSparse: true,
    supportsDcp: true,
    supportsTpSplit: false,
    dcpIndexerMode: 'sharded',
  }
}

interface KvTransformSpec {
  className: 'BF16ToC8' | 'BF16ToTQ4' | 'C8ToTQ4'
  srcLabel: string
  dstLabel: string
  srcRowBytes: number
  dstRowBytes: number
}

function resolveKvTransform(
  pFormat: MainKvFormat,
  dFormat: MainKvFormat,
  sideModes: PdSideModes,
  dHiSparse: boolean,
): KvTransformSpec | null {
  if (dHiSparse || sideModes.pMode === 'paged' || sideModes.pMode === 'glm53_flash') return null
  if (pFormat === 'bf16' && dFormat === 'c8') {
    return { className: 'BF16ToC8', srcLabel: 'BF16', dstLabel: 'C8', srcRowBytes: 1152, dstRowBytes: 656 }
  }
  if (pFormat === 'bf16' && dFormat === 'tq4') {
    return { className: 'BF16ToTQ4', srcLabel: 'BF16', dstLabel: 'TQ4', srcRowBytes: 1152, dstRowBytes: 386 }
  }
  if (pFormat === 'c8' && dFormat === 'tq4') {
    return { className: 'C8ToTQ4', srcLabel: 'C8', dstLabel: 'TQ4', srcRowBytes: 656, dstRowBytes: 386 }
  }
  return null
}

export function canPdUseMainFormatPair(
  pFormat: MainKvFormat,
  dFormat: MainKvFormat,
  sideModes: PdSideModes,
  dHiSparse: boolean,
): boolean {
  if (pFormat === dFormat) return true
  return resolveKvTransform(pFormat, dFormat, sideModes, dHiSparse) !== null
}

function resolveGqaLayoutConstraints(args: {
  pMainFormat: MainKvFormat
  pLayoutName: KVCacheLayoutName
  pdConfig: PdConfig
}): Pick<PdUiConstraints, 'pLayoutDisabled' | 'dLayoutDisabled'> {
  const { pMainFormat, pLayoutName, pdConfig } = args
  const pLayoutDisabled: Partial<Record<KVCacheLayoutName, string>> = {}
  const dLayoutDisabled: Partial<Record<KVCacheLayoutName, string>> = {}
  const isPaNz = pMainFormat === 'int8_c8' || pMainFormat === 'c8_mxfp'
  if (isPaNz) return { pLayoutDisabled, dLayoutDisabled }

  if (pdConfig.pParallel.tpSize > 1 || pdConfig.dParallel.tpSize > 1) {
    const reason = '多头 NHD 要求 P/D tp_size=1，跨 TP 切头必须用 HND（base_worker.py::_validate_nhd_tp）'
    pLayoutDisabled.LBNHC = reason
    pLayoutDisabled.BLNHC = reason
    dLayoutDisabled.LBNHC = reason
    dLayoutDisabled.BLNHC = reason
    return { pLayoutDisabled, dLayoutDisabled }
  }

  const pIsNhd = pLayoutName === 'LBNHC' || pLayoutName === 'BLNHC'
  if (pIsNhd) {
    const reason = 'tp_size=1 下 P 端为 NHD，Mooncake 要求 D 端同为 NHD（pull_worker.py:1268）'
    dLayoutDisabled.LBHNC = reason
    dLayoutDisabled.BLHNC = reason
  } else {
    const reason = 'tp_size=1 下 P 端为 HND，Mooncake 要求 D 端同为 HND（pull_worker.py:1268）'
    dLayoutDisabled.LBNHC = reason
    dLayoutDisabled.BLNHC = reason
  }
  return { pLayoutDisabled, dLayoutDisabled }
}

function getDMainDisabledReason(sideModes: PdSideModes, dHiSparse: boolean): string {
  if (dHiSparse) return 'HiSparse Host 源池禁用 KVTransform（store_on_host=True，kv_converters.py:34），P/D 必须同格式'
  if (sideModes.pMode === 'paged') return 'GQA 无在线 KVTransform，P/D 必须同格式（请在 P 端切换）'
  if (sideModes.pMode === 'glm53_flash') return 'qk_rope_head_dim=0 不支持 KVTransform（kv_converters.py:34），P/D 必须同格式'
  return 'Mooncake KVTransform 仅支持同格式或 BF16→C8 / BF16→TQ4 / C8→TQ4（kv_converters.py::TRANSFORMS）'
}

function resolveMainFormatConstraints(args: {
  sideModes: PdSideModes
  pdConfig: PdConfig
  dHiSparse: boolean
  pMainFormat: MainKvFormat
}): Pick<PdUiConstraints, 'pMainDisabled' | 'dMainDisabled'> {
  const { sideModes, pdConfig, dHiSparse, pMainFormat } = args
  const pMainDisabled: Partial<Record<MainKvFormat, string>> = {
    ...resolveModeMainFormatDisabled(sideModes.pMode, pdConfig.pParallel.dcpSize),
  }
  const dMainDisabled: Partial<Record<MainKvFormat, string>> = {
    ...resolveModeMainFormatDisabled(sideModes.dMode, pdConfig.dParallel.dcpSize),
  }
  const pMainOpts = getModeMainKvFormats(sideModes.pMode)
  const dMainOpts = getModeMainKvFormats(sideModes.dMode)

  if (dHiSparse) {
    const dAllowed =
      dMainOpts.length === 0
        ? new Set<MainKvFormat>(['c8'])
        : new Set(dMainOpts.map(o => o.id).filter(id => !dMainDisabled[id]))
    for (const opt of pMainOpts) {
      if (!dAllowed.has(opt.id) && !pMainDisabled[opt.id]) {
        pMainDisabled[opt.id] =
          dMainOpts.length === 0
            ? 'D 端 HiSparse 固定 C8 主缓存且禁用 KVTransform（kv_converters.py:34）'
            : `D 端 HiSparse 主缓存不支持 ${opt.label} 且禁用 KVTransform（kv_converters.py:34 / sfa_hisparse.py:252）`
      }
    }
  }

  const dMainReason = getDMainDisabledReason(sideModes, dHiSparse)
  for (const opt of dMainOpts) {
    if (!dMainDisabled[opt.id] && !canPdUseMainFormatPair(pMainFormat, opt.id, sideModes, dHiSparse)) {
      dMainDisabled[opt.id] = dMainReason
    }
  }
  return { pMainDisabled, dMainDisabled }
}

function resolveIndexerFormatConstraints(args: {
  sideModes: PdSideModes
  pdConfig: PdConfig
  pIndexerFormat: IndexerKvFormat | null
}): Pick<PdUiConstraints, 'pIndexerDisabled' | 'dIndexerDisabled'> {
  const { sideModes, pdConfig, pIndexerFormat } = args
  const pIndexerDisabled: Partial<Record<IndexerKvFormat, string>> = {
    ...resolveDcpIndexerFormatDisabled(sideModes.pMode, pdConfig.pParallel.dcpSize),
  }
  const dIndexerDisabled: Partial<Record<IndexerKvFormat, string>> = {
    ...resolveDcpIndexerFormatDisabled(sideModes.dMode, pdConfig.dParallel.dcpSize),
  }
  const pIdxOpts = getModeIndexerFormats(sideModes.pMode)
  const dIdxOpts = getModeIndexerFormats(sideModes.dMode)
  const dIdxAllowed = new Set(dIdxOpts.map(o => o.id))

  for (const opt of pIdxOpts) {
    if (!dIdxAllowed.has(opt.id)) {
      pIndexerDisabled[opt.id] =
        opt.id === 'mxfp4_e8m0'
          ? 'D 端 HiSparse 不支持 MXFP4+E8M0（hisparse/binding.py:289）'
          : 'D 端 HiSparse 仅支持 FP8+FP32 / INT8+FP16（hisparse/layout.py:418）'
    }
  }
  for (const opt of dIdxOpts) {
    if (pIndexerFormat && opt.id !== pIndexerFormat) {
      dIndexerDisabled[opt.id] = 'Indexer 旁路 KVTransform，无在线格式转换（kv_converters.py:30；请在 P 端切换）'
    }
  }
  return { pIndexerDisabled, dIndexerDisabled }
}

export function resolvePdUiConstraints(args: {
  sideModes: PdSideModes
  pdConfig: PdConfig
  pMainFormat: MainKvFormat
  pIndexerFormat: IndexerKvFormat | null
  pLayoutName: KVCacheLayoutName
}): PdUiConstraints {
  const { sideModes, pdConfig, pMainFormat, pIndexerFormat, pLayoutName } = args
  const dHiSparse = sideModes.supportsHiSparse && pdConfig.dHiSparse
  const mainConstraints = resolveMainFormatConstraints({ sideModes, pdConfig, dHiSparse, pMainFormat })
  const indexerConstraints = resolveIndexerFormatConstraints({ sideModes, pdConfig, pIndexerFormat })
  const layoutConstraints =
    sideModes.pMode === 'paged'
      ? resolveGqaLayoutConstraints({ pMainFormat, pLayoutName, pdConfig })
      : { pLayoutDisabled: {}, dLayoutDisabled: {} }
  const pushDisabledReason =
    dHiSparse && pdConfig.dParallel.ppSize > 1
      ? `D 端开启 HiSparse 且 pp_size=${pdConfig.dParallel.ppSize}>1 时不支持 Push，Layerwise HiSparse Push 要求 D 端 PP=1（hisparse_pd.py:1130）`
      : null

  return { ...mainConstraints, ...indexerConstraints, ...layoutConstraints, pushDisabledReason }
}

function normalizePdGqaLayout(layout: KVCacheLayoutName | null, requireHnd: boolean): KVCacheLayoutName | null {
  if (!layout) return requireHnd ? 'LBHNC' : null
  if (requireHnd) {
    if (layout === 'LBNHC') return 'LBHNC'
    if (layout === 'BLNHC') return 'BLHNC'
    return layout
  }
  return layout
}

export function alignLayoutInnerOrder(
  target: KVCacheLayoutName | null,
  reference: KVCacheLayoutName,
): KVCacheLayoutName {
  const refIsNhd = reference === 'LBNHC' || reference === 'BLNHC'
  const base = target ?? 'BLHNC'
  if (refIsNhd) {
    if (base === 'LBHNC') return 'LBNHC'
    if (base === 'BLHNC') return 'BLNHC'
    return base
  }
  if (base === 'LBNHC') return 'LBHNC'
  if (base === 'BLNHC') return 'BLHNC'
  return base
}

export function resolveEffectivePdPrefillInputs(args: {
  sideModes: PdSideModes
  pdConfig: PdConfig
  requestedPMain: MainKvFormat | null
  requestedPIndexer: IndexerKvFormat | null
  requestedPLayout: KVCacheLayoutName | null
}): {
  pMainFormat: MainKvFormat | null
  pIndexerFormat: IndexerKvFormat | null
  pLayout: KVCacheLayoutName | null
} {
  const { sideModes, pdConfig, requestedPMain, requestedPIndexer, requestedPLayout } = args
  if (!pdConfig.enabled) {
    return { pMainFormat: requestedPMain, pIndexerFormat: requestedPIndexer, pLayout: requestedPLayout }
  }
  const dHiSparse = sideModes.supportsHiSparse && pdConfig.dHiSparse
  let pMainFormat = sanitizeModeMainFormat(sideModes.pMode, requestedPMain, pdConfig.pParallel.dcpSize)
  if (dHiSparse) {
    const dDisabled = resolveModeMainFormatDisabled(sideModes.dMode, pdConfig.dParallel.dcpSize)
    const dMainOpts = getModeMainKvFormats(sideModes.dMode)
    const allowedPMain: MainKvFormat[] =
      dMainOpts.length === 0 ? ['c8'] : dMainOpts.map(o => o.id).filter(id => !dDisabled[id])
    if (!pMainFormat || !allowedPMain.includes(pMainFormat)) {
      pMainFormat = allowedPMain.includes('c8') ? 'c8' : (allowedPMain[0] ?? null)
    }
  }

  let pIndexerFormat = requestedPIndexer
  const pDcpIdxDisabled = resolveDcpIndexerFormatDisabled(sideModes.pMode, pdConfig.pParallel.dcpSize)
  const dIdxOpts = getModeIndexerFormats(sideModes.dMode)
  if (pIndexerFormat && pDcpIdxDisabled[pIndexerFormat]) {
    pIndexerFormat = 'fp8_fp32'
  } else if (dIdxOpts.length > 0 && pIndexerFormat && !dIdxOpts.some(o => o.id === pIndexerFormat)) {
    pIndexerFormat = dIdxOpts[0].id
  }

  const isGqaNonNz = sideModes.pMode === 'paged' && pMainFormat !== 'int8_c8' && pMainFormat !== 'c8_mxfp'
  const requireHnd = isGqaNonNz && (pdConfig.pParallel.tpSize > 1 || pdConfig.dParallel.tpSize > 1)
  const pLayout = requireHnd ? normalizePdGqaLayout(requestedPLayout, true) : requestedPLayout

  return { pMainFormat, pIndexerFormat, pLayout }
}

export function resolveEffectivePdDecodeInputs(args: {
  sideModes: PdSideModes
  pdConfig: PdConfig
  pSnap: KvManagerSnapshot
  requestedDMain: MainKvFormat | null
  requestedDIndexer: IndexerKvFormat | null
  requestedDLayout: KVCacheLayoutName | null
  pActiveLayout: KVCacheLayoutName | null
}): {
  dMainFormat: MainKvFormat | null
  dIndexerFormat: IndexerKvFormat | null
  dLayout: KVCacheLayoutName | null
} {
  const { sideModes, pdConfig, pSnap, requestedDMain, requestedDIndexer, requestedDLayout, pActiveLayout } = args
  if (!pdConfig.enabled) {
    return { dMainFormat: requestedDMain, dIndexerFormat: requestedDIndexer, dLayout: requestedDLayout }
  }
  const dHiSparse = sideModes.supportsHiSparse && pdConfig.dHiSparse
  const dMainFormat =
    requestedDMain && canPdUseMainFormatPair(pSnap.mainKvFormat, requestedDMain, sideModes, dHiSparse)
      ? requestedDMain
      : pSnap.mainKvFormat
  const dIndexerFormat = pSnap.indexerFormat

  const isGqaNonNz = sideModes.pMode === 'paged' && pSnap.mainKvFormat !== 'int8_c8' && pSnap.mainKvFormat !== 'c8_mxfp'
  let dLayout = requestedDLayout
  if (isGqaNonNz) {
    if (pdConfig.pParallel.tpSize > 1 || pdConfig.dParallel.tpSize > 1) {
      dLayout = normalizePdGqaLayout(requestedDLayout ?? 'BLHNC', true)
    } else if (pActiveLayout) {
      dLayout = alignLayoutInnerOrder(requestedDLayout, pActiveLayout)
    }
  }
  return { dMainFormat, dIndexerFormat, dLayout }
}

function evaluateGqaPdChannelsAndErrors(args: {
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  pdConfig: PdConfig
}): { channels: PdTransferChannel[]; errors: PdGuardError[]; headline: string } {
  const { pSnap, pAnatomy, dSnap, dAnatomy, pdConfig } = args
  const channels: PdTransferChannel[] = []
  const errors: PdGuardError[] = []
  const opVerb = pdConfig.transferMode === 'push' ? 'WRITE' : 'READ'
  const pLayout = pAnatomy.activeLayout.name
  const dLayout = dAnatomy.activeLayout.name
  const isPaNz = pSnap.mainKvFormat === 'int8_c8' || pSnap.mainKvFormat === 'c8_mxfp'

  if (pSnap.mainKvFormat !== dSnap.mainKvFormat) {
    errors.push({
      id: 'pd-gqa-format-mismatch',
      errorTitle: `GQA 格式不一致（P=${pSnap.mainKvFormat} ≠ D=${dSnap.mainKvFormat}）`,
      detail: 'GQA 无在线 KVTransform，P/D 必须同格式',
      sourceRef: 'mooncake/base_worker.py::_get_transfer_block_layout',
      fixLabel: '同步 D 端格式',
      fixAction: { kind: 'sync_main_format' },
    })
  }

  const pTp = pdConfig.pParallel.tpSize
  const dTp = pdConfig.dParallel.tpSize
  const pPp = pdConfig.pParallel.ppSize
  const dPp = pdConfig.dParallel.ppSize
  const ppTag = pPp !== dPp ? `，PP=${pPp}→${dPp} 跨 Stage 层映射` : ''
  const pHeadsPerRank = pSnap.workerSlice.localKvHeads
  const dHeadsPerRank = dSnap.workerSlice.localKvHeads

  if (isPaNz) {
    const isInt8 = pSnap.mainKvFormat === 'int8_c8'
    channels.push({
      id: 'gqa-panz-d2d',
      label: isInt8 ? 'GQA PA_NZ (K, K_descale, V)' : 'GQA PA_NZ (K, K_scale, V, V_scale)',
      pathTag: `Mooncake D2D ${opVerb} 按头切段`,
      detail:
        `Mooncake 桥接 ${pLayout} → ${dLayout}，内层 5D/6D 固定 H 外层按 tp_size=${pTp}(${pHeadsPerRank}头/rank) → tp_size=${dTp}(${dHeadsPerRank}头/rank) 切头` +
        (isInt8 ? '，K_descale 锁 HND' : '') +
        ppTag,
      tip:
        'mooncake/base_worker.py::_get_transfer_block_layout (len(shape) > 3)：\n' +
        `外层 ${pLayout} ↔ ${dLayout} 由 Mooncake 按 block_stride 映射，内层 PA_NZ 首维固定 num_kv_heads，直接按 head_len 切段`,
      tone: 'd2d',
    })
    return {
      channels,
      errors,
      headline: `PA_NZ: ${pLayout} (tp_size=${pTp}) → ${dLayout} (tp_size=${dTp})`,
    }
  }

  const pNhd = pAnatomy.activeLayout.innerOrderTag === 'NHD'
  const dNhd = dAnatomy.activeLayout.innerOrderTag === 'NHD'
  if ((pNhd || dNhd) && (pTp !== 1 || dTp !== 1)) {
    errors.push({
      id: 'pd-nhd-tp-error',
      errorTitle: 'ValueError: Multi-head NHD requires P/D TP=1; unequal TP requires HND pages',
      detail: `当前 P tp_size=${pTp} (${pLayout}), D tp_size=${dTp} (${dLayout})，跨 TP 切头必须用 HND`,
      sourceRef: 'mooncake/base_worker.py::_validate_nhd_tp',
      fixLabel: '切两端为 HND',
      fixAction: { kind: 'both_hnd' },
    })
  } else if ((pNhd || dNhd) && pNhd !== dNhd) {
    errors.push({
      id: 'pd-nhd-mismatch-error',
      errorTitle: 'ValueError: Ordinary Mooncake NHD transfer requires matching P/D layouts',
      detail: `tp_size=1 下 P (${pLayout}) 与 D (${dLayout}) 必须同为 NHD 或同为 HND`,
      sourceRef: 'mooncake/push_worker.py:954 / pull_worker.py:1268',
      fixLabel: '切两端为 HND',
      fixAction: { kind: 'both_hnd' },
    })
  }

  const isWholeNhd = pTp === 1 && dTp === 1 && pNhd && dNhd
  const sameOuter = pLayout === dLayout
  channels.push({
    id: 'gqa-dense-d2d',
    label: isWholeNhd ? 'GQA KV (NHD)' : 'GQA KV (HND)',
    pathTag: isWholeNhd ? `Mooncake D2D ${opVerb} 整页直传` : `Mooncake D2D ${opVerb} 按头切段`,
    detail: isWholeNhd
      ? `无格式/切头转换；Mooncake ${sameOuter ? '同布局直传' : `按 block_stride 映射 ${pLayout} → ${dLayout}`}${ppTag}`
      : `Mooncake (_get_head_interval) 桥接 ${pLayout} → ${dLayout}，tp_size=${pTp}(${pHeadsPerRank}头/rank) → tp_size=${dTp}(${dHeadsPerRank}头/rank)${ppTag}`,
    tip:
      'mooncake/pull_worker.py::_get_head_interval：\n' +
      (isWholeNhd
        ? 'tp_size=1 且同为 NHD 时 whole=True 整页搬运，不切头'
        : 'HND 下每个 head 字节连续，Mooncake 直接计算 head_len = block_len / H_local 单次 RDMA 切头'),
    tone: errors.length > 0 ? 'warn' : 'd2d',
  })

  return {
    channels,
    errors,
    headline: `GQA: ${pLayout} (tp_size=${pTp}) → ${dLayout} (tp_size=${dTp})`,
  }
}

function buildHisparseIndexerChannel(args: {
  pAnatomy: MemoryAnatomyView
  dAnatomy: MemoryAnatomyView
  sideModes: PdSideModes
  pdConfig: PdConfig
  opVerb: string
}): PdTransferChannel {
  const { pAnatomy, dAnatomy, sideModes, pdConfig, opVerb } = args
  const pLayout = pAnatomy.activeLayout.name
  const dLayout = dAnatomy.activeLayout.name
  const pDcp = pdConfig.pParallel.dcpSize
  const dDcp = pdConfig.dParallel.dcpSize
  const pPp = pdConfig.pParallel.ppSize
  const dPp = pdConfig.dParallel.ppSize
  const idxTransforms: string[] = []
  if (pLayout !== dLayout) idxTransforms.push(`${pLayout} → ${dLayout} 步长映射`)
  if (pDcp > 1) {
    idxTransforms.push(
      sideModes.dcpIndexerMode === 'replicated'
        ? `remote_scale=${pDcp} → local_scale=${dDcp}`
        : `汇聚 dcp_size=${pDcp}`,
    )
  }
  if (pPp !== dPp) idxTransforms.push(`PP=${pPp}→${dPp} 跨 Stage 映射`)
  const pIdxSplit = pAnatomy.specViews.find(v => v.id.includes('indexer') || v.id === 'flash-kpool')?.contiguousComponents
  if (pIdxSplit) idxTransforms.push('双描述符分平面 → 页内合装')

  return {
    id: 'hisparse-idx-d2d',
    label: 'Indexer → D 端 HBM',
    pathTag: `Mooncake D2D ${opVerb}`,
    detail:
      idxTransforms.length > 0
        ? `无 dtype 转换；Mooncake 负责 ${idxTransforms.join('，')}`
        : '无格式转换；Mooncake 1:1 裸传至 D 端 HBM',
    tip:
      `hisparse_pd.py::_physical_indexer_pages & base_worker.py:741\n` +
      `P stride=${formatByteSize(pAnatomy.layoutBlockStrideBytes)} ↔ D BLHNC stride=${formatByteSize(dAnatomy.layoutBlockStrideBytes)}`,
    tone: 'd2d',
  }
}

function collectHisparseErrors(pSnap: KvManagerSnapshot, dSnap: KvManagerSnapshot): PdGuardError[] {
  const errors: PdGuardError[] = []
  if (pSnap.mainKvFormat !== dSnap.mainKvFormat) {
    errors.push({
      id: 'pd-hisparse-format-mismatch',
      errorTitle: `HiSparse 主缓存格式不一致（P=${pSnap.mainKvFormat} ≠ D=${dSnap.mainKvFormat}）`,
      detail: 'store_on_host=True 禁用 KVTransform，P/D 必须同格式',
      sourceRef: 'mooncake/transform/kv_converters.py:34',
      fixLabel: '同步 P/D 主格式',
      fixAction: { kind: 'sync_main_format' },
    })
  }
  if (pSnap.indexerFormat && dSnap.indexerFormat && pSnap.indexerFormat !== dSnap.indexerFormat) {
    errors.push({
      id: 'pd-idx-format-mismatch',
      errorTitle: `Indexer 格式不一致（P=${INDEXER_FORMAT_SPECS[pSnap.indexerFormat].label} ≠ D=${INDEXER_FORMAT_SPECS[dSnap.indexerFormat].label}）`,
      detail: 'Indexer 旁路 KVTransform，P/D 必须同格式',
      sourceRef: 'mooncake/transform/kv_converters.py:30',
      fixLabel: '同步 P/D Indexer 格式',
      fixAction: { kind: 'sync_indexer_format' },
    })
  }
  return errors
}

function evaluateMlaHisparseChannels(args: {
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  sideModes: PdSideModes
  pdConfig: PdConfig
}): { channels: PdTransferChannel[]; errors: PdGuardError[]; headline: string } {
  const { pSnap, pAnatomy, dSnap, dAnatomy, sideModes, pdConfig } = args
  const channels: PdTransferChannel[] = []
  const errors = collectHisparseErrors(pSnap, dSnap)
  const opVerb = pdConfig.transferMode === 'push' ? 'WRITE' : 'READ'
  const pLayout = pAnatomy.activeLayout.name
  const dLayout = dAnatomy.activeLayout.name
  const isComponentMajorP = pSnap.mainKvFormat === 'bf16' || pSnap.mainKvFormat === 'hif8'
  const hasKda = dSnap.deviceColumns.some(c => c.id.startsWith('kda-state'))
  const hasCompress = sideModes.pMode === 'glm53_flash'
  const pDcp = pdConfig.pParallel.dcpSize
  const dDcp = pdConfig.dParallel.dcpSize
  const pPp = pdConfig.pParallel.ppSize
  const dPp = pdConfig.dParallel.ppSize
  const dcpPart = pDcp > 1 ? (dDcp > 1 && dDcp !== pDcp ? `重分片 dcp_size=${pDcp}→${dDcp}` : `汇聚 dcp_size=${pDcp}`) : '直写'
  const ppTag = pPp !== dPp ? `，PP=${pPp}→${dPp} 跨 Stage 映射` : ''
  const truncateReason =
    hasCompress || hasKda
      ? `need_truncate=True（由 ${hasCompress && hasKda ? 'compress_ratios + MambaSpec' : hasCompress ? 'compress_ratios' : 'MambaSpec'} 内部推导，mooncake_connector.py:1813）`
      : 'need_truncate=False（无 MambaSpec / compress_ratios；Host 内部置 include_last_prompt_token=True 保证尾块必传）'

  channels.push({
    id: 'hisparse-main-d2h',
    label: 'Main MLA → D 端 Host DRAM',
    pathTag: isComponentMajorP ? `Mooncake D2H ${opVerb} + HiSparse CPU 重排` : `Mooncake D2H ${opVerb}`,
    detail: isComponentMajorP
      ? `Mooncake ${dcpPart} ${pLayout} → Host LBNHC（TP rank 0 导入${ppTag}）；HiSparse (_reorder_host_pages) CPU 重排 [NoPE|RoPE] → 逐 token`
      : `无 dtype/重排转换；Mooncake ${dcpPart} ${pLayout} → Host LBNHC（TP rank 0 导入${ppTag}）`,
    tip:
      'hisparse_pd.py::_HiSparsePullThread / _reorder_host_pages\n' +
      'hisparse_shared_host_pool=True（MemFabric PD 由 uses_shared_memfabric_host_pool 自动推导，仅 TP rank 0 导入）\n' +
      truncateReason,
    tone: 'd2h',
  })

  channels.push(buildHisparseIndexerChannel({ pAnatomy, dAnatomy, sideModes, pdConfig, opVerb }))

  channels.push({
    id: 'hisparse-res-hot',
    label: 'D 端 Resident / Hot',
    pathTag: 'HiSparse 本地 H2D（跨机 0 B）',
    detail: '不走 Mooncake（enable_kv_transfer=False）；HiSparse (hisparse_gather_compact) 本地从 Host 换入 Top-K',
    tip: 'vllm/v1/hisparse/layout.py:298：Resident / Hot 均设 enable_kv_transfer=False',
    tone: 'local',
  })

  if (hasKda) {
    channels.push({
      id: 'hisparse-kda-d2d',
      label: 'KDA 状态 → D 端 HBM',
      pathTag: `Mooncake D2D ${opVerb}`,
      detail: 'Mooncake (_append_mamba_transfer_addresses) 跨机直传状态块至 BLHNC',
      tip: 'mooncake/base_worker.py::_append_mamba_transfer_addresses',
      tone: 'd2d',
    })
  }

  return {
    channels,
    errors,
    headline: `P ${pLayout}${pDcp > 1 ? ` (dcp_size=${pDcp})` : ''} → D HiSparse (Host LBNHC + HBM ${dLayout})`,
  }
}

function evaluateStandardIndexerChannel(args: {
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  opVerb: string
  hasTransform: boolean
}): { channel?: PdTransferChannel; error?: PdGuardError } {
  const { pSnap, pAnatomy, dSnap, dAnatomy, opVerb, hasTransform } = args
  if (!pSnap.indexerFormat || !dSnap.indexerFormat) return {}
  if (pSnap.indexerFormat !== dSnap.indexerFormat) {
    return {
      error: {
        id: 'pd-idx-format-mismatch',
        errorTitle: `Indexer 格式不一致（P=${INDEXER_FORMAT_SPECS[pSnap.indexerFormat].label} ≠ D=${INDEXER_FORMAT_SPECS[dSnap.indexerFormat].label}）`,
        detail: 'Indexer 旁路 KVTransform，P/D 必须同格式',
        sourceRef: 'mooncake/transform/kv_converters.py:30',
        fixLabel: '同步 P/D Indexer 格式',
        fixAction: { kind: 'sync_indexer_format' },
      },
    }
  }
  const pIdx = pAnatomy.specViews.find(v => v.id.includes('indexer') || v.id === 'flash-kpool')
  const dIdx = dAnatomy.specViews.find(v => v.id.includes('indexer') || v.id === 'flash-kpool')
  const crossPlanar = Boolean(pIdx && dIdx && pIdx.contiguousComponents !== dIdx.contiguousComponents)
  const pLayout = pAnatomy.activeLayout.name
  const dLayout = dAnatomy.activeLayout.name
  const bridgeOps: string[] = []
  if (pLayout !== dLayout) bridgeOps.push(`${pLayout} → ${dLayout} 步长映射`)
  if (crossPlanar) {
    bridgeOps.push(pIdx?.contiguousComponents ? '分平面 → 页内合装' : '页内合装 → 分平面')
  }
  return {
    channel: {
      id: 'mla-idx-d2d',
      label: `Indexer (${INDEXER_FORMAT_SPECS[pSnap.indexerFormat].label})`,
      pathTag: hasTransform ? 'Mooncake D2D 透传（旁路转码）' : `Mooncake D2D ${opVerb}`,
      detail:
        bridgeOps.length > 0
          ? `无 dtype 转换；Mooncake 双描述符桥接 ${bridgeOps.join('，')}`
          : '无格式转换；Mooncake 双描述符（Key / Scale 独立地址）直传',
      tip: 'mooncake/base_worker.py:741 & kv_converters.py:30：Indexer 不进 TransformExecutor，Key / Scale 始终分两个描述符上报',
      tone: 'd2d',
    },
  }
}

function evaluateMlaStandardPdChannels(args: {
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  sideModes: PdSideModes
  pdConfig: PdConfig
}): { channels: PdTransferChannel[]; errors: PdGuardError[]; headline: string } {
  const { pSnap, pAnatomy, dSnap, dAnatomy, sideModes, pdConfig } = args
  const channels: PdTransferChannel[] = []
  const errors: PdGuardError[] = []
  const opVerb = pdConfig.transferMode === 'push' ? 'WRITE' : 'READ'
  const pLayout = pAnatomy.activeLayout.name
  const dLayout = dAnatomy.activeLayout.name

  const transform = resolveKvTransform(pSnap.mainKvFormat, dSnap.mainKvFormat, sideModes, false)
  if (transform) {
    const execWhere = pdConfig.transferMode === 'push' ? 'P 端转码后 WRITE' : 'D 端 READ 后转码'
    channels.push({
      id: 'mla-kv-transform',
      label: `Main MLA (${transform.srcLabel} → ${transform.dstLabel})`,
      pathTag: `Mooncake KVTransform (${transform.className})`,
      detail: `Mooncake TransformExecutor（${execWhere}）：${transform.srcRowBytes} B → ${transform.dstRowBytes} B，${pLayout} → ${dLayout}`,
      tip:
        `mooncake/transform/kv_converters.py::${transform.className} & executor.py::TransformExecutor\n` +
        `2 × 2 MiB 双缓冲 staging 与 RDMA 流水线重叠，带宽压缩 ${(100 * (1 - transform.dstRowBytes / transform.srcRowBytes)).toFixed(1)}%`,
      tone: 'transform',
    })
  } else if (pSnap.mainKvFormat !== dSnap.mainKvFormat) {
    errors.push({
      id: 'pd-mla-format-mismatch',
      errorTitle: `不支持的 P→D 格式组合（${pSnap.mainKvFormat} → ${dSnap.mainKvFormat}）`,
      detail: 'Mooncake KVTransform 仅支持 BF16→C8 / BF16→TQ4 / C8→TQ4',
      sourceRef: 'mooncake/transform/kv_converters.py::TRANSFORMS',
      fixLabel: '同步 D 端格式',
      fixAction: { kind: 'sync_main_format' },
    })
  } else {
    const ops: string[] = []
    const pDcp = pdConfig.pParallel.dcpSize
    const dDcp = pdConfig.dParallel.dcpSize
    const pPp = pdConfig.pParallel.ppSize
    const dPp = pdConfig.dParallel.ppSize
    if (pDcp !== dDcp) ops.push(`重分片 dcp_size=${pDcp}→${dDcp}`)
    else if (pDcp > 1) ops.push(`对等 dcp_size=${pDcp} 直传`)
    if (pPp !== dPp) ops.push(`PP=${pPp}→${dPp} 跨 Stage 层映射`)
    if (pLayout !== dLayout) ops.push(`${pLayout} → ${dLayout} 步长映射`)
    channels.push({
      id: 'mla-raw-d2d',
      label: 'Main MLA (H=1)',
      pathTag: `Mooncake D2D ${opVerb}`,
      detail:
        ops.length > 0
          ? `无 dtype 转换；Mooncake 负责 ${ops.join('，')}`
          : '无格式转换；Mooncake 同布局裸传（MLA H=1，NHD/HND 等价）',
      tip: 'mooncake/connector.py:121：MLA 无独立 KV 头维，NHD/HND 字节序等价，外层 L/B 差异由 block_stride 屏蔽',
      tone: 'd2d',
    })
  }

  const idxRes = evaluateStandardIndexerChannel({
    pSnap,
    pAnatomy,
    dSnap,
    dAnatomy,
    opVerb,
    hasTransform: transform !== null,
  })
  if (idxRes.error) errors.push(idxRes.error)
  if (idxRes.channel) channels.push(idxRes.channel)

  return {
    channels,
    errors,
    headline: transform
      ? `Mooncake ${transform.className} (${pdConfig.transferMode.toUpperCase()}): ${pLayout} → ${dLayout}`
      : `MLA: ${pLayout} → ${dLayout}`,
  }
}

function resolvePairedBlockIds(args: {
  pSnap: KvManagerSnapshot
  dSnap: KvManagerSnapshot
  inspectedSide: PdInspectedSide
  selectedPhysId: number | null
  dHiSparse: boolean
}): { pairedPBlockId: number | null; pairedDBlockId: number | null; pairedDHostId: number | null } {
  const { pSnap, dSnap, inspectedSide, selectedPhysId, dHiSparse } = args
  if (selectedPhysId === null) return { pairedPBlockId: null, pairedDBlockId: null, pairedDHostId: null }

  const pPrimary = pSnap.deviceColumns.find(c => !c.isTailGroup)?.id
  const dPrimary = dSnap.deviceColumns.find(c => !c.isTailGroup)?.id
  const pEntries = pPrimary ? (pSnap.requests[0]?.tables[pPrimary] ?? []) : []
  const dEntries = dPrimary ? (dSnap.requests[0]?.tables[dPrimary] ?? []) : []

  if (inspectedSide === 'prefill') {
    const idx = pEntries.findIndex(e => e.physicalBlockId === selectedPhysId)
    const matchedD = (idx >= 0 ? dEntries[idx] : dEntries[0]) ?? null
    const dHostId = dHiSparse
      ? (matchedD?.hostBlockId ?? dSnap.hostBlocks.find(b => b.state !== 'null')?.blockId ?? null)
      : null
    return {
      pairedPBlockId: selectedPhysId,
      pairedDBlockId: matchedD?.physicalBlockId ?? null,
      pairedDHostId: dHostId,
    }
  }

  const idx = dEntries.findIndex(e => e.physicalBlockId === selectedPhysId)
  const matchedP = (idx >= 0 ? pEntries[idx] : pEntries[0]) ?? null
  const matchedD = idx >= 0 ? dEntries[idx] : null
  return {
    pairedPBlockId: matchedP?.physicalBlockId ?? null,
    pairedDBlockId: selectedPhysId,
    pairedDHostId: dHiSparse ? (matchedD?.hostBlockId ?? null) : null,
  }
}

export function buildPdTransferBridge(args: {
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  sideModes: PdSideModes
  pdConfig: PdConfig
  inspectedSide: PdInspectedSide
  selectedPhysId: number | null
}): PdBridgeSummary {
  const { pSnap, pAnatomy, dSnap, dAnatomy, sideModes, pdConfig, inspectedSide, selectedPhysId } = args

  const evaluated =
    sideModes.pMode === 'paged'
      ? evaluateGqaPdChannelsAndErrors({ pSnap, pAnatomy, dSnap, dAnatomy, pdConfig })
      : sideModes.supportsHiSparse && pdConfig.dHiSparse
        ? evaluateMlaHisparseChannels({ pSnap, pAnatomy, dSnap, dAnatomy, sideModes, pdConfig })
        : evaluateMlaStandardPdChannels({ pSnap, pAnatomy, dSnap, dAnatomy, sideModes, pdConfig })

  const { pairedPBlockId, pairedDBlockId, pairedDHostId } = resolvePairedBlockIds({
    pSnap,
    dSnap,
    inspectedSide,
    selectedPhysId,
    dHiSparse: sideModes.supportsHiSparse && pdConfig.dHiSparse,
  })

  const arrows: WalkthroughConnectorArrow[] = []
  if (pairedPBlockId !== null && evaluated.errors.length === 0) {
    if (pairedDHostId !== null) {
      arrows.push({
        id: `pd-arrow-host-${pairedPBlockId}-${pairedDHostId}`,
        fromAnchor: `p-slab-${pairedPBlockId}`,
        toAnchor: `d-host-${pairedDHostId}`,
        fromSide: 'right',
        toSide: 'left',
        label: `Mooncake D2H`,
        color: '#1a5b94',
        curveStyle: 'cross_col',
        labelDy: -14,
      })
    }
    if (pairedDBlockId !== null) {
      const first = evaluated.channels[0]
      const targetLabel =
        pairedDHostId !== null
          ? 'Mooncake Indexer D2D'
          : first?.id === 'mla-kv-transform'
            ? first.pathTag.replace('Mooncake KVTransform ', '')
            : 'Mooncake D2D'
      arrows.push({
        id: `pd-arrow-hbm-${pairedPBlockId}-${pairedDBlockId}`,
        fromAnchor: `p-slab-${pairedPBlockId}`,
        toAnchor: `slab-${pairedDBlockId}`,
        fromSide: 'right',
        toSide: 'left',
        label: targetLabel,
        color: first?.tone === 'transform' ? '#b26219' : '#2d62c6',
        curveStyle: 'cross_col',
        labelDy: pairedDHostId !== null ? 14 : 0,
      })
    }
  }

  return {
    sideModes,
    channels: evaluated.channels,
    errors: evaluated.errors,
    arrows,
    bridgeHeadline: evaluated.headline,
    pairedPBlockId,
    pairedDBlockId,
    pairedDHostId,
  }
}
