import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import type { KVCacheLayoutName } from '../core/kvCacheLayout.ts'
import { limits, type Config } from '../core/layout.ts'
import {
  buildPagedFormatAlignmentPatch,
  type ComponentPackingId,
  type KvConstraintFixPatch,
  type KvConstraintItem,
} from '../features/kvFormatSpecs.ts'
import {
  INDEXER_FORMAT_SPECS,
  KV_MODE_DEFAULTS,
  PR_28665_URL,
  buildKvManagerSnapshot,
  getModeMainKvFormats,
  type HisparseProfile,
  type IndexerKvFormat,
  type IndexerPackMode,
  type KvManagerMode,
  type KvManagerSnapshot,
  type MainKvFormat,
} from '../features/kvManagerModel.ts'
import { buildMemoryAnatomyView } from '../features/kvMemoryAnatomy.ts'
import {
  DEFAULT_PD_CONFIG,
  alignLayoutInnerOrder,
  buildPdTransferBridge,
  canPdUseMainFormatPair,
  getDcpRankForLogicalBlock,
  resolveEffectivePdDecodeInputs,
  resolveEffectivePdPrefillInputs,
  resolvePdSideModes,
  resolvePdUiConstraints,
  type PdBridgeSummary,
  type PdConfig,
  type PdFixAction,
  type PdInspectedSide,
} from '../features/kvPdBridge.ts'
import { buildPdWalkthroughFrame } from '../features/kvPdWalkthrough.ts'
import { buildWalkthroughFrame } from '../features/kvWalkthrough.ts'
import { buildOpticalZoomPlan } from '../features/kvZoomContract.ts'
import type { Dispatch, State } from '../state.ts'
import { ComponentZoomBox } from './ComponentZoomBox.tsx'
import { FormulaTip } from './FormulaTip.tsx'
import { type DockWalkthroughView, KvFloatingDock } from './KvFloatingDock.tsx'
import { GlobalArchControls, PdCoordinatorBox } from './KvPdControls.tsx'
import { KvPdPoolColumn, KvPoolColumn } from './KvPoolColumn.tsx'
import { KvStrideSection } from './KvStrideSection.tsx'
import { PartDetailZoomBox } from './PartDetailZoomBox.tsx'
import { SlabZoomBox } from './SlabZoomBox.tsx'
import { WalkthroughFlowOverlay } from './WalkthroughFlowOverlay.tsx'
import shared from '../styles/sharedControls.module.css'
import styles from './KvManagerPage.module.css'

type BaseKvModel = 'paged' | 'glm53' | 'glm53_flash' | 'kimi_k31'

const BASE_MODELS: readonly { id: BaseKvModel; label: string; supportsHiSparse: boolean }[] = [
  { id: 'paged', label: 'Qwen3-8B (GQA)', supportsHiSparse: false },
  { id: 'glm53', label: 'GLM-5.3', supportsHiSparse: true },
  { id: 'glm53_flash', label: 'GLM-5.3-Flash', supportsHiSparse: true },
  { id: 'kimi_k31', label: 'Kimi K3.1', supportsHiSparse: true },
]

function resolveModeFromBaseModel(baseModel: BaseKvModel, hisparseEnabled: boolean): KvManagerMode {
  if (!hisparseEnabled || baseModel === 'paged') return baseModel
  if (baseModel === 'glm53') return 'glm53_c8_hisparse'
  if (baseModel === 'glm53_flash') return 'hisparse'
  return 'kimi_k31_hisparse'
}

function resolveGlobalPanelMetrics(baseModel: BaseKvModel, hisparseEnabled: boolean, mainKvFormat: MainKvFormat) {
  const isPaged = baseModel === 'paged'
  return {
    usesKda: baseModel === 'glm53_flash' || baseModel === 'kimi_k31',
    usesKpoolRatio: baseModel === 'glm53_flash',
    usesIndexerCount: baseModel === 'glm53' || baseModel === 'kimi_k31',
    minIndexerLayers: hisparseEnabled && (baseModel === 'glm53' || baseModel === 'kimi_k31') ? 1 : 0,
    blockSizeStep: isPaged && mainKvFormat === 'c8_mxfp' ? 512 : isPaged && mainKvFormat === 'int8_c8' ? 128 : 16,
    headDimStep: isPaged && mainKvFormat === 'c8_mxfp' ? 64 : 32,
  }
}

function GlobalSettingsPanel({
  baseModel,
  hisparseEnabled,
  mode,
  config,
  pdConfig,
  pdBridge,
  hisparseProfile,
  indexerPackMode,
  mainKvFormat,
  warnings,
  onSwitchBaseModel,
  onToggleHisparse,
  onTogglePd,
  onPatchPd,
  onUpdateInt,
  onApplyConstraintFix,
  onSelectHisparseProfile,
  onSelectPackMode,
  onSelectMainKvFormat,
  onSelectDtype,
}: {
  baseModel: BaseKvModel
  hisparseEnabled: boolean
  mode: KvManagerMode
  config: Config
  pdConfig: PdConfig
  pdBridge: PdBridgeSummary
  hisparseProfile: HisparseProfile
  indexerPackMode: IndexerPackMode
  mainKvFormat: MainKvFormat
  warnings: readonly KvConstraintItem[]
  onSwitchBaseModel: (next: BaseKvModel) => void
  onToggleHisparse: (next: boolean) => void
  onTogglePd: (next: boolean) => void
  onPatchPd: (patch: Partial<PdConfig>) => void
  onUpdateInt: (key: keyof Config, min: number, max: number, raw: number) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onSelectHisparseProfile: (next: HisparseProfile) => void
  onSelectPackMode: (next: IndexerPackMode) => void
  onSelectMainKvFormat: (next: MainKvFormat) => void
  onSelectDtype: (next: 'bf16' | 'fp8') => void
}) {
  const modelMeta = BASE_MODELS.find(m => m.id === baseModel) ?? BASE_MODELS[1]
  const { usesKda, usesKpoolRatio, usesIndexerCount, minIndexerLayers, blockSizeStep, headDimStep } =
    resolveGlobalPanelMetrics(baseModel, hisparseEnabled, mainKvFormat)
  const modeFormatOptions = getModeMainKvFormats(mode)
  const profileChoices =
    mode === 'kimi_k31_hisparse'
      ? ([
          ['fp8_950dt', 'A5 FP8'],
          ['int8_a3', 'A3 INT8'],
        ] as const)
      : ([
          ['fp8_950dt', '950DT FP8'],
          ['int8_a3', 'A3 INT8'],
        ] as const)

  return (
    <>
      <div className={shared.segSwitch} role="radiogroup" aria-label="模型架构">
        {BASE_MODELS.map(m => (
          <label key={m.id}>
            <input
              type="radio"
              name="kv-mgr-mode"
              checked={baseModel === m.id}
              onChange={() => onSwitchBaseModel(m.id)}
            />
            <span>{m.label}</span>
          </label>
        ))}
      </div>

      <GlobalArchControls
        modelKey={baseModel}
        modelLabel={modelMeta.label}
        supportsHiSparse={modelMeta.supportsHiSparse}
        hisparseEnabled={hisparseEnabled}
        pdConfig={pdConfig}
        bridge={pdBridge}
        onToggleHisparse={onToggleHisparse}
        onTogglePd={onTogglePd}
        onPatchPd={onPatchPd}
      />

      <div className={shared.paramRow}>
        <label className={shared.numField}>
          <code>num_tokens</code>
          <input
            type="number"
            className={shared.inputWide}
            min={64}
            max={limits.realContextLen}
            step={1024}
            value={config.realContextLen}
            onChange={e => onUpdateInt('realContextLen', 64, limits.realContextLen, e.target.valueAsNumber)}
          />
        </label>
        <label className={shared.numField}>
          <code>block_size</code>
          <input
            type="number"
            className={shared.inputMid}
            min={16}
            max={limits.realBlockSize}
            step={blockSizeStep}
            value={config.realBlockSize}
            onChange={e => onUpdateInt('realBlockSize', 16, limits.realBlockSize, e.target.valueAsNumber)}
          />
          <span className={shared.unitTag}>tokens</span>
        </label>
        <label className={shared.numField}>
          <code>num_attention_layers</code>
          <input
            type="number"
            min={1}
            max={limits.realAttnLayers}
            value={config.realAttnLayers}
            onChange={e => onUpdateInt('realAttnLayers', 1, limits.realAttnLayers, e.target.valueAsNumber)}
          />
        </label>
        {usesIndexerCount && (
          <label className={shared.numField}>
            <code>num_indexer_layers</code>
            <input
              type="number"
              min={minIndexerLayers}
              max={config.realAttnLayers}
              value={Math.max(minIndexerLayers, Math.min(config.realIndexerLayers, config.realAttnLayers))}
              onChange={e =>
                onUpdateInt('realIndexerLayers', minIndexerLayers, config.realAttnLayers, e.target.valueAsNumber)
              }
            />
          </label>
        )}
        {mode === 'paged' && (
          <>
            <label className={shared.numField}>
              <code>num_kv_heads</code>
              <input
                type="number"
                min={1}
                max={limits.realGqaKvHeads}
                value={config.realGqaKvHeads}
                onChange={e => onUpdateInt('realGqaKvHeads', 1, limits.realGqaKvHeads, e.target.valueAsNumber)}
              />
            </label>
            <label className={shared.numField}>
              <code>head_size</code>
              <input
                type="number"
                min={32}
                max={limits.realHeadDim}
                step={headDimStep}
                value={config.realHeadDim}
                onChange={e => onUpdateInt('realHeadDim', 32, limits.realHeadDim, e.target.valueAsNumber)}
              />
            </label>
          </>
        )}
        {usesKda && (
          <>
            <label className={shared.numField}>
              <code>num_kda_layers</code>
              <input
                type="number"
                min={0}
                max={limits.realKdaLayers}
                value={config.realKdaLayers}
                onChange={e => onUpdateInt('realKdaLayers', 0, limits.realKdaLayers, e.target.valueAsNumber)}
              />
            </label>
            <label className={shared.numField}>
              <code>num_heads</code>
              <input
                type="number"
                min={2}
                max={limits.realQHeads}
                step={2}
                value={config.realQHeads}
                onChange={e => onUpdateInt('realQHeads', 2, limits.realQHeads, e.target.valueAsNumber)}
              />
            </label>
            <label className={shared.numField}>
              <code>tp_size</code>
              <input
                type="number"
                className={shared.inputNarrow}
                min={1}
                max={limits.realTpSize}
                value={config.realTpSize}
                onChange={e => onUpdateInt('realTpSize', 1, limits.realTpSize, e.target.valueAsNumber)}
              />
            </label>
            <label className={shared.numField}>
              <code>head_size</code>
              <input
                type="number"
                min={32}
                max={limits.realHeadDim}
                step={headDimStep}
                value={config.realHeadDim}
                onChange={e => onUpdateInt('realHeadDim', 32, limits.realHeadDim, e.target.valueAsNumber)}
              />
            </label>
            {usesKpoolRatio && (
              <label className={shared.numField}>
                <code>tokens_per_state</code>
                <input
                  type="number"
                  className={shared.inputNarrow}
                  min={2}
                  max={limits.csaCompressRatio}
                  value={config.csaCompressRatio}
                  onChange={e => onUpdateInt('csaCompressRatio', 2, limits.csaCompressRatio, e.target.valueAsNumber)}
                />
              </label>
            )}
          </>
        )}
        {mode === 'hisparse' || mode === 'kimi_k31_hisparse' ? (
          <>
            <div className={`${shared.segSwitch} ${shared.segSwitchCompact}`} role="radiogroup" aria-label="HiSparse 硬件精度配置">
              {profileChoices.map(([id, label]) => (
                <label key={id}>
                  <input
                    type="radio"
                    name="kv-mgr-hisparse-profile"
                    checked={hisparseProfile === id}
                    onChange={() => onSelectHisparseProfile(id)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
            {mode === 'kimi_k31_hisparse' && (
              <>
                <div className={styles.packSwitch} role="radiogroup" aria-label="PR #28665 Indexer 打包模式">
                  {(
                    [
                      ['baseline', '优化前（1 页/Slab）'],
                      ['packed', '优化后（PR #28665）'],
                    ] as const
                  ).map(([id, label]) => (
                    <label key={id}>
                      <input
                        type="radio"
                        name="kv-mgr-indexer-pack"
                        checked={indexerPackMode === id}
                        onChange={() => onSelectPackMode(id)}
                      />
                      <span>{label}</span>
                    </label>
                  ))}
                </div>
                <a
                  className={styles.prBadgeLink}
                  href={PR_28665_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  title="Reduce Kimi K3.1 KV cache padding by packing C8 Indexer pages"
                >
                  PR #28665 ↗
                </a>
              </>
            )}
          </>
        ) : modeFormatOptions.length > 0 ? (
          <div className={`${shared.segSwitch} ${shared.segSwitchCompact}`} role="radiogroup" aria-label="主缓存量化格式">
            {modeFormatOptions.map(opt => (
              <label key={opt.id} title={opt.tip}>
                <input
                  type="radio"
                  name="kv-mgr-dtype"
                  checked={mainKvFormat === opt.id}
                  onChange={() => onSelectMainKvFormat(opt.id)}
                />
                <span>{opt.label}</span>
              </label>
            ))}
          </div>
        ) : (
          <div className={`${shared.segSwitch} ${shared.segSwitchCompact}`} role="radiogroup" aria-label="KV 精度">
            {(['bf16', 'fp8'] as const).map(dt => (
              <label key={dt}>
                <input
                  type="radio"
                  name="kv-mgr-dtype"
                  checked={config.realKvDtype === dt}
                  onChange={() => onSelectDtype(dt)}
                />
                <span>{dt.toUpperCase()}</span>
              </label>
            ))}
          </div>
        )}
      </div>
      {warnings.length > 0 && (
        <div className={styles.settingsWarnList} role="alert">
          {warnings.map(item => (
            <div key={item.id} className={styles.settingsWarnRow}>
              <FormulaTip tip={`${item.sourceRef}\n${item.detail}`}>
                <span>⚠ {item.label}</span>
              </FormulaTip>
              {item.fix && (
                <button
                  type="button"
                  className={styles.settingsWarnBtn}
                  onClick={() => onApplyConstraintFix(item.fix!.patch)}
                >
                  {item.fix.buttonLabel}
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </>
  )
}

function LogicalRequestCard({
  req,
  primaryGroupId,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  pdDcpSize,
  onPickPhys,
}: {
  req: KvManagerSnapshot['requests'][number]
  primaryGroupId: string
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  pdDcpSize: number
  onPickPhys: (blockId: number) => void
}) {
  const seqBlocks = req.tables[primaryGroupId] ?? []
  const isNewReq = req.id === 'req-c' || req.id === 'req-d'

  return (
    <div className={`${styles.reqBox}${isNewReq ? ` ${styles.reqBoxNew}` : ''}`}>
      <div className={styles.reqHeader}>
        <strong>{req.label}</strong>
        <FormulaTip tip={req.tokensTooltip}>
          <span>
            num_tokens={req.tokens}，blocks_per_request={req.totalLogicalBlocks}块
          </span>
        </FormulaTip>
      </div>
      <div className={styles.logicalRow}>
        {seqBlocks.map((entry, idx) => {
          const unmapped = entry.physicalBlockId < 0
          const hit =
            (!unmapped && selectedPhysId === entry.physicalBlockId) ||
            (selectedHostId !== null && selectedHostId === entry.hostBlockId) ||
            selectedGroupId === entry.groupId
          const dim = hasSelection && !hit
          const hashTitle = entry.blockHashFull
            ? `vLLM 链式 SHA-256（32 B / 64 hex）：\nSHA-256(parent_block_hash, token_ids, extra_keys)\n= ${entry.blockHashFull}`
            : undefined
          return (
            <Fragment key={`${req.id}-${entry.logicalIndex}`}>
              {idx === 2 && req.omittedMiddleBlocks > 0 && (
                <div className={styles.ellipsisDivider} role="separator">
                  <span>··· 省略 {req.omittedMiddleBlocks} 块 ···</span>
                </div>
              )}
              <div
                data-wt-anchor={`log-${req.id}-${entry.logicalIndex}`}
                className={`${styles.logicalCell}${entry.sharedPrefix ? ` ${styles.logicalShared}` : ''}${
                  unmapped ? ` ${styles.logicalPending}` : ''
                }${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                onClick={() => !unmapped && onPickPhys(entry.physicalBlockId)}
              >
                <span className={styles.cellTop}>
                  <b>逻辑块{entry.logicalIndex}</b>
                  {pdDcpSize > 1 ? (
                    <em className={styles.dcpChip}>dcp_rank={getDcpRankForLogicalBlock(entry.logicalIndex, pdDcpSize)}</em>
                  ) : (
                    entry.sharedPrefix && <em>{req.id === 'req-c' ? 'LRU命中' : '共享'}</em>
                  )}
                </span>
                <span className={styles.cellMid}>
                  Token {entry.tokenStart}–{entry.tokenEnd - 1}
                </span>
                <span className={styles.cellHash} title={hashTitle}>
                  {entry.blockHash ?? (isNewReq ? 'hash=None' : '\u00A0')}
                </span>
              </div>
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}

function BlockTableGroupRow({
  req,
  col,
  primaryGroupId,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
  onPickGroup,
}: {
  req: KvManagerSnapshot['requests'][number]
  col: KvManagerSnapshot['deviceColumns'][number]
  primaryGroupId: string
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  const entries = req.tables[col.id] ?? []
  if (entries.length === 0) return null
  const isSeq =
    col.id.startsWith('full-attn') || col.id === 'mla-indexer' || col.id === 'mla-kpool' || col.id === 'indexer'
  const unmappedText = isReleasedStep ? '已释放' : '待映射'

  return (
    <div className={styles.btRow}>
      <span className={styles.btGroupTag} style={{ background: col.color }} onClick={() => onPickGroup(col.id)}>
        {col.shortLabel}
      </span>
      <div className={styles.btCells}>
        {entries.map((entry, idx) => {
          const unmapped = entry.physicalBlockId < 0
          const hit =
            (!unmapped && selectedPhysId === entry.physicalBlockId) ||
            selectedGroupId === col.id ||
            (selectedHostId !== null && selectedHostId === entry.hostBlockId)
          const dim = hasSelection && !hit
          return (
            <Fragment key={`${col.id}-${entry.logicalIndex}`}>
              {(isSeq || req.id === 'req-d') && idx === 2 && req.omittedMiddleBlocks > 0 && (
                <span className={styles.btEllipsisRow} aria-hidden="true">
                  ··· 省略 {req.omittedMiddleBlocks} 块 ···
                </span>
              )}
              <span
                data-wt-anchor={col.id === primaryGroupId ? `bt-${req.id}-${entry.logicalIndex}` : undefined}
                className={`${styles.btCell}${unmapped ? ` ${styles.btCellPending}` : ''}${
                  hit ? ` ${styles.cellSelected}` : ''
                }${dim ? ` ${styles.cellDim}` : ''}`}
                style={unmapped ? undefined : { borderColor: col.color }}
                onClick={() => !unmapped && onPickPhys(entry.physicalBlockId)}
              >
                {unmapped ? `逻辑块${entry.logicalIndex}→${unmappedText}` : `逻辑块${entry.logicalIndex}→#${entry.physicalBlockId}`}
                {!unmapped && entry.packedSlotIndex !== null && (
                  <em className={styles.btSlotTag}>[Page {entry.packedSlotIndex}]</em>
                )}
              </span>
            </Fragment>
          )
        })}
      </div>
    </div>
  )
}

function BlockTableRequestCard({
  req,
  hostColumn,
  diagramColumns,
  primaryGroupId,
  isReleasedStep,
  selectedPhysId,
  selectedHostId,
  selectedGroupId,
  hasSelection,
  onPickPhys,
  onPickHost,
  onPickGroup,
}: {
  req: KvManagerSnapshot['requests'][number]
  hostColumn: KvManagerSnapshot['hostColumn']
  diagramColumns: KvManagerSnapshot['deviceColumns']
  primaryGroupId: string
  isReleasedStep: boolean
  selectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  hasSelection: boolean
  onPickPhys: (blockId: number) => void
  onPickHost: (blockId: number) => void
  onPickGroup: (groupId: string) => void
}) {
  const isNewReq = req.id === 'req-c' || req.id === 'req-d'
  const primaryEntries = req.tables[primaryGroupId] ?? []
  const hasHostRows = primaryEntries.some(e => e.hostBlockId !== null)

  return (
    <div className={`${styles.btReqBox}${isNewReq ? ` ${styles.reqBoxNew}` : ''}`}>
      <div className={styles.btReqHead}>{req.label}</div>
      {hostColumn && hasHostRows && (
        <div className={styles.btRow}>
          <span
            className={styles.btGroupTag}
            style={{ background: hostColumn.color }}
            onClick={() => onPickGroup(hostColumn.id)}
          >
            {hostColumn.shortLabel}
          </span>
          <div className={styles.btCells}>
            {primaryEntries.map((entry, idx) => {
              const hid = entry.hostBlockId
              const hit =
                (selectedHostId !== null && selectedHostId === hid) ||
                selectedPhysId === entry.physicalBlockId ||
                selectedGroupId === hostColumn.id
              const dim = hasSelection && !hit
              return (
                <Fragment key={`h-${entry.logicalIndex}`}>
                  {idx === 2 && req.omittedMiddleBlocks > 0 && (
                    <span className={styles.btEllipsisRow} aria-hidden="true">
                      ··· 省略 {req.omittedMiddleBlocks} 块 ···
                    </span>
                  )}
                  <span
                    className={`${styles.btCell}${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                    style={{ borderColor: hostColumn.color }}
                    onClick={() => hid !== null && onPickHost(hid)}
                  >
                    逻辑块{entry.logicalIndex}→Host#{hid}
                  </span>
                </Fragment>
              )
            })}
          </div>
        </div>
      )}
      {diagramColumns.map(col => (
        <BlockTableGroupRow
          key={col.id}
          req={req}
          col={col}
          primaryGroupId={primaryGroupId}
          isReleasedStep={isReleasedStep}
          selectedPhysId={selectedPhysId}
          selectedHostId={selectedHostId}
          selectedGroupId={selectedGroupId}
          hasSelection={hasSelection}
          onPickPhys={onPickPhys}
          onPickGroup={onPickGroup}
        />
      ))}
    </div>
  )
}

function buildGlobalSummary(
  baseModel: BaseKvModel,
  hisparseEnabled: boolean,
  mode: KvManagerMode,
  config: Config,
  hisparseProfile: HisparseProfile,
  mainKvFormat: MainKvFormat,
  indexerFormat: IndexerKvFormat | null,
  pdEnabled: boolean,
): string {
  const baseLabel = BASE_MODELS.find(m => m.id === baseModel)?.label ?? baseModel
  const modeLabel = hisparseEnabled ? `${baseLabel} + HiSparse` : baseLabel
  const formatOpt = getModeMainKvFormats(mode).find(opt => opt.id === mainKvFormat)
  let precisionLabel = formatOpt?.label ?? config.realKvDtype.toUpperCase()
  if (mode === 'hisparse' || mode === 'kimi_k31_hisparse') {
    precisionLabel = hisparseProfile === 'fp8_950dt' ? (mode === 'kimi_k31_hisparse' ? 'A5 FP8' : '950DT FP8') : 'A3 INT8'
  }
  const idxSuffix = indexerFormat ? `, Indexer ${INDEXER_FORMAT_SPECS[indexerFormat].label}` : ''
  const pdSuffix = pdEnabled ? ', PD 分离' : ''
  return `${modeLabel}, ${config.realContextLen} tokens, block_size=${config.realBlockSize} tokens, ${precisionLabel}${idxSuffix}${pdSuffix}`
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
  return `${mode}-${pdEnabled ? inspectedSide : 'coloc'}-${snap.mainKvFormat}-${snap.indexerFormat ?? ''}-${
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
    <div className={styles.cardHead}>
      <div className={styles.cardTitleGroup}>
        <h2 id="kv-flow-title">
          KVCache 内存管理：Logical Block → BlockTable → BlockPool / Physical Block (Slab) → Kernel Block
        </h2>
        <span className={styles.activeConfigChip}>{globalSummary}</span>
      </div>
      <div className={styles.legend}>
        <span><i style={{ background: 'color-mix(in srgb, #2d62c6 42%, white)', border: '1px solid #2d62c6' }} />共享前缀（ref_cnt≥2）</span>
        <span><i style={{ background: 'color-mix(in srgb, #2d62c6 18%, white)', border: '1px solid #93c5fd' }} />独占使用（ref_cnt=1）</span>
        <span><i style={{ background: 'color-mix(in srgb, #2d62c6 6%, white)', border: '1px dashed #64748b' }} />可驱逐，也可随时被复用（ref_cnt=0）</span>
        <span><i style={{ background: '#ffffff', border: '1px solid #cbd5e1' }} />Free Queue（ref_cnt=0）</span>
      </div>
    </div>
  )
}

function KvFormulaStrip({ snap }: { snap: KvManagerSnapshot }) {
  return (
    <div className={styles.formulaStrip}>
      <code className={styles.formulaChip}>{snap.logicalBlocksFormula}</code>
      {snap.numStatesFormula && (
        <FormulaTip tip={snap.numStatesTooltip}>
          <code className={styles.formulaChip}>{snap.numStatesFormula}</code>
        </FormulaTip>
      )}
      {snap.indexerMergeFormula && (
        <FormulaTip tip={snap.indexerMergeTooltip}>
          <code className={styles.formulaChip}>{snap.indexerMergeFormula}</code>
        </FormulaTip>
      )}
    </div>
  )
}

function resolveOverlayState(args: {
  pdEnabled: boolean
  walkthroughStep: number
  pdWalkthroughFrame: ReturnType<typeof buildPdWalkthroughFrame>
  pdBridge: PdBridgeSummary
  colocWalkthroughFrame: ReturnType<typeof buildWalkthroughFrame>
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

  const [pdConfig, setPdConfig] = useState<PdConfig>(DEFAULT_PD_CONFIG)
  const [inspectedSide, setInspectedSide] = useState<PdInspectedSide>('decode')
  const [pLayout, setPLayout] = useState<KVCacheLayoutName | null>(null)
  const [pMainKvFormat, setPMainKvFormat] = useState<MainKvFormat | null>(null)
  const [pIndexerFormat, setPIndexerFormat] = useState<IndexerKvFormat | null>(null)
  const [pPacking, setPPacking] = useState<ComponentPackingId | null>(null)
  const [pSpecId, setPSpecId] = useState<string | null>(null)

  const mode = resolveModeFromBaseModel(baseModel, hisparseEnabled)
  const activePdConfig = useMemo<PdConfig>(
    () => ({ ...pdConfig, dHiSparse: hisparseEnabled && baseModel !== 'paged' }),
    [pdConfig, hisparseEnabled, baseModel],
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

  const pdSideModes = useMemo(
    () => resolvePdSideModes(baseModel, activePdConfig.dHiSparse),
    [baseModel, activePdConfig.dHiSparse],
  )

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

  const basePSnap = useMemo(
    () =>
      buildKvManagerSnapshot(
        pdSideModes.pMode,
        c,
        hisparseProfile,
        indexerPackMode,
        effectivePInputs.pMainFormat,
        effectivePInputs.pIndexerFormat,
      ),
    [pdSideModes.pMode, c, hisparseProfile, indexerPackMode, effectivePInputs],
  )
  const effectiveDInputs = useMemo(
    () =>
      resolveEffectivePdDecodeInputs({
        sideModes: pdSideModes,
        pdConfig: activePdConfig,
        pSnap: basePSnap,
        requestedDMain: mainKvFormat,
        requestedDIndexer: indexerFormat,
        requestedDLayout: kvCacheLayout,
        pActiveLayout: effectivePInputs.pLayout ?? 'LBNHC',
      }),
    [pdSideModes, activePdConfig, basePSnap, mainKvFormat, indexerFormat, kvCacheLayout, effectivePInputs.pLayout],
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
      ),
    [mode, c, hisparseProfile, indexerPackMode, effectiveDInputs],
  )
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
    const nextHiSparse = next !== 'paged' && hisparseEnabled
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
    if (baseModel === 'paged' && next) return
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
      setPdConfig(prev => ({ ...prev, enabled: true }))
      setPLayout(baseModel === 'paged' ? 'LBHNC' : 'LBNHC')
      if (baseModel === 'paged') setKvCacheLayout('BLHNC')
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
    if (pdSideModes.pMode === 'paged' && activePdConfig.pTpSize === 1 && activePdConfig.dTpSize === 1) {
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
  const globalSummary = buildGlobalSummary(
    baseModel,
    hisparseEnabled,
    mode,
    c,
    hisparseProfile,
    baseSnap.mainKvFormat,
    baseSnap.indexerFormat,
    activePdConfig.enabled,
  )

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
    [activeAnatomy.activeSpecView, selectedPhysId, isInspectedAllocated, isSplitPlanes, componentZoomOpen, showComponentZoom, selectedPartId],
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
    [mode, pdConfig.enabled, inspectedSide, activeSnap, activeAnatomy, selectedPhysId, showComponentZoom, activePart, isSplitPlanes, zoomAnchorPrefix],
  )

  const constraintWarnings = activeAnatomy.constraints.filter(item => item.severity === 'warning')
  const globalPanelContent = (
    <GlobalSettingsPanel
      baseModel={baseModel}
      hisparseEnabled={hisparseEnabled}
      mode={mode}
      config={c}
      pdConfig={activePdConfig}
      pdBridge={pdBridge}
      hisparseProfile={hisparseProfile}
      indexerPackMode={indexerPackMode}
      mainKvFormat={baseSnap.mainKvFormat}
      warnings={constraintWarnings}
      onSwitchBaseModel={switchBaseModel}
      onToggleHisparse={toggleHisparse}
      onTogglePd={togglePdEnabled}
      onPatchPd={patchPdConfig}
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

        <div className={styles.flowGrid} ref={flowGridRef}>
          <WalkthroughFlowOverlay containerRef={flowGridRef} arrows={overlayArrows} zoomLinks={zoomPlan.edges} />

          <div className={styles.colLeftStack}>
            {activePdConfig.enabled && (
              <PdCoordinatorBox transferMode={activePdConfig.transferMode} activeStep={pdWalkthroughFrame.step} />
            )}
            <div className={styles.column}>
              <div className={styles.colTitle}>1. Logical Block（逻辑块，调度视角）</div>
              <div className={styles.reqList}>
                {snap.requests.map(req => (
                  <LogicalRequestCard
                    key={req.id}
                    req={req}
                    primaryGroupId={primaryGroupId}
                    selectedPhysId={decodeSelectedPhysId}
                    selectedHostId={decodeSelectedHostId}
                    selectedGroupId={selectedGroupId}
                    hasSelection={hasSelection}
                    pdDcpSize={pdConfig.enabled && pdSideModes.supportsDcp ? pdConfig.pDcpSize : 1}
                    onPickPhys={pickPhys}
                  />
                ))}
              </div>
            </div>
            {showComponentZoom && activeAnatomy.activeSpecView && (
              <ComponentZoomBox
                spec={activeAnatomy.activeSpecView}
                activePartId={activePart?.id ?? null}
                onSelectPacking={p => (pdConfig.enabled && inspectedSide === 'prefill' ? setPPacking(p) : setComponentPacking(p))}
                onClickPart={partId => setSelectedPartId(prev => (prev === partId ? null : partId))}
              />
            )}
            {activePart && activeAnatomy.activeSpecView && zoomPlan.partDetail && (
              <PartDetailZoomBox spec={activeAnatomy.activeSpecView} part={activePart} detail={zoomPlan.partDetail} />
            )}
          </div>

          <div className={styles.arrowCol} aria-hidden="true">→</div>

          <div className={styles.colMidStack}>
            <div className={styles.column}>
              <div className={styles.colTitle}>2. BlockTable（分组映射表，req_to_blocks）</div>
              <div className={styles.tableList}>
                {snap.requests.map(req => (
                  <BlockTableRequestCard
                    key={req.id}
                    req={req}
                    hostColumn={snap.hostColumn}
                    diagramColumns={diagramColumns}
                    primaryGroupId={primaryGroupId}
                    isReleasedStep={isReleasedStep}
                    selectedPhysId={decodeSelectedPhysId}
                    selectedHostId={decodeSelectedHostId}
                    selectedGroupId={selectedGroupId}
                    hasSelection={hasSelection}
                    onPickPhys={pickPhys}
                    onPickHost={pickHost}
                    onPickGroup={pickGroup}
                  />
                ))}
              </div>
            </div>
            {selectedPhysId !== null && (
              <SlabZoomBox
                anatomy={activeAnatomy}
                componentZoomOpen={showComponentZoom}
                activePartId={activePart?.id ?? null}
                sideBadge={pdConfig.enabled ? (inspectedSide === 'prefill' ? 'Prefill' : 'Decode') : null}
                onSelectKernelBlockSize={setKernelBlockSize}
                onClickSpecTarget={handleClickSpecTarget}
                onClickSplitPart={handleClickSplitPart}
              />
            )}
          </div>

          <div className={styles.arrowCol} aria-hidden="true">→</div>

          {activePdConfig.enabled ? (
            <KvPdPoolColumn
              pdConfig={activePdConfig}
              pdConstraints={pdConstraints}
              bridge={pdBridge}
              pSnap={pSnap}
              pAnatomy={pAnatomy}
              dSnap={snap}
              dAnatomy={memoryAnatomy}
              walkthroughFrame={walkthroughFrame}
              pBlockBadges={pdWalkthroughFrame.pBlockBadges}
              dBlockBadges={pdWalkthroughFrame.dBlockBadges}
              dHostBadges={pdWalkthroughFrame.dHostBadges}
              inspectedSide={inspectedSide}
              selectedPhysId={selectedPhysId}
              effectiveSelectedPhysId={effectiveSelectedPhysId}
              selectedHostId={selectedHostId}
              selectedGroupId={selectedGroupId}
              dGroupColorMap={groupColorMap}
              dGroupShortLabelMap={groupShortLabelMap}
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
              onApplyConstraintFix={change}
              onPickSideBlock={pickPdSideBlock}
              onPickDHost={pickHost}
              onSelectTransferMode={transferMode => patchPdConfig({ transferMode })}
              onApplyGuardFix={handleApplyPdFix}
            />
          ) : (
            <KvPoolColumn
              mode={mode}
              snap={snap}
              mainKvFormat={baseSnap.mainKvFormat}
              indexerFormat={baseSnap.indexerFormat}
              memoryAnatomy={memoryAnatomy}
              walkthroughFrame={walkthroughFrame}
              selectedPhysId={selectedPhysId}
              effectiveSelectedPhysId={effectiveSelectedPhysId}
              selectedHostId={selectedHostId}
              selectedGroupId={selectedGroupId}
              hasSelection={hasSelection}
              isSplitPlanes={isSplitPlanes}
              groupColorMap={groupColorMap}
              groupShortLabelMap={groupShortLabelMap}
              onSelectLayout={setKvCacheLayout}
              onSelectMainKvFormat={selectMainKvFormat}
              onSelectIndexerFormat={selectIndexerFormat}
              onSelectPacking={setComponentPacking}
              onSelectSpec={setSelectedSpecId}
              onApplyConstraintFix={change}
              onPickPhys={pickPhys}
              onPickHost={pickHost}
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
