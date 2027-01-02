import { limits, type Config } from '../../core/layout.ts'
import type { KvConstraintFixPatch, KvConstraintItem, ParallelUiConstraints } from '../../features/kv-manager/kvConstraints.ts'
import {
  KV_BASE_MODELS,
  PR_28665_URL,
  getBaseModelSpec,
  getModeMainKvFormats,
  type BaseKvModel,
  type HisparseProfile,
  type IndexerPackMode,
  type KvManagerMode,
  type MainKvFormat,
} from '../../features/kv-manager/kvModelRegistry.ts'
import type { KvParallelConfig } from '../../features/kv-manager/kvParallelism.ts'
import kvShared from '../../styles/kvShared.module.css'
import shared from '../../styles/sharedControls.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './KvGlobalSettingsPanel.module.css'
import { GlobalArchControls } from './KvPdControls.tsx'

function resolveGlobalPanelMetrics(baseModel: BaseKvModel, hisparseEnabled: boolean, mainKvFormat: MainKvFormat) {
  const spec = getBaseModelSpec(baseModel)
  const isGqa = spec.attentionFamily === 'gqa'
  return {
    spec,
    isGqa,
    usesHeadDim: isGqa || spec.usesKda,
    minIndexerLayers: hisparseEnabled && spec.usesIndexerCount ? 1 : 0,
    blockSizeStep: isGqa && mainKvFormat === 'c8_mxfp' ? 512 : isGqa && mainKvFormat === 'int8_c8' ? 128 : 16,
    headDimStep: isGqa && mainKvFormat === 'c8_mxfp' ? 64 : 32,
  }
}

export function KvGlobalSettingsPanel({
  baseModel,
  hisparseEnabled,
  extraHiSparseDisabledReason,
  pdDisabledReason,
  mode,
  config,
  pdEnabled,
  colocParallel,
  colocConstraints,
  pParallel,
  pConstraints,
  dParallel,
  dConstraints,
  hisparseProfile,
  indexerPackMode,
  mainKvFormat,
  disabledMainFormats,
  warnings,
  onSwitchBaseModel,
  onToggleHisparse,
  onTogglePd,
  onPatchColocParallel,
  onPatchPParallel,
  onPatchDParallel,
  onUpdateInt,
  onApplyConstraintFix,
  onSelectHisparseProfile,
  onSelectPackMode,
  onSelectMainKvFormat,
  onSelectDtype,
}: {
  baseModel: BaseKvModel
  hisparseEnabled: boolean
  extraHiSparseDisabledReason: string | null
  pdDisabledReason: string | null
  mode: KvManagerMode
  config: Config
  pdEnabled: boolean
  colocParallel: KvParallelConfig
  colocConstraints: ParallelUiConstraints
  pParallel: KvParallelConfig
  pConstraints: ParallelUiConstraints
  dParallel: KvParallelConfig
  dConstraints: ParallelUiConstraints
  hisparseProfile: HisparseProfile
  indexerPackMode: IndexerPackMode
  mainKvFormat: MainKvFormat
  disabledMainFormats: Partial<Record<MainKvFormat, string>>
  warnings: readonly KvConstraintItem[]
  onSwitchBaseModel: (next: BaseKvModel) => void
  onToggleHisparse: (next: boolean) => void
  onTogglePd: (next: boolean) => void
  onPatchColocParallel: (patch: Partial<KvParallelConfig>) => void
  onPatchPParallel: (patch: Partial<KvParallelConfig>) => void
  onPatchDParallel: (patch: Partial<KvParallelConfig>) => void
  onUpdateInt: (key: keyof Config, min: number, max: number, raw: number) => void
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onSelectHisparseProfile: (next: HisparseProfile) => void
  onSelectPackMode: (next: IndexerPackMode) => void
  onSelectMainKvFormat: (next: MainKvFormat) => void
  onSelectDtype: (next: 'bf16' | 'fp8') => void
}) {
  const { spec, isGqa, usesHeadDim, minIndexerLayers, blockSizeStep, headDimStep } = resolveGlobalPanelMetrics(
    baseModel,
    hisparseEnabled,
    mainKvFormat,
  )
  const modeFormatOptions = getModeMainKvFormats(mode)
  const profileChoices = [
    ['fp8_950dt', mode === 'kimi_k31_hisparse' ? 'A5 FP8' : '950DT FP8'],
    ['int8_a3', 'A3 INT8'],
  ] as const

  return (
    <>
      <div className={shared.segSwitch} role="radiogroup" aria-label="模型架构">
        {KV_BASE_MODELS.map(m => (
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
        modelLabel={spec.label}
        supportsHiSparse={spec.supportsHiSparse}
        extraHiSparseDisabledReason={extraHiSparseDisabledReason}
        pdDisabledReason={pdDisabledReason}
        hisparseEnabled={hisparseEnabled}
        pdEnabled={pdEnabled}
        colocParallel={colocParallel}
        colocConstraints={colocConstraints}
        pParallel={pParallel}
        pConstraints={pConstraints}
        dParallel={dParallel}
        dConstraints={dConstraints}
        onToggleHisparse={onToggleHisparse}
        onTogglePd={onTogglePd}
        onPatchColocParallel={onPatchColocParallel}
        onPatchPParallel={onPatchPParallel}
        onPatchDParallel={onPatchDParallel}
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
        {spec.usesIndexerCount && (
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
        {isGqa && (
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
        )}
        {spec.usesKda && (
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
          </>
        )}
        {usesHeadDim && (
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
        )}
        {spec.usesKpoolRatio && (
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
        {mode === 'hisparse' || mode === 'kimi_k31_hisparse' ? (
          <>
            <div
              className={`${shared.segSwitch} ${shared.segSwitchCompact}`}
              role="radiogroup"
              aria-label="HiSparse 硬件精度配置"
            >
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
            {modeFormatOptions.map(opt => {
              const disReason = disabledMainFormats[opt.id] ?? null
              return (
                <label
                  key={opt.id}
                  title={disReason ?? opt.tip}
                  style={
                    disReason ? { opacity: 0.42, textDecoration: 'line-through', cursor: 'not-allowed' } : undefined
                  }
                >
                  <input
                    type="radio"
                    name="kv-mgr-dtype"
                    checked={mainKvFormat === opt.id}
                    disabled={disReason !== null}
                    onChange={() => !disReason && onSelectMainKvFormat(opt.id)}
                  />
                  <span>{opt.label}</span>
                </label>
              )
            })}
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
                  className={kvShared.amberFixBtn}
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
