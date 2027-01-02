import { useMemo, useState } from 'react'
import { limits, type Config } from '../../core/layout.ts'
import { corpusLength } from '../../core/tokens.ts'
import type { Dispatch, State } from '../../state.ts'
import { formatBytes, formatContextLen, type KvDtype } from '../../features/model-arch/attentionArch.ts'
import {
  SPARSE_ARCH_META,
  SPARSE_ARCH_ORDER,
  buildSparseAllLayersBundle,
  buildSparseRealScaleMetrics,
  type DsaRepresentativeModel,
  type SparseAllLayersMatrix,
  type SparseArchId,
} from '../../features/model-arch/sparseAttentionModel.ts'
import { FormulaTip } from '../common/FormulaTip.tsx'
import { SparseArchSchematic } from './SparseArchSchematic.tsx'
import { SparseDualPlane25D } from './SparseDualPlane25D.tsx'
import styles from './SparseAttentionPage.module.css'

export function SparseAttentionPage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const c = state.config
  const change = (changes: Partial<Config>) => dispatch({ type: 'configure', changes })

  const [dsaModel, setDsaModel] = useState<DsaRepresentativeModel>('glm53')
  const [realTopK, setRealTopK] = useState<number>(2048)
  const csa2Key = `${c.tokens}:${c.csaCompressRatio}:${c.csaCandidateTopKBlocks}:${c.csaCandidateBlockSize}`
  const [customCsa2Override, setCustomCsa2Override] = useState<{ key: string; blocks: number[] } | null>(null)
  const customCsa2Blocks = customCsa2Override?.key === csa2Key ? customCsa2Override.blocks : undefined
  const [activeLayerByArch, setActiveLayerByArch] = useState<Partial<Record<SparseArchId, number>>>({})

  const bundle = useMemo(
    () => buildSparseAllLayersBundle(c, state.input.characters, customCsa2Blocks, dsaModel),
    [c, state.input.characters, customCsa2Blocks, dsaModel],
  )

  const realSnap = useMemo(() => buildSparseRealScaleMetrics(c, realTopK, dsaModel), [c, realTopK, dsaModel])
  const maxIndexerBytes = Math.max(...realSnap.chartItems.map(item => item.totalIndexerBytes))
  const maxScanBytes = Math.max(...realSnap.chartItems.map(item => item.decodeIndexScanBytes))

  const updateInt = (key: keyof Config, min: number, max: number, raw: number) => {
    if (!Number.isFinite(raw)) return
    change({ [key]: Math.max(min, Math.min(max, Math.round(raw))) } as Partial<Config>)
  }

  const toggleCsa2Block = (blockIndex: number) => {
    const mat = bundle.matrices.csa2_qsli
    if (!mat.selectedBlockIds || bundle.qsliLayers === 0) return
    const current = mat.selectedBlockIds
    if (current.includes(blockIndex)) {
      if (current.length <= 1) return
      setCustomCsa2Override({ key: csa2Key, blocks: current.filter(b => b !== blockIndex) })
    } else {
      setCustomCsa2Override({ key: csa2Key, blocks: [...current, blockIndex].sort((a, b) => a - b) })
    }
  }

  const realC1States = realSnap.params.contextLen
  const realCandidateCap = realSnap.params.candidateTopKBlocks * realSnap.params.candidateBlockSize
  const realPrunedPct =
    realC1States > realCandidateCap
      ? Math.round(((realC1States - realCandidateCap) / realC1States) * 100)
      : 0

  const renderLayerFlowStage = (mat: SparseAllLayersMatrix) => {
    const activeLayerIdx = Math.min(
      mat.rows.length - 1,
      Math.max(0, activeLayerByArch[mat.id] ?? mat.defaultLayerIndex),
    )
    const activeRow = mat.rows[activeLayerIdx]
    if (!activeRow) return null

    const localControls =
      mat.id === 'csa_qli' ? (
        <div className={styles.localParams}>
          <label className={styles.localNumField} title="DeepSeek-V4-Flash 真实 config.sliding_window = 128">
            <code>sliding_window</code>
            <input
              type="number"
              min={0}
              max={limits.csaSlidingWindow}
              value={c.csaSlidingWindow}
              onChange={e => updateInt('csaSlidingWindow', 0, limits.csaSlidingWindow, e.target.valueAsNumber)}
            />
            <span className={styles.localParamHint}>真实 128</span>
          </label>
        </div>
      ) : mat.id === 'csa2_qsli' ? (
        <div className={styles.localParams}>
          <label className={styles.localNumField}>
            <code>candidate_topk_blocks</code>
            <input
              type="number"
              min={1}
              max={limits.csaCandidateTopKBlocks}
              value={c.csaCandidateTopKBlocks}
              onChange={e =>
                updateInt('csaCandidateTopKBlocks', 1, limits.csaCandidateTopKBlocks, e.target.valueAsNumber)
              }
            />
          </label>
          <label className={styles.localNumField}>
            <code>candidate_block_size</code>
            <input
              type="number"
              min={1}
              max={limits.csaCandidateBlockSize}
              value={c.csaCandidateBlockSize}
              onChange={e =>
                updateInt('csaCandidateBlockSize', 1, limits.csaCandidateBlockSize, e.target.valueAsNumber)
              }
            />
          </label>
          <label className={styles.localNumField} title="DeepSeek-V4.1-Flash 真实 config.sliding_window = 128">
            <code>sliding_window</code>
            <input
              type="number"
              min={0}
              max={limits.csaSlidingWindow}
              value={c.csaSlidingWindow}
              onChange={e => updateInt('csaSlidingWindow', 0, limits.csaSlidingWindow, e.target.valueAsNumber)}
            />
            <span className={styles.localParamHint}>真实 128</span>
          </label>
        </div>
      ) : undefined

    return (
      <SparseDualPlane25D
        bundle={bundle}
        matrix={mat}
        activeRow={activeRow}
        onSelectLayer={layerIndex => setActiveLayerByArch(prev => ({ ...prev, [mat.id]: layerIndex }))}
        onToggleCsa2Block={mat.id === 'csa2_qsli' ? toggleCsa2Block : undefined}
        localControls={localControls}
      />
    )
  }

  return (
    <div className={styles.page}>
      {/* Sticky Global Bar: ONLY cross-architecture token/compression/Top-K parameters (layer counts are real per-model!) */}
      <section className={styles.topBar} aria-label="稀疏注意力跨模型共享参数">
        <div className={styles.paramRow}>
          <label className={styles.numField}>
            <span>文本</span>
            <select
              className={styles.corpusSelect}
              value={c.corpus}
              aria-label="示例文本"
              onChange={e => change({ corpus: e.target.value as Config['corpus'] })}
            >
              <option value="yue">《岳阳楼记》（{corpusLength('yue')}）</option>
              <option value="tao">《桃花源记》（{corpusLength('tao')}）</option>
            </select>
          </label>
          <label className={styles.numField}>
            <code>num_tokens</code>
            <input
              type="number"
              min={4}
              max={corpusLength(c.corpus)}
              value={Number.isNaN(c.tokens) ? '' : c.tokens}
              onChange={e => updateInt('tokens', 4, corpusLength(c.corpus), e.target.valueAsNumber)}
            />
          </label>
          <label className={styles.numField}>
            <code>tokens_per_state</code>
            <input
              type="number"
              min={2}
              max={limits.csaCompressRatio}
              value={c.csaCompressRatio}
              onChange={e => updateInt('csaCompressRatio', 2, limits.csaCompressRatio, e.target.valueAsNumber)}
            />
          </label>
          <label className={styles.numField}>
            <code>index_topk</code>
            <input
              type="number"
              min={1}
              max={limits.csaTopK}
              value={c.csaTopK}
              onChange={e => updateInt('csaTopK', 1, limits.csaTopK, e.target.valueAsNumber)}
            />
          </label>
        </div>

        <div className={styles.legend}>
          <span><i style={{ background: '#008368' }} />本层算 Top-K</span>
          <span><i style={{ background: '#86efac', border: '1px solid #16a34a' }} />复用前序源层 Top-K（0 扫描）</span>
          <span><i style={{ background: '#ddd6fe', border: '1px solid #8b5cf6' }} />QLI 候选 Block 内未入选</span>
          <span><i className={styles.legendPruned} />淘汰 Block</span>
          <span><i style={{ background: '#f59e0b' }} />Tail</span>
          <span><i style={{ background: '#0284c7' }} />Local SWA</span>
        </div>
      </section>

      {/* Section 1: Per-model Real Layer Topologies & Token -> Indexer -> Main KV Mapping */}
      <section className={styles.card} aria-labelledby="sparse-board-title">
        <div className={styles.cardHead}>
          <h2 id="sparse-board-title">各家真实模型层的稀疏检索视图（Token → Indexer → Main KV）</h2>
          <span className={styles.metaCounter}>
            num_tokens={bundle.tokens}，tokens_per_state={bundle.compressRatio}，num_states=⌊{bundle.tokens} / {bundle.compressRatio}⌋={Math.floor(bundle.tokens / bundle.compressRatio)}，tail_tokens={bundle.tokens % bundle.compressRatio}
          </span>
        </div>

        <div className={styles.archList}>
          {SPARSE_ARCH_ORDER.map(id => {
            const meta = SPARSE_ARCH_META[id]
            const scaleItem = realSnap.items[id]
            const mat = bundle.matrices[id]

            return (
              <article key={id} className={styles.archRow}>
                <div className={styles.archInfo}>
                  <div className={styles.archTitleLine}>
                    <span className={styles.archBadge} style={{ background: meta.accentColor }}>
                      {meta.shortName}
                    </span>
                    <strong>{meta.zhName}</strong>
                  </div>

                  <dl className={styles.factGrid}>
                    <div>
                      <dt>代表模型</dt>
                      <dd className={styles.modelBadgeRow}>
                        {id === 'dsa_sfa' ? (
                          <div className={styles.modelPicker} role="radiogroup" aria-label="DSA / SFA 代表模型">
                            {([
                              { id: 'glm53', label: 'GLM-5.3（78 层）' },
                              { id: 'deepseek_v32', label: 'DeepSeek-V3.2（61 层）' },
                            ] as const).map(opt => (
                              <button
                                key={opt.id}
                                type="button"
                                role="radio"
                                aria-checked={dsaModel === opt.id}
                                className={`${styles.modelPillBtn}${dsaModel === opt.id ? ` ${styles.modelPillBtnActive}` : ''}`}
                                onClick={() => setDsaModel(opt.id)}
                              >
                                {opt.label}
                              </button>
                            ))}
                          </div>
                        ) : (
                          <span className={styles.modelBadge}>
                            {mat.modelName}（{mat.totalLayers} 层）
                          </span>
                        )}
                      </dd>
                    </div>
                    <div>
                      <dt>Main KV</dt>
                      <dd>{meta.mainKvSummary}</dd>
                    </div>
                    <div>
                      <dt>Indexer</dt>
                      <dd>{meta.indexerSummary}</dd>
                    </div>
                    <div>
                      <dt>Tail / SWA</dt>
                      <dd>{meta.tailOrWindow}</dd>
                    </div>
                    <div>
                      <dt>跨层结构</dt>
                      <dd>{meta.crossLayerSharing}</dd>
                    </div>
                  </dl>

                  <SparseArchSchematic archId={id} />
                </div>

                <div className={styles.archCanvas}>
                  {scaleItem.layerShareTitle && (
                    <div className={styles.shareStrip}>
                      <div className={styles.shareStripHead}>
                        <strong>{scaleItem.layerShareTitle}</strong>
                        {scaleItem.layerShareTooltip ? (
                          <FormulaTip tip={scaleItem.layerShareTooltip}>
                            <span>{scaleItem.layerShareSummary}</span>
                          </FormulaTip>
                        ) : (
                          <span>{scaleItem.layerShareSummary}</span>
                        )}
                      </div>
                      <div className={styles.shareLayerGrid}>
                        {scaleItem.layerShareSlots.map(slot => (
                          <div key={`${id}-l-${slot.layerIndex}`} className={`${styles.shareSlot} ${styles[`slot_${slot.role}`]}`}>
                            <b>{slot.label}</b>
                            <span>{slot.detail}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {renderLayerFlowStage(mat)}
                </div>
              </article>
            )
          })}
        </div>
      </section>

      {/* Section 2: Real-Scale Indexer Memory & Decode Index Scan (per-model real layer counts!) */}
      <section className={styles.card} aria-labelledby="sparse-scale-title">
        <div className={styles.cardHead}>
          <h2 id="sparse-scale-title">真实大模型尺度：全模型 Indexer 常驻显存与 Decode 索引扫描量</h2>
          <span className={styles.metaCounter}>
            按各家真实层数统计，tokens_per_state={realSnap.params.compressRatio}
          </span>
        </div>

        <div className={styles.controlStrip}>
          <label className={styles.numField}>
            <code>num_tokens</code>
            <input
              type="number"
              className={styles.inputWide}
              min={64}
              max={limits.realContextLen}
              step={1024}
              value={c.realContextLen}
              onChange={e => updateInt('realContextLen', 64, limits.realContextLen, e.target.valueAsNumber)}
            />
          </label>
          <label className={styles.numField}>
            <code>index_topk</code>
            <input
              type="number"
              className={styles.inputMid}
              min={64}
              max={65536}
              step={256}
              value={realTopK}
              onChange={e => {
                if (Number.isFinite(e.target.valueAsNumber)) {
                  setRealTopK(Math.max(64, Math.min(65536, Math.round(e.target.valueAsNumber))))
                }
              }}
            />
          </label>

          <div className={styles.dtypeSwitch} role="radiogroup" aria-label="索引精度">
            {(['bf16', 'fp8'] as KvDtype[]).map(dt => (
              <label key={dt}>
                <input
                  type="radio"
                  name="sparse-dtype"
                  checked={c.realKvDtype === dt}
                  onChange={() => change({ realKvDtype: dt })}
                />
                <span>{dt.toUpperCase()}</span>
              </label>
            ))}
          </div>
        </div>

        <div className={styles.chartsGrid}>
          <div className={styles.chartCard}>
            <h3>
              Indexer常驻显存（<code>num_tokens={formatContextLen(realSnap.params.contextLen)}</code>）
            </h3>
            <div className={styles.barList}>
              {realSnap.chartItems.map(item => {
                const pct = Math.max(2, (item.totalIndexerBytes / Math.max(1, maxIndexerBytes)) * 100)
                return (
                  <div key={item.key} className={styles.barRow}>
                    <span className={styles.barLabel} style={{ color: item.accentColor }}>
                      {item.modelLabel}
                    </span>
                    <div className={styles.barTrack}>
                      <div
                        className={styles.barFill}
                        style={{ width: `${pct}%`, background: item.accentColor }}
                      />
                    </div>
                    <span className={styles.barValue}>
                      <b>{formatBytes(item.totalIndexerBytes)}</b>
                    </span>
                    <FormulaTip tip={item.memoryTooltip} block className={styles.barFormulaLines}>
                      <code className={styles.barCode}>{item.memoryFormulaSymbolic}</code>
                      <code className={styles.barCodeNum}>{item.memoryFormulaNumeric}</code>
                    </FormulaTip>
                  </div>
                )
              })}
            </div>
          </div>

          <div className={styles.chartCard}>
            <h3>单步 Decode 全模型索引扫描读取量</h3>
            <div className={styles.barList}>
              {realSnap.chartItems.map(item => {
                const pct = Math.max(2, (item.decodeIndexScanBytes / Math.max(1, maxScanBytes)) * 100)
                return (
                  <div key={item.key} className={styles.barRow}>
                    <span className={styles.barLabel} style={{ color: item.accentColor }}>
                      {item.modelLabel}
                    </span>
                    <div className={styles.barTrack}>
                      <div
                        className={styles.barFill}
                        style={{ width: `${pct}%`, background: item.accentColor }}
                      />
                    </div>
                    <span className={styles.barValue}>
                      <b>{formatBytes(item.decodeIndexScanBytes)}</b>
                    </span>
                    <FormulaTip tip={item.scanTooltip} block className={styles.barFormulaLines}>
                      <code className={styles.barCode}>{item.scanFormulaSymbolic}</code>
                      <code className={styles.barCodeNum}>{item.scanFormulaNumeric}</code>
                    </FormulaTip>
                    {item.key === 'csa2_qsli' && (
                      <div className={styles.localBarParams}>
                        <label className={styles.localNumField}>
                          <code>candidate_topk_blocks</code>
                          <input
                            type="number"
                            className={styles.localInputMid}
                            min={1}
                            max={limits.realCandidateTopKBlocks}
                            step={256}
                            value={c.realCandidateTopKBlocks}
                            onChange={e =>
                              updateInt('realCandidateTopKBlocks', 1, limits.realCandidateTopKBlocks, e.target.valueAsNumber)
                            }
                          />
                        </label>
                        <label className={styles.localNumField}>
                          <code>candidate_block_size</code>
                          <input
                            type="number"
                            min={1}
                            max={limits.realCandidateBlockSize}
                            value={c.realCandidateBlockSize}
                            onChange={e =>
                              updateInt('realCandidateBlockSize', 1, limits.realCandidateBlockSize, e.target.valueAsNumber)
                            }
                          />
                        </label>
                        <span className={styles.localParamDerived}>
                          candidate_states = min({realC1States}, {realSnap.params.candidateTopKBlocks} × {realSnap.params.candidateBlockSize}) = {realSnap.params.candidateStates}
                          {realPrunedPct > 0
                            ? `（剪掉 ${realPrunedPct}% 历史）`
                            : '（未超候选上限，增大 num_tokens 触发剪枝）'}
                        </span>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
