import { useMemo, useState } from 'react'
import { limits, type Config } from '../core/layout.ts'
import type { Dispatch, State } from '../state.ts'
import {
  KV_MODE_DEFAULTS,
  buildKvManagerSnapshot,
  formatByteSize,
  type HisparseProfile,
  type KvManagerMode,
} from '../features/kvManagerModel.ts'
import { FormulaTip } from './FormulaTip.tsx'
import styles from './KvManagerPage.module.css'

const MODES: readonly { id: KvManagerMode; label: string }[] = [
  { id: 'paged', label: '单组 PagedAttention' },
  { id: 'glm53', label: 'GLM-5.3' },
  { id: 'glm53_c8_hisparse', label: 'GLM-5.3 + HiSparse' },
  { id: 'glm53_flash', label: 'GLM-5.3-Flash' },
  { id: 'hisparse', label: 'GLM-5.3-Flash + HiSparse' },
]

export function KvManagerPage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const c = state.config
  const change = (changes: Partial<Config>) => dispatch({ type: 'configure', changes })

  const [mode, setMode] = useState<KvManagerMode>('glm53')
  const [hisparseProfile, setHisparseProfile] = useState<HisparseProfile>('fp8_950dt')
  const [selectedPhysId, setSelectedPhysId] = useState<number | null>(null)
  const [selectedHostId, setSelectedHostId] = useState<number | null>(null)
  const [selectedGroupId, setSelectedGroupId] = useState<string | null>(null)

  const snap = useMemo(
    () => buildKvManagerSnapshot(mode, c, hisparseProfile),
    [mode, c, hisparseProfile],
  )

  const switchMode = (next: KvManagerMode) => {
    setMode(next)
    setSelectedPhysId(null)
    setSelectedHostId(null)
    setSelectedGroupId(null)
    change(KV_MODE_DEFAULTS[next])
  }

  const pickPhys = (blockId: number | null) => {
    setSelectedHostId(null)
    setSelectedGroupId(null)
    setSelectedPhysId(prev => (prev === blockId ? null : blockId))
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

  const diagramColumns = snap.deviceColumns.filter(col => !col.isTailGroup)
  const primaryGroupId = diagramColumns[0].id
  const groupColorMap = new Map(snap.deviceColumns.map(col => [col.id, col.color]))
  const groupShortLabelMap = new Map(snap.deviceColumns.map(col => [col.id, col.shortLabel]))
  const hasSelection = selectedPhysId !== null || selectedHostId !== null || selectedGroupId !== null

  const updateInt = (key: keyof Config, min: number, max: number, raw: number) => {
    if (!Number.isFinite(raw)) return
    change({ [key]: Math.max(min, Math.min(max, Math.round(raw))) } as Partial<Config>)
  }

  const usesKda = mode === 'glm53_flash' || mode === 'hisparse'
  const usesIndexerCount = mode === 'glm53' || mode === 'glm53_c8_hisparse'

  return (
    <div className={styles.page}>
      {/* External Inputs (Global Shared Parameters) */}
      <section className={styles.topBar} aria-label="KV Cache 管理外部输入参数">
        <div className={styles.segSwitch} role="radiogroup" aria-label="池化模式">
          {MODES.map(m => (
            <label key={m.id}>
              <input
                type="radio"
                name="kv-mgr-mode"
                checked={mode === m.id}
                onChange={() => switchMode(m.id)}
              />
              <span>{m.label}</span>
            </label>
          ))}
        </div>

        <div className={styles.paramRow}>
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
            <code>block_size</code>
            <input
              type="number"
              className={styles.inputMid}
              min={16}
              max={limits.realBlockSize}
              step={16}
              value={c.realBlockSize}
              onChange={e => updateInt('realBlockSize', 16, limits.realBlockSize, e.target.valueAsNumber)}
            />
          </label>
          <label className={styles.numField}>
            <code>num_attention_layers</code>
            <input
              type="number"
              min={1}
              max={limits.realAttnLayers}
              value={c.realAttnLayers}
              onChange={e => updateInt('realAttnLayers', 1, limits.realAttnLayers, e.target.valueAsNumber)}
            />
          </label>
          {usesIndexerCount && (
            <label className={styles.numField}>
              <code>num_indexer_layers</code>
              <input
                type="number"
                min={mode === 'glm53_c8_hisparse' ? 1 : 0}
                max={c.realAttnLayers}
                value={Math.max(mode === 'glm53_c8_hisparse' ? 1 : 0, Math.min(c.realIndexerLayers, c.realAttnLayers))}
                onChange={e =>
                  updateInt(
                    'realIndexerLayers',
                    mode === 'glm53_c8_hisparse' ? 1 : 0,
                    c.realAttnLayers,
                    e.target.valueAsNumber,
                  )
                }
              />
            </label>
          )}
          {mode === 'paged' && (
            <>
              <label className={styles.numField}>
                <code>num_kv_heads</code>
                <input
                  type="number"
                  min={1}
                  max={limits.realGqaKvHeads}
                  value={c.realGqaKvHeads}
                  onChange={e => updateInt('realGqaKvHeads', 1, limits.realGqaKvHeads, e.target.valueAsNumber)}
                />
              </label>
              <label className={styles.numField}>
                <code>head_size</code>
                <input
                  type="number"
                  min={32}
                  max={limits.realHeadDim}
                  step={32}
                  value={c.realHeadDim}
                  onChange={e => updateInt('realHeadDim', 32, limits.realHeadDim, e.target.valueAsNumber)}
                />
              </label>
            </>
          )}
          {usesKda && (
            <>
              <label className={styles.numField}>
                <code>num_kda_layers</code>
                <input
                  type="number"
                  min={0}
                  max={limits.realKdaLayers}
                  value={c.realKdaLayers}
                  onChange={e => updateInt('realKdaLayers', 0, limits.realKdaLayers, e.target.valueAsNumber)}
                />
              </label>
              <label className={styles.numField}>
                <code>num_heads</code>
                <input
                  type="number"
                  min={2}
                  max={limits.realQHeads}
                  step={2}
                  value={c.realQHeads}
                  onChange={e => updateInt('realQHeads', 2, limits.realQHeads, e.target.valueAsNumber)}
                />
              </label>
              <label className={styles.numField}>
                <code>tp_size</code>
                <input
                  type="number"
                  className={styles.inputNarrow}
                  min={1}
                  max={limits.realTpSize}
                  value={c.realTpSize}
                  onChange={e => updateInt('realTpSize', 1, limits.realTpSize, e.target.valueAsNumber)}
                />
              </label>
              <label className={styles.numField}>
                <code>head_size</code>
                <input
                  type="number"
                  min={32}
                  max={limits.realHeadDim}
                  step={32}
                  value={c.realHeadDim}
                  onChange={e => updateInt('realHeadDim', 32, limits.realHeadDim, e.target.valueAsNumber)}
                />
              </label>
              <label className={styles.numField}>
                <code>tokens_per_state</code>
                <input
                  type="number"
                  className={styles.inputNarrow}
                  min={2}
                  max={limits.csaCompressRatio}
                  value={c.csaCompressRatio}
                  onChange={e => updateInt('csaCompressRatio', 2, limits.csaCompressRatio, e.target.valueAsNumber)}
                />
              </label>
            </>
          )}
          {mode === 'hisparse' ? (
            <div className={styles.dtypeSwitch} role="radiogroup" aria-label="HiSparse 硬件精度配置">
              {(
                [
                  ['fp8_950dt', '950DT FP8'],
                  ['int8_a3', 'A3 INT8'],
                ] as const
              ).map(([id, label]) => (
                <label key={id}>
                  <input
                    type="radio"
                    name="kv-mgr-hisparse-profile"
                    checked={hisparseProfile === id}
                    onChange={() => setHisparseProfile(id)}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          ) : mode === 'glm53_c8_hisparse' ? (
            <div className={styles.dtypeSwitch} role="radiogroup" aria-label="KV 量化位宽">
              {(
                [
                  ['bf16', '16-bit (BF16)'],
                  ['fp8', '8-bit (C8)'],
                ] as const
              ).map(([dt, label]) => (
                <label key={dt}>
                  <input
                    type="radio"
                    name="kv-mgr-dtype"
                    checked={c.realKvDtype === dt}
                    onChange={() => change({ realKvDtype: dt })}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          ) : (
            <div className={styles.dtypeSwitch} role="radiogroup" aria-label="KV 精度">
              {(['bf16', 'fp8'] as const).map(dt => (
                <label key={dt}>
                  <input
                    type="radio"
                    name="kv-mgr-dtype"
                    checked={c.realKvDtype === dt}
                    onChange={() => change({ realKvDtype: dt })}
                  />
                  <span>{dt.toUpperCase()}</span>
                </label>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Diagram 1: Logical Blocks -> BlockTable -> Unified BlockPool */}
      <section className={styles.card} aria-labelledby="kv-flow-title">
        <div className={styles.cardHead}>
          <h2 id="kv-flow-title">KV Cache 管理：逻辑块 → BlockTable → 物理块池（BlockPool）</h2>
          <div className={styles.legend}>
            <span><i style={{ background: '#008368' }} />共享前缀（引用 2）</span>
            <span><i style={{ background: '#2d62c6' }} />独占使用（引用 1）</span>
            <span><i style={{ background: '#e2e8f0', border: '1px dashed #64748b' }} />缓存可驱逐（引用 0）</span>
            <span><i style={{ background: '#f8fafc', border: '1px solid #cbd5e1' }} />Free Queue</span>
          </div>
        </div>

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

        <div className={styles.flowGrid}>
          {/* Column 1: Requests & Logical Blocks */}
          <div className={styles.column}>
            <div className={styles.colTitle}>1. 请求逻辑块（Logical Blocks）</div>
            <div className={styles.reqList}>
              {snap.requests.map(req => {
                const seqBlocks = req.tables[primaryGroupId] ?? []
                return (
                  <div key={req.id} className={styles.reqBox}>
                    <div className={styles.reqHeader}>
                      <strong>{req.label}</strong>
                      <FormulaTip tip={req.tokensTooltip}>
                        <span>
                          num_tokens={req.tokens.toLocaleString()}，blocks_per_request={req.totalLogicalBlocks}块
                        </span>
                      </FormulaTip>
                    </div>
                    <div className={styles.logicalRow}>
                      {seqBlocks.map((entry, idx) => {
                        const hit =
                          selectedPhysId === entry.physicalBlockId ||
                          (selectedHostId !== null && selectedHostId === entry.hostBlockId) ||
                          selectedGroupId === entry.groupId
                        const dim = hasSelection && !hit
                        return (
                          <div key={`${req.id}-${entry.logicalIndex}`} className={styles.logicalPairWrap}>
                            {idx === 2 && req.omittedMiddleBlocks > 0 && (
                              <div className={styles.ellipsisCell}>
                                <span>… 省略 {req.omittedMiddleBlocks} 块 …</span>
                              </div>
                            )}
                            <div
                              className={`${styles.logicalCell}${
                                entry.sharedPrefix ? ` ${styles.logicalShared}` : ''
                              }${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                              onClick={() => pickPhys(entry.physicalBlockId)}
                            >
                              <span className={styles.cellTop}>
                                逻辑块 {entry.logicalIndex}
                                {entry.sharedPrefix && <em>共享</em>}
                              </span>
                              <span className={styles.cellMid}>
                                Token {entry.tokenStart}–{entry.tokenEnd - 1}
                              </span>
                              {entry.blockHash && <span className={styles.cellHash}>{entry.blockHash}</span>}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>

          <div className={styles.arrowCol} aria-hidden="true">→</div>

          {/* Column 2: Per-Group BlockTable */}
          <div className={styles.column}>
            <div className={styles.colTitle}>2. 分组映射表（BlockTable）</div>
            <div className={styles.tableList}>
              {snap.requests.map(req => (
                <div key={req.id} className={styles.btReqBox}>
                  <div className={styles.btReqHead}>{req.label}</div>
                  {snap.hostColumn && (
                    <div className={styles.btRow}>
                      <span
                        className={styles.btGroupTag}
                        style={{ background: snap.hostColumn.color }}
                        onClick={() => pickGroup(snap.hostColumn!.id)}
                      >
                        {snap.hostColumn.shortLabel}
                      </span>
                      <div className={styles.btCells}>
                        {(req.tables[primaryGroupId] ?? []).map((entry, idx) => {
                          const hid = entry.hostBlockId
                          const hit =
                            (selectedHostId !== null && selectedHostId === hid) ||
                            selectedPhysId === entry.physicalBlockId ||
                            selectedGroupId === snap.hostColumn!.id
                          const dim = hasSelection && !hit
                          return (
                            <span key={`h-${entry.logicalIndex}`} className={styles.btPairWrap}>
                              {idx === 2 && req.omittedMiddleBlocks > 0 && (
                                <span className={styles.btEllipsis}>…</span>
                              )}
                              <span
                                className={`${styles.btCell}${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                                style={{ borderColor: snap.hostColumn!.color }}
                                onClick={() => hid !== null && pickHost(hid)}
                              >
                                块 {entry.logicalIndex}→Host #{hid}
                              </span>
                            </span>
                          )
                        })}
                      </div>
                    </div>
                  )}
                  {diagramColumns.map(col => {
                    const entries = req.tables[col.id] ?? []
                    const isSeq =
                      col.id.startsWith('full-attn') ||
                      col.id === 'mla-indexer' ||
                      col.id === 'mla-kpool' ||
                      col.id === 'indexer'
                    return (
                      <div key={col.id} className={styles.btRow}>
                        <span
                          className={styles.btGroupTag}
                          style={{ background: col.color }}
                          onClick={() => pickGroup(col.id)}
                        >
                          {col.shortLabel}
                        </span>
                        <div className={styles.btCells}>
                          {entries.map((entry, idx) => {
                            const hit =
                              selectedPhysId === entry.physicalBlockId ||
                              selectedGroupId === col.id ||
                              (selectedHostId !== null && selectedHostId === entry.hostBlockId)
                            const dim = hasSelection && !hit
                            return (
                              <span key={`${col.id}-${entry.logicalIndex}`} className={styles.btPairWrap}>
                                {isSeq && idx === 2 && req.omittedMiddleBlocks > 0 && (
                                  <span className={styles.btEllipsis}>…</span>
                                )}
                                <span
                                  className={`${styles.btCell}${hit ? ` ${styles.cellSelected}` : ''}${dim ? ` ${styles.cellDim}` : ''}`}
                                  style={{ borderColor: col.color }}
                                  onClick={() => pickPhys(entry.physicalBlockId)}
                                >
                                  块 {entry.logicalIndex}→#{entry.physicalBlockId}
                                </span>
                              </span>
                            )
                          })}
                        </div>
                      </div>
                    )
                  })}
                </div>
              ))}
            </div>
          </div>

          <div className={styles.arrowCol} aria-hidden="true">→</div>

          {/* Column 3: Unified Physical BlockPool (+ Host Pool in HiSparse) */}
          <div className={styles.column}>
            <div className={styles.colTitle}>3. 物理块池（BlockPool）</div>

            {snap.hostColumn && (
              <div className={styles.poolBoxHost}>
                <div className={styles.poolHeader}>
                  <strong>Host DRAM 源池</strong>
                  <FormulaTip tip={snap.hostFormula ? `${snap.hostFormula}\n${snap.hostFormulaTooltip ?? ''}`.trim() : null}>
                    <span>host_bytes_per_block={formatByteSize(snap.hostColumn.payloadBytes)}</span>
                  </FormulaTip>
                </div>
                <div className={styles.physGrid}>
                  {snap.hostBlocks.map(hb => {
                    const hit = selectedHostId === hb.blockId || selectedGroupId === snap.hostColumn!.id
                    const dim = hasSelection && !hit
                    return (
                      <div
                        key={`hb-${hb.blockId}`}
                        className={`${styles.physCell} ${styles[`p_${hb.state}`]}${
                          hit ? ` ${styles.cellSelected}` : ''
                        }${dim ? ` ${styles.cellDim}` : ''}`}
                        style={
                          hb.state === 'shared' || hb.state === 'active'
                            ? { borderColor: snap.hostColumn!.color }
                            : undefined
                        }
                        onClick={() => hb.state !== 'null' && pickHost(hb.blockId)}
                      >
                        <b>Host #{hb.blockId}</b>
                        <span>{hb.state === 'null' ? '空块' : hb.state === 'free' ? '空闲' : `引用 ${hb.refCount}`}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}

            <div className={styles.poolBoxHbm}>
              <div className={styles.poolHeader}>
                <strong>HBM 统一设备池</strong>
                <FormulaTip tip={`${snap.strideFormulaSymbolic}\n${snap.strideFormulaNumeric}`}>
                  <span>bytes_per_block={formatByteSize(snap.strideBytes)}</span>
                </FormulaTip>
              </div>
              <div className={styles.physGrid}>
                {snap.physicalBlocks.map(blk => {
                  const gColor = blk.groupId ? (groupColorMap.get(blk.groupId) ?? '#64748b') : '#cbd5e1'
                  const hit =
                    selectedPhysId === blk.blockId ||
                    (selectedGroupId !== null && selectedGroupId === blk.groupId)
                  const dim = hasSelection && !hit
                  return (
                    <div
                      key={blk.blockId}
                      className={`${styles.physCell} ${styles[`p_${blk.state}`]}${
                        hit ? ` ${styles.cellSelected}` : ''
                      }${dim ? ` ${styles.cellDim}` : ''}`}
                      style={
                        blk.groupId
                          ? {
                              borderColor: gColor,
                              background:
                                blk.state === 'cached_free'
                                  ? '#f1f5f9'
                                  : `color-mix(in srgb, ${gColor} ${blk.state === 'shared' ? '18%' : '10%'}, white)`,
                            }
                          : undefined
                      }
                      onClick={() => blk.state !== 'null' && pickPhys(blk.blockId)}
                    >
                      <b>#{blk.blockId}</b>
                      <span className={styles.physGroup} style={{ color: blk.groupId ? gColor : '#94a3b8' }}>
                        {blk.groupId ? (groupShortLabelMap.get(blk.groupId) ?? blk.groupId) : blk.state === 'null' ? '空块' : '空闲'}
                      </span>
                      <span className={styles.physRef}>
                        {blk.state === 'null'
                          ? '保留'
                          : blk.state === 'free'
                            ? '可分配'
                            : blk.state === 'cached_free'
                              ? '引用 0'
                              : `引用 ${blk.refCount}`}
                      </span>
                    </div>
                  )
                })}
              </div>

              <div className={styles.freeQueue}>
                <span>Free Queue（LRU）</span>
                <div className={styles.fqChain}>
                  {snap.freeQueueIds.map((id, idx) => {
                    const blk = snap.physicalBlocks[id]
                    const isEvict = blk?.state === 'cached_free'
                    return (
                      <span key={id} className={styles.fqItem}>
                        {idx > 0 && <i>→</i>}
                        <b
                          className={isEvict ? styles.fqCached : styles.fqFree}
                          onClick={() => pickPhys(id)}
                        >
                          #{id}
                          {isEvict ? '(缓存)' : ''}
                        </b>
                      </span>
                    )
                  })}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Diagram 2: Unified Pool Physical Block Stride & Group Layout */}
      <section className={styles.card} aria-labelledby="kv-stride-title">
        <div className={styles.cardHead}>
          <h2 id="kv-stride-title">统一池物理块步长与分组布局</h2>
          <div className={styles.strideSummary}>
            <FormulaTip tip={`${snap.strideFormulaSymbolic}\n${snap.strideFormulaNumeric}`}>
              <span>bytes_per_block=<b>{formatByteSize(snap.strideBytes)}</b></span>
            </FormulaTip>
            <FormulaTip tip={snap.totalDeviceBlocksTooltip}>
              <span>单请求 <b>{snap.totalDeviceBlocksPerReq}</b> 块（{formatByteSize(snap.totalDeviceBytesPerReq)}）</span>
            </FormulaTip>
            <FormulaTip tip={snap.totalPadTooltip}>
              <span className={snap.totalPadBytesPerReq > 0 ? styles.padWarn : styles.padZero}>
                步长 PAD <b>{formatByteSize(snap.totalPadBytesPerReq)}</b>（{snap.padPercent.toFixed(1)}%）
              </span>
            </FormulaTip>
          </div>
        </div>

        <div className={styles.formulaStrip}>
          <div className={styles.formulaBlock}>
            <code>{snap.strideFormulaSymbolic}</code>
            <code className={styles.formulaSub}>{snap.strideFormulaNumeric}</code>
          </div>
          {snap.layersPerGroupFormula && (
            <FormulaTip tip={snap.layersPerGroupTooltip}>
              <code className={styles.formulaChip}>{snap.layersPerGroupFormula}</code>
            </FormulaTip>
          )}
          <code className={styles.formulaChip}>{snap.padFormula}</code>
        </div>

        <div className={styles.layoutSections}>
          {snap.layoutSections.map(sec => (
            <div
              key={sec.id}
              className={styles.layoutSection}
              style={{ borderColor: `color-mix(in srgb, ${sec.accentColor} 32%, #dce5ef)` }}
            >
              <div className={styles.layoutSectionHead}>
                <i className={styles.layoutSectionDot} style={{ background: sec.accentColor }} />
                <h3>{sec.title}</h3>
              </div>

              <div className={styles.columnsGrid}>
                {sec.columns.map(col => {
                  const active = selectedGroupId === col.id
                  const dim = hasSelection && selectedGroupId !== null && !active
                  const padPct = (col.padBytes / snap.strideBytes) * 100
                  const multiRegion = col.regions.length > 1

                  return (
                    <div
                      key={col.id}
                      className={`${styles.groupCol}${active ? ` ${styles.groupColActive}` : ''}${
                        dim ? ` ${styles.cellDim}` : ''
                      }`}
                      onClick={() => pickGroup(col.id)}
                    >
                      <div className={styles.groupColHead}>
                        <strong style={{ color: col.color }}>{col.label}</strong>
                        <span>
                          {col.groupCount > 1 ? `${col.groupCount} 组，` : ''}
                          每块{' '}
                          {multiRegion
                            ? col.regions.map(r => r.layers).join('+')
                            : col.layersPerGroup}
                          {' '}层，
                          <FormulaTip tip={col.blocksFormulaTooltip ? `${col.blocksFormulaNumeric}\n${col.blocksFormulaTooltip}` : col.blocksFormulaNumeric}>
                            blocks_per_request={col.blocksPerRequest}块
                          </FormulaTip>
                        </span>
                      </div>

                      <div className={styles.colFormulaBlock}>
                        {col.regions.map(region => (
                          <FormulaTip key={region.id} tip={region.layerFormulaTooltip} block>
                            <div className={styles.regionFormulaGroup}>
                              <code className={styles.colFormulaLine}>
                                {multiRegion && (
                                  <i className={styles.regionDot} style={{ background: region.color }} />
                                )}
                                {region.layerFormulaSymbolic}
                              </code>
                              <code className={styles.colFormulaNum}>{region.layerFormulaNumeric}</code>
                            </div>
                          </FormulaTip>
                        ))}
                        {col.packFormulaNumeric && (
                          <code className={styles.colFormulaNum}>{col.packFormulaNumeric}</code>
                        )}
                        <FormulaTip tip={col.blocksFormulaTooltip} block>
                          <code className={styles.colFormulaNum}>{col.blocksFormulaNumeric}</code>
                        </FormulaTip>
                      </div>

                      <div className={styles.slabColumn}>
                        {col.regions.map(region => {
                          const regionPct = (region.regionBytes / snap.strideBytes) * 100
                          const sliceBg = `color-mix(in srgb, ${region.color} 15%, white)`
                          const sliceBorder = `color-mix(in srgb, ${region.color} 55%, white)`

                          if (!multiRegion && region.layers <= 5) {
                            const layerPct = (region.layerBytes / snap.strideBytes) * 100
                            return Array.from({ length: region.layers }, (_, lIdx) => (
                              <div
                                key={`${region.id}-${lIdx}`}
                                className={styles.layerSlice}
                                style={{
                                  height: `${layerPct}%`,
                                  background: sliceBg,
                                  borderColor: sliceBorder,
                                  color: region.color,
                                }}
                              >
                                <span>层 {lIdx + 1}（{formatByteSize(region.layerBytes)}）</span>
                              </div>
                            ))
                          }

                          return (
                            <div
                              key={region.id}
                              className={styles.payloadBlock}
                              style={{
                                height: `${regionPct}%`,
                                background: sliceBg,
                                borderColor: sliceBorder,
                                color: region.color,
                              }}
                              title={`${region.label}：${region.layers} 层 × ${formatByteSize(region.layerBytes)} = ${formatByteSize(region.regionBytes)}`}
                            >
                              {!multiRegion && regionPct >= 26 ? (
                                <>
                                  <div className={styles.compactSlice} style={{ borderColor: sliceBorder }}>
                                    层 1（{formatByteSize(region.layerBytes)}）
                                  </div>
                                  <div className={styles.compactEllipsis} style={{ borderColor: sliceBorder }}>
                                    ⋮ 共 {region.layers} 层
                                  </div>
                                  <div className={styles.compactSlice}>
                                    层 {region.layers}（{formatByteSize(region.layerBytes)}）
                                  </div>
                                </>
                              ) : regionPct >= 14 ? (
                                <div className={styles.regionSlabInner}>
                                  <b>{region.label}</b>
                                  <span>
                                    {region.layers} 层 × {formatByteSize(region.layerBytes)} = {formatByteSize(region.regionBytes)}
                                  </span>
                                </div>
                              ) : (
                                <div className={styles.compactEllipsis}>
                                  {region.label}，{region.layers} 层（{formatByteSize(region.regionBytes)}）
                                </div>
                              )}
                            </div>
                          )
                        })}
                        {col.padBytes > 0 && (
                          <div
                            className={styles.padSlice}
                            style={{ height: `${padPct}%` }}
                            title={`步长 PAD：${formatByteSize(col.padBytes)}（${col.padPercent.toFixed(1)}%）`}
                          >
                            {padPct >= 8 && <span>PAD {col.padPercent.toFixed(1)}%</span>}
                          </div>
                        )}
                      </div>

                      <div className={styles.groupColFoot}>
                        <code className={styles.colPadFormula}>{col.padFormulaNumeric}</code>
                        <div className={styles.groupColFootRow}>
                          <FormulaTip
                            tip={
                              col.packFormulaNumeric ??
                              `group_payload_bytes = ${col.regions.map(r => `${r.layers} × ${formatByteSize(r.layerBytes)}`).join(' + ')} = ${formatByteSize(col.payloadBytes)}`
                            }
                          >
                            <span>有效 {formatByteSize(col.payloadBytes)}</span>
                          </FormulaTip>
                          <FormulaTip
                            tip={`${col.padFormulaNumeric}\npad_ratio = ${formatByteSize(col.padBytes)} / ${formatByteSize(snap.strideBytes)} = ${col.padPercent.toFixed(1)}%`}
                          >
                            <span className={col.padBytes > 0 ? styles.padText : styles.okText}>
                              PAD {formatByteSize(col.padBytes)}
                            </span>
                          </FormulaTip>
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>

              {sec.hostColumn && sec.hostFormula && (
                <div
                  className={`${styles.hostFooter}${selectedGroupId === sec.hostColumn.id ? ` ${styles.groupColActive}` : ''}`}
                  onClick={() => pickGroup(sec.hostColumn!.id)}
                >
                  <strong>{sec.hostColumn.label}（独立 Host 池，不占 HBM 步长）</strong>
                  <span className={styles.hostFormulaRow}>
                    <FormulaTip tip={snap.hostFormulaTooltip}>
                      <code className={styles.hostFormulaCode}>{sec.hostFormula}</code>
                    </FormulaTip>
                    <code className={styles.hostFormulaCode}>{sec.hostColumn.blocksFormulaNumeric}</code>
                    <span>
                      每块 {sec.hostColumn.layersPerGroup} 层，
                      <FormulaTip tip={sec.hostColumn.blocksFormulaNumeric}>
                        blocks_per_request={sec.hostColumn.blocksPerRequest}块
                      </FormulaTip>
                      （
                      <FormulaTip
                        tip={`host_total_bytes = blocks_per_request × host_bytes_per_block = ${sec.hostColumn.blocksPerRequest} × ${formatByteSize(sec.hostColumn.payloadBytes)} = ${formatByteSize(sec.hostColumn.blocksPerRequest * sec.hostColumn.payloadBytes)}`}
                      >
                        {formatByteSize(sec.hostColumn.blocksPerRequest * sec.hostColumn.payloadBytes)}
                      </FormulaTip>
                      ），PAD 0%
                    </span>
                  </span>
                </div>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
