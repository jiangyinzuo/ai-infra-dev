import { useState } from 'react'
import { limits, validate, type Config, type Model } from '../../core/layout.ts'
import { corpusLength } from '../../core/tokens.ts'
import type { Dispatch, State } from '../../state.ts'
import {
  ADVANCED_FLOW_NOTES,
  KV_FORMATS_BRIEF,
  SIM_PRESETS,
  buildCoreFlows,
  buildDiagramNodeMap,
  buildHiSparseTopology,
  buildOperatorCards,
  defaultSparseSequence,
  simulateResidencyStep,
  type CoreFlowId,
  type DiagramNodeId,
  type OperatorKind,
  type SparseSequenceStep,
} from '../../features/hisparse/hisparseOverview.ts'
import { HiSparseDiagram } from './HiSparseDiagram.tsx'
import shared from '../../styles/sharedControls.module.css'
import panelStyles from './HiSparsePanels.module.css'
import styles from './HiSparsePage.module.css'

const MODELS: readonly Model[] = ['mla', 'gqa', 'mqa', 'mha']
const KIND_FILTERS: readonly ('all' | OperatorKind)[] = ['all', 'AscendC', 'Triton', 'ACL DMA', 'MemFabric']
const SIM_ALL_TOKENS = Array.from({ length: 16 }, (_, i) => i)

export function HiSparsePage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const c = state.config
  const error = validate(c)
  const change = (changes: Partial<Config>) => dispatch({ type: 'configure', changes })

  const changeColocatedParallel = (changes: Partial<Config>) => {
    change({ ...changes, dcp: 1 })
  }

  const changePrefillParallel = (changes: Partial<Config>) => {
    const nextTp = changes.tp ?? c.tp
    const nextPcp = changes.pcp ?? c.pcp
    const nextDcp = changes.dcp ?? c.dcp
    const dcpValid =
      nextPcp === 1
        ? Number.isInteger(nextTp) && nextTp > 0 && nextTp % nextDcp === 0
        : [1, nextPcp, nextPcp * nextTp].includes(nextDcp)
    change(dcpValid ? changes : { ...changes, dcp: 1 })
  }

  const seqKey = [
    c.tokens,
    c.blockSize,
    c.split,
    c.hisparseIndexGroupSize,
    c.hisparseGpuSpareBlocks,
    c.hisparseHostPrefixBlocks,
    c.hisparseTopK,
    c.hisparseHotCapacity,
  ].join(':')
  interface SeqUiState {
    key: string
    stepCount: number
    activeStepIdx: number
    activeLayerIdx: number
    customGroupSteps: Record<number, SparseSequenceStep[]>
  }
  const makeDefaultSeq = (key: string): SeqUiState => ({
    key,
    stepCount: 5,
    activeStepIdx: 0,
    activeLayerIdx: 0,
    customGroupSteps: {},
  })
  const [seqState, setSeqState] = useState<SeqUiState>(() => makeDefaultSeq(seqKey))
  const activeSeq = seqState.key === seqKey ? seqState : makeDefaultSeq(seqKey)
  const { stepCount, activeStepIdx, activeLayerIdx, customGroupSteps } = activeSeq
  const updateSeq = (updater: (cur: SeqUiState) => SeqUiState) => {
    setSeqState(prev => updater(prev.key === seqKey ? prev : makeDefaultSeq(seqKey)))
  }

  const topo = buildHiSparseTopology(c, {
    stepCount,
    stepIndex: activeStepIdx,
    layerIndex: activeLayerIdx,
    customGroupSteps,
  })
  const nodeMap = buildDiagramNodeMap(topo)
  const flows = buildCoreFlows(topo)
  const operators = buildOperatorCards(topo)

  const [selectedNodeId, setSelectedNodeId] = useState<DiagramNodeId>('host_source')
  const [activeFlowId, setActiveFlowId] = useState<CoreFlowId>('decode')
  const flowKey = `${topo.split}:${topo.pdTransport}:${activeFlowId}`
  const [flowStep, setFlowStep] = useState<{ key: string; idx: number }>(() => ({ key: flowKey, idx: 0 }))
  const stepIdx = flowStep.key === flowKey ? flowStep.idx : 0
  const setStepIdx = (next: number | ((prev: number) => number)) => {
    setFlowStep(prev => {
      const cur = prev.key === flowKey ? prev.idx : 0
      return { key: flowKey, idx: typeof next === 'function' ? next(cur) : next }
    })
  }
  const [opKindFilter, setOpKindFilter] = useState<'all' | OperatorKind>('all')
  const [presetId, setPresetId] = useState<string>(SIM_PRESETS[0].id)
  const [customTopK, setCustomTopK] = useState<number[] | null>(null)

  const selectMatrixCell = (layerIdx: number, decodeStepIdx: number) => {
    updateSeq(cur => ({
      ...cur,
      activeLayerIdx: Math.max(0, Math.min(topo.numLayers - 1, layerIdx)),
      activeStepIdx: Math.max(0, Math.min(cur.stepCount - 1, decodeStepIdx)),
    }))
  }

  const stepByLayer = (delta: -1 | 1) => {
    const total = stepCount * topo.numLayers
    const curPos = topo.sparseTrajectory.activeStepIndex * topo.numLayers + topo.layerIndex
    const next = Math.max(0, Math.min(total - 1, curPos + delta))
    updateSeq(cur => ({
      ...cur,
      activeStepIdx: Math.floor(next / topo.numLayers),
      activeLayerIdx: next % topo.numLayers,
    }))
  }

  const stepByToken = (delta: -1 | 1) => {
    updateSeq(cur => ({
      ...cur,
      activeStepIdx: Math.max(0, Math.min(cur.stepCount - 1, cur.activeStepIdx + delta)),
    }))
  }

  const addDecodeToken = () => {
    updateSeq(cur => {
      const nextCount = cur.stepCount + 1
      return { ...cur, stepCount: nextCount, activeStepIdx: nextCount - 1 }
    })
  }

  const toggleDiagramToken = (tok: number) => {
    const groupId = topo.groupId
    const stepIdxNow = topo.sparseTrajectory.activeStepIndex
    const promptTokens = topo.numTokens
    const blkSize = topo.blockSize
    const maxK = topo.topK
    const queryTok = topo.sparseStep.queryToken
    const gpuCopies = Array.from({ length: topo.gpuSpareBlocks }, (_, i) => i)
    updateSeq(curSeq => {
      const curStepCount = curSeq.stepCount
      const existing = curSeq.customGroupSteps[groupId]
      const base =
        existing && existing.length >= curStepCount
          ? existing.slice(0, curStepCount)
          : existing && existing.length > 0
            ? [...existing, ...defaultSparseSequence(promptTokens, blkSize, gpuCopies, groupId, curStepCount, maxK).slice(existing.length)]
            : defaultSparseSequence(promptTokens, blkSize, gpuCopies, groupId, curStepCount, maxK)
      const list = base.map(s => ({ ...s, tokens: s.tokens.slice() }))
      const idx = Math.max(0, Math.min(list.length - 1, stepIdxNow))
      const cur = list[idx].tokens
      if (cur.includes(tok)) {
        list[idx].tokens = cur.filter(x => x !== tok)
      } else if (cur.length < maxK) {
        list[idx].tokens = [...cur, tok].sort((a, b) => a - b)
      } else {
        // Keep exact index_topk budget K: drop earliest (preferring non-query token) and insert new token
        const dropIdx = cur.findIndex(x => x !== queryTok)
        const trimmed = cur.filter((_, i) => i !== (dropIdx >= 0 ? dropIdx : 0))
        list[idx].tokens = [...trimmed, tok].sort((a, b) => a - b)
      }
      return { ...curSeq, customGroupSteps: { ...curSeq.customGroupSteps, [groupId]: list } }
    })
  }

  const resetSequence = () => {
    setSeqState(makeDefaultSeq(seqKey))
  }

  const isCustomSequence = Object.keys(customGroupSteps).length > 0 || stepCount !== 5

  const effectiveSelectedNodeId: DiagramNodeId =
    (!topo.split && (selectedNodeId === 'prefill_kv' || selectedNodeId === 'memfabric_link')) ||
    (!topo.hasExternalStore && selectedNodeId === 'ascend_store')
      ? 'host_source'
      : selectedNodeId

  const activeFlow = flows.find(f => f.id === activeFlowId) ?? flows[0]
  const clampedStepIdx = Math.min(stepIdx, activeFlow.steps.length - 1)
  const activeStep = activeFlow.steps[clampedStepIdx]

  const activePreset = SIM_PRESETS.find(p => p.id === presetId) ?? SIM_PRESETS[0]
  const simInput = customTopK ? { ...activePreset.input, queryTopK: [customTopK] } : activePreset.input
  const simResult = simulateResidencyStep(simInput)
  const resolutionByToken = new Map(simResult.resolutions.map(r => [r.token, r]))
  const selectedTokenSet = new Set(simResult.unionTokens)
  const protectedSlotSet = new Set(simResult.protectedHotSlots)
  const swapBySlot = new Map(simResult.compactSwapList.map(s => [s.hotSlot, s]))

  const toggleSimToken = (tok: number) => {
    const base = customTopK ?? simResult.unionTokens.slice()
    const exists = base.includes(tok)
    if (exists && base.length <= 1) return
    const next = exists ? base.filter(x => x !== tok) : [...base, tok].sort((a, b) => a - b)
    setCustomTopK(next)
  }

  const scrollToSection = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const coreOps = operators.filter(o => o.tier === 'core' && (opKindFilter === 'all' || o.kind === opKindFilter))
  const advancedOps = operators.filter(o => o.tier === 'advanced' && (opKindFilter === 'all' || o.kind === opKindFilter))

  return (
    <div className={shared.page}>
      {/* Shared Global Config Card */}
      <section className={`${shared.card} ${styles.configCard}`}>
        <div className={styles.configRowPrimary}>
          <div className={shared.cfgGroup}>
            <span>部署</span>
            <div className={shared.segSwitch} role="radiogroup" aria-label="部署方式">
              <label>
                <input type="radio" name="hs-split" checked={!c.split} onChange={() => change({ split: false, dcp: 1 })} />
                <span>PD 混部</span>
              </label>
              <label>
                <input
                  type="radio"
                  name="hs-split"
                  checked={c.split}
                  onChange={() => change({ split: true, decodeBlockSize: c.blockSize })}
                />
                <span>PD 分离</span>
              </label>
            </div>
          </div>

          <div className={shared.cfgGroup}>
            <span>模型</span>
            <div className={shared.segSwitch} role="radiogroup" aria-label="注意力模型">
              {MODELS.map(m => (
                <label key={m}>
                  <input type="radio" name="hs-model" checked={c.model === m} onChange={() => change({ model: m })} />
                  <span>{m.toUpperCase()}</span>
                </label>
              ))}
            </div>
          </div>

          {c.split && (
            <div className={shared.cfgGroup}>
              <span>传输</span>
              <div className={shared.segSwitch} role="radiogroup" aria-label="P 到 D 传输协议">
                <label>
                  <input type="radio" name="hs-lw" checked={c.layerwise} onChange={() => change({ layerwise: true })} />
                  <span>Push</span>
                </label>
                <label>
                  <input type="radio" name="hs-lw" checked={!c.layerwise} onChange={() => change({ layerwise: false })} />
                  <span>Pull</span>
                </label>
              </div>
            </div>
          )}

          {topo.canToggleSharedHost && (
            <div className={shared.cfgGroup}>
              <span>Host 池</span>
              <div className={shared.segSwitch} role="radiogroup" aria-label="混部 Host 池模式">
                <label>
                  <input
                    type="radio"
                    name="hs-sh"
                    checked={!c.hisparseSharedHost}
                    onChange={() => change({ hisparseSharedHost: false })}
                  />
                  <span>私有</span>
                </label>
                <label>
                  <input
                    type="radio"
                    name="hs-sh"
                    checked={c.hisparseSharedHost}
                    onChange={() => change({ hisparseSharedHost: true })}
                  />
                  <span>TP 共享</span>
                </label>
              </div>
            </div>
          )}

          <div className={shared.cfgGroup}>
            <span>外部池</span>
            <div className={shared.segSwitch} role="radiogroup" aria-label="AscendStore 全局共池">
              <label>
                <input type="radio" name="hs-pool" checked={!c.kvPool} onChange={() => change({ kvPool: false })} />
                <span>关</span>
              </label>
              <label>
                <input type="radio" name="hs-pool" checked={c.kvPool} onChange={() => change({ kvPool: true })} />
                <span>AscendStore</span>
              </label>
            </div>
          </div>

          <label className={shared.numField} title="Prefill 输入 Prompt 长度（Token 0 .. P-1）；Decode Token 可无限续写">
            <span>Prompt Tokens</span>
            <input
              type="number"
              min={1}
              max={corpusLength(c.corpus)}
              value={Number.isNaN(c.tokens) ? '' : c.tokens}
              onChange={e => change({ tokens: e.target.valueAsNumber })}
            />
          </label>

          <label className={shared.numField} title="P 与 D 的 kernel block_size 必须一致">
            <span>block_size</span>
            <input
              type="number"
              min={1}
              value={Number.isNaN(c.blockSize) ? '' : c.blockSize}
              onChange={e => change({ blockSize: e.target.valueAsNumber, decodeBlockSize: e.target.valueAsNumber })}
            />
          </label>

          <label className={shared.numField} title="模型层数（1..30），下方执行矩阵全量铺开 Layers × Decode Tokens">
            <span>Layers</span>
            <input
              type="number"
              min={1}
              max={limits.hisparseLayers}
              value={Number.isNaN(c.hisparseLayers) ? '' : c.hisparseLayers}
              onChange={e => change({ hisparseLayers: e.target.valueAsNumber })}
            />
          </label>

          <div className={shared.cfgGroup}>
            <span>IndexGroup</span>
            <div className={shared.segSwitch} role="radiogroup" aria-label="索引共享分组">
              <label>
                <input
                  type="radio"
                  name="hs-ig"
                  checked={c.hisparseIndexGroupSize === 4}
                  onChange={() => change({ hisparseIndexGroupSize: 4 })}
                />
                <span>1+3 共享</span>
              </label>
              <label>
                <input
                  type="radio"
                  name="hs-ig"
                  checked={c.hisparseIndexGroupSize === 1}
                  onChange={() => change({ hisparseIndexGroupSize: 1 })}
                />
                <span>每层独立</span>
              </label>
            </div>
          </div>
        </div>

        <div className={styles.configRowParallel}>
          {c.split ? (
            <>
              <div className={styles.parallelSide}>
                <b className={styles.sidePrefill}>Prefill</b>
                <label>
                  DP
                  <input
                    type="number"
                    min={1}
                    max={limits.dp}
                    value={Number.isNaN(c.dp) ? '' : c.dp}
                    onChange={e => change({ dp: e.target.valueAsNumber })}
                  />
                </label>
                <label>
                  TP
                  <input
                    type="number"
                    min={1}
                    max={limits.tp}
                    value={Number.isNaN(c.tp) ? '' : c.tp}
                    onChange={e => changePrefillParallel({ tp: e.target.valueAsNumber })}
                  />
                </label>
                <label>
                  PCP
                  <input
                    type="number"
                    min={1}
                    max={limits.pcp}
                    value={Number.isNaN(c.pcp) ? '' : c.pcp}
                    onChange={e => changePrefillParallel({ pcp: e.target.valueAsNumber })}
                  />
                </label>
                <label>
                  DCP
                  <input
                    type="number"
                    min={1}
                    max={limits.dcp}
                    value={Number.isNaN(c.dcp) ? '' : c.dcp}
                    onChange={e => change({ dcp: e.target.valueAsNumber })}
                  />
                </label>
                <label>
                  interleave
                  <input
                    type="number"
                    min={1}
                    value={Number.isNaN(c.interleave) ? '' : c.interleave}
                    onChange={e => change({ interleave: e.target.valueAsNumber })}
                  />
                </label>
              </div>
              <div className={shared.divider} />
              <div className={styles.parallelSide}>
                <b className={styles.sideDecode}>Decode · HiSparse</b>
                <label>
                  DP
                  <input
                    type="number"
                    min={1}
                    max={limits.dp}
                    value={Number.isNaN(c.decodeDP) ? '' : c.decodeDP}
                    onChange={e => change({ decodeDP: e.target.valueAsNumber })}
                  />
                </label>
                <label>
                  TP
                  <input
                    type="number"
                    min={1}
                    max={limits.tp}
                    value={Number.isNaN(c.decodeTP) ? '' : c.decodeTP}
                    onChange={e => change({ decodeTP: e.target.valueAsNumber, decodePCP: 1, decodeDCP: 1 })}
                  />
                </label>
                <span className={styles.fixedTag}>PCP=1</span>
                <span className={styles.fixedTag}>DCP=1</span>
              </div>
            </>
          ) : (
            <div className={styles.parallelSide}>
              <b className={styles.sideUnified}>混部 · HiSparse</b>
              <label>
                DP
                <input
                  type="number"
                  min={1}
                  max={limits.dp}
                  value={Number.isNaN(c.dp) ? '' : c.dp}
                  onChange={e => change({ dp: e.target.valueAsNumber })}
                />
              </label>
              <label>
                TP
                <input
                  type="number"
                  min={1}
                  max={limits.tp}
                  value={Number.isNaN(c.tp) ? '' : c.tp}
                  onChange={e => changeColocatedParallel({ tp: e.target.valueAsNumber })}
                />
              </label>
              <label>
                PCP
                <input
                  type="number"
                  min={1}
                  max={limits.pcp}
                  value={Number.isNaN(c.pcp) ? '' : c.pcp}
                  onChange={e => changeColocatedParallel({ pcp: e.target.valueAsNumber })}
                />
              </label>
              <span className={styles.fixedTag}>DCP=1</span>
            </div>
          )}
        </div>

        <div className={styles.configRowInternal}>
          <b className={styles.sideInternal}>HiSparse 内部输入</b>
          <label
            className={styles.internalField}
            title={
              c.split
                ? 'Decode GPU BlockPool 富余块数：_promote_imported_pages 按 spare = free - watermark 从头晋升前 k 块（Block 0..k-1）到 Resident；0 表示全在 Host'
                : 'GPU BlockPool 未被驱逐的非尾页数：_release_host_synced_pages 按尾优先逆序 [N-3..0] unpin 入 free_block_queue，队头 FIFO 先驱逐靠后页，剩余前 k 块（Block 0..k-1）存活在 Resident；0 表示全驱逐'
            }
          >
            <span>BlockPool 留存/晋升块</span>
            <input
              type="number"
              min={0}
              max={limits.hisparseGpuSpareBlocks}
              value={Number.isNaN(c.hisparseGpuSpareBlocks) ? '' : c.hisparseGpuSpareBlocks}
              onChange={e => change({ hisparseGpuSpareBlocks: e.target.valueAsNumber })}
            />
            <small className={styles.inputHint}>
              {c.split ? 'spare 晋升前 k 块' : '尾优先 unpin 留前 k 块'}
            </small>
          </label>

          <label
            className={styles.internalField}
            title="本地 Host 前缀缓存命中块数（HiSparseCoordinator.record_host_prefix_hit）：Block 0..h-1 直接复用 Host 块并触发 request_hot_buffer()；其中仍在 gpu_copies 的块会经 _revive_gpu_copies 复活为 Resident Copy"
          >
            <span>Host 前缀命中块</span>
            <input
              type="number"
              min={0}
              max={Math.max(1, Math.ceil((c.tokens || 1) / (c.blockSize || 1)))}
              value={Number.isNaN(c.hisparseHostPrefixBlocks) ? '' : c.hisparseHostPrefixBlocks}
              onChange={e => change({ hisparseHostPrefixBlocks: e.target.valueAsNumber })}
            />
            <small className={styles.inputHint}>record_host_prefix_hit</small>
          </label>

          <label
            className={styles.internalField}
            title="稀疏注意力每条 Query 选出的 Top-K 数量（index_topk，即 global_indices 宽度，含 Resident + Hot + Host）"
          >
            <span>Top-K</span>
            <input
              type="number"
              min={1}
              max={limits.hisparseTopK}
              value={Number.isNaN(c.hisparseTopK) ? '' : c.hisparseTopK}
              onChange={e => change({ hisparseTopK: e.target.valueAsNumber })}
            />
          </label>

          <label
            className={styles.internalField}
            title="单请求 Hot 缓冲池总槽位数（device_buffer_size）：vLLM 硬要求 ≥ max_query_len × Top-K，默认 (max_query_len + 1) × Top-K"
          >
            <span>Hot 容量</span>
            <input
              type="number"
              min={2}
              max={limits.hisparseHotCapacity}
              value={Number.isNaN(c.hisparseHotCapacity) ? '' : c.hisparseHotCapacity}
              onChange={e => change({ hisparseHotCapacity: e.target.valueAsNumber })}
            />
            <small className={styles.inputHint}>
              {Math.ceil(topo.hotCapacity / topo.blockSize)} HMA {Math.ceil(topo.hotCapacity / topo.blockSize) > 1 ? 'pages' : 'page'}
              {topo.hotPaddingRows > 0 ? ` (+${topo.hotPaddingRows} pad)` : ''}
            </small>
          </label>

          {topo.hotCapacity < topo.topK && (
            <span className={styles.ratioWarn} title="vLLM runtime.py: device_buffer_size >= max_decode_query_len * index_topk">
              Hot &lt; Top-K 非法
            </span>
          )}
          {topo.hotCapacity === topo.topK && (
            <span className={styles.ratioTight} title="Hot 容量等于 Top-K，全冷步骤无跨步 LRU 余量">
              0 LRU 余量
            </span>
          )}

          <span
            className={styles.fixedTag}
            title="vllm/v1/hisparse/types.py 硬编码常量：Resident 末尾硬 Pin 2 块（防止跨页/异步调度下 in-flight 写入页被提前 unpin 覆写）"
          >
            ACTIVE_TAIL_PAGES=2（Resident 尾页 Pin 2 块）
          </span>
        </div>

        {error && <div className={styles.cfgError} role="alert">{error}</div>}
      </section>

      {/* Section 1: Core Architecture Diagram */}
      <section id="hisparse-arch" className={shared.card}>
        <div className={shared.sectionHead}>
          <h2>核心结构</h2>
        </div>

        <HiSparseDiagram
          topo={topo}
          nodeMap={nodeMap}
          selectedId={effectiveSelectedNodeId}
          onSelect={setSelectedNodeId}
          onToggleToken={toggleDiagramToken}
          onSelectCell={selectMatrixCell}
          onStepLayer={stepByLayer}
          onStepToken={stepByToken}
          onAddToken={addDecodeToken}
          onResetSequence={resetSequence}
          isCustomSequence={isCustomSequence}
        />

        <details className={styles.progressiveBox}>
          <summary>KV 字节布局（C8 656B / BF16 1152B）</summary>
          <div className={styles.formatGrid}>
            {KV_FORMATS_BRIEF.map(fmt => (
              <div key={fmt.title} className={styles.formatCard}>
                <div className={styles.formatHead}>
                  <strong>{fmt.title}</strong>
                  <code>{fmt.totalBytes} B</code>
                </div>
                <div className={styles.byteBar}>
                  {fmt.segments.map(seg => (
                    <div
                      key={seg.label}
                      className={styles.byteSeg}
                      style={{ flexGrow: seg.bytes, background: seg.color }}
                      title={`${seg.label}: ${seg.bytes} B`}
                    >
                      <span>{seg.bytes}B</span>
                    </div>
                  ))}
                </div>
                <div className={styles.byteLegend}>
                  {fmt.segments.map(seg => (
                    <span key={seg.label}>
                      <i style={{ background: seg.color }} />
                      {seg.label}
                    </span>
                  ))}
                </div>
                <p>{fmt.note}</p>
              </div>
            ))}
          </div>
        </details>
      </section>

      {/* Section 2: Core Flows */}
      <section id="hisparse-flow" className={shared.card}>
        <div className={shared.sectionHead}>
          <h2>核心流程</h2>
          <div className={styles.flowTabs} role="tablist" aria-label="核心流程选择">
            {flows.map(f => (
              <button
                key={f.id}
                type="button"
                role="tab"
                aria-selected={f.id === activeFlow.id}
                className={`${styles.flowTab}${f.id === activeFlow.id ? ` ${styles.flowTabActive}` : ''}`}
                onClick={() => setActiveFlowId(f.id)}
              >
                {f.title}
              </button>
            ))}
          </div>
        </div>

        <div className={styles.stepperBar}>
          <div className={styles.stepPills}>
            {activeFlow.steps.map((step, i) => (
              <div key={step.id} className={styles.stepPillWrap}>
                {i > 0 && <span className={styles.stepConnector}>→</span>}
                <button
                  type="button"
                  className={`${styles.stepPill}${i === clampedStepIdx ? ` ${styles.stepPillActive}` : i < clampedStepIdx ? ` ${styles.stepPillDone}` : ''}`}
                  onClick={() => setStepIdx(i)}
                >
                  <span className={styles.stepNum}>{step.index}</span>
                  <span>{step.title}</span>
                </button>
              </div>
            ))}
          </div>
          <div className={styles.stepNavBtns}>
            <button type="button" disabled={clampedStepIdx === 0} onClick={() => setStepIdx(i => Math.max(0, i - 1))}>
              上一步
            </button>
            <button
              type="button"
              disabled={clampedStepIdx >= activeFlow.steps.length - 1}
              onClick={() => setStepIdx(i => Math.min(activeFlow.steps.length - 1, i + 1))}
            >
              下一步
            </button>
          </div>
        </div>

        <div className={styles.stepDetailCard}>
          <div className={styles.stepDetailHead}>
            <strong>{activeStep.title}</strong>
            <span className={styles.actorBadge}>{activeStep.actor}</span>
          </div>
          <p className={styles.stepSummary}>{activeStep.summary}</p>
          <div className={styles.dataFlowLine}>
            <code>{activeStep.dataFlow}</code>
          </div>
          <div className={styles.stepMetaRow}>
            <div className={styles.stepMetaGroup}>
              {activeStep.highlightIds.map(id => (
                <button
                  key={id}
                  type="button"
                  className={styles.inlineNodeLink}
                  onClick={() => {
                    setSelectedNodeId(id)
                    scrollToSection('hisparse-arch')
                  }}
                >
                  {nodeMap[id].name}
                </button>
              ))}
            </div>
            <div className={styles.stepMetaGroup}>
              {activeStep.ops.map(op => <code key={op} className={styles.opMiniPill}>{op}</code>)}
            </div>
          </div>
          <details className={styles.moreDetails}>
            <summary>进阶说明</summary>
            <p className={styles.detailBody}>{activeStep.advancedNote}</p>
          </details>
        </div>

        {/* Residency & LRU Simulator */}
        <div className={panelStyles.simBox}>
          <div className={panelStyles.simHead}>
            <h3>Decode 命中与 LRU 回填演示</h3>
            <div className={panelStyles.simPresets}>
              {SIM_PRESETS.map(p => (
                <button
                  key={p.id}
                  type="button"
                  className={`${panelStyles.presetBtn}${presetId === p.id && !customTopK ? ` ${panelStyles.presetBtnOn}` : ''}`}
                  onClick={() => { setPresetId(p.id); setCustomTopK(null) }}
                >
                  {p.title}
                </button>
              ))}
            </div>
          </div>

          <p className={panelStyles.simExplain}>
            {customTopK ? '自定义 Top-K（点击 Token 增删）' : activePreset.summary}
          </p>

          <div className={panelStyles.tokenGrid}>
            {SIM_ALL_TOKENS.map(tok => {
              const res = resolutionByToken.get(tok)
              const isSelected = selectedTokenSet.has(tok)
              const isResident = simInput.residentTokens.includes(tok)
              return (
                <button
                  key={tok}
                  type="button"
                  className={`${panelStyles.tokChip}${
                    res ? ` ${panelStyles[`tok_${res.status}`]}` : isResident ? ` ${panelStyles.tokResidentIdle}` : ''
                  }`}
                  aria-pressed={isSelected}
                  onClick={() => toggleSimToken(tok)}
                >
                  <b>t{tok}</b>
                  <small>{res ? (res.status === 'resident_hit' ? 'Resident' : res.status === 'hot_hit' ? 'Hot' : 'Host') : isResident ? '近期' : 'Host'}</small>
                </button>
              )
            })}
          </div>

          <div className={panelStyles.simResultGrid}>
            <div className={panelStyles.simPanel}>
              <div className={panelStyles.simPanelHead}>
                <strong>NPU Resident</strong>
                <span className={panelStyles.badgeGreen}>命中 {simResult.hitStats.residentHits}</span>
              </div>
              <div className={panelStyles.slotRow}>
                {simInput.residentTokens.map((tok, i) => {
                  const hit = resolutionByToken.get(tok)?.status === 'resident_hit'
                  return (
                    <div key={tok} className={`${panelStyles.slotBox}${hit ? ` ${panelStyles.slotGreen}` : ''}`}>
                      <small>Res[{i}]</small>
                      <b>t{tok}</b>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={panelStyles.simPanel}>
              <div className={panelStyles.simPanelHead}>
                <strong>NPU Hot（MRU → LRU）</strong>
                <span className={panelStyles.badgeBlue}>命中 {simResult.hitStats.hotHits}</span>
              </div>
              <div className={panelStyles.slotRow}>
                {simInput.initialHotSlots.map((beforeTok, slot) => {
                  const isProtected = protectedSlotSet.has(slot)
                  const swap = swapBySlot.get(slot)
                  const afterTok = simResult.finalHotSlots[slot]
                  return (
                    <div
                      key={slot}
                      className={`${panelStyles.slotBox}${isProtected ? ` ${panelStyles.slotBlue}` : swap ? ` ${panelStyles.slotOrange}` : ''}`}
                    >
                      <small>Hot[{slot}]</small>
                      {swap ? (
                        <>
                          <del>t{beforeTok}</del>
                          <b>→ t{afterTok}</b>
                        </>
                      ) : (
                        <>
                          <b>t{beforeTok}</b>
                          <em>{isProtected ? '保护' : '空闲'}</em>
                        </>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={panelStyles.simPanel}>
              <div className={panelStyles.simPanelHead}>
                <strong>Host 回填</strong>
                <span className={panelStyles.badgeOrange}>{simResult.compactSwapList.length} 行</span>
              </div>
              {simResult.compactSwapList.length === 0 ? (
                <p className={panelStyles.simEmpty}>全命中，<code>swap_counts = 0</code></p>
              ) : (
                <div className={panelStyles.swapList}>
                  {simResult.compactSwapList.map(item => (
                    <div key={`${item.hostRow}-${item.hotSlot}`} className={panelStyles.swapItem}>
                      <code>Host[t{item.hostRow}]</code>
                      <span>→</span>
                      <code>Hot[{item.hotSlot}]</code>
                      {item.evictedToken !== null && <small>踢 t{item.evictedToken}</small>}
                    </div>
                  ))}
                </div>
              )}
              {simResult.overflowCount > 0 && (
                <p className={panelStyles.simWarn}>演示 Hot 4 槽，另有 {simResult.overflowCount} 行溢出。</p>
              )}
            </div>
          </div>
        </div>

        <details className={styles.progressiveBox}>
          <summary>进阶机制（投机保护 / Mirror 重叠 / Tag 失效 / A3 vs A5）</summary>
          <div className={panelStyles.qaGrid}>
            {ADVANCED_FLOW_NOTES.map(note => (
              <div key={note.title} className={panelStyles.qaCard}>
                <strong>{note.title}</strong>
                <p>{note.body}</p>
              </div>
            ))}
          </div>
        </details>
      </section>

      {/* Section 3: Core Operators */}
      <section id="hisparse-ops" className={shared.card}>
        <div className={shared.sectionHead}>
          <h2>核心算子</h2>
          <div className={panelStyles.kindFilter} role="group" aria-label="按实现类型筛选算子">
            {KIND_FILTERS.map(kind => (
              <button
                key={kind}
                type="button"
                className={`${panelStyles.filterPill}${opKindFilter === kind ? ` ${panelStyles.filterPillOn}` : ''}`}
                onClick={() => setOpKindFilter(kind)}
              >
                {kind === 'all' ? '全部' : kind}
              </button>
            ))}
          </div>
        </div>

        <div className={panelStyles.opGrid}>
          {coreOps.map(op => (
            <article key={op.id} className={`${panelStyles.opCard}${op.active ? '' : ` ${panelStyles.opCardInactive}`}`}>
              <div className={panelStyles.opCardTop}>
                <span className={panelStyles.opStepTag}>{op.stepTag}</span>
                <div className={panelStyles.opBadges}>
                  <span className={`${panelStyles.kindBadge} ${panelStyles[`kind_${op.kind.replace(/\s+/g, '')}`]}`}>{op.kind}</span>
                  <span className={op.active ? panelStyles.statusOn : panelStyles.statusOff}>
                    {op.active ? '启用' : '未启用'}
                  </span>
                </div>
              </div>
              <h3 className={panelStyles.opName}><code>{op.shortName}</code></h3>
              <p className={panelStyles.opOneLiner}>{op.oneLiner}</p>
              <details className={styles.moreDetails}>
                <summary>详情与源码</summary>
                <p className={styles.detailBody}><code>{op.name}</code></p>
                <p className={styles.detailBody}>{op.detail}</p>
                <div className={styles.sourceList}><code>{op.sourcePath}</code></div>
              </details>
            </article>
          ))}
        </div>

        <details className={styles.progressiveBox}>
          <summary>进阶算子（{advancedOps.length} 项）</summary>
          <div className={panelStyles.opGrid} style={{ marginTop: 12 }}>
            {advancedOps.map(op => (
              <article key={op.id} className={panelStyles.opCard}>
                <div className={panelStyles.opCardTop}>
                  <span className={panelStyles.opStepTag}>{op.stepTag}</span>
                  <span className={`${panelStyles.kindBadge} ${panelStyles[`kind_${op.kind.replace(/\s+/g, '')}`]}`}>{op.kind}</span>
                </div>
                <h3 className={panelStyles.opName}><code>{op.shortName}</code></h3>
                <p className={panelStyles.opOneLiner}>{op.oneLiner}</p>
                <details className={styles.moreDetails}>
                  <summary>详情与源码</summary>
                  <p className={styles.detailBody}>{op.detail}</p>
                  <div className={styles.sourceList}><code>{op.sourcePath}</code></div>
                </details>
              </article>
            ))}
          </div>
        </details>
      </section>
    </div>
  )
}
