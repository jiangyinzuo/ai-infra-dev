import { useEffect, useState } from 'react'
import {
  ADVANCED_FLOW_NOTES,
  CORE_COMPARISON,
  KV_FORMATS_BRIEF,
  SIM_PRESETS,
  buildArchNodes,
  buildCoreFlows,
  buildModeHeader,
  buildOperatorCards,
  defaultHiSparseConfig,
  simulateResidencyStep,
  type ArchNode,
  type CoreFlowId,
  type HiSparseViewConfig,
  type OperatorKind,
} from '../features/hisparseOverview.ts'
import styles from './HiSparsePage.module.css'

const KIND_FILTERS: readonly ('all' | OperatorKind)[] = ['all', 'AscendC', 'Triton', 'ACL DMA', 'MemFabric']
const SIM_ALL_TOKENS = Array.from({ length: 16 }, (_, i) => i)

export function HiSparsePage() {
  const [cfg, setCfg] = useState<HiSparseViewConfig>(defaultHiSparseConfig)
  const [selectedNodeId, setSelectedNodeId] = useState<string>('npu_hot')
  const [activeFlowId, setActiveFlowId] = useState<CoreFlowId>('decode')
  const [stepIdx, setStepIdx] = useState<number>(0)
  const [opKindFilter, setOpKindFilter] = useState<'all' | OperatorKind>('all')

  // Interactive micro-simulator state
  const [presetId, setPresetId] = useState<string>(SIM_PRESETS[0].id)
  const [customTopK, setCustomTopK] = useState<number[] | null>(null)

  const header = buildModeHeader(cfg)
  const archNodes = buildArchNodes(cfg)
  const flows = buildCoreFlows(cfg)
  const operators = buildOperatorCards(cfg)

  const activeNode: ArchNode = archNodes.find(n => n.id === selectedNodeId) ?? archNodes[0]
  const activeFlow = flows.find(f => f.id === activeFlowId) ?? flows[0]
  const clampedStepIdx = Math.min(stepIdx, activeFlow.steps.length - 1)
  const activeStep = activeFlow.steps[clampedStepIdx]

  useEffect(() => {
    if (!archNodes.some(n => n.id === selectedNodeId)) {
      setSelectedNodeId(archNodes[0].id)
    }
  }, [cfg.mode, cfg.pdTransport])

  useEffect(() => {
    setStepIdx(0)
  }, [cfg.mode, cfg.pdTransport, activeFlowId])

  const activePreset = SIM_PRESETS.find(p => p.id === presetId) ?? SIM_PRESETS[0]
  const simInput = customTopK
    ? { ...activePreset.input, queryTopK: [customTopK] }
    : activePreset.input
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

  const selectPreset = (id: string) => {
    setPresetId(id)
    setCustomTopK(null)
  }

  const coreOps = operators.filter(o => o.tier === 'core' && (opKindFilter === 'all' || o.kind === opKindFilter))
  const advancedOps = operators.filter(o => o.tier === 'advanced' && (opKindFilter === 'all' || o.kind === opKindFilter))

  const npuNodes = archNodes.filter(n => n.zone === 'decode-npu')
  const hostNode = archNodes.find(n => n.zone === 'decode-host')!
  const prefillNode = archNodes.find(n => n.zone === 'prefill')
  const linkNode = archNodes.find(n => n.zone === 'interconnect')

  const scrollToSection = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const renderArchCard = (node: ArchNode) => {
    const isSelected = node.id === activeNode.id
    return (
      <button
        key={node.id}
        type="button"
        className={`${styles.archCard} ${styles[`accent_${node.accent}`]}${isSelected ? ` ${styles.archCardSelected}` : ''}`}
        onClick={() => setSelectedNodeId(node.id)}
      >
        <div className={styles.archCardTop}>
          <strong>{node.name}</strong>
          <span className={styles.archTag}>{node.tag}</span>
        </div>
        <p>{node.shortDesc}</p>
      </button>
    )
  }

  return (
    <div className={styles.page}>
      {/* Top Hero & Mode Toggle */}
      <section className={styles.hero}>
        <div className={styles.heroTop}>
          <div>
            <h1>HiSparse 核心图解</h1>
            <p className={styles.heroSub}>先抓主干：用 Host DRAM 装全历史 KV，用 NPU 留小热集，Decode 按 Top-K 稀疏拉回</p>
          </div>
          <div className={styles.modeControls}>
            <div className={styles.modeSwitch} role="radiogroup" aria-label="HiSparse 部署模式">
              <label>
                <input
                  type="radio"
                  name="hisparse-mode"
                  value="colocated"
                  checked={cfg.mode === 'colocated'}
                  onChange={() => setCfg(prev => ({ ...prev, mode: 'colocated' }))}
                />
                <span>PD 混部（Colocated）</span>
              </label>
              <label>
                <input
                  type="radio"
                  name="hisparse-mode"
                  value="disaggregated"
                  checked={cfg.mode === 'disaggregated'}
                  onChange={() => setCfg(prev => ({ ...prev, mode: 'disaggregated' }))}
                />
                <span>PD 分离（Disaggregated）</span>
              </label>
            </div>
            {cfg.mode === 'disaggregated' && (
              <div className={styles.subSwitch} role="radiogroup" aria-label="P 到 D 传输方式">
                <span className={styles.subSwitchLabel}>P→D 传输</span>
                <label>
                  <input
                    type="radio"
                    name="hisparse-pd-transport"
                    value="push"
                    checked={cfg.pdTransport === 'push'}
                    onChange={() => setCfg(prev => ({ ...prev, pdTransport: 'push' }))}
                  />
                  <span>Layerwise Push</span>
                </label>
                <label>
                  <input
                    type="radio"
                    name="hisparse-pd-transport"
                    value="pull"
                    checked={cfg.pdTransport === 'pull'}
                    onChange={() => setCfg(prev => ({ ...prev, pdTransport: 'pull' }))}
                  />
                  <span>MemFabric Pull</span>
                </label>
              </div>
            )}
          </div>
        </div>

        <p className={styles.oneLiner}>{header.oneLiner}</p>

        <div className={styles.heroFooter}>
          <div className={styles.highlights}>
            {header.highlights.map(h => (
              <div key={h.label} className={`${styles.highlightPill} ${styles[`tone_${h.tone}`]}`}>
                <span>{h.label}</span>
                <strong>{h.value}</strong>
              </div>
            ))}
          </div>
          <div className={styles.jumpLinks}>
            <button type="button" onClick={() => scrollToSection('hisparse-arch')}>一、核心结构</button>
            <button type="button" onClick={() => scrollToSection('hisparse-flow')}>二、核心流程</button>
            <button type="button" onClick={() => scrollToSection('hisparse-ops')}>三、核心算子</button>
          </div>
        </div>
      </section>

      {/* Section 1: Core Architecture */}
      <section id="hisparse-arch" className={styles.section}>
        <div className={styles.sectionHead}>
          <div>
            <h2>一、核心结构</h2>
            <p>点击任意模块卡片查看职责。切换顶部「PD 混部 / PD 分离」，观察 Prefill 与 Host 池的归属变化。</p>
          </div>
          <span className={styles.modeChip}>{header.title}</span>
        </div>

        {/* Visual Topology Diagram */}
        {cfg.mode === 'colocated' ? (
          <div className={styles.colocatedBoard}>
            <div className={styles.tierBox}>
              <div className={styles.tierHeader}>
                <span className={styles.tierBadgeNpu}>NPU HBM</span>
                <strong>高速显存层：只留轻量 Indexer + 近期窗口 + 固定热点槽</strong>
              </div>
              <div className={styles.npuGrid}>
                {npuNodes.map(renderArchCard)}
              </div>
            </div>

            <div className={styles.bridgeStrip} aria-hidden="true">
              <span className={styles.arrowDown}>↓ 新 KV 异步 D2H 镜像（swap_blocks_batch）</span>
              <span className={styles.arrowUp}>↑ Decode 缺失行稀疏 H2D 回填（C8 Overlap / Gather）</span>
            </div>

            <div className={`${styles.tierBox} ${styles.tierBoxHost}`}>
              <div className={styles.tierHeader}>
                <span className={styles.tierBadgeHost}>Host DRAM</span>
                <strong>大容量主机内存层：保存全量历史 Main KV，并映射到 NPU 地址空间直读</strong>
              </div>
              {renderArchCard(hostNode)}
            </div>
          </div>
        ) : (
          <div className={styles.pdBoard}>
            <div className={styles.pdColPrefill}>
              <div className={styles.tierHeader}>
                <span className={styles.tierBadgeQ}>Prefill 节点</span>
                <strong>不启 HiSparse</strong>
              </div>
              {prefillNode && renderArchCard(prefillNode)}
              <p className={styles.pdSmallNote}>
                Prefill 节点只跑普通稀疏注意力，避免 Prefill 阶段背负 Host 镜像与热表管理开销。
              </p>
            </div>

            <div className={styles.pdColLink}>
              <div className={styles.linkArrows}>
                <span>Indexer KV ══▶ 全 D 卡 NPU</span>
                <span>Main KV ══▶ D0 Shared Host</span>
              </div>
              {linkNode && renderArchCard(linkNode)}
            </div>

            <div className={styles.pdColDecode}>
              <div className={styles.tierHeader}>
                <span className={styles.tierBadgeCache}>Decode 节点</span>
                <strong>仅此处启用 HiSparse（PP=1, PCP=1, DCP=1）</strong>
              </div>
              <div className={styles.npuGridCompact}>
                {npuNodes.map(renderArchCard)}
              </div>
              <div className={styles.bridgeStripCompact} aria-hidden="true">
                <span>↓ 仅 D0 D2H 镜像 + TP0 广播</span>
                <span>↑ 全 D 卡通过 DVA 零拷贝读</span>
              </div>
              {renderArchCard(hostNode)}
            </div>
          </div>
        )}

        {/* Selected Component Inspector (concise 3 lines + progressive disclosure) */}
        <div className={styles.inspector}>
          <div className={styles.inspectorHead}>
            <span className={styles.inspectorLabel}>当前选中模块</span>
            <strong>{activeNode.name}</strong>
            <span className={styles.archTag}>{activeNode.tag}</span>
          </div>
          <div className={styles.inspectorGrid}>
            <div><span>核心作用</span><p>{activeNode.shortDesc}</p></div>
            <div><span>存放位置</span><p>{activeNode.where}</p></div>
            <div><span>归属与读写</span><p>{activeNode.owner}</p></div>
          </div>
          <details className={styles.moreDetails}>
            <summary>查看进阶细节与源码位置</summary>
            <p className={styles.detailBody}>{activeNode.detail}</p>
            <div className={styles.sourceList}>
              {activeNode.sourceFiles.map(src => <code key={src}>{src}</code>)}
            </div>
          </details>
        </div>

        {/* Connector Assembly Strip */}
        <div className={styles.connectorStrip}>
          <div className={styles.subTitleRow}>
            <h3>Connector 装配顺序</h3>
            <span className={styles.hintMuted}>vLLM KV Transfer 配置要点</span>
          </div>
          <div className={styles.connectorCards}>
            {header.connectorChain.map(panel => (
              <div key={panel.nodeTitle} className={`${styles.connectorCard}${panel.hasHiSparse ? '' : ` ${styles.connectorCardPlain}`}`}>
                <div className={styles.connectorCardHead}>
                  <strong>{panel.nodeTitle}</strong>
                  <span className={panel.hasHiSparse ? styles.pillOn : styles.pillOff}>
                    {panel.hasHiSparse ? 'HiSparse ON' : '无 HiSparse'}
                  </span>
                </div>
                <div className={styles.chainRow}>
                  {panel.items.map((item, idx) => (
                    <div key={item.name} className={styles.chainStep}>
                      {idx > 0 && <span className={styles.chainArrow}>→</span>}
                      <div className={styles.chainNode}>
                        <code>{item.name}</code>
                        <small>{item.role}</small>
                      </div>
                    </div>
                  ))}
                </div>
                <p className={styles.connectorNote}>{panel.note}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Concise 5-row Comparison Table */}
        <div className={styles.compareWrap}>
          <h3>PD 混部 vs PD 分离 · 5 项关键区别</h3>
          <table className={styles.compareTable}>
            <thead>
              <tr>
                <th>维度</th>
                <th className={cfg.mode === 'colocated' ? styles.activeCol : undefined}>PD 混部（Colocated）</th>
                <th className={cfg.mode === 'disaggregated' ? styles.activeCol : undefined}>PD 分离（Disaggregated）</th>
              </tr>
            </thead>
            <tbody>
              {CORE_COMPARISON.map(row => (
                <tr key={row.topic}>
                  <th>{row.topic}</th>
                  <td className={cfg.mode === 'colocated' ? styles.activeColCell : undefined}>{row.colocated}</td>
                  <td className={cfg.mode === 'disaggregated' ? styles.activeColCell : undefined}>{row.disaggregated}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Progressive disclosure for KV byte format */}
        <details className={styles.progressiveBox}>
          <summary>深入一层：单 Token KV 字节布局（C8 656B vs BF16 1152B）</summary>
          <div className={styles.formatGrid}>
            {KV_FORMATS_BRIEF.map(fmt => (
              <div key={fmt.title} className={styles.formatCard}>
                <div className={styles.formatHead}>
                  <strong>{fmt.title}</strong>
                  <code>{fmt.totalBytes} B / token</code>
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
                      {seg.label} ({seg.bytes}B)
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
      <section id="hisparse-flow" className={styles.section}>
        <div className={styles.sectionHead}>
          <div>
            <h2>二、核心流程</h2>
            <p>先走通 Prefill 和 Decode 两条主线，再用下方小实验直观感受「命中与 LRU 回填」。</p>
          </div>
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
                {f.id === 'prefill' ? 'Prefill 流程' : 'Decode 主链路'}
              </button>
            ))}
          </div>
        </div>

        <p className={styles.flowTagline}>{activeFlow.tagline}</p>

        {/* Stepper Track */}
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
                  <span>{step.title.replace(/^Step \d+\s*·\s*/, '')}</span>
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

        {/* Active Step Card */}
        <div className={styles.stepDetailCard}>
          <div className={styles.stepDetailHead}>
            <strong>{activeStep.title}</strong>
            <span className={styles.actorBadge}>{activeStep.actor}</span>
          </div>
          <p className={styles.stepSummary}>{activeStep.summary}</p>
          <div className={styles.dataFlowLine}>
            <span>数据流向</span>
            <code>{activeStep.dataFlow}</code>
          </div>
          <div className={styles.stepMetaRow}>
            <div className={styles.stepMetaGroup}>
              <span>涉及模块：</span>
              {activeStep.highlightIds.map(id => {
                const node = archNodes.find(n => n.id === id)
                return node ? (
                  <button
                    key={id}
                    type="button"
                    className={styles.inlineNodeLink}
                    onClick={() => {
                      setSelectedNodeId(id)
                      scrollToSection('hisparse-arch')
                    }}
                  >
                    {node.name}
                  </button>
                ) : null
              })}
            </div>
            <div className={styles.stepMetaGroup}>
              <span>关键算子：</span>
              {activeStep.ops.map(op => <code key={op} className={styles.opMiniPill}>{op}</code>)}
            </div>
          </div>
          <details className={styles.moreDetails}>
            <summary>查看这一步的进阶说明</summary>
            <p className={styles.detailBody}>{activeStep.advancedNote}</p>
          </details>
        </div>

        {/* 30-second Residency & LRU Interactive Micro-Simulator */}
        <div className={styles.simBox}>
          <div className={styles.simHead}>
            <div>
              <h3>互动小实验：30 秒看懂 Decode 命中与 LRU 回填</h3>
              <p>点击预设或自由点击下方 Token 号，观察 <code>hisparse_resolve_residency</code> 如何判定命中并替换最老的 Hot 槽。</p>
            </div>
            <div className={styles.simPresets}>
              {SIM_PRESETS.map(p => (
                <button
                  key={p.id}
                  type="button"
                  className={`${styles.presetBtn}${presetId === p.id && !customTopK ? ` ${styles.presetBtnOn}` : ''}`}
                  onClick={() => selectPreset(p.id)}
                >
                  {p.title}
                </button>
              ))}
            </div>
          </div>

          <p className={styles.simExplain}>
            {customTopK ? '自定义 Top-K 模式：点击下方任意 Token 编号即可增删当前选中集合。' : activePreset.summary}
          </p>

          {/* Clickable Token Strip */}
          <div className={styles.tokenPickerRow}>
            <span className={styles.simRowLabel}>Top-K 选中历史 Token</span>
            <div className={styles.tokenGrid}>
              {SIM_ALL_TOKENS.map(tok => {
                const res = resolutionByToken.get(tok)
                const isSelected = selectedTokenSet.has(tok)
                const isResident = simInput.residentTokens.includes(tok)
                return (
                  <button
                    key={tok}
                    type="button"
                    className={`${styles.tokChip}${
                      res
                        ? ` ${styles[`tok_${res.status}`]}`
                        : isResident
                          ? ` ${styles.tokResidentIdle}`
                          : ''
                    }`}
                    aria-pressed={isSelected}
                    onClick={() => toggleSimToken(tok)}
                    title={res ? `Token ${tok}: ${res.locationLabel}` : `点击将 Token ${tok} 加入 Top-K`}
                  >
                    <b>t{tok}</b>
                    <small>{res ? (res.status === 'resident_hit' ? 'Res命中' : res.status === 'hot_hit' ? 'Hot命中' : 'Host拉回') : isResident ? '近期' : 'Host'}</small>
                  </button>
                )
              })}
            </div>
          </div>

          {/* 3-tier Result Strip */}
          <div className={styles.simResultGrid}>
            <div className={styles.simPanel}>
              <div className={styles.simPanelHead}>
                <strong>NPU Resident（近期窗口）</strong>
                <span className={styles.badgeGreen}>命中 {simResult.hitStats.residentHits}</span>
              </div>
              <div className={styles.slotRow}>
                {simInput.residentTokens.map((tok, i) => {
                  const hit = resolutionByToken.get(tok)?.status === 'resident_hit'
                  return (
                    <div key={tok} className={`${styles.slotBox}${hit ? ` ${styles.slotGreen}` : ''}`}>
                      <small>Res[{i}]</small>
                      <b>t{tok}</b>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={styles.simPanel}>
              <div className={styles.simPanelHead}>
                <strong>NPU Hot 槽（左新 MRU → 右老 LRU）</strong>
                <span className={styles.badgeBlue}>命中 {simResult.hitStats.hotHits}</span>
              </div>
              <div className={styles.slotRow}>
                {simInput.initialHotSlots.map((beforeTok, slot) => {
                  const isProtected = protectedSlotSet.has(slot)
                  const swap = swapBySlot.get(slot)
                  const afterTok = simResult.finalHotSlots[slot]
                  return (
                    <div
                      key={slot}
                      className={`${styles.slotBox}${
                        isProtected ? ` ${styles.slotBlue}` : swap ? ` ${styles.slotOrange}` : ''
                      }`}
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
                          <em>{isProtected ? '保护命中' : '空闲保留'}</em>
                        </>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={styles.simPanel}>
              <div className={styles.simPanelHead}>
                <strong>Host 回填计划（swap list）</strong>
                <span className={styles.badgeOrange}>需回填 {simResult.compactSwapList.length} 行</span>
              </div>
              {simResult.compactSwapList.length === 0 ? (
                <p className={styles.simEmpty}>全部命中 NPU，本次 <code>swap_counts = 0</code>，零 Host 读取！</p>
              ) : (
                <div className={styles.swapList}>
                  {simResult.compactSwapList.map(item => (
                    <div key={`${item.hostRow}-${item.hotSlot}`} className={styles.swapItem}>
                      <code>Host[t{item.hostRow}]</code>
                      <span>→</span>
                      <code>Hot[{item.hotSlot}]</code>
                      {item.evictedToken !== null && <small>（淘汰最老 t{item.evictedToken}）</small>}
                    </div>
                  ))}
                </div>
              )}
              {simResult.overflowCount > 0 && (
                <p className={styles.simWarn}>演示 Hot 仅 4 槽，另有 {simResult.overflowCount} 个缺失超出演示容量。</p>
              )}
            </div>
          </div>
        </div>

        {/* Progressive disclosure for advanced flow mechanisms */}
        <details className={styles.progressiveBox}>
          <summary>深入一层：投机解码保护、Mirror 重叠、Tag 失效与 A3/A5 差异</summary>
          <div className={styles.qaGrid}>
            {ADVANCED_FLOW_NOTES.map(note => (
              <div key={note.title} className={styles.qaCard}>
                <strong>{note.title}</strong>
                <p>{note.body}</p>
              </div>
            ))}
          </div>
        </details>
      </section>

      {/* Section 3: Core Operators */}
      <section id="hisparse-ops" className={styles.section}>
        <div className={styles.sectionHead}>
          <div>
            <h2>三、核心算子</h2>
            <p>先掌握最关键的 8 个算子（按功能与当前「{cfg.mode === 'colocated' ? 'PD 混部' : 'PD 分离'}」状态标记），进阶变体收在底部。</p>
          </div>
          <div className={styles.kindFilter} role="group" aria-label="按实现类型筛选算子">
            {KIND_FILTERS.map(kind => (
              <button
                key={kind}
                type="button"
                className={`${styles.filterPill}${opKindFilter === kind ? ` ${styles.filterPillOn}` : ''}`}
                onClick={() => setOpKindFilter(kind)}
              >
                {kind === 'all' ? '全部' : kind}
              </button>
            ))}
          </div>
        </div>

        <div className={styles.opGrid}>
          {coreOps.map(op => (
            <article key={op.id} className={`${styles.opCard}${op.active ? '' : ` ${styles.opCardInactive}`}`}>
              <div className={styles.opCardTop}>
                <span className={styles.opStepTag}>{op.stepTag}</span>
                <div className={styles.opBadges}>
                  <span className={`${styles.kindBadge} ${styles[`kind_${op.kind.replace(/\s+/g, '')}`]}`}>{op.kind}</span>
                  <span className={op.active ? styles.statusOn : styles.statusOff}>
                    {op.active ? '当前模式启用' : '另一模式专属'}
                  </span>
                </div>
              </div>
              <h3 className={styles.opName}><code>{op.shortName}</code></h3>
              <p className={styles.opOneLiner}>{op.oneLiner}</p>
              <p className={styles.opHint}>{op.modeHint}</p>
              <details className={styles.moreDetails}>
                <summary>查看完整接口与源码路径</summary>
                <p className={styles.detailBody}>
                  <strong>完整符号：</strong><code>{op.name}</code>
                </p>
                <p className={styles.detailBody}>{op.detail}</p>
                <div className={styles.sourceList}>
                  <code>{op.sourcePath}</code>
                </div>
              </details>
            </article>
          ))}
        </div>

        <details className={styles.progressiveBox}>
          <summary>展开进阶算子与硬件变体（A5 URMA 预取 / 备用注意力 / Host 映射 / AscendStore 桥接，共 {advancedOps.length} 项）</summary>
          <div className={styles.opGrid} style={{ marginTop: 12 }}>
            {advancedOps.map(op => (
              <article key={op.id} className={styles.opCard}>
                <div className={styles.opCardTop}>
                  <span className={styles.opStepTag}>{op.stepTag}</span>
                  <span className={`${styles.kindBadge} ${styles[`kind_${op.kind.replace(/\s+/g, '')}`]}`}>{op.kind}</span>
                </div>
                <h3 className={styles.opName}><code>{op.shortName}</code></h3>
                <p className={styles.opOneLiner}>{op.oneLiner}</p>
                <p className={styles.opHint}>{op.modeHint}</p>
                <details className={styles.moreDetails}>
                  <summary>查看详细说明与源码路径</summary>
                  <p className={styles.detailBody}>{op.detail}</p>
                  <div className={styles.sourceList}>
                    <code>{op.sourcePath}</code>
                  </div>
                </details>
              </article>
            ))}
          </div>
        </details>
      </section>
    </div>
  )
}
