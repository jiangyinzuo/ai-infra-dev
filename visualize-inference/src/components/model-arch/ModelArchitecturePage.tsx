import { useMemo, useState } from 'react'
import { limits, type Config } from '../../core/layout.ts'
import { corpusLength, type Corpus } from '../../core/tokens.ts'
import type { Dispatch, State } from '../../state.ts'
import {
  ARCH_ORDER,
  ATTENTION_ARCH_META,
  DEFAULT_ARCH_PARAMS,
  buildRealScaleFormulas,
  buildTeachingGridBundle,
  computeAttentionMetrics,
  defaultCsaSelectedSlots,
  formatBytes,
  formatContextLen,
  formatRatio,
  safeQHeadChangeset,
  validGqaKvHeadOptions,
  type AttentionArchId,
  type AttentionArchParams,
  type InferencePhase,
  type KvDtype,
  type TeachingArchGridSpec,
} from '../../features/model-arch/attentionArch.ts'
import {
  ArchCellMatrix,
  ArchDeepDiveFlow,
  HeadToKvConnector,
  MatrixZoomDialog,
  type MatrixColGroup,
  type MatrixRowItem,
  type ZoomPayload,
} from './AttentionMatrixGrid.tsx'
import { InlineMath, MathFormula, MathText } from '../common/MathFormula.tsx'
import { FormulaTip } from '../common/FormulaTip.tsx'
import shared from '../../styles/sharedControls.module.css'
import deepStyles from './ModelArchDeepDive.module.css'
import styles from './ModelArchitecturePage.module.css'

const Q_HEAD_QUICK_OPTIONS = [4, 6, 8, 12, 16] as const
const TOKEN_QUICK_OPTIONS: readonly { value: number; label: string }[] = [
  { value: 8, label: '8' },
  { value: 12, label: '12' },
  { value: 15, label: '15 (含Tail)' },
  { value: 16, label: '16' },
  { value: 20, label: '20' },
]
const CSA_RATIO_OPTIONS = [2, 3, 4] as const

type DeepDiveMode = AttentionArchId | 'mla_vs_csa' | 'csa_vs_csa2'

export function ModelArchitecturePage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const c = state.config
  const change = (changes: Partial<Config>) => dispatch({ type: 'configure', changes })

  const [phase, setPhase] = useState<InferencePhase>('prefill')
  const [deepDiveMode, setDeepDiveMode] = useState<DeepDiveMode>('csa')
  const [showDimTweaks, setShowDimTweaks] = useState(false)
  const [customCsaOverride, setCustomCsaOverride] = useState<{ key: string; slots: number[] } | null>(null)
  const [zoomPayload, setZoomPayload] = useState<ZoomPayload | null>(null)

  // Real-scale parameters synced with global Config (shared with KV Cache Manager)
  const [llmCsaTopK, setLlmCsaTopK] = useState<number>(DEFAULT_ARCH_PARAMS.csaTopK)
  const llmParams = useMemo<AttentionArchParams>(
    () => ({
      ...DEFAULT_ARCH_PARAMS,
      qHeads: c.realQHeads,
      gqaKvHeads: c.realGqaKvHeads,
      headDim: c.realHeadDim,
      csaCompressRatio: c.csaCompressRatio,
      csaTopK: llmCsaTopK,
      contextLen: c.realContextLen,
      dtype: c.realKvDtype,
    }),
    [
      c.realQHeads,
      c.realGqaKvHeads,
      c.realHeadDim,
      c.csaCompressRatio,
      llmCsaTopK,
      c.realContextLen,
      c.realKvDtype,
    ],
  )

  const bundle = useMemo(
    () => buildTeachingGridBundle(c, state.input.characters, state.token, state.head, phase),
    [c, state.input.characters, state.token, state.head, phase],
  )

  const csaCompressedCount = bundle.specs.csa.csaSlots.length
  const csaSelectionKey = `${bundle.displayedTokens}:${bundle.csaCompressRatio}:${bundle.csaTopK}`
  const customCsaSelected = customCsaOverride?.key === csaSelectionKey ? customCsaOverride.slots : null

  const csaSelectedSlots = useMemo(() => {
    if (customCsaSelected !== null) {
      return customCsaSelected.filter(idx => idx >= 0 && idx < csaCompressedCount)
    }
    return defaultCsaSelectedSlots(csaCompressedCount, bundle.csaTopK, bundle.activeCsaSlot)
  }, [customCsaSelected, csaCompressedCount, bundle.csaTopK, bundle.activeCsaSlot])

  const csaSelectedSet = useMemo(() => new Set(csaSelectedSlots), [csaSelectedSlots])

  const toggleCsaSlot = (slotIdx: number) => {
    if (slotIdx < 0 || slotIdx >= csaCompressedCount) return
    const budget = Math.max(1, Math.min(csaCompressedCount, bundle.csaTopK))
    setCustomCsaOverride(prev => {
      const prevSlots = prev?.key === csaSelectionKey ? prev.slots : null
      const current =
        prevSlots !== null
          ? prevSlots.filter(i => i >= 0 && i < csaCompressedCount)
          : defaultCsaSelectedSlots(csaCompressedCount, bundle.csaTopK, bundle.activeCsaSlot)
      if (current.includes(slotIdx)) {
        if (current.length <= 1) return { key: csaSelectionKey, slots: current }
        return { key: csaSelectionKey, slots: current.filter(i => i !== slotIdx) }
      }
      if (current.length < budget) {
        return { key: csaSelectionKey, slots: [...current, slotIdx].sort((a, b) => a - b) }
      }
      return { key: csaSelectionKey, slots: [...current.slice(1), slotIdx].sort((a, b) => a - b) }
    })
  }

  const selectToken = (tok: number) => dispatch({ type: 'token', value: tok })
  const selectHead = (head: number) => dispatch({ type: 'head', value: head })

  const validGqaOptions = validGqaKvHeadOptions(bundle.qHeads)
  const gqaGroupSize = Math.max(1, Math.round(bundle.qHeads / bundle.gqaKvHeads))

  // Compute ONE uniform cell pixel size shared across ALL 5 architecture rows!
  // This guarantees row height (T vs floor(T/r)) and column width (H_q*d vs H_kv*d vs 1*d vs merged)
  // are visually directly comparable at the exact same scale.
  const mhaTotalCols =
    bundle.qHeads * bundle.headDim + bundle.qHeads * (bundle.headDim + bundle.valueDim)
  const sharedCellPx = Math.max(7, Math.min(13, Math.floor(800 / Math.max(40, mhaTotalCols))))
  const csaRowLabelWidth = bundle.csaCompressRatio <= 2 ? 96 : 112

  // Realistic LLM-scale metrics & substituted formulas (derived from global shared real-scale Config)
  const llmMetrics = useMemo(() => computeAttentionMetrics(llmParams), [llmParams])
  const llmFormulas = useMemo(() => buildRealScaleFormulas(llmParams), [llmParams])
  const maxLlmKvBytes = Math.max(...ARCH_ORDER.map(id => llmMetrics[id].totalKvBytesPerLayer))
  const maxLlmDecodeBytes = Math.max(...ARCH_ORDER.map(id => llmMetrics[id].decodeReadBytesPerLayer))

  const updateRealInt = (key: keyof Config, min: number, max: number, raw: number) => {
    if (!Number.isFinite(raw)) return
    change({ [key]: Math.max(min, Math.min(max, Math.round(raw))) } as Partial<Config>)
  }

  // Group tokens into CSA compression chunks for the top token-sequence ribbon
  const tokenRibbonGroups = useMemo(() => {
    const groups: { kind: 'compressed' | 'tail'; label: string; slotIndex: number | null; indices: number[] }[] = []
    for (const slot of bundle.specs.csa.csaSlots) {
      groups.push({
        kind: 'compressed',
        label: `槽 ${slot.slotIndex}`,
        slotIndex: slot.slotIndex,
        indices: slot.tokenIndices,
      })
    }
    if (bundle.specs.csa.csaTailSlots.length > 0) {
      groups.push({
        kind: 'tail',
        label: 'Tail',
        slotIndex: null,
        indices: bundle.specs.csa.csaTailSlots.map(t => t.tokenIndex),
      })
    }
    return groups
  }, [bundle.specs.csa.csaSlots, bundle.specs.csa.csaTailSlots])

  const renderArchRow = (arch: AttentionArchId) => {
    const meta = ATTENTION_ARCH_META[arch]
    const spec: TeachingArchGridSpec = bundle.specs[arch]
    const isDecode = phase === 'decode'
    const isSelectedDeepDive =
      deepDiveMode === arch ||
      (deepDiveMode === 'mla_vs_csa' && (arch === 'mla' || arch === 'csa')) ||
      (deepDiveMode === 'csa_vs_csa2' && (arch === 'csa' || arch === 'csa2'))

    const qRowItems: MatrixRowItem[] = isDecode
      ? [
          {
            label: `${bundle.tokens} ${bundle.decodeTokenChar}`,
            highlighted: true,
            title: `Decode 新生成位置 ${bundle.tokens}「${bundle.decodeTokenChar}」的 Query`,
          },
        ]
      : bundle.tokenChars.map((ch, idx) => ({
          label: `${idx} ${ch}`,
          highlighted: idx === bundle.activeToken,
          title: `Token ${idx}「${ch}」（点击设为全局追踪 Token）`,
          onClick: () => selectToken(idx),
        }))

    const qColGroups: MatrixColGroup[] = Array.from({ length: spec.qHeads }, (_, h) => {
      const isActive = h === bundle.activeHead
      const isSibling = spec.trace.siblingQHeads.includes(h)
      return {
        label: `Q${h}`,
        cols: spec.qHeadDim,
        color: isActive ? '#1d4ed8' : isSibling ? '#5b8de0' : '#2d62c6',
        headIndex: h,
        highlighted: isActive,
        dimmed: !isActive && !isSibling,
        title: `Q 头 ${h}（${isActive ? '当前追踪' : isSibling ? '同组共享该 KV' : '点击切换追踪头'}）`,
        onClick: () => selectHead(h),
      }
    })

    const standardKvRows: MatrixRowItem[] = bundle.tokenChars.map((ch, idx) => ({
      label: `${idx} ${ch}`,
      highlighted: idx === bundle.activeToken,
      title: `Token ${idx}「${ch}」的 KV 行（点击设为全局追踪 Token）`,
      onClick: () => selectToken(idx),
    }))

    let kvNode: React.ReactNode
    if (spec.kvStorageKind === 'split') {
      const kCols: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
        label: `K${k}`,
        cols: spec.kHeadDim,
        color: '#008368',
        highlighted: k === spec.trace.targetKvHead,
        dimmed: k !== spec.trace.targetKvHead,
        title: `K 头 ${k}${k === spec.trace.targetKvHead ? `（被 Q${bundle.activeHead} 读取）` : ''}`,
      }))
      const vCols: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, k) => ({
        label: `V${k}`,
        cols: spec.vHeadDim,
        color: '#0e7490',
        highlighted: k === spec.trace.targetKvHead,
        dimmed: k !== spec.trace.targetKvHead,
        title: `V 头 ${k}${k === spec.trace.targetKvHead ? `（被 Q${bundle.activeHead} 读取）` : ''}`,
      }))

      kvNode = (
        <div className={styles.splitKvPair}>
          <ArchCellMatrix
            title="$K$ Cache"
            shapeText={`${spec.kvRows}×(${spec.kvHeads}×${spec.kHeadDim})`}
            cellPx={sharedCellPx}
            rowLabelWidth={46}
            colGroups={kCols}
            rowItems={standardKvRows}
            onZoom={() =>
              setZoomPayload({
                title: `${meta.shortName}：$K$ Cache（独立存储）`,
                shapeText: `${spec.kvRows} 行 × (${spec.kvHeads} KV 头 × ${spec.kHeadDim} 维)`,
                subtitle: spec.trace.summaryText,
                colGroups: kCols,
                rowItems: standardKvRows,
              })
            }
          />
          <span className={styles.splitPlus} title="K 与 V 分离存储为两个独立矩阵">
            +
          </span>
          <ArchCellMatrix
            title="$V$ Cache"
            shapeText={`${spec.kvRows}×(${spec.kvHeads}×${spec.vHeadDim})`}
            cellPx={sharedCellPx}
            rowLabelWidth={36}
            colGroups={vCols}
            rowItems={standardKvRows.map(r => ({ ...r, label: r.label.split(' ')[0] }))}
            onZoom={() =>
              setZoomPayload({
                title: `${meta.shortName}：$V$ Cache（独立存储）`,
                shapeText: `${spec.kvRows} 行 × (${spec.kvHeads} KV 头 × ${spec.vHeadDim} 维)`,
                subtitle: spec.trace.summaryText,
                colGroups: vCols,
                rowItems: standardKvRows,
              })
            }
          />
        </div>
      )
    } else if (spec.kvStorageKind === 'merged_mla') {
      const mlaCols: MatrixColGroup[] = [
        {
          label: 'C^KV',
          cols: bundle.kvRank,
          color: '#008368',
          highlighted: true,
          title: `K_nope 与 V 合并投影至同一份低秩潜向量 C^KV（${bundle.kvRank} 列）`,
        },
        {
          label: 'k^R',
          cols: bundle.rope,
          color: '#8353bb',
          highlighted: true,
          title: `所有 Q 头共享的解耦 RoPE Key（${bundle.rope} 列）`,
        },
      ]
      kvNode = (
        <div className={styles.mergedKvWrap}>
          <ArchCellMatrix
            title="合并 KV Cache $[C^{KV} \mid k^R]$"
            shapeText={`${spec.kvRows}×(${bundle.kvRank}+${bundle.rope})`}
            subtitle={
              isDecode
                ? 'Decode 靠矩阵吸收直查 $C^{KV}$，不展开；但仍需读满全部 $T$ 行'
                : 'Prefill 临时乘 $W^{UK}/W^{UV}$ 展开回 $H_q$ 头；Cache 仅存合并矩阵，仍是 $T$ 行'
            }
            cellPx={sharedCellPx}
            rowLabelWidth={46}
            colGroups={mlaCols}
            rowItems={standardKvRows}
            onZoom={() =>
              setZoomPayload({
                title: 'MLA：合并 KV Cache $[C^{KV} \\mid k^R]$',
                shapeText: `${spec.kvRows} 行 × (${bundle.kvRank} 潜维 + ${bundle.rope} RoPE)`,
                subtitle: '$K$ 与 $V$ 已沿通道维合并入 $C^{KV}$，但行数仍等于 Token 数 $T$（未按 Token 维压缩）',
                colGroups: mlaCols,
                rowItems: standardKvRows,
              })
            }
          />
        </div>
      )
    } else {
      // CSA: merged [KV~ | k_idx] AND vertically compressed (floor(T/r) rows) + optional Tail cache
      const csaCols: MatrixColGroup[] = [
        {
          label: 'KṼ',
          cols: bundle.csaPrimaryCols,
          color: '#008368',
          highlighted: true,
          title: `K 与 V 同源共享的宽单头压缩 KV（${bundle.csaPrimaryCols} 列，免吸收 MQA）`,
        },
        {
          label: 'idx',
          cols: bundle.csaAuxCols,
          color: '#6d3fb3',
          highlighted: true,
          alwaysScanned: true,
          title: `QLI 稀疏索引键（${bundle.csaAuxCols} 列，Decode 时全量扫描挑出 Top-K）`,
        },
      ]
      const csaRows: MatrixRowItem[] = spec.csaSlots.map(slot => {
        const isSel = csaSelectedSet.has(slot.slotIndex)
        return {
          label: slot.label,
          highlighted: bundle.activeCsaSlot === slot.slotIndex,
          sparseSkipped: isDecode && !isSel,
          sparseSelected: isDecode && isSel,
          title: `${slot.label}（${bundle.csaCompressRatio} 个相邻 Token 压为 1 行；${
            isDecode ? '点击切换该压缩槽的 Top-K 稀疏选中' : '点击追踪该组首 Token'
          }）`,
          onClick: () => (isDecode ? toggleCsaSlot(slot.slotIndex) : selectToken(slot.tokenIndices[0])),
        }
      })
      const tailCols: MatrixColGroup[] = [
        {
          label: 'Tail',
          cols: bundle.csaPrimaryCols,
          color: '#d97706',
          highlighted: true,
          title: '未凑满 r 个的尾部原始 Token 暂存区',
        },
      ]
      const tailRows: MatrixRowItem[] = spec.csaTailSlots.map(t => ({
        label: t.label,
        highlighted: bundle.activeToken === t.tokenIndex,
        isTail: true,
        title: `Token ${t.tokenIndex}「${t.tokenChar}」暂存 Tail 缓存，待凑齐 ${bundle.csaCompressRatio} 个后合并压缩`,
        onClick: () => selectToken(t.tokenIndex),
      }))
      const decodeTriggersCompress = spec.fullTailRows + 1 === bundle.csaCompressRatio

      kvNode = (
        <div className={styles.csaKvColumn}>
          <div className={styles.csaRowCompareHint}>
            <span className={styles.csaHeightBadge}>
              <MathText
                text={`高度缩为 $1/${bundle.csaCompressRatio}$（$${spec.kvRows}$ 压缩行${
                  spec.csaTailSlots.length > 0 ? ` $+ ${spec.csaTailSlots.length}$ Tail` : ''
                }）`}
              />
            </span>
            {isDecode && (
              <span className={styles.csaSparseBadge}>
                <MathText text={`QLI 选中 Top-$${csaSelectedSlots.length}/${spec.kvRows}$（点击左侧槽位可切换）`} />
              </span>
            )}
            {isDecode && (
              <span className={decodeTriggersCompress ? styles.csaWriteTrigger : styles.csaWriteTail}>
                <MathText
                  text={
                    decodeTriggersCompress
                      ? `新 Token $${bundle.tokens}$ + $${spec.fullTailRows}$ 个 Tail 凑满 $${bundle.csaCompressRatio}$ $\\to$ 触发 Compressor 落盘`
                      : `新 Token $${bundle.tokens}$ 暂存 Tail（当前 $${spec.fullTailRows + 1}/${bundle.csaCompressRatio}$）`
                  }
                />
              </span>
            )}
          </div>
          <ArchCellMatrix
            title="压缩 KV Cache $[\widetilde{KV}\,(K=V) \mid k_{\text{idx}}]$"
            shapeText={`${spec.kvRows}×(${bundle.csaPrimaryCols}+${bundle.csaAuxCols})`}
            subtitle={
              isDecode
                ? '斜线槽位被 QLI 跳过不读主 $\\widetilde{KV}$（仅扫右侧窄 $k_{\\text{idx}}$ 列）'
                : `相邻每 $${bundle.csaCompressRatio}$ 个 Token 经门控 Compressor 合并为 $1$ 行`
            }
            cellPx={sharedCellPx}
            rowLabelWidth={csaRowLabelWidth}
            colGroups={csaCols}
            rowItems={csaRows}
            onZoom={() =>
              setZoomPayload({
                title: 'CSA：压缩 KV Cache $[\\widetilde{KV}\\,(K=V) \\mid k_{\\text{idx}}]$',
                shapeText: `${spec.kvRows} 压缩行 × (${bundle.csaPrimaryCols} 主 KV + ${bundle.csaAuxCols} 索引键)`,
                subtitle: `全局 $${bundle.displayedTokens}$ 个 Token 按 $${bundle.csaCompressRatio}:1$ 沿序列维压缩为 $${spec.kvRows}$ 行${
                  spec.csaTailSlots.length > 0 ? ` $+ ${spec.csaTailSlots.length}$ 行 Tail` : ''
                }`,
                colGroups: csaCols,
                rowItems: csaRows,
              })
            }
          />
          {tailRows.length > 0 && (
            <ArchCellMatrix
              title="Tail 尾缓存（未凑满 $r$ 个）"
              shapeText={`${tailRows.length}×${bundle.csaPrimaryCols}`}
              cellPx={sharedCellPx}
              rowLabelWidth={csaRowLabelWidth}
              colGroups={tailCols}
              rowItems={tailRows}
              dashedOutline
            />
          )}
        </div>
      )
    }

    if (spec.kvStorageKind === 'merged_csa2') {
      const csa2FarCols: MatrixColGroup[] = [
        {
          label: 'FP4',
          cols: spec.kHeadDim,
          color: '#bf4b6a',
          highlighted: true,
          title: `远端 FP4 长程主 KV（288 B/row，同比例尺宽度较 CSA 减半，且跨层共享 kv_source）`,
        },
        {
          label: 'idx',
          cols: spec.vHeadDim,
          color: '#6d3fb3',
          highlighted: true,
          alwaysScanned: true,
          title: `MXFP4 索引键（68 B/row；先 QLI 粗筛候选块，再 QSLI 精排 Top-K）`,
        },
      ]
      const csa2FarRows: MatrixRowItem[] = spec.csaSlots.map(slot => {
        const isSel = csaSelectedSet.has(slot.slotIndex)
        return {
          label: slot.label,
          highlighted: bundle.activeCsaSlot === slot.slotIndex,
          sparseSkipped: isDecode && !isSel,
          sparseSelected: isDecode && isSel,
          title: `${slot.label}（远端 FP4 压缩槽，跨层共享；${isDecode ? '点击切换 QSLI 精排选中' : '点击追踪首 Token'}）`,
          onClick: () => (isDecode ? toggleCsaSlot(slot.slotIndex) : selectToken(slot.tokenIndices[0])),
        }
      })
      const swaCols: MatrixColGroup[] = [
        { label: 'FP8', cols: spec.kHeadDim, color: '#0e7490', highlighted: true, title: '近端 FP8 SWA 滑动窗口（528 B/row）' },
      ]
      const swaStart = Math.max(0, bundle.displayedTokens - spec.csa2SwaWindow)
      const swaRows: MatrixRowItem[] = Array.from({ length: spec.csa2SwaWindow }, (_, i) => {
        const tokIdx = swaStart + i
        const ch = bundle.tokenChars[tokIdx] ?? '·'
        return {
          label: `${tokIdx}${ch}`,
          isTail: true,
          highlighted: tokIdx === bundle.activeToken,
          title: `近端 FP8 SWA 窗口 Token ${tokIdx}「${ch}」`,
          onClick: () => selectToken(tokIdx),
        }
      })

      kvNode = (
        <div className={styles.csaKvColumn}>
          <div className={styles.csaRowCompareHint}>
            <span className={styles.csa2Badge}>跨层共享 kv_source，远端 FP4（288B）+ MXFP4 索引（68B）</span>
            <span className={styles.csaSparseBadge}>
              {isDecode ? '两级漏斗：QLI 粗筛 → QSLI 精排' : '近端 FP8 SWA 保无损'}
            </span>
          </div>
          <div className={styles.splitKvPair}>
            <ArchCellMatrix
              title="远端 FP4 主 KV + MXFP4 索引"
              shapeText={`${spec.kvRows}×(${spec.kHeadDim}+${spec.vHeadDim})`}
              subtitle={
                isDecode
                  ? 'QLI 粗筛候选块后，QSLI 精排选出 Top-$K$ 行'
                  : '仅源层建表、多非源层复用；宽/高双压'
              }
              cellPx={sharedCellPx}
              rowLabelWidth={csaRowLabelWidth}
              colGroups={csa2FarCols}
              rowItems={csa2FarRows}
              onZoom={() =>
                setZoomPayload({
                  title: 'CSA2：远端 FP4 主 KV + MXFP4 索引',
                  shapeText: `${spec.kvRows} 压缩行 × (${spec.kHeadDim} FP4 + ${spec.vHeadDim} MXFP4)`,
                  subtitle: '跨层共享 kv_source，配合近端 FP8 SWA 与 QLI $\\to$ QSLI 两级漏斗',
                  colGroups: csa2FarCols,
                  rowItems: csa2FarRows,
                })
              }
            />
            <span className={styles.splitPlus} title="远端 FP4 稀疏主表 + 近端 FP8 滑动窗口共同参与注意力">
              +
            </span>
            <ArchCellMatrix
              title="近端 FP8 SWA"
              shapeText={`${swaRows.length}×${spec.kHeadDim}`}
              cellPx={sharedCellPx}
              rowLabelWidth={42}
              colGroups={swaCols}
              rowItems={swaRows}
              dashedOutline
            />
          </div>
        </div>
      )
    }

    if (spec.kvStorageKind === 'recurrent_kda') {
      const kdaStateCols: MatrixColGroup[] = Array.from({ length: spec.kvHeads }, (_, h) => ({
        label: `S${h}`,
        cols: spec.vHeadDim,
        color: '#b26219',
        headIndex: h,
        highlighted: h === spec.trace.targetKvHead,
        dimmed: h !== spec.trace.targetKvHead,
        title: `头 ${h} 的固定二维递推状态 S_${h}（${spec.kHeadDim}×${spec.vHeadDim}，与 T 无关）`,
        onClick: () => selectHead(h),
      }))
      const kdaStateRows: MatrixRowItem[] = Array.from({ length: spec.kHeadDim }, (_, r) => ({
        label: `k${r}`,
        title: `状态键维 k_${r}（所有 ${bundle.tokens} 个历史 Token 已折叠进此固定矩阵）`,
      }))
      const convCols: MatrixColGroup[] = [
        { label: 'd_k', cols: spec.kHeadDim, color: '#d97706', highlighted: true, title: 'ShortConv1d 局部滑窗' },
      ]
      const convRows: MatrixRowItem[] = Array.from({ length: spec.kdaConvWindow }, (_, i) => {
        const tokIdx = bundle.displayedTokens - spec.kdaConvWindow + i
        const ch = tokIdx >= 0 ? bundle.tokenChars[tokIdx] ?? '·' : '·'
        return {
          label: tokIdx >= 0 ? `${tokIdx}${ch}` : 'pad',
          isTail: true,
          highlighted: tokIdx === bundle.activeToken,
          title: `ShortConv1d 仅保留末尾 ${spec.kdaConvWindow} 步状态`,
          onClick: tokIdx >= 0 ? () => selectToken(tokIdx) : undefined,
        }
      })

      kvNode = (
        <div className={styles.csaKvColumn}>
          <div className={styles.csaRowCompareHint}>
            <span className={styles.kdaConstBadge}>
              <MathText text={`$O(1)$ 常数高度：固定 $d_k=${spec.kHeadDim}$ 行（纵轴不再是 Token 数 $T=${bundle.tokens}$！）`} />
            </span>
            <span className={styles.csaWriteTail}>
              <MathText text={`$+\\;$ShortConv 仅留末尾 $${spec.kdaConvWindow}$ 步`} />
            </span>
          </div>
          <div className={styles.splitKvPair}>
            <ArchCellMatrix
              title="递推状态 $S_t$（每头 $d_k \times d_v$）"
              shapeText={`${spec.kHeadDim}×(${spec.kvHeads}×${spec.vHeadDim})`}
              subtitle="不存历史 KV 列表；全部 Token 经 $\operatorname{Diag}(\alpha_t)$ + Delta-Rule 融合进固定矩阵"
              cellPx={sharedCellPx}
              rowLabelWidth={36}
              colGroups={kdaStateCols}
              rowItems={kdaStateRows}
              onZoom={() =>
                setZoomPayload({
                  title: 'KDA：固定递推状态 $S_t$（不随序列长度 $T$ 增长）',
                  shapeText: `$d_k=${spec.kHeadDim} \\times (${spec.kvHeads}\\text{ 头} \\times d_v=${spec.vHeadDim})$`,
                  subtitle: `纵轴是特征维度 $d_k$ 而非序列长度 $T=${bundle.tokens}$；每步原地覆盖更新 $S_{t-1} \\to S_t$`,
                  colGroups: kdaStateCols,
                  rowItems: kdaStateRows,
                })
              }
            />
            <span className={styles.splitPlus} title="短卷积状态与递推状态共同组成 KDA 的常数级显存占用">
              +
            </span>
            <ArchCellMatrix
              title="Conv State"
              shapeText={`${spec.kdaConvWindow}×${spec.kHeadDim}`}
              cellPx={sharedCellPx}
              rowLabelWidth={42}
              colGroups={convCols}
              rowItems={convRows}
              dashedOutline
            />
          </div>
        </div>
      )
    }

    return (
      <article
        key={arch}
        className={`${styles.archRow}${isSelectedDeepDive ? ` ${styles.archRowActive}` : ''}`}
      >
        <div className={styles.archMetaCol}>
          <div className={styles.archTitleRow}>
            <span className={`${styles.archBadge} ${styles[`badge_${meta.accentToken}`]}`}>
              {meta.shortName}
            </span>
            <div className={styles.archNames}>
              <strong>{meta.zhName}</strong>
              <small>{meta.fullName}</small>
            </div>
          </div>

          {/* Explicit 3-Question Verdict Chips */}
          <dl className={styles.verdictList}>
            <div className={styles.verdictItem}>
              <dt>① Q 对应 KV</dt>
              <dd className={styles.pillNeutral}><MathText text={spec.trace.ratioLabel} /></dd>
            </div>
            <div className={styles.verdictItem}>
              <dt>② KV 是否合并</dt>
              <dd className={spec.trace.kvMerged ? styles.pillYesPurple : styles.pillNo}>
                <MathText text={spec.trace.kvMergedLabel} />
              </dd>
            </div>
            <div className={styles.verdictItem}>
              <dt>③ Token 维压缩</dt>
              <dd className={spec.trace.tokenCompressed ? styles.pillYesGreen : styles.pillNo}>
                <MathText text={spec.trace.tokenCompressedLabel} />
              </dd>
            </div>
          </dl>

          {/* Teaching grid cell accounting */}
          <div className={styles.cellStats}>
            <span>
              KV 格数：<b>{spec.totalKvCells}</b> 格
              <i className={styles.ratioChip}>{formatRatio(spec.kvCellCompressionVsMha)}</i>
            </span>
            {isDecode && (
              <span>
                Decode 读取：<b>{spec.decodeReadCells}</b> 格
                <i className={styles.ratioChipStrong}>{formatRatio(spec.decodeReadCompressionVsMha)}</i>
              </span>
            )}
          </div>
        </div>

        <div className={styles.archCanvasCol}>
          <div className={styles.matrixLane}>
            <ArchCellMatrix
              title={isDecode ? `当前步 Q（1 行）` : `Q（${spec.qHeads} 头）`}
              shapeText={`${spec.qRows}×(${spec.qHeads}×${spec.qHeadDim})`}
              cellPx={sharedCellPx}
              rowLabelWidth={46}
              colGroups={qColGroups}
              rowItems={qRowItems}
              onZoom={() =>
                setZoomPayload({
                  title: `${meta.shortName}：Q 矩阵`,
                  shapeText: `${spec.qRows} 行 × (${spec.qHeads} Q 头 × ${spec.qHeadDim} 维)`,
                  subtitle: `当前追踪 Q 头 Q${bundle.activeHead}，点击任意表头可切换追踪头`,
                  colGroups: qColGroups,
                  rowItems: qRowItems,
                })
              }
            />
            <HeadToKvConnector spec={spec} phase={phase} />
            {kvNode}
          </div>
          <div className={styles.traceFooter}>
            <span className={styles.traceDot} />
            <MathText text={spec.trace.summaryText} />
          </div>
        </div>
      </article>
    )
  }

  const renderDeepDiveCard = (arch: AttentionArchId) => {
    const meta = ATTENTION_ARCH_META[arch]
    const f = llmFormulas[arch]
    return (
      <div key={arch} className={deepStyles.deepDiveInner}>
        <div className={deepStyles.deepDiveHeader}>
          <span className={`${styles.archBadge} ${styles[`badge_${meta.accentToken}`]}`}>
            {meta.shortName}
          </span>
          <div>
            <h3>
              {meta.fullName}（{meta.zhName}）
            </h3>
            <p><MathText text={meta.tagline} /></p>
          </div>
        </div>

        <ArchDeepDiveFlow
          arch={arch}
          bundle={bundle}
          csaSelectedSet={csaSelectedSet}
          onSelectToken={selectToken}
          onSelectHead={selectHead}
          onToggleCsaSlot={toggleCsaSlot}
          onZoom={setZoomPayload}
        />

        <div className={deepStyles.formulaGrid}>
          <div className={deepStyles.formulaCard}>
            <span className={deepStyles.formulaLabel}>单 Token 等效 KV Cache 占用</span>
            <FormulaTip tip={f.constantsTooltip} block>
              <div className={deepStyles.codeFormulaBox}>
                <code>{f.kvPerTokenSymbolic}</code>
                <code className={deepStyles.codeFormulaNum}>{f.kvPerTokenNumeric}</code>
              </div>
            </FormulaTip>
          </div>
          <div className={deepStyles.formulaCard}>
            <span className={deepStyles.formulaLabel}>
              {phase === 'decode' ? 'Decode 单步核心计算公式' : 'Prefill 并行核心计算公式'}
            </span>
            <div className={deepStyles.formulaBox}>
              <MathFormula
                expression={phase === 'decode' ? meta.attentionFormulaDecodeTex : meta.attentionFormulaPrefillTex}
              />
            </div>
          </div>
        </div>

        <div className={deepStyles.insightGrid}>
          <div className={deepStyles.insightCard}>
            <b>压缩本质</b>
            <p><MathText text={meta.highlights.essence} /></p>
          </div>
          <div className={deepStyles.insightCard}>
            <b>Prefill vs Decode 行为</b>
            <p><MathText text={meta.highlights.phaseBehavior} /></p>
          </div>
          <div className={deepStyles.insightCard}>
            <b>推理系统与显存影响</b>
            <p><MathText text={meta.highlights.systemImpact} /></p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className={shared.page}>
      {/* Global Shared Config Card (Synced with Parallelism & HiSparse tabs!) */}
      <section className={`${shared.card} ${styles.configCard}`} aria-label="全局共享模型配置">
        <div className={styles.configTopBar}>
          <div className={styles.configLead}>
            <span className={styles.globalTag}>全局共享配置</span>
            <strong>Token 序列与注意力头数</strong>
          </div>
          <div className={shared.segSwitch} role="radiogroup" aria-label="推理阶段">
            <label>
              <input
                type="radio"
                name="arch-phase"
                checked={phase === 'prefill'}
                onChange={() => setPhase('prefill')}
              />
              <span>Prefill（整段并行）</span>
            </label>
            <label>
              <input
                type="radio"
                name="arch-phase"
                checked={phase === 'decode'}
                onChange={() => setPhase('decode')}
              />
              <span>Decode（单步生成）</span>
            </label>
          </div>
        </div>

        <div className={styles.configControlsRow}>
          <div className={shared.cfgGroup}>
            <span>语料</span>
            <div className={shared.segSwitch} role="radiogroup" aria-label="全局语料">
              {([
                ['yue', '《岳阳楼记》'],
                ['tao', '《桃花源记》'],
              ] as [Corpus, string][]).map(([id, label]) => (
                <label key={id}>
                  <input
                    type="radio"
                    name="arch-corpus"
                    checked={c.corpus === id}
                    onChange={() => change({ corpus: id })}
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>

          <label className={shared.numField} title="全局共享序列长度（与并行页 Num Tokens 同步）">
            <span>Token 数 <InlineMath expression="T" /></span>
            <input
              type="number"
              min={2}
              max={corpusLength(c.corpus)}
              value={Number.isNaN(c.tokens) ? '' : c.tokens}
              onChange={e => {
                const v = e.target.valueAsNumber
                if (Number.isFinite(v)) {
                  change({ tokens: Math.max(2, Math.min(corpusLength(c.corpus), Math.round(v))) })
                }
              }}
            />
          </label>
          <div className={styles.quickPills} aria-label="快捷 Token 数">
            {TOKEN_QUICK_OPTIONS.map(opt => (
              <button
                key={opt.value}
                type="button"
                className={`${styles.pillBtn}${bundle.tokens === opt.value ? ` ${styles.pillBtnActive}` : ''}`}
                onClick={() => change({ tokens: opt.value })}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <span className={shared.divider} />

          <label className={shared.numField} title="全局共享 Q 头数（与并行页 Q heads 同步）">
            <span>Q 头数 <InlineMath expression="H_q" /></span>
            <input
              type="number"
              min={2}
              max={limits.qHeads}
              value={Number.isNaN(c.qHeads) ? '' : c.qHeads}
              onChange={e => {
                const v = e.target.valueAsNumber
                if (Number.isFinite(v)) change(safeQHeadChangeset(c, v))
              }}
            />
          </label>
          <div className={styles.quickPills} aria-label="快捷 Q 头数">
            {Q_HEAD_QUICK_OPTIONS.map(qh => (
              <button
                key={qh}
                type="button"
                className={`${styles.pillBtn}${bundle.qHeads === qh ? ` ${styles.pillBtnActive}` : ''}`}
                onClick={() => change(safeQHeadChangeset(c, qh))}
              >
                {qh}
              </button>
            ))}
          </div>

          <div className={shared.cfgGroup}>
            <span>GQA KV 头 <InlineMath expression="H_{kv}" /></span>
            <div className={styles.quickPills}>
              {validGqaOptions.map(kv => (
                <button
                  key={kv}
                  type="button"
                  className={`${styles.pillBtn}${bundle.gqaKvHeads === kv ? ` ${styles.pillBtnActive}` : ''}`}
                  onClick={() => change({ gqaKvHeads: kv })}
                >
                  {kv}
                </button>
              ))}
            </div>
          </div>

          <span className={shared.divider} />

          <div className={shared.cfgGroup}>
            <span>CSA 压缩比 <InlineMath expression="r" /></span>
            <div className={styles.quickPills}>
              {CSA_RATIO_OPTIONS.map(r => (
                <button
                  key={r}
                  type="button"
                  className={`${styles.pillBtn}${bundle.csaCompressRatio === r ? ` ${styles.pillBtnActive}` : ''}`}
                  onClick={() => change({ csaCompressRatio: r })}
                >
                  {r}:1
                </button>
              ))}
            </div>
          </div>

          <label className={shared.numField} title="CSA Decode 阶段 QLI 索引挑出的压缩槽数量 Top-K">
            <span>CSA Top-K</span>
            <input
              type="number"
              min={1}
              max={limits.csaTopK}
              value={Number.isNaN(c.csaTopK) ? '' : c.csaTopK}
              onChange={e => {
                const v = e.target.valueAsNumber
                if (Number.isFinite(v)) {
                  change({ csaTopK: Math.max(1, Math.min(limits.csaTopK, Math.round(v))) })
                }
              }}
            />
          </label>

          <button
            type="button"
            className={styles.tweakToggle}
            onClick={() => setShowDimTweaks(v => !v)}
          >
            {showDimTweaks ? '收起演示列宽 ▲' : '调整矩阵列宽 ▼'}
          </button>
        </div>

        {showDimTweaks && (
          <div className={styles.dimTweakRow}>
            <span>教学矩阵单头列数（全局同步）：</span>
            <label className={shared.numField}>
              <span><InlineMath expression="d_k" /> (headDim)</span>
              <input
                type="number"
                min={2}
                max={limits.headDim}
                value={c.headDim}
                onChange={e => Number.isFinite(e.target.valueAsNumber) && change({ headDim: e.target.valueAsNumber })}
              />
            </label>
            <label className={shared.numField}>
              <span><InlineMath expression="d_v" /> (valueDim)</span>
              <input
                type="number"
                min={2}
                max={limits.valueDim}
                value={c.valueDim}
                onChange={e => Number.isFinite(e.target.valueAsNumber) && change({ valueDim: e.target.valueAsNumber })}
              />
            </label>
            <label className={shared.numField}>
              <span>MLA <InlineMath expression="C^{KV}" /> / CSA <InlineMath expression="\widetilde{KV}" /></span>
              <input
                type="number"
                min={2}
                max={limits.kvRank}
                value={c.kvRank}
                onChange={e => Number.isFinite(e.target.valueAsNumber) && change({ kvRank: e.target.valueAsNumber })}
              />
            </label>
            <label className={shared.numField}>
              <span>MLA <InlineMath expression="k^R" /> / CSA <InlineMath expression="k_{\text{idx}}" /></span>
              <input
                type="number"
                min={1}
                max={limits.rope}
                value={c.rope}
                onChange={e => Number.isFinite(e.target.valueAsNumber) && change({ rope: e.target.valueAsNumber })}
              />
            </label>
          </div>
        )}

        {/* Interactive Global Token Sequence Strip + Q Head Strip */}
      </section>

      <section className={styles.probeCard} aria-label="Token 序列与 Q 头追踪">
        <div className={styles.probeGrid}>
          <div className={styles.probeBlock}>
            <div className={styles.probeHeader}>
              <b>Token 序列（<InlineMath expression={`T = ${bundle.tokens}`} />）</b>
              {bundle.truncated && (
                <span className={styles.truncWarn}>
                  矩阵展开前 {bundle.displayedTokens} 个，统计按全量 {bundle.tokens}
                </span>
              )}
            </div>
            <div className={styles.tokenRibbon}>
              {tokenRibbonGroups.map((grp, gIdx) => {
                const isSelectedSlot =
                  grp.kind === 'compressed' && phase === 'decode' && grp.slotIndex !== null && csaSelectedSet.has(grp.slotIndex)
                return (
                  <div
                    key={`grp-${gIdx}`}
                    className={`${styles.tokenGroupBox} ${
                      grp.kind === 'tail'
                        ? styles.tokenGroupTail
                        : isSelectedSlot
                          ? styles.tokenGroupCsaSel
                          : styles.tokenGroupComp
                    }`}
                  >
                    <div className={styles.tokenGroupCells}>
                      {grp.indices.map(tokIdx => {
                        const ch = bundle.tokenChars[tokIdx] ?? '·'
                        const active = tokIdx === bundle.activeToken
                        return (
                          <button
                            key={tokIdx}
                            type="button"
                            className={`${styles.tokChip}${active ? ` ${styles.tokChipActive}` : ''}`}
                            onClick={() => selectToken(tokIdx)}
                            title={`Token ${tokIdx}「${ch}」${
                              grp.kind === 'compressed'
                                ? ` → CSA 压缩槽 ${grp.label}`
                                : ' → CSA Tail 尾缓存'
                            }`}
                          >
                            <small>{tokIdx}</small>
                            <b>{ch}</b>
                          </button>
                        )
                      })}
                    </div>
                    <span className={styles.tokenGroupTag}>
                      {grp.kind === 'tail' ? 'CSA Tail' : `CSA ${grp.label}`}
                    </span>
                  </div>
                )
              })}
              {phase === 'decode' && (
                <div className={`${styles.tokenGroupBox} ${styles.tokenGroupDecodeNew}`}>
                  <div className={styles.tokenGroupCells}>
                    <span className={styles.tokChipDecode} title="当前 Decode 新查询 Token">
                      <small>{bundle.tokens}</small>
                      <b>{bundle.decodeTokenChar}</b>
                    </span>
                  </div>
                  <span className={styles.tokenGroupTag}>新 Query</span>
                </div>
              )}
            </div>
          </div>

          <div className={styles.probeBlock}>
            <div className={styles.probeHeader}>
              <b>
                Q 头（<InlineMath expression={`H_q = ${bundle.qHeads}`} />，GQA <InlineMath expression={`${gqaGroupSize}:1`} />）
              </b>
            </div>
            <div className={styles.headRibbon}>
              {Array.from({ length: bundle.gqaKvHeads }, (_, g) => {
                const start = g * gqaGroupSize
                const heads = Array.from({ length: gqaGroupSize }, (_, k) => start + k)
                return (
                  <div key={`gqa-g-${g}`} className={styles.headGroupBox}>
                    <div className={styles.headGroupCells}>
                      {heads.map(h => {
                        const active = h === bundle.activeHead
                        return (
                          <button
                            key={h}
                            type="button"
                            className={`${styles.headChip}${active ? ` ${styles.headChipActive}` : ''}`}
                            onClick={() => selectHead(h)}
                          >
                            <InlineMath expression={`Q_{${h}}`} />
                          </button>
                        )
                      })}
                    </div>
                    <span className={styles.headGroupTag}>GQA <InlineMath expression={`\\text{KV}_{${g}}`} /></span>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </section>

        {/* Section 1: Side-by-side Same-Scale Cell-Matrix Board */}
      <section className={shared.card} aria-labelledby="matrix-board-title">
        <div className={shared.sectionHead}>
          <h2 id="matrix-board-title">注意力的QKV对比</h2>
          <div className={styles.legendStrip}>
            <span>
              <i style={{ background: '#2d62c6' }} />
              <MathText text="$Q$ 头矩阵" />
            </span>
            <span>
              <i style={{ background: '#008368' }} />
              <MathText text="$K$ / 合并 KV（$C^{KV},\,\widetilde{KV}$）" />
            </span>
            <span>
              <i style={{ background: '#0e7490' }} />
              <MathText text="独立 $V$ 矩阵" />
            </span>
            <span>
              <i style={{ background: '#8353bb' }} />
              <MathText text="MLA 解耦 $k^R$" />
            </span>
            <span>
              <i style={{ background: '#6d3fb3' }} />
              <MathText text="CSA 索引 $k_{\text{idx}}$" />
            </span>
            <span>
              <i style={{ background: '#bf4b6a' }} />
              <MathText text="CSA2 远端 FP4" />
            </span>
            <span>
              <i style={{ background: '#b26219' }} />
              <MathText text="KDA 递推状态 $S_t$" />
            </span>
            <span>
              <i style={{ background: '#d97706' }} />
              <span>CSA Tail / KDA Conv</span>
            </span>
          </div>
        </div>

        <div className={styles.boardList}>{ARCH_ORDER.map(renderArchRow)}</div>
      </section>

      {/* Section 2: Attention Computation Process & MLA vs CSA Split Comparison */}
      <section id="arch-deep-dive" className={shared.card} aria-labelledby="deep-dive-title">
        <div className={shared.sectionHead}>
          <h2 id="deep-dive-title">Attention计算过程</h2>
          <div className={deepStyles.modeTabs} role="tablist" aria-label="深挖架构选择">
            {ARCH_ORDER.map(id => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={deepDiveMode === id}
                className={`${deepStyles.modeTab}${deepDiveMode === id ? ` ${deepStyles.modeTabActive}` : ''}`}
                onClick={() => setDeepDiveMode(id)}
              >
                {ATTENTION_ARCH_META[id].shortName}
              </button>
            ))}
            <button
              type="button"
              role="tab"
              aria-selected={deepDiveMode === 'mla_vs_csa'}
              className={`${deepStyles.modeTab} ${deepStyles.modeTabSpecial}${
                deepDiveMode === 'mla_vs_csa' ? ` ${deepStyles.modeTabActive}` : ''
              }`}
              onClick={() => setDeepDiveMode('mla_vs_csa')}
            >
              MLA vs CSA 双栏对比
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={deepDiveMode === 'csa_vs_csa2'}
              className={`${deepStyles.modeTab} ${deepStyles.modeTabSpecial}${
                deepDiveMode === 'csa_vs_csa2' ? ` ${deepStyles.modeTabActive}` : ''
              }`}
              onClick={() => setDeepDiveMode('csa_vs_csa2')}
            >
              CSA vs CSA2 双栏对比
            </button>
          </div>
        </div>

        {deepDiveMode === 'mla_vs_csa' ? (
          <div className={deepStyles.splitCompareGrid}>
            <div className={deepStyles.splitComparePane}>{renderDeepDiveCard('mla')}</div>
            <div className={deepStyles.splitComparePane}>{renderDeepDiveCard('csa')}</div>
          </div>
        ) : deepDiveMode === 'csa_vs_csa2' ? (
          <div className={deepStyles.splitCompareGrid}>
            <div className={deepStyles.splitComparePane}>{renderDeepDiveCard('csa')}</div>
            <div className={deepStyles.splitComparePane}>{renderDeepDiveCard('csa2')}</div>
          </div>
        ) : (
          renderDeepDiveCard(deepDiveMode)
        )}
      </section>

      {/* Section 3: Realistic LLM-Scale KV Memory & Decode Bandwidth Comparison */}
      <section className={shared.card} aria-labelledby="scale-calc-title">
        <div className={shared.sectionHead}>
          <h2 id="scale-calc-title">真实大模型尺度：单层 KV 显存与 Decode HBM 读取量</h2>
        </div>

        <div className={deepStyles.llmControlStrip}>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>num_tokens</code>
            <input
              type="number"
              className={shared.inputWide}
              min={64}
              max={limits.realContextLen}
              step={1024}
              value={c.realContextLen}
              onChange={e => updateRealInt('realContextLen', 64, limits.realContextLen, e.target.valueAsNumber)}
            />
          </label>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>num_heads</code>
            <input
              type="number"
              min={2}
              max={limits.realQHeads}
              step={8}
              value={c.realQHeads}
              onChange={e => updateRealInt('realQHeads', 2, limits.realQHeads, e.target.valueAsNumber)}
            />
          </label>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>num_kv_heads</code>
            <input
              type="number"
              min={1}
              max={limits.realGqaKvHeads}
              step={2}
              value={c.realGqaKvHeads}
              onChange={e => updateRealInt('realGqaKvHeads', 1, limits.realGqaKvHeads, e.target.valueAsNumber)}
            />
          </label>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>head_size</code>
            <input
              type="number"
              min={32}
              max={limits.realHeadDim}
              step={32}
              value={c.realHeadDim}
              onChange={e => updateRealInt('realHeadDim', 32, limits.realHeadDim, e.target.valueAsNumber)}
            />
          </label>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>tokens_per_state</code>
            <input
              type="number"
              min={2}
              max={limits.csaCompressRatio}
              value={c.csaCompressRatio}
              onChange={e => updateRealInt('csaCompressRatio', 2, limits.csaCompressRatio, e.target.valueAsNumber)}
            />
          </label>
          <label className={shared.numField}>
            <code className={deepStyles.varName}>index_topk</code>
            <input
              type="number"
              min={64}
              max={65536}
              step={256}
              value={llmCsaTopK}
              onChange={e => {
                if (Number.isFinite(e.target.valueAsNumber)) {
                  setLlmCsaTopK(Math.max(64, Math.min(65536, Math.round(e.target.valueAsNumber))))
                }
              }}
            />
          </label>

          <div className={shared.cfgGroup}>
            <code className={deepStyles.varName}>dtype</code>
            <div className={shared.segSwitch}>
              {(['bf16', 'fp8'] as KvDtype[]).map(dt => (
                <label key={dt}>
                  <input
                    type="radio"
                    name="llm-dtype"
                    checked={c.realKvDtype === dt}
                    onChange={() => change({ realKvDtype: dt })}
                  />
                  <span>{dt.toUpperCase()}</span>
                </label>
              ))}
            </div>
          </div>
        </div>

        <div className={deepStyles.chartsGrid}>
          <div className={deepStyles.chartCard}>
            <h3>
              单层 KV Cache 显存占用（<code className={deepStyles.varName}>num_tokens = {formatContextLen(llmParams.contextLen)}</code>）
            </h3>
            <div className={deepStyles.barList}>
              {ARCH_ORDER.map(id => {
                const m = llmMetrics[id]
                const f = llmFormulas[id]
                const meta = ATTENTION_ARCH_META[id]
                const pct = Math.max(1.5, (m.totalKvBytesPerLayer / Math.max(1, maxLlmKvBytes)) * 100)
                return (
                  <div key={id} className={deepStyles.barRow}>
                    <span className={`${deepStyles.barLabel} ${deepStyles[`text_${meta.accentToken}`]}`}>
                      {meta.shortName}
                    </span>
                    <div className={deepStyles.barTrack}>
                      <div
                        className={`${deepStyles.barFill} ${deepStyles[`fill_${meta.accentToken}`]}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className={deepStyles.barValue}>
                      <b>
                        {formatBytes(m.totalKvBytesPerLayer)}
                        <FormulaTip
                          tip={`相对 MHA 压缩比：\nmha_bytes / ${meta.shortName}_bytes = ${formatBytes(llmMetrics.mha.totalKvBytesPerLayer)} / ${formatBytes(m.totalKvBytesPerLayer)} = ${formatRatio(m.kvCompressionVsMha)}`}
                        >
                          <i>{formatRatio(m.kvCompressionVsMha)}</i>
                        </FormulaTip>
                      </b>
                    </span>
                    <FormulaTip tip={f.constantsTooltip} block className={deepStyles.barFormulaLines}>
                      <code className={deepStyles.barCode}>{f.totalKvSymbolic}</code>
                      <code className={deepStyles.barCodeNum}>{f.totalKvNumeric}</code>
                    </FormulaTip>
                  </div>
                )
              })}
            </div>
          </div>

          <div className={deepStyles.chartCard}>
            <h3>单步 Decode KV 读取量（每层 HBM 带宽）</h3>
            <div className={deepStyles.barList}>
              {ARCH_ORDER.map(id => {
                const m = llmMetrics[id]
                const f = llmFormulas[id]
                const meta = ATTENTION_ARCH_META[id]
                const pct = Math.max(1.5, (m.decodeReadBytesPerLayer / Math.max(1, maxLlmDecodeBytes)) * 100)
                const isCsa = id === 'csa' || id === 'csa2'
                const mainPct = isCsa ? (m.decodeMainReadBytes / Math.max(1, m.decodeReadBytesPerLayer)) * 100 : 100
                return (
                  <div key={id} className={deepStyles.barRow}>
                    <span className={`${deepStyles.barLabel} ${deepStyles[`text_${meta.accentToken}`]}`}>
                      {meta.shortName}
                    </span>
                    <div className={deepStyles.barTrack}>
                      {isCsa ? (
                        <div className={deepStyles.barFillSplit} style={{ width: `${pct}%` }}>
                          <span
                            className={id === 'csa2' ? deepStyles.fill_o : deepStyles.fill_cache}
                            style={{ width: `${mainPct}%` }}
                            title={
                              id === 'csa2'
                                ? `FP4 稀疏主 KV + FP8 SWA：${formatBytes(m.decodeMainReadBytes)}`
                                : `稀疏主 KV 读取：${formatBytes(m.decodeMainReadBytes)}`
                            }
                          />
                          <span
                            className={deepStyles.fill_indexer}
                            style={{ width: `${100 - mainPct}%` }}
                            title={
                              id === 'csa2'
                                ? `QSLI 候选块 MXFP4 索引扫描：${formatBytes(m.decodeIndexerReadBytes)}`
                                : `QLI 索引键扫描：${formatBytes(m.decodeIndexerReadBytes)}`
                            }
                          />
                        </div>
                      ) : (
                        <div
                          className={`${deepStyles.barFill} ${deepStyles[`fill_${meta.accentToken}`]}`}
                          style={{ width: `${pct}%` }}
                        />
                      )}
                    </div>
                    <span className={deepStyles.barValue}>
                      <b>
                        {formatBytes(m.decodeReadBytesPerLayer)}
                        <FormulaTip
                          tip={`相对 MHA 带宽降幅：\nmha_read / ${meta.shortName}_read = ${formatBytes(llmMetrics.mha.decodeReadBytesPerLayer)} / ${formatBytes(m.decodeReadBytesPerLayer)} = ${formatRatio(m.decodeReadReductionVsMha)}`}
                        >
                          <i>{formatRatio(m.decodeReadReductionVsMha)}</i>
                        </FormulaTip>
                      </b>
                    </span>
                    <FormulaTip tip={f.decodeTooltip} block className={deepStyles.barFormulaLines}>
                      <code className={deepStyles.barCode}>{f.decodeReadSymbolic}</code>
                      <code className={deepStyles.barCodeNum}>{f.decodeReadNumeric}</code>
                    </FormulaTip>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Section 4: Comprehensive 6-Architecture Comparison Table */}
      <section className={shared.card} aria-labelledby="compare-table-title">
        <div className={shared.sectionHead}>
          <h2 id="compare-table-title">七大注意力架构核心差异总表</h2>
        </div>

        <div className={deepStyles.tableWrap}>
          <table className={deepStyles.compareTable}>
            <thead>
              <tr>
                <th>架构</th>
                <th>Q 对应多少 KV</th>
                <th>K / V 是否合并</th>
                <th>按 Token 维压缩</th>
                <th>Decode 矩阵吸收</th>
                <th>KV 写入状态性</th>
                <th>输出投影特征</th>
                <th>代表模型 / 场景</th>
              </tr>
            </thead>
            <tbody>
              {ARCH_ORDER.map(id => {
                const meta = ATTENTION_ARCH_META[id]
                const spec = bundle.specs[id]
                const selected = deepDiveMode === id
                return (
                  <tr
                    key={id}
                    className={selected ? deepStyles.tableRowActive : undefined}
                    onClick={() => setDeepDiveMode(id)}
                  >
                    <td>
                      <span className={`${styles.archBadge} ${styles[`badge_${meta.accentToken}`]}`}>
                        {meta.shortName}
                      </span>
                      <div className={deepStyles.tableSubName}>{meta.zhName}</div>
                    </td>
                    <td>
                      <b><MathText text={spec.trace.ratioLabel} /></b>
                      <div className={deepStyles.tableMuted}><MathText text={meta.headMappingSummary} /></div>
                    </td>
                    <td>
                      <span className={spec.trace.kvMerged ? styles.pillYesPurple : styles.pillNo}>
                        <MathText text={spec.trace.kvMergedLabel} />
                      </span>
                    </td>
                    <td>
                      <span className={spec.trace.tokenCompressed ? styles.pillYesGreen : styles.pillNo}>
                        <MathText text={spec.trace.tokenCompressedLabel} />
                      </span>
                    </td>
                    <td><MathText text={meta.needsAbsorption} /></td>
                    <td><MathText text={meta.kvWriteStatefulness} /></td>
                    <td><MathText text={meta.outputProjection} /></td>
                    <td>{meta.representatives}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      <MatrixZoomDialog payload={zoomPayload} onClose={() => setZoomPayload(null)} />
    </div>
  )
}
