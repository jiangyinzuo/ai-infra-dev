import { useRef, type PointerEvent, type ReactNode } from 'react'
import type {
  SparseAllLayersBundle,
  SparseAllLayersMatrix,
  SparseLayerRowData,
} from '../../features/model-arch/sparseAttentionModel.ts'
import styles from './SparseDualPlane25D.module.css'

/**
 * Clean 2D Flow Stage + Interactive Layer Scroller:
 *   - Rows    = Token sequence `0 .. num_tokens - 1`
 *   - Columns = 1. Token  ──▶  2. Indexer (k_cache)  ──▶  3. Main KV / Long KV (+ Local SWA)
 *   - Layer   = Number input + up/down steppers + clickable/draggable minimap across each model's real layers
 */

export function SparseDualPlane25D({
  bundle,
  matrix,
  activeRow,
  onSelectLayer,
  onToggleCsa2Block,
  localControls,
}: {
  bundle: SparseAllLayersBundle
  matrix: SparseAllLayersMatrix
  activeRow: SparseLayerRowData
  onSelectLayer: (layerIndex: number) => void
  onToggleCsa2Block?: (blockIndex: number) => void
  localControls?: ReactNode
}) {
  const { tokens, compressRatio: globalR, tokenChars, slidingWindow, qsliLayers } = bundle
  const arch = matrix.id
  const rows = matrix.rows
  const L = Math.max(1, rows.length)
  const candSrc = matrix.candidateSourceLayer
  const selectedBlocks = new Set(matrix.selectedBlockIds ?? [])

  const activeL = activeRow.layerIndex
  const selectedSet = new Set(activeRow.selectedIndices)
  const isFollower = activeRow.role === 'follower'
  const isSwaOnly = activeRow.role === 'swa_only'
  const isKdaLinear = activeRow.role === 'kda_linear'
  const isC128Dense = activeRow.role === 'c128_dense'
  const isCandSource = activeRow.role === 'candidate_source'
  const isQsliRefine = activeRow.role === 'qsli_refine'
  const isNonSparseLayer = isSwaOnly || isKdaLinear || isC128Dense

  // Effective compression ratio on the currently viewed layer:
  // - CSA2 follows DeepSeek-V4.1-Flash's exact `compress_ratios = [0,0] + [2]*18 + [1]*20`
  // - KPool / CSA follow global `tokens_per_state`
  const r = arch === 'csa2_qsli' ? (activeRow.compressRatio ?? 1) : globalR
  const compressedCount = r > 1 ? Math.floor(tokens / r) : tokens
  const tailCount = r > 1 ? tokens % r : 0
  const c128Count = Math.floor(tokens / 128)
  const c128Tail = tokens % 128
  const swaCount = Math.min(tokens, slidingWindow)

  // Exact vllm_ascend/models/deepseek_v41/model.py:775:
  // - Layer 20 (candidate_source) FULL-SCANS all blocks and outputs candidates (no pruned 0-access blocks!)
  // - Layers 24..39 (usesCandidateFilter = true) skip pruned blocks with 0 memory access!
  const usesCandidateFilter = Boolean(activeRow.usesCandidateFilter)
  const showCoarseBlocks =
    arch === 'csa2_qsli' &&
    !isSwaOnly &&
    r === 1 &&
    candSrc !== null &&
    activeL >= candSrc &&
    Boolean(matrix.coarseBlocks && matrix.coarseBlocks.length > 0)

  // Click / drag scrubbing on the compact layer minimap bar
  const minimapRef = useRef<HTMLDivElement | null>(null)
  const draggingRef = useRef(false)
  const pickFromMinimap = (clientX: number) => {
    const el = minimapRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0) return
    const ratio = Math.max(0, Math.min(0.999999, (clientX - rect.left) / rect.width))
    onSelectLayer(Math.floor(ratio * L))
  }
  const onMapDown = (e: PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true
    e.currentTarget.setPointerCapture(e.pointerId)
    pickFromMinimap(e.clientX)
  }
  const onMapMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return
    pickFromMinimap(e.clientX)
  }
  const onMapUp = (e: PointerEvent<HTMLDivElement>) => {
    draggingRef.current = false
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
  }

  const clampLayer = (val: number) => Math.max(0, Math.min(L - 1, Math.round(val)))

  // 2D SVG Flow Geometry (Rows = Tokens, Columns = Token -> Indexer -> Main KV)
  const rowPitch = tokens <= 18 ? 22 : tokens <= 26 ? 19 : 16
  const boxH = rowPitch - 3
  const headerH = 34
  const bottomPad = 14
  const svgH = headerH + tokens * rowPitch + bottomPad

  const xTok = 6
  const wTok = 78
  const isCsa2 = arch === 'csa2_qsli'
  const showSwaCol = (isCsa2 || arch === 'csa_qli') && swaCount > 0
  const xIdx = isCsa2 ? 164 : showSwaCol ? 120 : 128
  const wIdx = isCsa2 ? 132 : showSwaCol ? 136 : 148
  const xMain = isCsa2 ? 334 : showSwaCol ? 296 : 324
  const wMain = isCsa2 ? 140 : showSwaCol ? 166 : 156
  const xSwa = xMain + wMain + (isCsa2 ? 24 : 20)
  const wSwa = isCsa2 ? 102 : 96
  const svgW = showSwaCol ? xSwa + wSwa + 8 : xMain + wMain + 8

  const compressedChars = (slot: number) =>
    r > 1 ? tokenChars.slice(slot * r, slot * r + r).join('') : (tokenChars[slot] ?? '')
  const compressedDetail = (slot: number) => {
    if (r <= 1) return `Token ${slot}「${tokenChars[slot] ?? ''}」`
    const t0 = slot * r
    return Array.from({ length: r }, (_, k) => `Token ${t0 + k}「${tokenChars[t0 + k] ?? ''}」`).join('、')
  }

  const tokY = (i: number) => headerH + i * rowPitch
  const tokMidY = (i: number) => tokY(i) + boxH / 2

  const slotMidY = (slot: number) =>
    r > 1 ? (tokMidY(slot * r) + tokMidY(slot * r + r - 1)) / 2 : tokMidY(slot)
  const slotY = (slot: number) => slotMidY(slot) - boxH / 2

  const curvePath = (x1: number, y1: number, x2: number, y2: number) => {
    const mx = (x1 + x2) / 2
    return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`
  }

  // Color palette 100% synchronized with `shareStrip` boxes & `rolePill` badges!
  const roleColor = (role: SparseLayerRowData['role']) => {
    if (role === 'swa_only') return '#0284c7'
    if (role === 'kda_linear') return '#94a3b8'
    if (role === 'c128_dense') return '#f59e0b'
    if (role === 'qli_source') return '#1d4ed8'
    if (role === 'candidate_source') return '#d97706'
    if (role === 'qsli_refine') return '#7c3aed'
    if (role === 'leader' || role === 'independent') return '#0d7a63'
    return '#cbd5e1'
  }

  const patternId = `flow-pruned-${arch}`

  return (
    <div className={styles.wrap} aria-label={`${arch} Token 到 Indexer 到 Main KV 映射图`}>
      {/* Compact Layer Stepper + Number Input + Local Controls */}
      <div className={styles.topBar}>
        <div className={styles.layerControl}>
          <span className={styles.layerLabel}>Layer</span>
          <input
            type="number"
            className={styles.layerInput}
            min={0}
            max={L - 1}
            value={activeL}
            aria-label={`${arch} 当前层号`}
            onChange={e => {
              if (Number.isFinite(e.target.valueAsNumber)) {
                onSelectLayer(clampLayer(e.target.valueAsNumber))
              }
            }}
          />
          <span className={styles.layerMax}>/ {L - 1}（共 {L} 层）</span>
          <span className={`${styles.rolePill} ${styles[`role_${activeRow.role}`]}`}>
            {activeRow.roleBadge}
          </span>
        </div>

        {localControls && <div className={styles.localControls}>{localControls}</div>}
      </div>

      {/* Slim clickable/draggable full-model Layer Minimap (0 .. L-1) */}
      <div
        ref={minimapRef}
        className={styles.minimap}
        onPointerDown={onMapDown}
        onPointerMove={onMapMove}
        onPointerUp={onMapUp}
        title={`点击或拖动快速切换层（${matrix.modelName} 层 0 – 层 ${L - 1}）`}
      >
        {rows.map(row => (
          <span
            key={`mm-${row.layerIndex}`}
            className={`${styles.minimapCell}${row.layerIndex === activeL ? ` ${styles.minimapCellActive}` : ''}`}
            style={{ background: roleColor(row.role) }}
          />
        ))}
      </div>

      {/* Main 2D Flow SVG: Rows = Tokens, Columns = Token -> Indexer -> Main KV */}
      <div className={styles.scroller}>
        <svg
          viewBox={`0 0 ${svgW} ${svgH}`}
          className={styles.svg}
        >
          <defs>
            <pattern id={patternId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
              <rect width="6" height="6" fill="#f8fafc" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="#cbd5e1" strokeWidth="1.5" />
            </pattern>
            <marker id={`arr-${arch}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#0d7a63" />
            </marker>
            <marker id={`arr-reuse-${arch}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#16a34a" />
            </marker>
            <marker id={`arr-amber-${arch}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#d97706" />
            </marker>
            <marker id={`arr-cyan-${arch}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#0284c7" />
            </marker>
          </defs>

          {/* Column Headers */}
          <text x={xTok + wTok / 2} y={13} textAnchor="middle" className={styles.colTitle}>
            1. Token
          </text>
          <text x={xTok + wTok / 2} y={25} textAnchor="middle" className={styles.colSub}>
            {tokens} 行
          </text>

          {showCoarseBlocks && candSrc !== null && (
            <g>
              <text
                x={xIdx - 27}
                y={13}
                textAnchor="middle"
                className={isCandSource ? styles.blkLabelAmber : styles.blkLabelOn}
              >
                {usesCandidateFilter ? '候选 Block' : '粗筛 Block'}
              </text>
              <text
                x={xIdx - 27}
                y={25}
                textAnchor="middle"
                className={isCandSource ? styles.colSubAmber : styles.colSub}
              >
                {isCandSource ? '本层产出' : `复用层 ${candSrc}`}
              </text>
            </g>
          )}

          <text x={xIdx + wIdx / 2} y={13} textAnchor="middle" className={styles.colTitle}>
            2. Indexer (k_cache)
          </text>
          <text x={xIdx + wIdx / 2} y={25} textAnchor="middle" className={styles.colSub}>
            {isKdaLinear
              ? 'KDA 层无 Indexer'
              : isC128Dense
                ? 'C128 层无 Indexer'
                : isSwaOnly
                  ? '纯 SWA 无 Indexer'
                  : arch === 'dsa_sfa'
                    ? isFollower
                      ? `无 KVCache（复用层 ${activeRow.indexSourceLayer}）`
                      : `${tokens} 行（1:1）`
                    : arch === 'csa2_qsli'
                      ? activeRow.ownsK
                        ? r === 1
                          ? `${compressedCount} 行（C1 1:1）`
                          : `${compressedCount} 行（C2 1/${r}）`
                        : `共享层 ${activeRow.kvSourceLayer}（${compressedCount} 行，${r === 1 ? 'C1 1:1' : `C2 1/${r}`}）`
                      : `${compressedCount} 行（1/${r}）`}
          </text>

          <text x={xMain + wMain / 2} y={13} textAnchor="middle" className={styles.colTitle}>
            {arch === 'csa2_qsli' ? '3. Long KV' : '3. Main KV'}
          </text>
          <text
            x={xMain + wMain / 2}
            y={25}
            textAnchor="middle"
            className={arch === 'kpool' && !isKdaLinear ? styles.colSubAmber : styles.colSub}
          >
            {isKdaLinear
              ? '线性递归态（无逐 Token KV）'
              : isC128Dense
                ? c128Count > 0
                  ? `${c128Count} 行（128:1 直读）${c128Tail > 0 ? `+${c128Tail}/128` : ''}`
                  : `0 行（凑整中 ${c128Tail}/128）`
                : isSwaOnly
                  ? '无 Long KV'
                  : arch === 'dsa_sfa'
                    ? `${tokens} 行（不压缩）`
                    : arch === 'kpool'
                      ? `${tokens} 行（不压缩，1→${r} 展开）`
                      : arch === 'csa_qli'
                        ? `${compressedCount} 行（1/${r} 压缩）`
                        : activeRow.ownsK
                          ? `${compressedCount} 行（本层共享源，${r === 1 ? '1:1' : `1/${r}`}）`
                          : `共享层 ${activeRow.kvSourceLayer}（${compressedCount} 行）`}
          </text>

          {showSwaCol && (
            <g>
              <title>
                {!isSwaOnly
                  ? '非二选一、非两路输出相加：Long KV（源层 FP4）与 Local SWA（本层 FP8）直接 concat 拼成同一批 KV，做一次联合 Softmax([K_long, K_swa])'
                  : `纯本地 FP8 SWA 窗口（近端 ${swaCount} 行）`}
              </title>
              {arch === 'csa2_qsli' && !isSwaOnly && (
                <text x={xMain + wMain + 12} y={14} textAnchor="middle" className={styles.colSubCyan}>
                  拼接
                </text>
              )}
              <text x={xSwa + wSwa / 2} y={13} textAnchor="middle" className={styles.colTitleCyan}>
                Local SWA
              </text>
              <text x={xSwa + wSwa / 2} y={25} textAnchor="middle" className={styles.colSubCyan}>
                {arch === 'csa2_qsli' && !isSwaOnly ? `本层 FP8，联合 Softmax` : `近端 ${swaCount} 行`}
              </text>
            </g>
          )}

          <line x1={8} y1={30} x2={svgW - 8} y2={30} stroke="#e2e8f0" strokeWidth={1} />

          {/* ================================================================= */}
          {/* CONNECTOR LAYER A: Column 1 (Tokens) ──▶ Column 2 (Indexer)       */}
          {/* ================================================================= */}
          {arch === 'dsa_sfa' &&
            Array.from({ length: tokens }, (_, i) => {
              const y = tokMidY(i)
              const sel = selectedSet.has(i)
              return (
                <line
                  key={`c12-dsa-${i}`}
                  x1={xTok + wTok}
                  y1={y}
                  x2={xIdx}
                  y2={y}
                  stroke={isFollower ? '#e2e8f0' : sel ? '#0d7a63' : '#cbd5e1'}
                  strokeWidth={sel && !isFollower ? 1.3 : 0.85}
                  strokeDasharray={isFollower ? '3 2' : undefined}
                />
              )
            })}

          {!isNonSparseLayer &&
            (arch === 'kpool' || arch === 'csa_qli' || arch === 'csa2_qsli') &&
            Array.from({ length: compressedCount }, (_, slot) => {
              const sy = slotMidY(slot)
              const blkIdx = Math.floor(slot / bundle.candidateBlockSize)
              const pruned = usesCandidateFilter && !selectedBlocks.has(blkIdx)
              const sel = selectedSet.has(slot)
              const fanIn = Math.max(1, r)
              return (
                <g key={`c12-cmp-${slot}`}>
                  {Array.from({ length: fanIn }, (_, k) => {
                    const ti = slot * fanIn + k
                    return (
                      <path
                        key={`c12-cmp-${slot}-${k}`}
                        d={curvePath(xTok + wTok, tokMidY(ti), xIdx, sy)}
                        fill="none"
                        stroke={pruned ? '#e2e8f0' : sel ? '#0d7a63' : '#cbd5e1'}
                        strokeWidth={sel && !pruned ? 1.25 : 0.85}
                        strokeDasharray={pruned ? '2.5 2' : undefined}
                      />
                    )
                  })}
                </g>
              )
            })}

          {/* KPool trailing tokens -> tail_cache ring */}
          {arch === 'kpool' &&
            !isKdaLinear &&
            tailCount > 0 &&
            Array.from({ length: tailCount }, (_, k) => {
              const ti = compressedCount * r + k
              const y = tokMidY(ti)
              return (
                <line
                  key={`c12-ktail-${k}`}
                  x1={xTok + wTok}
                  y1={y}
                  x2={xIdx}
                  y2={y}
                  stroke="#d97706"
                  strokeWidth={1.15}
                  strokeDasharray="3 2"
                />
              )
            })}

          {/* ================================================================= */}
          {/* CONNECTOR LAYER B: Column 2 (Indexer) ──▶ Column 3 (Main KV)      */}
          {/* ================================================================= */}
          {arch === 'dsa_sfa' &&
            Array.from(selectedSet).map(i => {
              const y = tokMidY(i)
              return (
                <line
                  key={`c23-dsa-${i}`}
                  x1={xIdx + wIdx}
                  y1={y}
                  x2={xMain - 2}
                  y2={y}
                  stroke={isFollower ? '#16a34a' : '#0d7a63'}
                  strokeWidth={1.55}
                  strokeDasharray={isFollower ? '4 2.5' : undefined}
                  markerEnd={isFollower ? `url(#arr-reuse-${arch})` : `url(#arr-${arch})`}
                />
              )
            })}

          {/* KPool: 1 -> r EXPANDING FAN-OUT BEAMS onto FULL-LENGTH Main KV! */}
          {arch === 'kpool' &&
            !isKdaLinear &&
            Array.from(selectedSet).map(slot => {
              const sy = slotMidY(slot)
              return (
                <g key={`c23-kp-${slot}`}>
                  {Array.from({ length: r }, (_, k) => {
                    const ti = slot * r + k
                    return (
                      <path
                        key={`c23-kp-${slot}-${k}`}
                        d={curvePath(xIdx + wIdx, sy, xMain - 2, tokMidY(ti))}
                        fill="none"
                        stroke="#0d7a63"
                        strokeWidth={1.5}
                        markerEnd={`url(#arr-${arch})`}
                      />
                    )
                  })}
                </g>
              )
            })}

          {arch === 'kpool' &&
            !isKdaLinear &&
            tailCount > 0 &&
            Array.from({ length: tailCount }, (_, k) => {
              const ti = compressedCount * r + k
              const y = tokMidY(ti)
              return (
                <line
                  key={`c23-ktail-${k}`}
                  x1={xIdx + wIdx}
                  y1={y}
                  x2={xMain - 2}
                  y2={y}
                  stroke="#d97706"
                  strokeWidth={1.4}
                  strokeDasharray="3.5 2"
                  markerEnd={`url(#arr-amber-${arch})`}
                />
              )
            })}

          {/* CSA & CSA2: 1 -> 1 STRAIGHT HORIZONTAL BEAM */}
          {!isNonSparseLayer &&
            (arch === 'csa_qli' || arch === 'csa2_qsli') &&
            Array.from(selectedSet).map(slot => {
              const sy = slotMidY(slot)
              return (
                <line
                  key={`c23-csa-${slot}`}
                  x1={xIdx + wIdx}
                  y1={sy}
                  x2={xMain - 2}
                  y2={sy}
                  stroke={isFollower ? '#16a34a' : '#0d7a63'}
                  strokeWidth={1.6}
                  strokeDasharray={isFollower ? '4 2.5' : undefined}
                  markerEnd={isFollower ? `url(#arr-reuse-${arch})` : `url(#arr-${arch})`}
                />
              )
            })}

          {/* CSA Main Tail direct bypass */}
          {arch === 'csa_qli' &&
            !isNonSparseLayer &&
            tailCount > 0 &&
            Array.from({ length: tailCount }, (_, k) => {
              const ti = compressedCount * r + k
              const y = tokMidY(ti)
              return (
                <line
                  key={`c13-ctail-${k}`}
                  x1={xTok + wTok}
                  y1={y}
                  x2={xMain - 2}
                  y2={y}
                  stroke="#d97706"
                  strokeWidth={1.35}
                  strokeDasharray="4 2.5"
                  markerEnd={`url(#arr-amber-${arch})`}
                />
              )
            })}

          {/* Local SWA direct cyan bypass */}
          {showSwaCol &&
            Array.from({ length: swaCount }, (_, k) => {
              const ti = tokens - swaCount + k
              const y = tokMidY(ti)
              return (
                <line
                  key={`c14-swa-${k}`}
                  x1={xTok + wTok}
                  y1={y}
                  x2={xSwa - 2}
                  y2={y}
                  stroke="#0284c7"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                  opacity={isSwaOnly ? 0.85 : 0.45}
                  markerEnd={`url(#arr-cyan-${arch})`}
                />
              )
            })}

          {/* ================================================================= */}
          {/* COLUMN 1 CELLS: Original Token Sequence (`0 .. num_tokens - 1`)   */}
          {/* ================================================================= */}
          {tokenChars.map((ch, i) => {
            const inTail = isC128Dense
              ? i >= c128Count * 128
              : !isNonSparseLayer &&
                (arch === 'kpool' || arch === 'csa_qli' || (arch === 'csa2_qsli' && r > 1)) &&
                i >= compressedCount * r
            const inSwa = showSwaCol && i >= tokens - swaCount
            const inC128Done = isC128Dense && i < c128Count * 128
            const y = tokY(i)
            return (
              <g key={`tok-${i}`}>
                <rect
                  x={xTok}
                  y={y}
                  width={wTok}
                  height={boxH}
                  rx={3}
                  fill={inSwa ? '#f0f9ff' : inTail ? '#fffbeb' : inC128Done ? '#ecfdf5' : '#f8fafc'}
                  stroke={inSwa ? '#0284c7' : inTail ? '#d97706' : inC128Done ? '#0d7a63' : '#94a3b8'}
                  strokeWidth={0.95}
                />
                <text x={xTok + 5} y={y + boxH / 2 + 3.5} className={styles.tokIdx}>
                  {i}
                </text>
                <text x={xTok + 28} y={y + boxH / 2 + 3.5} className={styles.tokChar}>
                  {ch}
                </text>
                {inSwa ? (
                  <text x={xTok + wTok - 4} y={y + boxH / 2 + 3} textAnchor="end" className={styles.miniTagCyan}>
                    SWA
                  </text>
                ) : (
                  inTail && (
                    <text x={xTok + wTok - 4} y={y + boxH / 2 + 3} textAnchor="end" className={styles.miniTagAmber}>
                      Tail
                    </text>
                  )
                )}
              </g>
            )
          })}

          {/* ================================================================= */}
          {/* COLUMN 2 CELLS: Indexer (`k_cache`)                               */}
          {/* ================================================================= */}
          {isNonSparseLayer && (() => {
            const bannerY = Math.min(headerH + (tokens * rowPitch) / 2, headerH + 120)
            return (
              <g>
                <rect
                  x={xIdx}
                  y={headerH + 6}
                  width={wIdx}
                  height={Math.max(40, tokens * rowPitch - 12)}
                  rx={4}
                  fill="#f8fafc"
                  stroke="#cbd5e1"
                  strokeWidth={1}
                  strokeDasharray="4 3"
                />
                <text x={xIdx + wIdx / 2} y={bannerY - 4} textAnchor="middle" className={styles.ghostBanner}>
                  {isKdaLinear ? 'KDA 线性层无 Indexer' : isC128Dense ? 'C128 层无 Indexer' : '纯 SWA 层无 Indexer'}
                </text>
                <text x={xIdx + wIdx / 2} y={bannerY + 12} textAnchor="middle" className={styles.ghostSub}>
                  {isKdaLinear
                    ? '3:1 混合层，切至 3, 7, 11... 查看 KPool'
                    : isC128Dense
                      ? '不经 Top-K，每 128 Token 直压 Main KV'
                      : '切至后续层查看稀疏检索'}
                </text>
              </g>
            )
          })()}

          {/* C128 pass-through merge brackets & arrows (rendered ON TOP of Column 2 ghost box) */}
          {isC128Dense && (
            <g>
              {Array.from({ length: c128Count }, (_, slot) => {
                const y0 = tokY(slot * 128)
                const y1 = tokY(slot * 128 + 127) + boxH
                const yArrow = y0 + 16
                const bx = xTok + wTok + 12
                return (
                  <g key={`c128-conn-${slot}`}>
                    <path
                      d={`M ${xTok + wTok + 3} ${y0 + 2} L ${bx} ${y0 + 2} L ${bx} ${y1 - 2} L ${xTok + wTok + 3} ${y1 - 2}`}
                      fill="none"
                      stroke="#0d7a63"
                      strokeWidth={1.35}
                    />
                    <line
                      x1={bx}
                      y1={yArrow}
                      x2={xMain - 2}
                      y2={yArrow}
                      stroke="#0d7a63"
                      strokeWidth={1.65}
                      markerEnd={`url(#arr-${arch})`}
                    />
                  </g>
                )
              })}
              {c128Tail > 0 && (() => {
                const y0 = tokY(c128Count * 128)
                const y1 = tokY(tokens - 1) + boxH
                const yArrow = Math.min(y0 + 16, (y0 + y1) / 2)
                const bx = xTok + wTok + 12
                return (
                  <g>
                    <path
                      d={`M ${xTok + wTok + 3} ${y0 + 2} L ${bx} ${y0 + 2} L ${bx} ${y1 - 2} L ${xTok + wTok + 3} ${y1 - 2}`}
                      fill="none"
                      stroke="#d97706"
                      strokeWidth={1.3}
                    />
                    <line
                      x1={bx}
                      y1={yArrow}
                      x2={xMain - 2}
                      y2={yArrow}
                      stroke="#d97706"
                      strokeWidth={1.45}
                      markerEnd={`url(#arr-amber-${arch})`}
                    />
                  </g>
                )
              })()}
            </g>
          )}

          {/* DSA / SFA */}
          {arch === 'dsa_sfa' &&
            tokenChars.map((ch, i) => {
              const sel = selectedSet.has(i)
              const y = tokY(i)
              const fill = isFollower ? (sel ? '#dcfce7' : '#ffffff') : sel ? '#0d7a63' : '#f8fafc'
              const stroke = isFollower ? (sel ? '#16a34a' : '#cbd5e1') : sel ? '#065f46' : '#cbd5e1'
              return (
                <g key={`idx-dsa-${i}`}>
                  <rect
                    x={xIdx}
                    y={y}
                    width={wIdx}
                    height={boxH}
                    rx={3}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={sel ? 1.1 : 0.85}
                    strokeDasharray={isFollower ? '3 2' : undefined}
                  />
                  <text
                    x={xIdx + wIdx / 2}
                    y={y + boxH / 2 + 3.5}
                    textAnchor="middle"
                    className={sel && !isFollower ? styles.cellTextWhite : styles.cellText}
                  >
                    {isFollower
                      ? sel
                        ? `复用层 ${activeRow.indexSourceLayer}「${ch}」`
                        : '0 扫描'
                      : `Key ${i}「${ch}」`}
                  </text>
                </g>
              )
            })}

          {/* KPool (Sparse MLA layers 3, 7, 11, ...) */}
          {arch === 'kpool' && !isKdaLinear && (
            <g>
              {Array.from({ length: compressedCount }, (_, slot) => {
                const sel = selectedSet.has(slot)
                const y = slotY(slot)
                return (
                  <g key={`idx-kp-${slot}`}>
                    <title>Pool {slot}：{compressedDetail(slot)}，选中后展开 {r} 行未压缩 Main KV</title>
                    <rect
                      x={xIdx}
                      y={y}
                      width={wIdx}
                      height={boxH}
                      rx={3.5}
                      fill={sel ? '#0d7a63' : '#f1f5f9'}
                      stroke={sel ? '#065f46' : '#94a3b8'}
                      strokeWidth={sel ? 1.15 : 0.9}
                    />
                    <text
                      x={xIdx + wIdx / 2}
                      y={y + boxH / 2 + 3.5}
                      textAnchor="middle"
                      className={sel ? styles.cellTextWhite : styles.cellText}
                    >
                      Pool {slot}「{compressedChars(slot)}」
                    </text>
                  </g>
                )
              })}
              {tailCount > 0 &&
                Array.from({ length: tailCount }, (_, k) => {
                  const ti = compressedCount * r + k
                  const y = tokY(ti)
                  return (
                    <g key={`idx-kptail-${k}`}>
                      <rect
                        x={xIdx}
                        y={y}
                        width={wIdx}
                        height={boxH}
                        rx={3}
                        fill="#fef3c7"
                        stroke="#d97706"
                        strokeWidth={1}
                        strokeDasharray="3 2"
                      />
                      <text x={xIdx + wIdx / 2} y={y + boxH / 2 + 3.5} textAnchor="middle" className={styles.cellTextAmber}>
                        tail_cache「{tokenChars[ti]}」
                      </text>
                    </g>
                  )
                })}
            </g>
          )}

          {/* CSA (QLI): C4 layers */}
          {arch === 'csa_qli' &&
            !isNonSparseLayer &&
            Array.from({ length: compressedCount }, (_, slot) => {
              const sel = selectedSet.has(slot)
              const y = slotY(slot)
              return (
                <g key={`idx-csa-${slot}`}>
                  <title>QLI Key {slot}：{compressedDetail(slot)}，1:1 映射 Main KV {slot}</title>
                  <rect
                    x={xIdx}
                    y={y}
                    width={wIdx}
                    height={boxH}
                    rx={3.5}
                    fill={sel ? '#0d7a63' : '#f1f5f9'}
                    stroke={sel ? '#065f46' : '#94a3b8'}
                    strokeWidth={sel ? 1.15 : 0.9}
                  />
                  <text
                    x={xIdx + wIdx / 2}
                    y={y + boxH / 2 + 3.5}
                    textAnchor="middle"
                    className={sel ? styles.cellTextWhite : styles.cellText}
                  >
                    Key {slot}「{compressedChars(slot)}」
                  </text>
                </g>
              )
            })}

          {/* CSA2 (QLI -> QSLI): C2 layers (2..19) vs C1 Candidate Source (20..23) vs QSLI Refine (24..39) */}
          {arch === 'csa2_qsli' && !isSwaOnly && (
            <g>
              {/* Coarse-block frames shown on Layer 20..39 (C1 zone where Layer 20 emits candidate blocks) */}
              {showCoarseBlocks &&
                matrix.coarseBlocks?.map(blk => {
                  const s0 = blk.slotIndices[0]
                  const s1 = blk.slotIndices[blk.slotIndices.length - 1]
                  const y0 = slotY(s0) - 2
                  const y1 = slotY(s1) + boxH + 2
                  const clickable = Boolean(onToggleCsa2Block && qsliLayers > 0)
                  const allKeysHit = blk.slotIndices.length > 0 && blk.slotIndices.every(s => selectedSet.has(s))
                  const litFill = usesCandidateFilter
                    ? blk.selected
                      ? allKeysHit
                        ? 'rgba(124, 58, 237, 0.24)'
                        : 'rgba(124, 58, 237, 0.12)'
                      : 'rgba(241, 245, 249, 0.65)'
                    : isCandSource
                      ? blk.selected
                        ? 'rgba(217, 119, 6, 0.20)'
                        : 'rgba(248, 250, 252, 0.55)'
                      : blk.selected
                        ? 'rgba(22, 163, 74, 0.12)'
                        : 'rgba(248, 250, 252, 0.55)'
                  const litStroke = usesCandidateFilter
                    ? blk.selected
                      ? '#7c3aed'
                      : '#cbd5e1'
                    : isCandSource
                      ? blk.selected
                        ? '#d97706'
                        : '#cbd5e1'
                      : blk.selected
                        ? '#16a34a'
                        : '#cbd5e1'
                  return (
                    <g
                      key={`blk-box-${blk.blockIndex}`}
                      style={clickable ? { cursor: 'pointer' } : undefined}
                      onClick={clickable ? () => onToggleCsa2Block?.(blk.blockIndex) : undefined}
                    >
                      <title>
                        Block {blk.blockIndex}（Key {s0}–{s1}）：
                        {usesCandidateFilter
                          ? blk.selected
                            ? `复用层 ${candSrc} 候选 Block，点击切换淘汰`
                            : `层 ${candSrc} 粗筛已淘汰，点击恢复候选`
                          : isCandSource
                            ? blk.selected
                              ? '本层粗筛入选 Block，点击取消入选'
                              : '本层粗筛未入选，点击选为候选 Block'
                            : blk.selected
                              ? `复用层 ${candSrc} 粗筛入选 Block，点击取消`
                              : `层 ${candSrc} 未入选，点击选为候选 Block`}
                      </title>
                      <rect
                        x={xIdx - 54}
                        y={y0}
                        width={wIdx + 59}
                        height={y1 - y0}
                        rx={4}
                        fill={litFill}
                        stroke={litStroke}
                        strokeWidth={blk.selected ? 1.45 : 0.85}
                        strokeDasharray={!blk.selected ? '3 2' : undefined}
                      />
                      <text
                        x={xIdx - 27}
                        y={(y0 + y1) / 2 + 3.5}
                        textAnchor="middle"
                        className={
                          blk.selected
                            ? usesCandidateFilter
                              ? styles.blkLabelOn
                              : isCandSource
                                ? styles.blkLabelAmber
                                : styles.blkLabelOn
                            : styles.blkLabelOff
                        }
                      >
                        Block {blk.blockIndex}
                      </text>
                    </g>
                  )
                })}

              {Array.from({ length: compressedCount }, (_, slot) => {
                const blkIdx = Math.floor(slot / bundle.candidateBlockSize)
                const inSelectedBlock = selectedBlocks.has(blkIdx)
                const pruned = usesCandidateFilter && !inSelectedBlock
                const sel = selectedSet.has(slot)
                const y = slotY(slot)
                const fill = pruned
                  ? `url(#${patternId})`
                  : sel
                    ? isFollower
                      ? '#dcfce7'
                      : isQsliRefine
                        ? '#7c3aed'
                        : isCandSource
                          ? '#d97706'
                          : '#0d7a63'
                    : isCandSource && inSelectedBlock
                      ? '#fef3c7'
                      : usesCandidateFilter
                        ? '#ede9fe'
                        : '#f1f5f9'
                const stroke = pruned
                  ? '#cbd5e1'
                  : sel
                    ? isFollower
                      ? '#16a34a'
                      : isQsliRefine
                        ? '#5b21b6'
                        : isCandSource
                          ? '#b45309'
                          : '#065f46'
                    : isCandSource && inSelectedBlock
                      ? '#d97706'
                      : usesCandidateFilter
                        ? '#8b5cf6'
                        : '#94a3b8'
                return (
                  <g
                    key={`idx-csa2-${slot}`}
                    style={showCoarseBlocks && onToggleCsa2Block && qsliLayers > 0 ? { cursor: 'pointer' } : undefined}
                    onClick={
                      showCoarseBlocks && onToggleCsa2Block && qsliLayers > 0
                        ? () => onToggleCsa2Block(blkIdx)
                        : undefined
                    }
                  >
                    <title>
                      Key {slot}（{compressedDetail(slot)}）：
                      {pruned
                        ? 'QLI 粗筛淘汰'
                        : sel
                          ? isFollower
                            ? `复用层 ${activeRow.indexSourceLayer}`
                            : '本层命中'
                          : '未入选'}
                    </title>
                    <rect
                      x={xIdx}
                      y={y}
                      width={wIdx}
                      height={boxH}
                      rx={3.5}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={sel ? 1.15 : 0.9}
                      strokeDasharray={pruned || isFollower ? '3 2' : undefined}
                    />
                    <text
                      x={xIdx + wIdx / 2}
                      y={y + boxH / 2 + 3.5}
                      textAnchor="middle"
                      className={sel && !isFollower ? styles.cellTextWhite : styles.cellText}
                    >
                      Key {slot}「{compressedChars(slot)}」
                    </text>
                  </g>
                )
              })}
            </g>
          )}

          {/* ================================================================= */}
          {/* COLUMN 3 CELLS: Main KV / Long KV (+ Local SWA)                   */}
          {/* ================================================================= */}
          {(isKdaLinear || isSwaOnly) && (() => {
            const bannerY = Math.min(headerH + (tokens * rowPitch) / 2, headerH + 120)
            return (
              <g>
                <rect
                  x={xMain}
                  y={headerH + 6}
                  width={wMain}
                  height={Math.max(40, tokens * rowPitch - 12)}
                  rx={4}
                  fill="#f8fafc"
                  stroke="#cbd5e1"
                  strokeWidth={1}
                  strokeDasharray="4 3"
                />
                <text x={xMain + wMain / 2} y={bannerY - 4} textAnchor="middle" className={styles.ghostBanner}>
                  {isKdaLinear ? 'KDA 固定状态（无逐 Token Main KV）' : '无 Long KV'}
                </text>
                <text x={xMain + wMain / 2} y={bannerY + 12} textAnchor="middle" className={styles.ghostSub}>
                  {isKdaLinear ? '每层维护 SSM 递归态 + ShortConv' : '仅使用右侧 Local SWA 窗口'}
                </text>
              </g>
            )
          })()}

          {/* DeepSeek-V4-Flash C128 layers: real ⌊num_tokens/128⌋ Main KV rows + unfinished state_cache */}
          {isC128Dense && (
            <g>
              {Array.from({ length: c128Count }, (_, slot) => {
                const t0 = slot * 128
                const t1 = t0 + 127
                const y0 = tokY(t0)
                const y1 = tokY(t1) + boxH
                const headChars = tokenChars.slice(t0, t0 + 2).join('')
                const tailChars = tokenChars.slice(t1 - 1, t1 + 1).join('')
                return (
                  <g key={`main-c128-${slot}`}>
                    <title>
                      C128 Main KV {slot}：Token {t0}–{t1}（128 个 Token 压为 1 行，无 Indexer，全部直读）
                    </title>
                    <rect
                      x={xMain}
                      y={y0}
                      width={wMain}
                      height={y1 - y0}
                      rx={4}
                      fill="#ecfdf5"
                      stroke="#0d7a63"
                      strokeWidth={1.3}
                    />
                    <rect
                      x={xMain + 4}
                      y={y0 + 4}
                      width={wMain - 8}
                      height={22}
                      rx={3}
                      fill="#0d7a63"
                    />
                    <text
                      x={xMain + wMain / 2}
                      y={y0 + 18.5}
                      textAnchor="middle"
                      className={styles.cellTextWhite}
                    >
                      Main KV {slot}「{headChars}…{tailChars}」
                    </text>
                    <text
                      x={xMain + wMain / 2}
                      y={y0 + 40}
                      textAnchor="middle"
                      className={styles.colSub}
                    >
                      Token {t0}–{t1}（128→1，全部直读）
                    </text>
                  </g>
                )
              })}
              {c128Tail > 0 && (() => {
                const tStart = c128Count * 128
                const tEnd = tokens - 1
                const y0 = tokY(tStart)
                const y1 = tokY(tEnd) + boxH
                const spanH = Math.max(boxH, y1 - y0)
                return (
                  <g>
                    <title>
                      未满 128 Token（Token {tStart}–{tEnd}，共 {c128Tail}/128），暂存在 FP32 state_cache 在线累积，凑满 128 条后产出 Main KV {c128Count}
                    </title>
                    <rect
                      x={xMain}
                      y={y0}
                      width={wMain}
                      height={spanH}
                      rx={4}
                      fill="#fffbeb"
                      stroke="#d97706"
                      strokeWidth={1.3}
                    />
                    {spanH >= 48 ? (
                      <>
                        <rect
                          x={xMain + 4}
                          y={y0 + 4}
                          width={wMain - 8}
                          height={22}
                          rx={3}
                          fill="#d97706"
                        />
                        <text
                          x={xMain + wMain / 2}
                          y={y0 + 18.5}
                          textAnchor="middle"
                          className={styles.cellTextWhite}
                        >
                          state_cache（凑整 {c128Tail}/128）
                        </text>
                        <text
                          x={xMain + wMain / 2}
                          y={y0 + 40}
                          textAnchor="middle"
                          className={styles.colSubAmber}
                        >
                          Token {tStart}–{tEnd}，满 128 出 Main KV {c128Count}
                        </text>
                      </>
                    ) : (
                      <text
                        x={xMain + wMain / 2}
                        y={y0 + spanH / 2 + 3.5}
                        textAnchor="middle"
                        className={styles.cellTextAmber}
                      >
                        state_cache {c128Tail}/128（Token {tStart}{tEnd > tStart ? `–${tEnd}` : ''}）
                      </text>
                    )}
                  </g>
                )
              })()}
            </g>
          )}

          {/* DSA & KPool: FULL-LENGTH N uncompressed Main KV rows */}
          {(arch === 'dsa_sfa' || (arch === 'kpool' && !isKdaLinear)) &&
            tokenChars.map((ch, i) => {
              const inTail = arch === 'kpool' && i >= compressedCount * r
              const poolIdx = Math.floor(i / r)
              const sel = arch === 'dsa_sfa' ? selectedSet.has(i) : !inTail && selectedSet.has(poolIdx)
              const y = tokY(i)
              const fill = inTail
                ? '#f59e0b'
                : sel
                  ? isFollower
                    ? '#86efac'
                    : '#0d7a63'
                  : '#f8fafc'
              const stroke = inTail
                ? '#b45309'
                : sel
                  ? isFollower
                    ? '#16a34a'
                    : '#065f46'
                  : '#cbd5e1'
              return (
                <g key={`main-full-${i}`}>
                  <rect x={xMain} y={y} width={wMain} height={boxH} rx={3} fill={fill} stroke={stroke} strokeWidth={sel || inTail ? 1.1 : 0.85} />
                  <text
                    x={xMain + wMain / 2}
                    y={y + boxH / 2 + 3.5}
                    textAnchor="middle"
                    className={(sel && !isFollower) || inTail ? styles.cellTextWhite : styles.cellText}
                  >
                    {inTail ? `Main KV ${i}「${ch}」Tail` : `Main KV ${i}「${ch}」`}
                  </text>
                </g>
              )
            })}

          {/* CSA (QLI): Compact 1/r compressed Main KV rows + Main Tail */}
          {arch === 'csa_qli' && !isNonSparseLayer && (
            <g>
              {Array.from({ length: compressedCount }, (_, slot) => {
                const sel = selectedSet.has(slot)
                const y = slotY(slot)
                return (
                  <g key={`main-csa-${slot}`}>
                    <title>Main KV {slot}：{compressedDetail(slot)} 压缩为 1 行</title>
                    <rect
                      x={xMain}
                      y={y}
                      width={wMain}
                      height={boxH}
                      rx={3.5}
                      fill={sel ? '#0d7a63' : '#f8fafc'}
                      stroke={sel ? '#065f46' : '#cbd5e1'}
                      strokeWidth={sel ? 1.15 : 0.85}
                    />
                    <text
                      x={xMain + wMain / 2}
                      y={y + boxH / 2 + 3.5}
                      textAnchor="middle"
                      className={sel ? styles.cellTextWhite : styles.cellText}
                    >
                      Main KV {slot}「{compressedChars(slot)}」
                    </text>
                  </g>
                )
              })}
              {tailCount > 0 &&
                Array.from({ length: tailCount }, (_, k) => {
                  const ti = compressedCount * r + k
                  const y = tokY(ti)
                  return (
                    <g key={`main-ctail-${k}`}>
                      <rect x={xMain} y={y} width={wMain} height={boxH} rx={3} fill="#f59e0b" stroke="#b45309" strokeWidth={1.05} />
                      <text x={xMain + wMain / 2} y={y + boxH / 2 + 3.5} textAnchor="middle" className={styles.cellTextWhite}>
                        Main Tail {ti}「{tokenChars[ti]}」
                      </text>
                    </g>
                  )
                })}
            </g>
          )}

          {/* CSA2: C2 (layers 2..19) or C1 (layers 20..39) shared Long KV */}
          {arch === 'csa2_qsli' && !isSwaOnly && (
            <g>
              {Array.from({ length: compressedCount }, (_, slot) => {
                const sel = selectedSet.has(slot)
                const y = slotY(slot)
                const fill = sel ? (isFollower ? '#86efac' : '#0d7a63') : '#f8fafc'
                const stroke = sel ? (isFollower ? '#16a34a' : '#065f46') : '#cbd5e1'
                return (
                  <g key={`main-csa2-${slot}`}>
                    <title>Long KV {slot}：{compressedDetail(slot)}</title>
                    <rect
                      x={xMain}
                      y={y}
                      width={wMain}
                      height={boxH}
                      rx={3.5}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={sel ? 1.15 : 0.85}
                      strokeDasharray={!activeRow.ownsK ? '3 2' : undefined}
                    />
                    <text
                      x={xMain + wMain / 2}
                      y={y + boxH / 2 + 3.5}
                      textAnchor="middle"
                      className={sel && !isFollower ? styles.cellTextWhite : styles.cellText}
                    >
                      Long KV {slot}「{compressedChars(slot)}」
                    </text>
                  </g>
                )
              })}
            </g>
          )}

          {/* Parallel Local FP8 SWA column */}
          {showSwaCol &&
            Array.from({ length: swaCount }, (_, k) => {
              const ti = tokens - swaCount + k
              const y = tokY(ti)
              return (
                <g key={`swa-cell-${k}`}>
                  <rect x={xSwa} y={y} width={wSwa} height={boxH} rx={3} fill="#0284c7" stroke="#0369a1" strokeWidth={1.05} />
                  <text x={xSwa + wSwa / 2} y={y + boxH / 2 + 3.5} textAnchor="middle" className={styles.cellTextWhite}>
                    SWA {ti}「{tokenChars[ti]}」
                  </text>
                </g>
              )
            })}
        </svg>
      </div>

      <div className={styles.inspector}>{activeRow.summaryLine}</div>
    </div>
  )
}
