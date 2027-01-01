import type { SparseArchId } from '../features/sparseAttentionModel.ts'
import { MathText } from './MathFormula.tsx'
import styles from './SparseArchSchematic.module.css'

/**
 * Rigorous IEEE-style end-to-end computation graphs for all 4 sparse attention architectures:
 *   - Unified single input : h (hidden_states)
 *   - Explicit c^Q origin  : h -> W^{DQ} -> RMSNorm -> c^Q (shared by Indexer W_Q^idx & Main W^{UQ})
 *   - Distinct symbols & stripe colors for Indexer weights vs Main Attention / Main KV weights
 *   - Explicit activations : LN, RMSNorm, RoPE, Hadamard H, Softmax, ReLU, <q,k>, ⊕, ⊗, ∑, TopK, concat
 *   - Unified single output: O (Main Attention output)
 */
export function SparseArchSchematic({ archId }: { archId: SparseArchId }) {
  return (
    <div className={styles.wrap} aria-label={`${archId} 完整计算图（hidden_states 到 O）`}>
      <div className={styles.head}>
        <strong>
          <MathText text="计算图（$h \to O$）" />
        </strong>
        <div className={styles.key}>
          <span><i className={styles.keyWeight} />索引权重</span>
          <span><i className={styles.keyMainWeight} />主权重</span>
          <span><i className={styles.keyAct} />激活/算子</span>
          <span><i className={styles.keyCache} />KVCache</span>
        </div>
      </div>

      {archId === 'dsa_sfa' && <DsaSfaSvg />}
      {archId === 'kpool' && <KPoolSvg />}
      {archId === 'csa_qli' && <CsaQliSvg />}
      {archId === 'csa2_qsli' && <Csa2QsliSvg />}
    </div>
  )
}

function Defs({ id }: { id: string }) {
  return (
    <defs>
      <marker
        id={`arrow-${id}`}
        viewBox="0 0 8 8"
        refX="7"
        refY="4"
        markerWidth="5.2"
        markerHeight="5.2"
        orient="auto-start-reverse"
      >
        <path d="M 0 1 L 7 4 L 0 7 z" fill="#475569" />
      </marker>
      <marker
        id={`arrow-teal-${id}`}
        viewBox="0 0 8 8"
        refX="7"
        refY="4"
        markerWidth="5.2"
        markerHeight="5.2"
        orient="auto-start-reverse"
      >
        <path d="M 0 1 L 7 4 L 0 7 z" fill="#0f5c57" />
      </marker>
      <marker
        id={`arrow-main-${id}`}
        viewBox="0 0 8 8"
        refX="7"
        refY="4"
        markerWidth="5.2"
        markerHeight="5.2"
        orient="auto-start-reverse"
      >
        <path d="M 0 1 L 7 4 L 0 7 z" fill="#9a3412" />
      </marker>
    </defs>
  )
}

function MathLabel({
  x,
  y,
  w,
  h,
  text,
  className,
}: {
  x: number
  y: number
  w: number
  h: number
  text: string
  className: string
}) {
  return (
    <foreignObject x={x} y={y} width={w} height={h}>
      <div className={className}>
        <MathText text={text} />
      </div>
    </foreignObject>
  )
}

/** Indexer learnable weight box (deep-navy left stripe). */
function WeightBox({
  x,
  y,
  w,
  h,
  title,
  sub,
}: {
  x: number
  y: number
  w: number
  h: number
  title: string
  sub?: string
}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={2.5} fill="#ffffff" stroke="#334155" strokeWidth={1.1} />
      <rect x={x} y={y} width={3} height={h} rx={1} fill="#1e3a5f" />
      <foreignObject x={x + 4} y={y + 1} width={w - 5} height={h - 2}>
        <div className={styles.boxInner}>
          <span className={styles.boxWeightTitle}>
            <MathText text={title} />
          </span>
          {sub && (
            <span className={styles.boxSub}>
              <MathText text={sub} />
            </span>
          )}
        </div>
      </foreignObject>
    </g>
  )
}

/** Main Attention / Main KV learnable weight box (distinct rust-amber left stripe & warm tint). */
function MainWeightBox({
  x,
  y,
  w,
  h,
  title,
  sub,
}: {
  x: number
  y: number
  w: number
  h: number
  title: string
  sub?: string
}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={2.5} fill="#fffaf5" stroke="#9a3412" strokeWidth={1.1} />
      <rect x={x} y={y} width={3} height={h} rx={1} fill="#9a3412" />
      <foreignObject x={x + 4} y={y + 1} width={w - 5} height={h - 2}>
        <div className={styles.boxInner}>
          <span className={styles.boxMainWeightTitle}>
            <MathText text={title} />
          </span>
          {sub && (
            <span className={styles.boxSub}>
              <MathText text={sub} />
            </span>
          )}
        </div>
      </foreignObject>
    </g>
  )
}

function CacheBox({
  x,
  y,
  w,
  h,
  title,
  sub,
}: {
  x: number
  y: number
  w: number
  h: number
  title: string
  sub?: string
}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={2.5} fill="#f2f7f7" stroke="#0f5c57" strokeWidth={1.15} />
      <line x1={x} y1={y + 4} x2={x + w} y2={y + 4} stroke="#0f5c57" strokeWidth={0.75} opacity={0.55} />
      <foreignObject x={x + 2} y={y + 4} width={w - 4} height={h - 5}>
        <div className={styles.boxInner}>
          <span className={styles.boxCacheTitle}>
            <MathText text={title} />
          </span>
          {sub && (
            <span className={styles.boxSub}>
              <MathText text={sub} />
            </span>
          )}
        </div>
      </foreignObject>
    </g>
  )
}

function ActPill({
  x,
  y,
  w,
  h,
  title,
  emphasis = false,
}: {
  x: number
  y: number
  w: number
  h: number
  title: string
  emphasis?: boolean
}) {
  return (
    <g>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={Math.min(9, h / 2)}
        fill={emphasis ? '#eef2ff' : '#f8fafc'}
        stroke={emphasis ? '#3730a3' : '#64748b'}
        strokeWidth={emphasis ? 1.15 : 0.95}
      />
      <foreignObject x={x + 1} y={y + 1} width={w - 2} height={h - 2}>
        <div className={styles.boxInner}>
          <span className={emphasis ? styles.actEmphTitle : styles.boxOpTitle}>
            <MathText text={title} />
          </span>
        </div>
      </foreignObject>
    </g>
  )
}

function MathCircle({
  cx,
  cy,
  r = 11,
  symbol,
}: {
  cx: number
  cy: number
  r?: number
  symbol: string
}) {
  return (
    <g>
      <circle cx={cx} cy={cy} r={r} fill="#ffffff" stroke="#334155" strokeWidth={1.15} />
      <foreignObject x={cx - r} y={cy - r} width={r * 2} height={r * 2}>
        <div className={styles.circleInner}>
          <MathText text={symbol} />
        </div>
      </foreignObject>
    </g>
  )
}

/**
 * Shared explicit Indexer scoring chain (aligned inside x = 98..380):
 *   (q_j^idx, k) -> <q,k> -> ReLU -> ⊗(w_j) -> ∑_j -> TopK
 */
function ScoringChain({
  y,
  m,
  topkLabel = '$\\text{TopK}$',
}: {
  y: number
  m: string
  topkLabel?: string
}) {
  return (
    <g>
      <MathCircle cx={110} cy={y} r={13} symbol="$\langle q,k\rangle$" />
      <line x1={123} y1={y} x2={144} y2={y} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={146} y={y - 10} w={46} h={20} title="$\text{ReLU}$" emphasis />
      <line x1={192} y1={y} x2={215} y2={y} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathCircle cx={227} cy={y} r={10.5} symbol="$\otimes$" />
      <line x1={237.5} y1={y} x2={259} y2={y} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathCircle cx={272} cy={y} r={11.5} symbol="$\sum_j$" />
      <line x1={283.5} y1={y} x2={307} y2={y} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={309} y={y - 10} w={68} h={20} title={topkLabel} emphasis />
    </g>
  )
}

/**
 * Shared bottom Main Attention block:
 *   Left  : Main Query W^{UQ} (fed from c^Q rail) -> q
 *   Center: Main KV Cache (written by Main KV Weight on right, sparse-read by topk_indices)
 *   Right : Main KV Weight W^{DKV} / W_{KV}^{main} (fed from h right rail)
 *   Bottom: Softmax(q K^T / √d) V -> O
 */
function MainAttentionFooter({
  y,
  mt,
  mm,
  qMainTitle = '$W^{UQ}$',
  qMainSub,
  kvTitle,
  kvSub,
  kvWeightTitle,
  kvWeightSub,
  attnTitle = '$\\text{Softmax}(q K^\\top / \\sqrt{d})\\, V$',
}: {
  y: number
  mt: string
  mm: string
  qMainTitle?: string
  qMainSub: string
  kvTitle: string
  kvSub: string
  kvWeightTitle: string
  kvWeightSub: string
  attnTitle?: string
}) {
  return (
    <g>
      <MainWeightBox x={10} y={y} w={74} h={38} title={qMainTitle} sub={qMainSub} />
      <CacheBox x={92} y={y} w={190} h={38} title={kvTitle} sub={kvSub} />
      <MainWeightBox x={294} y={y} w={94} h={38} title={kvWeightTitle} sub={kvWeightSub} />

      {/* Main KV Weight -> writes Main KV Cache */}
      <line x1={294} y1={y + 19} x2={284} y2={y + 19} stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />

      {/* q -> Softmax */}
      <path d={`M 47 ${y + 38} L 47 ${y + 60} L 90 ${y + 60}`} fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={10} y={y + 42} w={34} h={13} text="$q$" className={styles.wireLabelMainRight} />

      {/* Sparse KV -> Softmax */}
      <line x1={187} y1={y + 38} x2={187} y2={y + 47} stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <MathLabel x={192} y={y + 37} w={88} h={12} text="稀疏 $K, V$" className={styles.wireLabelTeal} />

      <ActPill x={92} y={y + 49} w={218} h={22} title={attnTitle} emphasis />
      <line x1={310} y1={y + 60} x2={344} y2={y + 60} stroke="#9a3412" strokeWidth={1.15} markerEnd={mm} />
      <MathLabel x={312} y={y + 46} w={30} h={13} text="$W^O$" className={styles.wireLabelMain} />
      <ActPill x={346} y={y + 49} w={42} h={22} title="$O$" emphasis />
    </g>
  )
}

/** 1. DSA / SFA (DeepSeek-V3.2 / GLM-5.3): h -> (W^{DQ}->c^Q, Indexer, W^{DKV}->Main KV) -> Softmax -> O */
function DsaSfaSvg() {
  const m = 'url(#arrow-dsa)'
  const mt = 'url(#arrow-teal-dsa)'
  const mm = 'url(#arrow-main-dsa)'
  return (
    <svg viewBox="0 0 404 446" className={styles.svg} role="img" aria-label="DSA / SFA 完整计算图">
      <Defs id="dsa" />

      {/* Background dashed frame rendered FIRST so incoming wires are never occluded */}
      <rect x={30} y={78} width={352} height={244} rx={4} fill="#fafbfc" stroke="#64748b" strokeWidth={0.95} strokeDasharray="3.5 2.5" />

      {/* Single Top Input: h (hidden_states) */}
      <ActPill x={126} y={4} w={152} h={19} title="$h$（hidden_states）" />
      <path d="M 202 23 L 202 29 L 68 29 L 68 35" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <path d="M 202 29 L 202 93" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <path d="M 202 29 L 328 29 L 328 93" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      {/* Right h rail -> Main KV weight W^{DKV} */}
      <path d="M 328 29 L 390 29 L 390 344 L 341 344 L 341 356" fill="none" stroke="#9a3412" strokeWidth={1.05} strokeDasharray="3 2" markerEnd={mm} />
      <MathLabel x={392} y={190} w={12} h={14} text="$h$" className={styles.wireLabelMain} />

      {/* Explicit c^Q Origin (Main Weight W^{DQ} -> RMSNorm -> c^Q) */}
      <MainWeightBox x={10} y={37} w={116} h={28} title="$W^{DQ} \to \text{RMSNorm}$" sub="q_a_proj → 产出 $c^Q$" />
      <line x1={68} y1={65} x2={68} y2={71} stroke="#9a3412" strokeWidth={1.1} />
      <MathLabel x={72} y={63} w={26} h={12} text="$c^Q$" className={styles.wireLabelMain} />
      {/* c^Q splits cleanly OUTSIDE leader frame: left rail -> Main W^{UQ}, right -> Indexer W_Q^idx */}
      <path d="M 68 71 L 12 71 L 12 346 L 47 346 L 47 356" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={14} y={200} w={15} h={14} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 68 71 L 78 71 L 78 93" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />

      {/* Frame caption placed cleanly at bottom-left, zero wire crossings */}
      <MathLabel x={36} y={306} w={300} h={13} text="领队层持有（GLM-5.3 跟随层无权重与 KVCache，复用 topk）" className={styles.frameTitle} />

      {/* Indexer Weights: Q (left) | K (center) | w (right) */}
      <WeightBox x={34} y={95} w={88} h={34} title="$W_Q^{\text{idx}}$ (wq_b)" sub="$d_c' \to H_{\text{idx}} d_{\text{idx}}$" />
      <WeightBox x={150} y={95} w={104} h={34} title="$W_K^{\text{idx}}$ (wk)" sub="$d_{\text{model}} \to d_{\text{idx}}$" />
      <WeightBox x={278} y={95} w={98} h={34} title="$W_w$ (weights)" sub="$d_{\text{model}} \to H_{\text{idx}}$" />
      <MathLabel x={154} y={130} w={222} h={12} text="推理期融合为 wk_weights_proj" className={styles.noteLabel} />

      <line x1={78} y1={129} x2={78} y2={144} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <line x1={202} y1={129} x2={202} y2={144} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <line x1={328} y1={129} x2={328} y2={144} stroke="#475569" strokeWidth={1.1} markerEnd={m} />

      <ActPill x={36} y={146} w={84} h={20} title="$\text{RoPE} \to \text{FP8}$" />
      <ActPill x={148} y={146} w={108} h={20} title="$\text{LN} \to \text{RoPE} \to \text{FP8}$" />
      <ActPill x={284} y={146} w={88} h={20} title="$\times (H_{\text{idx}} d_{\text{idx}})^{-1/2}$" />

      <line x1={202} y1={166} x2={202} y2={180} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={206} y={167} w={34} h={12} text="$k^{\text{idx}}$" className={styles.wireLabel} />
      <CacheBox x={146} y={182} w={112} h={34} title="k_cache ($k^{\text{idx}}$)" sub="逐 Token，FP8+FP32" />

      <path d="M 78 166 L 78 252 L 95 252" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={34} y={200} w={42} h={14} text="$q_j^{\text{idx}}$" className={styles.wireLabelRight} />

      <path d="M 202 216 L 202 228 L 110 228 L 110 237" fill="none" stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <MathLabel x={114} y={216} w={84} h={12} text="读 $k^{\text{idx}}$" className={styles.wireLabelTeal} />

      <path d="M 328 166 L 328 224 L 227 224 L 227 240" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={331} y={190} w={40} h={14} text="$w_j$" className={styles.wireLabel} />

      <ScoringChain y={252} m={m} />
      <MathLabel
        x={34}
        y={276}
        w={294}
        h={22}
        text="$I_{t,s} = \sum_{j=1}^{H_{\text{idx}}} w_{t,j}\,\text{ReLU}\!\left(q_{t,j}^{\text{idx}} \cdot k_s^{\text{idx}\top}\right)$"
        className={styles.formulaCaption}
      />

      {/* topk_indices -> Main KV Cache */}
      <path d="M 343 262 L 343 338 L 187 338 L 187 356" fill="none" stroke="#475569" strokeWidth={1.15} markerEnd={m} />
      <MathLabel x={194} y={324} w={132} h={13} text="topk_indices" className={styles.edgeLabel} />

      <MainAttentionFooter
        y={358}
        mt={mt}
        mm={mm}
        qMainTitle="$W^{UQ}$"
        qMainSub="$\text{RoPE} \to q$"
        kvTitle="Main KV Cache ($C^{KV},\, k^R$)"
        kvSub="逐 Token 不压缩，按 topk 稀疏读"
        kvWeightTitle="$W^{DKV}$"
        kvWeightSub="$\text{RMSNorm+RoPE}$"
      />
    </svg>
  )
}

/** 2. KPool + Tail Ring (GLM-5.3-Flash, NoPE): h -> (W^{DQ}->c^Q, KPool, W^{DKV}->Main KV) -> Softmax -> O */
function KPoolSvg() {
  const m = 'url(#arrow-kpool)'
  const mt = 'url(#arrow-teal-kpool)'
  const mm = 'url(#arrow-main-kpool)'
  return (
    <svg viewBox="0 0 404 514" className={styles.svg} role="img" aria-label="KPool + Tail Ring 完整计算图">
      <Defs id="kpool" />

      {/* Background dashed pooling frame rendered FIRST so wires always stay on top */}
      <rect x={108} y={208} width={182} height={82} rx={4} fill="#fafbfc" stroke="#64748b" strokeWidth={0.9} strokeDasharray="3 2" />

      {/* Single Top Input: h (hidden_states) */}
      <ActPill x={126} y={4} w={152} h={19} title="$h$（hidden_states）" />
      <path d="M 202 23 L 202 29 L 66 29 L 66 35" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <path d="M 202 29 L 154 29 L 154 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <path d="M 202 29 L 242 29 L 242 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <path d="M 202 29 L 338 29 L 338 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      {/* Right h rail -> Main KV weight W^{DKV} (NoPE) */}
      <path d="M 338 29 L 390 29 L 390 412 L 341 412 L 341 424" fill="none" stroke="#9a3412" strokeWidth={1.05} strokeDasharray="3 2" markerEnd={mm} />
      <MathLabel x={392} y={220} w={12} h={14} text="$h$" className={styles.wireLabelMain} />

      {/* Explicit c^Q Origin */}
      <MainWeightBox x={10} y={37} w={112} h={28} title="$W^{DQ} \to \text{RMSNorm}$" sub="q_a_proj → 产出 $c^Q$" />
      <line x1={66} y1={65} x2={66} y2={74} stroke="#9a3412" strokeWidth={1.1} />
      <MathLabel x={70} y={64} w={26} h={12} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 66 74 L 12 74 L 12 414 L 47 414 L 47 424" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={14} y={230} w={15} h={14} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 66 74 L 70 74 L 70 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />

      {/* 4 Indexer Weight Columns */}
      <WeightBox x={32} y={85} w={76} h={34} title="$W_Q^{\text{idx}}$" sub="NoPE 无 RoPE" />
      <WeightBox x={114} y={85} w={82} h={34} title="$W_K^{\text{idx}}$ (wk)" sub="非重叠 $1\times d$" />
      <WeightBox x={204} y={85} w={76} h={34} title="$W_g^{\text{idx}}$ (gate)" sub="非重叠 $1\times d$" />
      <WeightBox x={298} y={85} w={80} h={34} title="$W_w$" sub="weights_proj" />

      <line x1={154} y1={119} x2={154} y2={132} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={114} y={134} w={80} h={19} title="先 $\text{LN}$ (k_norm)" />
      <line x1={338} y1={119} x2={338} y2={132} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={300} y={134} w={76} h={19} title="$\times (H d)^{-1/2}$" />

      <line x1={154} y1={153} x2={154} y2={166} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={157} y={153} w={18} h={12} text="$k$" className={styles.wireLabel} />
      <line x1={242} y1={119} x2={242} y2={166} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={245} y={137} w={18} h={12} text="$g$" className={styles.wireLabel} />
      <CacheBox x={112} y={168} w={172} h={32} title="tail_cache（FP32 凑整环）" sub="暂存未凑满 $r$ 条 $(k,\, g)$，无 RoPE" />

      {/* Explicit Non-Overlapping Softmax Pooling Box (caption cleanly at bottom-right, zero wire crossings) */}
      <MathLabel x={136} y={276} w={152} h={12} text="凑满 $r$ 条非重叠 Softmax 池化" className={styles.frameTitle} />

      <line x1={242} y1={200} x2={242} y2={215} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={242} cy={225} r={9} symbol="$\oplus$" />
      <line x1={278} y1={225} x2={253} y2={225} stroke="#475569" strokeWidth={1} markerEnd={m} />
      <MathLabel x={257} y={211} w={30} h={12} text="$p_{\text{ape}}$" className={styles.wireLabel} />

      <line x1={242} y1={234} x2={242} y2={247} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={208} y={249} w={68} h={19} title="$\text{Softmax}_r$" emphasis />

      <path d="M 154 200 L 154 225 L 166 225 L 166 247" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={130} y={215} w={22} h={12} text="$k_i$" className={styles.wireLabelRight} />
      <line x1={208} y1={258.5} x2={178} y2={258.5} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={182} y={244} w={22} h={12} text="$\alpha_i$" className={styles.wireLabel} />
      <MathCircle cx={166} cy={258.5} r={9.5} symbol="$\otimes$" />
      <line x1={156.5} y1={258.5} x2={140} y2={258.5} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={128} cy={258.5} r={10.5} symbol="$\sum_r$" />

      <line x1={128} y1={269} x2={128} y2={303} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={133} y={291} w={66} h={12} text="$\tilde{k}^{\text{idx}}$ (FP8)" className={styles.wireLabel} />
      <CacheBox x={112} y={305} w={172} h={32} title="k_cache（池化 $\tilde{k}^{\text{idx}}$）" sub="num_states 行，FP8+FP32" />

      <path d="M 70 119 L 70 374 L 95 374" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={29} y={232} w={38} h={24} text="$q_j^{\text{idx}}$ NoPE" className={styles.wireLabelRight} />

      <path d="M 198 337 L 198 350 L 110 350 L 110 359" fill="none" stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <path d="M 112 184 L 92 184 L 92 350 L 110 350" fill="none" stroke="#b45309" strokeWidth={1} strokeDasharray="3 2" />
      <MathLabel x={114} y={338} w={84} h={12} text="$\tilde{k}^{\text{idx}}$ + tail" className={styles.wireLabelTeal} />

      <path d="M 338 153 L 338 350 L 227 350 L 227 362" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={341} y={240} w={38} h={14} text="$w_j$" className={styles.wireLabel} />

      <ScoringChain y={374} m={m} topkLabel="$\text{TopK}$ Pool" />

      <path d="M 343 384 L 343 406 L 187 406 L 187 424" fill="none" stroke="#475569" strokeWidth={1.15} markerEnd={m} />
      <MathLabel x={156} y={392} w={184} h={13} text="1 Pool 展开为 r 行逐 Token Main KV" className={styles.edgeLabel} />

      <MainAttentionFooter
        y={426}
        mt={mt}
        mm={mm}
        qMainTitle="$W^{UQ}$"
        qMainSub="NoPE $\to q$"
        kvTitle="Main KV Cache（NoPE $C^{KV}$）"
        kvSub="不压缩，无 Main Tail，按展开读"
        kvWeightTitle="$W^{DKV}$"
        kvWeightSub="NoPE + RMSNorm"
      />
    </svg>
  )
}

/** 3. CSA (QLI) (DeepSeek-V4-Flash): h -> (W^{DQ}->c^Q, Indexer Compressor, Main Compressor) -> Softmax -> O */
function CsaQliSvg() {
  const m = 'url(#arrow-csa)'
  const mt = 'url(#arrow-teal-csa)'
  const mm = 'url(#arrow-main-csa)'
  return (
    <svg viewBox="0 0 404 522" className={styles.svg} role="img" aria-label="CSA QLI 完整计算图">
      <Defs id="csa" />

      {/* Background dashed compressor frame rendered FIRST so all incoming wires render cleanly on top */}
      <rect x={110} y={76} width={182} height={198} rx={4} fill="#fafbfc" stroke="#64748b" strokeWidth={0.95} strokeDasharray="3.5 2.5" />

      {/* Single Top Input: h (hidden_states) */}
      <ActPill x={126} y={4} w={152} h={19} title="$h$（hidden_states）" />
      <path d="M 202 23 L 202 29 L 66 29 L 66 35" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      {/* Direct vertical stems from h into W_{KV}^{idx}, W_g^{idx}, and W_w */}
      <path d="M 202 29 L 154 29 L 154 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <path d="M 202 29 L 244 29 L 244 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <path d="M 202 29 L 338 29 L 338 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      {/* Right h rail -> Main Compressor (distinct superscript: W_{KV}^{main}, W_g^{main}) */}
      <path d="M 338 29 L 390 29 L 390 420 L 341 420 L 341 432" fill="none" stroke="#9a3412" strokeWidth={1.05} strokeDasharray="3 2" markerEnd={mm} />
      <MathLabel x={392} y={220} w={12} h={14} text="$h$" className={styles.wireLabelMain} />

      {/* Explicit c^Q Origin */}
      <MainWeightBox x={10} y={37} w={112} h={28} title="$W^{DQ} \to \text{RMSNorm}$" sub="q_a_proj → 产出 $c^Q$" />
      <line x1={66} y1={65} x2={66} y2={74} stroke="#9a3412" strokeWidth={1.1} />
      <MathLabel x={70} y={64} w={26} h={12} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 66 74 L 12 74 L 12 422 L 47 422 L 47 432" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={14} y={240} w={15} h={14} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 66 74 L 69 74 L 69 83" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />

      {/* Left Indexer Q Branch */}
      <WeightBox x={32} y={85} w={74} h={34} title="$W_Q^{\text{idx}}$" sub="wq_b" />
      <line x1={69} y1={119} x2={69} y2={133} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={37} y={135} w={64} h={19} title="$\text{RoPE}$" />
      <line x1={69} y1={154} x2={69} y2={167} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={33} y={169} w={72} h={20} title="$\mathbf{H}$ (Hadamard)" emphasis />

      {/* Center: indexer.compressor (caption cleanly at bottom-left, zero wire crossings) */}
      <WeightBox x={116} y={85} w={76} h={30} title="$W_{KV}^{\text{idx}}$" sub="重叠 $2d$" />
      <WeightBox x={206} y={85} w={76} h={30} title="$W_g^{\text{idx}}$" sub="重叠 $2d$" />

      <line x1={244} y1={115} x2={244} y2={125} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={244} cy={135} r={9} symbol="$\oplus$" />
      <line x1={280} y1={135} x2={255} y2={135} stroke="#475569" strokeWidth={1} markerEnd={m} />
      <MathLabel x={258} y={121} w={30} h={12} text="$p_{\text{ape}}$" className={styles.wireLabel} />

      <line x1={244} y1={144} x2={244} y2={155} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={210} y={157} w={68} h={19} title="$\text{Softmax}$" emphasis />

      <path d="M 154 115 L 154 141 L 166 141 L 166 155" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={132} y={123} w={20} h={12} text="$v$" className={styles.wireLabelRight} />
      <line x1={210} y1={166.5} x2={178} y2={166.5} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={184} y={152} w={22} h={12} text="$\alpha_i$" className={styles.wireLabel} />
      <MathCircle cx={166} cy={166.5} r={9.5} symbol="$\otimes$" />
      <line x1={156.5} y1={166.5} x2={140} y2={166.5} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={128} cy={166.5} r={10} symbol="$\sum$" />

      <line x1={128} y1={176.5} x2={128} y2={189} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <CacheBox x={116} y={191} w={170} h={30} title="state_cache（FP32 在线态）" sub="累积 kv_state + score" />

      <line x1={200} y1={221} x2={200} y2={233} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={116} y={235} w={170} h={21} title="后置 $\text{RMSNorm} \to \text{State RoPE} \to \mathbf{H}$" emphasis />
      <MathLabel x={114} y={259} w={154} h={12} text="indexer.compressor（重叠 coff=2）" className={styles.frameTitle} />

      {/* Right w Branch */}
      <WeightBox x={298} y={85} w={80} h={34} title="$W_w$" sub="weights_proj" />
      <line x1={338} y1={119} x2={338} y2={133} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <ActPill x={300} y={135} w={76} h={19} title="$\times (H d)^{-1/2}$" />

      <line x1={274} y1={256} x2={274} y2={290} stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={200} y={276} w={70} h={12} text="$\tilde{k}^{\text{idx}}$ (量化)" className={styles.wireLabelRight} />
      <CacheBox x={116} y={292} w={170} h={32} title="k_cache（QLI $\tilde{k}^{\text{idx}}$）" sub="num_states 行，与 Main KV 1:1" />

      <path d="M 69 189 L 69 366 L 95 366" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={32} y={268} w={34} h={14} text="$q_j^{\text{idx}}$" className={styles.wireLabelRight} />

      <path d="M 200 324 L 200 340 L 110 340 L 110 351" fill="none" stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <MathLabel x={114} y={328} w={82} h={12} text="读 $\tilde{k}^{\text{idx}}$ (1/r)" className={styles.wireLabelTeal} />

      <path d="M 338 154 L 338 340 L 227 340 L 227 354" fill="none" stroke="#475569" strokeWidth={1.1} markerEnd={m} />
      <MathLabel x={341} y={236} w={38} h={14} text="$w_j$" className={styles.wireLabel} />

      <ScoringChain y={366} m={m} topkLabel="$\text{QLI TopK}$" />

      <path d="M 343 376 L 343 412 L 187 412 L 187 432" fill="none" stroke="#475569" strokeWidth={1.15} markerEnd={m} />
      <MathLabel x={156} y={397} w={184} h={13} text="1:1 State 映射（不展开，同步压缩）" className={styles.edgeLabel} />

      <MainAttentionFooter
        y={434}
        mt={mt}
        mm={mm}
        qMainTitle="$W^{UQ}$"
        qMainSub="$\text{RoPE} \to q$"
        kvTitle="Main KV Cache ($\widetilde{KV}$ + Tail)"
        kvSub="num_states 行压缩 + Main Tail"
        kvWeightTitle="$W_{KV}^{\text{main}},\, W_g^{\text{main}}$"
        kvWeightSub="主 Compressor"
      />
    </svg>
  )
}

/** 4. CSA2 (QLI -> QSLI) (DeepSeek-V4.1-Flash): h -> (W^{DQ}->c^Q, Shared W_{KV}^{long}, W_{KV}^{swa}) -> concat -> O */
function Csa2QsliSvg() {
  const m = 'url(#arrow-csa2)'
  const mt = 'url(#arrow-teal-csa2)'
  const mm = 'url(#arrow-main-csa2)'
  return (
    <svg viewBox="0 0 404 674" className={styles.svg} role="img" aria-label="CSA2 QLI 到 QSLI 完整计算图">
      <Defs id="csa2" />

      {/* Both background dashed frames rendered FIRST so incoming h & c^Q wires are never occluded */}
      <rect x={26} y={79} width={356} height={238} rx={4} fill="#fafbfc" stroke="#475569" strokeWidth={1} strokeDasharray="3.5 2.5" />
      <rect x={26} y={352} width={356} height={116} rx={4} fill="#fafbfc" stroke="#475569" strokeWidth={1} strokeDasharray="3.5 2.5" />

      {/* Single Top Input: h (hidden_states) */}
      <ActPill x={126} y={4} w={152} h={19} title="$h$（hidden_states）" />
      <path d="M 202 23 L 202 29 L 68 29 L 68 35" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      {/* h -> shared Long-KV Compressor (passes cleanly right of W^{DQ} at x=134 and left of Frame 1 title at x=142) */}
      <path d="M 202 29 L 134 29 L 134 95 L 95 95 L 95 100" fill="none" stroke="#9a3412" strokeWidth={1.05} markerEnd={mm} />
      {/* Right h rail -> taps Frame 1 W_w, Frame 2 W_w, and bottom Local SWA W_{KV}^{swa} */}
      <path d="M 202 29 L 390 29 L 390 506 L 382 506" fill="none" stroke="#9a3412" strokeWidth={1.05} strokeDasharray="3 2" markerEnd={mm} />
      <path d="M 390 245 L 286 245" fill="none" stroke="#475569" strokeWidth={1} strokeDasharray="2.5 2" markerEnd={m} />
      <path d="M 390 336 L 165 336 L 165 362" fill="none" stroke="#475569" strokeWidth={1} strokeDasharray="2.5 2" markerEnd={m} />
      <MathLabel x={392} y={190} w={12} h={14} text="$h$" className={styles.wireLabelMain} />

      {/* Explicit c^Q Origin */}
      <MainWeightBox x={10} y={37} w={116} h={28} title="$W^{DQ} \to \text{RMSNorm}$" sub="q_a_proj → 产出 $c^Q$" />
      <line x1={68} y1={65} x2={68} y2={72} stroke="#9a3412" strokeWidth={1.1} />
      <MathLabel x={72} y={63} w={26} h={12} text="$c^Q$" className={styles.wireLabelMain} />
      {/* Far-left c^Q rail -> taps Frame 1 W_Q^idx, Frame 2 W_Q^idx, and bottom Main W^{UQ} */}
      <path d="M 68 72 L 12 72 L 12 536 L 47 536 L 47 546" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={14} y={296} w={14} h={14} text="$c^Q$" className={styles.wireLabelMain} />
      <path d="M 12 245 L 34 245" fill="none" stroke="#475569" strokeWidth={1} markerEnd={m} />
      <path d="M 12 380 L 34 380" fill="none" stroke="#475569" strokeWidth={1} markerEnd={m} />

      {/* Frame 1 caption: kv_source / candidate_source (owns_k = True) */}
      <MathLabel x={142} y={81} w={236} h={13} text="kv_source / 粗筛源层（owns_k=True）" className={styles.frameTitle} />

      {/* Distinct Main Long-KV Compressor weight: W_{KV}^{long}, W_g^{long} */}
      <MainWeightBox x={34} y={102} w={122} h={32} title="$W_{KV}^{\text{long}},\, W_g^{\text{long}}$" sub="层 2,8,14 C2 / 层 20 C1" />
      <line x1={95} y1={134} x2={95} y2={144} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={34} y={146} w={122} h={21} title="$\text{Softmax}(\text{ring}) \otimes v \to \text{RMSNorm}$" emphasis />

      <line x1={95} y1={167} x2={95} y2={184} stroke="#9a3412" strokeWidth={1.05} markerEnd={mm} />
      <MathLabel x={32} y={169} w={60} h={13} text="$\tilde{z}\xrightarrow{\text{RoPE}}$" className={styles.wireLabelMainRight} />
      <CacheBox x={34} y={186} w={122} h={32} title="写共享 long_kv_cache" sub="共享 FP4 $\widetilde{KV}$" />

      <path d="M 156 156.5 L 169 156.5 L 169 118 L 178 118" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={154} y={139} w={20} h={13} text="$\tilde{z}$" className={styles.wireLabel} />

      <WeightBox x={180} y={102} w={196} h={32} title="$W_K^{\text{idx}}$ (wk，输入 $\tilde{z}$ 非 $h$)" sub="$\to \text{RMSNorm} \to \text{RoPE} \to \text{MXFP4}$" />
      <line x1={224} y1={134} x2={224} y2={150} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <line x1={324} y1={134} x2={324} y2={150} stroke="#475569" strokeWidth={1.05} markerEnd={m} />

      <CacheBox x={178} y={152} w={94} h={32} title="k_cache（共享）" sub="MXFP4，68 B/行" />
      <CacheBox x={278} y={152} w={98} h={32} title="k_cache_folded" sub="8 行打包 544 B" />

      {/* Stage-1 Source Q & w Weights */}
      <WeightBox x={36} y={230} w={98} h={30} title="源层 $W_Q^{\text{idx}}\text{+RoPE}$" sub="$c^Q \to q_j^{\text{idx}}$" />
      <WeightBox x={198} y={230} w={86} h={30} title="源层 $W_w \cdot s$" sub="$h \to w_j$" />

      <path d="M 85 260 L 85 292 L 97 292" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={42} y={270} w={40} h={13} text="$q_j^{\text{idx}}$" className={styles.wireLabelRight} />

      <path d="M 188 184 L 188 272 L 110 272 L 110 278" fill="none" stroke="#0f5c57" strokeWidth={1.05} markerEnd={mt} />
      <MathLabel x={132} y={261} w={50} h={12} text="读 $k$" className={styles.wireLabelTeal} />

      <path d="M 241 260 L 241 272 L 211 272 L 211 280" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={244} y={261} w={26} h={12} text="$w_j$" className={styles.wireLabel} />

      {/* Stage-1 Explicit Activation Chain */}
      <MathCircle cx={110} cy={292} r={11.5} symbol="$\langle q,k\rangle$" />
      <line x1={121.5} y1={292} x2={139} y2={292} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={141} y={283} w={42} h={18} title="$\text{ReLU}$" emphasis />
      <line x1={183} y1={292} x2={199} y2={292} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={209} cy={292} r={9.5} symbol="$\otimes$" />
      <line x1={218.5} y1={292} x2={235} y2={292} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathCircle cx={246} cy={292} r={10} symbol="$\sum_j$" />
      <line x1={256} y1={292} x2={271} y2={292} stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <ActPill x={273} y={282} w={102} h={20} title="QLI 块粗筛 $\text{TopK}_{\text{blk}}$" emphasis />

      {/* Frame 2 caption: QSLI Refine Layers (owns_k = False, cleanly at bottom-left, zero wire crossings) */}
      <MathLabel x={34} y={453} w={296} h={13} text="QSLI 精排层（owns_k=False，无 $W_K^{\text{idx}}$ 与 k_cache，每 4 层独立）" className={styles.frameTitle} />

      <line x1={308} y1={302} x2={308} y2={362} stroke="#475569" strokeWidth={1.15} markerEnd={m} />
      <MathLabel x={214} y={321} w={92} h={13} text="candidates 块号" className={styles.edgeLabelRight} />
      <path d="M 360 184 L 360 362" fill="none" stroke="#0f5c57" strokeWidth={1.1} strokeDasharray="3 2" markerEnd={mt} />
      <MathLabel x={320} y={321} w={38} h={13} text="跳读" className={styles.wireLabelTeal} />

      <WeightBox x={36} y={364} w={90} h={32} title="独立 $W_Q^{\text{idx}}\text{+RoPE}$" sub="$c^Q \to q_j^{\text{idx}}$" />
      <WeightBox x={132} y={364} w={66} h={32} title="独立 $W_w\cdot s$" sub="$h \to w_j$" />
      <ActPill x={204} y={364} w={170} h={32} title="按 candidates 跳读 folded" />

      <path d="M 81 396 L 81 434 L 95 434" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={38} y={410} w={40} h={13} text="$q_j^{\text{idx}}$" className={styles.wireLabelRight} />
      <path d="M 289 396 L 289 406 L 110 406 L 110 419" fill="none" stroke="#0f5c57" strokeWidth={1.05} markerEnd={mt} />
      <MathLabel x={114} y={395} w={54} h={12} text="候选 $k$" className={styles.wireLabelTeal} />
      <path d="M 165 396 L 165 414 L 227 414 L 227 422" fill="none" stroke="#475569" strokeWidth={1.05} markerEnd={m} />
      <MathLabel x={169} y={403} w={26} h={12} text="$w_j$" className={styles.wireLabel} />

      <ScoringChain y={434} m={m} topkLabel="$\text{QSLI TopK}$" />

      {/* Bottom: Main W^{UQ}, Shared long_kv_cache, Per-layer W_{KV}^{swa} -> swa_cache -> concat -> Joint Softmax -> W^O -> O */}
      <path d="M 343 444 L 343 482 L 172 482 L 172 546" fill="none" stroke="#475569" strokeWidth={1.15} markerEnd={m} />
      <MathLabel x={178} y={468} w={162} h={13} text="topk_indices（跟随层复用）" className={styles.edgeLabel} />

      {/* Distinct Per-layer Local SWA Main KV weight: W_{KV}^{swa} */}
      <MainWeightBox x={264} y={491} w={116} h={30} title="$W_{KV}^{\text{swa}}$ (本层独有)" sub="$h \to \text{RoPE+FP8}$" />
      <line x1={322} y1={521} x2={322} y2={546} stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />

      <MainWeightBox x={10} y={548} w={74} h={36} title="$W^{UQ}$" sub="$\text{RoPE} \to q$" />
      <CacheBox x={94} y={548} w={156} h={36} title="读共享 long_kv_cache" sub="FP4，按 topk 稀疏读" />
      <CacheBox x={260} y={548} w={124} h={36} title="本地 swa_cache" sub="每层独立 FP8 必读" />

      {/* Explicit KV concat -> Joint Softmax (+ attn_sink) -> W^O -> O */}
      <path d="M 172 584 L 172 606 L 188 606" fill="none" stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <MathLabel x={94} y={587} w={74} h={13} text="FP4 $KV_{\text{long}}$" className={styles.wireLabelRight} />
      <path d="M 322 584 L 322 606 L 310 606" fill="none" stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />
      <MathLabel x={326} y={587} w={62} h={13} text="FP8 $KV_{\text{swa}}$" className={styles.wireLabelTeal} />

      <ActPill x={190} y={596} w={118} h={20} title="$\text{concat}([KV_{\text{long}},\, KV_{\text{swa}}])$" emphasis />

      {/* q + concat KV -> Joint Softmax -> W^O -> O */}
      <path d="M 47 584 L 47 648 L 72 648" fill="none" stroke="#9a3412" strokeWidth={1.1} markerEnd={mm} />
      <MathLabel x={12} y={614} w={32} h={13} text="$q$" className={styles.wireLabelMainRight} />
      <line x1={249} y1={616} x2={249} y2={634} stroke="#0f5c57" strokeWidth={1.1} markerEnd={mt} />

      <ActPill x={74} y={636} w={246} h={24} title="联合 $\text{Softmax}(q\cdot [K_{\text{long}}, K_{\text{swa}}]^\top / \sqrt{d},\, \text{sink})\, V$" emphasis />
      <line x1={320} y1={648} x2={348} y2={648} stroke="#9a3412" strokeWidth={1.15} markerEnd={mm} />
      <MathLabel x={322} y={634} w={26} h={13} text="$W^O$" className={styles.wireLabelMain} />
      <ActPill x={350} y={636} w={40} h={24} title="$O$" emphasis />
    </svg>
  )
}
