import { limits, type Config } from '../core/layout.ts'

export type AttentionArchId = 'mha' | 'gqa' | 'mqa' | 'mla' | 'csa' | 'csa2' | 'kda'

export type InferencePhase = 'decode' | 'prefill'

export type KvDtype = 'bf16' | 'fp8'

export const MAX_GRID_DISPLAY_TOKENS = 20

export interface AttentionArchParams {
  qHeads: number
  gqaKvHeads: number
  headDim: number
  mlaLatentDim: number
  mlaRopeDim: number
  csaCompressRatio: number
  csaHeadDim: number
  csaIndexerDim: number
  csaTopK: number
  contextLen: number
  dtype: KvDtype
}

export interface AttentionPreset {
  id: string
  label: string
  hint: string
  params: AttentionArchParams
}

export interface AttentionArchMeta {
  id: AttentionArchId
  shortName: string
  fullName: string
  zhName: string
  tagline: string
  compressionAxis: string
  headMappingSummary: string
  needsAbsorption: string
  kvWriteStatefulness: string
  outputProjection: string
  representatives: string
  kvPerTokenFormulaCode: string
  attentionFormulaPrefillTex: string
  attentionFormulaDecodeTex: string
  accentToken: 'q' | 'host' | 'cache' | 'kv' | 'indexer' | 'o' | 'x'
  highlights: {
    essence: string
    phaseBehavior: string
    systemImpact: string
  }
}

export interface RealScaleFormulaSet {
  kvPerTokenSymbolic: string
  kvPerTokenNumeric: string
  totalKvSymbolic: string
  totalKvNumeric: string
  decodeReadSymbolic: string
  decodeReadNumeric: string
  constantsTooltip: string | null
  decodeTooltip: string | null
}

export interface AttentionArchMetrics {
  id: AttentionArchId
  storedSlots: number
  compressedSlots: number
  tailSlots: number
  decodeReadSlots: number
  elementsPerSlot: number
  bytesPerTokenPerLayer: number
  totalKvBytesPerLayer: number
  decodeReadBytesPerLayer: number
  decodeMainReadBytes: number
  decodeIndexerReadBytes: number
  kvCompressionVsMha: number
  decodeReadReductionVsMha: number
}

export interface HeadGroupVisual {
  kvIndex: number
  qIndices: number[]
}

export interface CsaCompressedSlot {
  slotIndex: number
  tokenIndices: number[]
  tokenChars: string[]
  label: string
  shortLabel: string
}

export interface CsaTailSlot {
  tokenIndex: number
  tokenChar: string
  label: string
}

export interface HeadMappingTrace {
  arch: AttentionArchId
  activeQHead: number
  kvHeadCount: number
  targetKvHead: number
  siblingQHeads: number[]
  ratioLabel: string
  kvMerged: boolean
  kvMergedLabel: string
  tokenCompressed: boolean
  tokenCompressedLabel: string
  summaryText: string
}

export interface TeachingArchGridSpec {
  arch: AttentionArchId
  trace: HeadMappingTrace
  totalTokens: number
  displayedTokens: number
  truncated: boolean
  qRows: number
  qHeads: number
  qHeadDim: number
  kvStorageKind: 'split' | 'merged_mla' | 'merged_csa' | 'merged_csa2' | 'recurrent_kda'
  kvRows: number
  kvHeads: number
  kHeadDim: number
  vHeadDim: number
  /** KDA short-conv window history rows (w - 1, e.g. 3 for kernel size 4). */
  kdaConvWindow: number
  /** CSA2 near-end FP8 SWA sliding window rows displayed in teaching grid. */
  csa2SwaWindow: number
  mergedCols: {
    primaryCols: number
    primaryLabel: string
    auxCols: number
    auxLabel: string
  } | null
  csaSlots: CsaCompressedSlot[]
  csaTailSlots: CsaTailSlot[]
  fullStoredRows: number
  fullCompressedRows: number
  fullTailRows: number
  colsPerStoredRow: number
  totalKvCells: number
  decodeReadCells: number
  kvCellCompressionVsMha: number
  decodeReadCompressionVsMha: number
}

export interface TeachingGridBundle {
  tokens: number
  displayedTokens: number
  truncated: boolean
  qHeads: number
  gqaKvHeads: number
  headDim: number
  valueDim: number
  kvRank: number
  nope: number
  rope: number
  hidden: number
  qRank: number
  csaCompressRatio: number
  csaTopK: number
  csaPrimaryCols: number
  csaAuxCols: number
  activeToken: number
  activeHead: number
  activeCsaSlot: number | null
  activeIsTail: boolean
  phase: InferencePhase
  tokenChars: string[]
  decodeTokenChar: string
  specs: Record<AttentionArchId, TeachingArchGridSpec>
}

export const ARCH_ORDER: readonly AttentionArchId[] = ['mha', 'gqa', 'mqa', 'mla', 'csa', 'csa2', 'kda']

export const ATTENTION_PRESETS: readonly AttentionPreset[] = [
  {
    id: 'standard-64h',
    label: '主流大模型（64 头，32K，BF16）',
    hint: '对比典型 64 头模型在 32K 上下文下的 KV 显存与 Decode 带宽差异',
    params: {
      qHeads: 64,
      gqaKvHeads: 8,
      headDim: 128,
      mlaLatentDim: 512,
      mlaRopeDim: 64,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 2048,
      contextLen: 32768,
      dtype: 'bf16',
    },
  },
  {
    id: 'long-128k',
    label: '超长上下文（128 头，128K，BF16）',
    hint: '128K 长上下文下，序列压缩 + 稀疏 Top-K 对 Decode HBM 带宽的剪枝效应最显著',
    params: {
      qHeads: 128,
      gqaKvHeads: 8,
      headDim: 128,
      mlaLatentDim: 512,
      mlaRopeDim: 64,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 2048,
      contextLen: 131072,
      dtype: 'bf16',
    },
  },
  {
    id: 'teaching-8h',
    label: '小头数对照（8 头，8K，BF16）',
    hint: '8 个 Q 头尺度，与上方默认全局教学配置头数一致',
    params: {
      qHeads: 8,
      gqaKvHeads: 2,
      headDim: 128,
      mlaLatentDim: 512,
      mlaRopeDim: 64,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 1024,
      contextLen: 8192,
      dtype: 'bf16',
    },
  },
  {
    id: 'fp8-64k',
    label: 'FP8 KV 量化（64 头，64K，FP8）',
    hint: 'KV Cache 降至 1 Byte/elem 时的五种架构绝对显存开销',
    params: {
      qHeads: 64,
      gqaKvHeads: 8,
      headDim: 128,
      mlaLatentDim: 512,
      mlaRopeDim: 64,
      csaCompressRatio: 2,
      csaHeadDim: 512,
      csaIndexerDim: 128,
      csaTopK: 2048,
      contextLen: 65536,
      dtype: 'fp8',
    },
  },
]

export const DEFAULT_ARCH_PARAMS: AttentionArchParams = { ...ATTENTION_PRESETS[0].params }

export const ATTENTION_ARCH_META: Record<AttentionArchId, AttentionArchMeta> = {
  mha: {
    id: 'mha',
    shortName: 'MHA',
    fullName: 'Multi-Head Attention',
    zhName: '多头注意力',
    tagline: '每个 $Q$ 头独占一组 $K/V$ 头，$K$ 与 $V$ 分离存储，不按 Token 维压缩',
    compressionAxis: '无压缩（基线）',
    headMappingSummary: '$H_q$ 个 $Q$ 头 $\\leftrightarrow H_q$ 组 $K/V$ 头（$1:1$）',
    needsAbsorption: '不需要',
    kvWriteStatefulness: '无状态（单 Token 独立写 $1$ 行）',
    outputProjection: '标准 Dense $W_O$',
    representatives: 'GPT-3、早期的 LLaMA-1 / OPT',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = 2 × num_heads × head_size × dtype_size',
    attentionFormulaPrefillTex: String.raw`O_i = \operatorname{Softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_h}}\right) V_i, \quad i \in [0, H_q)`,
    attentionFormulaDecodeTex: String.raw`o_{t,i} = \operatorname{Softmax}\!\left(\frac{q_{t,i} K_{0:t,i}^\top}{\sqrt{d_h}}\right) V_{0:t,i} \quad (\text{读满 } T \text{ 行})`,
    accentToken: 'q',
    highlights: {
      essence: '最原始的 Transformer 注意力：$K$ 和 $V$ 各自拥有完整的 $H_q$ 个头，既不跨头共享，也不合并 $K/V$，也不沿 Token 维度压缩。',
      phaseBehavior: 'Prefill 与 Decode 算子形态一致；但 Decode 每步只有 $1$ 行 $Q$，却要读出全部 $T$ 行 $\\times H_q$ 组的 $K$ 和 $V$，最容易陷入 HBM 带宽瓶颈。',
      systemImpact: '在 TP 切分下各卡按头均分 KV；上下文一长，KV Cache 迅速占满显存，限制最大并发 Batch Size。',
    },
  },
  gqa: {
    id: 'gqa',
    shortName: 'GQA',
    fullName: 'Grouped-Query Attention',
    zhName: '分组查询注意力',
    tagline: '每 $G = H_q / H_{kv}$ 个 $Q$ 头共享 $1$ 组 $K/V$，$K/V$ 仍分离，仍占满 $T$ 行',
    compressionAxis: 'KV 头数分组压缩（$G\\times$）',
    headMappingSummary: '$H_q$ 个 $Q$ 头分成 $H_{kv}$ 组（$G:1$）',
    needsAbsorption: '不需要',
    kvWriteStatefulness: '无状态（单 Token 独立写 $1$ 行）',
    outputProjection: '标准 Dense $W_O$',
    representatives: 'LLaMA-3、Qwen2.5 / Qwen3、Mistral',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = 2 × num_kv_heads × head_size × dtype_size',
    attentionFormulaPrefillTex: String.raw`O_i = \operatorname{Softmax}\!\left(\frac{Q_i K_{g(i)}^\top}{\sqrt{d_h}}\right) V_{g(i)}, \quad g(i) = \left\lfloor \frac{i}{G} \right\rfloor`,
    attentionFormulaDecodeTex: String.raw`o_{t,i} = \operatorname{Softmax}\!\left(\frac{q_{t,i} K_{0:t,g(i)}^\top}{\sqrt{d_h}}\right) V_{0:t,g(i)} \quad (\text{读满 } T \text{ 行})`,
    accentToken: 'host',
    highlights: {
      essence: 'MHA 与 MQA 的工程折中：将 KV 头数从 $H_q$ 缩减到 $H_{kv}$，$K$ 和 $V$ 格子矩阵宽度同步缩小 $G$ 倍，但仍是独立的 $K$ 和 $V$ 两个矩阵，行数仍是 $T$。',
      phaseBehavior: '同组 $G$ 个 $Q$ 头在 Decode 阶段复用同一份 $K/V$，显著提高算术强度，几乎不掉精度。',
      systemImpact: '当 $\\text{TP} > H_{kv}$ 时，多张 TP 卡需要复制同一个 KV 头；开启 DCP 时也受限于 KV 副本数。',
    },
  },
  mqa: {
    id: 'mqa',
    shortName: 'MQA',
    fullName: 'Multi-Query Attention',
    zhName: '多查询注意力（多 Q 共享 1 组 KV）',
    tagline: '所有 $H_q$ 个 $Q$ 头共享唯一 $1$ 组 $K/V$ 头（$H_{kv} = 1$），$K$ 与 $V$ 仍分离，仍占满 $T$ 行',
    compressionAxis: 'KV 压至单头（$H_q\\times$）',
    headMappingSummary: '全部 $H_q$ 个 $Q$ 头 $\\leftrightarrow$ 唯一 $1$ 组 $K/V$ 头（$H_q:1$）',
    needsAbsorption: '不需要',
    kvWriteStatefulness: '无状态（单 Token 独立写 $1$ 行）',
    outputProjection: '标准 Dense $W_O$',
    representatives: 'PaLM、Falcon、StarCoder',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = 2 × 1 × head_size × dtype_size',
    attentionFormulaPrefillTex: String.raw`O_i = \operatorname{Softmax}\!\left(\frac{Q_i K_{0}^\top}{\sqrt{d_h}}\right) V_{0}, \quad \forall i \in [0, H_q)`,
    attentionFormulaDecodeTex: String.raw`o_{t,i} = \operatorname{Softmax}\!\left(\frac{q_{t,i} K_{0:t,0}^\top}{\sqrt{d_h}}\right) V_{0:t,0} \quad (\text{读满 } T \text{ 行})`,
    accentToken: 'cache',
    highlights: {
      essence: '这就是「多 Q 共享一个 KV」的经典缩写 MQA：GQA 在 $H_{kv} = 1$ 时的极限情况。所有 $Q$ 头共用唯一 $1$ 个 $K$ 头和 $1$ 个 $V$ 头，但 $K$ 与 $V$ 仍分存，且每个 Token 仍占 $1$ 行。',
      phaseBehavior: 'Decode 带宽开销极低、算术强度极高，但单组小维度 $K/V$ 在长程与复杂推理上表达能力受限。',
      systemImpact: '它的单头广播计算形态（多 $Q$ 查 $1$ 份共享 KV）直接启发了 MLA 的 Decode 吸收态和 CSA 的原生宽单头设计。',
    },
  },
  mla: {
    id: 'mla',
    shortName: 'MLA',
    fullName: 'Multi-head Latent Attention',
    zhName: '多头潜在注意力',
    tagline: '$K/V$ 沿通道维合并为 $1$ 条低秩潜向量 $[C^{KV} \\mid k^R]$，但仍占满 $T$ 行（未按 Token 压缩）',
    compressionAxis: '通道维低秩合并（仍为 $T$ 行）',
    headMappingSummary: '全部 $Q$ 头共享 $1$ 份 $[C^{KV} \\mid k^R]$（Prefill 升维多头 / Decode 吸收成 MQA）',
    needsAbsorption: '需要（$W^{UK}$ 吸收进 $Q$，$W^{UV}$ 吸收进 $W_O$）',
    kvWriteStatefulness: '无状态（单 Token 独立投影写 $1$ 行）',
    outputProjection: '标准 $W_O$（Decode 吸收 $W^{UV}$）',
    representatives: 'DeepSeek-V2 / V3 / R1',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = (kv_lora_rank + qk_rope_head_dim) × dtype_size',
    attentionFormulaPrefillTex: String.raw`K_i = [C^{KV} W_i^{UK},\; k^R], \quad V_i = C^{KV} W_i^{UV} \;\Rightarrow\; \text{展开回 } H_q \text{ 头多头计算}`,
    attentionFormulaDecodeTex: String.raw`\widetilde{q}_i = q_{N,i}(W_i^{UK})^\top, \quad S_i = \widetilde{q}_i (C^{KV})^\top + q_{R,i}(k^R)^\top \;\Rightarrow\; Z_i W_i^{UV} W_i^O`,
    accentToken: 'kv',
    highlights: {
      essence: '本质是「通道维合并 + 低秩压缩」：$K_{\\text{nope}}$ 和 $V$ 不再分开存储，而是联合压进同一块矩阵 $C^{KV}$，旁边只拼一条极窄的解耦 RoPE 键 $k^R$。但注意：行维度仍是完整的 $T$ 行（$1$ Token $= 1$ 行）。',
      phaseBehavior: 'Prefill 阶段用 $W^{UK} / W^{UV}$ 把 $C^{KV}$ 临时展开成 $H_q$ 组独立 $K$ 和 $V$；Decode 阶段用矩阵结合律把 $W^{UK}$ 吸收到 $Q$、$W^{UV}$ 吸收到 $W_O$，直接对着 $C^{KV}$ 跑 MQA，避免在 HBM 展开 KV。',
      systemImpact: '因为每 Token 独立写 $1$ 行（无跨 Token 状态），与传统 PagedAttention、Prefix Caching、PD 分离天然契合；若要进一步削减长上下文读带宽，需外挂稀疏索引（如 HiSparse）。',
    },
  },
  csa: {
    id: 'csa',
    shortName: 'CSA',
    fullName: 'Compressed Sparse Attention',
    zhName: '压缩稀疏注意力',
    tagline: '$K=V$ 同源合并为宽单头 + 沿 Token 维 $r:1$ 门控压缩（行数 $T \\to \\lfloor T/r \\rfloor$）+ QLI 稀疏读 Top-$K$',
    compressionAxis: 'Token 序列维压缩（$\\lfloor T/r \\rfloor$ 行）+ 稀疏读（Top-$K$）',
    headMappingSummary: '全部 $Q$ 头直连唯一压缩单头 $\\widetilde{KV}$（$r$ 个 Token 合成 $1$ 行，免吸收 MQA）',
    needsAbsorption: '不需要（无 $W^{UK} / W^{UV}$，Prefill 与 Decode 同公式）',
    kvWriteStatefulness: '有状态（未满 $r$ 个暂存 Tail，凑满 $r$ 个触发 Compressor 写入主 Cache）',
    outputProjection: '分组低秩 $W_{O,a} \\to W_{O,b}$ + 可学习 $\\text{attn\\_sink}$',
    representatives: 'DeepSeek-V4，DeepSeek-V4-Flash',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = (kv_lora_rank + index_head_dim) × dtype_size / tokens_per_state',
    attentionFormulaPrefillTex: String.raw`\widetilde{kv}_m = \operatorname{Compressor}(x_{rm:rm+r-1}), \quad O_i = \operatorname{SparseMQA}(Q_i, \widetilde{KV}_{\Omega_K} \cup \text{Tail}, \text{sink})`,
    attentionFormulaDecodeTex: String.raw`\Omega_K = \operatorname{TopK}\!\left(\operatorname{QLI}(q_{\text{idx}}, K^{\text{idx}}_{0:\lfloor T/r\rfloor})\right), \quad O = W_{O,b}\!\big(W_{O,a}(\operatorname{MQA}(Q, \widetilde{KV}_{\Omega_K} \cup \text{Tail}))\big)`,
    accentToken: 'indexer',
    highlights: {
      essence: '沿「Token 序列维（行方向）」直接压缩的结构：门控 Compressor 把相邻 $r$ 个 Token 压成 $1$ 行宽单头 $\\widetilde{KV}$（$K/V$ 同源共享，附带索引键 $k_{\\text{idx}}$），矩阵高度直接缩成原来的 $1/r$（余数 $T \\bmod r$ 暂存 Tail）。',
      phaseBehavior: '砍掉了 MLA 的 $W^{UK} / W^{UV}$，Prefill 与 Decode 共用一套免吸收原生单头 MQA，并用分组低秩 $W_{O,a} \\to W_{O,b}$ 控住宽头输出参数量；Decode 阶段先由 QLI 索引挑出 Top-$K$ 压缩行，主注意力只读被选中的稀疏行 + Tail + $\\text{attn\\_sink}$。',
      systemImpact: '显存占用与 Decode 读取量双双下降；但 KV 写入变成了「带状态机」的操作（未配对 Token 在 Tail 缓冲，凑齐 $r$ 个才合并落盘），对 Prefix Caching、Block 切分和 PD 分离提出了压缩边界对齐的新要求。',
    },
  },
  csa2: {
    id: 'csa2',
    shortName: 'CSA2',
    fullName: 'Compressed Sparse Attention 2',
    zhName: '二代压缩稀疏注意力（跨层共享 + 混合量化）',
    tagline: '跨层共享长程 KV + 两级漏斗检索（QLI 粗筛 $\\to$ QSLI 精排）+ 远端 FP4 主 KV / MXFP4 索引 + 近端 FP8 SWA',
    compressionAxis: '跨层共享 + $C_0/C_1/C_2$ + FP4 远端 + QLI$\\to$QSLI',
    headMappingSummary: '全部 $Q$ 头直连共享 FP4 压缩单头 $\\widetilde{KV}_{\\text{FP4}}$（跨层复用 kv_source）+ 近端 FP8 SWA',
    needsAbsorption: '不需要（沿用免吸收单头 MQA，无 $W^{UK}/W^{UV}$）',
    kvWriteStatefulness: '有状态（仅 kv_source 源层维护 $2:1$ 环形 state_cache + 近端 SWA 窗口）',
    outputProjection: '分组低秩 $W_{O,a} \\to W_{O,b}$ + 可学习 $\\text{attn\\_sink}$',
    representatives: 'DeepSeek-V4.1（40 层 Causal Encoder-Decoder，1M 上下文全局 $\\approx 890$ B/token）',
    kvPerTokenFormulaCode: 'kv_bytes_per_token = (288 + 68) / tokens_per_state（源层）+ sliding_window × 528',
    attentionFormulaPrefillTex: String.raw`\widetilde{kv}_m^{\text{FP4}} = \operatorname{Comp}_{C_2}(x_{2m:2m+1})\;(\text{仅源层}),\quad O_i = \operatorname{SparseMQA}(Q_i, \widetilde{KV}_{\Omega_{\text{QSLI}}}^{\text{FP4}} \cup \text{SWA}_{\text{FP8}}, \text{sink})`,
    attentionFormulaDecodeTex: String.raw`\mathcal{B} = \operatorname{QLI}_{\text{MXFP4}}(q, K^{\text{idx}}),\;\; \Omega_K = \operatorname{QSLI}(q, K^{\text{idx}}_{\mathcal{B}}),\;\; O = W_{O,b}\big(W_{O,a}(\operatorname{MQA}(Q, \widetilde{KV}_{\Omega_K}^{\text{FP4}} \cup \text{SWA}))\big)`,
    accentToken: 'o',
    highlights: {
      essence: '不是把压缩比拉得更极端（反而退回温和 $C_0/C_1/C_2$），而是把单层压缩升级为三维协同：横向跨层复用长程 KV（仅少数 kv_source 层建表）、远端主 KV 直降 FP4（$288$ B/row）+ 索引键 MXFP4（$68$ B/row）、近端留 FP8 SWA 保无损精度。',
      phaseBehavior: '把一代 CSA 每层全扫 $O(T/r)$ 的索引升级为两级漏斗：先由 candidate_source 层跑全历史 QLI 产出候选块，后续层只用 QSLI 在候选块内精排，再往后直接复用 index_source 的 Top-$K$；压缩器也简化为单通道 $w_{kv}/w_{\\text{gate}}$（无 overlap、无 APE）。',
      systemImpact: '将 1M 上下文持久 KV 压到单请求 $< 0.9$ GB（约一代的 $1/8$），单卡即可承载超长上下文而无需重度 Host 卸载；但推理引擎的 KV 规划必须显式理解 kv_source_layer / index_source_layer 的跨层依赖与 SWA Bounded Replay。',
    },
  },
  kda: {
    id: 'kda',
    shortName: 'KDA',
    fullName: 'Kimi Delta Attention',
    zhName: '通道衰减 Delta 线性注意力',
    tagline: '不存逐 Token 历史 KV，而是把全部历史融合进每头固定尺寸的递推状态矩阵 $S_t$（$O(1)$ 常数显存）',
    compressionAxis: '递推状态折叠（常数 $O(1)$，与 $T$ 无关）',
    headMappingSummary: '每个 $Q$ 头对应 $1$ 块固定状态矩阵 $S_h \\in \\mathbb{R}^{d_k \\times d_v}$ + 短卷积滑窗',
    needsAbsorption: '不需要（线性状态递推，无历史 KV 展开）',
    kvWriteStatefulness: '强状态递推（每步原地覆盖 $S_{t-1} \\to S_t$ 与 Conv 滑窗）',
    outputProjection: '门控 RMSNorm + 标准 $W_O$',
    representatives: 'Kimi Linear / Kimi K3.1 等混合线性注意力架构',
    kvPerTokenFormulaCode: 'state_bytes = num_heads × head_size² × 4 + 3 × (conv_kernel_size − 1) × num_heads × head_size × 2',
    attentionFormulaPrefillTex: String.raw`\text{Chunkwise Parallel KDA}: \; O_c = \text{IntraChunk}(Q,K,V,\alpha,\beta) + \text{InterChunk}(Q, S_{\text{prev}}) \;\Rightarrow\; S_T`,
    attentionFormulaDecodeTex: String.raw`S_t = \operatorname{Diag}(\alpha_t)(I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \quad o_t = S_t^\top q_t`,
    accentToken: 'x',
    highlights: {
      essence: '本质不是「存下历史 Token 再查」，而是把全部历史 $K/V$ 外积压缩叠加到一块固定维度的二维状态矩阵 $S_t \\in \\mathbb{R}^{d_k \\times d_v}$ 中：通过细粒度通道衰减 $\\operatorname{Diag}(\\alpha_t)$ 遗忘旧信息，再用 Delta-Rule（$I - \\beta_t k_t k_t^\\top$）精准擦除并写入新键值。',
      phaseBehavior: 'Prefill 可用分块并行（Chunkwise WY 表示）吃满矩阵算力并产出最终状态 $S_T$；Decode 每步只需读取并原地更新固定大小的 $S_t$ 与极短 Conv 滑窗，显存占用和访存带宽完全与上下文长度 $T$ 无关。',
      systemImpact: '因为状态本身就是 $O(1)$ 常驻 NPU，KDA 自身无需 HiSparse 卸载到 Host；但在与 DSA/CSA 混布时，需要与统一 KV 显存池做行宽拼车规划、原始页到 $(\\text{Conv}, S_t)$ 双视图绑定，且多与全局注意力按比例（如 $3:1$）交错以弥补长程精确回忆。',
    },
  },
}

export function bytesPerElement(dtype: KvDtype): number {
  return dtype === 'fp8' ? 1 : 2
}

/** Return valid GQA KV-head divisors of `qHeads` (excluding 1 and `qHeads` when possible). */
export function validGqaKvHeadOptions(qHeads: number): number[] {
  const divs: number[] = []
  for (let h = 1; h <= qHeads; h++) {
    if (qHeads % h === 0) divs.push(h)
  }
  const strict = divs.filter(h => h > 1 && h < qHeads)
  return strict.length > 0 ? strict : [1]
}

/** Return a safe global `Config` changeset when updating `qHeads` so Parallelism/HiSparse stay valid. */
export function safeQHeadChangeset(config: Config, rawNextQHeads: number): Partial<Config> {
  const nextQ = Math.max(2, Math.min(16, Math.round(rawNextQHeads)))
  const validGqa = validGqaKvHeadOptions(nextQ)
  let nextGqa = validGqa[0]
  for (const cand of validGqa) {
    if (Math.abs(cand - config.gqaKvHeads) < Math.abs(nextGqa - config.gqaKvHeads)) {
      nextGqa = cand
    }
  }

  const largestDivisorAtMost = (n: number, cap: number): number => {
    for (let d = Math.min(n, Math.max(1, cap)); d >= 1; d--) {
      if (n % d === 0) return d
    }
    return 1
  }

  const changes: Partial<Config> = { qHeads: nextQ, gqaKvHeads: nextGqa }
  if (config.model === 'gqa') {
    changes.kvHeads = nextGqa
  }

  const nextTp = nextQ % config.tp === 0 ? config.tp : largestDivisorAtMost(nextQ, config.tp)
  if (nextTp !== config.tp) {
    changes.tp = nextTp
    if (config.pcp === 1 && nextTp % config.dcp !== 0) {
      changes.dcp = largestDivisorAtMost(nextTp, config.dcp)
    } else if (config.pcp > 1 && ![1, config.pcp, config.pcp * nextTp].includes(config.dcp)) {
      changes.dcp = config.pcp
    }
  }

  if (config.split) {
    const nextDecodeTp = nextQ % config.decodeTP === 0 ? config.decodeTP : largestDivisorAtMost(nextQ, config.decodeTP)
    if (nextDecodeTp !== config.decodeTP) {
      changes.decodeTP = nextDecodeTp
      if (config.decodePCP === 1 && nextDecodeTp % config.decodeDCP !== 0) {
        changes.decodeDCP = largestDivisorAtMost(nextDecodeTp, config.decodeDCP)
      } else if (config.decodePCP > 1 && ![1, config.decodePCP, config.decodePCP * nextDecodeTp].includes(config.decodeDCP)) {
        changes.decodeDCP = config.decodePCP
      }
    }
  }

  return changes
}

/** Deterministic default Top-K compressed slot indices for CSA Decode sparse visualization. */
export function defaultCsaSelectedSlots(
  compressedCount: number,
  topK: number,
  activeSlotIndex: number | null,
): number[] {
  if (compressedCount <= 0) return []
  const budget = Math.max(1, Math.min(compressedCount, Math.round(topK)))
  if (budget >= compressedCount) {
    return Array.from({ length: compressedCount }, (_, i) => i)
  }
  const picked = new Set<number>()
  // Always include the latest compressed slot and the first anchor slot (common attention sink/prefix pattern)
  picked.add(compressedCount - 1)
  if (picked.size < budget) picked.add(0)
  if (activeSlotIndex !== null && activeSlotIndex >= 0 && activeSlotIndex < compressedCount && picked.size < budget) {
    picked.add(activeSlotIndex)
  }
  // Fill remaining slots evenly from recent backwards
  let step = Math.max(1, Math.floor(compressedCount / Math.max(1, budget)))
  for (let pass = 0; pass < 2 && picked.size < budget; pass++) {
    for (let idx = compressedCount - 1; idx >= 0 && picked.size < budget; idx -= pass === 0 ? step : 1) {
      picked.add(idx)
    }
    step = 1
  }
  return Array.from(picked).sort((a, b) => a - b)
}

/** Build the complete 5-architecture cell-matrix specs directly from global shared `Config`. */
export function buildTeachingGridBundle(
  config: Config,
  characters: readonly string[],
  activeTokenRaw: number,
  activeHeadRaw: number,
  phase: InferencePhase,
): TeachingGridBundle {
  const tokens = Math.max(1, Math.round(Number.isFinite(config.tokens) ? config.tokens : 16))
  const displayedTokens = Math.min(tokens, MAX_GRID_DISPLAY_TOKENS)
  const truncated = tokens > displayedTokens

  const qHeads = Math.max(2, Math.min(16, Math.round(Number.isFinite(config.qHeads) ? config.qHeads : 8)))
  const validGqa = validGqaKvHeadOptions(qHeads)
  const rawGqa = config.model === 'gqa' && config.kvHeads > 1 && config.kvHeads < qHeads
    ? config.kvHeads
    : (config.gqaKvHeads ?? 2)
  let gqaKvHeads = validGqa[0]
  for (const cand of validGqa) {
    if (Math.abs(cand - rawGqa) < Math.abs(gqaKvHeads - rawGqa)) gqaKvHeads = cand
  }

  const headDim = Math.max(2, Math.min(8, Math.round(Number.isFinite(config.headDim) ? config.headDim : 4)))
  const valueDim = Math.max(2, Math.min(8, Math.round(Number.isFinite(config.valueDim) ? config.valueDim : 2)))
  const kvRank = Math.max(2, Math.min(8, Math.round(Number.isFinite(config.kvRank) ? config.kvRank : 4)))
  const nope = Math.max(1, Math.min(6, Math.round(Number.isFinite(config.nope) ? config.nope : 2)))
  const rope = Math.max(1, Math.min(4, Math.round(Number.isFinite(config.rope) ? config.rope : 2)))
  const hidden = Math.max(4, Math.min(16, Math.round(Number.isFinite(config.hidden) ? config.hidden : 8)))
  const qRank = Math.max(2, Math.min(8, Math.round(Number.isFinite(config.qRank) ? config.qRank : 4)))

  const csaCompressRatio = Math.max(2, Math.min(4, Math.round(Number.isFinite(config.csaCompressRatio) ? config.csaCompressRatio : 2)))
  const csaTopK = Math.max(1, Math.min(limits.csaTopK, Math.round(Number.isFinite(config.csaTopK) ? config.csaTopK : 4)))
  const csaPrimaryCols = kvRank
  const csaAuxCols = rope

  const activeToken = Math.max(0, Math.min(displayedTokens - 1, Math.round(activeTokenRaw)))
  const activeHead = Math.max(0, Math.min(qHeads - 1, Math.round(activeHeadRaw)))

  const tokenChars = Array.from({ length: displayedTokens }, (_, i) => characters[i] ?? '·')
  const decodeTokenChar = characters[tokens] ?? '↵'

  // Build CSA displayed slots & tail slots
  const dispCompressedCount = Math.floor(displayedTokens / csaCompressRatio)
  const csaSlots: CsaCompressedSlot[] = []
  for (let m = 0; m < dispCompressedCount; m++) {
    const tokenIndices: number[] = []
    const chars: string[] = []
    for (let k = 0; k < csaCompressRatio; k++) {
      const idx = m * csaCompressRatio + k
      tokenIndices.push(idx)
      chars.push(tokenChars[idx] ?? '·')
    }
    const pairText =
      csaCompressRatio <= 2
        ? tokenIndices.map((idx, j) => `${idx}${chars[j]}`).join('+')
        : `${tokenIndices[0]}–${tokenIndices[tokenIndices.length - 1]} ${chars.join('')}`
    csaSlots.push({
      slotIndex: m,
      tokenIndices,
      tokenChars: chars,
      label: `槽${m} [${pairText}]`,
      shortLabel: `槽${m}:${tokenIndices[0]}–${tokenIndices[tokenIndices.length - 1]}`,
    })
  }
  const csaTailSlots: CsaTailSlot[] = []
  for (let idx = dispCompressedCount * csaCompressRatio; idx < displayedTokens; idx++) {
    const ch = tokenChars[idx] ?? '·'
    csaTailSlots.push({
      tokenIndex: idx,
      tokenChar: ch,
      label: `Tail [${idx}${ch}]`,
    })
  }

  const activeIsTail = activeToken >= dispCompressedCount * csaCompressRatio
  const activeCsaSlot = activeIsTail ? null : Math.floor(activeToken / csaCompressRatio)

  // Full sequence cell accounting (exact over all `tokens`, even if `tokens > displayedTokens`)
  const mhaColsPerRow = qHeads * (headDim + valueDim)
  const mhaTotalCells = tokens * mhaColsPerRow

  const gqaColsPerRow = gqaKvHeads * (headDim + valueDim)
  const gqaTotalCells = tokens * gqaColsPerRow

  const mqaColsPerRow = 1 * (headDim + valueDim)
  const mqaTotalCells = tokens * mqaColsPerRow

  const mlaColsPerRow = kvRank + rope
  const mlaTotalCells = tokens * mlaColsPerRow

  const fullCsaCompressed = Math.floor(tokens / csaCompressRatio)
  const fullCsaTail = tokens % csaCompressRatio
  const csaColsPerRow = csaPrimaryCols + csaAuxCols
  const csaTotalCells = fullCsaCompressed * csaColsPerRow + fullCsaTail * csaPrimaryCols
  const csaActiveCompressed = Math.min(csaTopK, fullCsaCompressed)
  const csaDecodeReadCells =
    (csaActiveCompressed + fullCsaTail) * csaPrimaryCols + fullCsaCompressed * csaAuxCols

  // CSA2: FP4 main KV (half teaching width vs CSA) + MXFP4 indexer (half width) + near-end FP8 SWA window
  const csa2PrimaryCols = Math.max(2, Math.ceil(csaPrimaryCols / 2))
  const csa2AuxCols = Math.max(1, Math.ceil(csaAuxCols / 2))
  const csa2SwaWindow = Math.min(displayedTokens, 4)
  const csa2FullSwaWindow = Math.min(tokens, 4)
  const csa2ColsPerRow = csa2PrimaryCols + csa2AuxCols
  const csa2TotalCells = fullCsaCompressed * csa2ColsPerRow + csa2FullSwaWindow * csa2PrimaryCols
  const csa2CandidateSlots = Math.min(fullCsaCompressed, Math.max(csaActiveCompressed, csaActiveCompressed * 2))
  const csa2DecodeReadCells =
    (csaActiveCompressed + csa2FullSwaWindow) * csa2PrimaryCols + csa2CandidateSlots * csa2AuxCols

  // KDA: fixed O(1) recurrent state S_t (d_k rows x (H_q * d_v) cols) + short conv window (w-1 = 3 rows x d_k)
  const kdaConvWindow = 3
  const kdaStateRows = headDim
  const kdaStateCols = qHeads * valueDim
  const kdaTotalCells = kdaStateRows * kdaStateCols + kdaConvWindow * headDim

  const activeTokLabel = `${activeToken}「${tokenChars[activeToken] ?? '·'}」`
  const gqaGroupSize = Math.max(1, Math.round(qHeads / gqaKvHeads))
  const gqaTargetKv = Math.floor(activeHead / gqaGroupSize)
  const gqaSiblings = Array.from({ length: gqaGroupSize }, (_, i) => gqaTargetKv * gqaGroupSize + i)
  const allQHeads = Array.from({ length: qHeads }, (_, i) => i)

  const qRows = phase === 'decode' ? 1 : displayedTokens

  const specs: Record<AttentionArchId, TeachingArchGridSpec> = {
    mha: {
      arch: 'mha',
      trace: {
        arch: 'mha',
        activeQHead: activeHead,
        kvHeadCount: qHeads,
        targetKvHead: activeHead,
        siblingQHeads: [activeHead],
        ratioLabel: `$${qHeads}\\,Q \\to ${qHeads}\\,\\text{KV}\\;(1:1)$`,
        kvMerged: false,
        kvMergedLabel: '分离（$K + V$）',
        tokenCompressed: false,
        tokenCompressedLabel: `否（$${tokens}$ 行）`,
        summaryText: `$Q_{${activeHead}}$ 独占 $K_{${activeHead}}$、$V_{${activeHead}}$；Token ${activeTokLabel} 独占第 $${activeToken}$ 行。`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'split',
      kvRows: displayedTokens,
      kvHeads: qHeads,
      kHeadDim: headDim,
      vHeadDim: valueDim,
      kdaConvWindow: 0,
      csa2SwaWindow: 0,
      mergedCols: null,
      csaSlots: [],
      csaTailSlots: [],
      fullStoredRows: tokens,
      fullCompressedRows: tokens,
      fullTailRows: 0,
      colsPerStoredRow: mhaColsPerRow,
      totalKvCells: mhaTotalCells,
      decodeReadCells: mhaTotalCells,
      kvCellCompressionVsMha: 1,
      decodeReadCompressionVsMha: 1,
    },
    gqa: {
      arch: 'gqa',
      trace: {
        arch: 'gqa',
        activeQHead: activeHead,
        kvHeadCount: gqaKvHeads,
        targetKvHead: gqaTargetKv,
        siblingQHeads: gqaSiblings,
        ratioLabel: `$${qHeads}\\,Q \\to ${gqaKvHeads}\\,\\text{KV}\\;(${gqaGroupSize}:1)$`,
        kvMerged: false,
        kvMergedLabel: '分离（$K + V$）',
        tokenCompressed: false,
        tokenCompressedLabel: `否（$${tokens}$ 行）`,
        summaryText: `$Q_{${gqaSiblings[0]}}$–$Q_{${gqaSiblings[gqaSiblings.length - 1]}}$ 共 $${gqaGroupSize}$ 个头共享 $K_{${gqaTargetKv}}$、$V_{${gqaTargetKv}}$；Token ${activeTokLabel} 仍独占第 $${activeToken}$ 行。`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'split',
      kvRows: displayedTokens,
      kvHeads: gqaKvHeads,
      kHeadDim: headDim,
      vHeadDim: valueDim,
      kdaConvWindow: 0,
      csa2SwaWindow: 0,
      mergedCols: null,
      csaSlots: [],
      csaTailSlots: [],
      fullStoredRows: tokens,
      fullCompressedRows: tokens,
      fullTailRows: 0,
      colsPerStoredRow: gqaColsPerRow,
      totalKvCells: gqaTotalCells,
      decodeReadCells: gqaTotalCells,
      kvCellCompressionVsMha: mhaTotalCells / gqaTotalCells,
      decodeReadCompressionVsMha: mhaTotalCells / gqaTotalCells,
    },
    mqa: {
      arch: 'mqa',
      trace: {
        arch: 'mqa',
        activeQHead: activeHead,
        kvHeadCount: 1,
        targetKvHead: 0,
        siblingQHeads: allQHeads,
        ratioLabel: `$${qHeads}\\,Q \\to 1\\,\\text{KV}\\;(${qHeads}:1)$`,
        kvMerged: false,
        kvMergedLabel: '分离（$K + V$）',
        tokenCompressed: false,
        tokenCompressedLabel: `否（$${tokens}$ 行）`,
        summaryText: `全部 $${qHeads}$ 个 $Q$ 头共享唯一 $K_0$、$V_0$（这就是多 Q 共享 1 KV 的 MQA）；Token ${activeTokLabel} 仍占第 $${activeToken}$ 行。`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'split',
      kvRows: displayedTokens,
      kvHeads: 1,
      kHeadDim: headDim,
      vHeadDim: valueDim,
      kdaConvWindow: 0,
      csa2SwaWindow: 0,
      mergedCols: null,
      csaSlots: [],
      csaTailSlots: [],
      fullStoredRows: tokens,
      fullCompressedRows: tokens,
      fullTailRows: 0,
      colsPerStoredRow: mqaColsPerRow,
      totalKvCells: mqaTotalCells,
      decodeReadCells: mqaTotalCells,
      kvCellCompressionVsMha: mhaTotalCells / mqaTotalCells,
      decodeReadCompressionVsMha: mhaTotalCells / mqaTotalCells,
    },
    mla: {
      arch: 'mla',
      trace: {
        arch: 'mla',
        activeQHead: activeHead,
        kvHeadCount: 1,
        targetKvHead: 0,
        siblingQHeads: allQHeads,
        ratioLabel: `$${qHeads}\\,Q \\to 1$ 潜向量`,
        kvMerged: true,
        kvMergedLabel: '合并（$C^{KV}$ 含 $K/V$ + $k^R$）',
        tokenCompressed: false,
        tokenCompressedLabel: `否（仍为 $${tokens}$ 行）`,
        summaryText:
          phase === 'decode'
            ? `$Q_{${activeHead}}$ 经 $(W^{UK})^\\top$ 矩阵吸收后直接查询共享潜向量 $C^{KV}$；$K/V$ 已合并，但 Token ${activeTokLabel} 仍占独立第 $${activeToken}$ 行。`
            : `Prefill 用 $W^{UK} / W^{UV}$ 将共享 $C^{KV}$ 展开回 $${qHeads}$ 组独立 $K/V$；缓存只存合并后的 $[C^{KV} \\mid k^R]$，行数仍为 $${tokens}$ 行。`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: nope + rope,
      kvStorageKind: 'merged_mla',
      kvRows: displayedTokens,
      kvHeads: 1,
      kHeadDim: kvRank,
      vHeadDim: rope,
      kdaConvWindow: 0,
      csa2SwaWindow: 0,
      mergedCols: {
        primaryCols: kvRank,
        primaryLabel: `C^KV (${kvRank})`,
        auxCols: rope,
        auxLabel: `k^R (${rope})`,
      },
      csaSlots: [],
      csaTailSlots: [],
      fullStoredRows: tokens,
      fullCompressedRows: tokens,
      fullTailRows: 0,
      colsPerStoredRow: mlaColsPerRow,
      totalKvCells: mlaTotalCells,
      decodeReadCells: mlaTotalCells,
      kvCellCompressionVsMha: mhaTotalCells / mlaTotalCells,
      decodeReadCompressionVsMha: mhaTotalCells / mlaTotalCells,
    },
    csa: {
      arch: 'csa',
      trace: {
        arch: 'csa',
        activeQHead: activeHead,
        kvHeadCount: 1,
        targetKvHead: 0,
        siblingQHeads: allQHeads,
        ratioLabel: `$${qHeads}\\,Q \\to 1$ 压缩头（免吸收）`,
        kvMerged: true,
        kvMergedLabel: '合并（$K=V$ 同源 + $k_{\\text{idx}}$）',
        tokenCompressed: true,
        tokenCompressedLabel: `是（$${fullCsaCompressed}$ 压缩行${fullCsaTail > 0 ? ` $+ ${fullCsaTail}$ Tail` : ''}，${csaCompressRatio}:1）`,
        summaryText: activeIsTail
          ? `Token ${activeTokLabel} 尚未凑满 $${csaCompressRatio}$ 个，暂存 Tail 缓存；所有 $${qHeads}$ 个 $Q$ 头直接对 Top-$${Math.min(csaTopK, fullCsaCompressed)}$ 压缩槽 + Tail 做免吸收 MQA。`
          : `Token ${activeTokLabel} 与相邻 Token 经 Compressor 合并为压缩行 ${csaSlots[activeCsaSlot!]?.label ?? `S${activeCsaSlot}`}；行数缩至 $${fullCsaCompressed}$ 行${fullCsaTail > 0 ? ` $+ ${fullCsaTail}$ Tail` : ''}！`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'merged_csa',
      kvRows: dispCompressedCount,
      kvHeads: 1,
      kHeadDim: csaPrimaryCols,
      vHeadDim: csaAuxCols,
      kdaConvWindow: 0,
      csa2SwaWindow: 0,
      mergedCols: {
        primaryCols: csaPrimaryCols,
        primaryLabel: `KṼ K=V (${csaPrimaryCols})`,
        auxCols: csaAuxCols,
        auxLabel: `k_idx (${csaAuxCols})`,
      },
      csaSlots,
      csaTailSlots,
      fullStoredRows: fullCsaCompressed + fullCsaTail,
      fullCompressedRows: fullCsaCompressed,
      fullTailRows: fullCsaTail,
      colsPerStoredRow: csaColsPerRow,
      totalKvCells: csaTotalCells,
      decodeReadCells: csaDecodeReadCells,
      kvCellCompressionVsMha: mhaTotalCells / Math.max(1, csaTotalCells),
      decodeReadCompressionVsMha: mhaTotalCells / Math.max(1, csaDecodeReadCells),
    },
    csa2: {
      arch: 'csa2',
      trace: {
        arch: 'csa2',
        activeQHead: activeHead,
        kvHeadCount: 1,
        targetKvHead: 0,
        siblingQHeads: allQHeads,
        ratioLabel: `$${qHeads}\\,Q \\to 1$ 共享 FP4 压缩头`,
        kvMerged: true,
        kvMergedLabel: 'FP4 主 KV + MXFP4 索引 + FP8 SWA',
        tokenCompressed: true,
        tokenCompressedLabel: `是（$${fullCsaCompressed}$ 远端 FP4 行 + $${csa2FullSwaWindow}$ 近端 SWA）`,
        summaryText: activeIsTail
          ? `Token ${activeTokLabel} 位于近端 FP8 SWA 窗口与源层环形缓存；全部 $${qHeads}$ 个 $Q$ 头跨层复用 FP4 压缩表，经 QLI 粗筛 $\\to$ QSLI 精排取 Top-$${csaActiveCompressed}$。`
          : `Token ${activeTokLabel} 折叠进源层 FP4 压缩槽 ${csaSlots[activeCsaSlot!]?.label ?? `S${activeCsaSlot}`}（跨层共享 kv_source），Decode 仅在 QLI 粗筛块内跑 QSLI 精排！`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'merged_csa2',
      kvRows: dispCompressedCount,
      kvHeads: 1,
      kHeadDim: csa2PrimaryCols,
      vHeadDim: csa2AuxCols,
      kdaConvWindow: 0,
      csa2SwaWindow,
      mergedCols: {
        primaryCols: csa2PrimaryCols,
        primaryLabel: `FP4 KṼ (${csa2PrimaryCols})`,
        auxCols: csa2AuxCols,
        auxLabel: `MXFP4 idx (${csa2AuxCols})`,
      },
      csaSlots,
      csaTailSlots,
      fullStoredRows: fullCsaCompressed + csa2FullSwaWindow,
      fullCompressedRows: fullCsaCompressed,
      fullTailRows: fullCsaTail,
      colsPerStoredRow: csa2ColsPerRow,
      totalKvCells: csa2TotalCells,
      decodeReadCells: csa2DecodeReadCells,
      kvCellCompressionVsMha: mhaTotalCells / Math.max(1, csa2TotalCells),
      decodeReadCompressionVsMha: mhaTotalCells / Math.max(1, csa2DecodeReadCells),
    },
    kda: {
      arch: 'kda',
      trace: {
        arch: 'kda',
        activeQHead: activeHead,
        kvHeadCount: qHeads,
        targetKvHead: activeHead,
        siblingQHeads: [activeHead],
        ratioLabel: `$${qHeads}\\,Q \\to ${qHeads}$ 块定长状态 $S_h$`,
        kvMerged: true,
        kvMergedLabel: '融合进固定状态 $S_t$（$d_k \\times d_v$）',
        tokenCompressed: true,
        tokenCompressedLabel: `极致 $O(1)$（固定 $${kdaStateRows}$ 行，与 $T=${tokens}$ 无关）`,
        summaryText: `$Q_{${activeHead}}$ 直接乘本头定长状态 $S_{${activeHead}}$（$${headDim} \\times ${valueDim}$）；包括 Token ${activeTokLabel} 在内的全部 $${tokens}$ 个历史 Token 已通过通道衰减 $\\alpha_t$ 与 Delta-Rule 折叠进 $S_t$，不随序列拉长！`,
      },
      totalTokens: tokens,
      displayedTokens,
      truncated,
      qRows,
      qHeads,
      qHeadDim: headDim,
      kvStorageKind: 'recurrent_kda',
      kvRows: kdaStateRows,
      kvHeads: qHeads,
      kHeadDim: headDim,
      vHeadDim: valueDim,
      kdaConvWindow,
      csa2SwaWindow: 0,
      mergedCols: null,
      csaSlots: [],
      csaTailSlots: [],
      fullStoredRows: kdaStateRows,
      fullCompressedRows: kdaStateRows,
      fullTailRows: kdaConvWindow,
      colsPerStoredRow: kdaStateCols,
      totalKvCells: kdaTotalCells,
      decodeReadCells: kdaTotalCells,
      kvCellCompressionVsMha: mhaTotalCells / Math.max(1, kdaTotalCells),
      decodeReadCompressionVsMha: mhaTotalCells / Math.max(1, kdaTotalCells),
    },
  }

  return {
    tokens,
    displayedTokens,
    truncated,
    qHeads,
    gqaKvHeads,
    headDim,
    valueDim,
    kvRank,
    nope,
    rope,
    hidden,
    qRank,
    csaCompressRatio,
    csaTopK,
    csaPrimaryCols,
    csaAuxCols,
    activeToken,
    activeHead,
    activeCsaSlot,
    activeIsTail,
    phase,
    tokenChars,
    decodeTokenChar,
    specs,
  }
}

/** Clamp `gqaKvHeads` to the nearest valid divisor of `qHeads`. */
export function normalizeParams(raw: AttentionArchParams): AttentionArchParams {
  const qHeads = Math.max(2, Math.round(raw.qHeads))
  const validKv = validGqaKvHeadOptions(qHeads)
  let gqaKvHeads = validKv[0]
  let bestDist = Math.abs(raw.gqaKvHeads - gqaKvHeads)
  for (const cand of validKv) {
    const d = Math.abs(raw.gqaKvHeads - cand)
    if (d < bestDist) {
      bestDist = d
      gqaKvHeads = cand
    }
  }
  const csaCompressRatio = Math.max(2, Math.min(8, Math.round(raw.csaCompressRatio)))
  const contextLen = Math.max(64, Math.round(raw.contextLen))
  const csaTopK = Math.max(64, Math.round(raw.csaTopK))
  return {
    ...raw,
    qHeads,
    gqaKvHeads,
    headDim: Math.max(32, Math.round(raw.headDim)),
    mlaLatentDim: Math.max(64, Math.round(raw.mlaLatentDim)),
    mlaRopeDim: Math.max(16, Math.round(raw.mlaRopeDim)),
    csaCompressRatio,
    csaHeadDim: Math.max(64, Math.round(raw.csaHeadDim)),
    csaIndexerDim: Math.max(32, Math.round(raw.csaIndexerDim)),
    csaTopK,
    contextLen,
  }
}

/** Compute exact KV cache storage and Decode HBM read metrics at realistic LLM scale for all 5 architectures. */
export function computeAttentionMetrics(input: AttentionArchParams): Record<AttentionArchId, AttentionArchMetrics> {
  const p = normalizeParams(input)
  const b = bytesPerElement(p.dtype)
  const L = p.contextLen

  const mhaElems = 2 * p.qHeads * p.headDim
  const mhaBytesPerTok = mhaElems * b
  const mhaTotal = L * mhaBytesPerTok

  const gqaElems = 2 * p.gqaKvHeads * p.headDim
  const gqaBytesPerTok = gqaElems * b
  const gqaTotal = L * gqaBytesPerTok

  const mqaElems = 2 * p.headDim
  const mqaBytesPerTok = mqaElems * b
  const mqaTotal = L * mqaBytesPerTok

  const mlaElems = p.mlaLatentDim + p.mlaRopeDim
  const mlaBytesPerTok = mlaElems * b
  const mlaTotal = L * mlaBytesPerTok

  const csaCompressedSlots = Math.floor(L / p.csaCompressRatio)
  const csaTailSlots = L % p.csaCompressRatio
  const csaElemsPerCompressedSlot = p.csaHeadDim + p.csaIndexerDim
  const csaSteadyBytesPerTok = (csaElemsPerCompressedSlot * b) / p.csaCompressRatio
  const csaTotal =
    csaCompressedSlots * csaElemsPerCompressedSlot * b + csaTailSlots * p.csaHeadDim * b

  const csaActiveCompressed = Math.min(p.csaTopK, csaCompressedSlots)
  const csaDecodeMainRead = (csaActiveCompressed + csaTailSlots) * p.csaHeadDim * b
  const csaDecodeIndexerRead = csaCompressedSlots * p.csaIndexerDim * b
  const csaDecodeTotalRead = csaDecodeMainRead + csaDecodeIndexerRead

  const buildDense = (
    id: Exclude<AttentionArchId, 'csa' | 'csa2' | 'kda'>,
    elementsPerSlot: number,
    bytesPerTokenPerLayer: number,
    totalBytes: number,
  ): AttentionArchMetrics => ({
    id,
    storedSlots: L,
    compressedSlots: L,
    tailSlots: 0,
    decodeReadSlots: L,
    elementsPerSlot,
    bytesPerTokenPerLayer,
    totalKvBytesPerLayer: totalBytes,
    decodeReadBytesPerLayer: totalBytes,
    decodeMainReadBytes: totalBytes,
    decodeIndexerReadBytes: 0,
    kvCompressionVsMha: mhaBytesPerTok / bytesPerTokenPerLayer,
    decodeReadReductionVsMha: mhaTotal / totalBytes,
  })

  // CSA2 (DeepSeek-V4.1): FP4 Main KV (288 B/slot for 512d) + MXFP4 Indexer (68 B/slot for 128d) + near FP8 SWA (528 B/tok, W=4096)
  // Scale proportionally if user customizes csaHeadDim / csaIndexerDim.
  const csa2MainBytesPerSlot = Math.round((288 * p.csaHeadDim) / 512)
  const csa2IdxBytesPerSlot = Math.round((68 * p.csaIndexerDim) / 128)
  const csa2SwaBytesPerTok = Math.round((528 * p.csaHeadDim) / 512)
  const csa2SwaLen = Math.min(L, 4096)
  const csa2TotalBytes =
    csaCompressedSlots * (csa2MainBytesPerSlot + csa2IdxBytesPerSlot) + csa2SwaLen * csa2SwaBytesPerTok
  const csa2EffectiveBytesPerTok = csa2TotalBytes / L
  // On a QSLI refinement layer, QSLI only scans candidate blocks (~4x Top-K slots) instead of full L/r
  const csa2CandidateSlots = Math.min(csaCompressedSlots, Math.max(csaActiveCompressed, csaActiveCompressed * 4))
  const csa2DecodeMainRead = csaActiveCompressed * csa2MainBytesPerSlot + csa2SwaLen * csa2SwaBytesPerTok
  const csa2DecodeIndexerRead = csa2CandidateSlots * csa2IdxBytesPerSlot
  const csa2DecodeTotalRead = csa2DecodeMainRead + csa2DecodeIndexerRead

  // KDA: constant-size FP32 recurrent state (H_q * d_h * d_h * 4) + BF16 short conv state (3 * 3 * H_q * d_h * 2)
  const kdaRecurrentBytes = p.qHeads * p.headDim * p.headDim * 4
  const kdaConvBytes = 3 * 3 * p.qHeads * p.headDim * 2
  const kdaTotalBytes = kdaRecurrentBytes + kdaConvBytes
  const kdaAmortizedBytesPerTok = kdaTotalBytes / L

  return {
    mha: buildDense('mha', mhaElems, mhaBytesPerTok, mhaTotal),
    gqa: buildDense('gqa', gqaElems, gqaBytesPerTok, gqaTotal),
    mqa: buildDense('mqa', mqaElems, mqaBytesPerTok, mqaTotal),
    mla: buildDense('mla', mlaElems, mlaBytesPerTok, mlaTotal),
    csa: {
      id: 'csa',
      storedSlots: csaCompressedSlots + csaTailSlots,
      compressedSlots: csaCompressedSlots,
      tailSlots: csaTailSlots,
      decodeReadSlots: csaActiveCompressed + csaTailSlots,
      elementsPerSlot: csaElemsPerCompressedSlot,
      bytesPerTokenPerLayer: csaSteadyBytesPerTok,
      totalKvBytesPerLayer: csaTotal,
      decodeReadBytesPerLayer: csaDecodeTotalRead,
      decodeMainReadBytes: csaDecodeMainRead,
      decodeIndexerReadBytes: csaDecodeIndexerRead,
      kvCompressionVsMha: mhaBytesPerTok / csaSteadyBytesPerTok,
      decodeReadReductionVsMha: mhaTotal / Math.max(1, csaDecodeTotalRead),
    },
    csa2: {
      id: 'csa2',
      storedSlots: csaCompressedSlots + csa2SwaLen,
      compressedSlots: csaCompressedSlots,
      tailSlots: csa2SwaLen,
      decodeReadSlots: csaActiveCompressed + csa2SwaLen,
      elementsPerSlot: p.csaHeadDim + p.csaIndexerDim,
      bytesPerTokenPerLayer: csa2EffectiveBytesPerTok,
      totalKvBytesPerLayer: csa2TotalBytes,
      decodeReadBytesPerLayer: csa2DecodeTotalRead,
      decodeMainReadBytes: csa2DecodeMainRead,
      decodeIndexerReadBytes: csa2DecodeIndexerRead,
      kvCompressionVsMha: mhaTotal / Math.max(1, csa2TotalBytes),
      decodeReadReductionVsMha: mhaTotal / Math.max(1, csa2DecodeTotalRead),
    },
    kda: {
      id: 'kda',
      storedSlots: 1,
      compressedSlots: 1,
      tailSlots: 3,
      decodeReadSlots: 1,
      elementsPerSlot: p.qHeads * p.headDim * p.headDim,
      bytesPerTokenPerLayer: kdaAmortizedBytesPerTok,
      totalKvBytesPerLayer: kdaTotalBytes,
      decodeReadBytesPerLayer: kdaTotalBytes,
      decodeMainReadBytes: kdaRecurrentBytes,
      decodeIndexerReadBytes: kdaConvBytes,
      kvCompressionVsMha: mhaTotal / Math.max(1, kdaTotalBytes),
      decodeReadReductionVsMha: mhaTotal / Math.max(1, kdaTotalBytes),
    },
  }
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`
  return `${Math.round(bytes)} B`
}

function formatExactSmallBytes(bytes: number): string {
  if (bytes < 1024) return `${Math.round(bytes)} B`
  if (bytes % 1024 === 0) return `${bytes / 1024} KiB`
  return `${(bytes / 1024).toFixed(1)} KiB`
}

/** Build symbolic + substituted numeric formulas matching `computeAttentionMetrics` to the exact byte. */
export function buildRealScaleFormulas(input: AttentionArchParams): Record<AttentionArchId, RealScaleFormulaSet> {
  const p = normalizeParams(input)
  const b = bytesPerElement(p.dtype)
  const L = p.contextLen
  const r = p.csaCompressRatio
  const metrics = computeAttentionMetrics(p)

  const csaCompressed = Math.floor(L / r)
  const csaTail = L % r
  const csaActive = Math.min(p.csaTopK, csaCompressed)

  const csa2Main = Math.round((288 * p.csaHeadDim) / 512)
  const csa2Idx = Math.round((68 * p.csaIndexerDim) / 128)
  const csa2SwaByte = Math.round((528 * p.csaHeadDim) / 512)
  const csa2SwaLen = Math.min(L, 4096)
  const csa2Cand = Math.min(csaCompressed, Math.max(csaActive, csaActive * 4))

  const mhaTotalSym = `num_tokens × 2 × num_heads × head_size × dtype_size`
  const mhaTotalNum = `= ${L} × 2 × ${p.qHeads} × ${p.headDim} × ${b} B = ${formatBytes(metrics.mha.totalKvBytesPerLayer)}`

  const gqaTotalSym = `num_tokens × 2 × num_kv_heads × head_size × dtype_size`
  const gqaTotalNum = `= ${L} × 2 × ${p.gqaKvHeads} × ${p.headDim} × ${b} B = ${formatBytes(metrics.gqa.totalKvBytesPerLayer)}`

  const mqaTotalSym = `num_tokens × 2 × head_size × dtype_size`
  const mqaTotalNum = `= ${L} × 2 × ${p.headDim} × ${b} B = ${formatBytes(metrics.mqa.totalKvBytesPerLayer)}`

  const mlaTotalSym = `num_tokens × (kv_lora_rank + qk_rope_head_dim) × dtype_size`
  const mlaTotalNum = `= ${L} × (${p.mlaLatentDim} + ${p.mlaRopeDim}) × ${b} B = ${formatBytes(metrics.mla.totalKvBytesPerLayer)}`

  const csaTotalSym =
    csaTail > 0
      ? `⌊num_tokens / tokens_per_state⌋ × (kv_lora_rank + index_head_dim) × dtype_size + tail_tokens × kv_lora_rank × dtype_size`
      : `⌊num_tokens / tokens_per_state⌋ × (kv_lora_rank + index_head_dim) × dtype_size`
  const csaTotalNum =
    csaTail > 0
      ? `= ⌊${L} / ${r}⌋ × (${p.csaHeadDim} + ${p.csaIndexerDim}) × ${b} + ${csaTail} × ${p.csaHeadDim} × ${b} B = ${formatBytes(metrics.csa.totalKvBytesPerLayer)}`
      : `= ⌊${L} / ${r}⌋ × (${p.csaHeadDim} + ${p.csaIndexerDim}) × ${b} B = ${formatBytes(metrics.csa.totalKvBytesPerLayer)}`

  const csaDecodeSym =
    csaTail > 0
      ? `(index_topk + tail_tokens) × kv_lora_rank × dtype_size + ⌊num_tokens / tokens_per_state⌋ × index_head_dim × dtype_size`
      : `index_topk × kv_lora_rank × dtype_size + ⌊num_tokens / tokens_per_state⌋ × index_head_dim × dtype_size`
  const csaDecodeNum = `= ${csaActive + csaTail} × ${p.csaHeadDim} × ${b} + ${csaCompressed} × ${p.csaIndexerDim} × ${b} B = ${formatBytes(metrics.csa.decodeReadBytesPerLayer)}`

  const kdaSym = `num_heads × head_size² × 4 + 3 × (conv_kernel_size − 1) × num_heads × head_size × 2`
  const kdaNum = `= ${p.qHeads} × ${p.headDim}² × 4 + 3 × (4 − 1) × ${p.qHeads} × ${p.headDim} × 2 B = ${formatBytes(metrics.kda.totalKvBytesPerLayer)}`

  const dtypeTip = `dtype_size = ${b} B（${p.dtype.toUpperCase()}）`
  const mlaTip = `DeepSeek MLA 架构常量：\nkv_lora_rank = ${p.mlaLatentDim}（低秩潜向量维度）\nqk_rope_head_dim = ${p.mlaRopeDim}（解耦 RoPE 维度）\n${dtypeTip}`
  const csaTip = `CSA 架构常量：\nkv_lora_rank = ${p.csaHeadDim}（压缩主头维度）\nindex_head_dim = ${p.csaIndexerDim}（QLI 稀疏索引键维度）\n${dtypeTip}`
  const csa2BaseTip =
    `CSA2（DeepSeek-V4.1）架构常量：\n` +
    `288 B = ${p.csaHeadDim} / 2 B (FP4 主值) + (${p.csaHeadDim} / 16) × 1 B (FP8 scale) = ${csa2Main} B\n` +
    `68 B = ${p.csaIndexerDim} / 2 B (MXFP4 索引) + (${p.csaIndexerDim} / 32) × 1 B (UE8M0 scale) = ${csa2Idx} B\n` +
    `528 B = ${p.csaHeadDim} × 1 B (FP8 SWA) + (${p.csaHeadDim} / 128) × 4 B (FP32 scale) = ${csa2SwaByte} B\n` +
    `sliding_window = min(num_tokens, 4096) = ${csa2SwaLen}`
  const csa2DecodeTip =
    `${csa2BaseTip}\n` +
    `candidate_states = min(⌊num_tokens / tokens_per_state⌋, 4 × index_topk) = min(${csaCompressed}, ${p.csaTopK * 4}) = ${csa2Cand}（QSLI 候选块精排数）`
  const kdaTip =
    `KDA 架构常量（vLLM kda_state_shape）：\n` +
    `× 4：FP32 递推状态矩阵 S_t 每元素 4 B\n` +
    `3 × (conv_kernel_size − 1)：Q/K/V 三路短卷积，conv_kernel_size = 4 保留 3 步历史\n` +
    `× 2：BF16 短卷积缓存每元素 2 B`

  return {
    mha: {
      kvPerTokenSymbolic: `kv_bytes_per_token = 2 × num_heads × head_size × dtype_size`,
      kvPerTokenNumeric: `= 2 × ${p.qHeads} × ${p.headDim} × ${b} B = ${formatExactSmallBytes(metrics.mha.bytesPerTokenPerLayer)}`,
      totalKvSymbolic: mhaTotalSym,
      totalKvNumeric: mhaTotalNum,
      decodeReadSymbolic: mhaTotalSym,
      decodeReadNumeric: mhaTotalNum,
      constantsTooltip: `2 = K 与 V 两个独立缓存张量\n${dtypeTip}`,
      decodeTooltip: `Dense 注意力 Decode 每步需读满全部 ${L} 行 K 与 V\n${dtypeTip}`,
    },
    gqa: {
      kvPerTokenSymbolic: `kv_bytes_per_token = 2 × num_kv_heads × head_size × dtype_size`,
      kvPerTokenNumeric: `= 2 × ${p.gqaKvHeads} × ${p.headDim} × ${b} B = ${formatExactSmallBytes(metrics.gqa.bytesPerTokenPerLayer)}`,
      totalKvSymbolic: gqaTotalSym,
      totalKvNumeric: gqaTotalNum,
      decodeReadSymbolic: gqaTotalSym,
      decodeReadNumeric: gqaTotalNum,
      constantsTooltip: `2 = K 与 V 两个独立缓存张量\n${dtypeTip}`,
      decodeTooltip: `GQA Decode 每步读满全部 ${L} 行 × ${p.gqaKvHeads} 组 K/V\n${dtypeTip}`,
    },
    mqa: {
      kvPerTokenSymbolic: `kv_bytes_per_token = 2 × 1 × head_size × dtype_size`,
      kvPerTokenNumeric: `= 2 × 1 × ${p.headDim} × ${b} B = ${formatExactSmallBytes(metrics.mqa.bytesPerTokenPerLayer)}`,
      totalKvSymbolic: mqaTotalSym,
      totalKvNumeric: mqaTotalNum,
      decodeReadSymbolic: mqaTotalSym,
      decodeReadNumeric: mqaTotalNum,
      constantsTooltip: `num_kv_heads = 1（所有 Q 头共享唯一 1 组 K/V）\n2 = K 与 V 两个独立张量，${dtypeTip}`,
      decodeTooltip: `MQA Decode 每步读满全部 ${L} 行唯一 1 组 K/V\n${dtypeTip}`,
    },
    mla: {
      kvPerTokenSymbolic: `kv_bytes_per_token = (kv_lora_rank + qk_rope_head_dim) × dtype_size`,
      kvPerTokenNumeric: `= (${p.mlaLatentDim} + ${p.mlaRopeDim}) × ${b} B = ${formatExactSmallBytes(metrics.mla.bytesPerTokenPerLayer)}`,
      totalKvSymbolic: mlaTotalSym,
      totalKvNumeric: mlaTotalNum,
      decodeReadSymbolic: mlaTotalSym,
      decodeReadNumeric: mlaTotalNum,
      constantsTooltip: mlaTip,
      decodeTooltip: mlaTip,
    },
    csa: {
      kvPerTokenSymbolic: `kv_bytes_per_token = (kv_lora_rank + index_head_dim) × dtype_size / tokens_per_state`,
      kvPerTokenNumeric: `= (${p.csaHeadDim} + ${p.csaIndexerDim}) × ${b} B / ${r} = ${formatExactSmallBytes(metrics.csa.bytesPerTokenPerLayer)}`,
      totalKvSymbolic: csaTotalSym,
      totalKvNumeric: csaTotalNum,
      decodeReadSymbolic: csaDecodeSym,
      decodeReadNumeric: csaDecodeNum,
      constantsTooltip: csaTip,
      decodeTooltip: `${csaTip}\nDecode 主 KV 仅读 Top-${csaActive} 压缩槽 + ${csaTail} 尾槽，索引键全扫 ${csaCompressed} 槽`,
    },
    csa2: {
      kvPerTokenSymbolic: `kv_bytes_per_token = (⌊num_tokens / tokens_per_state⌋ × (288 + 68) + sliding_window × 528) / num_tokens`,
      kvPerTokenNumeric: `= (${csaCompressed} × (${csa2Main} + ${csa2Idx}) + ${csa2SwaLen} × ${csa2SwaByte}) / ${L} B = ${Math.round(metrics.csa2.bytesPerTokenPerLayer)} B`,
      totalKvSymbolic: `⌊num_tokens / tokens_per_state⌋ × (288 + 68) + sliding_window × 528`,
      totalKvNumeric: `= ⌊${L} / ${r}⌋ × (${csa2Main} + ${csa2Idx}) + ${csa2SwaLen} × ${csa2SwaByte} B = ${formatBytes(metrics.csa2.totalKvBytesPerLayer)}`,
      decodeReadSymbolic: `index_topk × 288 + sliding_window × 528 + candidate_states × 68`,
      decodeReadNumeric: `= ${csaActive} × ${csa2Main} + ${csa2SwaLen} × ${csa2SwaByte} + ${csa2Cand} × ${csa2Idx} B = ${formatBytes(metrics.csa2.decodeReadBytesPerLayer)}`,
      constantsTooltip: csa2BaseTip,
      decodeTooltip: csa2DecodeTip,
    },
    kda: {
      kvPerTokenSymbolic: `state_bytes = ${kdaSym}`,
      kvPerTokenNumeric: kdaNum,
      totalKvSymbolic: kdaSym,
      totalKvNumeric: kdaNum,
      decodeReadSymbolic: kdaSym,
      decodeReadNumeric: kdaNum,
      constantsTooltip: kdaTip,
      decodeTooltip: kdaTip,
    },
  }
}

export function formatRatio(ratio: number): string {
  if (ratio >= 10) return `${ratio.toFixed(1)}×`
  return `${ratio.toFixed(2)}×`
}

export function formatContextLen(tokens: number): string {
  if (tokens >= 1048576 && tokens % 1048576 === 0) return `${tokens / 1048576}M`
  if (tokens >= 1024 && tokens % 1024 === 0) return `${tokens / 1024}K`
  return String(tokens)
}
