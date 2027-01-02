import * as L from '../../core/layout.ts'
import type { Stage, Rank } from '../../core/layout.ts'
import { sequenceLayout } from '../../features/parallelism/sequence.ts'
import { embeddingOwner, vocabShard } from '../../features/parallelism/embedding.ts'
import { corpusTokens, defaultVocabSize, minVocabSize } from '../../core/tokens.ts'
import embeddingSource from '../../features/parallelism/embedding.ts?raw'
import type { State } from '../../state.ts'
import layoutSource from '../../core/layout.ts?raw'
import sequenceSource from '../../features/parallelism/sequence.ts?raw'
import attentionSource from '../../features/parallelism/attention.ts?raw'
import tensorSource from '../../core/tensor.ts?raw'
import tokensSource from '../../core/tokens.ts?raw'
import transferSource from '../../features/parallelism/transfer.ts?raw'
import { intervalText, ownerText, rangeText, rowLabel } from '../../format.ts'
import { decodeDescription, groupDescription } from './Weights.tsx'
import { MathFormula, tex } from '../common/MathFormula.tsx'

function planExplanation(stage: Stage) {
  const { pcp, dcp, tokens } = stage
  const plan = L.prefillPlan(tokens, pcp, dcp)
  if (plan.kind === 'all') return 'pcp_size = 1，本轮由同一 tp_group 处理所有位置。'
  if (plan.kind === 'replicate') return `短请求触发复制。Prefill 实算长度 ${tokens} 小于 3 × pcp_size 且不等于 2 × pcp_size，每个 pcp_rank 都计算这 ${tokens} 个位置。`
  if (plan.kind === 'balance') return '等宽切分会留下空尾块。本轮保留等宽头块，剩余行均分为尾块，再倒序配对。'
  return `按 ${2 * pcp} 个 chunk 做首尾配对。pcp_rank = p 选 chunk p 和 ${2 * pcp - 1} − p，去掉超出实际长度的部分。`
}


export function Notes({ stages }: { stages: Stage[] }) {
  const config = stages[0]
  const note = config.model === 'mla'
    ? 'MLA 采用带 Q 低秩投影的 DeepSeek 式结构。各 Q 头共享压缩向量，因此每个 TP rank 都保留完整的 A 投影权重。B 投影的输出按头划分，每个 TP rank 只保留本地 Q 头对应的列。'
    : 'MHA 的每个 Q 头独享一组 K/V，GQA 的每组 Q 头共享一组 K/V，MQA 的所有 Q 头共享一组 K/V。K 和 V 的头分组、位置和权重切分相同，故共用一行色带。'

  return <details className="notes" id="notes">
    <summary>图的假设与计算依据</summary>
    <div id="assumptions">
    <p>单个自回归请求，DP = PP = 1。原始 prompt 共 {config.plan.prompt} 个 token。Prefill 计算 {config.plan.prefill} 个位置。位置 {config.plan.prompt} 用示例文本的下一个字模拟首个生成 token，未实际运行采样。忽略本地前缀命中。</p>
    {config.plan.mode !== 'ignore' && <p>参考 vLLM 的 <code>Scheduler._update_waiting_for_remote_kv</code> 和 vLLM-Ascend 的 <code>MooncakeBaseConnectorScheduler.on_new_request</code>。
      D 首步从位置 {config.plan.prefix} 开始计算，获得采样所需的 logits。普通注意力的 KVCache 按位置复用，实际搬运的物理块可能包含额外行。
      {config.plan.mode === 'linear' && '线性注意力采用含递归状态组的混合模型示意。只展示递归状态的逻辑交接，逐卡矩阵对应普通注意力层。单 token 请求不截短。'}</p>}
    <p>{planExplanation(stages[0])} 计算某个 token 和保存其 KVCache 的卡可能不同。pcp_group 同步写入 KVCache 所需的数据。</p>
    <p>{note} 矩阵按 Y = XW 记号画，W_O 按输入的 Q 头切行。相同 tp_rank 的不同 pcp_rank 持有相同注意力投影权重。图中不含可选的 Q 权重复制与 PCP 输出投影切分，也不展开 MLP 和 LM Head。</p>
    <p>词表大小默认为 <a href="https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json">DeepSeek-V3 的 vocab_size</a>（{defaultVocabSize}）。每字或标点算一个 token。当前文本的 {new Set(corpusTokens(config.corpus)).size} 个不同字符以及结尾的 ↵，从两段文本共享的 {minVocabSize} 个字符映射到不同 ID。映射使用固定种子的伪随机数，在整个词表范围内均匀抽样。默认 TP 2 · PCP 2 时，两段文本前 16 个 token 都命中四个 P 端 vocab shard。这里用模拟 ID 演示查表，未加载真实分词器。换行仅用于排版，读完整段后用 ↵ 模拟下一步。</p>
    <p>修改 Token ID 只替换当前位置，□ 代表未分配给示例文本字符的词条。修改词表大小会重新抽样并清除手动替换。切换示例文本会重置手动替换，但两段文本的相同字符仍有相同的固定 ID。改句长、TP 或 PCP 会保留当前映射。</p>
    <p>词嵌入参考 Ascend 的 <code>ops/vocab_parallel_embedding.py</code>。示例未启用新增词条和独立的 embedding TP。PCP 大于 1 时采用默认的 <code>PCP_X_TP</code>，否则按 TP 切词表。P、D 各自查表。</p>
    <p>图中按单请求补到 pcp_group 内最大行数，归约后只追踪有效行。实际缓冲区可包含更多填充。浅灰零向量来自词表范围掩码，填充行用灰蓝色单独标记。ID 0 是合法词条。</p>
    <p>投影行表示本地逻辑计算，KVCache 行表示持久保留的历史。临时 AllGather、分块读取和归约缓冲区未计入。interleave size（<code>cp_kv_cache_interleave_size</code>）的单位是 token。使用真实块表时需满足对应后端的块对齐要求。</p>
    <p>分离时 P 和 D 独立编号，使用各自的模型权重和 KVCache。混部沿用同一套卡和 KVCache。D 端绿色格内的 P 卡号按普通 Mooncake 的单请求主 KV 路径推演。MLA 的 Push 按接收卡选择 P 端副本，Pull 按请求顺序轮换副本，这里取本批第一个请求。只有两种模式选中的来源卡有差异时，才显示切换选项。图按逻辑行标注来源，不校验物理块对齐，未展开 HiSparse 共享 Host 池、Indexer 和外部卸载。</p>
    <p>默认使用稠密因果注意力、单 token Decode 和常规 TP 行并行输出投影。通信按逻辑数据流展示，SP 图只补齐单个请求所需的 TP 行，忽略批处理、图捕获和后端额外填充。其他模型和算子融合路径的通信边界可能不同。</p>
    <p>规则依据为本地 vLLM 9d86a6a392 的 <code>parallel_state.py</code>、<code>QKVParallelLinear</code>、<code>deepseek_v2.py</code> 及 vLLM-Ascend 2b915ffc9 的 <code>worker/v2/pcp_manager.py</code>、<code>compute_slot_mappings.py</code>、<code>attention/mla_v1.py</code>、<code>attention/context_parallel/mla_cp.py</code>、<code>context_parallel/common_cp.py</code> 和 <code>ops/triton/dcp/dcp_a2a.py</code>。图采用 dcp_group 内 KV 头一致的等宽布局，后端支持范围还取决于模型和设备。</p>
    <p>SP 参考 <code>DeepseekV2DecoderLayer.forward</code> 和 Ascend 的 <code>patch_deepseek_v2.py</code>。假定前一层输出和本层 MoE 输入都沿 token 切分。首次进入 SP 层时，若输入已复制，可直接做投影并在输出处首次切分。离开 SP 时需恢复完整行。</p>
    <p>vLLM 的 <code>fused_moe/layer.py</code> 在 <code>make_parallel_config</code> 中设置 SP 大小。Ascend 的这条 MoE 路径还依赖 FlashComm1、EP 和支持的通信后端，见 <code>patch_parallel_config.py</code>。其他注意力示例按相同通信原理推演。</p>
    </div>
  </details>
}

// 从同一个 TypeScript 文件读取顶层函数，压缩构建后仍能查阅原始公式。
function formulaSource(...names: (keyof typeof L | 'promptPlan' | 'dcpCoordinate' | 'projectionWeights')[]) {
  const code = names.map(name => {
    const match = new RegExp(`^(?:export )?function ${name}\\(`, 'm').exec(layoutSource)
    const start = match ? match.index : -1
    return start >= 0 ? layoutSource.slice(start, layoutSource.indexOf('\n}', start) + 2) : ''
  })
  return <details><summary>{names.map(n => n+'()').join(' · ')}</summary><pre><code>{code.join('\n\n')}</code></pre></details>
}

function formula(label: string, expression: string) {
  return <div className="formula">{label}<MathFormula expression={expression}/></div>
}

function cacheEquations(stage: Stage, trace: ReturnType<typeof L.trace>, token: number) {
  const { dcp, interleave, side, model } = stage
  if (!trace.cacheRanks.count) return <p>P 端不计算位置 {token}。选择 D 端的卡可查看该行。</p>
  const { stripe, shard, local } = trace.position
  const kv = model === 'mla' ? '共享潜向量' : 'KV 头 ' + trace.kvHead
  return <>
    <p>位置 x = {token}，interleave size = {interleave} 行，在 dcp_size = {dcp} 个 dcp_rank 间轮转。编号从 0 开始。</p>
    {formula('interleave chunk 编号', tex`g = \left\lfloor\frac{x}{\text{interleave size}}\right\rfloor = \left\lfloor\frac{${token}}{${interleave}}\right\rfloor = ${stripe}`)}
    {formula('目标 dcp_rank（dcp_group.rank_in_group）', tex`r = g \bmod \mathrm{DCP} = ${stripe} \bmod ${dcp} = ${shard}`)}
    {formula('本地逻辑行号（local index）', tex`\begin{aligned}
      \ell &= \left\lfloor\frac{g}{\mathrm{DCP}}\right\rfloor \times \text{interleave size} + (x \bmod \text{interleave size}) \\
           &= \left\lfloor\frac{${stripe}}{${dcp}}\right\rfloor \times ${interleave} + (${token} \bmod ${interleave}) = ${local}
    \end{aligned}`)}
    <p>位置 {token} 的 {kv} 保存在 <b>{ownerText(trace.cacheRanks, side)}</b>，本地逻辑行号为 <b>{local}</b>。定位物理地址还需查块表。</p>
  </>
}

export function Proof({ stages, stage, rank, state, close }: {
  stages:Stage[]; stage:Stage; rank:Rank; state:State; close:()=>void
}) {
  const { token,head,config:{vocabSize} } = state
  const { tp, pcp, dcp, side, qHeads, kvHeads, tokens } = stage
  const trace = L.trace(stage, token, head)
  const h = rank.q[1] - rank.q[0]
  const qOwners = L.headOwners(head, qHeads, tp)
  const rep = L.kvCopiesInTP(stage)
  const source = stages[0]
  const plan = L.prefillPlan(source.tokens, source.pcp, source.dcp)
  const rankLabel = side + rank.id
  const pcpResult = token >= source.tokens ? '当前选中 Decode 计算的位置。' :
    '位置 ' + token + ' 的 Prefill 计算归 pcp_rank ' + rangeText(L.prefillOwners(source.tokens, source.pcp, source.dcp, token)) + '。'
  const weightNote = stage.model === 'mla'
    ? '共享潜向量的 A 投影在所有卡上都有。每个 tp_rank 按自己的 Q 头保留 B 投影及对应输出投影。'
    : tp > kvHeads
      ? `每个 KV 头的权重复制给 ${rep} 个相邻 tp_rank。`
      : `每卡有 ${rank.kv[1] - rank.kv[0]} 组 K/V 投影头。当前卡持有 KV 头 ${rangeText(rank.kv)}。`
  const dcpRule = dcp === 1 ? '每张卡独占一个 dcp_group，dcp_rank 都是 0。' :
    pcp === 1 ? 'dcp_group 由连续的 tp_rank 组成，dcp_rank = tp_rank mod dcp_size。' :
      dcp === pcp ? '同一 tp_rank 的卡组成 dcp_group，dcp_rank = pcp_rank。' :
        '本端所有卡组成一个 dcp_group，dcp_rank 按 rank 从小到大排列。'
  const ownerSide = L.inputStage(stages,token)
  const projected = stage === ownerSide ? trace : L.trace(ownerSide, token, head)
  const subtitle = `当前选中 ${rankLabel}，追踪位置 ${token} 的 Q 头 ${head}。展开函数名可查看图中使用的计算源码。`
  const id = state.input.ids[token]
  const owner = embeddingOwner(ownerSide,id)
  const shard = vocabShard(ownerSide,owner.p,owner.t)
  const count = ownerSide.tp * ownerSide.pcp

  const sp = sequenceLayout(stage, rank, side === 'D' || (side === 'R' && token === tokens))
  return <dialog id="math" aria-labelledby="math-heading" ref={el => { if (el && !el.open) el.showModal() }}
    onClose={close} onClick={e => { if (e.target === e.currentTarget) close() }}>
    <div className="dialog-top"><h2 id="math-heading">计算公式</h2><button type="button" id="close" aria-label="关闭" onClick={close}>×</button></div>
    <div id="proof">
    <p>{subtitle}</p>
    <h3>1　物理卡与 dcp_group</h3>
    {formula('本端卡数', tex`\mathrm{TP} \times \mathrm{PCP} = ${tp} \times ${pcp} = ${tp * pcp}`)}
    {formula('本卡的 pcp_rank = p，tp_rank = t', tex`\mathrm{rank} = p \times \mathrm{TP} + t = ${rank.p} \times ${tp} + ${rank.t} = ${rank.id}`)}
    <p>{dcpRule} {rankLabel} 在 dcp_group {rank.group}，dcp_rank = {rank.shard}。{groupDescription(stage, rank)}</p>
    {formulaSource('rankId', 'dcpCoordinate', 'dcpMembers', 'attentionGroups')}
    <h3>2　TP 选头和权重</h3>
    {formula('每卡的 Q 头数', tex`h = \frac{H_Q}{\mathrm{TP}} = \frac{${qHeads}}{${tp}} = ${h}`)}
    {formula('本卡的 Q 头区间，含左端点，不含右端点', tex`[t h, (t+1)h) = [${rank.t} \times ${h}, ${rank.t + 1} \times ${h}) = ${intervalText(rank.q)}`)}
    <p>Q 头 {head} 属于 tp_rank {qOwners[0]}。{weightNote}</p>
    {stage.model === 'mla' ? '' : formula('所选 Q 头对应 KV 头', tex`k = \left\lfloor\frac{q}{H_Q/H_{KV}}\right\rfloor =
      \left\lfloor\frac{${head}}{${qHeads}/${kvHeads}}\right\rfloor = ${trace.kvHead}`)}
    {stage.model !== 'mla' && rep > 1 ? formula('本卡持有的 KV 头，每个头在 tp_group 内有 R 份',
      tex`\left\lfloor\frac{t}{R}\right\rfloor = \left\lfloor\frac{${rank.t}}{${rep}}\right\rfloor = ${rank.kv[0]}`) : ''}
    <p>用 Y = XW 表示投影时，输出头按列切，W<sub>O</sub> 的输入头按行切。本卡矩阵的维度由 weightShapes() 计算。</p>
    {formulaSource('headRange', 'kvHeadForQuery', 'dimensions', 'weightShapes', 'projectionWeights')}
    <h3>3　Prefill 把 token 分给 PCP</h3>
    {source.side === 'P' && <>
      {formula('原始 prompt 长度、P 实算长度、D 复用长度',tex`N=${source.plan.prompt},\qquad N_P=${source.plan.truncated ? 'N-1' : 'N'}=${source.tokens},\qquad L_D=${source.plan.mode === 'ignore' ? 'N' : 'N-1'}=${source.plan.prefix}`)}
      {source.plan.mode === 'linear' && (source.plan.truncated
        ? formula('递归状态的下标表示已处理的 token 数，输入位置从 0 开始',tex`S_{${source.plan.prompt}}=F(S_{${source.plan.prefix}},x_{${source.plan.last}})`)
        : <p>单 token 请求不截短 P 输入，D 首步的有效前缀长度为 0。</p>)}
      {formulaSource('promptPlan','stepAt','inputStage')}
    </>}
    <p>本轮 Prefill 实算 {source.tokens} 个 token。{planExplanation(source)}</p>
    {source.pcp > 1 ? formula('Prefill 端的候选块宽', tex`w = \left\lceil\frac{N_P}{2 \times \mathrm{PCP}}\right\rceil
      = \left\lceil\frac{${source.tokens}}{2 \times ${source.pcp}}\right\rceil = ${plan.width}`) : ''}
    <p>{pcpResult} {rankLabel} 的 Prefill 区间为 {rank.ranges.map(intervalText).join(' ∪ ') || '∅'}。</p>
    <p>追踪位置在 {ownerSide.side} 端的 Q 由 {ownerText(projected.qRanks, ownerSide.side)} 计算，KV 由 {ownerText(projected.kvRanks, ownerSide.side)} 投影。</p>
    {formulaSource('prefillPlan', 'prefillRanges')}
    <div id="vocab-proof">
      <h3>词表行和 token 位置的归属</h3>
      <p>位置 {token} 的 Token ID 为 {id}，由 {ownerSide.side} 端查表。词表按 tp_rank (t) 排列，同一 t 内按 pcp_rank (p) 排列。vocab shard index 与物理 rank 的计算顺序不同。</p>
      {formula('词表补齐至 a 的整数倍，每个 vocab shard 占 b 行',tex`a=\operatorname{lcm}(64,${count})=${shard.alignment},\quad b=\frac{\lceil ${vocabSize}/a\rceil a}{${count}}=\frac{${shard.padded}}{${count}}=${shard.width}`)}
      {formula('由 ID 求 vocab shard index 与 local index',tex`s=\left\lfloor\frac{${id}}{${shard.width}}\right\rfloor=${shard.index},\quad j=${id}\bmod ${shard.width}=${owner.local}`)}
      {formula('由 vocab shard index 求 pcp_rank / tp_rank',tex`p=s\bmod ${ownerSide.pcp}=${owner.p},\quad t=\left\lfloor s/${ownerSide.pcp}\right\rfloor=${owner.t},\quad p\cdot ${ownerSide.tp}+t=${owner.rank}`)}
      <p>只有 {ownerSide.side}{owner.rank} 命中这一行。其余 vocab shard 贡献零。按相同位置求和，就能还原完整的 E[{id}, :]。改变 ID 不会改变该位置的 PCP 分工和 KVCache 槽位。</p>
    </div>
    <h3>4　DCP 如何定位一行 KV</h3>
    {cacheEquations(stage, trace, token)}
    {formula('本端每个位置、每个 KV 头的副本数' + (stage.model === 'mla' ? '，MLA 按一个共享头计算' : ''),
      tex`\max\left(1,\frac{\mathrm{TP}}{H_{KV}}\right) \times \frac{\mathrm{PCP}}{\mathrm{DCP}}
        = ${rep} \times \frac{${pcp}}{${dcp}} = ${L.copiesPerKV(stage)}`)}
    <p>{rankLabel} {side === 'D' ? '在处理位置 '+tokens+' 前' : '在 Prefill 完成后'}保存 {rank.cached} 行历史 KV。</p>
    {formulaSource('cachePosition', 'cacheRows', 'kvCopiesInTP', 'copiesPerKV')}
    <h3>5　Decode 计算</h3>
    <p>{decodeDescription(stage, rank)}{stage.side !== 'P' && stage.pcp > 1 && stage.dcp === 1 ? '批内请求通常轮转分给不同 pcp_rank，此处只画第一个请求。' : ''}</p>
    {formulaSource('projectsNext', 'decodeAttentionHeads', 'shardRanges', 'trace')}

    {stage.sp && <>
      <h3>6　SP 按 tp_rank 分配层间行</h3>
      <p>开启时 sp_size = tp_size = {tp}，关闭时 sp_size = 1。当前{side === 'D' || (side === 'R' && token === tokens) ? ' Decode' : ' Prefill'} 本地行序为 {rowLabel(sp.tokens)}。b 是每卡含填充的行数，t 是本卡 tp_rank。</p>
      {formula('每卡 SP shard 宽度',tex`b = \left\lceil\frac{${sp.tokens.length}}{${tp}}\right\rceil = ${sp.width}`)}
      <p>从本地行号 t × b 开始取 b 行。{rankLabel} 持有位置 {rowLabel(sp.local.valid)}，填充 {sp.width-sp.local.valid.length} 行。AllGather 后去掉填充，ReduceScatter 前补齐。</p>
      {formulaSource('spSize')}
      <details><summary>sequenceLayout()</summary><pre><code>{sequenceSource}</code></pre></details>
    </>}
    <h3>完整计算源码</h3>
    {Object.entries({ 'layout.ts':layoutSource, 'embedding.ts':embeddingSource, 'tokens.ts':tokensSource, 'transfer.ts':transferSource, 'tensor.ts':tensorSource, 'attention.ts':attentionSource, 'sequence.ts':sequenceSource })
      .map(([file,source]) => <details key={file}><summary>{file}</summary><pre><code>{source}</code></pre></details>)}
    </div>
  </dialog>
}
