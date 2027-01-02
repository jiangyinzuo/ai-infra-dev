import { backendNotes, dimensions, limits, spSize, type Config, type Model } from '../../core/layout.ts'
import { corpusLength, defaultVocabSize, minVocabSize } from '../../core/tokens.ts'
import { defaultExample, examples, type Dispatch, type State } from '../../state.ts'
import { clearSavedSession } from '../../features/common/storage.ts'
import { MarkdownNotes } from '../common/MarkdownNotes.tsx'
import cardStyles from './ControlsCards.module.css'
import styles from './Controls.module.css'

type NumberKey = Exclude<keyof Config,'model'|'corpus'|'realKvDtype'|'split'|'kvPool'|'layerwise'|'hisparse'|'hisparseSharedHost'|'layers'|'sp'|'decodeSP'|'recompute'>
const models: Model[] = ['mla','gqa','mqa','mha']

function Frac({
  num,
  den,
  floor = false,
  ceil = false,
}: {
  num: React.ReactNode
  den: React.ReactNode
  floor?: boolean
  ceil?: boolean
}) {
  const body = (
    <span className={cardStyles.frac}>
      <span className={cardStyles.fracNum}>{num}</span>
      <span className={cardStyles.fracDen}>{den}</span>
    </span>
  )
  if (!floor && !ceil) return body
  return (
    <span className={cardStyles.floorWrap}>
      <span className={cardStyles.floorBrace} aria-hidden="true">{ceil ? '⌈' : '⌊'}</span>
      {body}
      <span className={cardStyles.floorBrace} aria-hidden="true">{ceil ? '⌉' : '⌋'}</span>
    </span>
  )
}

export function Controls({ state, dispatch, error, explain, onReset, children }: {
  state: State; dispatch: Dispatch; error: string; explain: () => void; onReset?: () => void; children: React.ReactNode
}) {
  const c = state.config
  const mla = c.model === 'mla'
  const d = dimensions(c)
  const notice = state.notice || backendNotes(c)
  const change = (changes: Partial<Config>) => dispatch({ type:'configure', changes })
  const field = (id: NumberKey, label: React.ReactNode, title?: string, main = false) => {
    const key = id === 'decodeTP' ? 'tp' : id === 'decodePCP' ? 'pcp' : id === 'decodeDCP' ? 'dcp' : id
    const isRangeBound = id === 'reqStartToken' || id === 'reqEndToken'
    const unbounded =
      key === 'interleave' ||
      key === 'decodeInterleave' ||
      key === 'blockSize' ||
      key === 'decodeBlockSize'
    const minVal = id === 'vocabSize' ? minVocabSize : isRangeBound ? 0 : 1
    const maxVal =
      id === 'tokens'
        ? corpusLength(c.corpus)
        : isRangeBound
          ? Math.max(0, Number.isFinite(c.tokens) ? c.tokens : 0)
          : unbounded
            ? undefined
            : limits[key as keyof typeof limits]
    return <label className={main ? styles.field : undefined} title={title}>{label}
      <input id={id} type="number" min={minVal} max={maxVal}
        value={Number.isNaN(c[id]) ? '' : c[id]} onChange={e => change({ [id]:e.target.valueAsNumber })}/>
    </label>
  }
  const parallel = (decode: boolean) => {
    const id = decode ? 'decodeSP' : 'sp'
    const label = decode ? 'dLabel' : 'pLabel'
    const tp = decode ? c.decodeTP : c.tp
    const pcp = decode ? c.decodePCP : c.pcp
    const dcp = decode ? c.decodeDCP : c.dcp
    const blockSize = decode ? c.decodeBlockSize : c.blockSize
    const interleave = decode ? c.decodeInterleave : c.interleave
    const available = tp > 1
    const kvHeads = mla ? 1 : c.kvHeads
    const putStep = !error && tp > 0 && kvHeads > 0 ? Math.max(1, Math.round(tp / kvHeads)) : null
    const kvCopies = putStep !== null && dcp > 0 ? Math.round((pcp * putStep) / dcp) : null
    const dcpGroups = !error && tp > 0 && pcp > 0 && dcp > 0 ? Math.round((pcp * tp) / dcp) : null
    const effBlockDcp = !error && blockSize > 0 && dcp > 0 ? blockSize * dcp : null
    const effBlockNonDcp = !error && blockSize > 0 ? blockSize : null
    const numBlocksDcp = effBlockDcp !== null && c.tokens > 0 ? Math.ceil(c.tokens / effBlockDcp) : null
    const numBlocksNonDcp = effBlockNonDcp !== null && c.tokens > 0 ? Math.ceil(c.tokens / effBlockNonDcp) : null
    const fullDcpNoReplica = !error && Number.isInteger(dcp) && dcp > 1 && dcp === pcp * tp
    const pcpEqDcp = !error && Number.isInteger(pcp) && Number.isInteger(dcp) && pcp > 1 && dcp === pcp && tp > 1
    const cancelPcpDcp = !error && Number.isInteger(pcp) && Number.isInteger(dcp) && pcp > 1 && dcp === pcp
    const dcpKey: NumberKey = decode ? 'decodeDCP' : 'dcp'
    let dcpRuleText = ''
    let dcpOptions: { value: number; label: string }[] | null = null
    if (Number.isInteger(pcp) && Number.isInteger(tp) && tp >= 1) {
      if (pcp > 1) {
        dcpRuleText = 'PCP > 1 时，DCP 只能取 1、PCP、PCP × TP 三选一：'
        dcpOptions = tp === 1
          ? [
              { value: 1, label: '1' },
              { value: pcp, label: `PCP = PCP × TP = ${pcp}` },
            ]
          : [
              { value: 1, label: '1' },
              { value: pcp, label: `PCP = ${pcp}` },
              { value: pcp * tp, label: `PCP × TP = ${pcp * tp}` },
            ]
      } else if (pcp === 1) {
        dcpRuleText = 'PCP = 1（Standalone）时，DCP 可以是 TP 的任意约数（TP % DCP == 0）：'
        const divisors: { value: number; label: string }[] = []
        for (let d = 1; d <= tp; d++) {
          if (tp % d === 0) divisors.push({ value: d, label: String(d) })
        }
        dcpOptions = divisors
      }
    }
    return <div id={decode ? 'dConfig' : undefined} className={decode ? `${styles.parallelGroup} ${styles.decode}` : styles.parallelGroup} role="group" aria-labelledby={label}>
      <div className={styles.parallel}>
        <b id={label}>
          {decode
            ? c.hisparse ? 'Decode · HiSparse' : 'Decode'
            : c.split
              ? c.hisparse
                ? `Prefill · ${c.kvPool ? 'Offload+' : ''}${c.layerwise ? 'Push' : 'Pull'}`
                : 'Prefill'
              : '混部'}
        </b>
        {field(decode ? 'decodeTP' : 'tp','TP')}
        <label className={styles.spControl} title={available ? 'Sequence Parallelism，复用 tp_group 切分 token 行' : 'SP 需要 TP 大于 1'}>
          <input id={id} type="checkbox" checked={c[id]} disabled={!available} onChange={e => change({ [id]:e.target.checked })}/>
          SP = {spSize(c[id],tp)}
        </label>
        {field(decode ? 'decodePCP' : 'pcp','PCP')}
        {field(decode ? 'decodeDCP' : 'dcp','DCP')}
        {field(decode ? 'decodeBlockSize' : 'blockSize','block_size','cache_config.block_size：单张卡 HBM 上 1 个物理 KV 槽能容纳的 token 数；DCP > 1 时须 ≥ cp_kv_cache_interleave_size 且能被其整除')}
        {field(decode ? 'decodeInterleave' : 'interleave','cp_kv_cache_interleave_size','ParallelConfig.cp_kv_cache_interleave_size：连续分给同一 dcp_rank 的 token 条带长度（=1 为 token 级轮询，=block_size 为块级对齐）')}
      </div>
      {putStep !== null && (
        <div className={cardStyles.metricCards}>
          <div className={cardStyles.putStepCard}>
            <div className={cardStyles.cardTop}>
              <span className={cardStyles.cardExpr}>
                <strong className={cardStyles.putStepTitle}>put_step</strong>
                <span className={cardStyles.formulaInline}>
                  = max(1, <Frac num="tp_size" den="num_kv_head" floor />)
                  = max(1, <Frac num={tp} den={kvHeads} floor />)
                </span>
              </span>
              <code className={cardStyles.putStepVal}>= {putStep}</code>
            </div>
            <p className={cardStyles.cardSub}>
              同一 tp_group（同 pcp_rank）内，每个<mark className={cardStyles.termKvHead}>KV head</mark>（头维度）的副本数
              {putStep === 1 && <strong className={cardStyles.noTpDup}>（TP 卡之间没有重复 KV）</strong>}
            </p>
            <p className={cardStyles.cardFootnote}>注：MLA 时 num_kv_head = 1；开 KVPP 时强制为 1</p>
          </div>

          {dcpGroups !== null && (
            <div className={cardStyles.dcpGroupCard}>
              <div className={cardStyles.cardTop}>
                <span className={cardStyles.cardExpr}>
                  <strong className={cardStyles.dcpGroupTitle}>
                    dcp_group 数量（相同 <code>dcp_rank</code> 的卡数）
                  </strong>
                  <span className={cardStyles.formulaInline}>
                    = <Frac num="PCP × TP" den="DCP" />
                    {pcpEqDcp ? (
                      <>
                        =
                        <Frac
                          num={<><del className={cardStyles.cancelTerm}>PCP</del> × <strong className={cardStyles.keptTp}>TP</strong></>}
                          den={<del className={cardStyles.cancelTerm}>DCP</del>}
                        />
                        = <strong className={cardStyles.keptTp}>TP</strong>
                        <em className={cardStyles.caseTag}>PCP = DCP</em>
                      </>
                    ) : fullDcpNoReplica ? (
                      <>
                        =
                        <Frac
                          num={<del className={cardStyles.cancelTerm}>{pcp === 1 ? 'TP' : 'PCP × TP'}</del>}
                          den={<del className={cardStyles.cancelTerm}>DCP</del>}
                        />
                        = <strong className={cardStyles.keptTp}>1</strong>
                        <em className={cardStyles.caseTag}>{pcp === 1 ? 'DCP = TP' : 'DCP = PCP × TP'}</em>
                      </>
                    ) : dcp === 1 ? (
                      <>
                        = <strong className={cardStyles.keptTp}>{pcp === 1 ? 'TP' : 'PCP × TP'}</strong>
                        = {pcp === 1 ? tp : `${pcp} × ${tp}`}
                        <em className={cardStyles.caseTag}>DCP = 1</em>
                      </>
                    ) : pcp === 1 ? (
                      <>
                        = <Frac num="TP" den="DCP" />
                        = <Frac num={tp} den={dcp} />
                        <em className={cardStyles.caseTag}>PCP = 1</em>
                      </>
                    ) : (
                      <>
                        = <Frac num={`${pcp} × ${tp}`} den={dcp} />
                      </>
                    )}
                  </span>
                </span>
                <code className={cardStyles.dcpGroupVal}>= {dcpGroups}</code>
              </div>
              <p className={cardStyles.cardSub}>
                共 {dcpGroups} 个 <code>dcp_group</code>（每组含 DCP = {dcp} 张卡），因此每个 <code>dcp_rank</code> 在本端恰好出现 <b>{dcpGroups}</b> 张卡
                {(mla || c.model === 'mqa') && (
                  <>
                    ；<span className={cardStyles.sameKvSpecial}>
                      {c.model.toUpperCase()} 下 <code>put_step = TP</code>，等于相同<mark className={cardStyles.termKvCache}>KVCache</mark>副本数
                    </span>
                  </>
                )}
              </p>
              {dcp > 1 && (
                <p className={cardStyles.dcpOwnerFormula}>
                  <span className={cardStyles.dcpOwnerBadge}>token 归属</span>
                  <code>(pos // cp_kv_cache_interleave_size) % dcp_size</code>
                  <span>：全局第 <code>pos</code> 个 token 的 KV Cache 存放在哪个 <code>dcp_rank</code> 上</span>
                </p>
              )}
            </div>
          )}

          {kvCopies !== null && (
            <div className={`${cardStyles.copiesCard}${fullDcpNoReplica ? ` ${cardStyles.copiesCardUnique}` : ''}`}>
              <div className={cardStyles.cardTop}>
                <span className={cardStyles.cardExpr}>
                  <strong className={cardStyles.copiesLabel}>
                    每份<mark className={cardStyles.termKvCache}>KVCache</mark>（单 DCP 分片）副本数
                  </strong>
                  <span className={cardStyles.formulaInline}>
                    {cancelPcpDcp ? (
                      <>
                        =
                        <Frac
                          num={<><del className={cardStyles.cancelTerm}>PCP</del> × <strong className={cardStyles.keptPutStep}>put_step</strong></>}
                          den={<del className={cardStyles.cancelTerm}>DCP</del>}
                        />
                        = <strong className={cardStyles.keptPutStep}>put_step</strong>
                        {mla && <> = TP<em className={cardStyles.mlaTag}>MLA</em></>}
                      </>
                    ) : (
                      <>
                        = <Frac num="PCP × put_step" den="DCP" />
                        {mla && <>= <Frac num="PCP × TP" den="DCP" /><em className={cardStyles.mlaTag}>MLA</em></>}
                        = <Frac num={`${pcp} × ${mla ? tp : putStep}`} den={dcp} />
                      </>
                    )}
                  </span>
                </span>
                <code className={cardStyles.copiesVal}>= {kvCopies}</code>
              </div>
              {fullDcpNoReplica && (
                <div className={`${cardStyles.topologyCallout} ${cardStyles.topologyFull}`}>
                  <div className={cardStyles.topologyHead}>
                    <span className={cardStyles.topologyBadge}>
                      当前拓扑 · {pcp > 1 && tp === 1 ? 'DCP = PCP = PCP × TP' : 'DCP = PCP × TP'}
                    </span>
                  </div>
                  <p className={cardStyles.topologyText}>
                    没有冗余副本，每张卡手里的 DCP 分片 / <mark className={cardStyles.termKvCache}>KVCache</mark> 都是独一份。
                  </p>
                </div>
              )}
              {pcpEqDcp && (
                <div className={`${cardStyles.topologyCallout} ${cardStyles.topologyPcpDcp}`}>
                  <div className={cardStyles.topologyHead}>
                    <span className={cardStyles.topologyBadge}>当前拓扑 · DCP = PCP</span>
                    <span className={cardStyles.topologyModeTag}>
                      {mla ? 'MLA' : `${c.model.toUpperCase()} · put_step=${putStep}`}
                    </span>
                    <span className={cardStyles.cancelPill}>
                      约掉 PCP、DCP ⇒ 共 <b>put_step = {putStep}</b> 份相同 KVCache
                    </span>
                  </div>
                  <ul className={cardStyles.topologyList}>
                    {mla ? (
                      <>
                        <li>
                          <span className={cardStyles.topologyAxis}>同 PCP group（跨 TP group）</span>
                          <span>
                            不同 <code>pcp_rank</code> 持有不同的<mark className={cardStyles.termKvCache}>KVCache</mark>（DCP 分片）
                          </span>
                        </li>
                        <li>
                          <span className={cardStyles.topologyAxis}>跨 PCP group（同 TP group）</span>
                          <span>
                            不同 <code>tp_rank</code> 持有相同的<mark className={cardStyles.termKvCache}>KVCache</mark>（共 <strong className={cardStyles.keptPutStep}>put_step = {putStep}</strong> 份相同<mark className={cardStyles.termKvCache}>KVCache</mark>）
                          </span>
                        </li>
                      </>
                    ) : putStep > 1 ? (
                      <>
                        <li>
                          <span className={cardStyles.topologyAxis}>同 PCP group（跨 TP group）</span>
                          <span>
                            不同 <code>pcp_rank</code> 持有不同的<mark className={cardStyles.termKvCache}>KVCache</mark>（DCP 分片）
                          </span>
                        </li>
                        <li>
                          <span className={cardStyles.topologyAxis}>跨 PCP group（同 TP group）</span>
                          <span>
                            共享同一<mark className={cardStyles.termKvHead}>KV head</mark>组（<code>head_or_tp_rank = tp_rank // put_step</code> 相同）的 <strong className={cardStyles.keptPutStep}>put_step = {putStep}</strong> 个 <code>tp_rank</code> 持有相同的<mark className={cardStyles.termKvCache}>KVCache</mark>
                          </span>
                        </li>
                      </>
                    ) : (
                      <>
                        <li>
                          <span className={cardStyles.topologyAxis}>同 PCP group（跨 TP group）</span>
                          <span>
                            不同 <code>pcp_rank</code> 持有不同的<mark className={cardStyles.termKvCache}>KVCache</mark>（DCP 分片）
                          </span>
                        </li>
                        <li>
                          <span className={cardStyles.topologyAxis}>跨 PCP group（同 TP group）</span>
                          <span>
                            <strong className={cardStyles.keptPutStep}>put_step = 1</strong>，各 <code>tp_rank</code> 持有不同的<mark className={cardStyles.termKvHead}>KV head</mark>（无重复<mark className={cardStyles.termKvCache}>KVCache</mark>）
                          </span>
                        </li>
                      </>
                    )}
                  </ul>
                </div>
              )}
              {dcpOptions && (
                <div className={cardStyles.pcpDcpRule}>
                  <span className={cardStyles.ruleBadge}>DCP 取值规则</span>
                  <span>{dcpRuleText}</span>
                  {dcpOptions.map(opt => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`${cardStyles.dcpChoice}${dcp === opt.value ? ` ${cardStyles.dcpChoiceOn}` : ''}`}
                      onClick={() => change({ [dcpKey]: opt.value })}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {effBlockDcp !== null && effBlockNonDcp !== null && numBlocksDcp !== null && numBlocksNonDcp !== null && (
            <div className={cardStyles.blockFormulaCard}>
              <div className={cardStyles.blockFormulaRow}>
                <span className={cardStyles.cardExpr}>
                  <strong className={cardStyles.blockFormulaTitle}>effective_block_size</strong>
                  <span className={cardStyles.formulaInline}>
                    {dcp > 1 ? (
                      <>
                        = block_size × dcp_size = {blockSize} × {dcp}
                        <em className={cardStyles.caseTag}>1 个 Logical Block（dcp_sharded=True）</em>
                      </>
                    ) : (
                      <>
                        = block_size = {blockSize}
                        <em className={cardStyles.caseTag}>1 个 Logical Block = Physical Block（DCP=1）</em>
                      </>
                    )}
                  </span>
                </span>
                <code className={cardStyles.blockFormulaVal}>= {effBlockDcp} tokens</code>
              </div>
              <div className={cardStyles.blockFormulaRow}>
                <span className={cardStyles.cardExpr}>
                  <strong className={cardStyles.blockFormulaTitle}>num_blocks</strong>
                  <span className={cardStyles.formulaInline}>
                    = <Frac num="num_tokens" den="effective_block_size" ceil />
                    = <Frac num={c.tokens} den={effBlockDcp} ceil />
                  </span>
                </span>
                <code className={cardStyles.blockFormulaVal}>= {numBlocksDcp} 块</code>
              </div>
              {dcp > 1 && (
                <p className={cardStyles.cardSub}>
                  单卡 <b>Physical Block</b> 大小 = <code>block_size = {blockSize} tokens</code>（即 1 个 Logical Block 的单个 <code>dcp_rank</code> 分片）；非 DCP 组（<code>dcp_sharded=False</code>，如 Draft / Mamba）：
                  <code>effective_block_size = block_size = {effBlockNonDcp}</code>，
                  <code>num_blocks = ⌈{c.tokens} / {effBlockNonDcp}⌉ = {numBlocksNonDcp} 块</code>
                </p>
              )}
              <p className={cardStyles.cardFootnote}>
                {dcp > 1 ? (
                  <>
                    约束（DCP &gt; 1）：<code>block_size ({blockSize}) ≥ cp_kv_cache_interleave_size ({interleave})</code> 且整除
                    {blockSize === interleave
                      ? '（当前块级对齐，单物理块 = 1 条带）'
                      : `（单物理块含 ${blockSize / interleave} 条带）`}
                  </>
                ) : (
                  <>
                    DCP = 1 时不按 DCP 交错切分序列（<code>cp_kv_cache_interleave_size</code> 不生效），每块直接存放连续 <code>block_size = {blockSize}</code> 个 token。
                  </>
                )}
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  }
  const summary = mla ? 'MLA · 共享潜向量' : c.model === 'mha' ? 'MHA · 普通多头，每个 Q 头独享一组 K/V' :
    `${c.model.toUpperCase()} · 每 ${c.qHeads / c.kvHeads} 个 Q 头共享一组 K/V`
  return <>
    <header>
      <div className="identity"><h1>QKV 与权重分布</h1><span className="subtitle">TP / SP / PCP / DCP</span></div>
      <div className="tools">
        {children}
        <select id="example" aria-label="载入示例" value={state.example}
          onChange={e => { if (e.target.value) dispatch({ type:'example', name:e.target.value }) }}>
          <option value="">选择示例</option>
          {Object.entries(examples).map(([key,x]) => <option key={key} value={key}>{x.title}</option>)}
        </select>
        <button type="button" id="reset" className="tool" onClick={() => { clearSavedSession(); onReset?.(); dispatch({ type:'example', name:defaultExample }) }}>重置</button>
        <button type="button" id="explain" className="tool code" disabled={!!error} onClick={explain}>计算公式</button>
      </div>
    </header>
    <form id="controls" className={styles.form} autoComplete="off" noValidate onSubmit={e => e.preventDefault()}>
      <div className={styles.main}>
        <div className={styles.field}><span>部署方式</span><div className={styles.switch}>
          {[true,false].map(split => <label key={String(split)}>
            <input name="deployment" type="radio" value={split ? 'split' : 'same'} checked={c.split === split}
              onChange={() => change({ split })}/><span>{split ? 'P/D 分离' : '混部'}</span></label>)}
        </div></div>
        <div className={styles.field}><span>注意力</span><div className={styles.switch} role="radiogroup" aria-label="注意力类型">
          {models.map(model => <label key={model}>
            <input name="model" type="radio" value={model} checked={c.model === model} onChange={() => change({ model })}/>
            <span>{model === 'mha' ? 'MHA 普通多头' : model.toUpperCase()}</span></label>)}
        </div></div>
        {field('qHeads','Q heads',undefined,true)}
        {field('kvHeads','KV heads','MLA 用 1 条共享潜向量。修改头数时自动识别 GQA、MQA 或 MHA。',true)}
        {field('vocabSize','词表大小',`默认采用 DeepSeek-V3 的 ${defaultVocabSize} 行。修改后重新抽取 ID 并清除手动替换。`,true)}
        <div id="summary" className={styles.summary}>{error ? '调整参数后，分布图将自动更新。' : <>
          <b>{c.split ? `P 端 ${c.tp*c.pcp} 卡 + D 端 ${c.decodeTP*c.decodePCP} 卡` : `同一组 ${c.tp*c.pcp} 卡`}</b><br/>{summary}
        </>}</div>
      </div>
      <div className={styles.tokenRangeRow} role="group" aria-label="序列长度与请求区间">
        <div className={styles.tokenInputs}>
          {field('tokens','Num Tokens',`取所选文本的前 N 个字或标点，共 ${corpusLength(c.corpus)} 个 token`,true)}
          {field('reqStartToken',<code>req.start_token</code>,'本次请求起始 token（含）；[0, req.start_token) 视为前置已缓存 / 前序 chunk 已就绪，跳过重算与重传',true)}
          {field('reqEndToken',<code>req.end_token</code>,'本次请求结束 token（不含）；[req.start_token, req.end_token) 为本轮传输区间，[req.end_token, Num Tokens) 留待后续 chunk 或 D 端处理',true)}
          {!error && (
            <div className={styles.rangeSpan} title="半开区间 [req.start_token, req.end_token)">
              <span>当前区间</span>
              <code>[{c.reqStartToken}, {c.reqEndToken})</code>
              <small>{Math.max(0, c.reqEndToken - c.reqStartToken)} tokens</small>
            </div>
          )}
        </div>
        <div className={styles.rangeHint} aria-label="影响 req.start_token 与 req.end_token 的因素">
          <span className={styles.rangeHintTitle}>影响因素</span>
          <ul className={styles.rangeHintList}>
            <li>chunked prefill</li>
            <li>prefix cache 命中</li>
            <li>尾部截断</li>
          </ul>
        </div>
      </div>
      <div className={styles.settings}>{parallel(false)}{c.split && parallel(true)}</div>
      <div id="dimensions" className={styles.dimensions} role="group" aria-labelledby="dim-label">
        <div className={styles.parallel}>
          <b id="dim-label">矩阵维度</b>
          {field('hidden','Hidden size')}
          {mla ? <>{field('qRank','Q 压缩维度')}{field('kvRank','KV 压缩维度')}{field('nope','QK NoPE')}{field('rope','QK RoPE')}</> : field('headDim','QK 每头维度')}
          {field('valueDim','V 每头维度')}
          {mla && !error && <span id="dim-summary" className={styles.dimSummary}>Q/K 每头 {d.key}</span>}
        </div>
        {mla && <p id="dim-source">Q 压缩维度是 W<sub>QA</sub> 的列数和 W<sub>QB</sub> 的行数。KV 压缩维度是 C 的宽度和 W<sub>KVB</sub> 的行数。</p>}
      </div>
      <div id="caution" className={styles.status} hidden={!notice || !!error} role="status">{notice}</div>
      <div id="error" className={styles.status} hidden={!error} role="alert">{error}</div>
      <MarkdownNotes chapter="controls" embedded className={styles.notes}/>
    </form>
  </>
}
