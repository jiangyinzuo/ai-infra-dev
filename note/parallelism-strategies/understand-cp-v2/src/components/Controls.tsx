import { backendNotes, dimensions, limits, spSize, type Config, type Model } from '../core/layout.ts'
import { corpusLength, defaultVocabSize, minVocabSize } from '../core/tokens.ts'
import { defaultExample, examples, type Dispatch, type State } from '../state.ts'
import { MarkdownNotes } from './MarkdownNotes.tsx'
import styles from './Controls.module.css'

type NumberKey = Exclude<keyof Config,'model'|'corpus'|'split'|'kvPool'|'layerwise'|'layers'|'sp'|'decodeSP'|'recompute'>
const models: Model[] = ['mla','gqa','mqa','mha']

export function Controls({ state, dispatch, error, explain, children }: {
  state: State; dispatch: Dispatch; error: string; explain: () => void; children: React.ReactNode
}) {
  const c = state.config
  const mla = c.model === 'mla'
  const d = dimensions(c)
  const notice = state.notice || backendNotes(c)
  const change = (changes: Partial<Config>) => dispatch({ type:'configure', changes })
  const field = (id: NumberKey, label: string, title?: string, main = false) => {
    const key = id === 'decodeTP' ? 'tp' : id === 'decodePCP' ? 'pcp' : id === 'decodeDCP' ? 'dcp' : id
    return <label className={main ? styles.field : undefined} title={title}>{label}
      <input id={id} type="number" min={id === 'vocabSize' ? minVocabSize : 1}
        max={id === 'tokens' ? corpusLength(c.corpus) : key === 'interleave' || key === 'decodeInterleave' ? undefined : limits[key]}
        value={Number.isNaN(c[id]) ? '' : c[id]} onChange={e => change({ [id]:e.target.valueAsNumber })}/>
    </label>
  }
  const parallel = (decode: boolean) => {
    const id = decode ? 'decodeSP' : 'sp'
    const label = decode ? 'dLabel' : 'pLabel'
    const tp = decode ? c.decodeTP : c.tp
    const available = tp > 1
    return <div id={decode ? 'dConfig' : undefined} className={decode ? `${styles.parallel} ${styles.decode}` : styles.parallel} role="group" aria-labelledby={label}>
      <b id={label}>{decode ? 'Decode' : c.split ? 'Prefill' : '混部'}</b>
      {field(decode ? 'decodeTP' : 'tp','TP')}
      <label className={styles.spControl} title={available ? 'Sequence Parallelism，复用 tp_group 切分 token 行' : 'SP 需要 TP 大于 1'}>
        <input id={id} type="checkbox" checked={c[id]} disabled={!available} onChange={e => change({ [id]:e.target.checked })}/>
        SP = {spSize(c[id],tp)}
      </label>
      {field(decode ? 'decodePCP' : 'pcp','PCP')}
      {field(decode ? 'decodeDCP' : 'dcp','DCP')}
      {field(decode ? 'decodeInterleave' : 'interleave','interleave size','cp_kv_cache_interleave_size：每个 dcp_rank 连续接收的 token 行数')}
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
        <button id="reset" className="tool" onClick={() => dispatch({ type:'example', name:defaultExample })}>重置</button>
        <button id="explain" className="tool code" disabled={!!error} onClick={explain}>计算公式</button>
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
        {field('tokens','Num Tokens',`取所选文本的前 N 个字或标点，共 ${corpusLength(c.corpus)} 个 token`,true)}
        {field('vocabSize','词表大小',`默认采用 DeepSeek-V3 的 ${defaultVocabSize} 行。修改后重新抽取 ID 并清除手动替换。`,true)}
        <div id="summary" className={styles.summary}>{error ? '调整参数后，分布图将自动更新。' : <>
          <b>{c.split ? `P 端 ${c.tp*c.pcp} 卡 + D 端 ${c.decodeTP*c.decodePCP} 卡` : `同一组 ${c.tp*c.pcp} 卡`}</b><br/>{summary}
        </>}</div>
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
