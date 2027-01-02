import { useEffect, useReducer, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { inputStage, rankLayout, stages, stepAt, validate } from './core/layout.ts'
import { update, type Dispatch, type State } from './state.ts'
import {
  loadInitialPage,
  loadInitialState,
  loadSavedChapters,
  parsePageHash,
  saveActivePage,
  saveChapters,
  saveState,
  type AppPage,
} from './features/common/storage.ts'
import { SiteNav } from './components/common/SiteNav.tsx'
import { HiSparsePage } from './components/hisparse/HiSparsePage.tsx'
import { ModelArchitecturePage } from './components/model-arch/ModelArchitecturePage.tsx'
import { SparseAttentionPage } from './components/model-arch/SparseAttentionPage.tsx'
import { KvManagerPage } from './components/kv-manager/KvManagerPage.tsx'
import { Controls } from './components/parallelism/Controls.tsx'
import { allChapters, ChapterMenu } from './components/parallelism/ChapterMenu.tsx'
import { Follow, Ranks } from './components/parallelism/Ranks.tsx'
import { TokenEmbedding } from './components/parallelism/TokenEmbedding.tsx'
import { Weights } from './components/parallelism/Weights.tsx'
import { Attention } from './components/parallelism/Attention.tsx'
import { MatrixViewer } from './components/parallelism/Matrix.tsx'
import { Proof, Notes } from './components/parallelism/Formulas.tsx'
import { MarkdownNotes } from './components/common/MarkdownNotes.tsx'
import { KvPoolDetail } from './components/parallelism/KvPoolDetail.tsx'
import { DcpStripeBoundsDetail } from './components/parallelism/DcpStripeBoundsDetail.tsx'
import './styles/tokens.css'
import './style.css'

function ParallelismPage({ state, dispatch }: { state: State; dispatch: Dispatch }) {
  const [showProof, setProof] = useState(false)
  const [shown, setShown] = useState(() => loadSavedChapters(allChapters))
  const [resetNonce, setResetNonce] = useState(0)
  useEffect(() => { saveChapters(shown, allChapters) }, [shown])
  const { config, focus, token } = state
  const error = validate(config)
  const controls = <Controls state={state} dispatch={dispatch} error={error} explain={() => setProof(true)}
    onReset={() => { setShown(allChapters); setResetNonce(n => n + 1) }}>
    <ChapterMenu shown={shown} change={setShown}/>
  </Controls>
  if (error) return <>{controls}</>

  const sides = stages(config)
  const stage = stepAt(sides.find(s => s.side === focus.side)!, token)
  const rank = rankLayout(stage, focus.id)
  const props = { stages: sides, stage, rank, state, dispatch }
  return <>
    {controls}
    <MatrixViewer>
      <div id="visual">
        <Follow {...props} pickRank={!shown.includes('ranks') && (shown.includes('weights') || shown.includes('attention'))}/>
        {shown.includes('ranks') && <Ranks key={resetNonce} {...props}/>}
        {shown.includes('dcpBounds') && <DcpStripeBoundsDetail stages={sides} state={state} dispatch={dispatch}/>}
        {shown.includes('kvPool') && (!config.kvPool || !shown.includes('ranks')) && <KvPoolDetail stages={sides} state={state} dispatch={dispatch}/>}
        {shown.includes('studyNotes') && <MarkdownNotes/>}
        {shown.includes('embedding') && <TokenEmbedding s={inputStage(sides, token)} state={state} dispatch={dispatch}/>}
        {shown.includes('weights') && <Weights stage={stage} rank={rank}/>}
        {shown.includes('attention') && <Attention {...props}/>}
        {shown.includes('notes') && <Notes stages={sides}/>}
        {!shown.length && <p className="no-chapters">当前未勾选章节。请在页眉的「显示章节」中选择要查看的内容。</p>}
      </div>
    </MatrixViewer>
    {showProof && <Proof {...props} close={() => setProof(false)}/>}
  </>
}

function App() {
  const [state, dispatch] = useReducer(update, undefined, loadInitialState)
  const [page, setPage] = useState<AppPage>(loadInitialPage)

  useEffect(() => { saveState(state) }, [state])
  useEffect(() => { saveActivePage(page) }, [page])

  useEffect(() => {
    const onHashChange = () => {
      const parsed = parsePageHash(window.location.hash)
      if (parsed) setPage(parsed)
    }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  return <>
    <SiteNav page={page} onChange={setPage}/>
    <main>
      {page === 'hisparse'
        ? <HiSparsePage state={state} dispatch={dispatch}/>
        : page === 'architecture-main'
          ? <ModelArchitecturePage state={state} dispatch={dispatch}/>
          : page === 'architecture-sparse'
            ? <SparseAttentionPage state={state} dispatch={dispatch}/>
            : page === 'kvcache-manager'
              ? <KvManagerPage state={state} dispatch={dispatch}/>
              : <ParallelismPage state={state} dispatch={dispatch}/>}
    </main>
  </>
}

createRoot(document.getElementById('app')!).render(<App/>)
