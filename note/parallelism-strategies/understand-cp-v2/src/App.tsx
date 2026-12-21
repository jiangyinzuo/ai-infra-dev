import { useReducer, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { inputStage, rankLayout, stages, stepAt, validate } from './core/layout.ts'
import { defaultExample, preset, update } from './state.ts'
import { Controls } from './components/Controls.tsx'
import { allChapters, ChapterMenu } from './components/ChapterMenu.tsx'
import { Follow, Ranks } from './components/Ranks.tsx'
import { TokenEmbedding } from './components/TokenEmbedding.tsx'
import { Weights } from './components/Weights.tsx'
import { Attention } from './components/Attention.tsx'
import { MatrixViewer } from './components/Matrix.tsx'
import { Proof, Notes } from './components/Formulas.tsx'
import { MarkdownNotes } from './components/MarkdownNotes.tsx'
import { KvPoolDetail } from './components/KvPoolDetail.tsx'
import './style.css'

function App() {
  const [state, dispatch] = useReducer(update,defaultExample,preset)
  const [showProof, setProof] = useState(false)
  const [shown, setShown] = useState(allChapters)
  const { config,focus,token } = state
  const error = validate(config)
  const controls = <Controls state={state} dispatch={dispatch} error={error} explain={() => setProof(true)}>
    <ChapterMenu shown={shown} change={setShown}/>
  </Controls>
  if (error) return <>{controls}</>

  const sides = stages(config)
  const stage = stepAt(sides.find(s => s.side === focus.side)!,token)
  const rank = rankLayout(stage,focus.id)
  const props = { stages:sides, stage, rank, state, dispatch }
  return <>
    {controls}
    <MatrixViewer>
      <div id="visual">
        <Follow {...props} pickRank={!shown.includes('ranks') && (shown.includes('weights') || shown.includes('attention'))}/>
        {shown.includes('ranks') && <Ranks {...props}/>}
        {shown.includes('kvPool') && <KvPoolDetail stages={sides} state={state} dispatch={dispatch}/>}
        {shown.includes('studyNotes') && <MarkdownNotes/>}
        {shown.includes('embedding') && <TokenEmbedding s={inputStage(sides,token)} state={state} dispatch={dispatch}/>}
        {shown.includes('weights') && <Weights stage={stage} rank={rank}/>}
        {shown.includes('attention') && <Attention {...props}/>}
        {shown.includes('notes') && <Notes stages={sides}/>}
        {!shown.length && <p className="no-chapters">当前未勾选章节。请在页眉的「显示章节」中选择要查看的内容。</p>}
      </div>
    </MatrixViewer>
    {showProof && <Proof {...props} close={() => setProof(false)}/>}
  </>
}

createRoot(document.getElementById('app')!).render(<App/>)
