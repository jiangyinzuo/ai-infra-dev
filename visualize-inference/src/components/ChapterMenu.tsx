const chapters = {
  ranks: '逐卡分布',
  dcpBounds: 'DCP 序列切分与分布',
  kvPool: 'KV 池化 Store',
  studyNotes: '其他手写笔记',
  embedding: 'Embedding 与首层输入',
  weights: '权重与分工',
  attention: 'Attention 计算与通信',
  notes: '图的假设与计算依据',
}

type Chapter = keyof typeof chapters
export const allChapters = Object.keys(chapters) as Chapter[]

export function ChapterMenu({ shown, change }: { shown: Chapter[]; change: (next:Chapter[]) => void }) {
  const all = shown.length === allChapters.length
  return <>
    <button type="button" className="tool" id="chapter-button" popoverTarget="chapter-menu">
      显示章节 <span>{shown.length}/{allChapters.length}</span> ▾
    </button>
    <div id="chapter-menu" popover="auto" role="group" aria-label="显示章节">
      <label>
        <input type="checkbox" checked={all}
          ref={input => { if (input) input.indeterminate = !all && shown.length > 0 }}
          onChange={() => change(all ? [] : allChapters)}/>
        全选
      </label>
      {allChapters.map(key => <label key={key}>
        <input type="checkbox" value={key} checked={shown.includes(key)}
          onChange={e => change(e.target.checked ? [...shown,key] : shown.filter(k => k !== key))}/>
        {chapters[key]}
      </label>)}
    </div>
  </>
}
