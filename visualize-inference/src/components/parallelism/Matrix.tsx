import { createContext, useContext, useLayoutEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import type { Shape, Range } from '../../core/layout.ts'
import { indices, widthOf, tokenLabel } from '../../format.ts'
import { NumberBox } from '../common/NumberInputs.tsx'

export const qColor = 'var(--q)'
export const kvColor = 'var(--kv)'
export const cacheColor = 'var(--cache)'
export const xColor = 'var(--x)'
export const embedColor = 'var(--embed)'
export const yColor = 'var(--y)'
export const outColor = 'var(--out)'
export const padColor = '#dfe6ee'
export const sub = (symbol: ReactNode, index: ReactNode) => <>{symbol}<sub>{index}</sub></>

export type Band = { size: number; color: string }
interface GridProps {
  rows: number
  cols: number
  color: string
  name: ReactNode
  label?: string
  shape?: Shape
  mini?: boolean
  headRows?: number
  headCols?: number
  rowIds?: ReactNode[]
  zoomRowIds?: ReactNode[]
  page?: { index:number; count:number; at:(index:number) => GridProps }
  colIds?: number[]
  bands?: Band[]
  across?: boolean
  highlight?: { x: number; y: number; width: number; height: number }
}

const Zoom = createContext<(props: GridProps) => void>(() => {})

export function MatrixViewer({ children }: { children: ReactNode }) {
  const [selected, setSelected] = useState<GridProps>()
  const dialog = useRef<HTMLDialogElement>(null)
  const page = selected?.page
  return <Zoom.Provider value={setSelected}>
    {children}
    {selected && <dialog id="matrix-view" ref={node => {
      dialog.current = node
      if (node && !node.open) {
        node.showModal()
        node.querySelector('.selected-token')?.scrollIntoView({ block:'center', inline:'nearest' })
      }
    }} onClose={() => setSelected(undefined)}
      onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close() }}>
      <div className="dialog-top"><h2 id="matrix-title"><span style={{ color:selected.color }}>{selected.name}</span>　{selected.label}</h2>
        <button type="button" id="matrix-close" onClick={() => dialog.current?.close()}>关闭</button></div>
      {page && page.count > 1 && <div className="pagebar">
        <button type="button" aria-label="词表上一页" disabled={page.index === 0} onClick={() => setSelected(page.at(page.index-1))}>‹</button>
        <label htmlFor="matrix-page-input">页 <NumberBox id="matrix-page-input" n={page.index+1} min={1} max={page.count} label="词表页码" defer set={n => setSelected(page.at(n-1))}/></label>
        / {page.count}
        <button type="button" aria-label="词表下一页" disabled={page.index+1 === page.count} onClick={() => setSelected(page.at(page.index+1))}>›</button>
      </div>}
      <div id="enlarged" key={page?.index}><Grid {...selected} rowIds={selected.zoomRowIds ?? selected.rowIds} mini /></div>
    </dialog>}
  </Zoom.Provider>
}

// 一个 SVG 坐标单位表示一个元素，粗线标出头切分边界。
function Lines({ n, groups, length, vertical }: { n: number; groups: number; length: number; vertical?: boolean }) {
  let fine = '', bold = ''
  for (let i=1; i<n; i++) {
    const line = vertical ? `M${i} 0v${length}` : `M0 ${i}h${length}`
    if (i % (n / groups) === 0) bold += line
    else fine += line
  }
  return <><path d={fine} stroke="white" strokeWidth=".075" opacity=".78"/>
    <path d={bold} stroke="white" strokeWidth=".18"/></>
}

export function Grid(props: GridProps) {
  const zoom = useContext(Zoom)
  const { rows, cols, color, mini, shape = [rows,cols], label = shape.join(' × '), rowIds, colIds,
    bands, across, highlight, headRows = 1, headCols = 1 } = props
  if (!rows || !cols) return <span className="empty-matrix">∅</span>
  const open = () => zoom({ ...props, label })
  let cursor = 0
  return <svg viewBox={`0 0 ${cols} ${rows}`}
    className={`matrix-grid${rowIds ? ' row-ids' : ''}${colIds ? ' col-ids' : ''}`}
    style={{ '--cols':cols, '--rows':rows } as CSSProperties} data-rows={rows} data-cols={cols}
    data-shape={shape.join(',')} aria-label={label} role={mini ? undefined : 'button'}
    tabIndex={mini ? undefined : 0} onClick={mini ? undefined : open}
    onKeyDown={mini ? undefined : e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open() }
    }}>
    <title>{label}</title>
    {rowIds?.map((id,i) => <text key={i} x={-.25} y={i+.5} textAnchor="end">{id}</text>)}
    {colIds?.map((id,i) => <text key={i} x={(i+.5)*cols/headCols} y={-.62} textAnchor="middle">{id}</text>)}
    {bands ? bands.map((b,i) => {
      const span = b.size * (across ? cols/headCols : 1)
      const start = cursor
      cursor += span
      return across ? <rect key={i} x={start} width={span} height={rows} fill={b.color}/> :
        <rect key={i} y={start} width={cols} height={span} fill={b.color}/>
    }) : <rect width={cols} height={rows} fill={highlight ? '#e6ecf3' : color}/>}
    {highlight && <rect {...highlight} fill={color}/>}
    <Lines n={cols} groups={headCols} length={rows} vertical/>
    <Lines n={rows} groups={headRows} length={cols}/>
  </svg>
}

interface TensorProps extends GridProps { caption?: ReactNode }
export function Tensor({ caption, ...props }: TensorProps) {
  const { name, rows, cols, label } = props
  const accent = props.color === xColor || props.color === yColor || props.color === embedColor
  return <span className="tensor"><b style={accent ? { color:props.color } : undefined}>{name}</b><Grid {...props}/>
    <span className="dims">{label ?? `${rows} × ${cols}`}</span><span>{caption}</span></span>
}

// 同一头的列连续，合并后仍是一个二维矩阵。
export function ByHead({ heads, dim, ...props }: Omit<TensorProps, 'cols'> & { heads: number; dim: number }) {
  return <Tensor {...props} cols={heads*dim} headCols={heads} shape={[props.rows, heads, dim]}
    label={`${props.rows} × (${heads} × ${dim})`}/>
}

export function Activation({ name, color, ranges, dim, heads, caption }: {
  name: ReactNode; color: string; ranges: Range[]; dim: number; heads?: Range; caption?: ReactNode
}) {
  const rows = ranges.reduce((n, range) => n + widthOf(range), 0)
  const props = { rows, name:sub(name,tokenLabel(ranges)), color, caption,
    rowIds:rows <= 10 ? ranges.flatMap(indices) : undefined }
  return heads ? <ByHead {...props} heads={widthOf(heads)} dim={dim}
    colIds={widthOf(heads) <= 8 ? indices(heads) : undefined}/> : <Tensor {...props} cols={dim}/>
}

export function Op({ children, label }: { children: ReactNode; label?: ReactNode }) {
  return <span className="op">{label && <span>{label}</span>}{children}</span>
}

// 一个章节只调整一个格子尺寸。逐卡图换行增高，详情和计算图保留可辨认的最小格子。
export function useMatrixScale(section: 'ranks' | 'weights' | 'steps') {
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const root = ref.current!
    function fit() {
      const grids = Array.from(root.querySelectorAll<SVGElement>('.matrix-grid'))
      if (!grids.length) return
      const setCell = (value: number) => root.style.setProperty('--cell',value+'px')
      if (section === 'ranks') {
        const maxCols = Math.max(...grids.map(svg => Number(svg.dataset.cols)))
        const width = root.querySelector('.weight-line')!.clientWidth
        setCell(Math.max(1, Math.min(2, Math.floor(width/maxCols))))
        return
      }
      const height = Math.max(...grids.map(svg => Number(svg.dataset.rows)))
      const lines = section === 'steps' ? Array.from(root.querySelectorAll('.matrix-flow')) : [root]
      const min = section === 'steps' && height < 120 ? 4 : 3
      const heightLimit = section === 'steps' ? 480 : 290
      let size = Math.min(15, Math.max(min, Math.floor(heightLimit/height)))
      while (size > min) {
        setCell(size)
        const ratio = Math.min(...lines.map(line => line.clientWidth / line.scrollWidth))
        if (ratio >= 1) return
        size = Math.max(min, Math.min(size-1, Math.floor(size*ratio)))
      }
      setCell(size)
    }
    fit()
    window.addEventListener('resize',fit)
    return () => window.removeEventListener('resize',fit)
  })
  return ref
}
