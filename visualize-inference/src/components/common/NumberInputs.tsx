import { useState } from 'react'
import { bound } from '../../format.ts'
import type { Dispatch, State } from '../../state.ts'

export function NumberBox({ id, n, min, max, label, set, defer }: {
  id?: string; n: number; min:number; max:number; label:string; set:(n:number) => void; defer?:boolean
}) {
  const [draft, edit] = useState<string>()
  return <input id={id} type="number" min={min} max={max} aria-label={label} value={draft ?? n}
    onChange={e => {
      const value = e.target.valueAsNumber
      if (defer || !Number.isInteger(value)) return edit(e.target.value)
      edit(undefined)
      set(bound(value,min,max))
    }}
    onBlur={e => {
      if (defer && Number.isInteger(e.target.valueAsNumber)) set(bound(e.target.valueAsNumber,min,max))
      edit(undefined)
    }} onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur() }}/>
}

export function TokenPosition({ state, dispatch, prefix = '' }: {
  state: State; dispatch: Dispatch; prefix?: string
}) {
  const { token, config:{ tokens } } = state
  const set = (value:number) => dispatch({ type:'token', value })
  const id = prefix+'token'
  return <>
    <label htmlFor={id}>位置</label>
    <span className="stepper">
      <button type="button" id={prefix+'back'} aria-label="上一个 token" disabled={token === 0} onClick={() => set(token-1)}>‹</button>
      <NumberBox id={id} n={token} min={0} max={tokens} label="Token 位置" set={set}/>
      <button type="button" id={prefix+'forward'} aria-label="下一个 token" disabled={token === tokens} onClick={() => set(token+1)}>›</button>
    </span>
  </>
}
