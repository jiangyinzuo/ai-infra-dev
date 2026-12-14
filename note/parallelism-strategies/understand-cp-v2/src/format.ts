import type { Range, Side, Group, Stage } from './core/layout.ts'
import { shardRanges } from './core/layout.ts'

export const pageSize = 16
export const bound = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
export const sequence = <T>(n: number, fn: (i: number) => T) => Array.from({ length: n }, (_, i) => fn(i))
export const widthOf = ([a,b]: Range) => b-a
export const indices = ([a,b]: Range) => sequence(b-a, i => i+a)
export const within = (i: number, [a,b]: Range) => a <= i && i < b
export const rangeText = ([a,b]: Range) => a+1 === b ? String(a) : `${a}–${b-1}`
export const intervalText = ([a,b]: Range) => `[${a}, ${b})`
export const qHeadsLabel = (range: Range) => 'Q 头 ' + rangeText(range)
export const tokenLabel = (ranges: Range[]) => ranges.map(rangeText).join(', ')
export const ownerText = (group: Group, side: Side) => sequence(group.count, i => side+group.at(i)).join('、') || '无'

export function positions(s: Stage, shard: number, end: number) {
  const parts = shardRanges(s, shard, end)
  return sequence(parts.count, i => rangeText(parts.at(i))).join('、') || '无有效行'
}

// 输入按本地 token 行顺序，首尾配对的两个区间只在真正相邻时合并。
export function rowLabel(rows: number[]) {
  const ranges: Range[] = []
  for (const row of rows) {
    const last = ranges.at(-1)
    if (last && last[1] === row) last[1]++
    else ranges.push([row, row+1])
  }
  return tokenLabel(ranges) || '∅'
}
