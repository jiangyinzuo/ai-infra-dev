import { add, matmul, matrix, transpose, type Matrix } from '../../core/tensor.ts'
import { weightShapes, type Stage, type Rank, type Range } from '../../core/layout.ts'

export function tokenRows(stage: Stage, rank: Rank, decode: boolean): Range[] {
  if (!decode) return rank.ranges
  return rank.projectNext ? [[stage.tokens, stage.tokens + 1]] : []
}

// 单头，单个查询位置。rows 只数当前块或 dcp_rank 可见的行。
// 每一对操作数对应打分公式中的一项，Softmax 在列维上归一化，不改变形状。
export function attention(stage: Stage, rows: number, absorbed: boolean) {
  const d = stage.dims
  const products: { query: Matrix; keyT: Matrix }[] = []
  function dot(query: Matrix, key: Matrix) {
    const keyT = transpose(key)
    products.push({ query, keyT })
    return matmul(query, keyT, 'S')
  }

  let scores: Matrix
  let values: Matrix
  if (absorbed) {
    const { W_UK_T, W_UV } = weightShapes(d, 1, 1)
    const ukT = transpose(matrix('W_UK', W_UK_T[2], W_UK_T[1]))
    const q = matmul(matrix('q_N', 1, d.nope), ukT, 'q̃')
    const c = matrix('C', rows, d.kvRank)
    const rope = matrix('K_R', rows, d.rope)
    scores = add(dot(q, c), dot(matrix('q_R', 1, d.rope), rope), 'S')
    values = c
    const uv = matrix('W_UV', W_UV[1], W_UV[2])
    const weights = matrix('A', scores.rows, scores.cols)
    const z = matmul(weights, c, 'Z')
    return { products, weights, values, output: z, projected: matmul(z, uv, 'O') }
  }

  scores = dot(matrix('q', 1, d.key), matrix('K', rows, d.key))
  values = matrix('V', rows, d.value)
  const weights = matrix('A', scores.rows, scores.cols)
  const output = matmul(weights, values, 'O')
  return { products, weights, values, output, projected: output }
}

export function prefillBlock(s: Stage, r: Rank, token: number, head: number) {
  const current = r.ranges.find(([a,b]) => a <= token && token < b) ?? r.ranges.at(-1)!
  const [start, end] = current
  const i = start <= token && token < end ? token : end - 1
  const h = r.q[0] <= head && head < r.q[1] ? head : r.q[0]
  const hasPrefix = s.model === 'mla' && r.ranges.some(([a]) => a > 0)
  const first = hasPrefix ? start : 0
  return { i, h, first, hasPrefix, block: [first, i+1] as Range, merge: start ? current : r.ranges.at(-1)! }
}
