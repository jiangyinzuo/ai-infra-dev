// 用形状推导逻辑矩阵乘法。行向量也保留长度为 1 的行维。
export interface Matrix {
  symbol: string
  rows: number
  cols: number
  transposed?: boolean
}

export function matrix(symbol: string, rows: number, cols: number): Matrix {
  return { symbol, rows, cols }
}

export function transpose(a: Matrix): Matrix {
  return { ...a, rows: a.cols, cols: a.rows, transposed: !a.transposed }
}

export function matmul(a: Matrix, b: Matrix, symbol: string): Matrix {
  if (a.cols !== b.rows) {
    throw new Error(`${a.symbol} 的列数 ${a.cols} 与 ${b.symbol} 的行数 ${b.rows} 不匹配`)
  }
  return matrix(symbol, a.rows, b.cols)
}

export function add(a: Matrix, b: Matrix, symbol: string): Matrix {
  if (a.rows !== b.rows || a.cols !== b.cols) throw new Error('逐元素相加要求形状一致')
  return matrix(symbol, a.rows, a.cols)
}
