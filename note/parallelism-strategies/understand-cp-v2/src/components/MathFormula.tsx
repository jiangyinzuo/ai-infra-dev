import { memo } from 'react'
import { renderToString } from 'katex'

export const tex = String.raw

// 只有 KaTeX 输出的 MathML 需要插入标记，所有用户参数均为数值。
export const MathFormula = memo(function MathFormula({ expression }: { expression: string }) {
  // 仅标记独立的数学变量，保留可复制的原始 LaTeX。
  const html = renderToString(expression, { output:'mathml', displayMode:true })
    .replace(/<mi>([XY])<\/mi>/g, (_, symbol: string) => `<mi class="${symbol.toLowerCase()}">${symbol}</mi>`)
  return <span dangerouslySetInnerHTML={{ __html:html }}/>
})
