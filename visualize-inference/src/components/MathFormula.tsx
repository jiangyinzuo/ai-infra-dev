import { Fragment, memo } from 'react'
import { renderToString } from 'katex'

export const tex = String.raw

// 只有 KaTeX 输出的 MathML 需要插入标记，所有用户参数均为数值。
export const MathFormula = memo(function MathFormula({ expression }: { expression: string }) {
  // 仅标记独立的数学变量，保留可复制的原始 LaTeX。
  const html = renderToString(expression, { output:'mathml', displayMode:true })
    .replace(/<mi>([XY])<\/mi>/g, (_, symbol: string) => `<mi class="${symbol.toLowerCase()}">${symbol}</mi>`)
  return <span dangerouslySetInnerHTML={{ __html:html }}/>
})

/** Inline KaTeX MathML renderer inheriting surrounding text size and color. */
export const InlineMath = memo(function InlineMath({ expression }: { expression: string }) {
  const html = renderToString(expression, { output:'mathml', displayMode:false })
  return <span className="inline-math" dangerouslySetInnerHTML={{ __html:html }}/>
})

/** Render prose containing inline `$...$` LaTeX fragments through KaTeX MathML. */
export const MathText = memo(function MathText({ text }: { text: string }) {
  if (!text.includes('$')) return <span className="math-text">{text}</span>
  const parts = text.split(/(\$[^$]+\$)/g)
  return (
    <span className="math-text">
      {parts.map((part, i) =>
        part.startsWith('$') && part.endsWith('$') && part.length > 2 ? (
          <InlineMath key={i} expression={part.slice(1, -1)} />
        ) : (
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </span>
  )
})
