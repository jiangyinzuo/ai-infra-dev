/**
 * Zero-dependency Markdown parser producing a typed AST (with frontmatter, GFM tables,
 * fenced code blocks, nested lists, blockquotes, inline formatting, and LaTeX math).
 * Pure TS with zero DOM dependencies so it can be unit-tested directly in Node.
 */

export interface NoteFrontmatter {
  title?: string
  summary?: string
  chapter?: string
  defaultOpen?: boolean
}

export type InlineNode =
  | { kind: 'text'; text: string }
  | { kind: 'code'; text: string }
  | { kind: 'math'; expr: string }
  | { kind: 'strong'; children: InlineNode[] }
  | { kind: 'em'; children: InlineNode[] }
  | { kind: 'del'; children: InlineNode[] }
  | { kind: 'link'; href: string; children: InlineNode[] }
  | { kind: 'image'; alt: string; src: string }
  | { kind: 'break' }

export interface ListItemNode {
  checked?: boolean
  children: BlockNode[]
}

export type BlockNode =
  | { kind: 'heading'; level: number; children: InlineNode[] }
  | { kind: 'paragraph'; children: InlineNode[] }
  | { kind: 'code'; lang: string; code: string }
  | { kind: 'math'; expr: string }
  | { kind: 'hr' }
  | { kind: 'blockquote'; alert?: 'NOTE' | 'TIP' | 'IMPORTANT' | 'WARNING' | 'CAUTION'; children: BlockNode[] }
  | { kind: 'list'; ordered: boolean; start: number; items: ListItemNode[] }
  | { kind: 'table'; aligns: ('left' | 'center' | 'right' | null)[]; header: InlineNode[][]; rows: InlineNode[][][] }

export interface ParsedMarkdownNote {
  title: string
  summary: string
  chapter?: string
  defaultOpen: boolean
  blocks: BlockNode[]
}

const SAFE_URL_RE = /^(?:https?:|mailto:|#|\/|\.)/i

export function sanitizeUrl(raw: string): string | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  return SAFE_URL_RE.test(trimmed) ? trimmed : null
}

function parseFrontmatter(raw: string): { meta: NoteFrontmatter; body: string } {
  const normalized = raw.replace(/\r\n?/g, '\n')
  if (!normalized.startsWith('---\n')) return { meta: {}, body: normalized }
  const end = normalized.indexOf('\n---', 4)
  if (end < 0) return { meta: {}, body: normalized }
  const afterEnd = normalized.indexOf('\n', end + 4)
  const fmText = normalized.slice(4, end)
  const body = afterEnd >= 0 ? normalized.slice(afterEnd + 1) : ''
  const meta: NoteFrontmatter = {}
  for (const line of fmText.split('\n')) {
    const m = /^\s*([A-Za-z_][\w-]*)\s*:\s*(.*?)\s*$/.exec(line)
    if (!m) continue
    const [, key, rawVal] = m
    const val = rawVal.replace(/^['"]|['"]$/g, '')
    if (key === 'title') meta.title = val
    else if (key === 'summary') meta.summary = val
    else if (key === 'chapter') meta.chapter = val
    else if (key === 'defaultOpen') meta.defaultOpen = val.toLowerCase() === 'true'
  }
  return { meta, body }
}

export function parseInline(text: string): InlineNode[] {
  const nodes: InlineNode[] = []
  let i = 0
  let buf = ''

  const flushText = () => {
    if (buf) {
      nodes.push({ kind: 'text', text: buf })
      buf = ''
    }
  }

  while (i < text.length) {
    // Backslash escape
    if (text[i] === '\\' && i + 1 < text.length && /[\\`*_{}[\]()#+\-.!~$|]/.test(text[i + 1])) {
      buf += text[i + 1]
      i += 2
      continue
    }

    // Hard line break: two spaces + newline, or explicit newline inside paragraph
    if (text[i] === '\n') {
      if (buf.endsWith('  ')) {
        buf = buf.slice(0, -2)
        flushText()
        nodes.push({ kind: 'break' })
      } else {
        buf += '\n'
      }
      i++
      continue
    }

    // Inline code span: `...` or ``...``
    if (text[i] === '`') {
      let ticks = 0
      while (i + ticks < text.length && text[i + ticks] === '`') ticks++
      const closer = '`'.repeat(ticks)
      const end = text.indexOf(closer, i + ticks)
      if (end >= 0) {
        flushText()
        let content = text.slice(i + ticks, end)
        if (content.length >= 2 && content.startsWith(' ') && content.endsWith(' ') && /[^ ]/.test(content)) {
          content = content.slice(1, -1)
        }
        nodes.push({ kind: 'code', text: content })
        i = end + ticks
        continue
      }
    }

    // Inline LaTeX math: $...$ (avoid $$ and trailing/leading space like "$ 5")
    if (text[i] === '$' && text[i + 1] !== '$' && text[i + 1] !== ' ') {
      let j = i + 1
      while (j < text.length) {
        if (text[j] === '\\') {
          j += 2
          continue
        }
        if (text[j] === '$' && text[j - 1] !== ' ' && text[j + 1] !== '$') break
        if (text[j] === '\n') {
          j = text.length
          break
        }
        j++
      }
      if (j < text.length && j > i + 1) {
        flushText()
        nodes.push({ kind: 'math', expr: text.slice(i + 1, j) })
        i = j + 1
        continue
      }
    }

    // Image: ![alt](src)
    if (text[i] === '!' && text[i + 1] === '[') {
      const m = /^!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/.exec(text.slice(i))
      if (m) {
        const safe = sanitizeUrl(m[2])
        if (safe) {
          flushText()
          nodes.push({ kind: 'image', alt: m[1], src: safe })
          i += m[0].length
          continue
        }
      }
    }

    // Link: [label](href)
    if (text[i] === '[') {
      const m = /^\[([^\]]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/.exec(text.slice(i))
      if (m) {
        const safe = sanitizeUrl(m[2])
        if (safe) {
          flushText()
          nodes.push({ kind: 'link', href: safe, children: parseInline(m[1]) })
          i += m[0].length
          continue
        }
      }
    }

    // Bold + Italic: ***text***
    if (text.startsWith('***', i) && text[i + 3] !== ' ') {
      const end = text.indexOf('***', i + 3)
      if (end > i + 3) {
        flushText()
        nodes.push({
          kind: 'strong',
          children: [{ kind: 'em', children: parseInline(text.slice(i + 3, end)) }],
        })
        i = end + 3
        continue
      }
    }

    // Bold: **text** or __text__
    if ((text.startsWith('**', i) || text.startsWith('__', i)) && text[i + 2] !== ' ') {
      const delim = text.slice(i, i + 2)
      const end = text.indexOf(delim, i + 2)
      if (end > i + 2) {
        flushText()
        nodes.push({ kind: 'strong', children: parseInline(text.slice(i + 2, end)) })
        i = end + 2
        continue
      }
    }

    // Strikethrough: ~~text~~
    if (text.startsWith('~~', i) && text[i + 2] !== ' ') {
      const end = text.indexOf('~~', i + 2)
      if (end > i + 2) {
        flushText()
        nodes.push({ kind: 'del', children: parseInline(text.slice(i + 2, end)) })
        i = end + 2
        continue
      }
    }

    // Italic: *text* (avoid matching mid-word snake_case underscores)
    if (text[i] === '*' && text[i + 1] !== '*' && text[i + 1] !== ' ') {
      const end = text.indexOf('*', i + 1)
      if (end > i + 1 && text[end - 1] !== ' ') {
        flushText()
        nodes.push({ kind: 'em', children: parseInline(text.slice(i + 1, end)) })
        i = end + 1
        continue
      }
    }

    buf += text[i]
    i++
  }

  flushText()
  return nodes
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim()
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1)
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1)
  const cells: string[] = []
  let cur = ''
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === '\\' && trimmed[i + 1] === '|') {
      cur += '|'
      i++
    } else if (trimmed[i] === '|') {
      cells.push(cur.trim())
      cur = ''
    } else {
      cur += trimmed[i]
    }
  }
  cells.push(cur.trim())
  return cells
}

function parseTableSeparator(line: string): ('left' | 'center' | 'right' | null)[] | null {
  if (!line.includes('|') && !line.includes('-')) return null
  const cells = splitTableRow(line)
  if (!cells.length) return null
  const aligns: ('left' | 'center' | 'right' | null)[] = []
  for (const c of cells) {
    if (!/^:?-{3,}:?$/.test(c)) return null
    const left = c.startsWith(':')
    const right = c.endsWith(':')
    aligns.push(left && right ? 'center' : right ? 'right' : left ? 'left' : null)
  }
  return aligns
}

const LIST_ITEM_RE = /^(\s*)(?:([-*+])|(\d+)\.)\s+(.*)$/

function isBlockStart(lines: string[], idx: number): boolean {
  const line = lines[idx]
  if (!line.trim()) return true
  if (/^\s*```/.test(line)) return true
  if (/^\s*\$\$/.test(line)) return true
  if (/^\s*#{1,6}\s+/.test(line)) return true
  if (/^\s*(?:[-*_]\s*){3,}$/.test(line)) return true
  if (/^\s*>/.test(line)) return true
  if (LIST_ITEM_RE.test(line)) return true
  if (idx + 1 < lines.length && line.includes('|') && parseTableSeparator(lines[idx + 1])) return true
  return false
}

export function parseBlocks(text: string): BlockNode[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const blocks: BlockNode[] = []
  let i = 0

  while (i < lines.length) {
    const line = lines[i]

    // Blank lines
    if (!line.trim()) {
      i++
      continue
    }

    // Fenced code block
    const fence = /^\s*(`{3,}|~{3,})\s*([^\s`~]*)\s*$/.exec(line)
    if (fence) {
      const marker = fence[1]
      const lang = fence[2]
      const closeRe = new RegExp(`^\\s*${marker[0]}{${marker.length},}\\s*$`)
      const codeLines: string[] = []
      i++
      while (i < lines.length && !closeRe.test(lines[i])) {
        codeLines.push(lines[i])
        i++
      }
      if (i < lines.length) i++
      blocks.push({ kind: 'code', lang, code: codeLines.join('\n') })
      continue
    }

    // Block math: $$ ... $$ (single-line or multi-line)
    const trimmed = line.trim()
    if (trimmed.startsWith('$$')) {
      if (trimmed.length > 4 && trimmed.endsWith('$$')) {
        blocks.push({ kind: 'math', expr: trimmed.slice(2, -2).trim() })
        i++
        continue
      }
      const mathLines: string[] = []
      const firstRest = trimmed.slice(2).trim()
      if (firstRest) mathLines.push(firstRest)
      i++
      while (i < lines.length) {
        const t = lines[i].trim()
        if (t.endsWith('$$')) {
          const lastPart = t.slice(0, -2).trim()
          if (lastPart) mathLines.push(lastPart)
          i++
          break
        }
        mathLines.push(lines[i])
        i++
      }
      blocks.push({ kind: 'math', expr: mathLines.join('\n').trim() })
      continue
    }

    // Horizontal rule
    if (/^\s*(?:[-*_]\s*){3,}$/.test(line)) {
      blocks.push({ kind: 'hr' })
      i++
      continue
    }

    // ATX Heading
    const heading = /^\s*(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line)
    if (heading) {
      blocks.push({ kind: 'heading', level: heading[1].length, children: parseInline(heading[2]) })
      i++
      continue
    }

    // Blockquote (with optional GitHub alert marker [!NOTE|TIP|IMPORTANT|WARNING|CAUTION])
    if (/^\s*>/.test(line)) {
      const quoteLines: string[] = []
      while (i < lines.length && /^\s*>/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''))
        i++
      }
      let alert: Extract<BlockNode, { kind: 'blockquote' }>['alert']
      const alertMatch = /^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$/.exec(quoteLines[0] ?? '')
      if (alertMatch) {
        alert = alertMatch[1] as typeof alert
        quoteLines.shift()
      }
      blocks.push({ kind: 'blockquote', alert, children: parseBlocks(quoteLines.join('\n')) })
      continue
    }

    // GFM Table
    if (i + 1 < lines.length && line.includes('|')) {
      const aligns = parseTableSeparator(lines[i + 1])
      if (aligns) {
        const header = splitTableRow(line).map(cell => parseInline(cell))
        const rows: InlineNode[][][] = []
        i += 2
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
          rows.push(splitTableRow(lines[i]).map(cell => parseInline(cell)))
          i++
        }
        blocks.push({ kind: 'table', aligns, header, rows })
        continue
      }
    }

    // List (unordered or ordered, supporting nested sublists and task checkboxes)
    const listMatch = LIST_ITEM_RE.exec(line)
    if (listMatch) {
      const baseIndent = listMatch[1].length
      const ordered = Boolean(listMatch[3])
      const start = ordered ? Number(listMatch[3]) : 1
      const items: ListItemNode[] = []

      while (i < lines.length) {
        const m = LIST_ITEM_RE.exec(lines[i])
        if (!m || m[1].length !== baseIndent || Boolean(m[3]) !== ordered) break
        let firstLine = m[4]
        let checked: boolean | undefined
        const task = /^\[([ xX])\]\s+(.*)$/.exec(firstLine)
        if (task) {
          checked = task[1].toLowerCase() === 'x'
          firstLine = task[2]
        }
        const itemLines = [firstLine]
        i++
        while (i < lines.length) {
          if (!lines[i].trim()) {
            // Keep blank line only if next non-blank line is indented deeper under this item
            if (i + 1 < lines.length && /^\s+/.test(lines[i + 1]) && lines[i + 1].search(/\S/) > baseIndent) {
              itemLines.push('')
              i++
              continue
            }
            break
          }
          const nextIndent = lines[i].search(/\S/)
          const nextList = LIST_ITEM_RE.exec(lines[i])
          if (nextList && nextIndent <= baseIndent) break
          if (nextIndent <= baseIndent && isBlockStart(lines, i)) break
          itemLines.push(lines[i].slice(Math.min(nextIndent, baseIndent + 2)))
          i++
        }
        items.push({ checked, children: parseBlocks(itemLines.join('\n')) })
      }
      blocks.push({ kind: 'list', ordered, start, items })
      continue
    }

    // Paragraph
    const paraLines: string[] = [line]
    i++
    while (i < lines.length && !isBlockStart(lines, i)) {
      paraLines.push(lines[i])
      i++
    }
    blocks.push({ kind: 'paragraph', children: parseInline(paraLines.join('\n')) })
  }

  return blocks
}

function inlinePlainText(nodes: InlineNode[]): string {
  return nodes
    .map(n => {
      if (n.kind === 'text' || n.kind === 'code') return n.text
      if (n.kind === 'math') return n.expr
      if (n.kind === 'image') return n.alt
      if (n.kind === 'break') return ' '
      return inlinePlainText(n.children)
    })
    .join('')
}

const CHAPTER_PREFIXES: [RegExp, string][] = [
  [/^kvpool(?:[-_.]|$)/i, 'kvPool'],
  [/^(?:controls|parallel|group)[-_]/i, 'controls'],
  [/^ranks[-_]/i, 'ranks'],
  [/^embedding[-_]/i, 'embedding'],
  [/^weights[-_]/i, 'weights'],
  [/^attention[-_]/i, 'attention'],
]

export function inferChapterFromFilename(filename: string): string | undefined {
  for (const [re, chapter] of CHAPTER_PREFIXES) {
    if (re.test(filename)) return chapter
  }
  return undefined
}

export function parseMarkdownNote(raw: string, fallbackTitle: string): ParsedMarkdownNote {
  const { meta, body } = parseFrontmatter(raw)
  const blocks = parseBlocks(body)
  let title = meta.title?.trim() ?? ''

  // If the first block is an H1, promote it to the card title (avoiding duplicate title inside expanded body).
  if (blocks.length > 0 && blocks[0].kind === 'heading' && blocks[0].level === 1) {
    const h1Text = inlinePlainText(blocks[0].children).trim()
    if (!title && h1Text) title = h1Text
    if (h1Text === title) blocks.shift()
  } else if (!title && blocks.length > 1 && blocks[0].kind === 'paragraph') {
    // Support plain-text lead-in title lines ending with ":" / "：" (e.g. "KeyMetadata元数据格式:")
    const lead = inlinePlainText(blocks[0].children).trim()
    if (lead.length > 0 && lead.length <= 60 && !lead.includes('\n') && /[:：]$/.test(lead)) {
      title = lead.replace(/[:：]+$/, '').trim()
      blocks.shift()
    }
  }

  return {
    title: title || fallbackTitle,
    summary: meta.summary?.trim() ?? '',
    chapter: meta.chapter?.trim() || inferChapterFromFilename(fallbackTitle),
    defaultOpen: Boolean(meta.defaultOpen),
    blocks,
  }
}
