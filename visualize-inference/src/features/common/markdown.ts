import { Marked, type Token, type Tokens } from 'marked'

/**
 * Markdown AST adapter powered by `marked` lexer (GFM tables, nested lists, code fences,
 * inline formatting) extended with block/inline LaTeX math and GitHub alerts.
 * Pure TS with zero DOM dependencies so it runs directly in Node tests and keeps
 * 100% custom React + KaTeX + highlight.js rendering control.
 */

interface NoteFrontmatter {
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

interface ListItemNode {
  checked?: boolean
  children: BlockNode[]
}

type AlertKind = 'NOTE' | 'TIP' | 'IMPORTANT' | 'WARNING' | 'CAUTION'

export type BlockNode =
  | { kind: 'heading'; level: number; children: InlineNode[] }
  | { kind: 'paragraph'; children: InlineNode[] }
  | { kind: 'code'; lang: string; code: string }
  | { kind: 'math'; expr: string }
  | { kind: 'hr' }
  | { kind: 'blockquote'; alert?: AlertKind; children: BlockNode[] }
  | { kind: 'list'; ordered: boolean; start: number; items: ListItemNode[] }
  | { kind: 'table'; aligns: ('left' | 'center' | 'right' | null)[]; header: InlineNode[][]; rows: InlineNode[][][] }

export interface ParsedMarkdownNote {
  title: string
  summary: string
  chapter?: string
  defaultOpen: boolean
  blocks: BlockNode[]
}

interface MathToken {
  type: 'blockMath' | 'inlineMath'
  raw: string
  expr: string
}

const SAFE_URL_RE = /^(?:https?:|mailto:|#|\/|\.)/i

export function sanitizeUrl(raw: string): string | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  return SAFE_URL_RE.test(trimmed) ? trimmed : null
}

const mdParser = new Marked({ gfm: true, breaks: false })
mdParser.use({
  extensions: [
    {
      name: 'blockMath',
      level: 'block',
      start(src: string) {
        return src.indexOf('$$')
      },
      tokenizer(src: string): MathToken | undefined {
        const match = /^[ \t]*\$\$([\s\S]+?)\$\$[ \t]*(?:\n+|$)/.exec(src)
        if (!match) return undefined
        return { type: 'blockMath', raw: match[0], expr: match[1].trim() }
      },
    },
    {
      name: 'inlineMath',
      level: 'inline',
      start(src: string) {
        return src.indexOf('$')
      },
      tokenizer(src: string): MathToken | undefined {
        if (src[0] !== '$' || src[1] === '$' || src[1] === ' ') return undefined
        let j = 1
        while (j < src.length) {
          if (src[j] === '\\') {
            j += 2
            continue
          }
          if (src[j] === '$' && src[j - 1] !== ' ' && src[j + 1] !== '$') break
          if (src[j] === '\n') return undefined
          j++
        }
        if (j >= src.length || j <= 1) return undefined
        return { type: 'inlineMath', raw: src.slice(0, j + 1), expr: src.slice(1, j) }
      },
    },
  ],
})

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

function unescapeHtmlEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
}

function mapInlines(tokens: Token[] | undefined): InlineNode[] {
  if (!tokens?.length) return []
  const out: InlineNode[] = []
  for (const tok of tokens) {
    switch (tok.type) {
      case 'inlineMath':
        out.push({ kind: 'math', expr: (tok as unknown as MathToken).expr })
        break
      case 'codespan':
        out.push({ kind: 'code', text: unescapeHtmlEntities((tok as Tokens.Codespan).text) })
        break
      case 'strong':
        out.push({ kind: 'strong', children: mapInlines((tok as Tokens.Strong).tokens) })
        break
      case 'em':
        out.push({ kind: 'em', children: mapInlines((tok as Tokens.Em).tokens) })
        break
      case 'del':
        out.push({ kind: 'del', children: mapInlines((tok as Tokens.Del).tokens) })
        break
      case 'link': {
        const link = tok as Tokens.Link
        const safe = sanitizeUrl(link.href)
        const children = mapInlines(link.tokens)
        if (safe) out.push({ kind: 'link', href: safe, children })
        else out.push(...children)
        break
      }
      case 'image': {
        const img = tok as Tokens.Image
        const safe = sanitizeUrl(img.href)
        if (safe) out.push({ kind: 'image', alt: img.text, src: safe })
        else if (img.text) out.push({ kind: 'text', text: img.text })
        break
      }
      case 'br':
        out.push({ kind: 'break' })
        break
      case 'escape':
        out.push({ kind: 'text', text: (tok as Tokens.Escape).text })
        break
      case 'text': {
        const t = tok as Tokens.Text
        if (t.tokens?.length) out.push(...mapInlines(t.tokens))
        else if (t.text) out.push({ kind: 'text', text: unescapeHtmlEntities(t.text) })
        break
      }
      default:
        if ('text' in tok && typeof tok.text === 'string' && tok.text) {
          out.push({ kind: 'text', text: unescapeHtmlEntities(tok.text) })
        }
    }
  }
  return out
}

function mapBlocks(tokens: Token[] | undefined): BlockNode[] {
  if (!tokens?.length) return []
  const out: BlockNode[] = []
  for (const tok of tokens) {
    switch (tok.type) {
      case 'space':
        break
      case 'blockMath':
        out.push({ kind: 'math', expr: (tok as unknown as MathToken).expr })
        break
      case 'heading': {
        const h = tok as Tokens.Heading
        out.push({ kind: 'heading', level: h.depth, children: mapInlines(h.tokens) })
        break
      }
      case 'paragraph': {
        const p = tok as Tokens.Paragraph
        out.push({ kind: 'paragraph', children: mapInlines(p.tokens) })
        break
      }
      case 'text': {
        // Tight list items emit block-level `text` tokens holding inline tokens
        const t = tok as Tokens.Text
        const children = t.tokens?.length ? mapInlines(t.tokens) : [{ kind: 'text' as const, text: unescapeHtmlEntities(t.text) }]
        out.push({ kind: 'paragraph', children })
        break
      }
      case 'code': {
        const c = tok as Tokens.Code
        out.push({ kind: 'code', lang: (c.lang ?? '').trim(), code: c.text })
        break
      }
      case 'hr':
        out.push({ kind: 'hr' })
        break
      case 'blockquote': {
        const bq = tok as Tokens.Blockquote
        const children = mapBlocks(bq.tokens)
        let alert: AlertKind | undefined
        const first = children[0]
        if (first?.kind === 'paragraph' && first.children[0]?.kind === 'text') {
          const m = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:\n|$)/.exec(first.children[0].text)
          if (m) {
            alert = m[1] as AlertKind
            const rest = first.children[0].text.slice(m[0].length)
            if (rest) first.children[0] = { kind: 'text', text: rest }
            else first.children.shift()
            if (first.children.length === 0) children.shift()
          }
        }
        out.push({ kind: 'blockquote', alert, children })
        break
      }
      case 'list': {
        const list = tok as Tokens.List
        const items: ListItemNode[] = list.items.map(item => ({
          checked: item.task ? Boolean(item.checked) : undefined,
          children: mapBlocks(item.tokens),
        }))
        out.push({
          kind: 'list',
          ordered: list.ordered,
          start: typeof list.start === 'number' ? list.start : 1,
          items,
        })
        break
      }
      case 'table': {
        const tbl = tok as Tokens.Table
        out.push({
          kind: 'table',
          aligns: tbl.align.map(a => a ?? null),
          header: tbl.header.map(cell => mapInlines(cell.tokens)),
          rows: tbl.rows.map(row => row.map(cell => mapInlines(cell.tokens))),
        })
        break
      }
      case 'html': {
        const h = tok as Tokens.HTML
        const text = h.text.trim()
        if (text) out.push({ kind: 'paragraph', children: [{ kind: 'text', text }] })
        break
      }
      default:
        break
    }
  }
  return out
}

function parseBlocks(text: string): BlockNode[] {
  return mapBlocks(mdParser.lexer(text.replace(/\r\n?/g, '\n')))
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

function inferChapterFromFilename(filename: string): string | undefined {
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
