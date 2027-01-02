import { Fragment, memo, useMemo, useState, type ReactNode } from 'react'
import { renderToString } from 'katex'
import { highlightCode } from '../../features/common/highlight.ts'
import { parseMarkdownNote, type BlockNode, type InlineNode } from '../../features/common/markdown.ts'
import styles from './MarkdownNotes.module.css'

// 自动读取 src/notes/*.md（支持开发态热更新，并打包进单文件离线 index.html）
const rawNoteModules = import.meta.glob<string>('../../notes/*.md', {
  query: '?raw',
  import: 'default',
  eager: true,
})

interface NoteEntry {
  id: string
  filename: string
  raw: string
}

const discoveredNotes: NoteEntry[] = Object.entries(rawNoteModules)
  .map(([path, raw]) => {
    const filename = path.split('/').pop() ?? path
    return { id: filename, filename, raw }
  })
  .sort((a, b) => a.filename.localeCompare(b.filename, undefined, { numeric: true }))

const alertClasses: Record<NonNullable<Extract<BlockNode, { kind: 'blockquote' }>['alert']>, string> = {
  NOTE: styles.alertNOTE,
  TIP: styles.alertTIP,
  IMPORTANT: styles.alertIMPORTANT,
  WARNING: styles.alertWARNING,
  CAUTION: styles.alertCAUTION,
}

const alertTitles: Record<NonNullable<Extract<BlockNode, { kind: 'blockquote' }>['alert']>, string> = {
  NOTE: 'NOTE · 说明',
  TIP: 'TIP · 提示',
  IMPORTANT: 'IMPORTANT · 要点',
  WARNING: 'WARNING · 注意',
  CAUTION: 'CAUTION · 警告',
}

function renderKatex(expr: string, displayMode: boolean): string {
  return renderToString(expr, { output: 'mathml', displayMode, throwOnError: false })
}

function renderInlines(nodes: InlineNode[], keyPrefix: string): ReactNode {
  return nodes.map((node, idx) => {
    const key = `${keyPrefix}-${idx}`
    switch (node.kind) {
      case 'text':
        return <Fragment key={key}>{node.text}</Fragment>
      case 'code':
        return <code key={key}>{node.text}</code>
      case 'math':
        return (
          <span
            key={key}
            className={styles.mathInline}
            dangerouslySetInnerHTML={{ __html: renderKatex(node.expr, false) }}
          />
        )
      case 'strong':
        return <strong key={key}>{renderInlines(node.children, key)}</strong>
      case 'em':
        return <em key={key}>{renderInlines(node.children, key)}</em>
      case 'del':
        return <del key={key}>{renderInlines(node.children, key)}</del>
      case 'link': {
        const external = /^https?:/i.test(node.href)
        return (
          <a
            key={key}
            href={node.href}
            target={external ? '_blank' : undefined}
            rel={external ? 'noreferrer noopener' : undefined}
          >
            {renderInlines(node.children, key)}
          </a>
        )
      }
      case 'image':
        return <img key={key} src={node.src} alt={node.alt} loading="lazy" />
      case 'break':
        return <br key={key} />
      default: {
        const exhaustive: never = node
        return exhaustive
      }
    }
  })
}

function renderBlocks(blocks: BlockNode[], keyPrefix: string): ReactNode {
  return blocks.map((block, idx) => {
    const key = `${keyPrefix}-${idx}`
    switch (block.kind) {
      case 'heading': {
        const Tag = `h${Math.min(6, Math.max(1, block.level))}` as 'h1' | 'h2' | 'h3' | 'h4' | 'h5' | 'h6'
        return <Tag key={key}>{renderInlines(block.children, key)}</Tag>
      }
      case 'paragraph':
        return <p key={key}>{renderInlines(block.children, key)}</p>
      case 'code': {
        const highlighted = highlightCode(block.code, block.lang)
        return (
          <div key={key} className={styles.codeWrap}>
            {block.lang && <span className={styles.codeLang}>{block.lang}</span>}
            <pre>
              {highlighted !== null ? (
                <code className="hljs" dangerouslySetInnerHTML={{ __html: highlighted }} />
              ) : (
                <code>{block.code}</code>
              )}
            </pre>
          </div>
        )
      }
      case 'math':
        return (
          <div
            key={key}
            className={styles.mathBlock}
            dangerouslySetInnerHTML={{ __html: renderKatex(block.expr, true) }}
          />
        )
      case 'hr':
        return <hr key={key} />
      case 'blockquote': {
        const alertCls = block.alert ? alertClasses[block.alert] : ''
        return (
          <blockquote key={key} className={alertCls || undefined}>
            {block.alert && <span className={styles.alertLabel}>{alertTitles[block.alert]}</span>}
            {renderBlocks(block.children, key)}
          </blockquote>
        )
      }
      case 'list': {
        const ListTag = block.ordered ? 'ol' : 'ul'
        return (
          <ListTag key={key} start={block.ordered && block.start !== 1 ? block.start : undefined}>
            {block.items.map((item, iIdx) => {
              const itemKey = `${key}-li-${iIdx}`
              if (item.checked !== undefined) {
                return (
                  <li key={itemKey} className={styles.taskItem}>
                    <input type="checkbox" checked={item.checked} readOnly tabIndex={-1} />
                    <div>{renderBlocks(item.children, itemKey)}</div>
                  </li>
                )
              }
              return <li key={itemKey}>{renderBlocks(item.children, itemKey)}</li>
            })}
          </ListTag>
        )
      }
      case 'table':
        return (
          <div key={key} className={styles.tableWrap}>
            <table>
              <thead>
                <tr>
                  {block.header.map((cell, cIdx) => (
                    <th key={`${key}-th-${cIdx}`} style={{ textAlign: block.aligns[cIdx] ?? undefined }}>
                      {renderInlines(cell, `${key}-th-${cIdx}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {block.rows.map((row, rIdx) => (
                  <tr key={`${key}-tr-${rIdx}`}>
                    {row.map((cell, cIdx) => (
                      <td key={`${key}-td-${rIdx}-${cIdx}`} style={{ textAlign: block.aligns[cIdx] ?? undefined }}>
                        {renderInlines(cell, `${key}-td-${rIdx}-${cIdx}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      default: {
        const exhaustive: never = block
        return exhaustive
      }
    }
  })
}

const MarkdownBody = memo(function MarkdownBody({ blocks }: { blocks: BlockNode[] }) {
  return <div className={styles.body}>{renderBlocks(blocks, 'md')}</div>
})

function MarkdownNoteCard({
  content,
  title,
  summary,
  filename,
  defaultOpen = false,
  open: controlledOpen,
  onToggle,
}: {
  content: string
  title?: string
  summary?: string
  filename?: string
  defaultOpen?: boolean
  open?: boolean
  onToggle?: () => void
}) {
  const parsed = useMemo(
    () => parseMarkdownNote(content, title ?? filename?.replace(/\.md$/i, '') ?? '笔记'),
    [content, title, filename],
  )
  const [innerOpen, setInnerOpen] = useState(defaultOpen || parsed.defaultOpen)
  const isOpen = controlledOpen ?? innerOpen
  const toggle = () => {
    if (onToggle) onToggle()
    else setInnerOpen(v => !v)
  }

  const displayTitle = title ?? parsed.title
  const displaySummary = summary ?? parsed.summary

  return (
    <article className={`${styles.card}${isOpen ? ` ${styles.cardOpen}` : ''}`}>
      <button
        type="button"
        className={styles.header}
        aria-expanded={isOpen}
        onClick={toggle}
      >
        <span className={styles.headerMain}>
          <span className={styles.badge}>笔记</span>
          <span className={styles.title}>{displayTitle}</span>
          {displaySummary && <span className={styles.summary}>{displaySummary}</span>}
        </span>
        <span className={styles.headerRight}>
          {filename && <span className={styles.fileTag}>{filename}</span>}
          <span className={styles.toggle}>{isOpen ? '收起 ▴' : '展开 ▾'}</span>
        </span>
      </button>
      {isOpen && <MarkdownBody blocks={parsed.blocks} />}
    </article>
  )
}

export function MarkdownNotes({
  chapter,
  embedded = false,
  className,
}: {
  chapter?: string
  embedded?: boolean
  className?: string
}) {
  const notes = useMemo(
    () =>
      discoveredNotes.filter(note => {
        const parsed = parseMarkdownNote(note.raw, note.filename)
        return chapter ? parsed.chapter === chapter : !parsed.chapter
      }),
    [chapter],
  )

  const [openMap, setOpenMap] = useState<Record<string, boolean>>(() => {
    const init: Record<string, boolean> = {}
    for (const note of discoveredNotes) {
      init[note.id] = parseMarkdownNote(note.raw, note.filename).defaultOpen
    }
    return init
  })

  if (!notes.length) return null

  const anyOpen = notes.some(n => openMap[n.id])
  const toggleAll = () => {
    const nextState = !anyOpen
    const next: Record<string, boolean> = { ...openMap }
    for (const n of notes) next[n.id] = nextState
    setOpenMap(next)
  }

  return (
    <section
      className={[embedded ? styles.embeddedSection : styles.section, className].filter(Boolean).join(' ')}
      id={chapter ? `study-notes-${chapter}` : 'study-notes'}
      aria-label="手写 Markdown 笔记"
    >
      {notes.length > 1 && (
        <div className={embedded ? styles.embeddedBar : styles.sectionBar}>
          <div className={styles.sectionHeading}>
            {embedded ? <strong>相关笔记（{notes.length} 篇）</strong> : <>
              <h2>手写笔记</h2>
              <span>共 {notes.length} 篇 · 源码位于 <code>src/notes/*.md</code></span>
            </>}
          </div>
          <button type="button" className={styles.batchBtn} onClick={toggleAll}>
            {anyOpen ? '全部折叠' : '全部展开'}
          </button>
        </div>
      )}
      {notes.map(note => (
        <MarkdownNoteCard
          key={note.id}
          content={note.raw}
          filename={note.filename}
          open={Boolean(openMap[note.id])}
          onToggle={() => setOpenMap(prev => ({ ...prev, [note.id]: !prev[note.id] }))}
        />
      ))}
    </section>
  )
}
