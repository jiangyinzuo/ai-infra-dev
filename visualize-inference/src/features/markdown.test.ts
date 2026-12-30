import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { parseMarkdownNote, sanitizeUrl } from './markdown.ts'
import { highlightCode } from './highlight.ts'

describe('markdown note parser', () => {
  it('extracts frontmatter, promotes H1 title without duplicating it, and parses rich blocks', () => {
    const md = `---
title: KV 池化笔记
summary: 记录 Key 坐标与去重规则
defaultOpen: false
---

# KV 池化笔记

这是一段包含 **加粗**、*斜体*、~~删除~~、\`put_step\`、公式 $O(N)$ 与 [链接](https://example.com) 的正文。

$$
dcp\\_rank = (tp\\_rank \\cdot pcp\\_size + pcp\\_rank) \\bmod dcp\\_size
$$

| 维度 | 说明 |
| :--- | ---: |
| \`dcp_rank\` | 上下文分片 |
| \`head_or_tp_rank\` | KV 头分片 |

> [!TIP]
> MLA 下 \`put_step == tp_size\`，全 TP 共享一份压缩 KV。

- [x] 已验证批量模式
- [ ] 待补充逐层流水
  - 子条目说明

\`\`\`python
key = f"{model}@dcp:{dcp_rank}"
\`\`\`
`
    const parsed = parseMarkdownNote(md, 'fallback')
    assert.equal(parsed.title, 'KV 池化笔记')
    assert.equal(parsed.summary, '记录 Key 坐标与去重规则')
    assert.equal(parsed.defaultOpen, false)
    // Duplicate H1 stripped from body
    assert.equal(parsed.blocks[0].kind, 'paragraph')
    assert.equal(parsed.blocks[1].kind, 'math')
    assert.equal(parsed.blocks[2].kind, 'table')
    if (parsed.blocks[2].kind === 'table') {
      assert.deepEqual(parsed.blocks[2].aligns, ['left', 'right'])
      assert.equal(parsed.blocks[2].rows.length, 2)
    }
    assert.equal(parsed.blocks[3].kind, 'blockquote')
    if (parsed.blocks[3].kind === 'blockquote') {
      assert.equal(parsed.blocks[3].alert, 'TIP')
    }
    assert.equal(parsed.blocks[4].kind, 'list')
    if (parsed.blocks[4].kind === 'list') {
      assert.equal(parsed.blocks[4].items.length, 2)
      assert.equal(parsed.blocks[4].items[0].checked, true)
      assert.equal(parsed.blocks[4].items[1].checked, false)
      assert.equal(parsed.blocks[4].items[1].children.length, 2) // paragraph + nested list
    }
    assert.equal(parsed.blocks[5].kind, 'code')
    if (parsed.blocks[5].kind === 'code') {
      assert.equal(parsed.blocks[5].lang, 'python')
    }
  })

  it('derives title from first H1 when frontmatter is absent and rejects unsafe javascript: URLs', () => {
    const md = `# 手写标题\n\n[坏链接](javascript:alert(1)) 与 [好链接](https://vllm.ai)`
    const parsed = parseMarkdownNote(md, 'note.md')
    assert.equal(parsed.title, '手写标题')
    assert.equal(parsed.blocks.length, 1)
    assert.equal(sanitizeUrl('javascript:alert(1)'), null)
    assert.equal(sanitizeUrl('https://vllm.ai'), 'https://vllm.ai')
  })

  it('infers chapter from filename prefix and promotes colon-terminated lead title', () => {
    const md = 'KeyMetadata元数据格式:\n\n常规：\n\n```python\nx = 1\n```\n'
    const parsed = parseMarkdownNote(md, 'kvpool-key-metadata.md')
    assert.equal(parsed.title, 'KeyMetadata元数据格式')
    assert.equal(parsed.chapter, 'kvPool')
    assert.equal(parsed.blocks[0].kind, 'paragraph')

    const exact = parseMarkdownNote('## put_step 的含义\n\n说明', 'kvpool.md')
    assert.equal(exact.chapter, 'kvPool')
  })

  it('highlights supported languages with highlight.js and falls back cleanly for plain text', () => {
    const html = highlightCode('class PoolKey:\n    return f"{self.chunk_hash}"', 'py')
    assert.ok(html && html.includes('hljs-keyword') && html.includes('hljs-title') && html.includes('hljs-string'))
    assert.equal(highlightCode('plain text', 'text'), null)
    assert.equal(highlightCode('unknown', 'nonexistent-lang'), null)
  })

  it('routes group-and-rank.md to controls chapter and parses nested ordered list + table', () => {
    const md = `Group：通信组。\n\n1. 同 dcp_group\n2. 不同 dcp_group\n    - 池化写入去重。\n\n| 通信组 | 组内卡数 |\n|---|---|\n| \`tp_group\` | \`tp_size\` |\n`
    const parsed = parseMarkdownNote(md, 'group-and-rank.md')
    assert.equal(parsed.chapter, 'controls')
    assert.equal(parsed.blocks[1].kind, 'list')
    if (parsed.blocks[1].kind === 'list') {
      assert.equal(parsed.blocks[1].ordered, true)
      assert.equal(parsed.blocks[1].items.length, 2)
      assert.equal(parsed.blocks[1].items[1].children.length, 2)
    }
    assert.equal(parsed.blocks[2].kind, 'table')
  })
})
