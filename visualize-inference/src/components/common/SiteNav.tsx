import { useState } from 'react'
import type { AppPage } from '../../features/common/storage.ts'
import styles from './SiteNav.module.css'

const ARCH_DECK_ITEMS: readonly {
  page: AppPage
  title: string
  scope: string
  accent: string
}[] = [
  {
    page: 'architecture-main',
    title: 'Main KV',
    scope: 'MHA，GQA，MQA，MLA，CSA，CSA2，KDA',
    accent: '#2d62c6',
  },
  {
    page: 'architecture-sparse',
    title: '稀疏注意力',
    scope: 'DSA/SFA，KPool + Tail，CSA QLI，CSA2 QSLI',
    accent: '#6d3fb3',
  },
]

export function SiteNav({ page, onChange }: { page: AppPage; onChange: (next: AppPage) => void }) {
  const [deckOpen, setDeckOpen] = useState(false)
  const isArchActive = page === 'architecture-main' || page === 'architecture-sparse'
  const activeArchTitle = page === 'architecture-sparse' ? '稀疏注意力' : 'Main KV'

  const selectArch = (next: AppPage) => {
    onChange(next)
    setDeckOpen(false)
  }

  return (
    <nav className={styles.nav} aria-label="页面导航">
      <div className={styles.brand}>
        <strong>推理引擎可视化</strong>
      </div>
      <div className={styles.tabs} role="tablist" aria-label="功能页面">
        <button
          type="button"
          role="tab"
          aria-selected={page === 'parallelism'}
          className={`${styles.tab}${page === 'parallelism' ? ` ${styles.tabActive}` : ''}`}
          onClick={() => onChange('parallelism')}
        >
          并行与 KV 分布
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={page === 'hisparse'}
          className={`${styles.tab}${page === 'hisparse' ? ` ${styles.tabActive}` : ''}`}
          onClick={() => onChange('hisparse')}
        >
          HiSparse
        </button>

        <div
          className={styles.deckTriggerWrap}
          onMouseEnter={() => setDeckOpen(true)}
          onMouseLeave={() => setDeckOpen(false)}
          onFocus={() => setDeckOpen(true)}
          onBlur={e => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
              setDeckOpen(false)
            }
          }}
        >
          <button
            type="button"
            role="tab"
            aria-selected={isArchActive}
            aria-haspopup="menu"
            aria-expanded={deckOpen}
            className={`${styles.tab}${isArchActive ? ` ${styles.tabActive}` : ''}`}
            onClick={() => {
              if (!isArchActive) {
                selectArch('architecture-main')
              } else {
                setDeckOpen(v => !v)
              }
            }}
          >
            <span>模型结构</span>
            {isArchActive && <em className={styles.activeSubTag}>{activeArchTitle}</em>}
            <i className={`${styles.chevron}${deckOpen ? ` ${styles.chevronOpen}` : ''}`} aria-hidden="true">
              ▾
            </i>
          </button>

          {deckOpen && (
            <div className={styles.deckBridge}>
              <div className={styles.deckPanel} role="menu" aria-label="模型结构分类">
                {ARCH_DECK_ITEMS.map(item => {
                  const selected = page === item.page
                  return (
                    <button
                      key={item.page}
                      type="button"
                      role="menuitemradio"
                      aria-checked={selected}
                      className={`${styles.deckCard}${selected ? ` ${styles.deckCardActive}` : ''}`}
                      onClick={() => selectArch(item.page)}
                    >
                      <div className={styles.deckCardHead}>
                        <i className={styles.deckDot} style={{ background: item.accent }} />
                        <strong>{item.title}</strong>
                      </div>
                      <span className={styles.deckScope}>{item.scope}</span>
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          role="tab"
          aria-selected={page === 'kvcache-manager'}
          className={`${styles.tab}${page === 'kvcache-manager' ? ` ${styles.tabActive}` : ''}`}
          onClick={() => onChange('kvcache-manager')}
        >
          KV Cache 管理
        </button>
      </div>
    </nav>
  )
}
