import type { AppPage } from '../features/storage.ts'
import styles from './SiteNav.module.css'

export function SiteNav({ page, onChange }: { page: AppPage; onChange: (next: AppPage) => void }) {
  return (
    <nav className={styles.nav} aria-label="页面导航">
      <div className={styles.brand}>
        <span className={styles.badge}>VISUALIZE</span>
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
          <span>并行与 KV 分布</span>
          <small>TP / SP / PCP / DCP</small>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={page === 'hisparse'}
          className={`${styles.tab}${page === 'hisparse' ? ` ${styles.tabActive}` : ''}`}
          onClick={() => onChange('hisparse')}
        >
          <span>HiSparse 入门图解</span>
          <small>结构 · 流程 · 算子</small>
        </button>
      </div>
    </nav>
  )
}
