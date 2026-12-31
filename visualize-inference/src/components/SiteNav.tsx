import type { AppPage } from '../features/storage.ts'
import styles from './SiteNav.module.css'

export function SiteNav({ page, onChange }: { page: AppPage; onChange: (next: AppPage) => void }) {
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
        <button
          type="button"
          role="tab"
          aria-selected={page === 'architecture'}
          className={`${styles.tab}${page === 'architecture' ? ` ${styles.tabActive}` : ''}`}
          onClick={() => onChange('architecture')}
        >
          模型结构
        </button>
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
