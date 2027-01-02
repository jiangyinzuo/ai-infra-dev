import {
  formatByteSize,
  type IndexerPackMode,
  type IndexerPackingComparison,
  type IndexerPackingVariant,
} from '../../features/kv-manager/kvManagerModel.ts'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './IndexerPackComparison.module.css'

interface Props {
  comparison: IndexerPackingComparison
  onSelectMode: (mode: IndexerPackMode) => void
}

function SlabPreview({
  variant,
  cmp,
  active,
  onSelect,
}: {
  variant: IndexerPackingVariant
  cmp: IndexerPackingComparison
  active: boolean
  onSelect: () => void
}) {
  const padPct = variant.padPercent
  const pagePct = cmp.strideBytes > 0 ? (variant.nativePageBytes / cmp.strideBytes) * 100 : 0
  const totalPayloadPct = variant.utilizationPercent
  const isPacked = variant.pagesPerSlab > 1

  return (
    <div
      className={`${styles.variantCard}${active ? ` ${styles.variantActive}` : ''}`}
      onClick={onSelect}
      role="button"
      tabIndex={0}
      aria-pressed={active}
      onKeyDown={e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          onSelect()
        }
      }}
    >
      <div className={styles.variantHead}>
        <div className={styles.variantTitleRow}>
          <strong>{variant.title}</strong>
          {active && <span className={styles.activeTag}>当前视图</span>}
        </div>
        <span className={styles.managerBadge}>{variant.managerLabel}</span>
      </div>

      <div className={styles.formulaMini}>
        <FormulaTip tip={`${variant.packFormulaNumeric}\n${variant.padFormulaNumeric}`} block>
          <code>{variant.packFormulaNumeric}</code>
        </FormulaTip>
        <code className={styles.formulaMiniSub}>{variant.blocksFormulaNumeric}</code>
      </div>

      <div className={styles.slabBox} aria-label={`${variant.title}物理块内部布局`}>
        {variant.pagesPerSlab <= 4 ? (
          Array.from({ length: variant.pagesPerSlab }, (_, idx) => {
            const odd = idx % 2 === 1
            const logicalTag = isPacked
              ? `逻辑块 ${variant.pagesPerSlab}k${idx === 0 ? '' : `+${idx}`}`
              : '逻辑块 k'
            return (
              <div
                key={`page-${idx}`}
                className={`${styles.pageSlice}${odd ? ` ${styles.pageSliceAlt}` : ''}`}
                style={{ height: `${pagePct}%` }}
                title={`Page ${idx}（${logicalTag}，${cmp.blockSize} tokens）：${cmp.indexerLayers} 层 × ${formatByteSize(cmp.indexerLayerBytes)} = ${formatByteSize(variant.nativePageBytes)}`}
              >
                <span className={styles.pageLabel}>
                  <b>Page {idx}</b>（{logicalTag}，{cmp.blockSize} token）
                </span>
                {pagePct >= 18 && (
                  <span className={styles.pageMeta}>
                    {cmp.indexerLayers} 层 × {formatByteSize(cmp.indexerLayerBytes)} = {formatByteSize(variant.nativePageBytes)}
                  </span>
                )}
              </div>
            )
          })
        ) : (
          <div className={styles.packedManyBox} style={{ height: `${totalPayloadPct}%` }}>
            <div className={styles.packedManyRow}>
              <b>Page 0</b>（{formatByteSize(variant.nativePageBytes)}）
            </div>
            <div className={styles.packedManyEllipsis}>
              ⋮ 共打包 {variant.pagesPerSlab} 个原生 {cmp.blockSize}-token 页（{formatByteSize(variant.payloadBytes)}）
            </div>
            <div className={styles.packedManyRow}>
              <b>Page {variant.pagesPerSlab - 1}</b>（{formatByteSize(variant.nativePageBytes)}）
            </div>
          </div>
        )}

        {variant.padBytes > 0 && (
          <div
            className={`${styles.padSlice}${variant.padPercent <= 10 ? ` ${styles.padSliceSmall}` : ''}`}
            style={{ height: `${padPct}%` }}
            title={`步长 PAD：${formatByteSize(variant.padBytes)}（${variant.padPercent.toFixed(2)}%）`}
          >
            {padPct >= 9 ? (
              <span>
                PAD {formatByteSize(variant.padBytes)}（{variant.padPercent.toFixed(1)}%）
              </span>
            ) : padPct >= 6 ? (
              <span>PAD {variant.padPercent.toFixed(1)}%</span>
            ) : null}
          </div>
        )}
      </div>

      <div className={styles.metricsList}>
        <div className={styles.metricRow}>
          <span>单块利用率</span>
          <FormulaTip tip={variant.padFormulaNumeric}>
            <b className={variant.utilizationPercent >= 80 ? styles.metricGood : styles.metricWarn}>
              {variant.utilizationPercent.toFixed(1)}%
              {padPct > 0 && padPct < 9 ? `（PAD ${formatByteSize(variant.padBytes)}）` : ''}
            </b>
          </FormulaTip>
        </div>
        <div className={styles.metricRow}>
          <span>Indexer 物理块</span>
          <b>{variant.blocksPerRequest} 块</b>
        </div>
        <div className={styles.metricRow}>
          <span>单请求总设备 KV</span>
          <b>
            {formatByteSize(variant.totalDeviceBytesPerReq)}（{variant.totalDeviceBlocksPerReq} 块）
          </b>
        </div>
      </div>
    </div>
  )
}

export function IndexerPackComparison({ comparison: cmp, onSelectMode }: Props) {
  const canPack = cmp.maxFeasiblePagesPerSlab > 1

  return (
    <div className={styles.wrap}>
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <span className={styles.prTag}>KVCache Layout 优化前后对比</span>
          <span className={styles.profilePill}>{cmp.profileLabel}</span>
          <span className={styles.stridePill}>
            统一 Slab 步长 {formatByteSize(cmp.strideBytes)}（对齐 {cmp.indexerAlignBytes} B）
          </span>
        </div>
        <a
          className={styles.prLink}
          href={cmp.prUrl}
          target="_blank"
          rel="noopener noreferrer"
          title={cmp.prTitle}
        >
          vllm-ascend PR #{cmp.prNumber} ↗
        </a>
      </div>

      <div className={styles.compareGrid}>
        <SlabPreview
          variant={cmp.baseline}
          cmp={cmp}
          active={cmp.activeMode === 'baseline'}
          onSelect={() => onSelectMode('baseline')}
        />

        <div className={styles.centerPanel}>
          <div className={styles.arrowBadge} aria-hidden="true">
            {canPack ? `1 页 → ${cmp.maxFeasiblePagesPerSlab} 页 / Slab` : '单页自动回退'}
          </div>

          {canPack ? (
            <div className={styles.deltaCard}>
              <div className={styles.deltaItem}>
                <span>单块 PAD 压缩</span>
                <strong>
                  {formatByteSize(cmp.baseline.padBytes)} → {formatByteSize(cmp.packed.padBytes)}
                </strong>
                <em>
                  利用率 {cmp.baseline.utilizationPercent.toFixed(1)}% → {cmp.packed.utilizationPercent.toFixed(1)}%
                </em>
              </div>
              <div className={styles.deltaItem}>
                <span>Indexer 物理块</span>
                <strong>
                  {cmp.baseline.blocksPerRequest} → {cmp.packed.blocksPerRequest} 块
                </strong>
                <em>节省 {cmp.savedIndexerBlocksPerReq} 块（−{((cmp.savedIndexerBlocksPerReq / cmp.baseline.blocksPerRequest) * 100).toFixed(1)}%）</em>
              </div>
              <div className={styles.deltaItem}>
                <span>单请求设备 HBM KV</span>
                <strong className={styles.deltaGood}>−{cmp.deviceKvReductionPercent.toFixed(2)}%</strong>
                <em>省 {formatByteSize(cmp.savedDeviceBytesPerReq)}（不改公共步长）</em>
              </div>
            </div>
          ) : (
            <div className={styles.fallbackCard}>
              <strong>Single-Page Fallback</strong>
              <p>
                当前统一步长 {formatByteSize(cmp.strideBytes)} 仅能装下 1 个 {formatByteSize(cmp.baseline.nativePageBytes)} 原生
                Indexer 页，自动回退单页布局（PAD {cmp.baseline.padPercent.toFixed(1)}%）。将 <code>tp_size</code> 调为 8 或 4
                可观察多页打包效果。
              </p>
            </div>
          )}

          <div className={styles.mechanismBox}>
            <div>
              <code>_pack_indexer_group()</code>：既有步长内按 <code>stride % (n × {cmp.indexerAlignBytes}B) == 0</code> 打包多页
            </div>
            <div>
              <code>IndexerManager</code>：保持逻辑 <code>block_size={cmp.blockSize}</code> 不变，完整保留 {cmp.blockSize}-token Automatic Prefix Caching 前缀复用
            </div>
            <div>
              <code>_split_packed_pages()</code>：将 1 个物理 Slab 零拷贝切回 {cmp.maxFeasiblePagesPerSlab} 个连续原生页视图
            </div>
          </div>
        </div>

        <SlabPreview
          variant={cmp.packed}
          cmp={cmp}
          active={cmp.activeMode === 'packed'}
          onSelect={() => onSelectMode('packed')}
        />
      </div>
    </div>
  )
}
