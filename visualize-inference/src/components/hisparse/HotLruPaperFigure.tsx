import type { HiSparseTopology } from '../../features/hisparse/hisparseOverview.ts'
import styles from './HotLruPaperFigure.module.css'

interface Props {
  topo: HiSparseTopology
}

export function HotLruPaperFigure({ topo }: Props) {
  const {
    blockSize,
    hotSlots,
    residentBlocks,
    hostBlocks,
    sparseStep,
    layerRole,
    layerIndex,
    groupId,
    leaderLayerIndex,
    numLayers,
    indexGroupSize,
    gpuCopyBlockIds,
    hostPrefixBlocks,
    topK,
    hotPaddingRows,
    allOnDevice,
  } = topo
  const {
    capacity,
    decodeStepNum,
    queryToken,
    predictedToken,
    seqLen,
    selectedTokens,
    residentHits,
    hotHits,
    hostMisses,
    overflowTokens,
    initialHotTags,
    initialLruSlots,
    finalLruSlots,
    lruSegmentCounts,
    ubHashEntries,
    ubHashSize,
    ubHashTable,
    hmaPageIds,
    swapEntries,
  } = sparseStep

  const isFollower = layerRole === 'follower'
  const hotPages = hmaPageIds.length
  const totalBlocks = hostBlocks.length
  const groupEndLayer = Math.min(numLayers - 1, leaderLayerIndex + indexGroupSize - 1)
  const numGroups = Math.ceil(numLayers / indexGroupSize)
  const ratioLabel = (capacity / topK).toFixed(1).replace(/\.0$/, '')
  const fixedTopKSlots: (number | null)[] = Array.from(
    { length: Math.max(topK, selectedTokens.length) },
    (_, i) => selectedTokens[i] ?? null,
  )

  // Highlight blocks touched by live Top-K selection
  const resHitBlockSet = new Set(residentHits.map(t => Math.floor(t / blockSize)))
  const coldBlockSet = new Set([...hotHits, ...hostMisses].map(t => Math.floor(t / blockSize)))
  const swapBySlot = new Map(swapEntries.map(e => [e.slot, e]))

  const shownBlockIds =
    totalBlocks <= 5
      ? Array.from({ length: totalBlocks }, (_, i) => i)
      : [0, 1, -1, totalBlocks - 2, totalBlocks - 1]

  return (
    <figure className={styles.paperFig} aria-label="Hot KV 缓冲池内存归属（Host DRAM / NPU HBM / 片上 UB）与 LRU 管理结构图">
      <figcaption className={styles.figCap}>
        <div className={styles.capLeft}>
          <span className={styles.figNum}>Fig.</span>
          <strong>Hot KV 缓冲池管理结构与内存归属（Host DRAM vs NPU HBM vs AIV 片上 UB）</strong>
          <span className={styles.capScope}>
            Decode 第 {decodeStepNum} 步（Query = Token {queryToken} → 预测 Token {predictedToken}，seq_len = {seqLen}）· Layer {layerIndex}（IndexGroup {groupId} {isFollower ? `Follower · 复用 Layer ${leaderLayerIndex} 不改 LRU` : 'Leader · 更新 LRU'}）
          </span>
        </div>
        <code className={styles.capKernel}>
          {isFollower ? 'Follower: reuse _SharedTopKState + gather_rows' : 'Leader: hisparse_resolve_residency'}
        </code>
      </figcaption>

      {/* Tier 1: Host DRAM (CPU Control Plane + Pinned Staging + KV Source) */}
      <div className={styles.domainDram}>
        <div className={styles.domainHeader}>
          <span className={styles.domainTagDram}>Host DRAM（CPU 内存 / 锁页内存）</span>
          <span className={styles.domainSub}>仅承担控制面逻辑分配、KV 源存储与异步统计/失效暂存；Decode 查表路径零 CPU 参与</span>
        </div>

        <div className={styles.dramGrid}>
          <div className={styles.box}>
            <div className={styles.boxTitle}>
              <code>HiSparseHotManager &amp; Coordinator</code>
              <span>Scheduler CPU · 内部输入</span>
            </div>
            <div className={styles.boxLine}>
              单步稀疏选 <code>K={topK}</code>（<code>index_topk</code>）≠ Hot 槽位 <code>C={capacity}</code>（<code>C={ratioLabel}×K</code>，HMA 租借 <code>⌈C/B⌉={hotPages}</code> 页{hotPaddingRows > 0 ? `，含 ${hotPaddingRows} 个未对齐 pad 行` : ''}）；BlockPool 留存/晋升 <code>{gpuCopyBlockIds.length}</code> 块{gpuCopyBlockIds.length > 0 ? ` (Block 0..${gpuCopyBlockIds[gpuCopyBlockIds.length - 1]})` : '（仅剩 2 块尾页）'}；Host 前缀命中 <code>{hostPrefixBlocks}</code> 块{allOnDevice ? '；all_context_pages_on_device=True' : ''}。
            </div>
          </div>

          <div className={styles.box}>
            <div className={styles.boxTitle}>
              <code>host_cache (HiSparseHostPool)</code>
              <span>Pinned DRAM + DVA</span>
            </div>
            <div className={styles.boxLine}>
              全量 KV 源数据。本步读取：
              {hostMisses.length > 0 ? (
                <code className={styles.badgeMissInline}>
                  host_row [{hostMisses.join(', ')}] → 回填 {hostMisses.length} 行
                </code>
              ) : (
                <code className={styles.badgeIdleInline}>0 miss（本步无需读取 Host）</code>
              )}
            </div>
          </div>

          <div className={styles.box}>
            <div className={styles.boxTitle}>
              <code>swap_stats_host &amp; flags staging</code>
              <span>Pinned CPU</span>
            </div>
            <div className={styles.boxLine}>
              <code>swap_stats_host[2]</code> 异步 D2H 上报命中/缺失；<code>RecycledGroupInvalidator</code> 暂存位图 <code>flags</code> 异步 H2D 清空过期 Hot Tag（置 <code>-1</code>）。
            </div>
          </div>
        </div>
      </div>

      {/* Cross-tier Bus: Host DRAM <-> NPU HBM */}
      <div className={styles.busRow} aria-hidden="true">
        <span className={styles.busItem}>↓ 控制面 H2D：<code>hot_block_table</code> / <code>resident_block_table</code> / <code>recycled flags</code></span>
        <span className={hostMisses.length > 0 ? styles.busItemActive : styles.busItemMuted}>
          {hostMisses.length > 0
            ? `↓ 数据面 DVA/H2D（本步触发）：host_cache[${hostMisses.join(',')}] → hot_cache`
            : '↓ 数据面 DVA/H2D：本步 swap_counts = 0（无 Host 搬运）'}
        </span>
        <span className={styles.busItem}>↑ 统计 D2H：<code>swap_stats</code> → <code>swap_stats_host</code></span>
      </div>

      {/* Tier 2: NPU HBM (Data Plane Resident Metadata + Backing Storage) */}
      <div className={styles.domainHbm}>
        <div className={styles.domainHeader}>
          <span className={styles.domainTagHbm}>NPU HBM（数据面常驻元数据 + 物理缓存）</span>
          <span className={styles.domainSub}>Decode 全流程驻留 NPU 显存，支持 FULL ACL Graph 零 CPU 捕获回放</span>
        </div>

        <div className={styles.hbmGrid}>
          {/* Column 1: Block Page Tables in HBM */}
          <div className={styles.col}>
            <div className={styles.colHead}>1. 页表查表（Block 粒度 · HBM）</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>global_indices[0..{fixedTopKSlots.length - 1}]</code>
                <span>int32 [R, {topK}]</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>[k]</th>
                    {fixedTopKSlots.map((_, i) => (
                      <th key={`gk-${i}`}>[{i}]</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>token</th>
                    {fixedTopKSlots.map((tok, i) => {
                      if (tok === null) {
                        return (
                          <td key={`gv-${i}`} className={styles.cellNull} title="未填满槽位 (-1)">
                            -1
                          </td>
                        )
                      }
                      const st = sparseStep.tokenStatusMap[tok]
                      const cls =
                        st === 'resident_hit'
                          ? styles.cellResActive
                          : st === 'hot_hit'
                            ? styles.cellTag
                            : st === 'overflow'
                              ? styles.ubOverCell
                              : styles.cellRefill
                      return (
                        <td key={`gv-${i}`} className={cls}>
                          {tok}
                        </td>
                      )
                    })}
                  </tr>
                </tbody>
              </table>
              <div className={styles.boxNote}>
                本步共选 <code>{selectedTokens.length}/{topK}</code>（含 Resident {residentHits.length} + Hot {hotHits.length} + Miss {hostMisses.length}）；Hot 槽位 <code>C={capacity}</code> 为 <code>{ratioLabel}×K</code>，留出 <code>{Math.max(0, capacity - topK)}</code> 槽跨步 LRU 缓冲。
              </div>
            </div>

            <div className={styles.downArrow} aria-hidden="true">↓ 优先查 Resident（快路径）</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>resident_block_table</code>
                <span>int32 [S, N_blk]</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>blk</th>
                    {shownBlockIds.map((b, i) => (
                      <th key={`rb-${i}`}>{b === -1 ? '…' : b}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>page</th>
                    {shownBlockIds.map((b, i) => {
                      if (b === -1) return <td key={`rv-${i}`} className={styles.muted}>…</td>
                      const blk = residentBlocks[b]
                      const isRes = blk && blk.state !== 'released'
                      const hit = isRes && resHitBlockSet.has(b)
                      return (
                        <td
                          key={`rv-${i}`}
                          className={hit ? styles.cellResActive : isRes ? styles.cellRes : styles.cellNull}
                          title={
                            blk?.state === 'pinned'
                              ? 'ACTIVE_TAIL_PAGES (=2) 硬 Pin 活跃尾页'
                              : blk?.isRevivedCopy
                                ? 'Host 前缀命中后经 _revive_gpu_copies 复活的 GPU Copy'
                                : blk?.state === 'gpu_copy'
                                  ? 'BlockPool 尾优先 unpin 留存 / _promote_imported_pages 晋升的存活 GPU Copy'
                                  : '已被 BlockPool 驱逐（null_block = 0）'
                          }
                        >
                          {blk?.state === 'pinned'
                            ? 'Pin'
                            : blk?.isRevivedCopy
                              ? 'Revive'
                              : blk?.state === 'gpu_copy'
                                ? 'Copy'
                                : '0'}
                        </td>
                      )
                    })}
                  </tr>
                </tbody>
              </table>
              <div className={styles.boxNote}>
                本步 Resident Hit：
                {residentHits.length > 0 ? (
                  <code>[{residentHits.join(', ')}]</code>
                ) : (
                  <span className={styles.muted}>无</span>
                )}
                （跳过 Hot / LRU）
              </div>
            </div>

            <div className={styles.downArrow} aria-hidden="true">↓ page == 0 (null_block) → 查 Host 键</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>source_block_table</code>
                <span>int32 [R, N_blk]</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>blk</th>
                    {shownBlockIds.map((b, i) => (
                      <th key={`sb-${i}`}>{b === -1 ? '…' : b}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>host_page</th>
                    {shownBlockIds.map((b, i) => (
                      <td
                        key={`sv-${i}`}
                        className={b === -1 ? styles.muted : coldBlockSet.has(b) ? styles.cellColdHit : ''}
                      >
                        {b === -1 ? '…' : `Host ${b}`}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
              <div className={styles.formula}>
                host_row = source_block_table[req, blk] × {blockSize} + off
              </div>
            </div>
          </div>

          <div className={styles.colArrow} aria-hidden="true">
            <span>cold<br />({ubHashEntries.length})</span>
            <b>→</b>
          </div>

          {/* Column 2: Embedded On-Chip UB Open-Addressing Hash Table + HBM 1D Dense Arrays */}
          <div className={styles.col}>
            <div className={styles.colHead}>2. 片上 UB 哈希表（反查）+ HBM 1D 稠密数组</div>

            {/* Tier 3: AIV On-Chip UB (__ubuf__, Transient Open-Addressing Linear-Probing Hash Table) */}
            <div className={styles.domainUb}>
              <div className={styles.domainUbHead}>
                <span className={styles.domainTagUb}>AIV 片上 UB（__ubuf__ SRAM · 单步瞬态）</span>
                <span>{isFollower ? 'Follower 层跳过 Resolver' : `Open-Addressing Hash Table（H=${ubHashSize} 桶）`}</span>
              </div>
              {isFollower ? (
                <div className={styles.boxLine}>
                  <b>Layer {layerIndex}（Follower）不执行 <code>hisparse_resolve_residency</code></b>：直接复用 Layer {leaderLayerIndex} 写入 HBM <code>_SharedTopKState</code> 的结果，跳过 UB 哈希表与 LRU 计算。
                </div>
              ) : (
                <>
                  <div className={styles.formula}>
                    h₀ = (host_row × 2654435761U) &amp; {ubHashSize - 1} · 冲突线性探测 h = (h+1) % {ubHashSize}
                  </div>
                  <div className={styles.ubHashScroll}>
                    <table className={styles.ubHashTbl} aria-label="AIV 片上 UB 开放寻址哈希表">
                      <thead>
                        <tr>
                          <th scope="row">bucket h</th>
                          {ubHashTable.map(b => (
                            <th key={`bh-${b.bucket}`} className={b.probeSteps > 0 ? styles.ubProbeHead : ''}>
                              {b.bucket}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <th scope="row">keys[h]</th>
                          {ubHashTable.map(b => {
                            const cls =
                              b.kind === 'hit'
                                ? styles.cellTag
                                : b.kind === 'miss'
                                  ? styles.cellRefill
                                  : b.kind === 'overflow'
                                    ? styles.ubOverCell
                                    : styles.cellNull
                            const tip =
                              b.key === null
                                ? `桶 ${b.bucket}：空（keys[${b.bucket}] = -1）`
                                : b.probeSteps > 0
                                  ? `host_row ${b.key}：h₀=${b.homeBucket} 碰撞，线性探测 +${b.probeSteps} 步落入桶 ${b.bucket}`
                                  : `host_row ${b.key}：h₀=${b.homeBucket} 直接命中桶 ${b.bucket}`
                            return (
                              <td key={`bk-${b.bucket}`} className={cls} title={tip}>
                                {b.key === null ? '-1' : b.key}
                                {b.probeSteps > 0 && (
                                  <small className={styles.probeNote}>h₀={b.homeBucket}→+{b.probeSteps}</small>
                                )}
                              </td>
                            )
                          })}
                        </tr>
                        <tr>
                          <th scope="row">values[h]</th>
                          {ubHashTable.map(b => {
                            const cls =
                              b.kind === 'hit'
                                ? styles.cellTag
                                : b.kind === 'miss'
                                  ? styles.cellRefill
                                  : b.kind === 'overflow'
                                    ? styles.ubOverCell
                                    : styles.cellNull
                            return (
                              <td key={`bv-${b.bucket}`} className={cls}>
                                {b.kind === 'empty'
                                  ? '∞'
                                  : b.kind === 'hit'
                                    ? `H|s${b.slot}`
                                    : b.kind === 'miss'
                                      ? `M|s${b.slot}`
                                      : 'OVF'}
                              </td>
                            )
                          })}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                  <div className={styles.boxNote}>
                    先将本步 {ubHashEntries.length} 个 cold <code>host_row</code> 插入 UB 哈希表去重，再由 512 线程并行扫下方 <b>数组</b> <code>dgi[0..{capacity - 1}]</code> 反查本表（<code>H|s</code>=<code>kHit|slot</code>，<code>M|s</code>=<code>kMiss|slot</code>，真实核 <code>H=16384</code>）。
                  </div>
                </>
              )}
            </div>

            <div className={styles.downArrow} aria-hidden="true">
              {isFollower
                ? `↓ 共享 IndexGroup ${groupId} 终态数组（只读，不修改）`
                : '↑ 512 线程并行扫 dgi[slot] 反查 UB 哈希表 · 缺失回写 dgi[victim]'}
            </div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>device_global_indices[0..{capacity - 1}]</code>
                <span>int32[S, {capacity}] · 1D 数组{isFollower ? ` · 复用 L${leaderLayerIndex}` : ''}</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>[slot]</th>
                    {hotSlots.map(s => (
                      <th key={s.slotIndex}>[{s.slotIndex}]</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {!isFollower && (
                    <tr>
                      <th>before</th>
                      {initialHotTags.map((t, i) => (
                        <td key={`ib-${i}`} className={styles.cellBefore}>
                          {t === null ? '-1' : t}
                        </td>
                      ))}
                    </tr>
                  )}
                  <tr>
                    <th>{isFollower ? 'shared' : 'after'}</th>
                    {hotSlots.map(s => {
                      const cls =
                        s.status === 'hit'
                          ? styles.cellTag
                          : s.status === 'refilled'
                            ? styles.cellRefill
                            : s.token === null
                              ? styles.cellNull
                              : ''
                      return (
                        <td key={`ia-${s.slotIndex}`} className={cls}>
                          {s.token === null ? '-1' : s.token}
                          {!isFollower && s.status === 'refilled' && (
                            <small className={styles.evictNote}>
                              {s.prevToken !== null ? `(踢${s.prevToken})` : '(填空)'}
                            </small>
                          )}
                        </td>
                      )
                    })}
                  </tr>
                </tbody>
              </table>
            </div>

            <div className={styles.downArrow} aria-hidden="true">
              {isFollower ? `↓ 复用 Layer ${leaderLayerIndex} 更新后的 lru_slots（不重排）` : '↓ 命中保序移至队尾 · 缺失从 pos 0 弹 victim'}
            </div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>lru_slots[0..{capacity - 1}]</code>
                <span>int16[S, {capacity}] · 1D 数组{isFollower ? ' · 只读复用' : ''}</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>[pos]</th>
                    {initialLruSlots.map((_, i) => (
                      <th key={`lp-${i}`}>[{i}]</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {!isFollower && (
                    <tr>
                      <th>before</th>
                      {initialLruSlots.map((slotId, i) => (
                        <td key={`lb-${i}`} className={styles.cellBefore}>{slotId}</td>
                      ))}
                    </tr>
                  )}
                  <tr>
                    <th>{isFollower ? 'shared' : 'after'}</th>
                    {finalLruSlots.map((slotId, idx) => {
                      const isUntouched = idx < lruSegmentCounts.untouched
                      const isRefilled =
                        idx >= lruSegmentCounts.untouched &&
                        idx < lruSegmentCounts.untouched + lruSegmentCounts.refilled
                      const cls = isRefilled
                        ? styles.cellRefill
                        : !isUntouched
                          ? styles.cellMru
                          : idx === 0
                            ? styles.cellLru
                            : ''
                      return (
                        <td key={`la-${idx}`} className={cls}>
                          {slotId}
                        </td>
                      )
                    })}
                  </tr>
                </tbody>
              </table>
              <div className={styles.lruAxis}>
                <span>▲ pos 0 = LRU（下步优先淘汰）</span>
                <span>pos {capacity - 1} = MRU（最近命中）▲</span>
              </div>
              <div className={styles.lruPartition}>
                <span>未触及 ({lruSegmentCounts.untouched})</span>
                <span className={styles.partMiss}>新回填 ({lruSegmentCounts.refilled})</span>
                <span className={styles.partHit}>命中 MRU ({lruSegmentCounts.hits})</span>
              </div>
              <div className={styles.boxNote}>
                HBM <code>swap_stats[2]</code>：<code>hits += {hotHits.length}</code>，<code>misses += {hostMisses.length}</code>
                {overflowTokens.length > 0 && (
                  <span className={styles.overflowWarn}> · 超出 C={capacity} 溢出: [{overflowTokens.join(', ')}]</span>
                )}
              </div>
            </div>
          </div>

          <div className={styles.colArrow} aria-hidden="true">
            <span>slot_id<br />&amp; swaps</span>
            <b>→</b>
          </div>

          {/* Column 3: Slot->HMA Translation & Swap Plan in HBM */}
          <div className={styles.col}>
            <div className={styles.colHead}>3. 物理页翻译与回填计划（HBM）</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>hot_block_table</code>
                <span>int32 [R, ⌈C/B⌉={hotPages}]</span>
              </div>
              <table className={styles.tbl}>
                <thead>
                  <tr>
                    <th>slot // {blockSize}</th>
                    {hmaPageIds.map((_, i) => (
                      <th key={`hb-${i}`}>{i}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>hma_page</th>
                    {hmaPageIds.map((pg, i) => (
                      <td key={`hp-${i}`} className={styles.cellPage}>
                        #{pg}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
              <div className={styles.formula}>
                phys_row = hot_block_table[req, slot//{blockSize}] × {blockSize} + slot%{blockSize}
              </div>
            </div>

            <div className={styles.downArrow} aria-hidden="true">↓ 非连续 HMA 物理块承载扁平逻辑槽</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>hot_cache (Layer {layerIndex})</code>
                <span>HMA Backing [{hotPages} pages × {blockSize} rows]</span>
              </div>
              <div className={styles.hmaGrid}>
                {hmaPageIds.map((pg, pIdx) => {
                  const startSlot = pIdx * blockSize
                  const endSlot = Math.min(capacity, startSlot + blockSize)
                  const pageSlots = hotSlots.slice(startSlot, endSlot)
                  const padCount = Math.max(0, startSlot + blockSize - endSlot)
                  return (
                    <div key={pg} className={styles.hmaPage}>
                      <div className={styles.hmaPageHead}>HMA Page #{pg}</div>
                      <div className={styles.hmaRows}>
                        {pageSlots.map(s => {
                          const sw = swapBySlot.get(s.slotIndex)
                          const rowCls =
                            s.status === 'refilled'
                              ? `${styles.hmaRow} ${styles.hmaRowMiss}`
                              : s.status === 'hit'
                                ? `${styles.hmaRow} ${styles.hmaRowHit}`
                                : styles.hmaRow
                          return (
                            <span key={s.slotIndex} className={rowCls}>
                              slot {s.slotIndex} → {s.token === null ? 'empty' : `row ${s.token}`}
                              {sw ? ' ★' : ''}
                            </span>
                          )
                        })}
                        {Array.from({ length: padCount }, (_, pi) => (
                          <span
                            key={`pad-${pi}`}
                            className={`${styles.hmaRow} ${styles.hmaRowPad}`}
                            title="C 不能整除 block_size 时的未用对齐行（vLLM runtime.py:184 padding = -C % B）"
                          >
                            pad（未对齐）
                          </span>
                        ))}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={styles.downArrow} aria-hidden="true">↓ 缺失项压缩写入回填队列</div>

            <div className={styles.box}>
              <div className={styles.boxTitle}>
                <code>_SharedTopKState</code>
                <span>swap_counts = {swapEntries.length}</span>
              </div>
              {swapEntries.length === 0 ? (
                <div className={styles.boxNote}>
                  <code>swap_counts[req] = 0</code>（全命中 / 无回填，跳过 <code>gather_rows</code>）
                </div>
              ) : (
                <table className={styles.tbl}>
                  <thead>
                    <tr>
                      <th>swap_host</th>
                      <th>→ slot</th>
                      <th>swap_device (phys)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {swapEntries.map(e => (
                      <tr key={e.slot}>
                        <td className={styles.cellRefill}>host_row {e.hostRow}</td>
                        <td>slot {e.slot}</td>
                        <td className={styles.cellPage}>#{e.hmaPage}·{e.slot % blockSize} ({e.physRow})</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </div>
      </div>

      <div className={styles.figFoot}>
        容量关系：<code>device_buffer_size (C) ≥ max_decode_query_len × index_topk (K)</code>，vLLM 默认 <code>C = (max_query_len + 1) × K</code>（单 Query 默认 <code>2K</code>，如线上 MTP 典型 <code>K=2048, C=10240=5K</code>），上限 <code>32768</code>（<code>int16</code> 槽索引）。
        {' '}
        {indexGroupSize === 1 ? (
          <>
            分层归属：当前共 <code>{numLayers}</code> 层 = <code>{numGroups}</code> 个独立 IndexGroup，<code>Layer {layerIndex}</code> 独占一份 HBM 状态。
          </>
        ) : (
          <>
            分层归属：当前共 <code>{numLayers}</code> 层（1+3 共享，<code>{numGroups}</code> 组），<code>IndexGroup {groupId}</code>（<code>Layer {leaderLayerIndex} Leader</code>
            {groupEndLayer > leaderLayerIndex ? <> + <code>Layer {leaderLayerIndex + 1}..{groupEndLayer} Followers</code></> : null}
            ）共享 HBM <code>dgi[]</code> / <code>lru_slots[]</code> / <code>_SharedTopKState</code>，仅 Leader 更新 LRU。
          </>
        )}
      </div>
    </figure>
  )
}
