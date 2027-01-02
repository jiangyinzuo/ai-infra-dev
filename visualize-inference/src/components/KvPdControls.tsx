import { useState } from 'react'
import type { PdBridgeSummary, PdConfig, PdFixAction } from '../features/kvPdBridge.ts'
import { FormulaTip } from './FormulaTip.tsx'
import styles from './KvPdControls.module.css'

export function GlobalArchControls({
  modelKey,
  modelLabel,
  supportsHiSparse,
  hisparseEnabled,
  pdConfig,
  bridge,
  onToggleHisparse,
  onTogglePd,
  onPatchPd,
}: {
  modelKey: string
  modelLabel: string
  supportsHiSparse: boolean
  hisparseEnabled: boolean
  pdConfig: PdConfig
  bridge: PdBridgeSummary
  onToggleHisparse: (next: boolean) => void
  onTogglePd: (next: boolean) => void
  onPatchPd: (patch: Partial<PdConfig>) => void
}) {
  const [rejected, setRejected] = useState<{ modelKey: string; label: string; reason: string } | null>(null)
  const visibleRejected = rejected && rejected.modelKey === modelKey ? rejected : null
  const pdEnabled = pdConfig.enabled
  const { sideModes } = bridge
  const hiSparseDisabledReason = supportsHiSparse
    ? null
    : `${modelLabel} 不支持 HiSparse：vllm-ascend 仅稀疏 MLA 架构支持 HiSparse（vllm/v1/hisparse/layout.py）`

  return (
    <div className={styles.archWrap}>
      <div className={styles.subBar} aria-label="全局架构与并行配置">
        <div className={styles.subGroup}>
          <FormulaTip
            tip={
              hiSparseDisabledReason ??
              (pdEnabled
                ? 'HiSparse 分层缓存（Host DRAM + HBM）：PD 分离下仅 D 端启用，P 端保持普通池（hisparse_pd.py:1328）'
                : 'HiSparse 分层缓存：主缓存驻留 Host DRAM，HBM 仅留 Indexer + Resident + Hot')
            }
          >
            <span className={styles.subLabel}>HiSparse</span>
          </FormulaTip>
          <div className={styles.pillRow} role="radiogroup" aria-label="全局 HiSparse 开关">
            <button
              type="button"
              role="radio"
              aria-checked={!hisparseEnabled}
              className={`${styles.pillBtn}${!hisparseEnabled ? ` ${styles.pillBtnActive}` : ''}`}
              onClick={() => {
                setRejected(null)
                onToggleHisparse(false)
              }}
            >
              关
            </button>
            <FormulaTip
              tip={
                hiSparseDisabledReason ??
                (pdEnabled
                  ? '开启 HiSparse：P 端保持普通池，D 端启用 Host DRAM + HBM（hisparse_pd.py:1328）'
                  : '开启 HiSparse（Host DRAM + HBM）')
              }
            >
              <button
                type="button"
                role="radio"
                aria-checked={hisparseEnabled}
                aria-disabled={hiSparseDisabledReason !== null}
                className={`${styles.pillBtn}${hisparseEnabled ? ` ${styles.pillBtnActive}` : ''}${
                  hiSparseDisabledReason ? ` ${styles.pillBtnDisabled}` : ''
                }`}
                onClick={() => {
                  if (hiSparseDisabledReason) {
                    setRejected({ modelKey, label: 'HiSparse=开', reason: hiSparseDisabledReason })
                    return
                  }
                  setRejected(null)
                  onToggleHisparse(true)
                }}
              >
                {pdEnabled && supportsHiSparse ? '开 (D 端 Host + HBM)' : '开'}
              </button>
            </FormulaTip>
          </div>
        </div>

        <div className={styles.subGroup}>
          <span className={styles.subLabel}>部署模式</span>
          <div className={styles.pillRow} role="radiogroup" aria-label="部署模式">
            <button
              type="button"
              role="radio"
              aria-checked={!pdEnabled}
              className={`${styles.pillBtn}${!pdEnabled ? ` ${styles.pillBtnActive}` : ''}`}
              onClick={() => {
                setRejected(null)
                onTogglePd(false)
              }}
            >
              单机混部
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={pdEnabled}
              className={`${styles.pillBtn}${pdEnabled ? ` ${styles.pillBtnActive}` : ''}`}
              onClick={() => {
                setRejected(null)
                onTogglePd(true)
              }}
            >
              PD 分离
            </button>
          </div>
        </div>

        {pdEnabled && sideModes.supportsDcp && (
          <div className={styles.subGroup}>
            <FormulaTip tip="P 端 Decode Context Parallel 分片数：dcp_rank = ⌊pos / interleave⌋ mod dcp_size">
              <span className={styles.subLabel}>P 端 dcp_size</span>
            </FormulaTip>
            <div className={styles.pillRow} role="radiogroup" aria-label="P 端 dcp_size">
              {([1, 2, 4] as const).map(d => (
                <button
                  key={d}
                  type="button"
                  role="radio"
                  aria-checked={pdConfig.pDcpSize === d}
                  className={`${styles.pillBtn}${pdConfig.pDcpSize === d ? ` ${styles.pillBtnActive}` : ''}`}
                  onClick={() => onPatchPd({ pDcpSize: d })}
                >
                  {d}
                </button>
              ))}
            </div>
          </div>
        )}

        {pdEnabled && sideModes.supportsTpSplit && (
          <>
            <div className={styles.subGroup}>
              <span className={styles.subLabel}>P 端 tp_size</span>
              <div className={styles.pillRow} role="radiogroup" aria-label="Prefill tp_size">
                {([1, 2, 4, 8] as const).map(tp => (
                  <button
                    key={tp}
                    type="button"
                    role="radio"
                    aria-checked={pdConfig.pTpSize === tp}
                    className={`${styles.pillBtn}${pdConfig.pTpSize === tp ? ` ${styles.pillBtnActive}` : ''}`}
                    onClick={() => onPatchPd({ pTpSize: tp })}
                  >
                    {tp}
                  </button>
                ))}
              </div>
            </div>
            <div className={styles.subGroup}>
              <span className={styles.subLabel}>D 端 tp_size</span>
              <div className={styles.pillRow} role="radiogroup" aria-label="Decode tp_size">
                {([1, 2, 4, 8] as const).map(tp => (
                  <button
                    key={tp}
                    type="button"
                    role="radio"
                    aria-checked={pdConfig.dTpSize === tp}
                    className={`${styles.pillBtn}${pdConfig.dTpSize === tp ? ` ${styles.pillBtnActive}` : ''}`}
                    onClick={() => onPatchPd({ dTpSize: tp })}
                  >
                    {tp}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}
      </div>

      {visibleRejected && (
        <div className={styles.rejectBanner} role="alert">
          <span className={styles.rejectText}>
            已禁用 <code>{visibleRejected.label}</code>：{visibleRejected.reason}
          </span>
          <button
            type="button"
            className={styles.rejectClose}
            onClick={() => setRejected(null)}
            aria-label="关闭禁用提示"
          >
            ×
          </button>
        </div>
      )}
    </div>
  )
}

export function PdCoordinatorBox({
  transferMode,
  activeStep,
}: {
  transferMode: PdConfig['transferMode']
  activeStep: number
}) {
  const isPush = transferMode === 'push'
  const hops = isPush
    ? [
        { id: 'c-d', label: '1. 路由 → D', tip: 'Client → MindIE-Motor Coordinator → Decode (do_remote_prefill=True)', active: activeStep === 1 },
        { id: 'd-m', label: '2. D 上报 Metaserver', tip: 'Decode 预占位后 POST remote_block_ids 至 Coordinator Metaserver', active: activeStep === 2 },
        { id: 'm-p', label: '3. 派发 → P', tip: 'Coordinator 转发 D 目标地址表至 Prefill (do_remote_decode=True)', active: activeStep === 2 },
      ]
    : [
        { id: 'c-p', label: '1. 路由 → P', tip: 'Client → MindIE-Motor Coordinator → Prefill (do_remote_decode=True)', active: activeStep === 1 },
        { id: 'p-c', label: '2. P 回传 params', tip: 'Prefill 锁块并返回 kv_transfer_params (remote_block_ids / host / port)', active: activeStep === 2 },
        { id: 'c-d', label: '3. 转发 → D', tip: 'Coordinator 携带 remote_block_ids 转发请求至 Decode (do_remote_prefill=True)', active: activeStep === 3 },
      ]
  const isActive = hops.some(h => h.active)

  return (
    <div
      data-wt-anchor="pd-coord"
      className={`${styles.coordBox}${isActive ? ` ${styles.coordBoxActive}` : ''}`}
      aria-label="MindIE-Motor Coordinator 控制面路由"
    >
      <div className={styles.coordHead}>
        <strong>MindIE-Motor Coordinator</strong>
        <span className={styles.coordBadge}>控制面（KV 数据不经过）</span>
      </div>
      <div className={styles.coordHops}>
        {hops.map((hop, idx) => (
          <FormulaTip key={hop.id} tip={hop.tip}>
            <span className={`${styles.coordHop}${hop.active ? ` ${styles.coordHopActive}` : ''}`}>
              {idx > 0 && <i className={styles.coordSep}>›</i>}
              {hop.label}
            </span>
          </FormulaTip>
        ))}
      </div>
    </div>
  )
}

export function PdBridgeStrip({
  transferMode,
  bridge,
  onSelectTransferMode,
  onApplyGuardFix,
}: {
  transferMode: PdConfig['transferMode']
  bridge: PdBridgeSummary
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}) {
  return (
    <div className={styles.bridgeBox} aria-label="Mooncake P2P 传输">
      <div className={styles.bridgeHead}>
        <strong>↓ Mooncake P2P 传输</strong>
        <div className={styles.pillRow} role="radiogroup" aria-label="Mooncake 传输模式">
          {(['pull', 'push'] as const).map(tm => (
            <button
              key={tm}
              type="button"
              role="radio"
              aria-checked={transferMode === tm}
              className={`${styles.pillBtn}${transferMode === tm ? ` ${styles.pillBtnActive}` : ''}`}
              onClick={() => onSelectTransferMode(tm)}
            >
              {tm === 'pull' ? 'Pull (D 端拉取)' : 'Push (P 端推送)'}
            </button>
          ))}
        </div>
      </div>
      <div className={styles.bridgeSub}>{bridge.bridgeHeadline}</div>

      {bridge.errors.length > 0 && (
        <div className={styles.errList} role="alert">
          {bridge.errors.map(err => (
            <div key={err.id} className={styles.errCard}>
              <FormulaTip tip={`${err.sourceRef}\n${err.detail}`}>
                <div className={styles.errTitle}>⚠ {err.errorTitle}</div>
              </FormulaTip>
              <div className={styles.errFoot}>
                <code>{err.sourceRef}</code>
                <button type="button" className={styles.errFixBtn} onClick={() => onApplyGuardFix(err.fixAction)}>
                  {err.fixLabel}
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      <div className={styles.channelList}>
        {bridge.channels.map(ch => (
          <FormulaTip key={ch.id} block tip={ch.tip}>
            <div className={`${styles.channelRow} ${styles[`tone_${ch.tone}`]}`}>
              <div className={styles.channelTop}>
                <b>{ch.label}</b>
                <em>{ch.pathTag}</em>
              </div>
              <span className={styles.channelDetail}>{ch.detail}</span>
            </div>
          </FormulaTip>
        ))}
      </div>
    </div>
  )
}
