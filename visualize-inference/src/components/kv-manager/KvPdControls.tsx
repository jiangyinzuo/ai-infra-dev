import { useState } from 'react'
import type { ParallelUiConstraints } from '../../features/kv-manager/kvConstraints.ts'
import {
  DCP_SIZE_OPTIONS,
  PCP_SIZE_OPTIONS,
  PP_SIZE_OPTIONS,
  TP_SIZE_OPTIONS,
  type KvParallelConfig,
} from '../../features/kv-manager/kvParallelism.ts'
import type { PdBridgeSummary, PdConfig, PdFixAction } from '../../features/kv-manager/kvPdBridge.ts'
import type { PdClientIngressCard } from '../../features/kv-manager/kvPdWalkthrough.ts'
import kvShared from '../../styles/kvShared.module.css'
import { FormulaTip } from '../common/FormulaTip.tsx'
import styles from './KvPdControls.module.css'

function ParallelOptionGroup<T extends number>({
  label,
  tip,
  options,
  activeValue,
  disabledMap,
  onSelect,
  onReject,
}: {
  label: string
  tip: string
  options: readonly T[]
  activeValue: T
  disabledMap: Partial<Record<T, string>>
  onSelect: (val: T) => void
  onReject: (label: string, reason: string) => void
}) {
  return (
    <div className={styles.subGroup}>
      <FormulaTip tip={tip}>
        <span className={styles.subLabel}>{label}</span>
      </FormulaTip>
      <div className={kvShared.pillRow} role="radiogroup" aria-label={label}>
        {options.map(val => {
          const reason = disabledMap[val] ?? null
          const active = activeValue === val
          return (
            <FormulaTip key={val} tip={reason ?? `${label}=${val}`}>
              <button
                type="button"
                role="radio"
                aria-checked={active}
                aria-disabled={reason !== null}
                className={`${kvShared.pillBtn}${active ? ` ${kvShared.pillBtnActive}` : ''}${
                  reason ? ` ${kvShared.pillBtnDisabled}` : ''
                }`}
                onClick={() => {
                  if (reason) {
                    onReject(`${label}=${val}`, reason)
                    return
                  }
                  onSelect(val)
                }}
              >
                {val}
              </button>
            </FormulaTip>
          )
        })}
      </div>
    </div>
  )
}

function ParallelAxisRow({
  rowTag,
  parallel,
  constraints,
  onPatch,
  onReject,
  onClearReject,
}: {
  rowTag: string
  parallel: KvParallelConfig
  constraints: ParallelUiConstraints
  onPatch: (patch: Partial<KvParallelConfig>) => void
  onReject: (label: string, reason: string) => void
  onClearReject: () => void
}) {
  const worldSize = parallel.tpSize * parallel.pcpSize * parallel.ppSize
  return (
    <div className={styles.subBar} aria-label={`${rowTag}并行策略`}>
      <span className={styles.parallelRowTag}>{rowTag}</span>
      <ParallelOptionGroup
        label="tp_size"
        tip="Tensor Parallelism：GQA / KDA 沿 KV 头维切分 H；MLA 无 DCP 时各 TP rank 持副本"
        options={TP_SIZE_OPTIONS}
        activeValue={parallel.tpSize}
        disabledMap={constraints.tpDisabled}
        onSelect={tpSize => {
          onClearReject()
          onPatch({ tpSize })
        }}
        onReject={onReject}
      />
      <ParallelOptionGroup
        label="pcp_size"
        tip="Prefill Context Parallelism：扩进程数切 Prefill 计算序列（不单独切 KV，需联动 DCP 才切 N，parallel.py:314）"
        options={PCP_SIZE_OPTIONS}
        activeValue={parallel.pcpSize}
        disabledMap={constraints.pcpDisabled}
        onSelect={pcpSize => {
          onClearReject()
          onPatch({ pcpSize })
        }}
        onReject={onReject}
      />
      <ParallelOptionGroup
        label="dcp_size"
        tip="Decode Context Parallelism：不扩进程数，沿 token 槽维 N 切分 KV；logical_block_size = block_size × dcp_size（single_type_kv_cache_manager.py:221）"
        options={DCP_SIZE_OPTIONS}
        activeValue={parallel.dcpSize}
        disabledMap={constraints.dcpDisabled}
        onSelect={dcpSize => {
          onClearReject()
          onPatch({ dcpSize })
        }}
        onReject={onReject}
      />
      <ParallelOptionGroup
        label="pp_size"
        tip="Pipeline Parallelism：沿层维 L 切分模型到不同 Stage（各 pp_rank 独立持本 Stage 的层，全组共享 1 个 BlockPool）"
        options={PP_SIZE_OPTIONS}
        activeValue={parallel.ppSize}
        disabledMap={constraints.ppDisabled}
        onSelect={ppSize => {
          onClearReject()
          onPatch({ ppSize })
        }}
        onReject={onReject}
      />
      <FormulaTip
        tip={`world_size = tp_size × pcp_size × pp_size = ${parallel.tpSize} × ${parallel.pcpSize} × ${parallel.ppSize} = ${worldSize} 张 NPU\nDCP 不增加进程数；EngineCore (CPU) 仅 1 个逻辑 BlockPool 分配同号 block_id，每张 NPU 各自独立分配本地 HBM（并非跨卡共享物理显存）`}
      >
        <span className={styles.worldChip}>world_size={worldSize} 卡</span>
      </FormulaTip>
    </div>
  )
}

export function GlobalArchControls({
  modelKey,
  modelLabel,
  supportsHiSparse,
  extraHiSparseDisabledReason = null,
  pdDisabledReason = null,
  hisparseEnabled,
  pdEnabled,
  colocParallel,
  colocConstraints,
  pParallel,
  pConstraints,
  dParallel,
  dConstraints,
  onToggleHisparse,
  onTogglePd,
  onPatchColocParallel,
  onPatchPParallel,
  onPatchDParallel,
}: {
  modelKey: string
  modelLabel: string
  supportsHiSparse: boolean
  extraHiSparseDisabledReason?: string | null
  pdDisabledReason?: string | null
  hisparseEnabled: boolean
  pdEnabled: boolean
  colocParallel: KvParallelConfig
  colocConstraints: ParallelUiConstraints
  pParallel: KvParallelConfig
  pConstraints: ParallelUiConstraints
  dParallel: KvParallelConfig
  dConstraints: ParallelUiConstraints
  onToggleHisparse: (next: boolean) => void
  onTogglePd: (next: boolean) => void
  onPatchColocParallel: (patch: Partial<KvParallelConfig>) => void
  onPatchPParallel: (patch: Partial<KvParallelConfig>) => void
  onPatchDParallel: (patch: Partial<KvParallelConfig>) => void
}) {
  const scopeKey = `${modelKey}-${hisparseEnabled ? 'hs' : 'nohs'}-${pdEnabled ? 'pd' : 'coloc'}-${colocParallel.tpSize}-${colocParallel.pcpSize}-${colocParallel.dcpSize}-${colocParallel.ppSize}-${pParallel.tpSize}-${pParallel.pcpSize}-${pParallel.dcpSize}-${dParallel.tpSize}-${dParallel.ppSize}`
  const [rejected, setRejected] = useState<{ scopeKey: string; label: string; reason: string } | null>(null)
  const visibleRejected = rejected && rejected.scopeKey === scopeKey ? rejected : null
  const hiSparseDisabledReason = !supportsHiSparse
    ? `${modelLabel} 不支持 HiSparse：vllm-ascend 仅稀疏 MLA 架构支持 HiSparse（vllm/v1/hisparse/layout.py）`
    : extraHiSparseDisabledReason

  const handleReject = (label: string, reason: string) => setRejected({ scopeKey, label, reason })
  const clearReject = () => setRejected(null)

  return (
    <div className={styles.archWrap}>
      <div className={styles.subBar} aria-label="全局架构特性开关">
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
          <div className={kvShared.pillRow} role="radiogroup" aria-label="全局 HiSparse 开关">
            <button
              type="button"
              role="radio"
              aria-checked={!hisparseEnabled}
              className={`${kvShared.pillBtn}${!hisparseEnabled ? ` ${kvShared.pillBtnActive}` : ''}`}
              onClick={() => {
                clearReject()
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
                className={`${kvShared.pillBtn}${hisparseEnabled ? ` ${kvShared.pillBtnActive}` : ''}${
                  hiSparseDisabledReason ? ` ${kvShared.pillBtnDisabled}` : ''
                }`}
                onClick={() => {
                  if (hiSparseDisabledReason) {
                    handleReject('HiSparse=开', hiSparseDisabledReason)
                    return
                  }
                  clearReject()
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
          <div className={kvShared.pillRow} role="radiogroup" aria-label="部署模式">
            <button
              type="button"
              role="radio"
              aria-checked={!pdEnabled}
              className={`${kvShared.pillBtn}${!pdEnabled ? ` ${kvShared.pillBtnActive}` : ''}`}
              onClick={() => {
                clearReject()
                onTogglePd(false)
              }}
            >
              单机混部
            </button>
            <FormulaTip tip={pdDisabledReason ?? '切换到 Prefill / Decode 分离部署'}>
              <button
                type="button"
                role="radio"
                aria-checked={pdEnabled}
                aria-disabled={pdDisabledReason !== null}
                className={`${kvShared.pillBtn}${pdEnabled ? ` ${kvShared.pillBtnActive}` : ''}${
                  pdDisabledReason ? ` ${kvShared.pillBtnDisabled}` : ''
                }`}
                onClick={() => {
                  if (pdDisabledReason) {
                    handleReject('部署模式=PD 分离', pdDisabledReason)
                    return
                  }
                  clearReject()
                  onTogglePd(true)
                }}
              >
                PD 分离
              </button>
            </FormulaTip>
          </div>
        </div>
      </div>

      {pdEnabled ? (
        <>
          <ParallelAxisRow
            rowTag="P 端并行"
            parallel={pParallel}
            constraints={pConstraints}
            onPatch={onPatchPParallel}
            onReject={handleReject}
            onClearReject={clearReject}
          />
          <ParallelAxisRow
            rowTag="D 端并行"
            parallel={dParallel}
            constraints={dConstraints}
            onPatch={onPatchDParallel}
            onReject={handleReject}
            onClearReject={clearReject}
          />
        </>
      ) : (
        <ParallelAxisRow
          rowTag="并行策略"
          parallel={colocParallel}
          constraints={colocConstraints}
          onPatch={onPatchColocParallel}
          onReject={handleReject}
          onClearReject={clearReject}
        />
      )}

      {visibleRejected && (
        <div className={kvShared.rejectBanner} role="alert">
          <span className={kvShared.rejectText}>
            已禁用 <code>{visibleRejected.label}</code>：{visibleRejected.reason}
          </span>
          <button type="button" className={kvShared.rejectClose} onClick={clearReject} aria-label="关闭禁用提示">
            ×
          </button>
        </div>
      )}
    </div>
  )
}

export function PdClientIngressBox({ ingress }: { ingress: PdClientIngressCard }) {
  const stages: readonly { id: PdClientIngressCard['stage']; label: string; tip: string }[] = [
    { id: 'sent', label: '发 Prompt', tip: 'Client → Motor Coordinator: POST /v1/chat/completions (stream=True)' },
    { id: 'ttft', label: '接收首 token', tip: 'Prefill 产出首 token，经 Coordinator 通过 SSE 返回用户（TTFT）' },
    { id: 'streaming', label: '流式接收', tip: 'Decode 持续自回归生成 tokens，经 Coordinator SSE 流式推送给用户' },
    { id: 'done', label: '[DONE]', tip: 'Decode 输出 finish_reason，Coordinator 发送 SSE [DONE] 结束请求' },
  ]
  return (
    <div
      data-wt-anchor="pd-client-req-c"
      className={`${styles.coordBox}${ingress.active ? ` ${styles.coordBoxActive}` : ''}`}
      aria-label="端到端用户请求（Client）"
    >
      <div className={styles.coordHead}>
        <strong>{ingress.reqLabel}</strong>
        <span className={styles.coordBadge}>
          {ingress.tokens !== null ? `num_tokens=${ingress.tokens}` : 'OpenAI HTTP / SSE'}
        </span>
      </div>
      <div className={styles.coordHops}>
        {stages.map((st, idx) => (
          <FormulaTip key={st.id} tip={st.tip}>
            <span className={`${kvShared.monoTag}${ingress.stage === st.id ? ` ${styles.coordHopActive}` : ''}`}>
              {idx > 0 && <i className={styles.coordSep}>›</i>}
              {st.label}
            </span>
          </FormulaTip>
        ))}
      </div>
      <div className={styles.bridgeSub}>{ingress.detail}</div>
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
        { id: 'c-in', label: '接入请求', tip: 'Client → MindIE-Motor Coordinator (接收请求 C)', active: activeStep === 1 },
        { id: 'c-d', label: '建 req_D → D', tip: 'Coordinator → Decode 创建 req_D 预占位 (do_remote_prefill=True)', active: activeStep === 2 },
        { id: 'd-m', label: 'D 上报 Metaserver', tip: 'Decode 预占位后 POST D 端物理块表至 Coordinator Metaserver', active: activeStep === 3 },
        { id: 'm-p', label: '建 req_P → P', tip: 'Coordinator 转发 D 块表至 Prefill 创建 req_P (do_remote_decode=True)', active: activeStep === 3 },
      ]
    : [
        { id: 'c-in', label: '接入请求', tip: 'Client → MindIE-Motor Coordinator (接收请求 C)', active: activeStep === 1 },
        { id: 'c-p', label: '建 req_P → P', tip: 'Coordinator → Prefill 创建 req_P (max_tokens=1, do_remote_decode=True)', active: activeStep === 2 },
        { id: 'p-c', label: 'P 回传 params', tip: 'Prefill 挂起租约并返回 kv_transfer_params (remote_block_ids / remote_request_id)', active: activeStep === 3 },
        { id: 'c-d', label: '建 req_D → D', tip: 'Coordinator 携带 remote_block_ids 转发至 Decode 创建独立 req_D', active: activeStep === 4 },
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
            <span className={`${kvShared.monoTag}${hop.active ? ` ${styles.coordHopActive}` : ''}`}>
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
  pushDisabledReason = null,
  bridge,
  onSelectTransferMode,
  onApplyGuardFix,
}: {
  transferMode: PdConfig['transferMode']
  pushDisabledReason?: string | null
  bridge: PdBridgeSummary
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}) {
  const [rejectedReason, setRejectedReason] = useState<string | null>(null)
  const visibleReject = pushDisabledReason ? rejectedReason : null

  return (
    <div className={styles.bridgeBox} aria-label="Mooncake P2P 传输">
      <div className={styles.bridgeHead}>
        <strong>→ Mooncake P2P 传输</strong>
        <div className={kvShared.pillRow} role="radiogroup" aria-label="Mooncake 传输模式">
          {(['pull', 'push'] as const).map(tm => {
            const disabledReason = tm === 'push' ? pushDisabledReason : null
            const active = transferMode === tm
            return (
              <FormulaTip key={tm} tip={disabledReason ?? (tm === 'pull' ? 'D 端发起单边 RDMA READ' : 'P 端逐层发起单边 RDMA WRITE')}>
                <button
                  type="button"
                  role="radio"
                  aria-checked={active}
                  aria-disabled={disabledReason !== null}
                  className={`${kvShared.pillBtn}${active ? ` ${kvShared.pillBtnActive}` : ''}${
                    disabledReason ? ` ${kvShared.pillBtnDisabled}` : ''
                  }`}
                  onClick={() => {
                    if (disabledReason) {
                      setRejectedReason(disabledReason)
                      return
                    }
                    setRejectedReason(null)
                    onSelectTransferMode(tm)
                  }}
                >
                  {tm === 'pull' ? 'Pull (D 端拉取)' : 'Push (P 端推送)'}
                </button>
              </FormulaTip>
            )
          })}
        </div>
      </div>
      {visibleReject && (
        <div className={kvShared.rejectBanner} role="alert">
          <span className={kvShared.rejectText}>
            已禁用 <code>Push (P 端推送)</code>：{visibleReject}
          </span>
          <button
            type="button"
            className={kvShared.rejectClose}
            onClick={() => setRejectedReason(null)}
            aria-label="关闭禁用提示"
          >
            ×
          </button>
        </div>
      )}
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
                <button type="button" className={kvShared.amberFixBtn} onClick={() => onApplyGuardFix(err.fixAction)}>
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
