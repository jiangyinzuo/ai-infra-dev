import type { KeyboardEvent } from 'react'
import type { ForwardStep, StepPhase } from '../../features/parallelism/forward.ts'
import styles from './Ranks.module.css'

const phaseClass: Record<StepPhase, string> = {
  init: styles.phaseInit,
  prefill: styles.phasePrefill,
  handoff: styles.phaseHandoff,
  replay: styles.phaseReplay,
  decode: styles.phaseDecode,
  done: styles.phaseDone,
}

export function ForwardPlayer({
  steps,
  stepIndex,
  overview,
  visible,
  hasAnim,
  animPaused,
  onStep,
  onToggleOverview,
  onReset,
  onTogglePause,
  onReplay,
  onJumpToken,
}: {
  steps: ForwardStep[]
  stepIndex: number
  overview: boolean
  visible: number[]
  hasAnim: boolean
  animPaused: boolean
  onStep: (index: number) => void
  onToggleOverview: () => void
  onReset: () => void
  onTogglePause: () => void
  onReplay: () => void
  onJumpToken: (pos: number) => void
}) {
  const step = steps[stepIndex] ?? steps[0]
  const total = steps.length
  const atStart = !overview && stepIndex <= 0
  const atEnd = !overview && stepIndex >= total - 1

  function prev() {
    if (overview) {
      onStep(stepIndex)
      return
    }
    if (stepIndex > 0) onStep(stepIndex - 1)
  }

  function next() {
    if (overview) {
      onStep(0)
      return
    }
    if (stepIndex < total - 1) onStep(stepIndex + 1)
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      prev()
    } else if (e.key === 'ArrowRight') {
      e.preventDefault()
      next()
    }
  }

  const offscreenFocus = !overview && step.focusPos !== undefined && !visible.includes(step.focusPos)

  return (
    <div className={styles.player} aria-label="正向传播逐步演示" onKeyDown={onKeyDown}>
      <div className={styles.playerTop}>
        <div className={styles.playerNav}>
          <button
            type="button"
            className={styles.stepBtn}
            disabled={atStart}
            aria-label="上一步"
            onClick={prev}
          >
            ‹ 上一步
          </button>
          <span className={styles.stepCounter} aria-label="当前步骤">
            {overview ? '静态总览' : `${stepIndex + 1} / ${total}`}
          </span>
          <button
            type="button"
            className={`${styles.stepBtn} ${!atEnd ? styles.stepBtnPrimary : ''}`}
            disabled={atEnd}
            aria-label="下一步"
            onClick={next}
          >
            {overview ? '开始演示 ›' : '下一步 ›'}
          </button>
        </div>

        <div className={styles.playerHeading}>
          {overview ? (
            <>
              <span className={`${styles.phaseBadge} ${styles.phaseInit}`}>总览</span>
              <strong>全部阶段静态分布</strong>
            </>
          ) : (
            <>
              <span className={`${styles.phaseBadge} ${phaseClass[step.phase]}`}>{step.phaseLabel}</span>
              {step.layerCount > 1 && step.layer !== undefined && (
                <span className={`layer-tag l${step.layer}`} title={`当前执行第 ${step.layer} 层（共 ${step.layerCount} 层）`}>
                  L{step.layer}
                </span>
              )}
              <strong>{step.title}</strong>
            </>
          )}
        </div>

        <div className={styles.playerActions}>
          {!overview && hasAnim && (
            <>
              <button
                type="button"
                className={styles.actionBtn}
                title="重新播放本步通信动画"
                onClick={onReplay}
              >
                ↻ 重播
              </button>
              <button
                type="button"
                className={styles.actionBtn}
                aria-pressed={animPaused}
                title={animPaused ? '显示通信轨迹与动画' : '隐藏通信轨迹'}
                onClick={onTogglePause}
              >
                {animPaused ? '显示轨迹' : '隐藏轨迹'}
              </button>
            </>
          )}
          {!overview && (
            <span className={styles.stateLegend}>
              <span><i className={styles.swatchLive}/>驻留</span>
              <span><i className={styles.swatchPartial}/>局部和</span>
              <span><i className={styles.swatchReleased}/>已释放</span>
              <span><i className={styles.swatchEmpty}/>未计算</span>
            </span>
          )}
          <button
            type="button"
            className={styles.actionBtn}
            disabled={!overview && stepIndex === 0}
            title="回到全灰初始状态"
            onClick={onReset}
          >
            重置
          </button>
          <button
            type="button"
            className={styles.actionBtn}
            aria-pressed={overview}
            title="在逐步演示与全部总览之间切换"
            onClick={onToggleOverview}
          >
            {overview ? '逐步演示' : '全部总览'}
          </button>
        </div>
      </div>

      <div className={styles.timeline} role="tablist" aria-label="正向传播步骤时间轴">
        {steps.map((item, idx) => {
          const isCurrent = !overview && idx === stepIndex
          const isPast = !overview && idx < stepIndex
          const gap = idx > 0 && (steps[idx - 1].phase !== item.phase || steps[idx - 1].layer !== item.layer)
          const layerHint = item.layerCount > 1 && item.layer !== undefined ? `[L${item.layer}] ` : ''
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={isCurrent}
              title={`${idx + 1}. ${layerHint}${item.title}`}
              aria-label={`第 ${idx + 1} 步：${layerHint}${item.title}`}
              className={[
                styles.segment,
                phaseClass[item.phase],
                isCurrent ? styles.segCurrent : isPast ? styles.segPast : overview ? styles.segOverview : '',
                gap ? styles.segGap : '',
              ].join(' ')}
              onClick={() => onStep(idx)}
            />
          )
        })}
      </div>

      <div className={styles.playerFooter} aria-live="polite">
        <p className={styles.stepDesc}>
          {overview ? (
            '当前显示所有阶段最终归属；点「开始演示 ›」或时间轴逐步观看正向传播。'
          ) : (
            <>
              {step.description}
              {offscreenFocus && step.focusPos !== undefined && (
                <>
                  {' '}
                  <button
                    type="button"
                    className={styles.inlineJump}
                    onClick={() => onJumpToken(step.focusPos!)}
                  >
                    切至位置 {step.focusPos}
                  </button>
                </>
              )}
              {step.producedToken && (
                <span className={styles.producedChip}>
                  ★ {step.producedToken.label}：位置 {step.producedToken.pos}「{step.producedToken.char}」
                  {step.producedToken.id !== undefined && <small>ID {step.producedToken.id}</small>}
                </span>
              )}
            </>
          )}
        </p>
      </div>
    </div>
  )
}
