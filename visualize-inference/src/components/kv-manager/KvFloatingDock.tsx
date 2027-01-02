import { type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  type Level1Id,
  WALKTHROUGH_STEPS,
  type WalkthroughStepMeta,
} from '../../features/kv-manager/kvWalkthrough.ts'
import styles from './KvFloatingDock.module.css'

export interface DockWalkthroughView {
  step: number
  totalSteps: number
  steps?: readonly WalkthroughStepMeta[]
  meta: WalkthroughStepMeta
  shortTitle: string
  apiBadge: string
  summary: string
}

type PanelKind = 'global' | 'steps'
type OpenPanel = PanelKind | null

interface Offset {
  x: number
  y: number
}

interface DragState {
  panel: PanelKind
  source: 'fab' | 'header'
  startClientX: number
  startClientY: number
  originX: number
  originY: number
  minX: number
  maxX: number
  minY: number
  maxY: number
  moved: boolean
}

interface Props {
  globalSummary: string
  globalPanelContent: ReactNode
  showStepsButton: boolean
  walkthroughFrame: DockWalkthroughView
  onStepChange: (nextStep: number) => void
}

const DRAG_THRESHOLD_PX = 4

function DragGripIcon() {
  return (
    <svg className={styles.gripIcon} viewBox="0 0 10 14" fill="currentColor" aria-hidden="true">
      <circle cx="2.5" cy="2.5" r="1.2" />
      <circle cx="7.5" cy="2.5" r="1.2" />
      <circle cx="2.5" cy="7" r="1.2" />
      <circle cx="7.5" cy="7" r="1.2" />
      <circle cx="2.5" cy="11.5" r="1.2" />
      <circle cx="7.5" cy="11.5" r="1.2" />
    </svg>
  )
}

function StepHierarchyControls({
  walkthroughFrame,
  onStepChange,
}: {
  walkthroughFrame: DockWalkthroughView
  onStepChange: (nextStep: number) => void
}) {
  const { meta, step, totalSteps } = walkthroughFrame
  const allSteps = walkthroughFrame.steps ?? WALKTHROUGH_STEPS

  const level1Groups = useMemo(() => {
    const groups: { id: Level1Id; label: string; firstStep: number }[] = []
    for (const s of allSteps) {
      if (!groups.some(g => g.id === s.l1Id)) {
        groups.push({ id: s.l1Id, label: s.l1Label, firstStep: s.index })
      }
    }
    return groups
  }, [allSteps])

  const level2Groups = useMemo(() => {
    const groups: { id: string; label: string; firstStep: number }[] = []
    for (const s of allSteps) {
      if (s.l1Id !== meta.l1Id) continue
      if (!groups.some(g => g.id === s.l2Id)) {
        groups.push({ id: s.l2Id, label: s.l2Label, firstStep: s.index })
      }
    }
    return groups
  }, [allSteps, meta.l1Id])

  const level3Steps = useMemo(
    () => allSteps.filter(s => s.l1Id === meta.l1Id && s.l2Id === meta.l2Id),
    [allSteps, meta.l1Id, meta.l2Id],
  )

  return (
    <div className={styles.tierWrap}>
      {/* Prev / Next Playback */}
      <div className={styles.stepNavRow}>
        <button
          type="button"
          className={styles.stepNavBtn}
          disabled={step <= 0}
          onClick={() => onStepChange(step - 1)}
        >
          ◀ 上一步
        </button>
        <button
          type="button"
          className={styles.stepNavBtn}
          disabled={step >= totalSteps - 1}
          onClick={() => onStepChange(step + 1)}
        >
          下一步 ▶
        </button>
      </div>

      {/* Level 1: Request Scope (初始态 / 请求 C / 请求 D) */}
      <div className={styles.tierRow}>
        <span className={styles.tierLabel}>1级 请求</span>
        <div className={styles.tierPills} role="tablist" aria-label="一级：选择请求">
          {level1Groups.map(g => (
            <button
              key={g.id}
              type="button"
              role="tab"
              aria-selected={meta.l1Id === g.id}
              className={`${styles.tierBtn}${meta.l1Id === g.id ? ` ${styles.tierBtnL1Active}` : ''}`}
              onClick={() => onStepChange(g.firstStep)}
            >
              {g.label}
            </button>
          ))}
        </div>
      </div>

      {/* Level 2: Operation Stage under Active Request */}
      <div className={styles.tierRow}>
        <span className={styles.tierLabel}>2级 操作</span>
        <div className={styles.tierPills} role="tablist" aria-label="二级：选择操作阶段">
          {level2Groups.map(g => (
            <button
              key={g.id}
              type="button"
              role="tab"
              aria-selected={meta.l2Id === g.id}
              className={`${styles.tierBtn}${meta.l2Id === g.id ? ` ${styles.tierBtnL2Active}` : ''}`}
              onClick={() => onStepChange(g.firstStep)}
            >
              {g.label}
            </button>
          ))}
        </div>
      </div>

      {/* Level 3: Atomic Internal Animation Steps */}
      <div className={styles.tierRow}>
        <span className={styles.tierLabel}>3级 动画</span>
        <div className={styles.l3List} role="tablist" aria-label="三级：内部原子步骤">
          {level3Steps.map(s => (
            <button
              key={s.index}
              type="button"
              role="tab"
              aria-selected={step === s.index}
              className={`${styles.l3Item}${step === s.index ? ` ${styles.l3ItemActive}` : ''}`}
              onClick={() => onStepChange(s.index)}
            >
              {s.l3Label}
            </button>
          ))}
        </div>
      </div>

      <div className={styles.stepSummaryBox}>
        <code className={styles.stepApi}>{walkthroughFrame.apiBadge}</code>
        <p className={styles.stepSummary}>{walkthroughFrame.summary}</p>
      </div>
    </div>
  )
}

export function KvFloatingDock({
  globalSummary,
  globalPanelContent,
  showStepsButton,
  walkthroughFrame,
  onStepChange,
}: Props) {
  const [openPanel, setOpenPanel] = useState<OpenPanel>(null)
  const [offsets, setOffsets] = useState<Record<PanelKind, Offset>>({
    global: { x: 0, y: 0 },
    steps: { x: 0, y: 0 },
  })
  const [draggingPanel, setDraggingPanel] = useState<OpenPanel>(null)
  const dragRef = useRef<DragState | null>(null)
  const suppressClickRef = useRef<PanelKind | null>(null)

  const globalFabRef = useRef<HTMLButtonElement | null>(null)
  const stepsFabRef = useRef<HTMLButtonElement | null>(null)
  const globalPopRef = useRef<HTMLDivElement | null>(null)
  const stepsPopRef = useRef<HTMLDivElement | null>(null)

  const effectiveOpenPanel: OpenPanel = !showStepsButton && openPanel === 'steps' ? null : openPanel

  // Close open popover on Escape
  useEffect(() => {
    if (effectiveOpenPanel === null) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenPanel(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [effectiveOpenPanel])

  // Keep opened popover safely inside viewport before paint if ball was dragged near the right/bottom edge
  useLayoutEffect(() => {
    if (effectiveOpenPanel === null) return
    const popEl = effectiveOpenPanel === 'global' ? globalPopRef.current : stepsPopRef.current
    if (!popEl) return
    const rect = popEl.getBoundingClientRect()
    const margin = 8
    let dx = 0
    let dy = 0
    if (rect.right > window.innerWidth - margin) dx = window.innerWidth - margin - rect.right
    if (rect.left + dx < margin) dx = margin - rect.left
    if (rect.bottom > window.innerHeight - margin) dy = window.innerHeight - margin - rect.bottom
    if (rect.top + dy < margin) dy = margin - rect.top
    if (Math.abs(dx) > 1 || Math.abs(dy) > 1) {
      setOffsets(prev => ({
        ...prev,
        [effectiveOpenPanel]: {
          x: Math.round(prev[effectiveOpenPanel].x + dx),
          y: Math.round(prev[effectiveOpenPanel].y + dy),
        },
      }))
    }
  }, [effectiveOpenPanel])

  const openFromFab = (panel: PanelKind) => {
    if (suppressClickRef.current === panel) {
      suppressClickRef.current = null
      return
    }
    setOpenPanel(panel)
  }

  const startDrag = (panel: PanelKind, source: 'fab' | 'header', e: ReactPointerEvent<HTMLElement>) => {
    if (source === 'header' && (e.target as HTMLElement).closest('button')) return
    const el =
      source === 'fab'
        ? panel === 'global'
          ? globalFabRef.current
          : stepsFabRef.current
        : panel === 'global'
          ? globalPopRef.current
          : stepsPopRef.current
    if (!el) return

    const cur = offsets[panel]
    const rect = el.getBoundingClientRect()
    const baseLeft = rect.left - cur.x
    const baseTop = rect.top - cur.y
    const margin = 8
    const minX = margin - baseLeft
    const maxX = Math.max(minX, window.innerWidth - margin - rect.width - baseLeft)
    const minY = margin - baseTop
    const clampHeight = source === 'fab' ? rect.height : Math.min(rect.height, 84)
    const maxY = Math.max(minY, window.innerHeight - margin - clampHeight - baseTop)

    dragRef.current = {
      panel,
      source,
      startClientX: e.clientX,
      startClientY: e.clientY,
      originX: cur.x,
      originY: cur.y,
      minX,
      maxX,
      minY,
      maxY,
      moved: false,
    }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const moveDrag = (e: ReactPointerEvent<HTMLElement>) => {
    const drag = dragRef.current
    if (!drag) return
    const rawDx = e.clientX - drag.startClientX
    const rawDy = e.clientY - drag.startClientY
    if (!drag.moved && Math.hypot(rawDx, rawDy) < DRAG_THRESHOLD_PX) return
    if (!drag.moved) {
      drag.moved = true
      setDraggingPanel(drag.panel)
    }
    const nextX = Math.max(drag.minX, Math.min(drag.maxX, drag.originX + rawDx))
    const nextY = Math.max(drag.minY, Math.min(drag.maxY, drag.originY + rawDy))
    setOffsets(prev => ({
      ...prev,
      [drag.panel]: { x: Math.round(nextX), y: Math.round(nextY) },
    }))
  }

  const endDrag = (e: ReactPointerEvent<HTMLElement>) => {
    const drag = dragRef.current
    if (!drag) return
    if (drag.moved && drag.source === 'fab') {
      suppressClickRef.current = drag.panel
    }
    dragRef.current = null
    setDraggingPanel(null)
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
  }

  const resetOffset = (panel: PanelKind) => {
    setOffsets(prev => ({ ...prev, [panel]: { x: 0, y: 0 } }))
  }

  const globalMoved = offsets.global.x !== 0 || offsets.global.y !== 0
  const stepsMoved = offsets.steps.x !== 0 || offsets.steps.y !== 0

  return (
    <aside className={styles.dock} aria-label="悬浮控制面板">
      {/* Global Settings Draggable FAB / Popover */}
      <div className={styles.fabSlot}>
        {effectiveOpenPanel !== 'global' ? (
          <button
            ref={globalFabRef}
            type="button"
            className={`${styles.fab} ${styles.fabGlobal}${draggingPanel === 'global' ? ` ${styles.fabDragging}` : ''}`}
            style={{ transform: `translate3d(${offsets.global.x}px, ${offsets.global.y}px, 0)` }}
            aria-expanded={false}
            aria-label="全局设置（点击展开，按住拖动）"
            title={`全局设置（点击展开 / 按住拖动）：${globalSummary}`}
            onPointerDown={e => startDrag('global', 'fab', e)}
            onPointerMove={moveDrag}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onClick={() => openFromFab('global')}
          >
            <svg className={styles.fabIcon} viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path
                d="M3 5h14M3 10h14M3 15h14"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
              />
              <circle cx="7" cy="5" r="2.1" fill="#ffffff" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="13" cy="10" r="2.1" fill="#ffffff" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="9" cy="15" r="2.1" fill="#ffffff" stroke="currentColor" strokeWidth="1.6" />
            </svg>
            <span className={styles.fabText}>全局设置</span>
          </button>
        ) : (
          <div
            ref={globalPopRef}
            className={`${styles.popover} ${styles.popoverGlobal}`}
            style={{ transform: `translate3d(${offsets.global.x}px, ${offsets.global.y}px, 0)` }}
            role="dialog"
            aria-label="全局设置选项"
          >
            <div
              className={`${styles.popHead}${draggingPanel === 'global' ? ` ${styles.popHeadDragging}` : ''}`}
              title="按住标题栏可自由拖动，双击复位"
              onPointerDown={e => startDrag('global', 'header', e)}
              onPointerMove={moveDrag}
              onPointerUp={endDrag}
              onPointerCancel={endDrag}
              onDoubleClick={() => resetOffset('global')}
            >
              <div className={styles.popTitleGroup}>
                <DragGripIcon />
                <strong>全局设置</strong>
                <span className={styles.popSub}>{globalSummary}</span>
              </div>
              <div className={styles.popActions}>
                {globalMoved && (
                  <button
                    type="button"
                    className={styles.closeBtn}
                    onClick={() => resetOffset('global')}
                    title="复位到默认位置"
                  >
                    复位
                  </button>
                )}
                <button
                  type="button"
                  className={styles.closeBtn}
                  onClick={() => setOpenPanel(null)}
                  aria-label="收起全局设置"
                >
                  收起
                </button>
              </div>
            </div>
            <div className={styles.popBody}>{globalPanelContent}</div>
          </div>
        )}
      </div>

      {/* Local Request Walkthrough Draggable FAB / Popover */}
      <div
        className={`${styles.fabSlot} ${styles.localSlot}${showStepsButton ? '' : ` ${styles.localHidden}`}`}
        aria-hidden={!showStepsButton}
      >
        {effectiveOpenPanel !== 'steps' ? (
          <button
            ref={stepsFabRef}
            type="button"
            tabIndex={showStepsButton ? 0 : -1}
            className={`${styles.fab} ${styles.fabSteps}${draggingPanel === 'steps' ? ` ${styles.fabDragging}` : ''}`}
            style={{ transform: `translate3d(${offsets.steps.x}px, ${offsets.steps.y}px, 0)` }}
            aria-expanded={false}
            aria-label="请求步骤演练（点击展开，按住拖动）"
            title={`请求步骤演练（点击展开 / 按住拖动）：${walkthroughFrame.shortTitle}`}
            onPointerDown={e => startDrag('steps', 'fab', e)}
            onPointerMove={moveDrag}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onClick={() => openFromFab('steps')}
          >
            {walkthroughFrame.step > 0 && (
              <em className={styles.stepBadge}>
                {walkthroughFrame.step}/{walkthroughFrame.totalSteps - 1}
              </em>
            )}
            <svg className={styles.fabIcon} viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path
                d="M6.5 4.8L15.2 10L6.5 15.2V4.8Z"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinejoin="round"
              />
            </svg>
            <span className={styles.fabText}>请求步骤</span>
          </button>
        ) : (
          <div
            ref={stepsPopRef}
            className={`${styles.popover} ${styles.popoverSteps}`}
            style={{ transform: `translate3d(${offsets.steps.x}px, ${offsets.steps.y}px, 0)` }}
            role="dialog"
            aria-label="新增请求演练步骤（三级）"
          >
            <div
              className={`${styles.popHead}${draggingPanel === 'steps' ? ` ${styles.popHeadDragging}` : ''}`}
              title="按住标题栏可自由拖动，双击复位"
              onPointerDown={e => startDrag('steps', 'header', e)}
              onPointerMove={moveDrag}
              onPointerUp={endDrag}
              onPointerCancel={endDrag}
              onDoubleClick={() => resetOffset('steps')}
            >
              <div className={styles.popTitleGroup}>
                <DragGripIcon />
                <strong>请求步骤</strong>
                <span className={styles.popSub}>
                  {walkthroughFrame.step}/{walkthroughFrame.totalSteps - 1}
                </span>
              </div>
              <div className={styles.popActions}>
                {stepsMoved && (
                  <button
                    type="button"
                    className={styles.closeBtn}
                    onClick={() => resetOffset('steps')}
                    title="复位到默认位置"
                  >
                    复位
                  </button>
                )}
                <button
                  type="button"
                  className={styles.closeBtn}
                  onClick={() => setOpenPanel(null)}
                  aria-label="收起请求步骤"
                >
                  收起
                </button>
              </div>
            </div>

            <StepHierarchyControls walkthroughFrame={walkthroughFrame} onStepChange={onStepChange} />
          </div>
        )}
      </div>
    </aside>
  )
}
