import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import styles from './FormulaTip.module.css'

interface TipPos {
  left: number
  top: number
  placeBelow: boolean
}

export function FormulaTip({
  tip,
  children,
  className,
  block = false,
}: {
  tip: string | null | undefined
  children: ReactNode
  className?: string
  block?: boolean
}) {
  const anchorRef = useRef<HTMLSpanElement | null>(null)
  const [pos, setPos] = useState<TipPos | null>(null)

  const open = useCallback(() => {
    const el = anchorRef.current
    if (!el || !tip) return
    const rect = el.getBoundingClientRect()
    const center = rect.left + rect.width / 2
    const vw = typeof window !== 'undefined' ? window.innerWidth : 1200
    const left = Math.max(190, Math.min(vw - 190, center))
    const placeBelow = rect.top < 120
    setPos({
      left,
      top: placeBelow ? rect.bottom + 8 : rect.top - 8,
      placeBelow,
    })
  }, [tip])

  const close = useCallback(() => setPos(null), [])

  useEffect(() => {
    if (!pos) return
    const onScroll = () => setPos(null)
    window.addEventListener('scroll', onScroll, true)
    return () => window.removeEventListener('scroll', onScroll, true)
  }, [pos])

  if (!tip) {
    return className ? <span className={className}>{children}</span> : <>{children}</>
  }

  return (
    <>
      <span
        ref={anchorRef}
        className={`${block ? styles.anchorBlock : styles.anchor}${className ? ` ${className}` : ''}`}
        tabIndex={0}
        onMouseEnter={open}
        onMouseLeave={close}
        onFocus={open}
        onBlur={close}
      >
        {children}
      </span>
      {pos &&
        typeof document !== 'undefined' &&
        createPortal(
          <span
            role="tooltip"
            className={`${styles.popover}${pos.placeBelow ? ` ${styles.below}` : ` ${styles.above}`}`}
            style={{ left: `${pos.left}px`, top: `${pos.top}px` }}
          >
            {tip}
          </span>,
          document.body,
        )}
    </>
  )
}
