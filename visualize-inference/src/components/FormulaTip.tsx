import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { autoUpdate, computePosition, flip, offset, shift } from '@floating-ui/dom'
import styles from './FormulaTip.module.css'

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
  const popRef = useRef<HTMLSpanElement | null>(null)
  const [openState, setOpenState] = useState(false)
  const [coords, setCoords] = useState<{ x: number; y: number; ready: boolean }>({ x: 0, y: 0, ready: false })

  const open = useCallback(() => {
    if (!tip) return
    setOpenState(true)
  }, [tip])

  const close = useCallback(() => {
    setOpenState(false)
    setCoords(prev => (prev.ready ? { ...prev, ready: false } : prev))
  }, [])

  useLayoutEffect(() => {
    if (!openState || !anchorRef.current || !popRef.current) return
    const anchor = anchorRef.current
    const floating = popRef.current
    const update = () => {
      void computePosition(anchor, floating, {
        strategy: 'fixed',
        placement: 'top',
        middleware: [offset(8), flip({ padding: 12 }), shift({ padding: 12 })],
      }).then(({ x, y }) => {
        setCoords({ x: Math.round(x), y: Math.round(y), ready: true })
      })
    }
    return autoUpdate(anchor, floating, update)
  }, [openState])

  useEffect(() => {
    if (!openState) return
    const onScroll = () => close()
    window.addEventListener('scroll', onScroll, true)
    return () => window.removeEventListener('scroll', onScroll, true)
  }, [openState, close])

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
      {openState &&
        typeof document !== 'undefined' &&
        createPortal(
          <span
            ref={popRef}
            role="tooltip"
            className={styles.popover}
            style={{
              left: `${coords.x}px`,
              top: `${coords.y}px`,
              visibility: coords.ready ? 'visible' : 'hidden',
            }}
          >
            {tip}
          </span>,
          document.body,
        )}
    </>
  )
}
