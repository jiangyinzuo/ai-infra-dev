import { type RefObject, useLayoutEffect, useRef, useState } from 'react'
import type { WalkthroughConnectorArrow } from '../../features/kv-manager/kvWalkthrough.ts'
import styles from './WalkthroughFlowOverlay.module.css'

interface ZoomProjectionLink {
  id: string
  fromAnchor: string
  toAnchor: string
  color: string
}

interface Props {
  containerRef: RefObject<HTMLDivElement | null>
  arrows: readonly WalkthroughConnectorArrow[]
  zoomLinks?: readonly ZoomProjectionLink[]
}

interface ComputedPath {
  id: string
  d: string
  x0: number
  y0: number
  labelX: number
  labelY: number
  pillWidth: number
  label: string
  color: string
  dashed: boolean
}

interface ComputedZoomCone {
  id: string
  x1a: number
  y1a: number
  x1b: number
  y1b: number
  x2a: number
  y2a: number
  x2b: number
  y2b: number
  color: string
}

function anchorPoint(rect: DOMRect, base: DOMRect, side: 'left' | 'right' | 'top' | 'bottom'): [number, number] {
  const lx = rect.left - base.left
  const ty = rect.top - base.top
  if (side === 'left') return [lx, ty + rect.height / 2]
  if (side === 'right') return [lx + rect.width, ty + rect.height / 2]
  if (side === 'top') return [lx + rect.width / 2, ty]
  return [lx + rect.width / 2, ty + rect.height]
}

function estimatePillWidth(label: string): number {
  let width = 18
  for (const ch of label) {
    width += ch.charCodeAt(0) > 127 ? 10.4 : 6.4
  }
  return Math.max(118, Math.ceil(width))
}

function buildCoordUnderCurve(
  arrow: WalkthroughConnectorArrow,
  p0: [number, number],
  p3: [number, number],
  containerWidth: number,
  pillWidth: number,
): Omit<ComputedPath, 'id' | 'label' | 'color' | 'dashed' | 'pillWidth'> {
  const [x0, y0] = p0
  const [x3, y3] = p3
  const isFromCoord = arrow.fromSide === 'bottom'
  const coordX = isFromCoord ? x0 : x3
  const coordY = isFromCoord ? y0 : y3
  const nodeX = isFromCoord ? x3 : x0
  const laneY = coordY + 34 + (arrow.labelDy ?? 0)
  const gutterX = nodeX + (coordX > nodeX ? 14 : -14)
  const cx1 = isFromCoord ? coordX : gutterX
  const cy1 = isFromCoord ? laneY + 18 : laneY + 10
  const cx2 = isFromCoord ? gutterX : coordX
  const cy2 = isFromCoord ? laneY + 10 : laneY + 18
  const labelX = Math.max(pillWidth / 2 + 6, Math.min(containerWidth - pillWidth / 2 - 6, coordX))
  return {
    d: `M ${x0.toFixed(1)} ${y0.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x3.toFixed(1)} ${y3.toFixed(1)}`,
    x0,
    y0,
    labelX,
    labelY: laneY,
  }
}

function buildCurveGeometry(
  arrow: WalkthroughConnectorArrow,
  p0: [number, number],
  p3: [number, number],
  containerWidth: number,
  pillWidth: number,
): Omit<ComputedPath, 'id' | 'label' | 'color' | 'dashed' | 'pillWidth'> {
  if (arrow.curveStyle === 'coord_under') {
    return buildCoordUnderCurve(arrow, p0, p3, containerWidth, pillWidth)
  }
  const [x0, y0] = p0
  const [x3, y3] = p3
  let cx1: number
  let cy1: number
  let cx2: number
  let cy2: number

  if (arrow.curveStyle === 'col3_right_arc') {
    const arcX = Math.min(containerWidth - 6, Math.max(x0, x3) + 28)
    cx1 = arcX
    cy1 = y0
    cx2 = arcX
    cy2 = y3
  } else if (arrow.curveStyle === 'col3_left_arc') {
    const arcX = Math.max(6, Math.min(x0, x3) - 28)
    cx1 = arcX
    cy1 = y0
    cx2 = arcX
    cy2 = y3
  } else if (arrow.curveStyle === 'col3_inner_s') {
    const bend = Math.max(44, Math.min(76, Math.abs(y3 - y0) * 0.34))
    cx1 = x0 + bend
    cy1 = y0 - bend * 0.8
    cx2 = x3 + bend * 0.9
    cy2 = y3 + bend * 0.85
  } else if (
    (arrow.fromSide === 'bottom' || arrow.fromSide === 'top') &&
    (arrow.toSide === 'top' || arrow.toSide === 'bottom')
  ) {
    const dy = Math.max(8, Math.min(Math.abs(y3 - y0) * 0.45, 72))
    cx1 = x0
    cy1 = y0 + (arrow.fromSide === 'bottom' ? dy : -dy)
    cx2 = x3
    cy2 = y3 + (arrow.toSide === 'bottom' ? dy : -dy)
  } else {
    const dx = Math.max(10, Math.min(Math.abs(x3 - x0) * 0.45, 84))
    const fromDir = arrow.fromSide === 'left' ? -1 : 1
    const toDir = arrow.toSide === 'right' ? 1 : -1
    cx1 = x0 + fromDir * dx
    cy1 = y0 - Math.sign(y0 - y3) * 18
    cx2 = x3 + toDir * dx
    cy2 = y3 + Math.sign(y0 - y3) * 18
  }

  const mx = 0.125 * x0 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x3
  const my = 0.125 * y0 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y3 + (arrow.labelDy ?? 0)
  const pillHalf = pillWidth / 2
  const labelX = Math.max(pillHalf + 6, Math.min(containerWidth - pillHalf - 6, mx))

  return {
    d: `M ${x0.toFixed(1)} ${y0.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x3.toFixed(1)} ${y3.toFixed(1)}`,
    x0,
    y0,
    labelX,
    labelY: my,
  }
}

function computeZoomCone(id: string, src: DOMRect, dst: DOMRect, base: DOMRect, color: string): ComputedZoomCone {
  const sL = src.left - base.left
  const sR = src.right - base.left
  const sT = src.top - base.top
  const sB = src.bottom - base.top
  const dL = dst.left - base.left
  const dR = dst.right - base.left
  const dT = dst.top - base.top
  const dB = dst.bottom - base.top

  if (dR <= sL) {
    return { id, x1a: sL, y1a: sT, x1b: dR, y1b: dT, x2a: sL, y2a: sB, x2b: dR, y2b: dB, color }
  }
  if (dL >= sR) {
    return { id, x1a: sR, y1a: sT, x1b: dL, y1b: dT, x2a: sR, y2a: sB, x2b: dL, y2b: dB, color }
  }
  if (dB <= sT) {
    return { id, x1a: sL, y1a: sT, x1b: dL, y1b: dB, x2a: sR, y2a: sT, x2b: dR, y2b: dB, color }
  }
  return { id, x1a: sL, y1a: sB, x1b: dL, y1b: dT, x2a: sR, y2a: sB, x2b: dR, y2b: dT, color }
}

export function WalkthroughFlowOverlay({ containerRef, arrows, zoomLinks = [] }: Props) {
  const overlayRef = useRef<SVGSVGElement | null>(null)
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  const [paths, setPaths] = useState<ComputedPath[]>([])
  const [zoomCones, setZoomCones] = useState<ComputedZoomCone[]>([])

  useLayoutEffect(() => {
    const container = containerRef.current
    if (!container || (arrows.length === 0 && zoomLinks.length === 0)) {
      setPaths([])
      setZoomCones([])
      return
    }

    const compute = () => {
      const base = container.getBoundingClientRect()
      if (base.width <= 0 || base.height <= 0) return
      setSize({ w: base.width, h: base.height })

      const next: ComputedPath[] = []
      for (const arrow of arrows) {
        const fromEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${arrow.fromAnchor}"]`)
        const toEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${arrow.toAnchor}"]`)
        if (!fromEl || !toEl) continue
        const p0 = anchorPoint(fromEl.getBoundingClientRect(), base, arrow.fromSide)
        const p3 = anchorPoint(toEl.getBoundingClientRect(), base, arrow.toSide)
        const pillWidth = estimatePillWidth(arrow.label)
        const geom = buildCurveGeometry(arrow, p0, p3, base.width, pillWidth)
        next.push({
          id: arrow.id,
          ...geom,
          pillWidth,
          label: arrow.label,
          color: arrow.color,
          dashed: Boolean(arrow.dashed),
        })
      }
      setPaths(next)

      const cones: ComputedZoomCone[] = []
      for (const link of zoomLinks) {
        const srcEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${link.fromAnchor}"]`)
        const dstEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${link.toAnchor}"]`)
        if (!srcEl || !dstEl) continue
        cones.push(computeZoomCone(link.id, srcEl.getBoundingClientRect(), dstEl.getBoundingClientRect(), base, link.color))
      }
      setZoomCones(cones)
    }

    let rafId: number | null = null
    const schedule = () => {
      if (rafId !== null) cancelAnimationFrame(rafId)
      rafId = requestAnimationFrame(() => {
        rafId = null
        compute()
      })
    }

    compute()
    schedule()

    const resizeObserver = new ResizeObserver(schedule)
    resizeObserver.observe(container)
    for (const child of Array.from(container.children)) {
      if (child instanceof HTMLElement) resizeObserver.observe(child)
    }
    for (const link of zoomLinks) {
      const srcEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${link.fromAnchor}"]`)
      const dstEl = container.querySelector<HTMLElement>(`[data-wt-anchor="${link.toAnchor}"]`)
      if (srcEl) resizeObserver.observe(srcEl)
      if (dstEl) resizeObserver.observe(dstEl)
    }

    const mutationObserver = new MutationObserver(records => {
      const svgEl = overlayRef.current
      if (svgEl && records.every(r => svgEl.contains(r.target))) return
      schedule()
    })
    mutationObserver.observe(container, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['data-wt-anchor', 'class', 'style'],
    })

    return () => {
      if (rafId !== null) cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      mutationObserver.disconnect()
    }
  }, [containerRef, arrows, zoomLinks])

  if ((paths.length === 0 && zoomCones.length === 0) || size.w <= 0 || size.h <= 0) return null

  return (
    <svg
      ref={overlayRef}
      className={styles.overlay}
      width={size.w}
      height={size.h}
      viewBox={`0 0 ${size.w} ${size.h}`}
      aria-hidden="true"
    >
      <defs>
        {paths.map(p => (
          <marker
            key={`mk-${p.id}`}
            id={`wt-arr-${p.id}`}
            viewBox="0 0 10 10"
            refX="8.5"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill={p.color} />
          </marker>
        ))}
      </defs>

      {/* Dashed magnifier projection cones (Slab -> Zoom Box, Band/Kernel Block -> Component Box) */}
      {zoomCones.map(cone => (
        <g key={cone.id}>
          <polygon
            points={`${cone.x1a},${cone.y1a} ${cone.x1b},${cone.y1b} ${cone.x2b},${cone.y2b} ${cone.x2a},${cone.y2a}`}
            fill={cone.color}
            fillOpacity="0.06"
          />
          <line
            x1={cone.x1a}
            y1={cone.y1a}
            x2={cone.x1b}
            y2={cone.y1b}
            stroke={cone.color}
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
          <line
            x1={cone.x2a}
            y1={cone.y2a}
            x2={cone.x2b}
            y2={cone.y2b}
            stroke={cone.color}
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
        </g>
      ))}

      {paths.map(p => (
        <g key={p.id}>
          <path d={p.d} fill="none" stroke="rgba(255,255,255,0.88)" strokeWidth="5.5" strokeLinecap="round" />
          <path
            d={p.d}
            fill="none"
            stroke={p.color}
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeDasharray={p.dashed ? '6 4' : undefined}
            markerEnd={`url(#wt-arr-${p.id})`}
          />
          <circle cx={p.x0} cy={p.y0} r="3.6" fill={p.color} stroke="#ffffff" strokeWidth="1.4" />
          <rect
            x={p.labelX - p.pillWidth / 2}
            y={p.labelY - 11}
            width={p.pillWidth}
            height="22"
            rx="11"
            fill="#ffffff"
            stroke={p.color}
            strokeWidth="1.4"
          />
          <text
            x={p.labelX}
            y={p.labelY + 3.6}
            textAnchor="middle"
            fill={p.color}
            fontSize="10.2"
            fontWeight="700"
            fontFamily="ui-monospace, Consolas, 'Liberation Mono', monospace"
          >
            {p.label}
          </text>
        </g>
      ))}
    </svg>
  )
}
