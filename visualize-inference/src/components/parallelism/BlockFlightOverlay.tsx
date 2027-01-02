import { useLayoutEffect, useState, type CSSProperties, type RefObject } from 'react'
import type { BlockFlight, InPlaceOpAnnotation } from '../../features/parallelism/forward.ts'
import {
  buildFlightScene,
  flightGeometry,
  placeInPlaceCallouts,
  verticalArcGeometry,
  type FlightRectPair,
  type FlightScene,
  type InPlaceCallout,
  type InPlaceRowInput,
  type Rect,
} from '../../features/parallelism/flightGeometry.ts'

interface OverlayState {
  sig: string
  width: number
  height: number
  scene: FlightScene<BlockFlight> | null
  callouts: InPlaceCallout[]
}

export function BlockFlightOverlay({
  containerRef,
  flights,
  opLabel,
  inPlaceOp,
  paused,
  replayKey,
  layoutKey,
}: {
  containerRef: RefObject<HTMLDivElement | null>
  flights: BlockFlight[]
  opLabel?: string
  inPlaceOp?: InPlaceOpAnnotation
  paused: boolean
  replayKey: number
  layoutKey: string
}) {
  const [overlay, setOverlay] = useState<OverlayState | null>(null)

  useLayoutEffect(() => {
    void layoutKey
    const el = containerRef.current
    if (!el || paused) {
      setOverlay(null)
      return
    }

    const measure = () => {
      const box = el.getBoundingClientRect()
      if (box.width === 0 || box.height === 0) {
        setOverlay(null)
        return
      }

      const pairs: FlightRectPair<BlockFlight>[] = []
      for (const f of flights) {
        const srcEl = el.querySelector<HTMLElement>(
          `[data-anchor="${f.fromSide}-${f.fromRank}-${f.fromTrack}"] [data-pos="${f.pos}"]`,
        )
        const dstEl = el.querySelector<HTMLElement>(
          `[data-anchor="${f.toSide}-${f.toRank}-${f.toTrack}"] [data-pos="${f.pos}"]`,
        )
        if (!srcEl || !dstEl) continue
        const sr = srcEl.getBoundingClientRect()
        const dr = dstEl.getBoundingClientRect()
        if (sr.width === 0 || dr.width === 0) continue
        pairs.push({
          flight: f,
          src: { x: sr.left - box.left, y: sr.top - box.top, w: sr.width, h: sr.height },
          dst: { x: dr.left - box.left, y: dr.top - box.top, w: dr.width, h: dr.height },
        })
      }

      const scene = buildFlightScene(pairs, box.width, box.height, opLabel)

      let callouts: InPlaceCallout[] = []
      if (inPlaceOp) {
        const rows = el.querySelectorAll<HTMLElement>(
          `[data-anchor^="${inPlaceOp.side}-"][data-anchor$="-${inPlaceOp.track}"]`,
        )
        const inputs: InPlaceRowInput[] = []
        rows.forEach(rowEl => {
          const anchor = rowEl.dataset.anchor ?? ''
          const blocksEl = rowEl.querySelector<HTMLElement>('.blocks')
          if (!blocksEl) return
          const br = blocksEl.getBoundingClientRect()
          if (br.width === 0) return
          let blocksRight = br.right - box.left
          const nextCells = Array.from(rowEl.querySelectorAll<HTMLElement>('.next-cell button.in-place'))
          const blockCells = Array.from(blocksEl.querySelectorAll<HTMLElement>('.tok.in-place'))
          const useNext = inPlaceOp.domain === 'decode' && nextCells.length > 0
          if (useNext) {
            // Avoid overlapping a released replay cell at the rightmost slot (e.g. pos = last on D)
            const releasedRight = blocksEl.querySelectorAll<HTMLElement>('.tok.released, .tok.on')
            releasedRight.forEach(rel => {
              const rr = rel.getBoundingClientRect()
              if (rr.width > 0 && br.right - rr.right < rr.width * 1.5) {
                blocksRight = Math.min(blocksRight, rr.left - box.left - 4)
              }
            })
          }
          const blocksLeft = br.left - box.left
          const blocksBounds: Rect = { x: blocksLeft, y: br.top - box.top, w: Math.max(0, blocksRight - blocksLeft), h: br.height }
          const chosen = useNext ? nextCells : blockCells.length > 0 ? blockCells : nextCells
          if (!chosen.length) return
          const rects: Rect[] = []
          for (const c of chosen) {
            const cr = c.getBoundingClientRect()
            if (cr.width > 0 && cr.height > 0) {
              rects.push({ x: cr.left - box.left, y: cr.top - box.top, w: cr.width, h: cr.height })
            }
          }
          if (!rects.length) return
          inputs.push({ id: `inplace-${anchor}`, cells: rects, blocksBounds, inNextCell: useNext || blockCells.length === 0 })
        })
        callouts = placeInPlaceCallouts(inputs, inPlaceOp.formula, inPlaceOp.color, box.width, inPlaceOp.tag)
      }

      if (!scene && !callouts.length) {
        setOverlay(null)
        return
      }

      const calloutSig = callouts
        .map(c => `${c.id}@${c.x.toFixed(1)},${c.y.toFixed(1)},${c.placement},${c.formula}`)
        .join(';')
      const sig = `${Math.round(box.width)}x${Math.round(box.height)}|${scene?.sig ?? ''}|${calloutSig}`
      const next: OverlayState = { sig, width: box.width, height: box.height, scene, callouts }
      setOverlay(prev => (prev && prev.sig === next.sig ? prev : next))
    }

    measure()
    const raf = requestAnimationFrame(measure)
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    window.addEventListener('resize', measure)
    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [containerRef, flights, opLabel, inPlaceOp, paused, layoutKey])

  if (paused || !overlay) return null
  const { scene, callouts, width, height } = overlay
  const measured = scene ? scene.items.map(item => ({ item, geom: flightGeometry(item) })) : []

  return (
    <div className="flight-layer" aria-hidden="true" key={replayKey}>
      <svg
        className="flight-trails"
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
      >
        {scene &&
          measured.map(({ item, geom }) => {
            if (!scene.individualTrailIds.has(item.flight.id)) return null
            const color = item.flight.toColor
            return (
              <g key={`trail-${item.flight.id}`} className="flight-trail-group">
                <path d={geom.trailPath} className="flight-trail" stroke={color} />
                {geom.startHead ? (
                  <polygon points={geom.startHead.points} fill={color} className="flight-trail-head" />
                ) : (
                  <circle
                    cx={geom.sx}
                    cy={geom.sy}
                    r="2.6"
                    fill={item.flight.fromColor}
                    className="flight-trail-dot"
                  />
                )}
                <polygon points={geom.head.points} fill={color} className="flight-trail-head" />
              </g>
            )
          })}

        {scene &&
          scene.verticalArcs.map(group => {
            const { haloPath, arcPaths, branches, heads, dots } = verticalArcGeometry(group)
            return (
              <g key={group.id} className="flight-trail-group">
                <path d={haloPath} className="reduce-arc-halo" />
                {branches.map((b, idx) => (
                  <path key={`vh-${idx}`} d={b.d} className="reduce-arc-halo" />
                ))}
                {arcPaths.map((d, idx) => (
                  <path key={`va-spine-${idx}`} d={d} className="flight-trail" stroke={group.color} />
                ))}
                {branches.map((b, idx) => (
                  <g key={`vb-${idx}`}>
                    <path d={b.d} className="reduce-arc-trail" stroke={group.color} />
                    <circle cx={b.jx} cy={b.jy} r="1.6" fill={group.color} className="flight-trail-dot" />
                  </g>
                ))}
                {dots.map((pt, idx) => (
                  <circle key={`vd-${idx}`} cx={pt.x} cy={pt.y} r="2.6" fill={group.fromColor} className="flight-trail-dot" />
                ))}
                {heads.map((tip, idx) => (
                  <polygon key={`va-${idx}`} points={tip.points} fill={group.color} className="flight-trail-head" />
                ))}
              </g>
            )
          })}

        {callouts.map(c =>
          c.connector ? (
            <g key={`conn-${c.id}`} className="inplace-conn-group">
              <line
                x1={c.connector.x1}
                y1={c.connector.y1}
                x2={c.connector.x2}
                y2={c.connector.y2}
                className="reduce-arc-halo"
              />
              <line
                x1={c.connector.x1}
                y1={c.connector.y1}
                x2={c.connector.x2}
                y2={c.connector.y2}
                stroke={c.color}
                className="inplace-connector"
              />
              <circle
                cx={c.connector.x2}
                cy={c.connector.y2}
                r="2.4"
                fill={c.color}
                className="flight-trail-dot"
              />
            </g>
          ) : null,
        )}
      </svg>

      {scene &&
        scene.badges.map(badge => (
          <div
            key={badge.id}
            className="flight-op-label placement-center"
            style={{
              left: `${badge.x.toFixed(1)}px`,
              top: `${badge.y.toFixed(1)}px`,
              '--op-c': badge.color,
            } as CSSProperties}
          >
            {badge.text}
          </div>
        ))}

      {callouts.map(c => (
        <div
          key={c.id}
          className={`inplace-callout placement-${c.placement}`}
          style={{
            left: `${c.x.toFixed(1)}px`,
            top: `${c.y.toFixed(1)}px`,
            '--op-c': c.color,
          } as CSSProperties}
        >
          {c.tag && <em className="inplace-tag">{c.tag}</em>}
          <span className="inplace-formula">↻ {c.formula}</span>
          {c.inlineArrow === 'right' && <span className="inplace-arrow">→</span>}
        </div>
      ))}

      {scene &&
        measured.map(({ item: { flight, w, h }, geom }) => {
          if (flight.trailOnly) return null
          const style = {
            width: `${w}px`,
            height: `${h}px`,
            offsetPath: `path("${geom.flightPath}")`,
            '--from-c': flight.fromColor,
            '--to-c': flight.toColor,
          } as CSSProperties
          const symbol =
            w >= 18
              ? flight.kind === 'reduce'
                ? '+'
                : flight.kind === 'swap'
                  ? '⇄'
                  : ''
              : ''
          return (
            <div
              key={flight.id}
              className={`flight-block flight-${flight.kind}`}
              style={style}
            >
              {symbol}
            </div>
          )
        })}
    </div>
  )
}
