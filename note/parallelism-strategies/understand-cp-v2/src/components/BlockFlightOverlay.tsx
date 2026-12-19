import { useLayoutEffect, useState, type CSSProperties, type RefObject } from 'react'
import type { BlockFlight } from '../features/forward.ts'
import {
  buildFlightScene,
  flightGeometry,
  verticalArcGeometry,
  type FlightRectPair,
  type FlightScene,
} from '../features/flightGeometry.ts'

export function BlockFlightOverlay({
  containerRef,
  flights,
  opLabel,
  paused,
  replayKey,
  layoutKey,
}: {
  containerRef: RefObject<HTMLDivElement | null>
  flights: BlockFlight[]
  opLabel?: string
  paused: boolean
  replayKey: number
  layoutKey: string
}) {
  const [scene, setScene] = useState<FlightScene<BlockFlight> | null>(null)

  useLayoutEffect(() => {
    const el = containerRef.current
    if (!el || paused) {
      setScene(null)
      return
    }

    const measure = () => {
      const box = el.getBoundingClientRect()
      if (box.width === 0 || box.height === 0) {
        setScene(null)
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

      const next = buildFlightScene(pairs, box.width, box.height, opLabel)
      setScene(prev => (prev && next && prev.sig === next.sig ? prev : next))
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
  }, [containerRef, flights, opLabel, paused, layoutKey])

  if (paused || !scene || !scene.items.length) return null

  const measured = scene.items.map(item => ({ item, geom: flightGeometry(item) }))

  return (
    <div className="flight-layer" aria-hidden="true" key={replayKey}>
      <svg
        className="flight-trails"
        width={scene.width}
        height={scene.height}
        viewBox={`0 0 ${scene.width} ${scene.height}`}
      >
        {measured.map(({ item, geom }) => {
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

        {scene.verticalArcs.map(group => {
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
      </svg>

      {scene.badges.map(badge => (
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

      {measured.map(({ item: { flight, w, h }, geom }) => {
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
