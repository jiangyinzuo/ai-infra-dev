/**
 * Pure, DOM-free geometry engine for block-flight animations, vertical collective arcs,
 * arrowheads, and operator badge placement. Can be unit-tested directly in Node.
 */

export interface FlightSpec {
  id: string
  kind: 'copy' | 'reduce' | 'swap'
  allReduce?: boolean
  trailOnly?: boolean
  fromSide: string
  fromRank: number
  fromTrack: string
  toSide: string
  toRank: number
  toTrack: string
  pos: number
  fromColor: string
  toColor: string
}

export interface Rect {
  x: number
  y: number
  w: number
  h: number
}

export interface FlightRectPair<T extends FlightSpec = FlightSpec> {
  flight: T
  src: Rect
  dst: Rect
}

export interface MeasuredFlight<T extends FlightSpec = FlightSpec> {
  flight: T
  x: number
  y: number
  w: number
  h: number
  dx: number
  dy: number
  bowX: number
  hasReverse: boolean
}

export interface VerticalArcNode {
  nodeKey: string
  side: string
  rank: number
  x: number
  y: number
  w: number
  h: number
  isSource: boolean
  isTarget: boolean
}

export interface VerticalArcGroup {
  id: string
  fromColor: string
  color: string
  allReduce: boolean
  /** Optional extra spine bow (px) to separate parallel multi-layer bulk arcs in the same token column. */
  extraBow?: number
  nodes: VerticalArcNode[]
}

export interface OpBadge {
  id: string
  text: string
  x: number
  y: number
  color: string
}

export interface FlightScene<T extends FlightSpec = FlightSpec> {
  sig: string
  width: number
  height: number
  items: MeasuredFlight<T>[]
  individualTrailIds: Set<string>
  verticalArcs: VerticalArcGroup[]
  badges: OpBadge[]
}

export interface ArrowTip {
  tipX: number
  tipY: number
  ux: number
  uy: number
  points: string
}

export interface VerticalArcBranch {
  d: string
  jx: number
  jy: number
  isDest: boolean
}

export interface VerticalArcGeom {
  haloPath: string
  /** One or two directed spine paths whose SVG direction matches true data flow so dashed trails march outward from source(s) to target(s). */
  arcPaths: string[]
  branches: VerticalArcBranch[]
  heads: ArrowTip[]
  dots: { x: number; y: number }[]
}

export interface SingleFlightGeom {
  flightPath: string
  trailPath: string
  head: ArrowTip
  startHead: ArrowTip | null
  sx: number
  sy: number
}

interface Pt {
  x: number
  y: number
}

type SpineSeg =
  | { kind: 'L'; p0: Pt; p1: Pt }
  | { kind: 'C'; p0: Pt; c1: Pt; c2: Pt; p3: Pt }

function lerpPt(a: Pt, b: Pt, t: number): Pt {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t }
}

function splitCubic(seg: Extract<SpineSeg, { kind: 'C' }>, t: number): [SpineSeg, SpineSeg] {
  const m0 = lerpPt(seg.p0, seg.c1, t)
  const m1 = lerpPt(seg.c1, seg.c2, t)
  const m2 = lerpPt(seg.c2, seg.p3, t)
  const q0 = lerpPt(m0, m1, t)
  const q1 = lerpPt(m1, m2, t)
  const mid = lerpPt(q0, q1, t)
  return [
    { kind: 'C', p0: seg.p0, c1: m0, c2: q0, p3: mid },
    { kind: 'C', p0: mid, c1: q1, c2: m2, p3: seg.p3 },
  ]
}

function reverseSeg(seg: SpineSeg): SpineSeg {
  if (seg.kind === 'L') return { kind: 'L', p0: seg.p1, p1: seg.p0 }
  return { kind: 'C', p0: seg.p3, c1: seg.c2, c2: seg.c1, p3: seg.p0 }
}

function reverseSpine(segs: SpineSeg[]): SpineSeg[] {
  return segs.slice().reverse().map(reverseSeg)
}

function segsToPath(segs: SpineSeg[]): string {
  if (!segs.length) return ''
  const parts: string[] = [`M ${segs[0].p0.x.toFixed(1)} ${segs[0].p0.y.toFixed(1)}`]
  for (const s of segs) {
    if (s.kind === 'L') {
      parts.push(`L ${s.p1.x.toFixed(1)} ${s.p1.y.toFixed(1)}`)
    } else {
      parts.push(
        `C ${s.c1.x.toFixed(1)} ${s.c1.y.toFixed(1)}, ${s.c2.x.toFixed(1)} ${s.c2.y.toFixed(1)}, ${s.p3.x.toFixed(1)} ${s.p3.y.toFixed(1)}`,
      )
    }
  }
  return parts.join(' ')
}

export function arrowHead(
  tipX: number,
  tipY: number,
  ux: number,
  uy: number,
  headLen: number,
  headHalf: number,
): ArrowTip {
  const px = -uy
  const py = ux
  const baseX = tipX - ux * headLen
  const baseY = tipY - uy * headLen
  const points = `${tipX.toFixed(1)},${tipY.toFixed(1)} ${(baseX + px * headHalf).toFixed(1)},${(baseY + py * headHalf).toFixed(1)} ${(baseX - px * headHalf).toFixed(1)},${(baseY - py * headHalf).toFixed(1)}`
  return { tipX, tipY, ux, uy, points }
}

/**
 * Smooth vertical bowed path from (sx, sy) to (ex, ey) whose entry and exit tangents
 * are strictly vertical (0, ±1) so arrowheads align dead-straight with rectangular cell edges.
 */
export function verticalBowPath(sx: number, sy: number, ex: number, ey: number, bow: number, stem = 0): string {
  const dy = ey - sy
  const dir = dy >= 0 ? 1 : -1
  const absDy = Math.abs(dy)
  if (Math.abs(bow) < 0.5 && Math.abs(ex - sx) < 0.5) {
    return `M ${sx.toFixed(1)} ${sy.toFixed(1)} L ${ex.toFixed(1)} ${ey.toFixed(1)}`
  }
  const s = Math.min(stem, Math.max(0, absDy * 0.14))
  const y0 = sy + dir * s
  const y1 = ey - dir * s
  const mx = (sx + ex) / 2 + bow
  const my = (y0 + y1) / 2
  const k = (y1 - y0) / 6
  const lead = s > 0.5 ? `L ${sx.toFixed(1)} ${y0.toFixed(1)} ` : ''
  const tail = s > 0.5 ? ` L ${ex.toFixed(1)} ${ey.toFixed(1)}` : ''
  return (
    `M ${sx.toFixed(1)} ${sy.toFixed(1)} ${lead}` +
    `C ${sx.toFixed(1)} ${(y0 + k).toFixed(1)}, ${mx.toFixed(1)} ${(my - k).toFixed(1)}, ${mx.toFixed(1)} ${my.toFixed(1)} ` +
    `C ${mx.toFixed(1)} ${(my + k).toFixed(1)}, ${ex.toFixed(1)} ${(y1 - k).toFixed(1)}, ${ex.toFixed(1)} ${y1.toFixed(1)}` +
    tail
  )
}

export function verticalSpineBow(cellWidth: number): number {
  return Math.min(13, Math.max(9.5, cellWidth * 0.34))
}

export function verticalArcGeometry(group: VerticalArcGroup): VerticalArcGeom {
  const { nodes, allReduce, extraBow = 0 } = group
  const first = nodes[0]
  const last = nodes[nodes.length - 1]
  const xCell = first.x + first.w / 2
  const yTopEdge = first.y + first.h
  const yBotEdge = last.y
  const spanY = Math.max(40, yBotEdge - yTopEdge)
  const bow = verticalSpineBow(first.w) + extraBow
  const belly = 3
  const xSpine = xCell + bow

  const topIsDest = allReduce || first.isTarget
  const botIsDest = allReduce || last.isTarget
  const yTopStart = topIsDest ? yTopEdge + 3 : yTopEdge + 0.5
  const yBotEnd = botIsDest ? yBotEdge - 3 : yBotEdge - 0.5

  // Straight vertical stems at both ends (so arrows sit 100% coaxially on vertical lines),
  // curving smoothly into a gentle continuous big vertical arc passing every middle card.
  const stem = Math.min(13, spanY * 0.08)
  const turn = Math.min(26, Math.max(14, (spanY - 2 * stem) * 0.18))
  const yTopStem = yTopEdge + stem
  const yTopElbow = yTopStem + turn
  const yBotStem = yBotEdge - stem
  const yBotElbow = yBotStem - turn
  const yMid = (yTopElbow + yBotElbow) / 2
  const kMid = (yBotElbow - yTopElbow) / 6
  const xApex = xSpine + belly

  const upperBelly: Extract<SpineSeg, { kind: 'C' }> = {
    kind: 'C',
    p0: { x: xSpine, y: yTopElbow },
    c1: { x: xSpine, y: yTopElbow + kMid },
    c2: { x: xApex, y: yMid - kMid },
    p3: { x: xApex, y: yMid },
  }
  const lowerBelly: Extract<SpineSeg, { kind: 'C' }> = {
    kind: 'C',
    p0: { x: xApex, y: yMid },
    c1: { x: xApex, y: yMid + kMid },
    c2: { x: xSpine, y: yBotElbow - kMid },
    p3: { x: xSpine, y: yBotElbow },
  }

  const fullSegs: SpineSeg[] = [
    { kind: 'L', p0: { x: xCell, y: yTopStart }, p1: { x: xCell, y: yTopStem } },
    {
      kind: 'C',
      p0: { x: xCell, y: yTopStem },
      c1: { x: xCell, y: yTopStem + turn * 0.55 },
      c2: { x: xSpine, y: yTopElbow - turn * 0.45 },
      p3: { x: xSpine, y: yTopElbow },
    },
    upperBelly,
    lowerBelly,
    {
      kind: 'C',
      p0: { x: xSpine, y: yBotElbow },
      c1: { x: xSpine, y: yBotElbow + turn * 0.45 },
      c2: { x: xCell, y: yBotStem - turn * 0.55 },
      p3: { x: xCell, y: yBotStem },
    },
    { kind: 'L', p0: { x: xCell, y: yBotStem }, p1: { x: xCell, y: yBotEnd } },
  ]

  const haloPath = segsToPath(fullSegs)

  // Exact x-coordinate along the gentle middle belly [yTopElbow, yBotElbow] (kMid = span/6 makes y strictly linear in t)
  const spineXAt = (y: number) => {
    const half = Math.max(1, (yBotElbow - yTopElbow) / 2)
    const u = y <= yMid
      ? Math.max(0, Math.min(1, (y - yTopElbow) / half))
      : Math.max(0, Math.min(1, (yBotElbow - y) / half))
    return xSpine + belly * (3 * u * u - 2 * u * u * u)
  }

  const bellyPad = yBotElbow - yTopElbow >= 10 ? 4 : 0
  const joinYForNode = (n: VerticalArcNode) => {
    const yEdge = n.y + n.h
    return Math.max(yTopElbow + bellyPad, Math.min(yBotElbow - bellyPad, yEdge + 16))
  }

  const splitFullAtY = (ySplit: number): [SpineSeg[], SpineSeg[]] => {
    if (ySplit <= yMid) {
      const t = Math.max(0, Math.min(1, (ySplit - yTopElbow) / Math.max(1e-6, yMid - yTopElbow)))
      const [left, right] = splitCubic(upperBelly, t)
      return [
        [fullSegs[0], fullSegs[1], left],
        [right, lowerBelly, fullSegs[4], fullSegs[5]],
      ]
    }
    const t = Math.max(0, Math.min(1, (ySplit - yMid) / Math.max(1e-6, yBotElbow - yMid)))
    const [left, right] = splitCubic(lowerBelly, t)
    return [
      [fullSegs[0], fullSegs[1], upperBelly, left],
      [right, fullSegs[4], fullSegs[5]],
    ]
  }

  // Direct the spine path(s) so animated dashes (trailMarch) ALWAYS march from source(s) toward target(s).
  let arcPaths: string[]
  if (allReduce) {
    arcPaths = [haloPath]
  } else {
    const pureSources = nodes.map((n, idx) => (n.isSource && !n.isTarget ? idx : -1)).filter(idx => idx >= 0)
    const pureTargets = nodes.map((n, idx) => (n.isTarget && !n.isSource ? idx : -1)).filter(idx => idx >= 0)

    if (pureSources.length === 1 && pureTargets.length === nodes.length - 1) {
      // Single-source fan-out (e.g. DCP AllGather, SP AllGather, Pool Store Load)
      const srcIdx = pureSources[0]
      if (srcIdx === 0) {
        arcPaths = [haloPath]
      } else if (srcIdx === nodes.length - 1) {
        arcPaths = [segsToPath(reverseSpine(fullSegs))]
      } else {
        const [upper, lower] = splitFullAtY(joinYForNode(nodes[srcIdx]))
        arcPaths = [segsToPath(reverseSpine(upper)), segsToPath(lower)]
      }
    } else if (pureTargets.length === 1 && pureSources.length === nodes.length - 1) {
      // Single-target fan-in (e.g. 4-card ReduceScatter, multi-writer Pool Store Put)
      const dstIdx = pureTargets[0]
      if (dstIdx === nodes.length - 1) {
        arcPaths = [haloPath]
      } else if (dstIdx === 0) {
        arcPaths = [segsToPath(reverseSpine(fullSegs))]
      } else {
        const [upper, lower] = splitFullAtY(joinYForNode(nodes[dstIdx]))
        arcPaths = [segsToPath(upper), segsToPath(reverseSpine(lower))]
      }
    } else {
      arcPaths = [haloPath]
    }
  }

  const heads: ArrowTip[] = []
  const dots: { x: number; y: number }[] = []

  // Top end (nodes[0]): strictly vertical (-90° into top box) or clean origin dot at top box edge
  if (topIsDest) {
    heads.push(arrowHead(xCell, yTopEdge, 0, -1, 6.8, 3.6))
  } else {
    dots.push({ x: xCell, y: yTopEdge })
  }

  // Bottom end (nodes[K-1]): strictly vertical (+90° into bottom box) or clean origin dot at bottom box edge
  if (botIsDest) {
    heads.push(arrowHead(xCell, yBotEdge, 0, 1, 6.8, 3.6))
  } else {
    dots.push({ x: xCell, y: yBotEdge })
  }

  // Inner K - 2 branches: straight vertical stem at exact box center mx + smooth elbow joining the vertical spine
  const branches: VerticalArcBranch[] = []
  for (let i = 1; i < nodes.length - 1; i++) {
    const n = nodes[i]
    const mx = n.x + n.w / 2
    const yEdge = n.y + n.h
    const yJoin = joinYForNode(n)
    const xArc = spineXAt(yJoin)
    const isDest = allReduce || n.isTarget
    if (isDest) {
      const yStem = yEdge + 9.5
      branches.push({
        d: `M ${xArc.toFixed(1)} ${yJoin.toFixed(1)} Q ${mx.toFixed(1)} ${yJoin.toFixed(1)} ${mx.toFixed(1)} ${yStem.toFixed(1)} L ${mx.toFixed(1)} ${(yEdge + 3).toFixed(1)}`,
        jx: xArc,
        jy: yJoin,
        isDest: true,
      })
      heads.push(arrowHead(mx, yEdge, 0, -1, 6.8, 3.6))
    } else {
      const yStem = yEdge + 8
      branches.push({
        d: `M ${mx.toFixed(1)} ${(yEdge + 0.5).toFixed(1)} L ${mx.toFixed(1)} ${yStem.toFixed(1)} Q ${mx.toFixed(1)} ${yJoin.toFixed(1)} ${xArc.toFixed(1)} ${yJoin.toFixed(1)}`,
        jx: xArc,
        jy: yJoin,
        isDest: false,
      })
      dots.push({ x: mx, y: yEdge })
    }
  }

  return { haloPath, arcPaths, branches, heads, dots }
}

export function flightGeometry<T extends FlightSpec>(item: MeasuredFlight<T>): SingleFlightGeom {
  const { x, y, w, h, dx, dy, bowX, hasReverse } = item
  const scx = x + w / 2
  const scy = y + h / 2
  const tcx = scx + dx
  const tcy = scy + dy
  const dir = dy >= 0 ? 1 : -1

  // Smooth center-to-center cubic Bezier path for the gliding block.
  const flightPath = verticalBowPath(scx, scy, tcx, tcy, bowX)

  // Dashed trail path:
  // - Bidirectional pairs (hasReverse): symmetric ±5px lanes so opposite flows sit cleanly side-by-side.
  // - Unidirectional lines: dead-center (xShift = 0) on the box.
  // - Straight vertical stems at both ends guarantee strictly perpendicular (±90°) arrowheads touching exact box edges.
  const xShift = hasReverse ? Math.sign(bowX) * Math.min(5, w * 0.18) : 0
  const trailBow = hasReverse ? Math.sign(bowX) * 4.5 : bowX
  const sx = scx + xShift
  const ex = tcx + xShift
  const ySrcEdge = scy + dir * (h / 2)
  const yDstEdge = tcy - dir * (h / 2)

  const hasStartHead = Boolean(item.flight.allReduce && !hasReverse)
  const sy = hasStartHead ? ySrcEdge + dir * 3 : ySrcEdge + dir * 0.5
  const ey = yDstEdge - dir * 3
  const trailPath = verticalBowPath(sx, sy, ex, ey, trailBow, 10)

  const headLen = 7.0
  const headHalf = 3.7
  const head = arrowHead(ex, yDstEdge, 0, dir, headLen, headHalf)
  const startHead = hasStartHead ? arrowHead(sx, ySrcEdge, 0, -dir, headLen, headHalf) : null

  return { flightPath, trailPath, head, startHead, sx, sy: ySrcEdge }
}

export function buildFlightScene<T extends FlightSpec>(
  pairs: FlightRectPair<T>[],
  canvasWidth: number,
  canvasHeight: number,
  opLabel?: string,
): FlightScene<T> | null {
  if (!pairs.length || canvasWidth <= 0 || canvasHeight <= 0) return null

  const reverseSet = new Set(
    pairs.map(({ flight: f }) =>
      `${f.fromSide}-${f.fromRank}-${f.fromTrack}|${f.toSide}-${f.toRank}-${f.toTrack}|${f.pos}`,
    ),
  )

  const items: MeasuredFlight<T>[] = []
  for (const { flight: f, src, dst } of pairs) {
    if (src.w <= 0 || dst.w <= 0) continue
    const dx = dst.x - src.x
    const dy = dst.y - src.y
    if (Math.abs(dx) < 1 && Math.abs(dy) < 1) continue

    const hasReverse = reverseSet.has(
      `${f.toSide}-${f.toRank}-${f.toTrack}|${f.fromSide}-${f.fromRank}-${f.fromTrack}|${f.pos}`,
    )
    const bowX = hasReverse ? (dy >= 0 ? 6 : -6) : 0
    items.push({
      flight: f,
      x: src.x,
      y: src.y,
      w: src.w,
      h: src.h,
      dx,
      dy,
      bowX,
      hasReverse,
    })
  }

  if (!items.length) return null

  // Group flights sharing a vertical column into connected components:
  // - Same-side, same-track collectives: keyed by `same:${side}:${track}:${pos}`
  // - Cross-tier KV Pool Store I/O (HBM KVCache <-> Pool Store): keyed by `pool:${poolTrack}:${pos}`
  // Components with K >= 3 nodes render ONE big directed vertical arc with K branches instead of overlapping lines.
  const trackLayer = (t: string) => {
    const m = /-(\d+)$/.exec(t)
    return m ? Number(m[1]) : 0
  }
  const activeLayersInStep = new Set(items.map(it => trackLayer(it.flight.fromTrack)))
  const multiLayerBulk = activeLayersInStep.size > 1
  const sortedLayers = [...activeLayersInStep].sort((a, b) => a - b)

  const colGroups = new Map<string, MeasuredFlight<T>[]>()
  for (const it of items) {
    const f = it.flight
    let key: string | null = null
    if (f.fromSide === f.toSide && f.fromTrack === f.toTrack) {
      key = `same:${f.fromSide}:${f.fromTrack}:${f.pos}`
    } else if (f.fromSide === 'POOL' || f.toSide === 'POOL') {
      const poolTrack = f.fromSide === 'POOL' ? f.fromTrack : f.toTrack
      key = `pool:${poolTrack}:${f.pos}`
    } else if (f.fromSide === 'HOST' || f.toSide === 'HOST') {
      const hostTrack = f.fromSide === 'HOST' ? f.fromTrack : f.toTrack
      key = `host:${hostTrack}:${f.pos}`
    } else if (f.fromSide === 'P' && f.toSide === 'D') {
      key = `pd:${f.fromTrack}:${f.fromRank}:${f.pos}`
    }
    if (!key) continue
    const list = colGroups.get(key)
    if (list) list.push(it)
    else colGroups.set(key, [it])
  }

  const individualTrailIds = new Set(items.map(it => it.flight.id))
  const verticalArcs: VerticalArcGroup[] = []

  for (const [colKey, colItems] of colGroups) {
    const adj = new Map<string, Set<string>>()
    const nodeMap = new Map<string, VerticalArcNode>()
    const ensureNode = (side: string, rank: number, x: number, y: number, w: number, h: number) => {
      const nodeKey = `${side}-${rank}`
      let n = nodeMap.get(nodeKey)
      if (!n) {
        n = { nodeKey, side, rank, x, y, w, h, isSource: false, isTarget: false }
        nodeMap.set(nodeKey, n)
      }
      return n
    }

    for (const it of colItems) {
      const src = ensureNode(it.flight.fromSide, it.flight.fromRank, it.x, it.y, it.w, it.h)
      src.isSource = true
      const dst = ensureNode(it.flight.toSide, it.flight.toRank, it.x + it.dx, it.y + it.dy, it.w, it.h)
      dst.isTarget = true
      if (!adj.has(src.nodeKey)) adj.set(src.nodeKey, new Set())
      if (!adj.has(dst.nodeKey)) adj.set(dst.nodeKey, new Set())
      adj.get(src.nodeKey)!.add(dst.nodeKey)
      adj.get(dst.nodeKey)!.add(src.nodeKey)
    }

    const visited = new Set<string>()
    for (const startKey of nodeMap.keys()) {
      if (visited.has(startKey)) continue
      const compKeys: string[] = []
      const stack = [startKey]
      visited.add(startKey)
      while (stack.length) {
        const cur = stack.pop()!
        compKeys.push(cur)
        for (const nxt of adj.get(cur) ?? []) {
          if (!visited.has(nxt)) {
            visited.add(nxt)
            stack.push(nxt)
          }
        }
      }
      const compSet = new Set(compKeys)
      const compItems = colItems.filter(
        it =>
          compSet.has(`${it.flight.fromSide}-${it.flight.fromRank}`) &&
          compSet.has(`${it.flight.toSide}-${it.flight.toRank}`),
      )

      if (compKeys.length >= 3) {
        const layerOrdinal = sortedLayers.indexOf(trackLayer(compItems[0].flight.fromTrack))
        const extraBow = multiLayerBulk && layerOrdinal > 0 ? layerOrdinal * 3.5 : 0
        for (const it of compItems) {
          individualTrailIds.delete(it.flight.id)
          // Align flying blocks right along the vertical spine
          it.bowX = verticalSpineBow(it.w) + extraBow
        }
        const nodes = compKeys
          .map(k => nodeMap.get(k)!)
          .sort((a, b) => a.y - b.y)
        verticalArcs.push({
          id: `varc-${colKey}-${nodes.map(n => n.nodeKey).join('_')}`,
          fromColor: compItems[0].flight.fromColor,
          color: compItems[0].flight.toColor,
          allReduce: compItems.some(it => Boolean(it.flight.allReduce)),
          extraBow,
          nodes,
        })
      } else {
        for (const it of compItems) {
          if (it.flight.kind === 'reduce' && it.bowX === 0) {
            it.bowX = 5
          }
        }
      }
    }
  }

  // In bulk multi-layer mode (use_layerwise=False with 2-3 layers), slightly bow parallel individual layer flights
  // so L0 / L1 / L2 streams remain visually separable while keeping endpoints strictly perpendicular and centered.
  if (multiLayerBulk) {
    const center = (sortedLayers.length - 1) / 2
    for (const it of items) {
      if (!individualTrailIds.has(it.flight.id) || it.hasReverse || it.bowX !== 0) continue
      const ord = sortedLayers.indexOf(trackLayer(it.flight.fromTrack))
      if (ord >= 0) it.bowX = (ord - center) * 6
    }
  }

  // Place ONE operator label per step centered cleanly on the primary vertical arc/trajectory.
  const badges: OpBadge[] = []
  const clampCenterX = (x: number, text: string) => {
    const estWidth = [...text].reduce((sum, ch) => sum + (ch.charCodeAt(0) > 127 ? 12 : 7.2), 20)
    const half = estWidth / 2
    return Math.min(Math.max(x, half + 6), Math.max(half + 6, canvasWidth - half - 6))
  }

  if (opLabel) {
    if (verticalArcs.length) {
      const primary = verticalArcs
        .slice()
        .sort((a, b) => (a.nodes[0].y - b.nodes[0].y) || (a.nodes[0].x - b.nodes[0].x))[0]
      const first = primary.nodes[0]
      const last = primary.nodes[primary.nodes.length - 1]
      const bow = verticalSpineBow(first.w)
      const midX = first.x + first.w / 2 + bow + 3
      const midY = (first.y + first.h + last.y) / 2
      badges.push({
        id: 'op-vertical',
        text: opLabel,
        x: clampCenterX(midX, opLabel),
        y: Math.max(16, midY),
        color: primary.color,
      })
    } else {
      const primary = items
        .slice()
        .sort((a, b) => (Math.min(a.y, a.y + a.dy) - Math.min(b.y, b.y + b.dy)) || (a.x - b.x))[0]
      const midX = primary.x + primary.w / 2 + primary.dx / 2 + primary.bowX
      let midY = primary.y + primary.h / 2 + primary.dy / 2
      // If a same-side trajectory skips an intermediate rank (e.g. P0 <-> P2 over P1),
      // place the badge in the quiet inter-card space so it never covers active cells or arrowheads.
      const topY = Math.min(primary.y, primary.y + primary.dy) + primary.h / 2
      const spanY = Math.abs(primary.dy)
      if (spanY > 240 && primary.flight.fromSide === primary.flight.toSide) {
        midY = topY + Math.min(92, spanY * 0.25)
      }
      badges.push({
        id: 'op-vertical',
        text: opLabel,
        x: clampCenterX(midX, opLabel),
        y: Math.max(16, midY),
        color: primary.flight.toColor,
      })
    }
  }

  const sig = `${Math.round(canvasWidth)}x${Math.round(canvasHeight)}:${opLabel ?? ''}:${items
    .map(it => `${it.flight.id}@${it.x.toFixed(1)},${it.y.toFixed(1)},${it.dx.toFixed(1)},${it.dy.toFixed(1)},${it.w.toFixed(1)}`)
    .join(';')}`

  return { sig, width: canvasWidth, height: canvasHeight, items, individualTrailIds, verticalArcs, badges }
}

export interface InPlaceRowInput {
  id: string
  /** Bounding boxes of active `.in-place` cells on this rank row (relative to container). */
  cells: Rect[]
  /** Bounding box of the `.blocks` track area on this rank row (relative to container). */
  blocksBounds: Rect
  /** True when the active cell sits in `.next-cell` (Decode column) rather than `.blocks`. */
  inNextCell?: boolean
}

export interface InPlaceCallout {
  id: string
  formula: string
  tag?: string
  color: string
  placement: 'right' | 'left' | 'above'
  x: number
  y: number
  /** Show an inline directional cue inside the pill when pointing across `.count` to `.next-cell`. */
  inlineArrow?: 'right' | 'left'
  connector?: { x1: number; y1: number; x2: number; y2: number }
}

function estimatePillWidth(formula: string, tag?: string): number {
  const measure = (s: string, scale: number) =>
    [...s].reduce((sum, ch) => sum + (ch.charCodeAt(0) > 127 ? 11.5 * scale : 7.0 * scale), 0)
  return measure(formula, 1) + (tag ? measure(tag, 0.92) + 12 : 0) + 22
}

/**
 * Pure placement engine for in-place operator annotations (`X' = op(X)`) beside active SP blocks.
 * Picks the clearest adjacent empty horizontal gap on each rank's row without overlapping active blocks or `.count`.
 */
export function placeInPlaceCallouts(
  rows: InPlaceRowInput[],
  formula: string,
  color: string,
  canvasWidth: number,
  tag?: string,
): InPlaceCallout[] {
  const gap = 11
  const out: InPlaceCallout[] = []

  for (let rowIdx = 0; rowIdx < rows.length; rowIdx++) {
    const row = rows[rowIdx]
    if (!row.cells.length) continue
    // Only the first active row displays the compact `tag` badge; subsequent rows show the formula alone.
    const rowTag = out.length === 0 ? tag : undefined
    const estW = estimatePillWidth(formula, rowTag)
    const sorted = row.cells.slice().sort((a, b) => a.x - b.x)

    if (row.inNextCell) {
      // Active cell is in `.next-cell` (Decode column): place the callout right-aligned inside
      // the empty `.blocks` track on the same row so it never collides with `.count` or adjacent rows.
      const cell = sorted[0]
      const cy = cell.y + cell.h / 2
      const avail = row.blocksBounds.w
      if (avail >= estW + 8) {
        out.push({
          id: row.id,
          formula,
          tag: rowTag,
          color,
          placement: 'left',
          x: row.blocksBounds.x + row.blocksBounds.w - 6,
          y: cy,
          inlineArrow: 'right',
        })
      } else {
        out.push({
          id: row.id,
          formula,
          tag: rowTag,
          color,
          placement: 'above',
          x: Math.min(Math.max(cell.x + cell.w / 2, estW / 2 + 6), Math.max(estW / 2 + 6, canvasWidth - estW / 2 - 6)),
          y: Math.max(22, cell.y - 4),
        })
      }
      continue
    }

    // Group active cells into contiguous horizontal runs
    const runs: Rect[] = []
    for (const c of sorted) {
      const prev = runs[runs.length - 1]
      if (prev && c.x - (prev.x + prev.w) <= 8) {
        const right = Math.max(prev.x + prev.w, c.x + c.w)
        const top = Math.min(prev.y, c.y)
        const bot = Math.max(prev.y + prev.h, c.y + c.h)
        prev.w = right - prev.x
        prev.y = top
        prev.h = bot - top
      } else {
        runs.push({ ...c })
      }
    }

    const bLeft = row.blocksBounds.x
    const bRight = row.blocksBounds.x + row.blocksBounds.w

    let best: { run: Rect; side: 'right' | 'left'; space: number } | null = null
    for (let i = 0; i < runs.length; i++) {
      const run = runs[i]
      const leftBound = i > 0 ? runs[i - 1].x + runs[i - 1].w : bLeft
      const rightBound = i + 1 < runs.length ? runs[i + 1].x : bRight
      const spaceRight = rightBound - (run.x + run.w)
      const spaceLeft = run.x - leftBound

      // Prefer right side on tie (natural left-to-right reading after blocks)
      const candidate: { run: Rect; side: 'right' | 'left'; space: number } =
        spaceRight >= spaceLeft
          ? { run, side: 'right', space: spaceRight }
          : { run, side: 'left', space: spaceLeft }

      if (!best || candidate.space > best.space) {
        best = candidate
      }
    }

    if (best && best.space >= estW + gap) {
      const { run, side } = best
      const cy = run.y + run.h / 2
      if (side === 'right') {
        const edgeX = run.x + run.w
        const x = edgeX + gap
        out.push({
          id: row.id,
          formula,
          tag: rowTag,
          color,
          placement: 'right',
          x,
          y: cy,
          connector: { x1: x - 1, y1: cy, x2: edgeX + 2, y2: cy },
        })
      } else {
        const edgeX = run.x
        const x = edgeX - gap
        out.push({
          id: row.id,
          formula,
          tag: rowTag,
          color,
          placement: 'left',
          x,
          y: cy,
          connector: { x1: x + 1, y1: cy, x2: edgeX - 2, y2: cy },
        })
      }
    } else {
      // Fallback: center cleanly above the widest active run
      const mainRun = runs.slice().sort((a, b) => b.w - a.w)[0]
      const cx = Math.min(
        Math.max(mainRun.x + mainRun.w / 2, estW / 2 + 6),
        Math.max(estW / 2 + 6, canvasWidth - estW / 2 - 6),
      )
      out.push({
        id: row.id,
        formula,
        tag: rowTag,
        color,
        placement: 'above',
        x: cx,
        y: Math.max(22, mainRun.y - 4),
      })
    }
  }

  return out
}
