import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import {
  buildFlightScene,
  flightGeometry,
  placeInPlaceCallouts,
  verticalArcGeometry,
  verticalSpineBow,
  type FlightRectPair,
  type FlightSpec,
  type VerticalArcGroup,
  type VerticalArcNode,
} from './flightGeometry.ts'

function parseStartEndY(pathD: string): { startX: number; startY: number; endX: number; endY: number } {
  const nums = pathD.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? []
  assert.ok(nums.length >= 4, `Expected path with at least 4 coordinates, got: ${pathD}`)
  return {
    startX: nums[0],
    startY: nums[1],
    endX: nums[nums.length - 2],
    endY: nums[nums.length - 1],
  }
}

function makeColumnNodes(ys: number[], roles: ('src' | 'dst' | 'both')[]): VerticalArcNode[] {
  return ys.map((y, idx) => ({
    nodeKey: `P-${idx}`,
    side: 'P',
    rank: idx,
    x: 400,
    y,
    w: 28,
    h: 18,
    isSource: roles[idx] === 'src' || roles[idx] === 'both',
    isTarget: roles[idx] === 'dst' || roles[idx] === 'both',
  }))
}

describe('flightGeometry: directed vertical spine & arrowheads', () => {
  const ys = [100, 280, 460, 640]

  it('directs single-source fan-out from top strictly downward', () => {
    const group: VerticalArcGroup = {
      id: 'fanout-top',
      fromColor: 'var(--cache)',
      color: 'var(--cache)',
      allReduce: false,
      nodes: makeColumnNodes(ys, ['src', 'dst', 'dst', 'dst']),
    }
    const g = verticalArcGeometry(group)
    assert.equal(g.arcPaths.length, 1)
    const { startY, endY } = parseStartEndY(g.arcPaths[0])
    assert.ok(endY > startY, `Expected downward spine, got startY=${startY}, endY=${endY}`)
    assert.equal(g.heads.length, 3)
    assert.equal(g.dots.length, 1)
    for (const h of g.heads) {
      assert.equal(h.ux, 0)
      assert.ok(h.uy === 1 || h.uy === -1)
    }
  })

  it('directs single-source fan-out from bottom strictly upward (Step 9 P3 -> P0,P1,P2)', () => {
    const group: VerticalArcGroup = {
      id: 'fanout-bot',
      fromColor: 'var(--cache)',
      color: 'var(--cache)',
      allReduce: false,
      nodes: makeColumnNodes(ys, ['dst', 'dst', 'dst', 'src']),
    }
    const g = verticalArcGeometry(group)
    assert.equal(g.arcPaths.length, 1)
    const { startY, endY } = parseStartEndY(g.arcPaths[0])
    assert.ok(endY < startY, `Expected upward spine from P3 -> P0, got startY=${startY}, endY=${endY}`)
    assert.equal(g.heads.length, 3)
    assert.equal(g.dots.length, 1)
    assert.equal(g.dots[0].y, ys[3]) // top edge of bottom source box
  })

  it('splits single-source fan-out from middle rank into upward and downward spines (Step 9 P1 -> P0,P2,P3)', () => {
    const group: VerticalArcGroup = {
      id: 'fanout-mid',
      fromColor: 'var(--cache)',
      color: 'var(--cache)',
      allReduce: false,
      nodes: makeColumnNodes(ys, ['dst', 'src', 'dst', 'dst']),
    }
    const g = verticalArcGeometry(group)
    assert.equal(g.arcPaths.length, 2)
    const up = parseStartEndY(g.arcPaths[0])
    const down = parseStartEndY(g.arcPaths[1])
    // Both paths start at P1's exact spine junction and march outward in opposite vertical directions
    assert.ok(Math.abs(up.startX - down.startX) < 0.2)
    assert.ok(Math.abs(up.startY - down.startY) < 0.2)
    assert.ok(up.endY < up.startY, `Upper half must march UP: ${up.startY} -> ${up.endY}`)
    assert.ok(down.endY > down.startY, `Lower half must march DOWN: ${down.startY} -> ${down.endY}`)
    // Verify P1's own branch flows OUT of P1 (isDest === false)
    assert.equal(g.branches[0].isDest, false)
    assert.equal(g.branches[1].isDest, true)
    assert.equal(g.heads.length, 3)
    assert.equal(g.dots.length, 1)
  })

  it('converges single-target fan-in toward middle target from both ends (4-card ReduceScatter)', () => {
    const group: VerticalArcGroup = {
      id: 'fanin-mid',
      fromColor: 'var(--y)',
      color: 'var(--y)',
      allReduce: false,
      nodes: makeColumnNodes(ys, ['src', 'src', 'dst', 'src']),
    }
    const g = verticalArcGeometry(group)
    assert.equal(g.arcPaths.length, 2)
    const upper = parseStartEndY(g.arcPaths[0])
    const lower = parseStartEndY(g.arcPaths[1])
    assert.ok(upper.endY > upper.startY, `Upper fan-in must march DOWN to target: ${upper.startY} -> ${upper.endY}`)
    assert.ok(lower.endY < lower.startY, `Lower fan-in must march UP to target: ${lower.startY} -> ${lower.endY}`)
    assert.ok(Math.abs(upper.endY - lower.endY) < 0.2)
    assert.equal(g.heads.length, 1)
    assert.equal(g.dots.length, 3)
  })

  it('places strictly perpendicular flush arrowheads on all nodes for AllReduce', () => {
    const group: VerticalArcGroup = {
      id: 'ar-4',
      fromColor: 'var(--y)',
      color: 'var(--y)',
      allReduce: true,
      nodes: makeColumnNodes(ys, ['both', 'both', 'both', 'both']),
    }
    const g = verticalArcGeometry(group)
    assert.equal(g.heads.length, 4)
    assert.equal(g.dots.length, 0)
    const expectedEdges = [
      { y: ys[0] + 18, uy: -1 },
      { y: ys[3], uy: 1 },
      { y: ys[1] + 18, uy: -1 },
      { y: ys[2] + 18, uy: -1 },
    ]
    for (let i = 0; i < expectedEdges.length; i++) {
      assert.equal(g.heads[i].ux, 0)
      assert.equal(g.heads[i].uy, expectedEdges[i].uy)
      assert.equal(g.heads[i].tipY, expectedEdges[i].y)
      assert.equal(g.heads[i].tipX, 414) // dead center of x=400, w=28
    }
  })

  it('aligns flying block bowX with vertical spine and groups Pool Store fan-out without nodeKey collision', () => {
    const mkFlight = (toRank: number): FlightSpec => ({
      id: `pool-load-0-${toRank}`,
      kind: 'copy',
      fromSide: 'POOL',
      fromRank: 0,
      fromTrack: 'pool',
      toSide: 'D',
      toRank,
      toTrack: 'cache',
      pos: 0,
      fromColor: 'var(--pool)',
      toColor: 'var(--cache)',
    })
    const pairs: FlightRectPair[] = [
      { flight: mkFlight(0), src: { x: 400, y: 300, w: 30, h: 18 }, dst: { x: 400, y: 460, w: 30, h: 18 } },
      { flight: mkFlight(1), src: { x: 400, y: 300, w: 30, h: 18 }, dst: { x: 400, y: 640, w: 30, h: 18 } },
    ]
    const scene = buildFlightScene(pairs, 1200, 900, 'Pool Store Load')
    assert.ok(scene)
    // POOL-0, D-0, D-1 form a 3-node vertical arc without POOL-0 colliding with D-0
    assert.equal(scene.verticalArcs.length, 1)
    assert.equal(scene.verticalArcs[0].nodes.length, 3)
    assert.equal(scene.individualTrailIds.size, 0)
    assert.equal(scene.badges.length, 1)
    assert.equal(scene.badges[0].text, 'Pool Store Load')
    for (const item of scene.items) {
      assert.equal(item.bowX, verticalSpineBow(30))
    }
  })

  it('keeps unidirectional individual trails dead-center and bidirectional pairs symmetric', () => {
    const uni = flightGeometry({
      flight: {
        id: 'uni',
        kind: 'copy',
        fromSide: 'P',
        fromRank: 0,
        fromTrack: 'cache',
        toSide: 'POOL',
        toRank: 0,
        toTrack: 'pool',
        pos: 0,
        fromColor: 'var(--cache)',
        toColor: 'var(--pool)',
      },
      x: 400,
      y: 100,
      w: 30,
      h: 18,
      dx: 0,
      dy: 200,
      bowX: 0,
      hasReverse: false,
    })
    assert.equal(uni.head.ux, 0)
    assert.equal(uni.head.uy, 1)
    assert.equal(uni.head.tipX, 415) // exact box center
    assert.equal(uni.head.tipY, 300) // exact top edge of destination

    const biDown = flightGeometry({
      flight: {
        id: 'bi-down',
        kind: 'reduce',
        allReduce: true,
        fromSide: 'P',
        fromRank: 0,
        fromTrack: 'y',
        toSide: 'P',
        toRank: 1,
        toTrack: 'y',
        pos: 0,
        fromColor: 'var(--y)',
        toColor: 'var(--y)',
      },
      x: 400,
      y: 100,
      w: 30,
      h: 18,
      dx: 0,
      dy: 180,
      bowX: 6,
      hasReverse: true,
    })
    const biUp = flightGeometry({
      flight: {
        id: 'bi-up',
        kind: 'reduce',
        allReduce: true,
        fromSide: 'P',
        fromRank: 1,
        fromTrack: 'y',
        toSide: 'P',
        toRank: 0,
        toTrack: 'y',
        pos: 0,
        fromColor: 'var(--y)',
        toColor: 'var(--y)',
      },
      x: 400,
      y: 280,
      w: 30,
      h: 18,
      dx: 0,
      dy: -180,
      bowX: -6,
      hasReverse: true,
    })
    // Symmetric offsets around center 415
    assert.equal(biDown.head.tipX - 415, 5)
    assert.equal(biUp.head.tipX - 415, -5)
    assert.equal(biDown.head.ux, 0)
    assert.equal(biUp.head.ux, 0)
  })

  it('separates parallel multi-layer bulk Pool Store arcs cleanly by layer track', () => {
    const mk = (layer: number, toRank: number): FlightSpec => ({
      id: `pool-load-l${layer}-0-${toRank}`,
      kind: 'copy',
      fromSide: 'POOL',
      fromRank: 0,
      fromTrack: layer === 0 ? 'pool' : `pool-${layer}`,
      toSide: 'D',
      toRank,
      toTrack: layer === 0 ? 'cache' : `cache-${layer}`,
      pos: 0,
      fromColor: 'var(--pool)',
      toColor: 'var(--cache)',
    })
    const pairs: FlightRectPair[] = [
      { flight: mk(0, 0), src: { x: 400, y: 300, w: 30, h: 18 }, dst: { x: 400, y: 500, w: 30, h: 18 } },
      { flight: mk(0, 1), src: { x: 400, y: 300, w: 30, h: 18 }, dst: { x: 400, y: 720, w: 30, h: 18 } },
      { flight: mk(1, 0), src: { x: 400, y: 322, w: 30, h: 18 }, dst: { x: 400, y: 522, w: 30, h: 18 } },
      { flight: mk(1, 1), src: { x: 400, y: 322, w: 30, h: 18 }, dst: { x: 400, y: 742, w: 30, h: 18 } },
    ]
    const scene = buildFlightScene(pairs, 1200, 1000, '批量 Pool Load (L0–L1)')
    assert.ok(scene)
    assert.equal(scene.verticalArcs.length, 2)
    assert.equal(scene.verticalArcs[0].extraBow, 0)
    assert.ok((scene.verticalArcs[1].extraBow ?? 0) > 0)
  })

  it('places in-place SP callouts cleanly beside left/right shards, Decode next-cell, and full-row fallback', () => {
    const blocksBounds = { x: 400, y: 100, w: 640, h: 18 }
    const callouts = placeInPlaceCallouts(
      [
        // P0: tokens 0..3 on left -> plenty of space on right
        {
          id: 'p0',
          cells: [0, 1, 2, 3].map(i => ({ x: 400 + i * 40, y: 100, w: 38, h: 16 })),
          blocksBounds,
        },
        // P1: tokens 12..15 on right -> plenty of space on left
        {
          id: 'p1',
          cells: [12, 13, 14, 15].map(i => ({ x: 400 + i * 40, y: 260, w: 38, h: 16 })),
          blocksBounds: { ...blocksBounds, y: 260 },
        },
        // D0 Decode: single cell in .next-cell -> right-aligned inside empty .blocks with inline arrow
        {
          id: 'd0',
          cells: [{ x: 1120, y: 420, w: 40, h: 16 }],
          blocksBounds: { ...blocksBounds, y: 420 },
          inNextCell: true,
        },
        // Full row occupied -> fallback above cluster
        {
          id: 'full',
          cells: [0, 1, 2, 3].map(i => ({ x: 400 + i * 160, y: 580, w: 158, h: 16 })),
          blocksBounds: { ...blocksBounds, y: 580 },
        },
      ],
      "Y' = RMSNorm(Y + Res)",
      '#0e7c7b',
      1280,
      'SP',
    )
    assert.equal(callouts.length, 4)
    assert.equal(callouts[0].placement, 'right')
    assert.ok(callouts[0].connector && callouts[0].x > 558)
    assert.equal(callouts[1].placement, 'left')
    assert.ok(callouts[1].connector && callouts[1].x < 880)
    assert.equal(callouts[2].placement, 'left')
    assert.equal(callouts[2].inlineArrow, 'right')
    assert.equal(callouts[2].connector, undefined)
    assert.equal(callouts[3].placement, 'above')
  })
})
