import {
  cachePosition,
  countInRange,
  dcpMembers,
  prefillWindowOwners,
  rankId,
  rankLayout,
  stepAt,
  type Rank,
  type Stage,
} from '../../core/layout.ts'
import type { TokenInput } from '../../core/tokens.ts'
import { sequence, within } from '../../format.ts'
import { embeddingOwner } from './embedding.ts'
import { sequenceLayout } from './sequence.ts'
import { transferLimit, transferParts, type TransferMode } from './transfer.ts'
import { poolReadersAt, poolWritersAt } from './kvPool.ts'
import { hisparsePushSourceAt } from '../hisparse/hisparse.ts'
import {
  cacheTrackName,
  hostTrackName,
  poolTrackName,
  type BlockFlight,
  type ForwardStep,
  type TrackKind,
} from './forwardTypes.ts'

/** Check whether position `pos` is a remote DCP shard position gathered into rank `r` during Prefill DCP AllGather. */
export function isDcpTempPrefixPos(s: Stage, r: Rank, pos: number): boolean {
  if (s.side === 'D' || pos >= s.plan.prefill || s.dcp <= 1 || s.pcp <= 1 || s.model !== 'mla') return false
  return countInRange(s, r, pos, pos + 1, true) === 0
}

/**
 * Compute the exact list of cloned-block flights for the current step's communication operator.
 * Only generates flights for currently visible prompt positions (+ prompt decode column).
 */
export function buildStepFlights(
  step: ForwardStep | undefined,
  stages: Stage[],
  input: TokenInput,
  visible: number[],
  transferMode: TransferMode,
): BlockFlight[] {
  if (!step?.commOp) return []
  const op = step.commOp
  const [prefillStage, decodeStage] = stages
  const s = stages.find(item => item.side === op.side)
  if (!s) return []
  const { prompt, prefix, startToken, prefill, last } = s.plan

  const targetPositions =
    op.kind === 'hisparse-host-fetch'
      ? (step.hostLayers?.[op.layer ?? 0]?.fetchingPositions ?? []).filter(
          i => i === prompt || visible.includes(i),
        )
      : op.kind === 'hisparse-push-host' ||
          op.kind === 'hisparse-push-indexer' ||
          op.kind === 'hisparse-pull-host' ||
          op.kind === 'hisparse-pull-indexer'
        ? visible.filter(i => i >= startToken && i < prefix)
        : op.domain === 'decode'
          ? [prompt]
          : op.domain === 'replay'
            ? (visible.includes(last) ? [last] : [])
            : op.kind === 'dcp-allgather-prefix'
              ? visible.filter(i => i < prefill)
              : visible.filter(i => {
                  if (op.kind === 'pd-kv-transfer') return i >= startToken && i < prefix
                  if (op.kind === 'pool-load') return i >= startToken && i < (decodeStage ? prefix : prefill)
                  return i >= startToken && i < prefill
                })

  if (!targetPositions.length) return []

  const flights: BlockFlight[] = []
  const n = s.tp * s.pcp
  const ranks = sequence(n, id => rankLayout(s, id))

  switch (op.kind) {
    case 'pcp-reducescatter-embed': {
      for (const pos of targetPositions) {
        const owner = embeddingOwner(s, input.ids[pos])
        const [pLo, pHi] = op.domain === 'prefill'
          ? prefillWindowOwners(startToken, s.tokens, s.pcp, s.dcp, pos)
          : [0, s.dcp > 1 ? s.pcp : 1]
        for (let p = pLo; p < pHi; p++) {
          const dstRank = rankId(p, owner.t, s.tp)
          for (let srcP = 0; srcP < s.pcp; srcP++) {
            if (srcP === p) continue
            const srcRank = rankId(srcP, owner.t, s.tp)
            const isNonZeroHit = srcRank === owner.rank
            flights.push({
              id: `pcp-rs-${pos}-${srcRank}-${dstRank}`,
              kind: 'reduce',
              trailOnly: !isNonZeroHit,
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: 'embed',
              toSide: s.side,
              toRank: dstRank,
              toTrack: 'embed',
              pos,
              fromColor: 'var(--embed)',
              toColor: 'var(--embed)',
            })
          }
        }
      }
      break
    }

    case 'tp-allreduce-embed': {
      for (const pos of targetPositions) {
        const owner = embeddingOwner(s, input.ids[pos])
        const [pLo, pHi] = op.domain === 'prefill'
          ? prefillWindowOwners(startToken, s.tokens, s.pcp, s.dcp, pos)
          : [0, s.dcp > 1 ? s.pcp : 1]
        for (let p = pLo; p < pHi; p++) {
          const srcRank = rankId(p, owner.t, s.tp)
          for (let t = 0; t < s.tp; t++) {
            if (t === owner.t) continue
            const dstRank = rankId(p, t, s.tp)
            flights.push({
              id: `tp-ar-embed-${pos}-${srcRank}-${dstRank}`,
              kind: 'reduce',
              allReduce: true,
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: 'embed',
              toSide: s.side,
              toRank: dstRank,
              toTrack: 'embed',
              pos,
              fromColor: 'var(--embed)',
              toColor: 'var(--embed)',
            })
          }
        }
      }
      break
    }

    case 'tp-allgather-sp':
    case 'tp-allgather-y': {
      const isDecode = op.domain !== 'prefill'
      const effStage = isDecode ? stepAt(s, targetPositions[0]) : s
      const pRows = isDecode ? (s.dcp > 1 ? s.pcp : 1) : s.pcp
      const track: TrackKind = op.kind === 'tp-allgather-y' ? 'y' : 'x'
      const color = op.kind === 'tp-allgather-y' ? 'var(--y)' : 'var(--x)'
      for (let p = 0; p < pRows; p++) {
        const layout = sequenceLayout(effStage, rankLayout(effStage, rankId(p, 0, s.tp)), isDecode)
        for (const pos of targetPositions) {
          const srcT = layout.shards.findIndex(sh => sh.valid.includes(pos))
          if (srcT < 0) continue
          const srcRank = rankId(p, srcT, s.tp)
          for (let t = 0; t < s.tp; t++) {
            if (t === srcT) continue
            const dstRank = rankId(p, t, s.tp)
            flights.push({
              id: `${op.kind}-${pos}-${srcRank}-${dstRank}`,
              kind: 'copy',
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: track,
              toSide: s.side,
              toRank: dstRank,
              toTrack: track,
              pos,
              fromColor: color,
              toColor: color,
            })
          }
        }
      }
      break
    }

    case 'pcp-allgather-kv': {
      const isDecode = op.domain !== 'prefill'
      for (const pos of targetPositions) {
        const pSpan: [number, number] = isDecode ? [0, 1] : prefillWindowOwners(startToken, s.tokens, s.pcp, s.dcp, pos)
        for (const dst of ranks) {
          if (within(dst.p, pSpan)) continue
          const srcRank = rankId(pSpan[0], dst.t, s.tp)
          flights.push({
            id: `pcp-kv-${pos}-${srcRank}-${dst.id}`,
            kind: 'copy',
            fromSide: s.side,
            fromRank: srcRank,
            fromTrack: 'kv',
            toSide: s.side,
            toRank: dst.id,
            toTrack: 'kv',
            pos,
            fromColor: 'var(--kv)',
            toColor: 'var(--kv)',
          })
        }
      }
      break
    }

    case 'dcp-allgather-prefix': {
      const layer = op.layer ?? 0
      const track = cacheTrackName(layer)
      for (const dst of ranks) {
        const members = dcpMembers(s, dst)
        for (const pos of targetPositions) {
          if (!isDcpTempPrefixPos(s, dst, pos)) continue
          const { shard } = cachePosition(pos, s.dcp, s.interleave)
          const srcRank = members.at(shard)
          if (srcRank === dst.id) continue
          flights.push({
            id: `dcp-pre-l${layer}-${pos}-${srcRank}-${dst.id}`,
            kind: 'copy',
            fromSide: s.side,
            fromRank: srcRank,
            fromTrack: track,
            toSide: s.side,
            toRank: dst.id,
            toTrack: track,
            pos,
            fromColor: 'var(--cache)',
            toColor: 'var(--cache)',
          })
        }
      }
      break
    }

    case 'tp-allreduce-y': {
      const isDecode = op.domain !== 'prefill'
      for (const pos of targetPositions) {
        const [pLo, pHi] = isDecode ? [0, s.dcp > 1 ? s.pcp : 1] : prefillWindowOwners(startToken, s.tokens, s.pcp, s.dcp, pos)
        for (let p = pLo; p < pHi; p++) {
          for (let t = 0; t < s.tp; t++) {
            const srcRank = rankId(p, t, s.tp)
            const dstRank = rankId(p, (t + 1) % s.tp, s.tp)
            flights.push({
              id: `tp-ar-y-${pos}-${srcRank}-${dstRank}`,
              kind: 'reduce',
              allReduce: true,
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: 'y',
              toSide: s.side,
              toRank: dstRank,
              toTrack: 'y',
              pos,
              fromColor: 'var(--y)',
              toColor: 'var(--y)',
            })
          }
        }
      }
      break
    }

    case 'tp-reducescatter-y': {
      const isDecode = op.domain !== 'prefill'
      const effStage = isDecode ? stepAt(s, targetPositions[0]) : s
      const pRows = isDecode ? (s.dcp > 1 ? s.pcp : 1) : s.pcp
      for (let p = 0; p < pRows; p++) {
        const layout = sequenceLayout(effStage, rankLayout(effStage, rankId(p, 0, s.tp)), isDecode)
        for (const pos of targetPositions) {
          const dstT = layout.shards.findIndex(sh => sh.valid.includes(pos))
          if (dstT < 0) continue
          const dstRank = rankId(p, dstT, s.tp)
          for (let t = 0; t < s.tp; t++) {
            if (t === dstT) continue
            const srcRank = rankId(p, t, s.tp)
            flights.push({
              id: `sp-rs-y-${pos}-${srcRank}-${dstRank}`,
              kind: 'reduce',
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: 'y',
              toSide: s.side,
              toRank: dstRank,
              toTrack: 'y',
              pos,
              fromColor: 'var(--y)',
              toColor: 'var(--y)',
            })
          }
        }
      }
      break
    }

    case 'pd-kv-transfer': {
      if (!decodeStage || transferLimit(prefillStage, decodeStage)) break
      const targetLayers = op.layer !== undefined ? [op.layer] : sequence(prefillStage.layers || 1, l => l)
      for (const layer of targetLayers) {
        const track = cacheTrackName(layer)
        for (const dst of ranks) {
          const parts = transferParts(prefillStage, decodeStage, dst, transferMode)
          const part = parts[0]
          if (!part) continue
          for (const pos of targetPositions) {
            if (countInRange(decodeStage, dst, pos, pos + 1, true) === 0) continue
            const srcRank = part.sourceAt(pos)
            flights.push({
              id: `pd-kv-l${layer}-${pos}-${srcRank}-${dst.id}`,
              kind: 'copy',
              fromSide: 'P',
              fromRank: srcRank,
              fromTrack: track,
              toSide: 'D',
              toRank: dst.id,
              toTrack: track,
              pos,
              fromColor: 'var(--cache)',
              toColor: 'var(--cache)',
            })
          }
        }
      }
      break
    }

    case 'hisparse-push-host':
    case 'hisparse-pull-host': {
      if (!decodeStage) break
      const protocol = op.kind === 'hisparse-pull-host' ? 'pull' : 'push'
      const targetLayers = op.layer !== undefined ? [op.layer] : sequence(prefillStage.layers || 1, l => l)
      for (const layer of targetLayers) {
        const srcTrack = cacheTrackName(layer)
        const dstTrack = hostTrackName(layer)
        for (const pos of targetPositions) {
          const srcRank = hisparsePushSourceAt(prefillStage, decodeStage, 0, pos, 'host', protocol)
          flights.push({
            id: `hs-${protocol}-host-l${layer}-${pos}-${srcRank}`,
            kind: 'copy',
            fromSide: 'P',
            fromRank: srcRank,
            fromTrack: srcTrack,
            toSide: 'HOST',
            toRank: 0,
            toTrack: dstTrack,
            pos,
            fromColor: 'var(--cache)',
            toColor: 'var(--host)',
          })
        }
      }
      break
    }

    case 'hisparse-push-indexer':
    case 'hisparse-pull-indexer': {
      if (!decodeStage) break
      const protocol = op.kind === 'hisparse-pull-indexer' ? 'pull' : 'push'
      const targetLayers = op.layer !== undefined ? [op.layer] : sequence(prefillStage.layers || 1, l => l)
      for (const layer of targetLayers) {
        const track = cacheTrackName(layer)
        for (const dst of ranks) {
          for (const pos of targetPositions) {
            const srcRank = hisparsePushSourceAt(prefillStage, decodeStage, dst.id, pos, 'indexer', protocol)
            flights.push({
              id: `hs-${protocol}-idx-l${layer}-${pos}-${srcRank}-${dst.id}`,
              kind: 'copy',
              fromSide: 'P',
              fromRank: srcRank,
              fromTrack: track,
              toSide: 'D',
              toRank: dst.id,
              toTrack: track,
              pos,
              fromColor: 'var(--cache)',
              toColor: 'var(--indexer)',
            })
          }
        }
      }
      break
    }

    case 'hisparse-host-fetch': {
      if (!decodeStage) break
      const layer = op.layer ?? 0
      const srcTrack = hostTrackName(layer)
      for (const dst of ranks) {
        for (const pos of targetPositions) {
          flights.push({
            id: `hs-fetch-l${layer}-${pos}-${dst.id}`,
            kind: 'copy',
            fromSide: 'HOST',
            fromRank: 0,
            fromTrack: srcTrack,
            toSide: 'D',
            toRank: dst.id,
            toTrack: 'kv',
            pos,
            fromColor: 'var(--host)',
            toColor: 'var(--kv)',
          })
        }
      }
      break
    }

    case 'pool-put': {
      const isLayerwise = op.layer !== undefined
      const targetLayers = isLayerwise ? [op.layer!] : sequence(prefillStage.layers || 1, l => l)
      for (const layer of targetLayers) {
        const srcTrack = cacheTrackName(layer)
        const dstTrack = poolTrackName(layer)
        for (const pos of targetPositions) {
          for (const writer of poolWritersAt(prefillStage, pos, isLayerwise)) {
            flights.push({
              id: `pool-put-l${layer}-${pos}-${writer.id}`,
              kind: 'copy',
              fromSide: prefillStage.side,
              fromRank: writer.id,
              fromTrack: srcTrack,
              toSide: 'POOL',
              toRank: 0,
              toTrack: dstTrack,
              pos,
              fromColor: 'var(--cache)',
              toColor: 'var(--pool)',
            })
          }
        }
      }
      break
    }

    case 'pool-load': {
      const readerStage = decodeStage ?? prefillStage
      const targetLayers = op.layer !== undefined ? [op.layer] : sequence(readerStage.layers || 1, l => l)
      for (const layer of targetLayers) {
        const srcTrack = poolTrackName(layer)
        const dstTrack = cacheTrackName(layer)
        for (const pos of targetPositions) {
          for (const reader of poolReadersAt(readerStage, pos)) {
            flights.push({
              id: `pool-load-l${layer}-${pos}-${reader.id}`,
              kind: 'copy',
              fromSide: 'POOL',
              fromRank: 0,
              fromTrack: srcTrack,
              toSide: readerStage.side,
              toRank: reader.id,
              toTrack: dstTrack,
              pos,
              fromColor: 'var(--pool)',
              toColor: 'var(--cache)',
            })
          }
        }
      }
      break
    }

    case 'decode-allgather-q':
    case 'decode-alltoall': {
      const pos = targetPositions[0]
      const isQ = op.kind === 'decode-allgather-q'
      const kind = isQ ? 'copy' : 'swap'
      const track: TrackKind = isQ ? 'q' : 'o'
      const color = isQ ? 'var(--q)' : 'var(--o)'
      if (s.pcp > 1) {
        for (let p = 0; p < s.pcp; p++) {
          for (let t = 0; t < s.tp; t++) {
            const srcRank = rankId(p, t, s.tp)
            const dstRank = rankId(p, (t + 1) % s.tp, s.tp)
            flights.push({
              id: `${op.kind}-${pos}-${srcRank}-${dstRank}`,
              kind,
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: track,
              toSide: s.side,
              toRank: dstRank,
              toTrack: track,
              pos,
              fromColor: color,
              toColor: color,
            })
          }
        }
      } else {
        const groups = s.tp / s.dcp
        for (let g = 0; g < groups; g++) {
          for (let i = 0; i < s.dcp; i++) {
            const srcRank = g * s.dcp + i
            const dstRank = g * s.dcp + ((i + 1) % s.dcp)
            flights.push({
              id: `${op.kind}-${pos}-${srcRank}-${dstRank}`,
              kind,
              fromSide: s.side,
              fromRank: srcRank,
              fromTrack: track,
              toSide: s.side,
              toRank: dstRank,
              toTrack: track,
              pos,
              fromColor: color,
              toColor: color,
            })
          }
        }
      }
      break
    }

    case 'decode-pcp-lse': {
      const pos = targetPositions[0]
      for (let t = 0; t < s.tp; t++) {
        for (let p = 0; p < s.pcp; p++) {
          const srcRank = rankId(p, t, s.tp)
          const dstRank = rankId((p + 1) % s.pcp, t, s.tp)
          flights.push({
            id: `d-lse-pcp-${pos}-${srcRank}-${dstRank}`,
            kind: 'reduce',
            allReduce: true,
            fromSide: s.side,
            fromRank: srcRank,
            fromTrack: 'o',
            toSide: s.side,
            toRank: dstRank,
            toTrack: 'o',
            pos,
            fromColor: 'var(--o)',
            toColor: 'var(--o)',
          })
        }
      }
      break
    }

    case 'decode-lse-local': {
      // Already exchanged via AllToAll within TP/DCP; local LSE reduction deepens color in place
      break
    }
  }

  return flights
}
