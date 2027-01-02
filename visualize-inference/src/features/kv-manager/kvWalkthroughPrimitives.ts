import type { KvManagerSnapshot } from './kvManagerModel.ts'

export interface WalkthroughHashDigest {
  short: string
  full: string
}

type PhysBlock = KvManagerSnapshot['physicalBlocks'][number]

export function cloneKvSnapshot(snap: KvManagerSnapshot): KvManagerSnapshot {
  return {
    ...snap,
    requests: snap.requests.map(r => ({
      ...r,
      tables: Object.fromEntries(Object.entries(r.tables).map(([k, v]) => [k, v.map(e => ({ ...e }))])),
    })),
    physicalBlocks: snap.physicalBlocks.map(b => ({
      ...b,
      owners: [...b.owners],
      packedPages: b.packedPages ? b.packedPages.map(p => ({ ...p })) : undefined,
    })),
    hostBlocks: snap.hostBlocks.map(hb => ({ ...hb })),
    freeQueueIds: [...snap.freeQueueIds],
  }
}

export function findPrimaryDeviceGroup(snap: KvManagerSnapshot): { id: string; color: string } {
  const nonTail = snap.deviceColumns.find(c => !c.isTailGroup) ?? snap.deviceColumns[0]
  return { id: nonTail.id, color: nonTail.color }
}

export function setPhysBlockActive(
  blk: PhysBlock,
  groupId: string,
  color: string,
  owner: string,
  digest: WalkthroughHashDigest | null,
): void {
  blk.state = 'active'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 1
  blk.owners = [owner]
  blk.blockHash = digest ? digest.short : null
  blk.blockHashFull = digest ? digest.full : null
}

export function setPhysBlockCachedFree(
  blk: PhysBlock,
  groupId: string,
  color: string,
  digest: WalkthroughHashDigest,
): void {
  blk.state = 'cached_free'
  blk.groupId = groupId
  blk.color = color
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = digest.short
  blk.blockHashFull = digest.full
}

export function setPhysBlockCleanFree(blk: PhysBlock): void {
  blk.state = 'free'
  blk.groupId = null
  blk.color = '#cbd5e1'
  blk.refCount = 0
  blk.owners = []
  blk.blockHash = null
  blk.blockHashFull = null
}

export function removeQueueBlockId(snap: KvManagerSnapshot, id: number): void {
  snap.freeQueueIds = snap.freeQueueIds.filter(q => q !== id)
}

export function prependQueueBlockId(snap: KvManagerSnapshot, id: number): void {
  removeQueueBlockId(snap, id)
  snap.freeQueueIds.unshift(id)
}

export function appendQueueBlockId(snap: KvManagerSnapshot, id: number): void {
  removeQueueBlockId(snap, id)
  snap.freeQueueIds.push(id)
}
