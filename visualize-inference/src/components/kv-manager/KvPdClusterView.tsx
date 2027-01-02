import type { KVCacheLayoutName } from '../../core/kvCacheLayout.ts'
import type { KvConstraintFixPatch } from '../../features/kv-manager/kvConstraints.ts'
import type { ComponentPackingId } from '../../features/kv-manager/kvFormatSpecs.ts'
import type { KvManagerSnapshot } from '../../features/kv-manager/kvManagerModel.ts'
import type { MemoryAnatomyView } from '../../features/kv-manager/kvMemoryAnatomy.ts'
import type { IndexerKvFormat, MainKvFormat } from '../../features/kv-manager/kvModelRegistry.ts'
import type { KvParallelRankCursor } from '../../features/kv-manager/kvParallelism.ts'
import type {
  PdBridgeSummary,
  PdConfig,
  PdFixAction,
  PdInspectedSide,
  PdUiConstraints,
} from '../../features/kv-manager/kvPdBridge.ts'
import type { PdWalkthroughFrame } from '../../features/kv-manager/kvPdWalkthrough.ts'
import type { WalkthroughFrame } from '../../features/kv-manager/kvWalkthrough.ts'
import kvShared from '../../styles/kvShared.module.css'
import { PdBridgeStrip, PdClientIngressBox, PdCoordinatorBox } from './KvPdControls.tsx'
import { PoolInstancePanel, formatModeDisplayLabel } from './KvPoolColumn.tsx'
import styles from './KvPoolColumn.module.css'
import { PdNodeRequestPanel } from './PdNodeRequestPanel.tsx'

export interface PdSidePoolHandlers {
  onSelectLayout: (layout: KVCacheLayoutName) => void
  onSelectMainFormat: (fmt: MainKvFormat) => void
  onSelectIndexerFormat: (fmt: IndexerKvFormat) => void
  onSelectPacking: (packing: ComponentPackingId) => void
  onSelectSpec: (specId: string) => void
  onSelectRankCursor: (patch: Partial<KvParallelRankCursor>) => void
}

function formatParallelTag(p: PdConfig['pParallel']): string {
  const parts = [`TP=${p.tpSize}`]
  if (p.pcpSize > 1) parts.push(`PCP=${p.pcpSize}`)
  if (p.dcpSize > 1) parts.push(`DCP=${p.dcpSize}`)
  if (p.ppSize > 1) parts.push(`PP=${p.ppSize}`)
  return parts.join(', ')
}

export function KvPdClusterView({
  pdConfig,
  pdConstraints,
  bridge,
  pSnap,
  pAnatomy,
  dSnap,
  dAnatomy,
  walkthroughFrame,
  pdWalkthroughFrame,
  inspectedSide,
  selectedPhysId,
  effectiveSelectedPhysId,
  selectedHostId,
  selectedGroupId,
  dGroupColorMap,
  dGroupShortLabelMap,
  pHandlers,
  dHandlers,
  onApplyConstraintFix,
  onPickSideBlock,
  onPickDHost,
  onPickDGroup,
  onSelectTransferMode,
  onApplyGuardFix,
}: {
  pdConfig: PdConfig
  pdConstraints: PdUiConstraints
  bridge: PdBridgeSummary
  pSnap: KvManagerSnapshot
  pAnatomy: MemoryAnatomyView
  dSnap: KvManagerSnapshot
  dAnatomy: MemoryAnatomyView
  walkthroughFrame: WalkthroughFrame
  pdWalkthroughFrame: PdWalkthroughFrame
  inspectedSide: PdInspectedSide
  selectedPhysId: number | null
  effectiveSelectedPhysId: number | null
  selectedHostId: number | null
  selectedGroupId: string | null
  dGroupColorMap: Map<string, string>
  dGroupShortLabelMap: Map<string, string>
  pHandlers: PdSidePoolHandlers
  dHandlers: PdSidePoolHandlers
  onApplyConstraintFix: (patch: KvConstraintFixPatch) => void
  onPickSideBlock: (side: PdInspectedSide, blockId: number) => void
  onPickDHost: (blockId: number | null) => void
  onPickDGroup: (groupId: string) => void
  onSelectTransferMode: (mode: PdConfig['transferMode']) => void
  onApplyGuardFix: (action: PdFixAction) => void
}) {
  const { pMode, dMode } = bridge.sideModes
  const pGroupColorMap = new Map(pSnap.deviceColumns.map(col => [col.id, col.color]))
  const pGroupShortLabelMap = new Map(pSnap.deviceColumns.map(col => [col.id, col.shortLabel]))

  const pNodeTitle = `${formatModeDisplayLabel(pMode)} (${formatParallelTag(pdConfig.pParallel)})`
  const dNodeTitle = `${formatModeDisplayLabel(dMode)} (${formatParallelTag(pdConfig.dParallel)})${
    dSnap.hostColumn ? '，Host + HBM' : ''
  }`

  const dHostSubNote = dSnap.hostColumn
    ? pdConfig.dParallel.tpSize > 1
      ? `固定 LBNHC, hisparse_shared_host_pool=True（同机 ${pdConfig.dParallel.tpSize} 个 TP rank 物理共享 1 份 MemFabric Host SHM，仅 tp_rank=0 写入，host_pool.py:421）`
      : '固定 LBNHC, 单卡 MemFabric Host DRAM 源池（独立 Host Block ID 空间）'
    : null

  const pSelectedPhysId = inspectedSide === 'prefill' ? selectedPhysId : null
  const dSelectedPhysId = inspectedSide === 'decode' ? selectedPhysId : null
  const pPairedPhysId = inspectedSide === 'decode' ? bridge.pairedPBlockId : null
  const dPairedPhysId = inspectedSide === 'prefill' ? bridge.pairedDBlockId : null
  const dPairedHostId = inspectedSide === 'prefill' ? bridge.pairedDHostId : null
  const pHasSelection = pSelectedPhysId !== null
  const dHasSelection = dSelectedPhysId !== null || selectedHostId !== null || selectedGroupId !== null

  return (
    <div className={styles.pdPoolGrid} aria-label="PD 分离集群视图：Prefill 节点、控制与传输中枢、Decode 节点">
      <section className={`${kvShared.column} ${styles.pdNodeCol}`} aria-label="Prefill 节点">
        <div className={styles.pdNodeTopZone}>
          <div className={styles.nodeBanner}>
            <span className={styles.nodeTagP}>Prefill 节点</span>
            <span className={styles.nodeTitle}>{pNodeTitle}</span>
          </div>
          <PdNodeRequestPanel
            side="prefill"
            snap={pSnap}
            requestStatuses={pdWalkthroughFrame.pRequestStatuses}
            isReleasedStep={pdWalkthroughFrame.pIsReleasedStep}
            selectedPhysId={pSelectedPhysId ?? pPairedPhysId}
            selectedHostId={null}
            selectedGroupId={null}
            hasSelection={pHasSelection || pPairedPhysId !== null}
            onPickPhys={id => onPickSideBlock('prefill', id)}
            onPickHost={() => undefined}
            onPickGroup={() => undefined}
          />
        </div>
        <div className={styles.pdNodePoolZone}>
          <div className={kvShared.colTitle}>BlockPool &amp; Physical Block / Slab（P 端物理池）</div>
          <PoolInstancePanel
            mode={pMode}
            snap={pSnap}
            mainKvFormat={pSnap.mainKvFormat}
            indexerFormat={pSnap.indexerFormat}
            memoryAnatomy={pAnatomy}
            blockBadges={pdWalkthroughFrame.pBlockBadges}
            selectedPhysId={pSelectedPhysId}
            effectiveSelectedPhysId={pSelectedPhysId}
            selectedHostId={null}
            selectedGroupId={null}
            hasSelection={pHasSelection}
            isSplitPlanes={pAnatomy.isSplitComponentPlanes}
            groupColorMap={pGroupColorMap}
            groupShortLabelMap={pGroupShortLabelMap}
            anchorPrefix="p-"
            pairedPhysId={pPairedPhysId}
            disabledLayouts={pdConstraints.pLayoutDisabled}
            disabledMainFormats={pdConstraints.pMainDisabled}
            disabledIndexerFormats={pdConstraints.pIndexerDisabled}
            onSelectRankCursor={pHandlers.onSelectRankCursor}
            onSelectLayout={pHandlers.onSelectLayout}
            onSelectMainKvFormat={pHandlers.onSelectMainFormat}
            onSelectIndexerFormat={pHandlers.onSelectIndexerFormat}
            onSelectPacking={pHandlers.onSelectPacking}
            onSelectSpec={pHandlers.onSelectSpec}
            onApplyConstraintFix={onApplyConstraintFix}
            onPickPhys={id => id !== null && onPickSideBlock('prefill', id)}
            onPickHost={() => undefined}
          />
        </div>
      </section>

      <div className={styles.pdCenterCol}>
        <div className={styles.pdCenterTopZone}>
          <PdClientIngressBox ingress={pdWalkthroughFrame.clientIngress} />
          <PdCoordinatorBox transferMode={pdConfig.transferMode} activeStep={pdWalkthroughFrame.step} />
        </div>
        <div className={styles.pdCenterPoolZone}>
          <PdBridgeStrip
            transferMode={pdConfig.transferMode}
            pushDisabledReason={pdConstraints.pushDisabledReason}
            bridge={bridge}
            onSelectTransferMode={onSelectTransferMode}
            onApplyGuardFix={onApplyGuardFix}
          />
        </div>
      </div>

      <section className={`${kvShared.column} ${styles.pdNodeCol}`} aria-label="Decode 节点">
        <div className={styles.pdNodeTopZone}>
          <div className={styles.nodeBanner}>
            <span className={styles.nodeTagD}>Decode 节点</span>
            <span className={styles.nodeTitle}>{dNodeTitle}</span>
          </div>
          <PdNodeRequestPanel
            side="decode"
            snap={dSnap}
            requestStatuses={pdWalkthroughFrame.dRequestStatuses}
            isReleasedStep={pdWalkthroughFrame.dIsReleasedStep}
            selectedPhysId={dSelectedPhysId ?? dPairedPhysId}
            selectedHostId={selectedHostId ?? dPairedHostId}
            selectedGroupId={selectedGroupId}
            hasSelection={dHasSelection || dPairedPhysId !== null || dPairedHostId !== null}
            onPickPhys={id => onPickSideBlock('decode', id)}
            onPickHost={id => onPickDHost(id)}
            onPickGroup={onPickDGroup}
          />
        </div>
        <div className={styles.pdNodePoolZone}>
          <div className={kvShared.colTitle}>BlockPool &amp; Physical Block / Slab（D 端物理池）</div>
          <PoolInstancePanel
            mode={dMode}
            snap={dSnap}
            mainKvFormat={dSnap.mainKvFormat}
            indexerFormat={dSnap.indexerFormat}
            memoryAnatomy={dAnatomy}
            walkthroughFrame={walkthroughFrame}
            blockBadges={pdWalkthroughFrame.dBlockBadges}
            hostBadges={pdWalkthroughFrame.dHostBadges}
            selectedPhysId={dSelectedPhysId}
            effectiveSelectedPhysId={inspectedSide === 'decode' ? effectiveSelectedPhysId : null}
            selectedHostId={selectedHostId}
            selectedGroupId={selectedGroupId}
            hasSelection={dHasSelection}
            isSplitPlanes={dAnatomy.isSplitComponentPlanes}
            groupColorMap={dGroupColorMap}
            groupShortLabelMap={dGroupShortLabelMap}
            anchorPrefix=""
            hostAnchorPrefix="d-host-"
            hostSubNote={dHostSubNote}
            pairedPhysId={dPairedPhysId}
            pairedHostId={dPairedHostId}
            disabledLayouts={pdConstraints.dLayoutDisabled}
            disabledMainFormats={pdConstraints.dMainDisabled}
            disabledIndexerFormats={pdConstraints.dIndexerDisabled}
            onSelectRankCursor={dHandlers.onSelectRankCursor}
            onSelectLayout={dHandlers.onSelectLayout}
            onSelectMainKvFormat={dHandlers.onSelectMainFormat}
            onSelectIndexerFormat={dHandlers.onSelectIndexerFormat}
            onSelectPacking={dHandlers.onSelectPacking}
            onSelectSpec={dHandlers.onSelectSpec}
            onApplyConstraintFix={onApplyConstraintFix}
            onPickPhys={id => id !== null && onPickSideBlock('decode', id)}
            onPickHost={onPickDHost}
          />
        </div>
      </section>
    </div>
  )
}
