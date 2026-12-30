export type HiSparseDeploymentMode = 'colocated' | 'disaggregated'
export type DisaggregatedTransport = 'push' | 'pull'
export type CoreFlowId = 'prefill' | 'decode'
export type OperatorKind = 'AscendC' | 'Triton' | 'MemFabric' | 'ACL DMA'

export interface HiSparseViewConfig {
  mode: HiSparseDeploymentMode
  pdTransport: DisaggregatedTransport
}

export const defaultHiSparseConfig: HiSparseViewConfig = {
  mode: 'colocated',
  pdTransport: 'push',
}

export interface ModeHeaderInfo {
  title: string
  oneLiner: string
  highlights: { label: string; value: string; tone: 'host' | 'cache' | 'q' | 'warn' }[]
  connectorChain: {
    nodeTitle: string
    hasHiSparse: boolean
    items: { name: string; role: string }[]
    note: string
  }[]
}

export interface ArchNode {
  id: string
  name: string
  tag: string
  zone: 'prefill' | 'interconnect' | 'decode-npu' | 'decode-host'
  accent: 'host' | 'indexer' | 'cache' | 'q' | 'pool'
  shortDesc: string
  where: string
  owner: string
  detail: string
  sourceFiles: string[]
}

export interface CoreFlowStep {
  id: string
  index: number
  title: string
  actor: string
  summary: string
  dataFlow: string
  ops: string[]
  advancedNote: string
  highlightIds: string[]
}

export interface CoreFlow {
  id: CoreFlowId
  title: string
  tagline: string
  steps: CoreFlowStep[]
}

export interface OperatorCard {
  id: string
  stepTag: string
  name: string
  shortName: string
  kind: OperatorKind
  tier: 'core' | 'advanced'
  oneLiner: string
  active: boolean
  modeHint: string
  detail: string
  sourcePath: string
}

export interface ComparisonItem {
  topic: string
  colocated: string
  disaggregated: string
}

export interface KvFormatBrief {
  title: string
  totalBytes: number
  segments: { label: string; bytes: number; color: string }[]
  note: string
}

export interface ResidencySimInput {
  residentTokens: number[]
  /** MRU (index 0) -> LRU (last index) */
  initialHotSlots: (number | null)[]
  /** 1 query for normal decode, >1 queries for speculative decoding request-union */
  queryTopK: number[][]
}

export interface TokenResolution {
  token: number
  status: 'resident_hit' | 'hot_hit' | 'host_miss'
  locationLabel: string
  evictedToken: number | null
}

export interface ResidencySimResult {
  unionTokens: number[]
  protectedHotSlots: number[]
  resolutions: TokenResolution[]
  compactSwapList: { hostRow: number; hotSlot: number; evictedToken: number | null }[]
  finalHotSlots: (number | null)[]
  hitStats: {
    residentHits: number
    hotHits: number
    hostMisses: number
    totalUnique: number
  }
  overflowCount: number
}

export interface SimPreset {
  id: string
  title: string
  summary: string
  input: ResidencySimInput
}

export const SIM_PRESETS: SimPreset[] = [
  {
    id: 'mixed_miss',
    title: '① 常规 Decode：命中 + Host 回填',
    summary: '选中 6 个历史 Token：2 个在 Resident 命中，2 个在 Hot 命中，2 个缺失从 Host 拉回并替换最老的 Hot 槽。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [2, 5, 7, 9],
      queryTopK: [[2, 4, 7, 10, 14, 15]],
    },
  },
  {
    id: 'all_hit',
    title: '② 全命中：零 Host 拷贝',
    summary: '选中的历史 Token 全部已在 NPU（Resident 或 Hot），swap_counts = 0，直接算 Attention。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [2, 5, 7, 9],
      queryTopK: [[2, 5, 7, 9, 13, 15]],
    },
  },
  {
    id: 'spec_union',
    title: '③ 投机解码：同请求多 Query 保护',
    summary: 'Query0 与 Query1 同属一个请求：Hot[1]=5 虽只被 Query1 选中，但被 Request-Union 保护，不会被 Query0 的缺失行提前踢出。',
    input: {
      residentTokens: [12, 13, 14, 15],
      initialHotSlots: [1, 5, 7, 9],
      queryTopK: [
        [1, 3, 7, 14, 15],
        [5, 7, 11, 14, 15],
      ],
    },
  },
]

export const CORE_COMPARISON: ComparisonItem[] = [
  {
    topic: 'HiSparse 启在哪里',
    colocated: '单实例同时跑 Prefill + Decode，整实例启用 HiSparseConnector（kv_role="kv_both"）。',
    disaggregated: 'Prefill 不启用 HiSparse（跑普通稀疏 KV）；只在 Decode 节点启用 HiSparse。',
  },
  {
    topic: 'Host KV 池归属',
    colocated: '本机 Host DRAM 存全量 KV 镜像（PCP=1 可共享，PCP>1 每卡私有）。',
    disaggregated: 'Decode 端 Shared Host 池：仅 D0 分配物理 Host 内存，D1..Dk 导入 DVA 地址零副本共享读。',
  },
  {
    topic: 'Prefill KV 怎么落盘',
    colocated: '写进本机 NPU Resident，同时异步 D2H Mirror 到本机 Host Source。',
    disaggregated: 'P 端算完后，经 MemFabric Push（逐层直写）或 Pull（拉取）把 Main KV 送进 D0 Host、Indexer KV 送进全 D NPU。',
  },
  {
    topic: 'Decode 新 Token 同步',
    colocated: '新 Token 写 Resident 并由异步 DMA 镜像到 Host。',
    disaggregated: '仅 D0 负责 D2H 写回 Shared Host，下步开始前用 TP0 broadcast 确保其他 D 卡可见。',
  },
  {
    topic: 'Connector 顺序',
    colocated: '单挂 HiSparseConnector；开外部池时为 [HiSparse, AscendStore]。',
    disaggregated: 'Decode 端强制 HiSparseConnector 排在 MooncakeConnectorV2(memfabric) 之前。',
  },
]

export const KV_FORMATS_BRIEF: KvFormatBrief[] = [
  {
    title: 'A3 INT8 C8 / A5 FP8 C8 打包行',
    totalBytes: 656,
    segments: [
      { label: 'NoPE Latent (INT8 / FP8)', bytes: 512, color: '#1a5b94' },
      { label: 'RoPE (BF16)', bytes: 128, color: '#6d3fb3' },
      { label: 'Scales (4×FP32)', bytes: 16, color: '#008368' },
    ],
    note: '单 Token 仅 656B（无 RoPE 变体为 528B），可直接被 C8 融合算子零拷贝寻址。',
  },
  {
    title: 'BF16 打包行（MLA / SFA）',
    totalBytes: 1152,
    segments: [
      { label: 'NoPE Latent (BF16)', bytes: 1024, color: '#2d62c6' },
      { label: 'RoPE (BF16)', bytes: 128, color: '#8353bb' },
    ],
    note: '未量化路径：Decode 需经 pack_attention_rows_kernel 拆分后送入 PA_BSND 注意力。',
  },
]

export const ADVANCED_FLOW_NOTES = [
  {
    title: '为什么需要 Request-Union（投机解码保护）？',
    body: '开启 MTP / 投机解码时，同一步内同一请求有多条 Query（Target + Draft）。AscendC Resolver 会先取这些 Query 选中 Top-K 的并集，把并集里已经命中 Hot 的槽位全部锁定保护，再把缺失行分配到剩余最老的 LRU 槽，避免前一条 Query 刚拉进来的行被同一请求的下一条 Query 踢掉。',
  },
  {
    title: 'HostMirrorConnector 如何掩盖 D2H 延迟？',
    body: '在投机解码中，Target 前向刚写完 Resident 后，HostMirrorConnector 把 Target 的 D2H Mirror 放到 DMA 流后台执行，主 Compute 流不等它完成就直接算 Draft 模型，最后在 Draft 结束与 AsyncOutput 输出前再等待 host_write_event 汇合。',
  },
  {
    title: 'Hot Tag 失效如何防止“脏读”？',
    body: '当物理槽位被新 Token 覆写，或调度器回收了旧请求的 Block 准备复用时，Hot Tag 表里可能还残留着旧映射。HiSparse 在写入时调用 invalidate_written_slots（A3 走 batched，A5 按量自适应切 sort 二分），在 Block 回收时由 RecycledGroupInvalidator 按连续区间 / 稀疏小批 / 位图三路清空过期 Tag（置 -1）。',
  },
  {
    title: 'Ascend A3 vs A5 (950) 的主要加速区别',
    body: '两者都支持 C8 Overlap（Leader 边读 Host 边算 Attention）。区别在于 Follower 预取与失效：A3 上 Follower 用 AIV Triton gather_rows_kernel 搬运，写槽走 batched 失效；A5 上在 FULL Graph 中启用 build_urma_descriptors + 独立高优先级流 URMA sparse_copy 异步预取 3 个 Follower，释放 AIV 算力。',
  },
]

export function buildModeHeader(cfg: HiSparseViewConfig): ModeHeaderInfo {
  if (cfg.mode === 'colocated') {
    return {
      title: 'PD 混部（Colocated）',
      oneLiner: '同一组卡既做 Prefill 又做 Decode：把轻量的 Indexer 和近期/热点 KV 留在 NPU HBM，全量历史 Main KV 放到本机 Host DRAM，Decode 时按 Top-K 稀疏拉回。',
      highlights: [
        { label: '核心思路', value: 'NPU 留小热集，Host 存全历史', tone: 'host' },
        { label: '启用角色', value: 'kv_role="kv_both"（单实例）', tone: 'cache' },
        { label: '并行要求', value: '支持 PCP ≥ 1 · 要求 DCP = 1, PP = 1', tone: 'q' },
      ],
      connectorChain: [
        {
          nodeTitle: '统一推理实例（Prefill + Decode）',
          hasHiSparse: true,
          items: [
            { name: 'HiSparseConnector', role: '管理 Resident / Hot / Host Mirror' },
            { name: '可选：AscendStore / Offloading', role: '跨请求前缀复用（排在 HiSparse 后）' },
          ],
          note: '新 KV 写 Resident 后异步 D2H Mirror 到本机 Host；PCP > 1 时自动转为每卡私有 Host 池。',
        },
      ],
    }
  }

  const isPush = cfg.pdTransport === 'push'
  return {
    title: `PD 分离（Disaggregated · ${isPush ? 'Layerwise Push' : 'MemFabric Pull'}）`,
    oneLiner: 'Prefill 节点按普通模式算 KV（不开 HiSparse）；通过 MemFabric 把 Main KV 直接送入 Decode 的 Shared Host DRAM，把 Indexer KV 送入所有 Decode NPU；Decode 全程稀疏回填推理。',
    highlights: [
      { label: '关键边界', value: '仅 Decode 启用 HiSparse，Prefill 不启用', tone: 'warn' },
      { label: '共享主机池', value: '仅 D0 分配物理 Host，D1..Dk 映射直读', tone: 'host' },
      {
        label: '传输与并行',
        value: isPush ? 'Push：逐层直写（P 需 DCP=1、Eager）' : 'Pull：D 端拉取（支持 P 端 DCP>1 / QSA）',
        tone: 'q',
      },
    ],
    connectorChain: [
      {
        nodeTitle: 'Prefill 节点（无 HiSparse）',
        hasHiSparse: false,
        items: [
          {
            name: 'MooncakeConnectorV2 (memfabric)',
            role: isPush ? 'kv_producer · 逐层 Push' : 'kv_producer · 供 D 端 Pull',
          },
        ],
        note: '普通 SFA / QSA NPU KV Cache；严禁挂载 HiSparseConnector。',
      },
      {
        nodeTitle: 'Decode 节点（HiSparse 专属 · PP=1, PCP=1, DCP=1）',
        hasHiSparse: true,
        items: [
          { name: '1. HiSparseConnector', role: '必须排第一：建 Shared Host 池' },
          { name: '2. MooncakeConnectorV2', role: isPush ? '接收 P 端直写' : '从 P 端 Pull 拉取' },
        ],
        note: 'validate_hisparse_pd_order() 强制 HiSparse 在前，确保 Shared Host 先完成注册再参与 P/D 握手。',
      },
    ],
  }
}

export function buildArchNodes(cfg: HiSparseViewConfig): ArchNode[] {
  const isPD = cfg.mode === 'disaggregated'
  const isPush = cfg.pdTransport === 'push'
  const nodes: ArchNode[] = []

  if (isPD) {
    nodes.push(
      {
        id: 'prefill_kv',
        name: 'Prefill NPU KV Cache',
        tag: '普通 KV · 无 HiSparse',
        zone: 'prefill',
        accent: 'q',
        shortDesc: 'Prefill 节点常规计算并暂存 Main KV 与 Indexer KV，不维护主机池与热缓存。',
        where: 'Prefill 节点 NPU HBM',
        owner: 'Prefill 全卡（Pull 下支持 P_DCP > 1）',
        detail: isPush
          ? 'Layerwise Push 要求 P 端 Eager 模式、DCP=1、TP 与 D 端对齐，每算完一层就由后台线程推送，无需等整请求结束。'
          : 'MemFabric Pull 允许 P 端开启 DCP > 1（SFA）或运行 QSA 模型，整请求 Prefill 完成后由 D 端拉取。',
        sourceFiles: ['vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py'],
      },
      {
        id: 'memfabric_link',
        name: isPush ? 'MemFabric Layerwise Push' : 'MemFabric Pull 传输层',
        tag: 'A3 SDMA / A5 URMA',
        zone: 'interconnect',
        accent: 'pool',
        shortDesc: isPush
          ? '逐层把 Main KV 写进 D0 的 Host DRAM，把 Indexer KV 写进全部 Decode NPU。'
          : '由 D 端批量拉取 P 端 Main KV 到 D0 Host（必要时 CPU 重排）与 Indexer 到全 D NPU。',
        where: 'Prefill ↔ Decode 跨节点高速互联',
        owner: isPush ? 'P 端 _MemFabricPushWorker' : 'D 端 _HiSparsePullThread',
        detail: isPush
          ? '_WriteAddresses 合并连续完整页，_PushDcpStripe 处理首尾部分页；Indexer 支持 5 种 Key/Scale 布局自动转换。'
          : '拉回 component-major 数据后由 _reorder_host_pages() 在 CPU 就地重排为 token-major 连续行，供 D 端稀疏读取。',
        sourceFiles: ['vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py'],
      },
    )
  }

  nodes.push(
    {
      id: 'npu_indexer',
      name: 'NPU Indexer KV Cache',
      tag: '常驻 NPU · 全历史打分',
      zone: 'decode-npu',
      accent: 'indexer',
      shortDesc: '体积很小，全量常驻 NPU HBM。每步 Decode 用它快速给全历史 Token 打分，选出 Top-K。',
      where: isPD ? 'Decode 全部 TP rank 的 NPU HBM' : '混部节点各 rank 的 NPU HBM',
      owner: isPD ? '由 P 端直接跨节点写入全部 D 卡' : '本机前向直接写入（可选 OffloadingConnector 卸载）',
      detail: '每组共享索引（1 Leader + 3 Followers）仅 Leader 执行 Indexer 打分，输出 128 对齐的 logical_topk_indices 给 Resolver。',
      sourceFiles: ['vllm_ascend/hisparse/binding.py', 'vllm_ascend/attention/sfa_hisparse.py'],
    },
    {
      id: 'npu_resident',
      name: 'NPU Resident Cache',
      tag: 'NPU 近期窗口 · 新写直达',
      zone: 'decode-npu',
      accent: 'cache',
      shortDesc: '存放刚算出的新 KV / 近期窗口，避免新写 Token 先回 Host 又立刻读回。',
      where: isPD ? 'Decode NPU HBM' : '混部 NPU HBM',
      owner: 'HiSparseDeviceManager 管理；新写后异步 D2H 镜像到 Host',
      detail: isPD
        ? 'Decode 每生成一个新 Token 先写入本地 Resident，再由 D0 异步 D2H Mirror 到 Shared Host。'
        : '混部 Prefill 与 Decode 新 KV 都先写 Resident；若 Prefill 历史全在 Resident，可走 C8 零拷贝分页 Prefill，否则走 Staging 拼装。',
      sourceFiles: ['vllm_ascend/attention/sfa_hisparse.py', 'vllm_ascend/hisparse/c8.py'],
    },
    {
      id: 'npu_hot',
      name: 'NPU Hot Cache + Tag/LRU 表',
      tag: 'NPU 热点缓存 · 固定容量',
      zone: 'decode-npu',
      accent: 'q',
      shortDesc: '每个请求分固定行数的 NPU 热槽，用来装从 Host 拉回的高频历史 KV，由 Tag 表 + LRU 管理替换。',
      where: isPD ? 'Decode NPU HBM' : '混部 NPU HBM',
      owner: '按 Index Group（1 Leader + 3 Followers）共享一张 Tag/LRU 表',
      detail: 'Tag 表 device_global_indices [states, hot_cap] 记录每个槽位现存哪个全局 Token；AscendC Resolver 在设备侧一次性完成查表、并集保护与 LRU 替换规划。',
      sourceFiles: ['vllm_ascend/hisparse/cache_ops.py', 'vllm_ascend/hisparse/ascend_hisparse_cache_handle.py'],
    },
    {
      id: 'host_source',
      name: isPD ? 'Shared Host KV Source（D0 持有）' : 'Host KV Mirror / Source',
      tag: isPD ? 'Host DRAM · D0 物理分配' : 'Host DRAM · 全量权威副本',
      zone: 'decode-host',
      accent: 'host',
      shortDesc: '用大容量主机内存存下完整历史 Main KV，并通过地址映射让 NPU 直接稀疏读取缺失行。',
      where: isPD ? 'Decode 节点 Host DRAM（仅 D0 分配一份）' : '本机 Host DRAM（PCP>1 时每卡私有）',
      owner: isPD
        ? 'D0（is_host_writer=True）分配物理内存并写；D1..Dk 通过 MemFabric DVA 零拷贝直读'
        : '由 aclrtHostRegister（HDK≥26.1）或 MemFabric 映射为 NPU 可寻址地址',
      detail: '保存 token-major 打包行 [host_rows, row_bytes]；Decode 出现 Hot 未命中时，NPU 经 C8 Overlap 融合算子、AIV Gather 或 A5 URMA 直接按行号稀疏拉取。',
      sourceFiles: ['vllm_ascend/hisparse/host_pool.py', 'vllm_ascend/hisparse/backend.py'],
    },
  )

  return nodes
}

export function buildCoreFlows(cfg: HiSparseViewConfig): CoreFlow[] {
  const isPD = cfg.mode === 'disaggregated'
  const isPush = cfg.pdTransport === 'push'

  const prefillSteps: CoreFlowStep[] = isPD
    ? [
        {
          id: 'pd-p1',
          index: 1,
          title: 'Prefill 节点常规计算 KV',
          actor: 'Prefill 节点',
          summary: 'P 端不开 HiSparse，像普通模型一样算出 Main KV 和 Indexer KV 并留在 P 端 NPU。',
          dataFlow: 'Prompt Tokens → Prefill NPU (Main KV + Indexer KV)',
          ops: ['普通 SFA / QSA Prefill'],
          advancedNote: isPush
            ? 'Push 模式要求 P 端 Eager 执行、DCP = 1 且 TP 与 D 端一致，每算完一层立即发事件给推送线程。'
            : 'Pull 模式允许 P 端开 DCP > 1 或跑 QSA，整请求算完后通知 D 端来拉。',
          highlightIds: ['prefill_kv'],
        },
        {
          id: 'pd-p2',
          index: 2,
          title: isPush ? 'Main KV 逐层直写 D0 Shared Host' : 'D 端拉取 Main KV 到 D0 Shared Host',
          actor: 'MemFabric 跨节点',
          summary: isPush
            ? 'P 端后台线程逐层通过 RDMA WRITE，把 Main KV 直接写进 Decode 端 D0 的共享主机内存。'
            : 'D 端拉取线程通过 RDMA READ 汇总 P 端各分片到 D0 主机内存（若布局不同则在 CPU 重排为 token-major）。',
          dataFlow: 'Prefill NPU Main KV ══▶ Decode D0 Shared Host DRAM',
          ops: isPush ? ['_MemFabricPushWorker', '_WriteAddresses'] : ['_HiSparsePullThread', '_reorder_host_pages'],
          advancedNote: 'Main KV 根本不需要先占 Decode 端宝贵的 NPU HBM，直接进 Host DRAM 即可，且所有 Decode TP 卡通过 DVA 共享这一份物理内存。',
          highlightIds: ['prefill_kv', 'memfabric_link', 'host_source'],
        },
        {
          id: 'pd-p3',
          index: 3,
          title: 'Indexer KV 写入全部 Decode NPU',
          actor: 'MemFabric → Decode',
          summary: '轻量的 Indexer KV 直接写入每个 Decode TP 卡的 NPU HBM（若有混合模型状态一并同步）。',
          dataFlow: 'Prefill NPU Indexer KV ══▶ Decode 全 Rank NPU Indexer',
          ops: ['_indexer_write_addresses'],
          advancedNote: '自动兼容 Key-Only / Packed Key-Scale / Split Key-Scale 5 种格式；完成后该请求即可无缝进入 Decode 首步。',
          highlightIds: ['memfabric_link', 'npu_indexer'],
        },
      ]
    : [
        {
          id: 'col-p1',
          index: 1,
          title: '新 Chunk KV 打包写入 NPU Resident',
          actor: '混部节点 · Compute',
          summary: '算出本步 Prefill Chunk 的 KV 与 Indexer，把新 KV 打包写进本地 NPU Resident Cache。',
          dataFlow: 'Prompt Chunk → NPU Resident Cache + NPU Indexer Cache',
          ops: ['scatter_packed_kv_kernel'],
          advancedNote: 'C8 模式下会把 NoPE(512B) + RoPE(128B) + Scale(16B) 打包成 656B/行写入（非 PCP 场景可融合进 Prolog v3）。',
          highlightIds: ['npu_resident', 'npu_indexer'],
        },
        {
          id: 'col-p2',
          index: 2,
          title: 'Prefill 注意力（全在 Resident 则零拷贝，否则 Staging 拼装）',
          actor: '混部节点 · Compute',
          summary: '若该请求历史全在 Resident，直接零拷贝算分页 Prefill；跨 Chunk 有溢出历史时，把 Resident + Host 拼到临时 Staging 区再算。',
          dataFlow: 'Resident (+ Mapped Host 历史页) → Prefill Attention Output',
          ops: ['scatter_min_representatives', 'gather_resident_rows_kernel', 'gather_rows_kernel'],
          advancedNote: '_c8_resident_prefill_view 把 HMA 跨步 C8 块重解释为 PA_BSND 子页，免去 Staging 拷贝。',
          highlightIds: ['npu_resident', 'host_source'],
        },
        {
          id: 'col-p3',
          index: 3,
          title: '异步 D2H Mirror 持久化到 Host Source',
          actor: '混部节点 · DMA',
          summary: '后台 DMA 流把本步新写入 Resident 的 KV 异步拷贝到 Host DRAM 保存，后续即使被 NPU 淘汰也能随时拉回。',
          dataFlow: 'NPU Resident 新槽位 ──DMA D2H──▶ Host KV Mirror',
          ops: ['swap_blocks_batch'],
          advancedNote: 'eager_host_mirror=true；单批超过 2047 条描述符会自动安全分片，用 host_write_event 保序（若配 AscendStore 则顺带同步到外部池）。',
          highlightIds: ['npu_resident', 'host_source'],
        },
      ]

  const decodeSteps: CoreFlowStep[] = [
    {
      id: 'dec-1',
      index: 1,
      title: 'Step 1 · Indexer 选出全历史 Top-K',
      actor: isPD ? 'Decode 节点 · Compute' : '混部节点 · Compute',
      summary: '用当前 Query 对常驻 NPU 的 Indexer KV 做轻量打分，挑出最相关的 K 个历史 Token 编号（logical_topk）。',
      dataFlow: 'Query × NPU Indexer KV → logical_topk_indices',
      ops: ['SFA / QSA Indexer'],
      advancedNote: '1 个 Index Group（1 Leader + 3 Followers）共享同一份 Top-K，只在 Leader 层算一次 Indexer。',
      highlightIds: ['npu_indexer'],
    },
    {
      id: 'dec-2',
      index: 2,
      title: 'Step 2 · AscendC Resolver 裁决命中与 LRU 替换',
      actor: isPD ? 'Decode 节点 · Compute' : '混部节点 · Compute',
      summary: '在 NPU 上直接查 Resident 和 Hot Tag 表：区分“已命中”与“Host 缺失”，为缺失行挑好最老的 Hot 槽位并更新 Tag/LRU。',
      dataFlow: 'logical_topk + Tag/LRU 表 → 物理索引 + 缺失回填计划',
      ops: ['hisparse_resolve_residency(.c8)'],
      advancedNote: '全程无 CPU 同步、支持 FULL ACL Graph；投机解码时会先保护同请求多 Query 的并集槽位不被踢出。',
      highlightIds: ['npu_hot', 'npu_resident'],
    },
    {
      id: 'dec-3',
      index: 3,
      title: 'Step 3 · 稀疏回填 Hot + 执行稀疏 Attention',
      actor: isPD ? 'Decode 节点 · Compute ‖ Copy' : '混部节点 · Compute ‖ Copy',
      summary: 'Leader 层可用 C8 Overlap 融合算子“边从 Host 读缺失行边算 Attention”；其余层在并行拷贝流上异步把缺失行拉进 Hot 后再算。',
      dataFlow: 'Mapped Host（仅缺失行）──H2D──▶ NPU Hot + Resident → Attention Output',
      ops: ['npu_fused_sparse_attention_overlap.c8', 'gather_rows_kernel'],
      advancedNote: 'A3 上 Follower 走 AIV gather_rows_kernel；A5 (950) FULL Graph 下 Follower 走 build_urma_descriptors + 独立 URMA 流异步预取，完全解放 AIV。',
      highlightIds: ['host_source', 'npu_hot', 'npu_resident'],
    },
    {
      id: 'dec-4',
      index: 4,
      title: isPD ? 'Step 4 · 新 Token 写 Resident → D0 Mirror + 广播同步' : 'Step 4 · 新 Token 写 Resident → 异步 Mirror 到 Host',
      actor: isPD ? 'Decode 节点 · Compute → DMA' : '混部节点 · Compute → DMA',
      summary: isPD
        ? '所有 D 卡把新生成的 1 个 Token 写进本地 Resident；仅 D0 异步 D2H 写回 Shared Host，并在下步前广播同步确保全部 D 卡可见。'
        : '把新生成的 Token 打包写进 Resident，并在后台 DMA 流异步 D2H 镜像到 Host DRAM（同时清理覆写槽位的旧 Hot Tag）。',
      dataFlow: isPD
        ? '新 Token KV → Resident ──(仅 D0 D2H)──▶ Shared Host + TP0 Broadcast'
        : '新 Token KV → Resident ──DMA D2H──▶ Host KV Mirror',
      ops: ['scatter_packed_kv_kernel', 'swap_blocks_batch', 'invalidate_written_slots'],
      advancedNote: '开启投机解码时，HostMirrorConnector 会把 Target 的 D2H Mirror 与 Draft 模型计算重叠隐藏延迟。',
      highlightIds: ['npu_resident', 'host_source'],
    },
  ]

  return [
    {
      id: 'prefill',
      title: isPD ? 'Prefill 与跨节点送数流程' : 'Prefill 本地写入与镜像流程',
      tagline: isPD
        ? isPush
          ? 'P 端算 KV → 逐层 Push 到 D0 Host 与全 D Indexer'
          : 'P 端算 KV → D 端 Pull 到 D0 Host 与全 D Indexer'
        : '新 KV 写 Resident → 注意力计算 → 异步 D2H 进 Host',
      steps: prefillSteps,
    },
    {
      id: 'decode',
      title: 'Decode 稀疏检索与注意力主链路',
      tagline: 'Indexer 选 Top-K → Resolver 裁决 → 稀疏回填 / C8 融合算 Attention → 新 KV 镜像',
      steps: decodeSteps,
    },
  ]
}

export function buildOperatorCards(cfg: HiSparseViewConfig): OperatorCard[] {
  const isPD = cfg.mode === 'disaggregated'
  const isPush = cfg.pdTransport === 'push'

  return [
    // --- CORE 8 OPERATORS (shown by default) ---
    {
      id: 'hisparse_resolve_residency',
      stepTag: '核心大脑 · 驻留裁决',
      shortName: 'hisparse_resolve_residency',
      name: 'torch.ops._C_ascend.hisparse_resolve_residency(.c8)',
      kind: 'AscendC',
      tier: 'core',
      oneLiner: '在 NPU 上判断 Top-K 哪些命中 Resident/Hot、哪些需要从 Host 拉回，并做好 LRU 替换规划。',
      active: true,
      modeHint: '混部与分离 Decode 均核心启用',
      detail: '输入 logical_topk、Resident/Host 块表和 Hot Tag/LRU 表，在单次算子内完成请求并集（Request-Union）保护、LRU 驱逐，输出物理索引、C8 overlap_plan 与紧凑缺失列表，零 CPU 同步。',
      sourcePath: 'vllm_ascend/hisparse/cache_ops.py',
    },
    {
      id: 'npu_fused_sparse_attention_overlap_c8',
      stepTag: '核心加速 · 通算融合',
      shortName: 'npu_fused_sparse_attention_overlap.c8',
      name: 'torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8',
      kind: 'AscendC',
      tier: 'core',
      oneLiner: '在算 C8 稀疏 Flash Attention 的同时直接从映射 Host 读入缺失行并填进 Hot，边传边算。',
      active: true,
      modeHint: 'C8 Decode Leader 首选算子（混部/分离通用）',
      detail: '配合 hisparse_mapped_host_view 暴露的 Host DVA 视图，在一次发射内掩盖 Host DRAM 读取延迟；要求 C8、RoPE=64、PCP=1、TopK≤2048。',
      sourcePath: 'vllm_ascend/attention/sfa_hisparse.py',
    },
    {
      id: 'gather_rows_kernel',
      stepTag: '稀疏搬运 · Host → Hot',
      shortName: 'gather_rows_kernel',
      name: 'gather_rows_kernel (Compact / Masked / Prefill)',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '通过 NPU AIV 直接从映射 Host 地址按行号稀疏拉取缺失 KV 写入 NPU Hot（或 Prefill Staging）。',
      active: true,
      modeHint: 'A3 Follower 预取 / 非 Overlap 路径主搬运算子',
      detail: 'Decode 紧凑模式启用 PARALLEL_COLUMNS=min(topk,128) 并行拉取；Prefill 模式按 runtime 动态维度搬运溢出历史页。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'scatter_packed_kv_kernel',
      stepTag: '写入缓存 · 新 KV 落槽',
      shortName: 'scatter_packed_kv_kernel',
      name: 'scatter_packed_kv_kernel',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '把当前步新算出的 [latent, RoPE] 或打包 C8 行按槽位写入 NPU Resident Cache。',
      active: true,
      modeHint: isPD ? 'Decode 新生成 Token 写本地 Resident' : 'Prefill 与 Decode 新 KV 写入 Resident',
      detail: '显式处理 HMA 块间 stride，自动跳过 padding 负槽位；非 PCP C8 路径也可直接融合进 Prolog v3。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'swap_blocks_batch',
      stepTag: '后台镜像 · Resident → Host',
      shortName: 'swap_blocks_batch',
      name: 'torch.ops._C_ascend.swap_blocks_batch',
      kind: 'ACL DMA',
      tier: 'core',
      oneLiner: '批量异步 DMA 引擎，负责把 Resident 新写的 KV 行镜像（D2H）到 Host DRAM 持久保存。',
      active: true,
      modeHint: isPD ? 'Decode 仅 D0 调用写回 Shared Host' : '混部 Prefill/Decode 异步 D2H 镜像',
      detail: 'direction=1 为 D2H Mirror，direction=0 为 H2D Restore；超过 2047 条描述符自动安全分片提交。',
      sourcePath: 'vllm_ascend/hisparse/backend.py',
    },
    {
      id: 'invalidation_kernels',
      stepTag: '一致性 · 防止脏读',
      shortName: 'invalidate_written_slots / recycled',
      name: 'invalidate_written_slots & RecycledGroupInvalidator',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '当槽位被覆写或旧 Block 被回收复用时，把 Hot Tag 表里对应的过期记录清成 -1。',
      active: true,
      modeHint: '混部与分离均必选（保障缓存一致性）',
      detail: '写槽失效：A3 走 batched 扫描，A5 按量自适应切 sort+二分；回收块失效：按连续区间（range）/ 稀疏小批（groups）/ 位图（flags）三路派发。',
      sourcePath: 'vllm_ascend/hisparse/recycled_invalidate.py',
    },
    {
      id: 'prefill_staging_kernels',
      stepTag: '混部 Prefill · 历史拼装',
      shortName: 'scatter_min + gather_resident',
      name: 'scatter_min_representatives & gather_resident_rows_kernel',
      kind: 'Triton',
      tier: 'core',
      oneLiner: '混部跨 Chunk Prefill 时，去重选出代表页并将 Resident 与 Host 历史页拼进 Staging 区。',
      active: !isPD,
      modeHint: isPD ? '仅 PD 混部启用（分离下 P 端无 HiSparse）' : '当前混部模式启用（全驻留时走零拷贝快路径）',
      detail: '先用 INT64 atomic_min 去重代表页，再用 gather_resident_rows_kernel (D2D) 与 gather_rows_kernel (Host→Staging) 拼齐上下文。',
      sourcePath: 'vllm_ascend/ops/triton/hisparse.py',
    },
    {
      id: 'pd_memfabric_transfer',
      stepTag: 'PD 分离 · 跨节点送数',
      shortName: isPush ? '_MemFabricPushWorker' : '_HiSparsePullThread',
      name: isPush ? '_MemFabricPushWorker (Layerwise Push)' : '_HiSparsePullThread (MemFabric Pull)',
      kind: 'MemFabric',
      tier: 'core',
      oneLiner: isPush
        ? '逐层合并连续页，将 P 端 Main KV 直写 D0 Shared Host、Indexer KV 写入全部 D 端 NPU。'
        : 'D 端按需从 P 端拉取 Main KV（支持 P_DCP>1，必要时 CPU 重排）与 Indexer KV。',
      active: isPD,
      modeHint: isPD ? `当前 PD 分离 ${isPush ? 'Push' : 'Pull'} 模式核心通道` : '仅 PD 分离模式启用',
      detail: 'A3 走 SDMA/RDMA，A5 走 device_urma；通过 _set_host_handshake_layout() 在建链期对齐 Host 与 Indexer 页布局。',
      sourcePath: 'vllm_ascend/distributed/kv_transfer/kv_p2p/hisparse_pd.py',
    },

    // --- ADVANCED OPERATORS (collapsed by default) ---
    {
      id: 'urma_prefetch_pair',
      stepTag: 'A5 进阶 · URMA 预取',
      shortName: 'build_urma_descriptors + arena.sparse_copy',
      name: 'build_urma_descriptors (Triton) + arena.sparse_copy (URMA)',
      kind: 'MemFabric',
      tier: 'advanced',
      oneLiner: 'Ascend A5 (950) FULL Graph 专属：构造 64B 对齐描述包，在独立高优先级流异步 H2D 预取 3 个 Follower 层。',
      active: true,
      modeHint: '仅 Ascend A5 + FULL Graph 启用',
      detail: 'descriptor_bank [3, aligned_stride]（~120 MiB 跨组复用）使用原始 Host VA；通过 descriptor_ready 与 payload_events 与主计算流精准同步。',
      sourcePath: 'vllm_ascend/hisparse/urma_prefetch.py',
    },
    {
      id: 'non_overlap_attns',
      stepTag: '进阶 · 备用注意力路径',
      shortName: 'npu_kv_quant_sfa / pack + npu_sfa / QSA FIA',
      name: 'npu_kv_quant_sparse_flash_attention_vllm / pack_attention_rows_kernel / QSA FIA',
      kind: 'AscendC',
      tier: 'advanced',
      oneLiner: '未走 C8 Overlap 时（如 PCP>1、Prefill、BF16 SFA 或 QSA 模型）的对应稀疏注意力算子。',
      active: true,
      modeHint: '按量化格式与模型类型自动分派',
      detail: 'C8 走 npu_kv_quant_sparse_flash_attention_vllm；BF16 先经 pack_attention_rows_kernel 再调 PA_BSND npu_sparse_flash_attention；QSA 经 expand_qsa_decode_indices + npu_fused_infer_attention_score。',
      sourcePath: 'vllm_ascend/attention/sfa_hisparse.py',
    },
    {
      id: 'host_pool_registration',
      stepTag: '进阶 · 主机内存映射',
      shortName: 'MemFabricSharedHostRegion / aclrtHostRegister',
      name: 'MemFabricSharedHostRegion & MappedHostTensor',
      kind: 'ACL DMA',
      tier: 'advanced',
      oneLiner: '将 CPU pinned 内存注册映射到 NPU 地址空间（DVA），支持跨 TP 共享与 AIV/URMA 直读。',
      active: true,
      modeHint: isPD ? 'PD 分离用 MemFabric Scene.SHARED' : '单机支持 HDK≥26.1 原生 aclrtHostRegister',
      detail: 'Follower 无本地 CPU 映射，恢复页面时改走 memfabric_hybrid.offload.sparse_copy；A5 URMA 私有池由 allocate_urma_host() 附带越界零行保护。',
      sourcePath: 'vllm_ascend/hisparse/host_pool.py',
    },
    {
      id: 'ascendstore_bridge',
      stepTag: '进阶 · 外部池桥接',
      shortName: 'plan_hisparse_store_views',
      name: 'plan_hisparse_store_views (AscendStore Bridge)',
      kind: 'MemFabric',
      tier: 'advanced',
      oneLiner: '混部下把 Host Source（HOST）与 Indexer（DEVICE）统一注册给 AscendStore 做整块前缀复用；PD 分离 Decode 仅贡献闲置 DRAM 容量。',
      active: true,
      modeHint: isPD ? 'PD 分离为 DECODE_CAPACITY 模式' : '混部为 COLOCATED 整块复用模式',
      detail: '由 build_pool_key_namespace() 生成 SHA-256 隔离命名空间 hisparse-ascendstore-v1:<digest>。',
      sourcePath: 'vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/hisparse/layout.py',
    },
  ]
}

/**
 * Pure deterministic model of AscendC `hisparse_resolve_residency` for a single request.
 * Models request-union protection across query rows and LRU eviction of oldest unprotected Hot slots.
 */
export function simulateResidencyStep(input: ResidencySimInput): ResidencySimResult {
  const residentSet = new Set(input.residentTokens)

  // Step 1: deduplicated union across all query rows of the request
  const unionTokens: number[] = []
  const unionSet = new Set<number>()
  for (const row of input.queryTopK) {
    for (const tok of row) {
      if (!unionSet.has(tok)) {
        unionSet.add(tok)
        unionTokens.push(tok)
      }
    }
  }

  // Step 2: protect any Hot slot currently holding a union token (cannot be evicted!)
  const protectedHotSlots: number[] = []
  const hotTokenToSlot = new Map<number, number>()
  input.initialHotSlots.forEach((tok, idx) => {
    if (tok !== null) {
      hotTokenToSlot.set(tok, idx)
      if (unionSet.has(tok) && !residentSet.has(tok)) {
        protectedHotSlots.push(idx)
      }
    }
  })
  const protectedSet = new Set(protectedHotSlots)

  // Pick free slots first, then oldest (highest index) unprotected LRU slots
  const emptyCandidates: number[] = []
  const lruCandidates: number[] = []
  for (let idx = input.initialHotSlots.length - 1; idx >= 0; idx--) {
    if (input.initialHotSlots[idx] === null) {
      emptyCandidates.push(idx)
    } else if (!protectedSet.has(idx)) {
      lruCandidates.push(idx)
    }
  }
  const victimQueue = [...emptyCandidates, ...lruCandidates]

  // Step 3: resolve every union token
  const finalHotSlots = input.initialHotSlots.slice()
  const resolutions: TokenResolution[] = []
  const compactSwapList: { hostRow: number; hotSlot: number; evictedToken: number | null }[] = []

  let residentHits = 0
  let hotHits = 0
  let hostMisses = 0
  let overflowCount = 0

  for (const tok of unionTokens) {
    if (residentSet.has(tok)) {
      residentHits++
      const resIdx = input.residentTokens.indexOf(tok)
      resolutions.push({
        token: tok,
        status: 'resident_hit',
        locationLabel: `Res[${resIdx}]`,
        evictedToken: null,
      })
    } else if (hotTokenToSlot.has(tok)) {
      hotHits++
      const slot = hotTokenToSlot.get(tok)!
      resolutions.push({
        token: tok,
        status: 'hot_hit',
        locationLabel: `Hot[${slot}]`,
        evictedToken: null,
      })
    } else {
      hostMisses++
      const victim = victimQueue.shift()
      if (victim === undefined) {
        overflowCount++
        resolutions.push({
          token: tok,
          status: 'host_miss',
          locationLabel: 'Hot 已满',
          evictedToken: null,
        })
      } else {
        const evictedToken = finalHotSlots[victim]
        finalHotSlots[victim] = tok
        compactSwapList.push({ hostRow: tok, hotSlot: victim, evictedToken })
        resolutions.push({
          token: tok,
          status: 'host_miss',
          locationLabel: `Host→Hot[${victim}]`,
          evictedToken,
        })
      }
    }
  }

  return {
    unionTokens,
    protectedHotSlots,
    resolutions,
    compactSwapList,
    finalHotSlots,
    hitStats: {
      residentHits,
      hotHits,
      hostMisses,
      totalUnique: unionTokens.length,
    },
    overflowCount,
  }
}
