/**
 * Single source of truth for verified production LLM layer topologies & Indexer row geometries
 * grounded in vLLM / vLLM-Ascend configs and unit tests.
 */

export const INDEX_HEAD_DIM = 128
export const INDEXER_FP8_ROW_BYTES = 132 // index_head_dim × 1 B (FP8 Key) + 4 B (FP32 scale)
export const INDEXER_BF16_ROW_BYTES = 256 // index_head_dim × 2 B (BF16 Key, scale_dim = 0)
export const CSA2_MXFP4_IDX_ROW_BYTES = 68 // index_head_dim / 2 B (MXFP4 Key) + (index_head_dim / 32) × 1 B (UE8M0 scale)

/** Ground-truth production model layer counts verified from vLLM / vLLM-Ascend configs & tests. */
export const QWEN3_8B_LAYERS = 36 // Pure GQA dense: 36 FullAttention layers, 32 Q heads, 8 KV heads, head_dim=128
export const QWEN3_8B_KV_HEADS = 8
export const QWEN3_8B_HEAD_DIM = 128
export const DEEPSEEK_V32_LAYERS = 61
export const GLM53_LAYERS = 78
export const GLM53_FLASH_TOTAL_LAYERS = 45 // 3:1 hybrid: 11 Sparse MLA + KPool (layer % 4 === 3) + 34 KDA linear
export const GLM53_FLASH_KPOOL_LAYERS = 11
export const GLM53_FLASH_KDA_LAYERS = GLM53_FLASH_TOTAL_LAYERS - GLM53_FLASH_KPOOL_LAYERS
export const KIMI_K31_DSA_LAYERS = 24 // 3:1 hybrid: 24 Sparse MLA (C8 RoPE) + 24 C8 Indexer + 69 KDA linear
export const KIMI_K31_KDA_LAYERS = 69
export const KIMI_K31_KDA_HEADS = 96
export const DEEPSEEK_V4_FLASH_TOTAL_LAYERS = 40 // [0, 1] pure SWA + 19 C4 (QLI) + 19 C128
export const DEEPSEEK_V41_FLASH_TOTAL_LAYERS = 40 // [0, 1] pure SWA + [2,8,14,20] kv_source + [24,28,32,36] QSLI
export const DEEPSEEK_V4_SLIDING_WINDOW = 128

/** Real GLM-5.2 / GLM-5.3 IndexShare schedule (vllm_ascend/utils.py:should_reuse_topk). */
export const GLM_INDEX_TOPK_FREQ = 4
export const GLM_INDEX_SKIP_TOPK_OFFSET = 2

export function glmShouldReuseTopK(
  layerId: number,
  freq = GLM_INDEX_TOPK_FREQ,
  offset = GLM_INDEX_SKIP_TOPK_OFFSET,
): boolean {
  return Math.max(layerId - offset + 1, 0) % freq !== 0
}

export function glmIndexLeaderLayerIds(
  totalLayers: number,
  freq = GLM_INDEX_TOPK_FREQ,
  offset = GLM_INDEX_SKIP_TOPK_OFFSET,
): number[] {
  const n = Math.max(1, totalLayers)
  const ids: number[] = []
  for (let layerId = 0; layerId < n; layerId++) {
    if (!glmShouldReuseTopK(layerId, freq, offset)) ids.push(layerId)
  }
  return ids
}

export const GLM53_INDEXER_LAYERS = glmIndexLeaderLayerIds(GLM53_LAYERS).length

/** Real GLM-5.3-Flash 3:1 hybrid topology (layer % 4 === 3). */
export function glm53FlashKPoolLayerIds(totalLayers = GLM53_FLASH_TOTAL_LAYERS): number[] {
  const ids: number[] = []
  for (let i = 0; i < totalLayers; i++) {
    if (i % 4 === 3) ids.push(i)
  }
  return ids
}

/** Real DeepSeek-V4-Flash 40-layer topology ([0, 1] pure SWA + alternating C4 QLI & C128). */
export interface DeepseekV4FlashTopology {
  pureSwaLayerIds: number[]
  c4QliLayerIds: number[]
  c128LayerIds: number[]
}

export function deepseekV4FlashTopology(totalLayers = DEEPSEEK_V4_FLASH_TOTAL_LAYERS): DeepseekV4FlashTopology {
  const pureSwaLayerIds: number[] = []
  const c4QliLayerIds: number[] = []
  const c128LayerIds: number[] = []
  for (let i = 0; i < totalLayers; i++) {
    if (i < 2) pureSwaLayerIds.push(i)
    else if (i % 2 === 0) c4QliLayerIds.push(i)
    else c128LayerIds.push(i)
  }
  return { pureSwaLayerIds, c4QliLayerIds, c128LayerIds }
}

/** Real DeepSeek-V4.1-Flash topology rule (vllm/tests/models/test_deepseek_v41_pipeline.py:flash_sharing_config). */
export const DSV41_FLASH_PURE_SWA_LAYERS = 2
export const DSV41_FLASH_QLI_GROUP_STRIDE = 6
export const DSV41_FLASH_QSLI_GROUP_STRIDE = 4

export interface DeepseekV41FlashTopology {
  pureSwaLayerIds: number[]
  kvSourceLayerIds: number[]
  qsliLayerIds: number[]
  indexSourceLayerIds: number[]
  candidateSourceLayer: number | null
}

export function deepseekV41FlashTopology(totalLayers = DEEPSEEK_V41_FLASH_TOTAL_LAYERS): DeepseekV41FlashTopology {
  const n = Math.max(1, Math.round(totalLayers))
  if (n <= DSV41_FLASH_PURE_SWA_LAYERS) {
    return {
      pureSwaLayerIds: Array.from({ length: n }, (_, i) => i),
      kvSourceLayerIds: [],
      qsliLayerIds: [],
      indexSourceLayerIds: [],
      candidateSourceLayer: null,
    }
  }
  const pureSwaLayerIds = Array.from({ length: DSV41_FLASH_PURE_SWA_LAYERS }, (_, i) => i)
  const start = DSV41_FLASH_PURE_SWA_LAYERS
  const halfLong = Math.floor((n - start) / 2)
  const numPreGroups = Math.floor(halfLong / DSV41_FLASH_QLI_GROUP_STRIDE)

  const kvSourceLayerIds: number[] = []
  for (let g = 0; g <= numPreGroups; g++) {
    const id = start + g * DSV41_FLASH_QLI_GROUP_STRIDE
    if (id < n) kvSourceLayerIds.push(id)
  }

  const lastKvSource = kvSourceLayerIds[kvSourceLayerIds.length - 1]
  const qsliLayerIds: number[] = []
  for (let id = lastKvSource + DSV41_FLASH_QSLI_GROUP_STRIDE; id < n; id += DSV41_FLASH_QSLI_GROUP_STRIDE) {
    qsliLayerIds.push(id)
  }

  return {
    pureSwaLayerIds,
    kvSourceLayerIds,
    qsliLayerIds,
    indexSourceLayerIds: [...kvSourceLayerIds, ...qsliLayerIds],
    candidateSourceLayer: qsliLayerIds.length > 0 ? lastKvSource : null,
  }
}
