import { spSize, type Stage, type Rank } from '../../core/layout.ts'
import { tokenRows } from './attention.ts'

// vLLM DeepseekV2DecoderLayer.forward，连续两个使用 SP 的 MoE 层。
// 先取本 pcp_rank 的 token（保留首尾配对顺序），再在 tp_group 内连续等分。
// 单请求逻辑模型只补齐 TP 对齐所需的行，null 表示填充，不对应 KVCache 槽位。
export function sequenceLayout(stage: Stage, rank: Rank, decode: boolean) {
  const tokens = tokenRows(stage, rank, decode)
    .flatMap(([lo, hi]) => Array.from({ length: hi - lo }, (_, i) => lo + i))
  const { tp } = stage
  const size = spSize(stage.sp,tp)
  const width = Math.ceil(tokens.length / size)
  const shards = Array.from({ length: tp }, (_, t) => {
    // 未开启 SP 时，每个 TP rank 都持有本 PCP 行的全部 token。
    const start = stage.sp ? t * width : 0
    const rows = Array.from({ length: width }, (_, i): number | null => tokens[start + i] ?? null)
    return { id: rank.p * tp + t, start, rows, valid: tokens.slice(start, start + width) }
  })
  return { tokens, width, padding: size * width - tokens.length, shards, local: shards[rank.t] }
}
