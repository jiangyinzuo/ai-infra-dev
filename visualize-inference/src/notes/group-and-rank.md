---
title: 并行策略中的group和rank
---

Group：通信组，需要一起做集合通信、或共同拼出完整结果/完整 KVCache的几张卡划成一个小组。

Rank：组内序号`[0，xp_size)`，在这个组里排第几、负责哪一块。

1. 同 dcp_group、不同 dcp_rank：存的 KV 互补，合起来才是完整上下文，Decode 时要在组内通信合并。
2. 不同 dcp_group、同 dcp_rank：存的 KV 完全相同（都是 @dcp:0）
  - 池化写入时，只需按 dcp_group 选其中一张卡去重写入。

| 通信组 | 是否占独立物理轴 | 组内卡数（`world_size`） | 组个数（全局） |
|---|---|---|---|
| `tp_group` | 是（`TP`） | `tp_size` | `dp_size × pp_size × pcp_size` |
| `pcp_group` | 是（`PCP`） | `pcp_size` | `dp_size × pp_size × tp_size` |
| `dcp_group` | 否（复用 `PCP × TP`） | `dcp_size` | `dp_size × pp_size × (tp_size × pcp_size) / dcp_size` |
| `pp_group` | 是（`PP`） | `pp_size` | `dp_size × pcp_size × tp_size` |
| `dp_group` | 是（`DP`） | `dp_size` | `pp_size × pcp_size × tp_size` |
| `ep_group`（MoE） | 否（复用 `DP × PCP × TP`） | `dp_size × pcp_size × tp_size` | `pp_size` |

## 本质：Transformer推理只有 4 个正交计算维

`Batch (B) × Layer (L) × Sequence (S) × Head (H)`

对应总卡数=DP × PP × PCP × TP

所以，DP / PP / PCP / TP的通信组数量等于其它3个size相乘。

- 外层两轴（粗粒度，跨节点）：DP 切 Batch，PP 切 Layer
- 内层两轴（细粒度，单层单算子内）：PCP 切 Sequence，TP 切 Head

### SP和PCP的异同

同样是切序列S。
SP涉及的算子是Residual、RMSNorm，这些在Attention和MLP之外的算子；PCP涉及Attention算子的切分。
SP复用了TP group，不增加卡数；PCP是独立物理轴（增加总卡数）。

### TP和PCP的对偶性

对 $X * W$，TP切 $W$ 的列，PCP切 $X$ 的行。

> 矩阵乘法中，缩并（Contraction）维指的是乘法做完后，被消掉的维度。即求和规约的维度。

- 输入投影 $Q = X * W_Q,\; K = X * W_K,\; V = X * W_V$，缩并维是输入隐藏维 $d_{\text{model}}$（$X$ 的列 × $W$ 的行）
  - DP沿自由维 B 切分，0 通信
  - PP沿自由维 L 切分，0 通信（仅跨 PP stage 边界有层间 Send / Recv）
  - PCP沿自由维 S（$X$ 的行）切分，0 通信
  - TP沿自由维 H（$W$ 的列）切分，未切缩并维，0 通信（开启 SP 时需先 TP AllGather X 恢复完整行）
  - DCP不切输入投影，0 通信（但随后写 KVCache 若 PCP > 1 需 PCP AllGather KV 再按 dcp_rank 落盘）
- Attention算子的缩并维是S（沿着历史 token 位置 $j$ 求和归约）
  - DP沿着自由维B切分，0通信
  - PP沿着自由维L切分，0通信
  - PCP沿着缩并维S切分，PCP AllGather KV
  - TP沿着自由维H切分，0通信
  - DCP沿缩并维 $S_{\text{kv}}$（历史 KVCache）切分
    - Prefill（MLA + PCP > 1）：DCP AllGather 临时汇集完整前缀 KVCache
    - Decode：各 dcp_rank 算局部 $[Z_s, \ell_s]$；若 DCP > PCP 需先 TP/DCP AllGather Q + AllToAll 按头交换局部结果，再沿pcp_group 做 PCP AllGather + LSE 加权合并
- 输出投影 $Y = O * W_O$ 的缩并维是 $H * d_v$
  - DP沿着自由维B切分，0通信
  - PP沿着自由维L切分，0通信
  - PCP沿自由维 S（$O$ 的行）切分，0 通信
  - TP沿缩并维 H（$O$ 的列 / $W_O$ 的行）切分 → TP AllReduce（开启 SP 时为 TP ReduceScatter，求和同时沿 S 切回各 tp_rank）
  - DCP：0 通信（Attention 合并后每卡已拿回本地 Q 头的完整 $O$）
- Dense MLP（如 SwiGLU：$Y = (\operatorname{SiLU}(XW_{\text{gate}}) \odot XW_{\text{up}})W_{\text{down}}$）
  - 升维 $W_{\text{gate}}$，$W_{\text{up}}$（缩并维：$d_{\text{model}}$）
    - DP / PP / PCP：沿自由维 B/L/S 切分，0 通信
    - TP：沿自由维中间通道 $d_{\text{ffn}}$（权重列）切分，0 通信（开启 SP 时需先 TP AllGather X）
    - DCP：不参与，0 通信
  - 降维 $W_{\text{down}}$（缩并维：中间通道 $d_{\text{ffn}}$）
    - DP / PP / PCP：沿自由维 B/L/S 切分，0 通信
    - TP：沿缩并维 $d_{\text{ffn}}$（权重行）切分 → TP AllReduce（开启 SP 时为 TP ReduceScatter）
    - DCP：不参与，0 通信
- MoE MLP（$Y_i = \sum_{e \in \operatorname{TopK}(i)} g_{i,e}\,\operatorname{FFN}_e(X_i)$）
  - 缩并维：除每个 Expert 内部同 Dense MLP（$d_{\text{model}}$、$d_{\text{moe}}$）外，多了一个 Expert 路由汇总维 E（同一 token 命中的 Top-K 个 Expert 输出需按 $g_{i,e}$ 加权求和）
    - PP：沿自由维 L 切分，0 通信（层间边界 Send / Recv）
    - DCP：不参与，0 通信
    - 不开 EP（走 MoE-TP，每个 Expert 切 $d_{\text{moe}}$）：
      - DP / PCP：沿自由维 B/S 切分，0 通信
      - TP：同 Dense MLP，$W_{\text{down}}$ 沿缩并维 $d_{\text{moe}}$ 切分 → TP AllReduce（SP 下 TP ReduceScatter）
    - 开启 EP（ep_group 复用 DP × PCP × TP，按 Expert 维 E 切分）：
      - 因为路由缩并维 E 跨卡切分（单个 token 选中的 Top-K 个 Expert 分布在不同卡上），需两次跨 ep_group 通信：
        1. Dispatch：EP AllToAll（或 AllGather），把 token 发给目标 Expert 所在卡
        2. Combine：EP AllToAll（或 ReduceScatter），收回各 Expert 输出并沿 E 维做 Top-K 加权求和
      - （注：每个 Expert 内部通常不切 TP，即 ETP = 1；若同时启用 ETP > 1 切分 $d_{\text{moe}}$，则在 Expert 内再叠加 ETP AllReduce）

einsum写法（实际工程中bs可能会展平为num_tokens，做continous batching）

```python
Y = torch.einsum("bshd,hdm->bsm", O, W_O)
```

## DCP 必须在“持有相同 KV 头”的副本卡之间切 token

kv_heads >= 2，TP = 2时，每张卡拿到不同的KV，没有冗余副本，无法切token！

## MLA结构，开启PCP+DCP后，TP开启的意义在哪

PCP / DCP 只切「序列（Token 轴）」、完全不切模型权重和通道计算；在 MLA 模型里开 TP，核心是为了切分【模型权重显存】和【128 个 Q Head / MLP / LM Head 的矩阵计算延迟】，然后再借 DCP 把 TP 带来的 KV 冗余顺手也切掉。

## 如果只开PCP，不开DCP，会导致每张卡最终都要保存100%完整KVCache，这就是PCP通常和DCP一块开的原因

虽然 Prefill 的算力和激活被均摊到了 PCP 张卡上，但每张卡最终都要保存100% 完整的 KVCache（MLA 下如果还有 TP，甚至全网格存了 TP × PCP 份完全一样的 KVCache）
