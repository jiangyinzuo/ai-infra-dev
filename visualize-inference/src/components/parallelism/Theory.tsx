import { MathFormula, tex } from '../common/MathFormula.tsx'

export function Theory({ mla }: { mla:boolean }) {
  return <details id="attention-theory">
  <summary>查看单头 Attention 公式与矩阵吸收推导</summary>
  <div className="equation"><MathFormula expression={tex`S = \frac{QK^\top}{\sqrt{d_k}} + M,\qquad A = \operatorname{softmax}_{\rm row}(S),\qquad O = AV`}/></div>
  <p>上式只看一个 Q 头，d<sub>k</sub> 是单头 Q/K 的维度。M 是因果掩码，未来位置加 −∞，可见位置加 0。每一行只在可见的 K 上归一化。各 TP rank 分别进行输出投影，局部结果相加等价于拼接所有 Q 头的输出后再乘 W<sub>O</sub>。</p>
  <div id="mla-attention" hidden={!mla}>
    <h3>共同输入　W<sub>KVA</sub> 生成 KVCache 的两部分输入</h3>
    <p><code>W_KVA</code> 对应 <code>kv_a_proj_with_mqa</code>。本图的低秩 Q 路径把它与 W<sub>QA</sub> 合在 <code>fused_qkv_a_proj</code> 中，每张卡都持有完整的 A 投影。</p>
    <div className="equation"><MathFormula expression={tex`[\hat C \mid \hat K_R] = X W_{KVA},\qquad C = \operatorname{RMSNorm}(\hat C),\qquad K_R = \operatorname{RoPE}(\hat K_R)`}/></div>
    <p>KVCache 按位置保存 <b className="cache">C 和 K<sub>R</sub></b>，所有 Q 头共享。下标 N 表示 NoPE，R 表示已应用 RoPE。矩阵吸收只涉及 Q<sub>N</sub> 和 K<sub>N</sub>。吸收前后均使用原始单头维度 d<sub>k</sub> = d<sub>N</sub> + d<sub>R</sub>。</p>
    <div className="paths">
      <div>
        <h3>Prefill　用 W<sub>KVB</sub> 展开 K 和 V</h3>
        <p><code>W_KVB</code> 对应 <code>kv_b_proj</code>。每个 Q 头的输出列依次包含 K<sub>N</sub> 和 V 的投影。</p>
        <div className="equation"><MathFormula expression={tex`W_{KVB}^{(h)} = [W_{UK}^{(h)} \mid W_{UV}^{(h)}]`}/></div>
        <p>以下省略 Q 头编号 h。先按本地 Q 头展开，再用 K<sub>N</sub> 和 K<sub>R</sub> 一起打分。</p>
        <div className="equation"><MathFormula expression={tex`K_N = C W_{UK},\qquad V = C W_{UV}`}/></div>
        <div className="equation"><MathFormula expression={tex`S = \frac{Q_N K_N^\top + Q_R K_R^\top}{\sqrt{d_k}} + M`}/></div>
        <div className="equation"><MathFormula expression={tex`O = A V`}/></div>
      </div>
      <div>
        <h3>Decode　将 K 投影移到 Q 侧，延后 V 投影</h3>
        <p>加载权重后，Ascend 按头拆分 <code>kv_b_proj</code>。<code>W_UK_T</code>（UKT）是 W<sub>UK</sub> 的转置，先作用于 Q<sub>N</sub>。</p>
        <div className="equation"><MathFormula expression={tex`\widetilde Q = Q_N W_{UK}^{\top}`}/></div>
        <p>直接用 KVCache 中的 C 打分并加权。<code>W_UV</code>（UV）把加权后的压缩向量映射到每个 Q 头的 V 空间。</p>
        <div className="equation"><MathFormula expression={tex`Q_N (C W_{UK})^\top = \widetilde Q C^\top`}/></div>
        <div className="equation"><MathFormula expression={tex`S = \frac{\widetilde Q C^\top + Q_R K_R^\top}{\sqrt{d_k}} + M`}/></div>
        <div className="equation"><MathFormula expression={tex`Z = A C,\qquad O = Z W_{UV}`}/></div>
      </div>
    </div>
    <p>两条路径的打分和缩放相同。由矩阵乘法结合律，A(CW<sub>UV</sub>) = (AC)W<sub>UV</sub>，所以 Decode 可以省去逐头展开历史 K/V。当前实现仍分别执行 Q 变换、V 升维和输出投影。</p>
    <details>
      <summary>查看 Ascend 拆分后的权重形状和源码位置</summary>
      <p>这里展示标准缩放。模型启用 YaRN 等额外缩放时，系数以模型配置为准，Prefill 和 Decode 使用同一系数。</p>
      <p>设本地 Q 头数为 H，压缩维度为 L，K<sub>N</sub> 维度为 d<sub>N</sub>，V 维度为 d<sub>V</sub>。按 Y = XW 记号，本地 <code>kv_b_proj</code> 重排为 [L, H, d<sub>N</sub> + d<sub>V</sub>]，沿最后一维拆分。<code>W_UK_T</code> 为 [H, d<sub>N</sub>, L]，<code>W_UV</code> 为 [H, L, d<sub>V</sub>]。图中按第一维拆开，每个 Q 头对应一个独立的二维矩阵。</p>
      <p>对应 <code>mla_v1.py</code> 中的 <code>process_weights_after_loading</code>、<code>mla_preprocess_prefill</code>、<code>_q_proj_and_k_up_proj</code> 和 <code>_v_up_proj_batch_major</code>。这里只画常规稠密 MLA 路径，关闭 DCP 的 Q 权重复制。融合算子、量化和设备存储格式可能改变物理排布。</p>
    </details>
  </div>
  </details>
}
