# DeepSeek-V4.1-Flash：layer 結構與流程圖

三個 config 決定一層跑什麼：

| axis | config | 效果 |
|---|---|---|
| encoder / decoder | 固定切半（`L/2 = 20`） | layer 0-19 是 causal encoder，layer 20-39 是 decoder；decoder 的 global KV 從 layer 20 的輸入（= encoder 輸出 `H_20`）投影 |
| 壓縮比 | `compress_ratios[i]` | 0 = 只有 SWA；2 = main KV 每 2 token 壓成 1 個；1 = 每 token 一個 entry |
| CSA2 模式 | `kv_source_layer_ids`、`index_source_layer_ids` | 兩者都有 → **Full**；只在 index source → **Reindex**；都不在 → **Reuse** |

Reference 實作裡的判斷（`inference/model.py`，`Attention.__init__`）：
`is_kv_source = layer_id in kv_source_layers` 會建 `Compressor`，
`is_index_source = layer_id in index_source_layers` 會建 `Indexer`；`Indexer.owns_k = layer_id in kv_source_layers`
決定這層是否自己產生 index K。非 source 的層從 `SharedAttentionRuntime`（`compress_kv`、`index_k`、
`topk_idxs`、`candidates`）讀上一個 source 寫好的東西。

## 全模型骨架

```mermaid
flowchart TD
    IN["input_ids"] --> EMB["embed 129280 x 5120"]
    IMG["image"] --> VIT["DeepSeek-ViT<br/>32 blocks, hidden 1024, patch 14, 2D-RoPE<br/>3x3 pixel-unshuffle + 2-layer MLP -> 5120"]
    VIT -.->|"取代 image token 的 embedding"| EMB
    IN --> HASH["Engram hash<br/>compressed vocab 99092<br/>2/3/4-gram x 8 head -> 24 個 row id"]
    EMB --> EXP["hc expand: 複製成 4 條 stream<br/>[s,5120] -> [s,4,5120]<br/>pre_mix = one-hot(stream 0)"]

    subgraph ENC["Causal encoder（layer 0-19）"]
        L0["layer 0: SWA + MoE"]
        E1["Engram #0"] --> L1["layer 1: SWA + MoE"]
        G1["layer 2: CSA2(2, Full)<br/>layer 3-7: CSA2(2, Reuse)"]
        G2["layer 8: CSA2(2, Full)<br/>layer 9-13: CSA2(2, Reuse)"]
        E2["Engram #1"] --> G3["layer 14: CSA2(2, Full)<br/>layer 15-19: CSA2(2, Reuse)"]
        L0 --> E1
        L1 --> G1 --> G2 --> E2
    end

    subgraph DEC["Decoder（layer 20-39）"]
        D0["layer 20: CSA2(1, Full)<br/>從 H_20 投影 decoder global KV + index K<br/>建 candidate pool (2048 blocks x 8)"]
        D1["layer 21-23: Reuse"]
        D2["layer 24: Reindex, 25-27: Reuse"]
        D3["layer 28: Reindex, 29-31: Reuse"]
        D4["layer 32: Reindex, 33-35: Reuse"]
        D5["layer 36: Reindex, 37-39: Reuse"]
        D0 --> D1 --> D2 --> D3 --> D4 --> D5
    end

    EXP --> L0
    HASH -.-> E1
    HASH -.-> E2
    G3 -->|"H_20（encoder 輸出）"| D0
    D5 --> CON["hc_pre(最後的 pre_mix): 4 條 -> 1 條"]
    CON --> NRM["RMSNorm"] --> HEAD["lm_head 5120 x 129280"]
    D5 -.->|"layer 37/38/39 的 attention 輸入<br/>(4 條 stream 平均)"| DSP["DSpark draft<br/>3 stages, SWA + 128-expert MoE<br/>一次猜 5 個 token"]

    classDef swa fill:#e3f0ff,stroke:#3366cc,color:#000
    classDef full fill:#ffe8cc,stroke:#cc7000,color:#000
    classDef eng fill:#e6ffe6,stroke:#2d862d,color:#000
    classDef hc fill:#f0e6ff,stroke:#7733cc,color:#000
    class L0,L1 swa
    class G1,G2,G3,D0,D1,D2,D3,D4,D5 full
    class E1,E2,HASH eng
    class EXP,CON hc
```

每一層之間傳的是 `[s, 4, 5120]`（4 條 mHC stream）。最後一層之後才用最後一個 sublayer 產生的
`pre_mix` 把 4 條收成 1 條，不是平均（GLM-5.3 的 `hc_contract` 是平均）。

## Prefill 與 decode 走哪些層（CED）

decoder 的 global KV 是 layer 20 從 `H_20` 投影的，跟 decoder 後面的 hidden state 無關；
decoder 每層唯一「自己的」狀態是 128-token 的 SWA KV。所以 prompt 不必整段跑完 decoder：

```mermaid
flowchart LR
    subgraph PF["Prefill（prompt 長度 N）"]
        P1["encoder layer 0-19<br/>全部 N 個 token<br/>寫 encoder SWA + c2 global KV"] --> P2["layer 20 compressor + index K<br/>全部 N 個 token<br/>寫 decoder global KV (c1)"]
        P2 --> P3["decoder layer 20-39<br/>只跑最後 n_win=128 個 token<br/>（Decoder SWA Bounded Replay）<br/>寫 decoder SWA + 算 logits"]
    end
    subgraph DC["Decode（每步 1 個 token，或 DSpark verify 6 個）"]
        Q1["layer 0-39 全部"] --> Q2["DSpark draft 3 stages"]
    end
    PF --> DC
```

| 階段 | 跑的層 | active 參數（推算） |
|---|---|---|
| prefill，每個 prompt token | encoder 20 層 + layer 20 的 KV/index-K 投影 | 20 × (7 × 35.4M + 126M) + embed ≈ **8.1B** |
| prefill，最後 128 個 token | 再加 decoder 20 層 | — |
| decode，每個 token | 40 層 + `lm_head` | 40 × (7 × 35.4M + 126M) + embed/head ≈ **16.3B** |

複雜度從 `O(N·L)` 降成 `O(N·L/2 + n_win·L/2)`。Decoder 的 SWA 是用最後 128 個 token 近似
重建的（只看 replay 段內的 SWA），官方說品質損失可忽略，並在 post-training 時模擬過同樣的 replay。

SGLang 對應：`--enable-decoder-swa-bounded-replay`（`DecoderReplayTail`，`deepseek_v4_replay_tail.py`）。
Encoder 那一側的 replay（prefix cache 命中 global KV、但 encoder SWA 不見了）是
`--enable-encoder-swa-bounded-replay`，AgentX 設定沒開。細節見 `serving-and-repro.md`。

## Type 1 — SWA-only + MoE（layer 0, 1）

```mermaid
flowchart TD
    IN["residual [s,4,5120]<br/>pre_mix (上一個 sublayer 給的)"] --> ENG{"layer 1?"}
    ENG -->|"是"| EG["Engram #0<br/>每條 stream 各自 gate 後加上 value"] --> MIX
    ENG -->|"否"| MIX["Mega-mHC (attn)<br/>hc_pre(x, pre_mix) + attn_norm<br/>同時從 x 算出 attn_pre / attn_post / attn_comb"]
    MIX --> Q["wq_a 5120->1280, q_norm<br/>wq_b 1280->64x512, RoPE(後 64 維)"]
    MIX --> KV["wkv 5120->512, kv_norm, RoPE<br/>FP8 量化 -> SWA ring (128)"]
    Q --> ATT["sparse attention<br/>只看 SWA 的 <=128 個位置 + attn_sink"]
    KV --> ATT
    ATT --> OUT["inverse RoPE(後 64 維)<br/>8 組 wo_a (4096->1024 each)<br/>wo_b 8192->5120"]
    OUT --> POST["hc_post: post x out + comb x residual"]
    POST --> MIX2["Mega-mHC (ffn)<br/>hc_pre(x, attn_pre) + ffn_norm<br/>算 ffn_pre / ffn_post / ffn_comb"]
    MIX2 --> MOE["MoE: sqrtsoftplus router, top-6 of 384<br/>+ 1 shared expert, SwiGLU clamp 10"]
    MOE --> POST2["hc_post -> residual [s,4,5120]<br/>ffn_pre 交給下一層的 attention"]

    classDef hc fill:#f0e6ff,stroke:#7733cc,color:#000
    classDef swa fill:#e3f0ff,stroke:#3366cc,color:#000
    classDef ffn fill:#fff2cc,stroke:#bf9000,color:#000
    classDef eng fill:#e6ffe6,stroke:#2d862d,color:#000
    class MIX,POST,MIX2,POST2 hc
    class Q,KV,ATT,OUT swa
    class MOE ffn
    class EG eng
```

SWA-only 層的 RoPE 用 `rope_theta=10000`、**不套 YaRN**；有壓縮的層用 `compress_rope_theta=160000`
加 YaRN（factor 16）。

## Type 2 — CSA2(2, Full)（layer 2, 8, 14）

這是 encoder 裡唯一產生 global KV 的層，各帶一組 5 層 Reuse。

```mermaid
flowchart TD
    IN["hc_pre + attn_norm -> x [s,5120]<br/>(layer 14 前先做 Engram #1)"] --> Q["Q: wq_a -> qr (1280) -> wq_b -> 64x512, RoPE"]
    IN --> SWA["SWA KV: wkv -> kv_norm -> RoPE -> FP8 -> ring 128"]
    IN --> CMP["Compressor (ratio 2)<br/>kv = wkv(x), score = wgate(x)（fp32）<br/>每 2 個 token: softmax(score) 加權和 -> RMSNorm<br/>-> latent 512（RoPE 前）"]
    CMP --> IK["index K: wk 512->128, k_norm, RoPE, FP4<br/>寫 indexer K cache（每 2 token 一個）"]
    CMP --> MKV["latent RoPE(後 64 維) -> FP4 (16 ch / E4M3 scale)<br/>寫 main KV cache c2（每 2 token 一個）"]
    Q --> IQ["indexer Q: wq_b(qr) 1280->32x128, RoPE, FP4<br/>weights = weights_proj(x) 5120->32"]
    IQ --> SC["score[t] = sum_h w_h * relu(q_h . k_t)<br/>causal mask -> top-512（依位置排序）"]
    IK --> SC
    SC --> ATT["sparse attention<br/>SWA 128 個 + 選中的 512 個 c2 entry<br/>+ attn_sink"]
    MKV --> ATT
    SWA --> ATT
    Q --> ATT
    ATT --> OUT["inverse RoPE -> grouped wo_a -> wo_b"]
    OUT --> FFN["hc_post -> Mega-mHC -> MoE -> hc_post"]

    classDef full fill:#ffe8cc,stroke:#cc7000,color:#000
    classDef swa fill:#e3f0ff,stroke:#3366cc,color:#000
    class CMP,IK,MKV,IQ,SC full
    class SWA swa
```

Compressor 和 indexer 讀的是 **RoPE 前** 的 latent，所以順序是：compressor → index K（自己套 RoPE）→
main KV 套 RoPE、量化、寫 cache。壓縮群組未滿（decode 時每 2 步才產生一個 entry）時，部分群組
暫存在 compressor state 裡。

## Type 3 — CSA2(2, Reuse)（layer 3-7, 9-13, 15-19）

```mermaid
flowchart TD
    IN["hc_pre + attn_norm -> x"] --> Q["Q: wq_a -> wq_b -> RoPE<br/>（自己的）"]
    IN --> SWA["SWA KV: wkv -> FP8 -> ring 128<br/>（自己的）"]
    SH["同組 Full 層寫好的<br/>c2 main KV + top-512 indices"] --> ATT
    Q --> ATT["sparse attention<br/>SWA 128 + 沿用的 512 個 entry"]
    SWA --> ATT
    ATT --> OUT["inverse RoPE -> wo_a -> wo_b -> hc_post -> MoE"]

    classDef reuse fill:#f2f2f2,stroke:#666,color:#000
    class SH reuse
```

沒有 compressor、沒有 indexer、不寫 global KV；attention 部分只剩 Q 投影、SWA KV、sparse attention
和輸出投影。它是 40 層裡最多的一種（encoder 15 層 + decoder 15 層）。

## Type 4 — CSA2(1, Full)（layer 20，decoder 第一層）

```mermaid
flowchart TD
    H20["layer 20 的輸入 = encoder 輸出 H_20<br/>hc_pre + attn_norm -> x"] --> CMP["Compressor (ratio 1)<br/>wkv 5120->512（bf16）-> RMSNorm<br/>每個 token 一個 latent，不 pooling"]
    CMP --> IK["index K: wk -> k_norm -> RoPE -> FP4<br/>c1 indexer cache（每 token 一個）"]
    CMP --> MKV["RoPE -> FP4 -> c1 main KV cache<br/>decoder 20 層共用"]
    H20 --> IQ["indexer Q + weights"]
    IQ --> SC["掃全部可見位置的 score"]
    IK --> SC
    SC --> TOP["top-512 給自己（和 21-23 Reuse）"]
    SC --> CAND["blockwise 候選：每 8 個位置一個 block<br/>block 分數 = max；最新的 block 一定保留<br/>選 2048 個 block = 16384 個候選位置"]
    TOP --> ATT["sparse attention: SWA 128 + 512 個 c1 entry"]
    MKV --> ATT
    CAND -.->|"candidate mask"| RE["layer 24/28/32/36 (Reindex)"]

    classDef full fill:#ffe8cc,stroke:#cc7000,color:#000
    class CMP,IK,MKV,IQ,SC,TOP,CAND full
```

prefill 時，layer 20 的 compressor 和 index K 要對 **全部** prompt token 算，因為 decoder 的 global
KV 就是它；layer 20 自己的 attention 和 MoE 只跑 replay 的最後 128 個 token。

## Type 5 — CSA2(1, Reindex)（layer 24, 28, 32, 36）

```mermaid
flowchart TD
    IN["hc_pre + attn_norm -> x"] --> Q["Q + indexer Q（自己的 wq_b / weights_proj）"]
    IN --> SWA["自己的 SWA KV"]
    IK["layer 20 的 c1 index K"] --> SC["只對 candidate pool 裡的位置算 score<br/>（其他位置 mask 成 -inf）"]
    CAND["layer 20 的 16384 個候選"] --> SC
    Q --> SC
    SC --> TOP["新的 top-512<br/>交給後面 3 層 Reuse"]
    TOP --> ATT["sparse attention: SWA 128 + 512 個 c1 entry"]
    MKV["layer 20 的 c1 main KV"] --> ATT
    SWA --> ATT
```

權重上，Reindex 層只有 `attn.indexer.wq_b` 和 `attn.indexer.weights_proj`，沒有 `indexer.wk`、
`k_norm`，也沒有 `compressor`。

## Type 6 — CSA2(1, Reuse)（decoder 其餘 15 層）

和 type 3 相同，只是沿用的是 layer 20 的 c1 main KV，以及最近一個 Full / Reindex 層（20、24、28、
32 或 36）選出的 top-512。

## 權重名稱對照（checkpoint `model.safetensors.index.json`）

| 權重 | layer 0, 3, 21（SWA / Reuse） | layer 1 | layer 2（Full, r=2） | layer 20（Full, r=1） | layer 24（Reindex） |
|---|---|---|---|---|---|
| `attn.{wq_a,q_norm,wq_b,wkv,kv_norm,wo_a,wo_b,attn_sink}` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `attn.compressor.{wkv,norm}` | | | ✓ | ✓ | |
| `attn.compressor.wgate` | | | ✓ | | |
| `attn.indexer.{wq_b,weights_proj}` | | | ✓ | ✓ | ✓ |
| `attn.indexer.{wk,k_norm}` | | | ✓ | ✓ | |
| `engram.{embed,wkv,q_weight,k_weight}` | | ✓（和 layer 14） | | | |
| `ffn.{gate.weight,gate.bias,gate.bias_vl,experts.N,shared_experts}` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `hc_{attn,ffn}_{fn,base,scale}` | ✓ | ✓ | ✓ | ✓ | ✓ |

DSpark 存在 `mtp.0` - `mtp.2`：`mtp.0` 多了 `main_proj` / `main_norm`；`mtp.2` 多了 `norm`、
`markov_head.{embed,head}`、`confidence_head.proj`。三個 stage 都沒有 compressor / indexer。

## 參數量拆解（驗證 552B / 196B / 8B / 16B）

hidden = 5120，expert intermediate = 2304，一個 expert = 3 × 5120 × 2304 = 35.4M。

| 部位 | 計算 | 參數量 |
|---|---|---|
| Routed experts | 384 × 35.4M × 40 | ≈ 543.6 B |
| Shared expert | 35.4M × 40 | ≈ 1.42 B |
| Attention 主體 | (`wq_a` 6.6M + `wq_b` 41.9M + `wkv` 2.6M + `wo_a` 33.6M + `wo_b` 41.9M) ≈ 126.6M × 40 | ≈ 5.06 B |
| Compressor + indexer | 4 個 compressor + 8 個 indexer（`wq_b` 5.2M） | ≈ 0.06 B |
| Router | 384 × 5120 × 40 | ≈ 0.08 B |
| mHC（`hc_*_fn` = 24 × 20480，每層兩份） | 0.49M × 2 × 40 | ≈ 0.04 B |
| embed + lm_head | 2 × 129280 × 5120 | ≈ 1.32 B |
| **Backbone 合計** | | **≈ 551.6 B（官方 552B）** |
| Engram 表 | 384.0M + 384.0M row × 256 | ≈ 196.6 B（官方 196B） |
| Engram `wkv` | 2 × 6144 × 25600 | ≈ 0.31 B |
| DSpark（3 stage，128 experts） | 3 × (128 + 1) × 35.4M + attention 3 × 126.6M + `main_proj` 78.6M + Markov head 66M | ≈ 14.2 B |

Active per token：

- decode：(6 routed + 1 shared) × 35.4M × 40 = 9.91B，加上 attention 5.06B、embed/head 1.32B，
  共 **≈ 16.3B**。
- prefill：只有 encoder 20 層，(7 × 35.4M + 126.6M) × 20 ≈ 7.49B，加上 embedding 0.66B，共
  **≈ 8.1B**。

MI355X TP2 / EP2 時，server log 每個 rank 的權重：main model `mem usage=150.59 GB`、DSpark draft
`mem usage=4.14 GB`。

## 與 DeepSeek-V4 / GLM-5.3-Flash 對照

| 項目 | DeepSeek-V4（Flash） | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
|---|---|---|---|
| 層數 / hidden | — / — | 40 / 5120 | 45（+1 MTP）/ 4096 |
| 整體結構 | 一般 decoder | **CED**：20 encoder + 20 decoder | 一般 decoder |
| Global attention | CSA + HCA 混合（c4 / c128） | **純 CSA2**，壓縮比 2（encoder）與 1（decoder） | 11 層 MLA/DSA + 34 層 KDA linear attention |
| SWA | 每層 | 每層（128） | 無 |
| 跨層共用 | 無 | main KV、index K、top-k 都跨層共用 | 無（每層各自算 indexer） |
| Indexer | 每個 CSA 層 | 8 層；decoder 用 hierarchical candidate pool | 11 層，k-pool 4 |
| Main KV 精度 | FP8 | **FP4**（E2M1 + E4M3/16ch），SWA 仍 FP8 | FP8 |
| 每 token global KV | ≈ 4 × 890 B | **890 B**（官方，FP4） | — |
| Residual | mHC（4-kernel） | **Single-Pass mHC**（Mega-mHC 單 kernel） | mHC（`hc_pre` / `hc_post`） |
| 最後收 stream | — | 用最後的 `pre_mix` 加權 | `hc_contract` 平均 |
| Experts | — | 384 routed top-6 + 1 shared，全部 40 層都是 MoE | 288 routed top-8 + 1 shared，前 3 層 dense |
| Router | sigmoid / sqrtsoftplus | `sqrtsoftplus` + noaux_tc，text / image 各一組 bias | sigmoid + noaux_tc |
| Expert 精度 | — | FP4（官方 ckpt） | FP8（官方），MXFP4（Quark） |
| Engram | 無 | layer 1、14，196B | 無 |
| Speculative | MTP | **DSpark**（3 stage，block 5） | MTP 1 層 |
| 模態 | text | text + image（32-layer ViT） | text + image + video（24-layer ViT） |
