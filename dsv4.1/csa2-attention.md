# CSA2 attention：dataflow、三種模式、KV 格式

以官方 reference（`inference/model.py` 的 `Attention`、`Compressor`、`Indexer`、
`select_candidate_blocks`、`SharedAttentionRuntime`）為準。SGLang 的實作把同樣的步驟拆進
`MQALayer` 和 `layers/attention/dsv4/`（compressor、indexer、FP4/FP8 量化），HIP 上由
`DeepseekV4HipRadixBackend` 排程。

## 單層 attention 的完整 dataflow

```mermaid
flowchart TD
    X["x = attn_norm(hc_pre(residual)) [s,5120]"] --> QA["wq_a 5120->1280 -> q_norm = qr"]
    QA --> QB["wq_b 1280->64x512<br/>RoPE 套在每個 head 的後 64 維"]
    X --> WKV["wkv 5120->512 -> kv_norm<br/>RoPE(後 64 維) -> FP8 (block 32, ue8m0)"]
    WKV --> RING["SWA ring buffer（128 slot）<br/>prefill: 本 chunk 內 causal window"]

    X --> CMPQ{"compress_ratio > 0?"}
    CMPQ -->|"0（layer 0,1）"| CAT
    CMPQ -->|"> 0"| SRC{"kv_source?"}
    SRC -->|"Full"| CMP["Compressor -> latent（RoPE 前）"]
    CMP --> IDXK["index K（只有 owns_k）<br/>wk 512->128, k_norm, RoPE, FP4"]
    CMP --> ROT["latent RoPE(後 64 維)<br/>FP4 (16 ch / E4M3 scale)<br/>寫 compress_kv_cache"]
    SRC -->|"Reindex / Reuse"| SHKV["讀 shared compress_kv"]
    X --> ISRC{"index_source?"}
    QA --> ISRC
    ISRC -->|"Full / Reindex"| IDX["Indexer -> top-512 indices<br/>寫 shared topk_idxs"]
    IDXK --> IDX
    ISRC -->|"Reuse"| SHT["讀 shared topk_idxs"]

    RING --> CAT["kv = concat(window KV, compressed KV)<br/>idx = concat(window idx, compressed idx)"]
    ROT --> CAT
    SHKV --> CAT
    IDX --> CAT
    SHT --> CAT
    QB --> SA["sparse_attn(q, kv, attn_sink, idx, scale=512^-0.5)<br/>K = V = 同一個 512 維 entry（MQA, 1 KV head）"]
    CAT --> SA
    SA --> INV["inverse RoPE（後 64 維）"]
    INV --> WOA["wo_a: 8 組 block-diagonal<br/>每組 8 head x 512 = 4096 -> 1024（bf16 einsum）"]
    WOA --> WOB["wo_b 8192->5120"]

    classDef full fill:#ffe8cc,stroke:#cc7000,color:#000
    classDef swa fill:#e3f0ff,stroke:#3366cc,color:#000
    classDef reuse fill:#f2f2f2,stroke:#666,color:#000
    class CMP,IDXK,ROT,IDX full
    class WKV,RING swa
    class SHKV,SHT reuse
```

要點：

- **每個 query 看到的 KV 數 ≤ 128 + 512 = 640**，與 context 長度無關（indexer 的 scoring 才和長度有關）。
- **attn_sink**：每個 head 一個 fp32 純量，加進 softmax 分母，讓 head 可以「不看任何東西」。
- **輸出 inverse RoPE**：K = V，所以 V 的後 64 維也帶著 RoPE；輸出要反向旋轉回去，才能進 `wo_a`。
- **grouped `wo_a`**：64 個 head 分 8 組，每組只投影自己的 8 個 head（block-diagonal），reference 用
  einsum 實作；`convert.py` 把它 dequant 成 bf16（SGLang log：`Finished streaming dequant fp8 wo_a`）。
- **RoPE 設定**：有壓縮的層用 `compress_rope_theta=160000` + YaRN（factor 16、original 65536）；
  SWA-only 層用 `rope_theta=10000`、不套 YaRN。compressed entry 的 RoPE 位置是 **group 的第一個 token**
  （group j → position j × ratio）。

## Compressor

| ratio | 層 | 權重 | 計算 |
|---|---|---|---|
| 2 | 2, 8, 14 | `wkv`、`wgate`（5120→512，fp32） | `kv = wkv(x)`、`score = wgate(x)`；每 2 個 token：`sum(kv * softmax(score, dim=token))`（**逐 channel softmax**）→ `norm` |
| 1 | 20 | `wkv`（5120→512，bf16） | `norm(wkv(x))`，不 pooling、不轉 fp32 |

- 與 V4 的 CSA 比，CSA2 **拿掉了 overlap compression 和 APE**（absolute positional embedding）。
- decode 時 ratio 2 每 2 步才產生一個 entry，未滿的 group 暫存在 `kv_state` / `score_state`
  （SGLang 的 compressor state pool）。
- 輸出的 latent 是 **RoPE 前**，因為 indexer 的 index K 要從未旋轉的 latent 算。

## Indexer（只在 8 個 index source 層跑）

```
q_idx   = FP4( RoPE( wq_b_idx(qr) ) )            # [s, 32, 128]，qr 共用主 attention 的 q_lora
k_idx   = FP4( RoPE( k_norm( wk(latent) ) ) )    # [t, 128]，只有 owns_k 層產生，其他層讀 cache
w       = weights_proj(x) * 128^-0.5 * 32^-0.5   # [s, 32]
score   = sum_h relu(q_idx[h] . k_idx) * w[h]    # [s, t]
score   = causal mask（group 完成後才可見）
idxs    = topk(score, 512) 再依位置排序
```

FP4 index K / Q 是 E2M1，每 32 個元素一個 e8m0 scale；主 KV 是每 16 channel 一個 E4M3 scale，兩者不同。

## 三種模式與跨層共用

| 模式 | 層 | compressor（寫 main KV） | index K | indexer Q / top-k | 讀誰的 |
|---|---|---|---|---|---|
| Full | 2, 8, 14, 20 | ✓ | ✓（owns_k） | ✓ | 自己 |
| Reindex | 24, 28, 32, 36 | | | ✓（只在候選內） | layer 20 的 main KV、index K、candidates |
| Reuse | 其餘 30 層（不含 0、1） | | | | 最近的 Full 的 main KV，最近的 Full/Reindex 的 top-k |

Reference 用一個 `SharedAttentionRuntime`（`compress_kv`、`index_k`、`topk_idxs`、`candidates`）在
一次 forward 裡由 source 層寫、後面的層讀。因為 layer 是依序執行，「最近的 source」就是
`SharedAttentionRuntime` 當下存的那一份。

所有模式都 **自己算 main Q 和自己的 SWA KV**；Reuse 只省掉 compressor 和 indexer。

## Hierarchical Sparse Indexer（decoder）

```mermaid
flowchart LR
    S20["layer 20 indexer<br/>對全部 t 個位置算 score"] --> BLK["每 8 個位置一個 block<br/>block 分數 = max"]
    BLK --> PIN["最新（未滿）的 block 分數設 +inf"]
    PIN --> TOPB["top-2048 blocks<br/>= 16384 個候選位置（bool mask）"]
    S20 --> T20["layer 20 自己的 top-512"]
    TOPB --> R["layer 24/28/32/36<br/>自己的 indexer score<br/>非候選 mask 成 -inf -> top-512"]
```

- 第一層級（`select_candidate_blocks`）：只在 candidate source（layer 20）做一次。
- 第二層級：Reindex 層的 indexer 仍然計算 `q · k`，但只有候選位置有效。官方說 deeper indexer 的成本因此
  與 context 長度無關（實作上需要只對 16384 個候選位置算 score 的 kernel；reference 是全部算完再 mask）。
- context 不到 16384 個 entry 時，所有位置都是候選，Reindex 等同一般 indexer。

## Main KV 格式與每 token 大小

### 官方（FP4 main KV）

| 項目 | 大小 |
|---|---|
| main KV entry（512 維） | 512 × 0.5 B（E2M1）+ 32 個 E4M3 scale = **288 B** |
| index K entry（128 維） | 128 × 0.5 B + 4 個 e8m0 scale = **68 B** |
| 一個 Full 層、每個 entry | 356 B |
| layer 20（ratio 1，每 token 1 entry） | 356 B / token |
| layer 2、8、14（ratio 2，每 2 token 1 entry） | 3 × 356 / 2 = 534 B / token |
| **Global KV 合計** | **890 B / token**（官方數字，≈ V4-Flash 的 1/4） |

SWA KV 不算在 global KV 裡：每個 request 43 層 × 128 slot × 512 B（FP8，另加 scale）是固定的，
並且 **不存進 persistent KV cache**，需要時用 SWA Bounded Replay 重建。官方說 persistent KV 因此約為
V4-Flash 的 1/8。

### MI355X SGLang（`SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8`）

AgentX 設定把 main KV 存成 FP8：每個 entry 512 B + 16 B scale = **528 B**；index K 仍是 64 + 4 B。

| 項目 | 大小 |
|---|---|
| layer 20 | 528 + 68 = 596 B / token |
| layer 2、8、14 | 3 × 596 / 2 = 894 B / token |
| 合計 | ≈ 1490 B / token（`DSV4PoolConfigurator._compressed_bytes_per_full_token` 的算法） |
| server log | `bytes_per_full_token=1527.25` = 1490 × 41/40；有 speculative decoding 時 configurator 會乘上 `(40 + 1) / 40` |

Layout 由兩個 env 決定（`select_dsv4_kv_layout`、`resolve_compressed_kv_layout`，`kernels/ops/attention/dsv4/kv_layout.py` 的 `KVLayout`）：

| `SGLANG_DSV4_KV_LAYOUT` | SWA entry | 說明 |
|---|---|---|
| `v4`（**預設**） | 448 fp8 nope + 64 bf16 rope + 8 B scale = 584 B | V4 格式 |
| `v41` | 512 fp8 + 16 ue8m0 = 528 B | rope 也量化 |
| `v41_new`（AgentX 用這個） | 同 v41，但每個 token 的 data 與 scale 交錯存放 | 給 aiter OPUS `mla_sparse_prefill_v41` 讀 |

`SGLANG_DSV4_COMPRESSED_KV_LAYOUT`：`auto`（預設）在 v41 下讓 c1 / c2 用 FP4（288 B，跟官方一樣）；`fp8` 強制 528 B。
AgentX 用 `fp8`，所以 c2 host page 是 128 × 528 = 67584 B，而不是 FP4 的 36864 B。

HiCache host pool 的 page 大小也對得上：`deepseek_v4_c1` item 135168 B / page（page 256 token × 528 B），
`deepseek_v4_c2` 67584 B / page（256 token / 2 × 528 B），`c1_indexer` 16384 B（256 × 64），
`c1_indexer_scale` 1024 B（256 × 4）。詳見 `serving-and-repro.md`。

## 常見誤判

- 把 `compress_ratios=1` 讀成「沒有壓縮所以沒有 compressed KV」：ratio 1 仍然有 compressor（`wkv` + `norm`），
  而且是 decoder 唯一的 global KV。
- 以為每層都跑 indexer：只有 8 層。trace 裡 indexer kernel 的次數應是 `8 × step`（prefill 時 decoder 只有
  layer 20 對全部 token 算 index K）。
- 以為 Reuse 層的 KV 是自己的：Reuse 層不寫 main KV，pool 裡也沒有它們的 entry（`deepseek_v4_c2` 只有 3 層）。
- 把 SWA 算進 per-token KV：SWA 是 per-request 固定大小，不隨 context 長度增加。
