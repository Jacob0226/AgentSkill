# Single-Pass mHC、Engram、MoE

以官方 reference 的 `Block`（`hc_mixes` / `hc_pre` / `hc_post`）、`Engram`、`NgramHashState`、
`EngramLayout`、`Gate`、`Expert`、`MoE` 為準。SGLang 對應：`deepseek_v4_mhc.py`（`HcConfig`、
`HcSubLayer`、`HcState`、`HcNextBoundary`）、`deepseek_v4_boundary.py`（`HcUpdate`、`HcRead`）、
`layers/engram.py`（`EngramLayout`、`EngramHasher`、`EngramEmbedding`、`Engram`）。

## Single-Pass mHC

### 參數（每個 sublayer 一組，attention 和 FFN 各一組）

| 權重 | shape | 用途 |
|---|---|---|
| `hc_{attn,ffn}_fn` | [24, 4 × 5120] fp32 | 從整條 4-stream residual 投影出 24 個係數 |
| `hc_{attn,ffn}_base` | [24] | 係數的 bias |
| `hc_{attn,ffn}_scale` | [3] | pre / post / comb 三段各自的 scale |

24 = (2 + hc_mult) × hc_mult = pre 4 + post 4 + comb 16。`hc_split_sinkhorn` 把它切開：
`pre = sigmoid(·) + eps`、`post = 2 · sigmoid(·)`（`MHC_POST_MULT_VALUE=2.0`）、`comb` 先 softmax 再做 20 次 Sinkhorn，
變成 doubly stochastic 的 4×4。

SGLang：`DeepseekV41Config` 預設 `hc_pre_from_prev_sublayer=True`（Single-Pass），對應 `HcConfig.pre_from_prev=True`。
V4.1 checkpoint **沒有 `hc_head_*` 權重**（V4 有），最後的收斂直接用最後一個 FFN 的 `pre`。

### 計算

```
mixes(x) = hc_fn · flatten(x) * rsqrt(mean(x^2))   -> hc_split_sinkhorn -> (pre, post, comb)
hc_pre(x, pre)          = sum_i pre_i * x_i                       # 4 條 -> 1 條
hc_post(y, x, post, comb) = post_j * y + sum_i comb_ij * x_i      # 1 條 -> 4 條
```

**Single-Pass 的關鍵：一個 sublayer 用的 `pre` 是「上一個 sublayer」算出來的。**

```mermaid
flowchart LR
    subgraph LAYER["Block l"]
        R0["residual X_l [s,4,5120]"] --> MA["mixes_attn(X_l)<br/>-> attn_pre, attn_post, attn_comb"]
        R0 --> PA["hc_pre(X_l, pre_mix_in)"]
        PA --> AT["attn_norm -> Attention"]
        AT --> QA["hc_post(., X_l, attn_post, attn_comb) = X'"]
        MA --> QA
        QA --> MF["mixes_ffn(X')<br/>-> ffn_pre, ffn_post, ffn_comb"]
        QA --> PF["hc_pre(X', attn_pre)"]
        MA -.->|"attn_pre"| PF
        PF --> FF["ffn_norm -> MoE"]
        FF --> QF["hc_post(., X', ffn_post, ffn_comb) = X_{l+1}"]
        MF --> QF
    end
    IN["pre_mix_in<br/>（上一層的 ffn_pre）"] --> PA
    MF -.->|"ffn_pre -> 下一層 attention"| OUT["pre_mix_out"]
```

寫成式子：`X_{l+1} = B_l X_l + C_l F(A_{l-1} X_l)`，其中 `A_{l-1}` 是上一個 sublayer 算的 input mixing。
因為 `pre` 早一步就知道，一個 kernel 可以同時做「本 sublayer 的 `hc_post` + 下一個 sublayer 的
`mixes` + `hc_pre` + RMSNorm」，residual 只讀寫一次。這就是 **Mega-mHC**（官方說 activation
memory traffic 減半；MI355X 上是 `SGLANG_HIP_DSV41_MEGA_MHC=1`，PR #51267）。

### 頭尾

- 開頭：embedding 複製 4 份（`h.unsqueeze(2).repeat(1,1,4,1)`；SGLang 是 `hc_broadcast`），`pre_mix = one-hot(stream 0)`
  （`make_identity_pre_mix`；SGLang 的 `_combine` 在第一個 sublayer 直接取 `norm(R[:, 0, :])`），所以 layer 0 的 attention 輸入就是 embedding 本身。
- MI355X kernel：`flydsl_mega_mhc`（`deepseek_common/amd/deepseek_v4_fused_mhc.py`，`SGLANG_HIP_DSV41_MEGA_MHC`，預設 `..._MAX_ROWS=2048`，kk script 設 65536，讓大 prefill 也走 Mega-mHC）；其他情況是 `hc_boundary_fused_deferred`、`aiter.ops.mhc.mhc_pre/mhc_post`、`_hip.hc_post`。
- 結尾：`hc_pre(h, 最後一層的 ffn_pre)` → `norm` → `lm_head`。不是平均。
- DSpark 讀的是 layer 37、38、39 的 **attention 輸入**（`h.mean(dim=2)`，4 條平均），在 Engram 之後、
  進入該層之前取。

### 成本

每個 sublayer 的 `hc_fn` GEMV 是 20480 → 24，每 token 約 0.5M MAC，40 層 × 2 個 sublayer 共約 39M
參數；計算量小，瓶頸在讀寫 `[s, 4, 5120]` 的 residual（bf16 時每 token 40 KB）。

## Engram（layer 1、14）

### Hash

```mermaid
flowchart LR
    ID["input_ids"] --> TM["token_map<br/>129280 -> 99092（compressed vocab）<br/>image token 標成 DEAD"]
    TM --> LB["每個位置往回看 3 個 token<br/>（遇到序列開頭或 DEAD 用 pad 取代）"]
    LB --> MUL["每個 token x 每層、每個 lookback 一個奇數 multiplier"]
    MUL --> XOR["rolling XOR：<br/>2-gram, 3-gram, 4-gram 各一個 hash"]
    XOR --> MOD["每個 (n-gram, head) 對一個 ~16M 的質數取模<br/>3 種 n-gram x 8 head = 24 個 bucket id<br/>+ 各自的 offset"]
```

- 24 個 bucket 範圍彼此不重疊（每個質數都只發一次），合起來 ≈ 24 × 16M ≈ 384M row，對應
  `engram_num_embeddings` 的 384,006,168 / 384,016,682。
- hash 只依賴 token id，**可以在 embedding 之前、甚至 CPU 上算好**；SGLang 是 `EngramHasher`。
- multiplier 從 compressed vocab size 推導，所以 tokenizer 不一致會靜默地把整張表 rehash。

### Lookup 與 gate

```
e      = embed[bucket_ids]                 # [s, 24, 256]，FP8 + 每 32 一個 scale，查表時 dequant
kv     = wkv(flatten(e))                   # 6144 -> 5120 x 5
key    = kv[:4*5120].view(4, 5120)         # 每條 hc stream 一個 key
value  = kv[4*5120:]                       # 共用的 value
dot_c  = sum(h_c * q_w_c * k_w_c * key_c) * rsqrt(ms(h_c)) * rsqrt(ms(key_c)) / sqrt(5120)
gate_c = sigmoid( sign(dot_c) * sqrt(|dot_c|) )
h_c   += gate_c * value                    # c = 0..3，每條 stream 各自 gate
```

image token 的 gate 強制為 0。Engram 加在 **該層 Block 之前**（layer 1 的 attention 輸入已經含 Engram）。

### SGLang / MI355X 上的放法

| 項目 | 值 |
|---|---|
| 表大小 | 每層 ≈ 384M × (256 B + 8 B scale) ≈ 101 GB；log：`engram host table layer 1: replication=per_node, 96681 MiB resident` |
| placement | `--engram-config` 的 `placement: cpu`、`replication: per_node`（一個 node 一份完整的表，用 memfd 共享給同 node 的 rank）。舊 env `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`、`..._LAYOUT=shared` 已 deprecated，會被轉成這個 config |
| lookup | log：`Engram lookup auto -> all_reduce`。`auto` 只有 CUDA 才會選 `peer_read` / `all_to_all`，ROCm 一律是 `all_reduce`（HIP 上用 int32 view 加總，bit-exact） |
| staging | c256 設定開 `SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1`（PR #52770）：HIP 沒有 ATS，改由 scheduler 在 CPU 算 hash、把 row 收進 pinned buffer、用 side stream 拷上 GPU（`EngramRowStager`，`engram_staging.py`）。在沒有 shmem huge pages 的機器（Crusoe）上是負的：關掉後 c256 +8%，見 `serving-and-repro.md` 陷阱 3 |
| **huge pages** | Crusoe 的 log：`0 MiB in huge pages (0%). No huge pages: expect ~10x slower lookups (one TLB miss per row); transparent_hugepage/shmem_enabled is 'never'`。每個 token 每個 Engram 層要隨機讀 24 個 264 B 的 row，沒有 huge pages 時每個 row 都是一次 TLB miss。比較不同機器的 prefill 吞吐前先看這行 |

Engram 只對新的 extend row 算（cached prefix 不會重查），所以它的成本跟「新 prefill token 數」成正比。`wkv` 是 157M 參數的 FP8 GEMM，每 token 約 0.31 GFLOP。

## MoE（40 層全部）

| 項目 | 值 |
|---|---|
| Routed experts | 384，top-6；每個 expert `w1`/`w3` 5120→2304、`w2` 2304→5120 |
| Shared expert | 1，同樣大小；每個 token 都過 |
| 權重精度 | routed FP4 E2M1（每 32 一個 ue8m0 scale）；shared FP8 |
| Router | `scores = sqrt(softplus(x · W^T))`（`scoring_func: sqrtsoftplus`），fp32 |
| 選 expert | `topk(scores + bias)`；image span 的 token 用 `bias_vl`（noaux_tc_for_vl） |
| 權重 | 用 **不含 bias** 的 scores，normalize 後 × 1.5（`routed_scaling_factor`） |
| Activation | SwiGLU，`up` clamp 在 [-10, 10]，`gate` 只 clamp 上限 10 |

config 沒有 `n_group` / `topk_group`，所以沒有 V3 那種 group-limited routing。

SGLang / MI355X：

- MoE class 是 `DeepseekV2MoE(is_deepseek_v4=True)`；router 權重 BF16、logits FP32（aiter `aiter_dsv3_router_gemm`），`TopK(scoring_func="sqrtsoftplus", use_grouped_topk=False)`。
- ROCm 上 `mlp.experts.fp8_activations=True`：MXFP4 權重配 MXFP8 activation（aiter）。
- EP2 時 shared expert 不 fusion，log 印 `Shared experts fusion optimization is disabled`。
- `--moe-runner-backend`、routed MXFP8 路徑（PR #51269）與 FP4 expert 的 kernel 選擇見 `serving-and-repro.md`。
- DSpark 的 MoE 是另一組：128 routed top-3 + 1 shared（`dspark_n_routed_experts`、`dspark_num_experts_per_tok`）。
