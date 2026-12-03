# SGLang 在 MI355X 上的 DSV4.1 實作路徑

以 kk tree `88894091e9` 為準。下表的 kernel 對應是 **從程式碼讀出來的，還沒有用 DSV4.1 trace 驗證**；拿 trace 對照時，
發現不一致就以 trace 為準並更新這裡。

路徑縮寫：`srt/` = `python/sglang/srt`，`kernels/` = `python/sglang/kernels`。

## Backend 選擇

```mermaid
flowchart TD
    REG["attention backend 'dsv4'<br/>create_dsv4_backend"] --> HIP["HIP: DeepseekV4HipRadixBackend<br/>(prefill 與 decode 共用)"]
    HIP --> FM["resolve_hip_flashmla_backend()<br/>SGLANG_HACK_FLASHMLA_BACKEND=auto"]
    FM -->|"gfx950"| AS["aiter_sparse"]
    FM -->|"其他"| TL["tilelang"]
    AS --> LAY{"KV layout"}
    LAY -->|"v41_new（AgentX）"| OPUS["aiter OPUS mla_sparse_prefill_v41<br/>MXFP8 q + FP8 MFMA<br/>(可融合 q RoPE: SGLANG_HIP_DSV41_Q_ROPE_QUANT)"]
    LAY -->|"v41 / v41 fp4"| CA["compact_attention_hip<br/>(in-tree Triton Gluon) + gfx_sparse_split_reduce"]
    LAY -->|"v4"| PD["aiter pa_decode_sparse<br/>小 batch: swapab_attention"]
```

- server log 的 `dsv4_attn_backend='flashmla'` 在 ROCm 上只是名稱，實際 kernel 由上圖決定。
- `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=1` 會在大 prefill（≥1024 row、沒有 late-layer tail）改走 bf16 dequant +
  aiter `pa_sparse_prefill_opus`；AgentX 設成 0。
- `DeepseekV4MultiStepBackend` 是 DSpark draft 的 multi-step 版本。

## 每種 layer 跑哪些 kernel

| 步驟 | SWA-only（0, 1） | Full（2, 8, 14, 20） | Reindex（24, 28, 32, 36） | Reuse（其餘 30 層） |
|---|---|---|---|---|
| mHC boundary + norm | Mega-mHC（aiter FlyDSL，`SGLANG_HIP_DSV41_MEGA_MHC`） | 同左 | 同左 | 同左 |
| Q 投影 | FP8 GEMM（`wq_a`、`wq_b`） | 同左 | 同左 | 同左 |
| SWA KV 寫入 | `fused_store_cache` / `fused_k_norm_rope_flashmla` | 同左 | 同左 | 同左 |
| Compressor | — | `c2_decode_norm_rope_store` / `c2_prefill_norm_rope_store` / `c1_decode_norm_rope_store`（JIT C++，norm + RoPE + store 一次做完）；c2 decode 配對用 `c2_decode_pool`（Triton） | — | — |
| Index K | — | `index_k_norm_rope_pack_store_split` / `store_fp4_index_k_cache_split` | — | — |
| Indexer Q | — | `index_q_rope_pack_weights_flydsl`；head weights `rocm_router_gemv_split_k` | 同左 | — |
| Indexer logits | — | aiter FlyDSL `flydsl_pa_mqa_logits_fp4`（decode）/ `..._fp4_prefill`；row-group 版（`SGLANG_HIP_FP4_INDEXER_ROWGROUP`）；prefill 可走 OPUS `pa_mqa_logits_mxfp4`（`SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL`） | 同左，只在候選 block 內 | — |
| Top-k | — | `topk_transform_paged_hip` / top-k v2 JIT；大 prefill 可用 aiter radix top-k（`SGLANG_HIP_DSV41_RADIX_TOPK`） | layer 20：`select_candidate_blocks_hip`；Reindex：`topk_within_candidate_blocks_hip`（page-8 版：`topk_within_candidate_blocks_page8`） | 沿用（page indices 被上一個 index 層原地改寫） |
| Sparse attention | OPUS `mla_sparse_prefill_v41`（只有 SWA 分支） | 同，SWA + 512 個 compressed entry | 同 | 同 |
| Inverse RoPE | `fused_rope_inplace(inverse=True)` 或併進 kernel | 同 | 同 | 同 |
| 輸出投影 | `wo_a`（bf16 grouped）+ `wo_b`（FP8） | 同 | 同 | 同 |
| MoE | gatherv → router → routed MXFP8 / FP4 expert GEMM → reduce-scatter；shared expert 本地算 | 同 | 同 | 同 |

讀 trace 時的計數規則：每一步 decode，compressor 和 index K 的 kernel 出現 4 次（ratio 2 的層每 2 步才真的產生 entry），
indexer logits 出現 8 次，top-k-within-candidates 出現 4 次，sparse attention 出現 40 次。

## Indexer 的捷徑

`low_ratio_backend_hip.py`（V4.1 ratio 1 / 2 indexer on ROCm）有兩個 decode 捷徑：

- `low_ratio_decode_rows_are_identity`：compressed 長度 ≤ 512 時，所有位置都會被選中，直接當成 identity top-k，不算 logits。
  c1 是每 token 一個 entry，所以 context ≤ 512 時 decoder 不跑 indexer；c2 則是 context ≤ 1024。
- `low_ratio_decode_rows_fit_candidate_span`：context 在 2048 × 8 = 16384 個 entry 內時，候選就是全部，跳過兩層級，直接 top-k。

所以短 context 的 profile **看不到** indexer 和 candidate kernel。要 profile indexer，c1 context 必須超過 16384 個 token。

decode CUDA graph 也依 context 分成幾個變體（`layers/attention/graph_variants.py`）：

| 變體 | 條件（batch 內最長的 seq） | indexer 做什麼 |
|---|---|---|
| `candidate_all` | ≤ 512 | 不算分數，全選 |
| `candidate_c2_all` | ≤ 1024 | c2 全選（每 2 token 一個 entry） |
| `candidate_unfiltered` | ≤ 16384 | 算分數取 top-512，不做 candidate 篩選 |
| `candidate_filtered` | 更長 | 完整的兩層級 |

Reuse 層沿用 top-k 的方式：每個 ratio 每次 forward 只有一份 `sparse_page_indices(ratio)`（`c1_sparse_page_indices` / `c2_sparse_page_indices`），index 層原地改寫，後面同 ratio 的層直接讀，沒有逐層的副本。

attention 前半段：`wq_a` 和 `wkv` 預設融合成一個 `wqkv_a`（5120 → 1280 + 512，`SGLANG_OPT_FUSE_WQA_WKV=1`）；ratio 2 的 compressor 把 `wkv` 和 `wgate` 融合成 `wkv_gate`（5120 → 1024）。

HIP 上 ratio 1 / 2 的 source 層在 prefill 時固定是 eager break（`low_ratio_prefill_graph = False`）。

## 程式碼位置速查

| 主題 | 位置 |
|---|---|
| 每層角色（Full / Reindex / Reuse） | `srt/models/deepseek_v4.py` 的 `DeepseekV4Attention.__init__`；`srt/layers/attention/dsv4/dsv41_sparse.py` 的 `DeepseekV41Indexer`、`DeepseekV41Compressor` |
| Pool | `srt/mem_cache/deepseek_v4_memory_pool.py` 的 `DeepSeekV4TokenToKVPool`、`_init_compressed_pools`、`_init_compressed_layer_mapping`（Reuse 層讀哪個 source） |
| Pool sizing | `srt/model_executor/pool_configurator.py` 的 `DSV4PoolConfigurator.calculate_pool_sizes` |
| HiCache | `srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` 的 `build_deepseek_v4_hicache_stack`；`srt/mem_cache/memory_pool_host.py` 的 `DeepSeekV4PagedHostPool` |
| Attention 主流程 | `srt/layers/attention/deepseek_v4_backend_hip_radix.py` 的 `_forward_attention` |
| Compressor kernel | `kernels/ops/attention/dsv4/low_ratio_compress.py`、`c2_decode_pool.py` |
| Candidate pool | `candidate_blocks_hip.py`、`candidate_table.py`（`CANDIDATE_BLOCK_SIZE = 8`） |
| Decoder replay | `srt/models/deepseek_v4_replay_tail.py`、`srt/models/deepseek_common/decoder_swa_bounded_replay.py` |
| Feature 驗證 | `srt/arg_groups/deepseek_v4_hook.py` 的 `validate_deepseek_v41_features` |
| Env 定義 | `srt/environ.py` |

不適用於 V4.1、看到可以忽略的東西：`DeepSeekV4UnifiedKVPool`（`unified_kv_triton`，V4.1 拒絕）、`DeepSeekV4UniformFP8KVPool`
（trtllm）、HiSparse c4、`C4Indexer`、`online_c128_mtp.py`（ROCm 上不啟用）、`QSAIndexerPoolHost`。
