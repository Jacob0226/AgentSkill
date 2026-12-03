---
name: dsv4.1
description: >-
  DeepSeek-V4.1-Flash（deepseek-ai/DeepSeek-V4.1-Flash，HF `DeepseekV41ForCausalLM`，
  SGLang `DeepseekV4ForCausalLM`）的 model 架構參考：Causal Encoder-Decoder（20 層 encoder
  + 20 層 decoder，decoder 的 global KV 從 encoder 輸出投影）、CSA2 sparse attention
  （每層 SWA 128 + 壓縮 KV，Full / Reindex / Reuse 三種模式跨層共用 KV 與 top-k）、
  Hierarchical Sparse Indexer、FP4 main KV、Single-Pass mHC、Engram n-gram 記憶表、
  384-expert MoE、DSpark speculative decoding。Use when analysing, profiling, debugging,
  or tuning DeepSeek-V4.1-Flash in SGLang — 例如判斷 kernel 屬於哪一種 layer、估算 KV
  cache / HiCache host pool 大小、解讀 server log 的 pool sizing、理解為什麼 prefill 只算
  一半的層，或比較它與 DeepSeek-V4 / GLM-5.3-Flash 的差異。也記錄 MI355X 上 AgentX 的
  環境、kk 的 sglang tree、PR stack 與 router 陷阱；重跑任何 DSV4.1 benchmark 前先讀
  `serving-and-repro.md`。
---

# DeepSeek-V4.1-Flash 架構總覽

官方定位：multimodal MoE，**552B backbone + 196B Engram**，active **8B（prefill）/ 16B
（decode）**，1M context。HF `model_type` 是 `deepseek_v41`（text 部分 `deepseek_v41_text`），
SGLang 沿用 V4 的實作，entry class 是 `DeepseekV4ForCausalLM`，DSpark draft 是
`DeepseekV4ForCausalLMDSpark`。

權重精度（`quantization_config`：`quant_method fp8`、`weight_block_size [32, 32]`、
`scale_fmt ue8m0`、`expert_dtype fp4`）：

| 精度 | 模組 |
|---|---|
| **FP4 E2M1**（每 32 個元素一個 ue8m0 scale） | 40 層的 384 個 routed experts，以及 DSpark 3 層的 128 個 routed experts |
| **FP8 e4m3 block 32×32**（ue8m0 scale） | attention 的 `wq_a` / `wq_b` / `wkv` / `wo_b`、shared expert、indexer `wq_b`、Engram 表與 `engram.wkv`、DSpark `main_proj` |
| **BF16 / FP32** | `wo_a`（checkpoint 有 scale，載入時 dequant 成 bf16，log 印 `Finished streaming dequant fp8 wo_a`）、compressor（checkpoint 是 bf16；ratio 2 的 `wkv`/`wgate` 以 fp32 計算，ratio 1 的 `wkv` 是 bf16 權重配 fp32 GEMM）、indexer `wk` / `weights_proj`、router `gate`、`hc_*`、norm、`attn_sink`、`lm_head` |

參考來源：

| 內容 | 路徑 |
|---|---|
| 官方 tech report（架構第 2 章、inference 第 3.2 節） | `/shared_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash/DeepSeek_V41_Tech_Report.pdf` |
| 官方 reference 實作（最短、最好讀的完整 forward） | 同目錄 `inference/model.py`、`inference/engram.py` |
| SGLang model 主體 | `python/sglang/srt/models/deepseek_v4.py`（`DeepseekV4ForCausalLM` / `DeepseekV4Model` / `DeepseekV4DecoderLayerBase` / `MQALayer`） |
| mHC | `python/sglang/srt/models/deepseek_v4_mhc.py`、`deepseek_v4_boundary.py` |
| DSpark draft | `python/sglang/srt/models/deepseek_v4_dspark.py`、`dspark.py` |
| Decoder SWA Bounded Replay | `python/sglang/srt/models/deepseek_v4_replay_tail.py`（`DecoderReplayTail`）、`model_executor/encoder_swa_replay.py` |
| Engram | `python/sglang/srt/layers/engram.py`、`engram_staging.py`、`arg_groups/engram_config.py` |
| Attention backend（HIP） | `python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py`（`DeepseekV4HipRadixBackend`）、`layers/attention/dsv4/` |
| KV pool | `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`（`DeepSeekV4TokenToKVPool`） |

SGLang 載入時，`configs/deepseek_v41.py` 的 `normalize_deepseek_v41_config` 把 `text_config` 攤平到最上層，
並把 `architectures` 從 `DeepseekV41ForCausalLM` 改寫成 `DeepseekV4ForCausalLM`。Config class 用 `DeepseekV41Config`，因為原本的 V4 config
不接受 ratio 1 和 2；它預設 `hc_pre_from_prev_sublayer=True`（Single-Pass mHC）、`q_head_norm=False`（Q 沒有逐 head 的 RMSNorm）。
V4.1 的 compressor 和 indexer 是 `layers/attention/dsv4/dsv41_sparse.py` 的 `DeepseekV41Compressor`、`DeepseekV41Indexer`。
V4 的 `Compressor` 和 `C4Indexer` 雖然還在，但 V4.1 不會用到。

SGLang 的路徑以 kk 的 tree `88894091e9` 為準（見 `serving-and-repro.md`）。各文件引用程式碼時以
**函式 / class 名稱** 為準，不寫行號。

## 一句話描述

40 層 MoE Transformer，前 20 層是 **causal encoder**、後 20 層是 **decoder**。每一層都有
自己的 128-token **SWA**；除了 layer 0、1 之外，每層再加一條 **CSA2 global attention**，
從壓縮過的 main KV 裡用 indexer 挑 top-512 個 entry。global KV **只有 4 層會產生**
（layer 2、8、14 用 2:1 壓縮，layer 20 不壓縮），其他層全部共用。decoder 的 global KV 是
layer 20 從 encoder 最後的 hidden state 投影出來的，所以 **prefill 只需要跑 encoder**，
decoder 只補最後 128 個 token 的 SWA。residual 是 **4 條 mHC stream**，layer 1 和 14 前面
各有一次 **Engram** n-gram 查表。另外有 3 層 **DSpark** draft，一次 forward 猜 5 個 token。

## 七個必須知道的設計

| 設計 | 是什麼 | 為什麼重要 |
|---|---|---|
| **CED（Causal Encoder-Decoder）** | decoder 的 global KV 由 layer 20 從 encoder 輸出 `H_20` 投影；decoder 各層只保留自己的 SWA | prefill 對 prompt 只跑 20 層（≈8B active），decode 才跑 40 層（≈16B） |
| **CSA2 三種模式** | Full：自己產生 KV、index K、top-k；Reindex：沿用 KV 與 index K，用自己的 indexer Q 重選 top-k；Reuse：KV 和 top-k 都沿用 | 40 層裡只有 4 層寫 global KV、8 層跑 indexer；30 層是 Reuse，不跑 indexer |
| **Hierarchical Sparse Indexer** | layer 20 掃全部位置，挑 2048 個 block × 8 = 16384 個候選；layer 24/28/32/36 只在候選裡重選 top-512 | decoder 後段 indexer 成本跟 context 長度無關 |
| **FP4 main KV** | E2M1 + 每 16 channel 一個 E4M3 scale；SWA KV 保留 FP8 | 官方 global KV **890 B/token**；MI355X 目前用 FP8 layout，約 1.5 KB/token（見 `csa2-attention.md`） |
| **SWA Bounded Replay** | 缺 SWA 時只 replay 最後 128 個 token，近似重建 | SWA 不必存進 persistent KV；decoder 每次 prefill 只跑 128 token |
| **Single-Pass mHC** | 4 條 residual stream；每個 sublayer 用「上一個 sublayer 算出的」input-mixing 係數 | 可以融合成一個 Mega-mHC kernel，activation traffic 減半 |
| **Engram** | layer 1、14 前各一張 ~384M row 的 FP8 n-gram 雜湊表（2/3/4-gram × 8 head），結果經 gate 加回 4 條 stream | 196B 參數不在 GPU 上；SGLang 放在 host（每張表約 101 GB），查表走 all-reduce |

## Config 速查（`text_config`）

```
num_hidden_layers 40      hidden_size 5120     vocab_size 129280     rms_norm_eps 1e-20
n_routed_experts 384      num_experts_per_tok 6     n_shared_experts 1
moe_intermediate_size 2304   scoring_func sqrtsoftplus   topk_method noaux_tc
norm_topk_prob true       routed_scaling_factor 1.5   swiglu_limit 10.0

num_attention_heads 64    num_key_value_heads 1     head_dim 512   qk_rope_head_dim 64
q_lora_rank 1280          o_lora_rank 1024          o_groups 8
sliding_window 128        rope_theta 10000          compress_rope_theta 160000
rope_scaling: yarn, factor 16, original_max_position_embeddings 65536, beta_fast 32, beta_slow 1

compress_ratios (43 個 = 40 層 + 3 個 DSpark stage):
  layer 0-1 → 0（只有 SWA）   layer 2-19 → 2   layer 20-39 → 1   DSpark 40-42 → 0
kv_source_layer_ids    [2, 8, 14, 20]                 # Full：產生 main KV + index K
index_source_layer_ids [2, 8, 14, 20, 24, 28, 32, 36] # 跑 indexer（Full + Reindex）
index_n_heads 32   index_head_dim 128   index_topk 512
candidate_source_layer_id 20   candidate_topk_blocks 2048   candidate_block_size 8

hc_mult 4   hc_sinkhorn_iters 20   hc_eps 1e-6
engram_layer_ids [1, 14]   engram_num_embeddings [384006168, 384016682]
engram_max_ngram_size 4   engram_n_heads 8   engram_head_dim 256
engram_vocab_size 16000000   engram_compressed_vocab_size 99092

num_nextn_predict_layers 3   dspark_block_size 5   dspark_target_layer_ids [37, 38, 39]
dspark_markov_rank 256   dspark_n_routed_experts 128   dspark_num_experts_per_tok 3
dspark_noise_token_id 128799
vision_config: 32 layers, hidden 1024, heads 16, patch 14, 2D-RoPE, downsample (pixel-unshuffle) 3
```

`compress_ratios` 的值就是壓縮比本身：0 = 只有 SWA，2 = 每 2 個 token 用 learned softmax
gate 壓成 1 個 entry，1 = 每個 token 一個 entry（不壓縮，只是投影）。V4.1 沒有 V4 的 c4 / c128
（HCA），雖然 SGLang 的 pool 仍沿用 `c4` / `c128` 這些欄位名。

## Layer 分佈（40 層 + 3 DSpark）

| # | layer type | layers | 數量 | 有什麼 |
|---|---|---|---|---|
| 1 | **SWA-only + MoE**（encoder） | 0, 1 | 2 | 只有 SWA；layer 1 前有 Engram |
| 2 | **CSA2(2, Full) + MoE**（encoder） | 2, 8, 14 | 3 | compressor（ratio 2）+ indexer（自己的 index K）；layer 14 前有 Engram |
| 3 | **CSA2(2, Reuse) + MoE**（encoder） | 3-7, 9-13, 15-19 | 15 | 沿用同組 Full 層的 KV 和 top-k |
| 4 | **CSA2(1, Full) + MoE**（decoder 第一層） | 20 | 1 | 從 encoder 輸出投影 decoder 的 global KV（ratio 1）+ index K；**candidate pool 來源** |
| 5 | **CSA2(1, Reindex) + MoE**（decoder） | 24, 28, 32, 36 | 4 | 自己的 indexer Q，只在 layer 20 的候選裡選 top-512 |
| 6 | **CSA2(1, Reuse) + MoE**（decoder） | 21-23, 25-27, 29-31, 33-35, 37-39 | 15 | 沿用 layer 20 的 KV 與最近一個 Full/Reindex 層的 top-k |
| — | **DSpark draft stage** | 40, 41, 42（checkpoint `mtp.0-2`） | 3 | SWA-only + 128-expert MoE（top-3），讀 layer 37-39 的 hidden state |

所有 40 層的 FFN 都是 MoE，**沒有 dense 層**（不像 V3 / GLM 的 `first_k_dense_replace`）。
所有層都有 mHC 和自己的 SWA KV。

## 詳細文件

| 檔案 | 內容 |
|---|---|
| `layer-structure.md` | 全模型骨架、prefill 與 decode 走哪些層、六種 layer 的 mermaid dataflow、權重名稱對照、參數量拆解、與 V4 / GLM-5.3 對照 |
| `csa2-attention.md` | 單層 attention 的完整 dataflow（Q、SWA、compressor、indexer、sparse attention、grouped 輸出投影）、三種模式、hierarchical indexer、FP4 KV 格式、每 token KV 大小推導 |
| `mhc-engram-moe.md` | Single-Pass mHC 的數學與 Mega-mHC、Engram 的 hash 與 gate、MoE router（sqrtsoftplus、VL bias） |
| `dspark.md` | DSpark draft 的結構、Markov head、confidence head、SGLang 的 verify 參數 |
| `sglang-hip-path.md` | HIP 上的 backend 選擇、每種 layer 跑哪些 kernel（從程式碼讀出，尚未用 trace 驗證）、indexer 捷徑、程式碼位置速查 |
| `serving-and-repro.md` | MI355X 上的 pool sizing 與 HiCache host pool、SWA Bounded Replay 的 server 參數、AgentX 環境（image、kk tree、PR stack、router）、重跑前檢查清單與已知陷阱 |

## 常見誤判（讀 trace / debug 前先確認）

- **prefill 不會跑完 40 層。** CED + Decoder SWA Bounded Replay（`--enable-decoder-swa-bounded-replay`）下，prompt 的每個 token 只跑 encoder 20 層，再加 layer 20 的 compressor/indexer K 投影；decoder 20 層只跑最後 128 個 token。trace 裡 prefill 的 decoder kernel 很少是正常的。
- **大部分層沒有 indexer。** 只有 8 層（2、8、14、20、24、28、32、36）跑 indexer，30 層是 Reuse。indexer 成本要除以 8，不是 38。
- **只有 4 層寫 global KV。** `deepseek_v4_c2` pool 是 3 層（2、8、14），`deepseek_v4_c1` 是 1 層（20）。HiCache log 的 `layers=3` / `layers=1` 就是這個。
- **SWA pool 有 43 層。** 40 層 + 3 個 DSpark stage 都有自己的 128-token SWA；它是每個 request 固定大小，不隨 context 成長。
- **MI355X 上 main KV 不是 FP4。** `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8` 時每個 main KV entry 528 B（FP8），不是官方的 288 B（FP4），每 token 約 1490 B；server log 的 `bytes_per_full_token=1527.25` 再乘上 speculative 的 41/40。另外 `SGLANG_DSV4_KV_LAYOUT` 預設是 `v4`，沒設成 `v41` / `v41_new` 就會用 V4 格式。
- **短 context 的 profile 看不到 indexer。** compressed 長度 ≤ 512 時 indexer 直接走 identity top-k；≤ 16384 時跳過 candidate 兩層級。要 profile indexer，context 至少要 16k 以上。
- **SWA pool 大部分是預留。** `--swa-prefix-tails 4096` 佔了約 33 GB（log 的 `swa_fixed`），用來保留 radix tree 裡可重用的 session 尾端。
- **prefix 命中也會重算 128 – 383 個 token。** Decoder SWA Bounded Replay 需要重建 decoder 的 SWA，所以 cache hit 的 request 仍然有一小段 prefill。
- **K 和 V 是同一個 tensor。** attention 是單 KV head 的 MQA，K 與 V 共用 512 維 latent；輸出要做一次 inverse RoPE（rope 的 64 維），再經 8 組 block-diagonal `wo_a` 和 `wo_b`。
- **`dp_size` 回報 1。** `--dp 2 --enable-dp-attention` 會被轉成 `attn_dp_size=2, dp_size=1`。舊 router（`sglang-router 0.3.2`）會因此把所有 request 送到 DP0，見 `serving-and-repro.md`。
- **EP 下沒有 shared expert fusion。** EP2 時 log 印 `Shared experts fusion optimization is disabled`，即使傳了 `--enforce-shared-experts-fusion`；trace 裡會看到獨立的 shared expert GEMM。
- **AgentX throughput run 的 DSpark acceptance 是模擬的。** kk 的 script 設了 `SGLANG_SIMULATE_ACC_LEN=3.51`，所以 throughput 數字不反映真實的 draft 接受率。
