# DSpark speculative decoding

以官方 reference 的 `DSparkBlock`、`DSparkAttention`、`DSparkMarkovHead`、`DSparkConfidenceHead`、
`Transformer.forward_spec` 為準。SGLang 對應：`models/deepseek_v4_dspark.py`
（`DeepseekV4ForCausalLMDSpark`、`DSparkV4StageMixin`、`DSparkV4CudaStage` / `DSparkV4PlatformStage`、
`DSparkAttention`、`DSparkV4MarkovHead`）。

## 結構

| 項目 | 值 |
|---|---|
| Stage 數 | 3（checkpoint `mtp.0` - `mtp.2`，layer id 40-42，`compress_ratios` = 0） |
| 每個 stage | 完整的 `Block`：mHC + SWA-only attention（128）+ MoE（128 routed top-3 + 1 shared） |
| 共用 | `embed`、`lm_head` 與主模型共用 |
| `mtp.0` 額外 | `main_proj` 15360 → 5120、`main_norm` |
| `mtp.2` 額外 | `norm`、`markov_head`（rank 256 的 embed + head）、`confidence_head`（[5120 + 256] → 1） |
| Block size | 5（`dspark_block_size`）：一次 forward 猜 5 個 token |
| Target layers | 37、38、39（`dspark_target_layer_ids`） |

## Dataflow

```mermaid
flowchart TD
    subgraph MAIN["主模型 forward（每個 committed token）"]
        H37["layer 37 attention 輸入"] --> AVG["每層 4 條 stream 平均"]
        H38["layer 38 attention 輸入"] --> AVG
        H39["layer 39 attention 輸入"] --> AVG
    end
    AVG --> CAT["concat -> [t, 15360]"]
    CAT --> MP["mtp.0 main_proj -> main_norm = main_x [t, 5120]"]
    MP --> WKV["各 stage 自己的 wkv(main_x)<br/>-> SWA ring（128 個 committed 位置）"]

    LAST["最後一個 token"] --> INP["draft input = [last, noise x 4]<br/>（noise id 128799）"]
    INP --> EMB["embed -> 4 條 hc copy<br/>pre_mix = one-hot"]
    EMB --> S0["stage 0: Block<br/>Q/KV 來自 draft block<br/>看 ring + block 內 5 個位置（雙向）"]
    WKV --> S0
    S0 --> S1["stage 1"] --> S2["stage 2"]
    WKV --> S1
    WKV --> S2
    S2 --> HD["hc_pre -> norm -> lm_head<br/>5 個位置的 logits 一次算完"]
    HD --> MK["Markov head（依序 5 次，很便宜）<br/>logits[i] += markov(token_i)<br/>sample -> token_{i+1}"]
    MK --> CF["confidence head<br/>[hidden, markov_embed] -> 每個位置一個分數"]
    CF --> VER["主模型 verify：last + 5 個 draft = 6 tokens"]
```

要點：

- **draft block 內是雙向 attention**：`get_dspark_topk_idxs` 讓 5 個 query 都看到 ring 裡全部的位置和
  block 內全部 5 個位置。所以 5 個位置的 hidden state 是一次平行算出來的，只有 Markov head 是 sequential。
- **SWA ring 存的是主模型的資訊**：ring 裡的 KV 是 `wkv(main_x)`，`main_x` 來自主模型 layer 37-39；
  draft token 自己的 KV 不寫進 ring。
- **prefill 只 seed ring**：`start_pos == 0` 時 `DSparkBlock.forward` 只呼叫 attention 寫 ring，不產生 draft。
- **Markov head**：對前一個 token 做 rank-256 embed，再投影回 vocab，當 logits 的 bias。它補上雙向 block
  沒辦法表達的「下一個 token 依賴剛 sample 出來的 token」。
- **confidence head**：每個 draft 位置一個分數，可用來決定這一步要 verify 多少個 draft（adaptive draft length）。

## SGLang 實作

- `configs/model_config.py` 看到 checkpoint 帶 `dspark_*` 欄位，就把 draft arch 換成 `DeepseekV4ForCausalLMDSpark`；用 EAGLE 時則是 `DeepseekV4ForCausalLMNextN`。DSV4 只允許 `EAGLE`（topk 1）或 `DSPARK`。
- Draft 的權重路徑預設就是 target 的路徑，`mtp.{0,1,2}.*` 由 `_remap_dspark_weight_name` 載入；`embed_tokens` 和 `lm_head` 透過 `attach_shared_modules` 跟 target 共用。
- Target forward 在 layer 37–39 的 **輸入** 擷取 `mhc_stream_mean(state.residual)`，存進 `AuxHiddenStatePacker`；開 bounded replay 時只擷取 tail row。三份 concat 成 15360 維，經 `project_target_hidden`（`main_proj` + `main_norm`），再經各 stage 的 `wkv`，寫成該 stage 的 SWA context KV（`write_target_hidden_kv`）。Context 只以 KV 的形式進來，不會加進 residual。
- Markov head：`markov_w1` / `markov_w2` 各是 [129280 × 256]。開 `SGLANG_DSPARK_OPT_MARKOV_W2_BF16` 時用 BF16，並依 TP 切分。取樣是 `draft_markov_block`（`MarkovSampleStep` / `MarkovGreedyStep`）。
- Verify：`SGLANG_RAGGED_VERIFY_MODE` 可設 `static`、`cap-accept`、`compact`。AgentX 用 `static`，每個 request 固定 verify 6 個 token；另外兩種模式會用 confidence head 決定每個 request 的 verify 長度。
- Engram 的 n-gram history 在 verify 之後才 commit（`commit_after_verify`）。

## SGLang / MI355X 設定

| 項目 | 值 |
|---|---|
| server 參數 | `--speculative-algorithm DSPARK --speculative-dspark-block-size 5` |
| verify 長度 | 6 tokens / request（1 + 5） |
| draft 權重 | 每個 rank 4.14 GB（server log 的 draft model load） |
| SWA pool | 43 層裡的最後 3 層就是 DSpark stage 的 ring |
| CUDA graph | target verify graph 抓到 bs 64（c128 run 約 227 s） |
| 相關 PR | #53528（dspark verify）、#52771（adaptive budget、draft） |
| **模擬 acceptance** | kk 的 AgentX script 設 `SGLANG_SIMULATE_ACC_LEN=3.51`；throughput 數字是在固定 acceptance length 下量的，不是真實 draft 接受率 |

## 常見誤判

- 把 DSpark 當成 3 層 MTP、每層猜 1 個 token：3 個 stage 是 **串接** 的一個 draft 網路，一次 forward 輸出整個
  5-token block。
- 以為 draft 的 KV 會累積：draft block 的 KV 只在這一步用，ring 只存 committed token 的 `main_x` KV。
- 用 `SGLANG_SIMULATE_ACC_LEN` 的數字推論真實 spec 效益：要量真實 acceptance，必須拿掉這個 env，跑真實資料。
