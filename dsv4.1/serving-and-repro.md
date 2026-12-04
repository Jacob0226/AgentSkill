# DSV4.1-Flash on MI355X：serving、memory、AgentX 重現

重跑任何 DSV4.1 AgentX benchmark 之前先讀這份。目標數字是 kk 11-25 的結果
（`mi355-4_hc1114_c128re{1,2}_1125`、`c256cm{1,2}_1125`）：

| conc | TTT / GPU | P90 interactivity |
|---|---|---|
| 128 | 274,689 | 57.4 |
| 256 | 417,036 | 40.6 |

TTT/GPU = 結果 json 的 `request_metrics.throughput.per_gpu.total_tput_tps`；P90 =
`request_metrics.latency.intvty.p90`。

**12-03 在 Crusoe 重現**（kk tree + kk tree build 的 router；c256 另外關掉 Engram host staging）：

| conc | TTT / GPU | P90 | vs kk |
|---|---|---|---|
| 128 | 271,836 | 55.1 | 99% / 96% |
| 256 | 391,337 / 395,348 / 399,403（3 次） | 40.0 / 39.9 / 39.6 | 94–96% / 98–99% |

c256 剩下約 5% 可能是 kk 的 `mi355-4` 與 Crusoe 的機器差異（shmem huge pages，見陷阱 3）。

## 平行配置（TP2 DEP2，2 張 GPU 一個 lane）

`--tp 2 --ep-size 2 --dp 2 --enable-dp-attention --enable-dp-lm-head`：

- attention 是 2 個 DP rank，各自有自己的 KV pool 和 scheduler；MoE 是 EP2（每張卡 192 個 routed expert）。
- 不用 all-to-all：`SGLANG_DP_USE_GATHERV=1`、`SGLANG_DP_USE_REDUCE_SCATTER=1`，MoE 前 gatherv、後 reduce-scatter。
- shared expert 每個 rank 本地算（`SGLANG_SHARED_EXPERT_TP1=1`、`SGLANG_DP_SHARED_EXPERT_LOCAL=1`），所以 EP 下 shared fusion 關掉。
- **server 內部把它轉成 `attn_dp_size=2, dp_size=1`**。任何讀 `dp_size` 的外部工具都會以為只有 1 個 rank（見下面的 router 陷阱）。

## GPU memory（每個 rank，c128 run 的 server log）

| 項目 | 值 |
|---|---|
| main model 權重 | 150.59 GB |
| DSpark draft 權重 | 4.14 GB |
| `available_bytes`（給 KV） | 82.23 GB |
| `swa_fixed` | 33.88 GB |
| `bytes_per_full_token` | 1527.25 |
| pool sizes | `full=33,990,400`、`swa=1,680,384`、`c4=8,497,600`、`c128=265,550` |

`c4` / `c128` 是沿用 V4 的欄位名，數值剛好是 `full/4`、`full/128`；V4.1 沒有這兩種 pool，實際的
global KV 是 c1（layer 20）和 c2（layer 2、8、14），見 `csa2-attention.md`。

**SWA pool 大部分是 prefix tail 的預留。** V4.1 沒有設 `swa_full_tokens_ratio`（log 顯示的 0.8 沒有作用），
`DSV4PoolConfigurator` 改用 cap mode（`_resolve_swa_cap_tokens`）：

```
swa_tokens = ceil_256( per_req × max_running_requests / attn_dp + 2 × chunked_prefill + 256
                       + swa_prefix_tails × (128 + 256) )
per_req    = 128 + SGLANG_SWA_EVICTION_INTERVAL(128) × draft_tokens + 256 + decode_alloc
```

`--swa-prefix-tails 4096` 單獨就佔 4096 × 384 = 1,572,864 個 slot，每個 slot 40 層 × 528 B = 21,120 B，
約 33.2 GB，就是 log 的 `swa_fixed=33.88 GB`。一個 cached prefix 只有在它最後一個 window 還有 SWA slot 時
才能重用，所以這個數字決定 radix tree 裡能保留多少個可重用的 session 尾端。

`page_size` 在 GPU 上固定 256（FULL page、SWA page、HiCache page 都是它）；c2 page = 128 slot，index page = 64 slot。
`c128_page_size` 只給 NPU 用。

## HiCache host pools（`--hicache-ratio 4`，全部 mlock）

| pool | layers | 大小 | item bytes / page |
|---|---|---|---|
| swa | 43 | 152.61 GB | 135168 |
| `deepseek_v4_c1` | 1 | 71.79 GB | 135168 |
| `deepseek_v4_c1_indexer` | 1 | 8.70 GB | 16384 |
| `deepseek_v4_c1_indexer_scale` | 1 | 0.54 GB | 1024 |
| `deepseek_v4_c2` | 3 | 107.68 GB | 67584 |
| `deepseek_v4_c2_indexer` | 3 | 13.05 GB | 8192 |
| `deepseek_v4_c2_indexer_scale` | 3 | 0.82 GB | 512 |

合計每個 rank ≈ 355 GB host memory，一個 lane（2 rank）≈ 710 GB，再加 Engram host table。一台機器跑兩個
lane 時 host memory 很緊，container 必須有 `--ulimit memlock=-1:-1 --cap-add IPC_LOCK`。

SWA host pool 是 40 層加上打包進來的 3 個 DSpark draft 層，所以是 43 層。ratio-2 的 pending-pair state 不備份
（page 邊界是偶數，不會有未配對的 token）。`--hicache-size` 對 DSV4 無效，只能用 `--hicache-ratio`。
`page_first_direct` layout 讓一個 host page 連續存一個 FULL page 的所有層；`io_backend=direct` 備份時一次寫全部層，
載入時逐層，attention 讀 KV 前會先 `wait_layer_transfer(layer_id)`。

mlock 由 `pool_host/common.py` 的 `_mlock_host_buffer` 做：成功時 log 印 `Host buffer mlock: ... GiB ... locked`；
失敗時印 `mlock of a ... GiB pinned host buffer ... failed ... grant CAP_IPC_LOCK`。buffer 仍然是 pinned，但可能被換頁。

Radix tree 是 `UnifiedRadixCache`（`hybrid_swa`，`RustUnifiedTreeCore`）。

## SWA Bounded Replay 在 server 上的行為

**Decoder replay（`--enable-decoder-swa-bounded-replay`，AgentX 有開）**

- `DeepseekV4Model` 設 `late_layer_start = max(kv_source_layer_ids) = 20`。extend batch 裡，layer 20 先對所有 row
  寫 c1 KV 和 index K（`write_tail_source_kv`），layer 20-39 再只跑每個 request 最後 128 個 extend row
  （`LateLayerTail`、`enter_late_layer_tail`）。
- 要 prompt logprob 或 full hidden state 的 request 會整段跑（`_late_layer_whole_extend`）。
- prefix 命中時，`_req_radix_key` 把 match 長度限制在 `len(prompt) − 128`，再往下對齊到 256，所以
  **每次命中都會重新 prefill 128 – 383 個 token**，用來重建 decoder 各層的 SWA。
- HIP 上 `DecoderReplayTail` 的 tail CUDA graph 只在 `attn_dp_size == 1` 時建；DEP2 下 tail 是 eager 跑的。
- 數值上與完整 prefill 不完全相同（help 文字：Not numerically equivalent to full prefill）。

**Encoder replay（`--enable-encoder-swa-bounded-replay`）**：`validate_deepseek_v41_features` 在 ROCm + DP attention
時直接拒絕，所以 AgentX 的 DEP2 設定不能開。它會把 target 層的 SWA 改成 per-request ring（`RequestWindowMemory`），
radix tree 只存 c1 / c2 KV，命中時用所有 40 層 replay 最後 ≤128 個 token。

## AgentX 環境

### Image 與 sglang tree

| 項目 | 值 |
|---|---|
| image | `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202`（12-03 rerun 用的；sglang 由 `SRC` 覆蓋成 kk tree） |
| sglang tree | kk 的 `kkHuang-amd/sglang` branch `kk/dsv41-1123` @ `88894091e9`（main `d1051b47bf` + 17 commits） |
| aiter | `581579ab5`，加上 `pa_mqa_logits_fp4_prefill.py` 的 `@lru_cache(maxsize=32)` → `@cache` patch（否則 AgentX 的變動 shape 會 GPU memory access fault） |
| router | **kk tree 的 `sgl-model-gateway` build 的 `sglang_router`**（版本號標 0.3.2，但不是 PyPI 的 0.3.2），`python3 -m sglang_router.launch_router`（見陷阱 1） |
| script | `/shared_nfs/jacchang/dsv41_1125/agentx_dsv41_dep2_hiconc_kkr.sh`（kk 的 script，只多了 `ENGRAM_LAYOUT`、`ENGRAM_HOST_STAGING` 兩個開關） |

安裝 router（在 container 裡，約 5 分鐘；`build_kk_router.sh` 會把 tree 複製到 `/tmp` 再 `maturin build --release`）：

```bash
bash /shared_nfs/jacchang/dsv41_1125/build_kk_router.sh   # 或直接用已 build 好的 wheel：
pip install --no-deps --force-reinstall \
  /shared_nfs/jacchang/dsv41_1125/kk_router_wheel/sglang_router-0.3.2-cp38-abi3-manylinux_2_39_x86_64.whl
```

用法：

```bash
S=agentx_dsv41_dep2_hiconc_kkr.sh; X="SRC=/sgl-workspace/sglang_88894/python AITER=/sgl-workspace/aiter"
env $X CONC=128 GPUS=0,1 PORT=1767 TAG=my_c128 bash $S
env $X ENGRAM_HOST_STAGING=0 CONC=256 GPUS=0,1 PORT=6767 TAG=my_c256 bash $S
DRY_RUN=1 ...   # 只印 env 與 server / router 指令
```

Port：router 在 `PORT`、server 在 `PORT+1`、router metrics 在 `PORT+10000`。**同時跑的 lane 一定要用不同 `PORT`**：
aiperf 的 venv 在 `$RUNTIME_ROOT/p$PORT`（NFS），兩條 lane 同 port 會同時重建同一個 venv，benchmark 起不來
（stale file handle）。node 150 的宿主機有別的服務佔 5001，`PORT=4767` 會因 `dist_init_port 5001` 起不來，1767 可以。

### 重要 env 與 flag

| 類別 | 設定 |
|---|---|
| KV layout | `SGLANG_DSV4_KV_LAYOUT=v41_new`、`SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8`（main KV 存 FP8） |
| mHC | `SGLANG_HIP_DSV41_MEGA_MHC=1`、`..._MAX_ROWS=65536` |
| Indexer | `SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL=1`、`SGLANG_HIP_FP4_INDEXER_ROWGROUP=1`、`SGLANG_HIP_DSV41_INDEX_K_PAGE8=1`、`SGLANG_HIP_DSV41_RADIX_TOPK=1` |
| Attention | `SGLANG_HIP_DSV41_Q_ROPE_QUANT=1`、`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=0` |
| MoE | `SGLANG_HIP_DP_ROUTED_MXFP8_GATHER=1`（含 prefill）、`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1`、`SGLANG_HIP_SILU_MXFP8_FLYDSL=1`、`SGLANG_OPT_HIP_FLYDSL_MXFP8=1` |
| DP | `SGLANG_HIP_DP_FUSED_PAD_GATHER=1`、`SGLANG_HIP_DP_MASK_PAD_TOPK=1`、`SGLANG_ENABLE_DP_GATHER_FP8=1` |
| Engram | `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`、`SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared`；kk 的 c256 加 `SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1`，**Crusoe 上要設 0**（陷阱 3） |
| DSpark | `SGLANG_SIMULATE_ACC_LEN=3.51`（模擬 acceptance）、`--speculative-algorithm DSPARK --speculative-dspark-block-size 5` |
| Prefill | c128：`SGLANG_PREFILL_ADAPTIVE_CHUNK_BASE=8192`、`..._WAIT_MS=40000` + `--prefill-delayer-mode coalesce`、`--prefill-decode-interval 10`；c256：固定 chunk、PDI 12 |
| Scheduler | `--schedule-policy shortest-prefill-first`、`--load-balance-method total_requests`、`--chunked-prefill-size 32768`（每 rank 16k） |
| CUDA graph | decode graph bs 64（c128）/ 128（c256）；`--cuda-graph-backend-prefill disabled` |
| HiCache | `--enable-hierarchical-cache --hicache-ratio 4 --hicache-io-backend direct --hicache-mem-layout page_first_direct --hicache-write-policy write_back` |

### 另一條路：main + PR stack

base main `38fe63b188` + 本地 fix `b5bc56aad4`，再疊 10 個 PR（`merge_prs.sh`）：

| PR | 主題 |
|---|---|
| [#51265](https://github.com/sgl-project/sglang/pull/51265) | prefill coalescer（有 `_shortest_prefill_work` staticmethod crash，要本地 fix） |
| [#51266](https://github.com/sgl-project/sglang/pull/51266) | pad rows |
| [#51267](https://github.com/sgl-project/sglang/pull/51267) | Mega-mHC |
| [#51268](https://github.com/sgl-project/sglang/pull/51268) | OPUS decode + RoPE Q quant |
| [#51269](https://github.com/sgl-project/sglang/pull/51269) | routed MXFP8 |
| [#52769](https://github.com/sgl-project/sglang/pull/52769) | OPUS MQA logits |
| [#52770](https://github.com/sgl-project/sglang/pull/52770) | Engram host staging |
| [#53023](https://github.com/sgl-project/sglang/pull/53023) | prefill kernels |
| [#53528](https://github.com/sgl-project/sglang/pull/53528) | DSpark verify |
| [#52771](https://github.com/sgl-project/sglang/pull/52771) | adaptive budget、draft |

## 已知陷阱

### 1. Router 把所有 request 送到 DP0（12-02 throughput 只有一半的原因）

- 1124 / 1202 image 都 **沒有** `sglang_router` Python module，只有 `/usr/local/bin/sgl-router`（Rust 0.1.0，CLI 不相容，需要 `--model-id`）。
- `pip install sglang-router` 會裝到 0.3.2（專案已改名 `smg`）。它用 `--dp-aware` 時讀到 `dp_size=1`，只建 1 個 worker，每個 request 都帶 `data_parallel_rank: 0`。
- kk tree 的 `protocol.py` `_migrate_deprecated_dp_rank` 把它轉成 `routed_dp_rank`，`DataParallelController.maybe_external_dp_rank_routing` 就全部送 DP0，DP1 只收到 warmup。
- main `38fe63b188` 已移除 `data_parallel_rank`，所以 PR stack 沒有中招，但它是 server 端 round-robin，沒有 cache-aware。
- kk tree 開 DPA 時 `/server_info` 回 `dp_size=1, attn_dp_size=2`（tree 裡 `docs/docs/advanced_features/dp_dpa_smg_guide.mdx`）。kk tree 的
  `sgl-model-gateway/src/core/steps/worker/local/discover_metadata.rs` 用 `num_dp_ranks() = dp_size × attn_dp_size`，所以會建 2 個 worker。
  lmsysorg release image 和舊 sgl-dev image 內建的都是 PyPI 0.3.2，同樣會壞。

### 2. `smg` 1.15 會把 session 換到另一個 rank

- `smg==1.15.0` 會建 `@0`、`@1`，但同一個 session 依序發出的 request 有 25%（c128）/ 39%（c256）被換 rank，換過去的 request cached 只有 82–88%，佔所有新 prefill token 的 44–49%。
- 把 `--balance-abs-threshold 1000000 --balance-rel-threshold 100` 關掉 spill 也一樣（24.8%），不是 spill gate 造成的。
- 結果：c128 170k / c256 270k（kk 的 62% / 65%）。
- **修法**：用 kk tree build 的 `sglang_router`（舊式 radix-tree cache_aware，只有 `max−min > 64` 且 `max > 1.5×min` 才 spill），
  參數照 kk 的 script（`--policy cache_aware --dp-aware --max-tree-size 2147483648 --connect-timeout-secs 900 ...`）。
  換 rank 0.3%，cached 94–95%。InferenceX 官方 recipe（[#5034](https://github.com/SemiAnalysisAI/InferenceX/pull/5034)）也是 `frontend: sglang-router`，
  srt-slurm 直接跑 image 裡的 `python -m sglang_router.launch_router`。

檢查方法：request log 每行 `"request.finished"` 有 `obj.routing_key`（session）與 `obj.routed_dp_rank`，依時間排序後算同一個 key 換 rank 的比例
（`/shared_nfs/jacchang/dsv41_1125/tools/switch.py <result_dir>...`）。不要把這個 script 放在 `/tmp`：`/tmp/re.py` 會蓋掉標準函式庫。

### 3. Engram host staging 在 Crusoe 上是負的（c256）

- **Engram**：DSV4.1 的 n-gram 記憶表，每層約 96 GB，`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` 時放在 host memory，GPU 透過 `cudaHostRegister` 直接讀。每個 prefill token 都要 hash 出 row id、讀一列 row。
- **Host staging**（`SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1`，`sglang/srt/layers/engram_staging.py`）：scheduler 在 forward 之前，用 16 個 CPU thread 先把這批 extend token 的 row 從 host table gather 到 pinned buffer，再在 side stream copy 到 GPU；layer 只做 dequant。設計目的是「沒有 ATS 時 GPU 隨機讀 host row 很慢」。只對 `shared` layout 生效，gather 是同步的，在 scheduler thread 上做。
- 設 0 時 lookup 回到 forward 裡，由 GPU 直接讀 host table（c128 一直是這樣）。
- Crusoe 的 `transparent_hugepage/shmem_enabled=never`，`shared` table（memfd shmem）拿不到 huge pages，server log 會印 `0 MiB in huge pages (0%). No huge pages: expect ~10x slower lookups`。staging debug log（`SGLANG_DEBUG_ENGRAM_STAGING=1`）每個 16k-token batch hash 4.4 ms + gather 9.7 ms。
- 同一台 node 150：staging 開 362,084、關 391,337（+8%）。kk 的 `mi355-4` 可能有 huge pages，staging 才有利。換機器前先看 server log 的 huge pages 那一行，c256 兩種都試。
- `per_rank` layout（anonymous memory + `MADV_HUGEPAGE`，THP `enabled=madvise` 時拿得到 huge pages）在 Crusoe 上 3/3 次卡在 weight loading：32 個 loader thread 卡在 `libamdhip64` 的 mutex，拿著 mutex 的 thread 停在 HIP 內的 syscall。不要用。

詳見 `/shared_nfs/jacchang/dsv41_1125/why_slow_1202.md`。

### 4. 其他

- **memlock**：不是 12-02 變慢的原因，但沒有 `--ulimit memlock=-1:-1` 時 HiCache 的 mlock 會失敗。
- **aiter `@lru_cache(maxsize=32)`**：沒 patch 會在 AgentX 長跑中 GPU memory access fault。
- **node 狀態**：同一台機器上的其他 container 吃掉 host memory 時，HiCache 和 Engram host table 會互搶；跑之前先 `free -g`、`docker ps`。
- **砍 process**：`pkill -f <pattern>` 的 pattern 出現在自己的 `bash -c` 指令裡時會把自己砍掉。用 script 檔（例如 `kill_tree.sh`、`kill_gpus.sh`）砍特定 lane，不要 `pkill python3`（會砍掉同一個 container 裡的其他 lane）。

## 重跑前檢查清單

1. `python3 -m sglang_router.launch_router --help` 要能跑，而且 `sglang_router` 是 kk tree build 的 wheel（`pip show sglang-router` 的 Location 是 `/opt/venv/...`，安裝來源是 `kk_router_wheel/`）。PyPI 的 0.3.2 和 `smg` 都不行。
2. `python -c "import sglang; print(sglang.__file__)"` 指向 `SRC`（例如 `/sgl-workspace/sglang_88894/python`）。
3. `grep -n prefill_delayer_mode $SRC/sglang/srt/arg_groups/fields/schedule.py`：有結果才是 kk tree（`server_args.py` 本身 grep 不到）。
4. aiter 的 `pa_mqa_logits_fp4_prefill.py` 是 `@cache`。
5. container 有 `--ulimit memlock=-1:-1 --cap-add IPC_LOCK`。
6. router 起來後，`router.log` 有 `Activated 2 worker(s)`。
7. 跑了幾分鐘後，DP0 和 DP1 的 prefill batch 數要差不多：`rg -c ' DP0 .*Prefill batch' server.log` 與 `rg -c ' DP1 .*Prefill batch' server.log`（12-03 smg run：c128 3401 / 3310、c256 5205 / 5087）。DP1 只有個位數就是 router 壞了。
8. warmup 時跑 `tools/switch.py`：換 rank 要 < 1%（smg 1.15 是 17–39%）。正式量測時 aiperf 的 `srv prefix_cache_hit` 應在 94–96%。
9. c256：server log 的 `engram host table layer 1` 那一行 huge pages 是 0% 時，設 `ENGRAM_HOST_STAGING=0`。
10. 同時跑的 lane 用不同 `PORT`。
