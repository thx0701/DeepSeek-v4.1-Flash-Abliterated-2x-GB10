# 路線 A：vLLM `sfxnz e22-perf7` ＋ 去限制嫁接 ＋ S7 正式穩定高速配置

除本專案原收錄之 **路線 B（TensorFold 原生 Zig 引擎＋Mia EAQ v1.1 2.9 bpw＋雙 rail RoCE）** 外，2026-12-05 起我們在同組 2× DGX Spark／GB10 上實作並驗收了 **路線 A（[sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark) `e22-perf7` ＋ `drowzeys` FP8 `wo_b_l10_35_1017` 去限制覆層）** 與雙軌 200G RoCEv2 Direct All-Reduce 等單流加速補丁（見 [patches/vllm-e22-c5](../patches/vllm-e22-c5/README.zh-TW.md)）。

2026-12-07（台灣時間）在 20K+ 長上下文 Coding Agent 多輪工具呼叫實測中定位上游 `e22-perf7` 兩項預設缺陷並完成硬化修正，正式推出 **S7 穩定高速配置**（Blackwell 一致性硬化雙軌 RoCE Direct AR ＋ 停用上游長上下文缺陷旗標），同時確認雙機 GB10 維持預設動態 boost（`unlocked`）優於鎖頻。

## 1. 路線 A（S7 正式版）vs 路線 B 怎麼選？

| 面向 | 路線 B：TensorFold 雙 rail RoCE（Mia 2.9 bpw） | **路線 A：`sfxnz e22-perf7` ＋ 去限制 ＋ S7 正式版（2.7 bpw EXL3 + MXFP8）** |
| --- | --- | --- |
| **Cold 64K Prefill（`cached=0`）** | `27.18s`（`2,398 tok/s`） | **`16.98s`（`3,832 tok/s`，快 ~60%）** |
| **短提示 TTFT（`cached=0`）** | `307 ms` | **`141–199 ms`**（S7 實測） |
| **短題程式單流（`matched_short`）** | **`92.64 tok/s`** | **`83.10 tok/s`（峰值 `84.87`，比原版 `A0` 快 `+12.6%`）** |
| **改檔重構單流（`code_edit`，110 行）** | *(未跑同腳本；單流基準 87–93)* | **`95.29 tok/s`**（S7 穩定版；開啟可選 `C5` GPU Suffix 可達 `118.01`） |
| **結構化 JSON 單流（`structured`）** | *(無 xgrammar strict schema)* | **`109.04 tok/s`（原生 xgrammar strict schema）** |
| **20K 長上下文多輪 Agent（`thinking`＋`tools`）** | 已驗證 300K | **5 輪 20K UUID／工具呼叫 100% 精準、`0` 當機（SpecDecode 64.4%–85.7%）** |
| **3-stream 併發總吞吐** | `141.43 tok/s` | **`147.19+ tok/s`**（`A0` 實測；S7 另通過 C2 10K 併發 `2/2 PASS`） |
| **多模態／視窗／KV 容量** | 1M context、32 GiB SSD KV spill 重啟續接 | **1M max_model_len（KV cache 6 GiB＝`1,716,913 tokens` FP8 KV，2026-12-14 起；8 GiB 時為 `2,289,205`，原 500K 時為 `1,990,804`）**、原生 **Vision**、`deepseek-recipe` Gateway 8/8 parity |
| **授權** | Apache-2.0 / MIT | `vllm-exl3` 插件為 **`AGPL-3.0-only`** |

- **主力給 Coding Agent（大量讀檔 16K–256K、多輪工具呼叫、併發、Vision、Strict Schema）**：推薦 **路線 A `S7` 正式版**。
- **主力給極短提示純文字單流、或強依賴重啟 SSD KV 續接／避開 AGPL**：推薦 **路線 B（TensorFold 雙 rail）**。兩條路線現在都支援 1M context。

## 2. 去限制權重嫁接（免重轉）

`sfxnz/DeepSeek-V4.1-Flash-1017-EXL3`（`2.7bpw-mcg-hq`）僅對 routed experts 做 mixed-K EXL3，**完整保留 layers 0–39 原廠 FP8 `attn.wo_b.{weight,scale}`**；因此可直接對 `layers 10–35` 嫁接 [drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) 的 `wo_b_l10_35_1017.safetensors`（`n_edited=52`），且 `model-00047/00048`（190 GB Engram）可直接與既有部署硬連結共享磁碟空間。

## 3. 自研補丁與長上下文穩定修正（S7）

### 項目 2：雙軌 200G RoCEv2 Direct All-Reduce（`roce_direct_ar.{cu,py}`，硬化版）
- 取代 vLLM TP=2 在 decode 期間的 NCCL `all_reduce`（每步 40 層 × 2＋MTP 共 ~82–92 次）：
  - 在 GB10 Coherent UMA 申請零拷貝 `cudaHostAllocMapped` 多槽環形緩衝區（8 slots × 1 MiB），於雙軌 RoCEv2（`roce0,roce1`，自動偵測 IPv4 RoCEv2 GID）註冊為 `ibv_mr`。
  - **4-SM 協同單一 CUDA-Graph 可錄製 kernel（Blackwell 一致性硬化）**：送端以 `st.global.wt.v4.u32`／`st.global.wt.u8` 寫穿＋per-CTA `__threadfence_system()` 確保所有 SM 資料對主機 CPU／NIC DMA 可見後才敲 doorbell → 雙軌 50/50 並行送出 `IBV_WR_RDMA_WRITE`＋inline 尾標記 → **接收端 GPU 直接輪詢尾標記** → 以 `ld.global.cv.v4.u32`／`ld.global.cv.u16`／`ld.global.cv.f32` 繞過 SM L1 避免讀到 `seq - NUM_SLOTS` 舊槽殘留，與 L2 熱 `in_ptr` 向量化加總輸出。
  - 獨立 80 異層（80 distinct layers）CUDA Graph 雙機壓測：`0/400` 誤差（`worst_diff=0.0000`，bit-exact）。
  - `> 1 MiB`（長文 prefill）或非 SUM／非 16B 對齊張量自動回退原 NCCL `GraphEagerRouter`。
- **80× BF16 All-Reduce CUDA Graph 雙機微基準（`bf16/fp16/fp32` `max_abs_diff == 0.0` bit-exact）**：

| Shape（bytes） | NCCL 80× | RoCE-Direct 80× | 單步節省（倍率） |
| --- | ---: | ---: | ---: |
| `M= 1`（10 KB） | `2.049 ms` (`25.6 µs`) | **`0.705 ms` (` 8.8 µs`)** | **`-1.344 ms`（2.91x）** |
| `M= 6`（60 KB） | `2.835 ms` (`35.4 µs`) | **`1.253 ms` (`15.7 µs`)** | **`-1.583 ms`（2.26x）** |
| `M=10`（100 KB） | `3.660 ms` (`45.8 µs`) | **`1.648 ms` (`20.6 µs`)** | **`-2.012 ms`（2.22x）** |
| `M=12`（120 KB） | `3.665 ms` (`45.8 µs`) | **`1.783 ms` (`22.3 µs`)** | **`-1.881 ms`（2.05x）** |
| `M=24`（240 KB） | `5.091 ms` (`63.6 µs`) | **`2.772 ms` (`34.6 µs`)** | **`-2.319 ms`（1.84x）** |

### 上游 `sfxnz e22-perf7` 長上下文缺陷定位與 S7 停用清單（2026-12-07）
在 18K–20K+ 長上下文搭配 `thinking`＋`tools` 多輪實測中，透過 2×2 雙機因子實驗（`A0`、`S1`–`S7`）確認兩類上游預設缺陷：
1. **準確率崩塌根因**：`DSV41_DSPARK_BLOCK2=1` ＋ `DSV41_DSPARK_ADAPTIVE=1`（Block-2 寬圖預測頭在 4K–18K+ 長上下文＋工具／思考下使 SpecDecode 接受率崩跌至 `17.7%`、UUID 損毀與幻覺工具呼叫）。關閉兩者後，4K／14K／18K 測試自 `0/7` 轉為 **`7/7（100%）`**，SpecDecode 回復 **`64.4%–91.9%`**，且少跑 3 層 Block-2 前向反而使 `matched_short` 拉升至 **`83.10 tok/s`**。
2. **長上下文 Prefix-Cache 當機根因**：`DSV41_MHC_DET_OVERLAP=1`（多 stream 非同步競態，在 `CUDA_LAUNCH_BLOCKING=1` 下消失）與 `DSV41_KV_PACKED_GROUPS=1`／`DSV41_SWA_META_FUSED=1`／`DSV41_SWA_META_BATCHED=1`／`PREFIX_CACHE_RETENTION_INTERVAL=4096`，在 `>=14K` prefix cache 命中時會觸發 `cudaErrorIllegalAddress`（HTTP 500 引擎崩潰）。S7 全數關閉（並顯式設 `PREFIX_CACHE_RETENTION_INTERVAL=0` 避免 `run.sh` 預設回退 `4096`）後，`0/11` 當機且保留完整 `1,990,804 tokens` FP8 KV 快取。
3. **實測不採納項目**：
   - **雙機 GB10 鎖頻**：實測 `unlocked`（`52.98 ms/step`）快於 `2200/2400/3003 MHz`（`53.93–54.41 ms/step`，受 55–65W SoC 功耗牆制約），雙機維持預設 `-rgc` 動態 boost。
   - **GPU Suffix 生成區跨段重用**：長段從零寫程式（`scratch_lru_1536`）反降 `-3.4%～-3.8%`，不採納；原版 Prompt 錨定 `gpu_suffix_ext.py` 保留為可選開關（S7 預設 `DSV41_GPU_SUFFIX_EXT=0`）。

## 4. 單流 C1 實機對照（`A0` vs `C5` vs `S7 正式版`）

同一組單流腳本對 Gateway `/v1` 跑 5 種負載（全數 `cached_tokens=0`、每項 3 輪取中位數，單位 `tok/s`）：

| 組別 | 啟用項目 | `matched_short` | `code_edit`（110 行改檔） | `bench code`（從零寫 LRU） | `prose` | `structured` | 長上下文 20K Agent 穩定性 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **A0（原版基線）** | `sfxnz e22-perf7` 預設 | 73.79 | 93.46 | 63.00 | 48.71 | 112.21 | 18K+ UUID 損毀／14K cache 當機 |
| **C1（僅項目 2）** | 雙軌 RoCE Direct AR | 78.09 | 95.32 | 63.82 | **54.81** | **123.53** | 同 `A0` 上游缺陷 |
| **C5（極限改檔版）** | RoCE AR ＋ Prompt 錨定 GPU Suffix | 78.68 (peak 81.51) | **118.01** (peak **118.76**) | **68.14** | 52.72 | 121.58 | 同 `A0` 上游缺陷（需關 Block2） |
| **S7（現行正式版）** | **硬化 RoCE Direct AR ＋ 關閉上游缺陷旗標** | **83.10** (peak **84.87**, **+12.6%**) | **95.29** (`acc=5.68`) | **65.66** (`acc=3.72`) | 43.96 (`acc=2.52`) | 109.04 (`acc=5.88`) | **20K 5 輪 100% 精準、`0` 當機** |

## 5. 上線驗收與未驗範圍（2026-12-07 +0800）

- **已驗**：
  - `/health` `{"gateway":"ok","upstream":"ok"}`；FP8 KV 容量 `1,990,804 tokens`（`3.98x @ 500K`）。
  - 硬化版 `roce_direct_ar.cu` 80 異層 CUDA Graph 雙機壓測：`0/400` 誤差（`worst_diff=0.0000`）。
  - 20K 多輪 Coding Agent 實測（5 輪、`temp=1.0`、`thinking=enabled`、雙 36 字元 UUID＋工具呼叫）：100% 精準、`0` 當機、SpecDecode `64.4%–85.7%`（`acc=4.22–5.29`）。
  - C2 10K 長上下文雙併發壓測：`2/2 PASS`。
  - 單流 `bench_decode`（`code 65.66`／`prose 43.96`／`structured 109.04 tok/s`）、`matched_short`（`83.10 tok/s`）、`code_edit`（`95.29 tok/s`）。
- **未驗**：尚未於 `S7` 重跑 64K/131K 冷啟動 prefill（超 1 MiB 走原 NCCL 路徑，與 `A0` 同底座）與 100K+ 超長多輪滿載長跑。

## 6. 1M context 與同步 Engram（2026-12-12 起）

### 6.1 1M 配置

2026-12-12（台灣時間）把 S7 從 500K 改成 1M。權重、EXL3 2.70 bpw、FP8 `wo_b` 去限制覆層與 FP8 KV cache 都沒換，只改下列啟動參數：

| 參數 | 原 S7（500K） | 現行 S7（1M） |
| --- | --- | --- |
| `--max-model-len` | `500000` | `1048576` |
| `--speculative-config` | `{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy"}` | `{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy"}` |
| `--compilation-config` 的 `cudagraph_capture_sizes` | 依 `k=5` 擷取 | `[1, 3, 4, 6, 8, 9, 12, 16]`（`1` 加上 n=1..4 的 `3n` 與 `4n`） |
| Gateway `DSV41_GATEWAY_MAX_MODEL_LEN` | `500000` | `1048576` |
| `--max-num-seqs` | `4` | `4`（不變） |

當時 KV cache 為 8 GiB，引擎日誌顯示 FP8 KV 容量 `2,289,205 tokens`（單筆 1M 的 `2.18x`）。2026-12-14 起降為 6 GiB，見第 7 節。1M 是輸入與輸出共用的視窗。

### 6.2 長文快取續接的 CUDA 非法記憶體存取

1M 上線前後，正式服務各發生一次引擎退出，Gateway 隨後回 502：

- 500K／`k=5` 在 **27,172 tokens** 的請求中崩潰，1M／`k=3` 在 **110,046 tokens** 的請求中崩潰。
- 兩次最後記錄的 prefill 都只有短尾段（164／222 rows），都帶 Engram `async_c0=1`，隨後在取樣階段回報 `cudaErrorIllegalAddress`。110K 那次另有 NVIDIA Xid 31（GPU MMU fault）。
- 特徵符合「長前綴快取命中後只剩短尾段 prefill」。CUDA 錯誤可能延後回報，現有日誌還不能確定是哪個 kernel 越界。

### 6.3 雙機隔離對照（2026-12-13）

用合成提示重現相同的快取命中邊界，在隔離容器對照原版與同步 Engram：

| 配置 | 27,172 tokens（命中 27,008） | 110,046 tokens（命中 109,824） | 27K 五輪工具 UUID | 雙併發工具 | Strict JSON |
| --- | --- | --- | --- | --- | --- |
| 原版 | UUID 正確，TTFT 0.35 s | UUID 正確，TTFT 0.43 s | 5/5 | 2/2 | 通過 |
| `DSV41_ENGRAM_ASYNC_CHUNK0=0` | UUID 正確，TTFT 0.35 s | UUID 正確，TTFT 0.46 s | 5/5 | 2/2 | 通過 |

兩組都通過，原版這次未重現崩潰。正式服務改用同步 Engram，目的是避開已觀察到的非同步路徑風險，不代表根因已修好。單次 TTFT 不足以推估長期速度差異。

### 6.4 現行正式設定與回退

- 在 [S7 建議環境變數](../patches/vllm-e22-c5/README.zh-TW.md)之外加上 `DSV41_ENGRAM_ASYNC_CHUNK0=0`。上游 `run.sh` 預設為 `1`，要明確覆寫。
- 正式上線後驗收：`/health` 正常、`/v1/models` 回報 `1,048,576`；27,172／110,046 tokens 兩題 UUID 正確，首字約 0.30／0.47 秒；維護與驗收期間雙機沒有新增 NVIDIA Xid。
- 回退：停掉雙機同步 Engram 容器，成對啟動保留的 1M 原版容器；要回 500K，則成對啟動保留的 500K S7 容器。兩個 rank 一定要成對啟停。

### 6.5 未驗範圍

- 1M／`k=3` 還沒重跑第 4 節的全套單流與併發測速，上表速度仍是 500K／`k=5` 的結果。
- 還沒跑滿 1M 的長文與滿載長跑。觸發非法記憶體存取的 GPU kernel 尚未定位。

## 7. 記憶體、穩定性與圖片（2026-12-14 起）

### 7.1 參數變更

| 參數 | 2026-12-13 | 現行（2026-12-14） |
| --- | --- | --- |
| `--kv-cache-memory` | `8589934592`（8 GiB） | `6442450944`（6 GiB），FP8 KV `1,716,913 tokens`＝單筆 1M 的 `1.64x` |
| `--mm-processor-cache-gb` | `0.25` | `0` |

其餘參數、權重與環境變數都與第 6 節相同。兩個 rank 一樣要成對啟停。

### 7.2 為何要降 KV cache：記憶體帳

GB10 的 128 GiB 是 CPU 與 GPU 共用的統一記憶體。開機時韌體保留約 6 GiB，系統可用 121.7 GiB。KV 6 GiB、閒置時：

| 項目 | Head（rank 0） | Worker（rank 1） |
| --- | ---: | ---: |
| 模型權重（EXL3 2.7bpw，總計 189 GiB，兩台各一半） | 96.35 GiB | 96.35 GiB |
| KV cache | 6.0 GiB | 6.0 GiB |
| CUDA graph 與其他 GPU 配置 | 約 1.6 GiB | 約 1.6 GiB |
| 引擎 CPU 端行程 | 約 7 GiB | 約 4.3 GiB |
| 核心 slab、shmem、page table | 約 3 GiB | 約 3 GiB |
| `vm.min_free_kbytes` 保留 | 1 GiB | 1 GiB |
| 閒置可用（`MemAvailable`） | 3.3–3.8 GiB | 4.7–5.0 GiB |

- Head 比 Worker 少約 1.4 GiB：rank 0 另跑 API server、排程、tokenizer 與 Gateway；看圖用的 Vision＋Aligner（約 0.9 GiB）也只在 rank 0 按需載入。
- Engram 兩個約 94 GiB 的檔在 NVMe 隨讀，不常駐記憶體。
- 110K tokens 冷 prefill 會再暫用約 2 GiB。KV 8 GiB 時 Head 閒置只剩約 1.9 GiB、Worker 約 3.1 GiB，長文一來就見底：驅動回報 `NV_ERR_NO_MEMORY`，系統開始用 swap，最後 Worker 整台凍住。KV 6 GiB 時 110K 冷 prefill 期間最低仍有 Head 1.39 GiB、Worker 2.69 GiB。

### 7.3 主機防呆（兩台都要）

- **硬體看門狗**：GB10 有 SBSA Generic Watchdog。在 `/etc/systemd/system.conf.d/` 放一個設定檔寫 `[Manager]`、`RuntimeWatchdogSec=60s`、`RebootWatchdogSec=10min`，執行 `systemctl daemon-reexec`，確認 `/sys/class/watchdog/watchdog0/state` 為 `active`。系統卡住 60 秒會自動重開。
- **panic 後自動重開**：`kernel.panic = 10`（預設 `0`，當機會一直停著）。
- **關 swap**：註解 `/etc/fstab` 的 swap 並 `swapoff -a`。統一記憶體不足時由 OOM 砍行程，不會拖成整台凍住。
- **保留 1 GiB 給核心與驅動**：`vm.min_free_kbytes = 1048576`。若其他配方的 sysctl 檔（例如 `99-*.conf`）也設了這個值，你的檔名要排在最後，否則開機會被蓋回。
- **自動成對拉起**：引擎容器不會自己重啟，建議在第三台機器跑定時檢查：API `/health` 連續兩次失敗、兩台 GPU 都在、雙軌 RoCE 都 `ACTIVE`、兩台都沒有任何引擎容器或 GPU 行程時，才成對啟動兩個 rank；GPU 不見或一小時內重啟超過 3 次就只通知、不動作。實測從兩台引擎停止到恢復約 90 秒。

### 7.4 GPU 韌體開不了機：要拔電冷開機

整台凍住後強制斷電，再暖開機時兩台都出現：

- `nvidia-smi` 回 `No devices found`
- `dmesg` 有 `SEC2 secure boot partition timed out`、`GSP Timeout`（Xid 169／119）、`RmInitAdapter failed! (0x62:0x65:2028)`

暖開機、重載驅動與看門狗都救不了。關機後**把變壓器從插座拔掉 60 秒以上**再開機，兩台都恢復。NVIDIA 論壇同錯誤有案例冷開機無效、最後送修（RMA），所以冷開機兩次仍不行就先收 `nvidia-bug-report.sh` 再聯絡 NVIDIA。

### 7.5 多圖請求 HTTP 500（`Expected a cached item for mm_hash`）

- **現象**：用 coding agent 長對話、上下文累積大量截圖時，一次請求帶約 50 張圖，引擎回 HTTP 500 `Expected a cached item for mm_hash=…`，重試也一樣。
- **原因**：vLLM 圖片前處理快取只有 0.25 GiB。同一個請求裡，舊圖先被判定為「已快取」，處理新圖時又被 LRU 擠掉，回頭查不到就 assert。
- **重現**：一次送 40 張相同的圖、再送「這 40 張＋40 張新圖」，第二次穩定 HTTP 500。
- **修正**：`--mm-processor-cache-gb 0`。代價是每次請求都重新前處理所有圖片，Head 記憶體會隨圖片數下降：40 張新圖＋40 張舊圖實測最低剩 151 MiB。
- **呼叫端建議**：限制每次請求的圖片數。DeepSeek Harness（DSH）的 OpenAI 相容 provider 可設 `maxRequestImages: 30`（預設 50），超過時 DSH 自動把最舊的截圖換成文字。

### 7.6 驗收（2026-12-14）

| 測試 | 結果 |
| --- | --- |
| `/v1/models` | `1,048,576` |
| 110K 長文（冷 prefill 109,946 tokens；續接 110,046 tokens，命中 109,824） | UUID 都正確，首字 21.8 s／0.74 s |
| 40 張圖／40＋40 張圖／同 80 張再送 | 都是 HTTP 200，23.9 s／24.4 s／3.0 s（修正前 40＋40 張 HTTP 500） |
| 短題、看圖短題 | HTTP 200 |
| `NV_ERR_NO_MEMORY`、Xid | 兩台都 0 次 |
| 自動成對拉起 | 模擬兩台引擎停止，第二次檢查成對重啟，約 90 秒恢復 |

### 7.7 未驗範圍

- 還沒跑滿 1M 的長文。500K 以上長文時 Head 記憶體仍可能吃緊，若常跑超長文可再降到 5 GiB（約 1.43M tokens）。
- 一次送幾十張新圖的呼叫端仍可能讓 Head 記憶體不足；swap 關閉後最壞情況是引擎被 OOM 砍掉，再由自動拉起恢復。
- 1M／`k=3`／KV 6 GiB 還沒重跑第 4 節的全套測速。
