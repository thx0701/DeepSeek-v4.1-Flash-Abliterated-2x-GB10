# 2026-12-20 現行主力配方（`1214` 版本）：Wave 14.2＋`0150` cuBLASLt＋`0151–0155` 調優版

> **模型版本已升級至 `1214`（取代舊版 `1017`）**：`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw`
>
> **調優後 E4 最新速度**（2× DGX Spark，`temperature=0`、`cached=0`）：Matched Short **`110.70 tok/s`** ｜ Matched Context TTFT **`0.641s`** ｜ 繁中 Prose **`56.34 tok/s`** ｜ 4 併發 **`192.64 tok/s`**（max SSE gap `262.3ms`）｜ 40.7K / 105.5K 冷 Prefill **`5,530 / 5,855 tok/s`** ｜ 3×85K 熱快取切換 TTFT **`0.316s`** ｜ `tool_choice="none"` 快取 **`98.9%`** ｜ 核心 `5/5`＋擴大 `12/12` 全過。

本文件說明 2026-12-20 起於雙 DGX Spark／GB10（各 128 GiB UMA、雙軌 200GbE RoCEv2）正式上線的新主力配方（**`1214` 版本，已取代前代 `1017`**）：以 [`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)（Wave 14.2 / PR #116）原生 TensorFold Zig 引擎，疊加 [patches/wave14-2-derisked-cublaslt](../patches/wave14-2-derisked-cublaslt/README.zh-TW.md) 補丁包，載入去限制權重 [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw)（171.37 GiB）。

## 1. 為什麼切換至 Wave 14.2 ＋ `0150` ＋ 2.5bpw DERISKED

相較於前代 vLLM `e22-perf7`（2.70bpw 1017）與 Mia TensorFold（2.90bpw 1017/1214），這組配方同時解決了三個痛點：

1. **記憶體餘裕大幅提升**：2.5bpw EXL3 v3 權重在雙機分攤後，冷啟動閒置 `MemAvailable` 高達 **Head `17.2 GiB`／Worker `17.9 GiB`**（31K prefill ＋ 42 個 row graphs 後仍剩 **`12.9 GiB`／`14.3 GiB`**），遠離前代 vLLM 僅 3.1 GiB 瀕臨 OOM 凍機的紅線。
2. **補齊 Wave 14.2 的 float-linear 速度瓶頸**：直接以 Wave 14.2 載入 Mia 2.5bpw（開 `TF_DSV41_FLOAT_LINEAR=1`）時，`.plain` 層預設走 FP64 Triton `_plain` kernel，單流 code decode 僅 `72.8 tok/s`、verify 64 rows 達 `469.5 ms`。套用本倉 `0150-osslab-fast-plain-bf16-cublaslt.patch` 後，verify 16/64 rows 暴衝 **2.22×／2.86×**，Matched Short 單流創雙 GB10 歷史新高 **`109.64 tok/s`**、Matched Context **`112.87 tok/s`**、68K 冷 Prefill **`4,690.9 tok/s`**。
3. **一次兼具 1M 視窗、8 併發槽、原生 Vision、Tool Calling 與思考模式**：KL-clean 8K prefill 預設，免改模型即可同時提供 OpenAI Chat 與 Anthropic `/v1/messages` 相容介面。

## 2. 核心版本與執行參數

| 項目 | 設定值 |
| --- | --- |
| 引擎基底 | `jayleaton/deepseek-v41-tensorfold-spark` @ `cf71d81`（Wave 14.2，含 PR #116 / #117） |
| 疊加補丁 | `0148`–`0150` cuBLASLt ＋ 移植 Mia `v1.5.0`/`v1.5.1` 補丁 `0151–0155`（`config/tensorfold.patches = 0155`，`config/tensorfold.tree = dd30e183a780cad265d351ba9b1a3bfe0dbec822`，`LIBPROOF PASS`） |
| 權重來源 | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw`（SHA `39a7fb0eab3928c3542736e44738dcc3071d818e`，171.37 GiB，66 檔全數 SHA256 驗證） |
| 必備預處理資產 | 對應 `2.5bpw` 產生之 `engram-token-map.bin` ＋ 113/113 `sm_121` Triton AOT cubins |
| 執行期旗標（調優後 E4） | `TF_DSV41_FLOAT_LINEAR=1`、`TF_DSV41_SLOTS=8`、`TF_DSV41_CONTEXT=1048576`、`TF_DSV41_POOL_TOKENS=1800000`、`TF_DSV41_SESSION_RAM_MIB=2048`、`DOCKER_SECCOMP=config/seccomp-io-uring.json`、`TF_DSV41_ENGRAM_DEDUP=1`、`TF_DSV41_TOKEN_CACHE=1`、`TF_DSV41_PF_DENSE_FP8=1`、`TF_DSV41_MHC_PF_FP8_COMM=1`、`KV_SPLIT=0`、`--max-tokens 262144`、`TF_DSV41_DEFAULT_EFFORT=high`、`STALL_EXIT_S=300`、`TF_DSV41_VISION_ADDR=127.0.0.1:18950` |
| Vision Sidecar | `nvcr.io/nvidia/pytorch:26.07-py3` 跑 `vision_encoder.py`（`--preload --cache-mib 0 --max-images 50 --max-rows 40000`，含 EXIF 轉正與隔離子行程 `jpeg_recovery.py`） |
| 啟動日誌關鍵確認 | `plain_blas: cuBLASLt BF16 Tensor Core GEMM enabled`、`ext-verbs/TD inline<=924B`、`skip_ix=true 8 tables`、`io_uring on` |

> **切換映像後請清除舊 `calib-zig`**：讓 Wave 14.2 重新量測 cuBLASLt 下的 verify 延遲表，投機解碼深度才會對應新速度曲線最佳化。

## 3. `0150` cuBLASLt 補丁前後同機實測對照（同一份 2.5bpw DERISKED 權重）

### Calibration Verify 延遲（ms）

| Verify 批次行數 | 補丁前（FP64 Triton `_plain`） | **補丁後（`0150` cuBLASLt BF16）** | 加速倍率 |
| --- | ---: | ---: | ---: |
| 1 row | `25.6 ms` | **`23.2 ms`** | `1.10×` |
| 4 rows | `49.4 ms` | **`33.1 ms`** | `1.49×` |
| 8 rows | `80.5 ms` | **`42.9 ms`** | `1.88×` |
| 16 rows | `136.2 ms` | **`61.2 ms`** | **`2.22×`** |
| 32 rows | `249.1 ms` | **`98.2 ms`** | **`2.54×`** |
| 64 rows | `469.5 ms` | **`164.4 ms`** | **`2.86×`** |

### 單流 Decode 與 Greedy 正確性對照（`temperature=0`）

| 測試題 | 補丁前（FP64 `_plain`） | **補丁後（`0150` cuBLASLt）** | 速度提升 | 正確性核對 |
| --- | ---: | ---: | ---: | --- |
| `code`（200 tok） | `72.80 tok/s`（TTFT `0.245s`） | **`105.29 tok/s`**（TTFT `0.159s`） | **`+44.6%`** | 完整可執行 Python（1-ULP 近同分型別標註微調） |
| `math`（128 tok） | `73.27 tok/s`（TTFT `0.412s`） | **`110.32 tok/s`**（TTFT `0.188s`） | **`+50.6%`** | **SHA256 完全一致**（`a8edbda3ee19`） |
| `zh`（95 tok） | `40.99 tok/s`（TTFT `0.308s`） | **`59.66 tok/s`**（TTFT `0.163s`） | **`+45.5%`** | 語意一致（1-ULP 句尾用詞微調） |
| `think`（Fibonacci 15） | `61.77 tok/s`（TTFT `0.472s`） | **`110.66 tok/s`**（TTFT `0.233s`） | **`+79.1%`** | 最終答案完全一致（`610`） |
| `json`（19 tok） | `65.85 tok/s`（TTFT `0.415s`） | **`84.49 tok/s`**（TTFT `0.218s`） | **`+28.3%`** | **SHA256 完全一致**（`a406418c9e68`） |

## 4. 真實跨平台對比：2× DGX Spark（2.5bpw）vs Mac Studio M3 Ultra 512G（oQ4e）

同條件（`temperature=0`、`top_p=1`、SSE 串流、`cached_tokens=0`）對比本配方與 **Apple Mac Studio M3 Ultra 512G**（`oMLX 0.8.6rc2`＋`omlx-steer` 去限制＋`DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` 476.8 GiB）：

### 速度對比（關思考）

| 測項 | **2× DGX Spark（Wave 14.2＋0150＋2.5bpw）** | Mac Studio M3 Ultra（oMLX oQ4e） | GX10 相對 Mac |
| --- | ---: | ---: | ---: |
| **Matched Short（103→256 tok，3 輪中位）** | **`109.64 tok/s`**（TTFT `0.342s`） | `58.63 tok/s`（TTFT `0.875s`） | **1.87×**（TTFT 2.56× 快） |
| **Matched Context（1,735→128 tok，3 輪中位）** | **`112.87 tok/s`**（TTFT `0.708s`） | `70.73 tok/s`（TTFT `3.628s`） | **1.60×**（TTFT 5.12× 快） |
| **繁中技術論述 Prose（→256 tok，2 輪中位）** | **`59.56 tok/s`**（TTFT `0.352s`） | `43.63 tok/s`（TTFT `0.996s`） | **1.37×**（TTFT 2.83× 快） |
| **2 路併發程式碼（2×256 tok，2 輪中位）** | 總吞吐 **`140.11 tok/s`**（單路 `76.98`） | 總吞吐 `69.48 tok/s`（單路 `42.55`） | **2.02×**（單路 1.81×） |
| **26.6K 冷 Prefill（`cached=0`）** | **`4,554.1 tok/s`**（TTFT `5.85s`，PASS） | `1,023.6 tok/s`（TTFT `25.69s`，PASS） | **4.45×** |
| **68.1K 冷 Prefill（`cached=0`）** | **`4,690.9 tok/s`**（TTFT `14.52s`，多一 `-`） | `1,064.6 tok/s`（TTFT `63.22s`，PASS） | **4.41×** |
| **長鏈思考（4,096 tok `code_3_expr`）** | **`79.44 tok/s`**（51.8s） | `24.45 tok/s`（183.4s） | **3.25×** |

### 準確性對比（26 題客觀自動評分：`exec()` 實跑斷言／精確數學／長文多針／結構化／視覺）

| 類別 | **2× DGX Spark（2.5bpw）** | Mac Studio（oQ4e） | 觀察 |
| --- | ---: | ---: | --- |
| 演算法與系統 Python 程式實跑（10 題，有效 8*） | **7 / 10**（有效 **7 / 8**） | **8 / 10**（有效 **8 / 8**） | 兩端在開思考的 `code_3_expr`／`hard_2_cron` 均耗盡於思考鏈；改關思考後兩端皆過 `code_3_expr`，`hard_2_cron` Mac 821 tok 通過、GX10 寫法較冗長於 1500 tok 截斷 |
| 高難度數學、數論、組合與邏輯（8 題，`thinking=True`） | **8 / 8（100%）** | **8 / 8（100%）** | CRT、`13^2025 mod 97`、錯排、格點、遞迴、6 條件座位邏輯、排容、二部圖生成樹全對，GX10 快 1.5–2× |
| 長文檢索與多針計算（25.7K / 66.6K tok，3 題） | **3 / 3（100%）** | **3 / 3（100%）** | 25.7K NIAH、66.6K 三針分散數值加總、66.5K 同 Key 更新三次取最新值全對（GX10 14.5–15.8s vs Mac 95–125s） |
| 嚴格 JSON / 多工具呼叫 / 零簡體台灣繁中（3 題） | **3 / 3（100%）** | **3 / 3（100%）** | 兩端全滿分 |
| 多模態視覺 PNG（2 題） | **2 / 2（100%）** | **2 / 2（100%）** | 純藍圖與紅綠上下分區圖兩端全對 |
| **總計** | **23 / 26**（有效 **23 / 24 = 95.8%**） | **24 / 26**（有效 **24 / 24 = 100%**） | 另在測速段 68.1K NIAH：Mac 一字不差，GX10 於隨機碼多出一個連字號（`OSS-LAB-...`） |

## 5. `B0 → E1 → E2 → E3 → E4` 設定調優與 `0151–0155` 補丁 A/B 實測

在 `0150` 上線後進一步對容器 `io_uring`、KV Pool、RAM 熱快取、FP8 Prefill、Mia `v1.5.0`/`v1.5.1` 精選補丁（`0151–0155`）與 Vision 截斷 JPEG 恢復進行同條件 A/B 實測，**只保留確定有效且零精度退化的項目（E4）**：

| 測項（`temperature=0`） | **B0（`0150` 原基準）** | **E1（設定零損）** | **E2（＋FP8 Prefill）** | **E3（v2＋CPUSET/MINB4）** | **E4（最終擇優上線）** | **E4 相對 B0** |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Matched Short（103→256）** | `108.74 tok/s` | `110.27 tok/s` | *(負載干擾)* | `108.43 tok/s` | **`110.70 tok/s`** | **+1.8%（歷史新高）** |
| **Matched Context TTFT** | `0.7167s` | `0.7171s` | `0.7304s` | `0.6433s` | **`0.6408s`** | **-10.6% TTFT** |
| **繁中 Prose（→256）** | `55.79 tok/s` | `54.67 tok/s` | *(負載干擾)* | `54.08 tok/s` | **`56.34 tok/s`** | **+1.0%（歷史新高）** |
| **4 路併發程式碼（4×256）** | `194.55` / `263.1ms` | `193.90` / `271.0ms` | `163.47` / `263.3ms` | `187.04` / `282.9ms` | **`192.64` / `262.3ms`** | gap 最低（較 E3 奪回 `+5.6`） |
| **40.7K 冷 Prefill** | `4,417.3` (`9.21s`) | `4,517.3` (`9.01s`) | `5,499.0` (`7.40s`) | `5,564.1` (`7.31s`) | **`5,530.2 tok/s` (`7.36s`)** | **+25.2%（PASS）** |
| **105.5K 冷 Prefill** | `4,527.3` (`23.30s`) | `4,610.5` (`22.88s`) | `5,563.6` (`18.96s`) | `5,897.1` (`17.89s`) | **`5,854.5 tok/s` (`18.02s`)** | **+29.3%（PASS）** |
| **100K 三針加總 Prefill** | `4,510.3` (`22.37s`) | `4,567.6` (`22.09s`) | `4,733.8` (`21.31s`) | `5,832.6` (`17.30s`) | **`5,812.8 tok/s` (`17.36s`)** | **+28.9%（PASS）** |
| **3×85K 多對話切換 TTFT** | `0.601s / 0.607s` | `0.307s / 0.301s` | `0.438s / 0.422s` | `0.314s / 0.309s` | **`0.316s / 0.316s`** | **-47.4%（1.9× 快）** |
| **`tool_choice="none"` 快取** | `0 / 472` (`0.656s`) | `0 / 472` (`0.416s`) | `0 / 474` (`1.312s`) | `2,592 / 2,619` (`0.291s`) | **`2,592 / 2,622` (`0.294s`)** | **0% → 98.9%（2.2× 快）** |
| **Vision PNG / 截斷 JPEG** | PASS / **FAIL** | PASS / **PASS** | PASS / **PASS** | PASS / **PASS** | **PASS / PASS** | 隔離子行程恢復 |
| **客觀準確性回歸** | 核心全過 | 核心全過（SHA 一致） | 核心 `5/5` | 核心 `5/5`＋擴大 `12/12` | **核心 `5/5`＋擴大 `12/12`** | **100% 滿分無退化** |
| **壓測後 `MemAvailable`** | `7.45 / 9.65 GiB` | `11.05 / 12.79 GiB` | `8.46 / 9.44 GiB` | `11.56 / 12.95 GiB` | **`11.43 / 12.92 GiB`** | 餘裕充裕 |

- **實測捨棄**：`CPUSET_CPUS=6-10,15-19` 與 `TF_DSV41_DENSE3_MINB4=1`（引擎本身已自動把 RoCE proxy/bulk/plan-link 綁於 X925 大核，強制鎖核反而讓 Engram 8-thread LUT decode 併發搶核而掉速）。

## 6. 尚未驗證範圍

- 尚未執行 131K–1M 滿窗壓測、8 併發滿槽長文壓測與 24 小時連續高負載 soak test。
- 補丁 `0150–0155` 僅在 `jayleaton` Wave 14.2（`cf71d81`）＋ `2.5bpw DERISKED` 雙 GB10 上實測通過；升級上游新 commit 時需確認 `cuda_weights.zig`、`float_linear.zig`、`roce_verbs.zig` 與 `block_prefetch.zig` 上下文是否變動。
