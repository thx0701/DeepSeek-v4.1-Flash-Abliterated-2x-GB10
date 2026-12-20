# Wave 14.2（PR #116）＋ Mia 2.5bpw DERISKED ＋ `0150` cuBLASLt ＋ `0151–0155` 補丁包

本目錄收錄在 [`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)（Wave 14.2，基準 commit `cf71d81`，含 PR #116 / #117）上執行 **`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw`** 並啟用 cuBLASLt BF16 Tensor Core 加速、Mia `v1.5.0`/`v1.5.1` 精選補丁與 Vision 截斷 JPEG 恢復所需的補丁包、側車檔案與成對啟動腳本。

## 補丁與檔案清單

| 檔案 | 來源與用途 |
| --- | --- |
| `0148-mia-float-linear-engram-wkv.patch` | 移植自 Mia 配方：讓 `TF_DSV41_FLOAT_LINEAR=1` 同時支援 `engram.wkv` 以 BF16 float-linear 載入，解決 Mia EXL3 v3 權重在 Wave 14.2 上 `UnsupportedProjection` 錯誤 |
| `0149-mia-exl3-v2-markov-and-ape.patch` | 移植自 Mia 配方：忽略 `.attn.compressor.ape` 並支援 `markov_head.markov_w1/w2` 張量命名 |
| `0150-osslab-fast-plain-bf16-cublaslt.patch` | **OSSLab 整合補丁**：移植 Mia `0005`（cuBLASLt BF16×BF16→FP32 累加）＋ `0079`（`4×8 MiB` per-stream 預配 workspace）至 Wave 14.2，取代原本慢速的 FP64 Triton `_plain` kernel |
| `0151-mia-0111-roce-td-ext-verbs-inline.patch` | 移植自 Mia `v1.5.0`（`0111`）：雙軌 RoCEv2 啟用 Thread-Domain、extended verbs 與 `<=924B` inline RC writes，並以 `inflight_wait_ns` 對齊 Wave 14.2 `roce_verbs.zig` |
| `0152-mia-0112-decode-l2pf-skip-ix.patch` | 移植自 Mia `v1.5.0`（`0112`）：對接 Wave 14.2 `block_index.iotaSelects`，於短文 decode 略過未使用 `ix_wq_b`（8 張 `s.L*.pf.x.noix` 表） |
| `0153-osslab-engram-iouring-flush-hardening.patch` | **OSSLab 整合補丁**（概念對應 Mia `0113`）：Engram `io_uring` 的 `drain()`／`wait()` 改經 `flushRing()` 完成提交屏障，避免部分送出後卡死 |
| `0154-mia-0114-tool-choice-none-keep-prompt-tools.patch` | 移植自 Mia `v1.5.1`（`0114`）：`tool_choice="none"` 時於 rendered prompt 保留 tools 定義（禁止模型呼叫），維持 prefix cache 命中（實測 `0% → 98.9%`） |
| `0155-mia-0117-deliver-decode-before-finals.patch` | 移植自 Mia `v1.5.1`（`0117`）：在執行 joiner 的 `runFinals()` 前先 flush 活躍 decode stream 的新 token（`deliverReady`），降低併發 SSE gap |
| `vision/jpeg_recovery.py`、`vision/image_processor.py` | 移植自 Mia `v1.5.0`：EXIF 自動轉正 ＋ 以獨立 CPU-only 子行程安全恢復截斷 JPEG，避免污染主行程 Pillow 全域旗標 |
| `start-pair.sh` | 脫敏參數化雙機成對啟停腳本（含 `dsv41-vision` sidecar 啟動、雙機 `--detach` 與 `/health` 健康等待） |

## 關鍵相容設計與 `config/prod-zig.env` 建議設定

1. **`0150` 只轉換 `*.plain`，刻意保留 `.ix_wp` 為 `.f32`**：
   - Wave 14.2 的 `block_prefill_attn.zig` 在 `TF_DSV41_RG_TC=1` 下會走 `tf_dsv41_router_gemv_v2.ix_wp`，該 kernel 明確預期 `.ix_wp` 為 `.f32`。
   - 因此 `0150` 在 `cuda_weights.zig` 僅將原本由 `f32_via_bf16` 展開的 `*.plain` 權重（`engram.wkv.plain`、`comp_wkv.plain`、`comp_wgate.plain`、`ix_wk.plain`、`ix_wq_b.plain`、`wq_a.plain`，低 16 bit 本來即為 0）無損縮回 `.bf16` 上傳至 VRAM。
2. **Per-stream 預配 workspace（4×8 MiB）**：
   - 納入 Mia `0079` 概念，每個 CUDA stream（主 stream 與 `TF_DSV41_BRANCHES` 側 stream）各配獨立 8 MiB workspace，避免 CUDA graph capture 期間動態配置或併發 `cublasLtMatmul` 互相覆寫 split-K 暫存區。
3. **實測有效、建議開啟的 `config/prod-zig.env` 設定**（2× DGX Spark 2.5bpw 驗證）：
   ```bash
   DOCKER_SECCOMP=config/seccomp-io-uring.json
   TF_DSV41_POOL_TOKENS=1800000
   TF_DSV41_SESSION_RAM_MIB=2048
   TF_DSV41_ENGRAM_DEDUP=1
   TF_DSV41_TOKEN_CACHE=1
   TF_DSV41_PF_DENSE_FP8=1
   TF_DSV41_MHC_PF_FP8_COMM=1
   ```
   > 實測 **不建議** 開啟 `CPUSET_CPUS=6-10,15-19` 與 `TF_DSV41_DENSE3_MINB4=1`（引擎已自動將 RoCE proxy/bulk/plan-link 綁在 X925 大核，硬鎖核反讓 Engram 8-thread LUT decode 併發搶核而掉速）。
4. **建置驗證（`scripts/libproof.sh`）**：
   - 因 `cublaslt.zig` 保留 CUDA 12 fallback soname `libcublasLt.so.12`，於 `scripts/libproof.sh` 的 `optional=` 清單補上 `libcublasLt.so.12`（執行期仍解析並鎖定 CUDA 13 `libcublasLt.so.13`），確保 `LIBPROOF PASS`。

## 套用步驟摘要

```bash
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git jayleaton-w14
cd jayleaton-w14
git checkout cf71d81

# 1. 複製 0148–0155 補丁與 Vision 側車檔案，並更新 config/tensorfold.patches / .tree
cp /path/to/patches/wave14-2-derisked-cublaslt/014[89]-*.patch patches/
cp /path/to/patches/wave14-2-derisked-cublaslt/015[0-5]-*.patch patches/
cp /path/to/patches/wave14-2-derisked-cublaslt/vision/jpeg_recovery.py scripts/vision/
cp /path/to/patches/wave14-2-derisked-cublaslt/vision/image_processor.py scripts/vision/inference/
printf '0155\n' > config/tensorfold.patches
printf 'dd30e183a780cad265d351ba9b1a3bfe0dbec822\n' > config/tensorfold.tree

# 2. 更新 scripts/libproof.sh（將 libcublasLt.so.12 加入 optional=）
# 3. 修正 scripts/run-zig.sh：
#    - rank 0 傳入 --name DeepSeek-V4.1-Flash-1214-DERISKED、--max-tokens "${TF_DSV41_MAX_TOKENS:-262144}"
#      與 [[ -z "${TF_DSV41_VISION_ADDR:-}" ]] || args+=(--vision)
#    - --detach 切片由 "${args[@]:2}" 改為 "${args[@]:3}"，移除 --rm 以保留異常退出日誌
# 4. 建置映像（依上游 scripts/build-native.sh + build-compat-image.sh）並驗證 LIBPROOF PASS，再同步映像至 Worker
# 5. 切換映像後清除舊 calib-zig 快取，讓引擎重跑實測校準
```

完整部署參數、校準前／後速度對比、`B0 → E4` A/B 調優結果與 26 題準確性驗證請見 [docs/wave14-2-derisked-25bpw.zh-TW.md](../../docs/wave14-2-derisked-25bpw.zh-TW.md)。
