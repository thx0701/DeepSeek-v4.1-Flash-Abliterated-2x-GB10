# Wave 14.2（PR #116）＋ Mia 2.5bpw DERISKED ＋ `0150` cuBLASLt 補丁包

本目錄收錄在 [`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)（Wave 14.2，基準 commit `cf71d81`，含 PR #116 / #117）上執行 **`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.5bpw`** 並啟用 cuBLASLt BF16 Tensor Core 加速所需的三支引擎補丁與成對啟動腳本。

## 補丁清單

| 檔案 | 來源與用途 |
| --- | --- |
| `0148-mia-float-linear-engram-wkv.patch` | 移植自 Mia 配方：讓 `TF_DSV41_FLOAT_LINEAR=1` 同時支援 `engram.wkv` 以 BF16 float-linear 載入，解決 Mia EXL3 v3 權重在 Wave 14.2 上 `UnsupportedProjection` 錯誤 |
| `0149-mia-exl3-v2-markov-and-ape.patch` | 移植自 Mia 配方：忽略 `.attn.compressor.ape` 並支援 `markov_head.markov_w1/w2` 張量命名 |
| `0150-osslab-fast-plain-bf16-cublaslt.patch` | **OSSLab 整合補丁**：移植 Mia `0005`（cuBLASLt BF16×BF16→FP32 累加）＋ `0079`（`4×8 MiB` per-stream 預配 workspace）至 Wave 14.2，取代原本慢速的 FP64 Triton `_plain` kernel |
| `start-pair.sh` | 脫敏參數化雙機成對啟停腳本（含 `dsv41-vision` sidecar 啟動、雙機 `--detach` 與 `/health` 健康等待） |

## `0150` 關鍵相容設計（與原版 Mia `0005` 的差異）

1. **只轉換 `*.plain`，刻意保留 `.ix_wp` 為 `.f32`**：
   - Wave 14.2 的 `block_prefill_attn.zig` 在 `TF_DSV41_RG_TC=1` 下會走 `tf_dsv41_router_gemv_v2.ix_wp`，該 kernel 明確預期 `.ix_wp` 為 `.f32`。
   - 因此 `0150` 在 `cuda_weights.zig` 僅將原本由 `f32_via_bf16` 展開的 `*.plain` 權重（`engram.wkv.plain`、`comp_wkv.plain`、`comp_wgate.plain`、`ix_wk.plain`、`ix_wq_b.plain`、`wq_a.plain`，低 16 bit 本來即為 0）無損縮回 `.bf16` 上傳至 VRAM。
2. **Per-stream 預配 workspace（4×8 MiB）**：
   - 納入 Mia `0079` 概念，每個 CUDA stream（主 stream 與 `TF_DSV41_BRANCHES` 側 stream）各配獨立 8 MiB workspace，避免 CUDA graph capture 期間動態配置或併發 `cublasLtMatmul` 互相覆寫 split-K 暫存區。
3. **建置驗證（`scripts/libproof.sh`）**：
   - 因 `cublaslt.zig` 保留 CUDA 12 fallback soname `libcublasLt.so.12`，於 `scripts/libproof.sh` 的 `optional=` 清單補上 `libcublasLt.so.12`（執行期仍解析並鎖定 CUDA 13 `libcublasLt.so.13`），確保 `LIBPROOF PASS`。

## 套用步驟摘要

```bash
git clone https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git jayleaton-w14
cd jayleaton-w14
git checkout cf71d81

# 1. 複製三支補丁並更新 config/tensorfold.patches
cp /path/to/patches/wave14-2-derisked-cublaslt/0148-*.patch patches/
cp /path/to/patches/wave14-2-derisked-cublaslt/0149-*.patch patches/
cp /path/to/patches/wave14-2-derisked-cublaslt/0150-*.patch patches/
printf '0150\n' > config/tensorfold.patches

# 2. 更新 scripts/libproof.sh（將 libcublasLt.so.12 加入 optional=）
# 3. 修正 scripts/run-zig.sh：
#    - rank 0 傳入 --name DeepSeek-V4.1-Flash-1214-DERISKED 與 [[ -z "${TF_DSV41_VISION_ADDR:-}" ]] || args+=(--vision)
#    - --detach 切片由 "${args[@]:2}" 改為 "${args[@]:3}"，移除 --rm 以保留異常退出日誌
# 4. 建置映像（依上游 scripts/build-zig.sh）並驗證 LIBPROOF PASS，再同步映像至 Worker
```

完整部署參數、校準前／後速度對比與 26 題準確性驗證請見 [docs/wave14-2-derisked-25bpw.zh-TW.md](../../docs/wave14-2-derisked-25bpw.zh-TW.md)。
