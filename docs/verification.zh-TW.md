# 公開版驗證

本次交付是從既有實機配方挑選、去除私有部署資料後發布的新專案。沒有把私有 repository 的歷史、Docker inspect、模型或憑證一起上傳。

## 可重複檢查

在專案根目錄：

```bash
python3 -m unittest discover -s tests -v
python3 tools/summarize-ab.py --records records/ab
python3 -m compileall -q tools tests
git diff --check
```

- Python 回歸：含原 37 tests 與 `tests/test_vllm_e22_c5.py`（共 41 tests）全部通過。涵蓋固定來源與拒絕 dirty／錯 pin、容器參數（含 48-row、`rdma_cpus`、`engram_lead`、雙 rail `rdma_device` 與 `nccl_cross_nic`）、編譯資源限制、pair 啟停及 guard 狀態機、SSH 參數 quoting、SSE 測速、A/B 對照、拒絕不匹配資料，以及路線 A C5 補丁開關、Prompt 錨定寬度提示與脫敏掃描。
- A/B 核算：2026-11-17 引擎更新 24 筆、每組 2,688 生成 tokens，短提示 +0.4763%、較長提示 +0.8091%，prompt／output hash 一致。
- 公開補丁：57 支在固定 TensorFold base 逐項 apply/check；產生的受影響引擎原始碼與原實測 B 樹逐檔位元一致。去除郵件 metadata 後公開 patch digest 為 `8cb202e1699d`；實測 B digest 為 `e6ea17d42858`。路線 A C5 補丁（[patches/vllm-e22-c5](../patches/vllm-e22-c5/README.zh-TW.md)）於原雙 GB10 完成 `sm_121a` 編譯、80× All-Reduce bit-exact 微基準、Triton kernel 單元測試與 C1/C2/4830-tok NCCL 回退／多模態視覺實機驗收。
- 引用與發布檔案檢查：文件相對連結存在；候選檔案沒有內網部署位址、私有家目錄、公司私有服務連結、API token 或模型檔。上游公開原作者聲明原樣保留。

## 歷史實機驗收與本次未驗範圍

[A/B 報告](ab-results.zh-TW.md) 中的 2026-11-17 引擎更新驗收、2026-11-20 `TF_DS_RDMA_CPUS=0`／`TF_DS_ENGRAM_LEAD=1` 實測與 2026-12-05 雙 rail RoCE 交叉實測暨正式切換上線驗收（含 API smoke、matched 3 輪測速、3-stream 併發、Cold 64K／131K Prefill 與硬體 50% / 50% port 分流計數器）皆為原雙機服務的實測證據，不是在其他第三方空機上的重跑結果。公開倉之程式碼測試只重跑 Python 單元測試、A/B 核算與資料／隱私檢查，沒有包含在另一組空機重跑 GB10 CUDA build 或重新下載／hash 全部權重；雙 rail 切換後尚未重測 300K 長對話重啟恢復與 24 小時穩定性壓測。

公開 supervisor 的 SSH adapter 有本輪 mock 行為驗證；原 pair 狀態機回歸通過，尚未在另一組主機做 OpenSSH 常駐端到端測試。從零建置映像／首次建容器的文件是重現步驟，不能當作本次空機驗收結果。尚未測滿 1M、24h soak、冷 page-cache、hard guard／rank crash 注入與拒答率，原 `/tmp` 的兩個 O_DIRECT 故障注入測試也沒有宣稱修復。

## 2026-12-13 更新（1M 與同步 Engram）

這次只更新文件與建議參數，沒有改補丁程式碼。上述可重複檢查命令重跑通過，脫敏掃描也涵蓋新增段落。1M 與同步 Engram 的數據來自原雙 GB10 正式服務與隔離容器的實測：`/v1/models` 回報 `1,048,576`、引擎日誌 FP8 KV 容量 `2,289,205 tokens`、27,172／110,046 tokens 快取續接兩題 UUID 正確、27K 五輪工具 5/5、雙併發 2/2、Strict JSON 通過。尚未在 1M／`k=3` 重跑全套測速、跑滿 1M 或做長時間滿載，觸發非法記憶體存取的 kernel 也尚未定位。

## 2026-12-14 更新（KV 6 GiB、關閉圖片前處理快取、主機防呆）

同樣只更新文件與建議參數，沒有改補丁程式碼。上述可重複檢查命令重跑通過，脫敏掃描涵蓋新增段落。記憶體帳取自兩台實機 `free`、`/proc/meminfo`、`nvidia-smi` 與引擎啟動日誌；110K 長文、多圖重現與修正、短題與看圖題、自動成對拉起都在原雙 GB10 實測。未跑滿 1M、未重跑全套測速。

## 2026-12-20 更新（Wave 14.2＋`0150` cuBLASLt＋`0151–0155` 調優版）

- 新增 [patches/wave14-2-derisked-cublaslt](../patches/wave14-2-derisked-cublaslt/README.zh-TW.md)（`0148`–`0155` 補丁、Vision `jpeg_recovery.py`/`image_processor.py` 與參數化 `start-pair.sh`）、[docs/wave14-2-derisked-25bpw.zh-TW.md](wave14-2-derisked-25bpw.zh-TW.md) 與單元測試 `tests/test_wave14_cublaslt.py`（驗證補丁格式、僅轉換 `*.plain` 不動 `.ix_wp`、4×8 MiB per-stream workspace、`0151–0155` 補丁與 Vision 恢復檔案、`start-pair.sh` 語法與全量脫敏掃描）。
- 實機數據均於雙 DGX Spark（`w14.2-derisked-fast-compat` 與調優後 `w14.2-derisked-fast-v2-compat`，皆 `LIBPROOF PASS`）與 Mac Studio M3 Ultra 512G（`oMLX 0.8.6rc2 + omlx-steer + oQ4e`）同條件實測取得，包含 `0150` 補丁前後 calibration／5 題 greedy 對照、`B0 → E1 → E2 → E3 → E4` 全項 A/B 調優（Matched Short/Context/Prose/4 併發/40.7K–105.5K 冷 Prefill/3×85K 熱快取切換/`tool_choice="none"`/截斷 JPEG）與核心 `5/5`＋擴大 `12/12`／26 題自動化準確性驗證。
- 尚未驗證：131K–1M 滿窗壓力、8 併發滿槽壓測、24 小時 soak test 與在另一組第三方空機從零重跑 CUDA build。
