# HiDiffusion Paper Sharing — Long-Range Structural Consistency

僅新增 `paper_sharing/`；不修改官方核心演算法、不需要訓練。基於已成功測試的 SD 1.5 / HiDiffusion 環境。

## 執行

在 HiDiffusion 專案根目錄解壓縮，使 `paper_sharing/run_all.sh` 存在。

```bash
cd ~/HiDiffusion
conda activate hidiffusion
nvidia-smi
CUDA_VISIBLE_DEVICES=0,1,2 bash paper_sharing/run_all.sh
```

目前使用最終版的十組 Prompts，包含 Bridge、Train、Ship、Building、Staircase 五個場景。

三張 GPU 時：GPU 0 執行 Seed 1、GPU 1 執行 Seed 2、GPU 2 執行 Seed 3；每張 GPU 依序執行 baseline、raunet、hidiffusion（各 10 張，共 30 張正式圖片）。每個方法在每張參與 GPU 上各做一次 warm-up，不計入結果。也支援一張或兩張 GPU，Seeds 依序循環分配。所有生成 worker 結束後才執行一次 CLIP、彙整、產圖和 ZIP 匯出。若 CLIP GPU 記憶體不足，使用 `CLIP_DEVICE=cpu CUDA_VISIBLE_DEVICES=0,1,2 bash paper_sharing/run_all.sh`。CLIP 第一次執行需下載 `openai/clip-vit-large-patch14`（若尚未快取），沿用 transformers 4.39.3。

若中斷，使用完全相同的 GPU 清單及順序重新執行，已完成且有效的 PNG/JSON 會跳過；不要在續跑時刪除輸出。GPU mapping、每個生成記錄的 GPU selector 及各 GPU logs 會保留。需要 Bash、flock（Linux util-linux）及原有 Python 環境。請先確認所選 GPU 均未被其他人占用。不同 GPU 並行時，共享 CPU、PCIe 或散熱仍可能影響 latency；報告應註明三張同型號 GPU 平行生成，不保證與單 GPU benchmark 的時間直接可比。若需嚴格的單 GPU 計時比較，另在乾淨輸出中以 `CUDA_VISIBLE_DEVICES=0` 執行。程式使用原有模型 ID，未鎖定 Hugging Face 權重 commit。

## 實驗

5 scenes (bridge, train, ship, building, staircase) × 2 conditions (local/long_range) × seeds 1,2,3 × 3 methods = 90 張正式圖片。每種方法在每張參與 GPU 上另有一次不計入結果的 50-step warm-up。固定 1024×1024、DDIM 50 steps、CFG 7.5、eta 1.0、FP16、batch size 1、相同負面 prompt。每個 GPU worker 依序啟動三個獨立 process；Original SD 不套用 patch、RAU-Net Only 啟用 RAU-Net、Full HiDiffusion 啟用 RAU-Net 和 MSW-MSA。固定 Python/NumPy/PyTorch 隨機狀態和 CUDA generator；不保證跨平台 bitwise reproducibility。原始 safety checker 保留，若有 flagged 圖片會記錄並保留在統計，不會悄悄刪除。

CLIP = CLIP ViT-L/14 正規化圖文 embedding cosine similarity（未乘 100、未 clamp），較高代表圖文語意較一致。與論文同類指標，未確認論文完全相同的 CLIP 實作；不衡量整體美感或結構斷裂。Latency = CUDA synchronize 前後 pipeline wall-clock（含 text encoding、denoising、VAE decode、safety checker，不含載入、warm-up、存檔、CLIP）。Speedup = 同組 baseline mean latency / method mean latency。Local/Long-Range prompts 不同，CLIP 差異只能描述語意匹配的變化，不能當成純粹的長距離結構能力。每個 scene/condition/method 只有 3 張，不做顯著性宣稱。沒有 VRAM、FID/pFID、人工評分表或 structural success rate。挑選代表性圖片進行質性案例分析，並保留所有輸出以避免只呈現有利案例。

## 三項分析

- Experiment 1: Local vs Long-Range（`condition_results.csv`, `local_vs_long_range.csv`）。
- Experiment 2: RAU-Net Only vs Full HiDiffusion（`scene_results.csv`, `paired_differences.csv`, `paired_summary.csv`，可按 condition=long_range 篩選）。
- Experiment 3: CLIP and latency / speedup（`summary_results.csv` 和分條件結果）。

## 兩項 Visualization

1. `visualizations/three_method/`：30 張同 prompt / seed 三方法並排。
2. `visualizations/local_vs_long_range/`：15 張 2×3 grid。

## 結果與回傳

完成後根目錄 `hidiffusion_paper_sharing_results.zip` 包含全部 90 張圖片、45 張自動比較圖、原始 JSON/CSV、設定與 prompts、logs、環境、所有新增程式及 code diff。可直接回傳這個 zip。程式不需要 git add/commit。`environment/paper_sharing_code_diff.patch` 為新增程式完整 diff；`upstream_core_diff.patch` 應為空。

## Code walkthrough

- `run_experiments.py`: `build_pipeline`, `seed_all`, `generate` — 方法切換、固定隨機性、計時。
- `evaluate_clip.py`: `CLIPModel`, `CLIPProcessor`, normalized dot product — 自動評估。
- `visualize_results.py`: `grids` — Three-Method Comparison and Local vs. Long-Range Comparison.
- `summarize_results.py`: `summarize`, `main` — 完整與配對分析。
- `prompts.json`: 自訂測試資料。

官方參考： https://github.com/megvii-research/HiDiffusion/tree/e9ec39a58805c3c44c650e2e745c0aa600824f0e
CLIP API: https://huggingface.co/docs/transformers/v4.39.3/en/model_doc/clip
