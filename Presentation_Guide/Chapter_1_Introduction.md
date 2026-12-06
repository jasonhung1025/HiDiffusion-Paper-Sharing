# Chapter 1 — Introduction

本章節主要介紹 HiDiffusion 的研究背景、設計動機、主要貢獻及原論文的實驗成果，最後延伸至本次自行設計的額外實驗。

## 1.1 Background & Challenges

Stable Diffusion 等預訓練 Diffusion Models 通常是在特定解析度的影像上進行訓練，例如 SD 1.5 的 512 × 512 及 SDXL 的 1024 × 1024。

當直接生成超過原始訓練解析度的影像時，主要面臨兩項挑戰：

- **Object Duplication：** 容易出現不合理的物件重複、重疊及結構異常。
- **High Computational Cost：** 隨著 Feature Map 尺寸增加，Global Self-Attention 的運算成本大幅上升。例如 SD 1.5 從 512 × 512 提升至 2048 × 2048 時，原論文報告生成時間由約 3 秒增加至 165 秒。

![Figure 1 — 高解析度生成結果比較](figures/figure_1.png)

*Figure 1（原論文 p.2）：SDXL 在 2048 × 2048 解析度下的生成結果及推論時間比較。Direct Inference 出現物件重複與結構異常，HiDiffusion 則能改善生成品質並縮短推論時間。*

因此，HiDiffusion 的主要目標是在**不重新訓練模型的情況下，同時改善高解析度影像生成的結構品質與推論效率**。

## 1.2 Key Observations & Motivation

作者透過分析 Stable Diffusion 的 U-Net，發現兩項重要現象，並據此提出對應的解決方法。

### Observation 1 — Feature Duplication in Deep Blocks

- 生成影像的整體結構與 U-Net Deep Blocks 中的 Feature Maps 高度相關。
- 當直接生成更高解析度的影像時，Deep Blocks 中可能出現重複的結構特徵，進而造成 Object Duplication。

![Figure 4 — Feature Duplication in Deep Blocks](figures/figure_4.png)

*Figure 4（原論文 p.6）：比較 Direct Inference 與 HiDiffusion 在不同 Up Blocks 中的 Feature Maps 及最終生成結果。*

因此，作者提出 **Resolution-Aware U-Net（RAU-Net）**，透過調整 Feature Map 尺寸，使 Deep Blocks 的特徵解析度與原始訓練時的設定相符，以改善 Object Duplication。

### Observation 2 — Locality of Self-Attention in Top Blocks

- U-Net Top Blocks 中的 Self-Attention 佔據大量運算時間。
- 雖然原本採用 Global Self-Attention，但實際的 Attention 分布具有明顯的 Locality，部分 Attention Heads 主要關注 Query 附近的區域。

![Figure 5 — Operation Consumption and Mean Attention Distance](figures/figure_5.png)

*Figure 5（原論文 p.8）：(a) 顯示 Top Blocks 的 Self-Attention 為主要運算瓶頸；(b) 顯示其 Attention 相較於 Mid Block 具有較明顯的 Locality。*

因此，作者提出 **Modified Shifted Window Multi-head Self-Attention（MSW-MSA）**，將部分 Global Self-Attention 替換為 Window-based Attention，以降低運算成本，並透過 Shifted Windows 促進跨區域資訊交換。

## 1.3 Proposed Framework — HiDiffusion

HiDiffusion 將 RAU-Net 與 MSW-MSA 整合為一個 Tuning-free Higher-Resolution Image Generation Framework。

![Figure 3 — HiDiffusion Framework](figures/figure_3.png)

*Figure 3（原論文 p.5）：HiDiffusion 整體架構。*

### Component 1 — Resolution-Aware U-Net (RAU-Net)

**目的：** 改善高解析度影像生成時的 Object Duplication。

- 透過 Resolution-Aware Downsampler（RAD）進行額外的 Downsampling，使 Deep Blocks 中的 Feature Map 尺寸與原始訓練時的尺寸相符。
- 讓 Deep Blocks 能更有效地整合整體結構資訊，以改善 Feature Duplication 與 Object Duplication。
- 透過 Resolution-Aware Upsampler（RAU）將 Feature Map 恢復至所需的尺寸。

### Switching Threshold — Preserve Fine-grained Details

Switching Threshold 是 RAU-Net 的相關設計，用於兼顧整體結構與影像細節。

- Diffusion Model 在 Denoising 的早期階段主要建立整體結構，後期階段則逐漸生成影像細節。
- 若在整個 Denoising Process 中持續使用 RAU-Net，額外的 Downsampling 與 Upsampling 可能造成細節資訊損失。
- 因此，早期使用 RAU-Net 建立合理的影像結構，後期切換回 Vanilla U-Net，以保留影像細節。

### Component 2 — Modified Shifted Window Multi-head Self-Attention (MSW-MSA)

**目的：** 降低高解析度影像生成的運算成本。

- **Window-based Attention：** 將 U-Net Top Blocks 中的 Global Self-Attention 替換為 Window-based Attention，讓 Attention 主要在各個 Window 內部進行，以減少全域 Attention 的運算量。
- **Large Window Attention：** 使用較大的 Attention Windows，避免 Attention 的空間範圍過度受限，保留較廣泛的空間資訊。
- **Shifted Windows across Timesteps：** 在不同 Denoising Timesteps 中改變 Windows 的位置，使原本位於不同 Windows 的特徵有機會進行資訊交換。

HiDiffusion 的主要貢獻是讓不同的預訓練 Stable Diffusion Models 在不額外訓練的情況下，兼顧更高的生成解析度、影像品質及推論效率。

詳細的運作原理及對應程式碼將於 Chapter 2 介紹。

## 1.4 Key Results of the Original Paper

原論文展示 HiDiffusion 可將 SD 1.5、SD 2.1 的生成解析度由 512 × 512 提升至 2048 × 2048，並將 SDXL 的生成解析度由 1024 × 1024 提升至 4096 × 4096。

以下為原論文 Table 1 中兩組具代表性的 ImageNet 實驗結果。

| Model | Resolution | Method | FID ↓ | pFID ↓ | CLIP ↑ | Latency ↓ |
|---|---|---|---:|---:|---:|---:|
| SD 1.5 | 1024 × 1024 | Direct Inference | 25.55 | 36.36 | 0.295 | 16.23 s |
| SD 1.5 | 1024 × 1024 | HiDiffusion | **21.81** | **30.86** | **0.307** | **8.26 s** |
| SDXL | 4096 × 4096 | Direct Inference | 118.30 | 89.96 | 0.277 | 769.65 s |
| SDXL | 4096 × 4096 | HiDiffusion | **64.12** | **74.91** | **0.299** | **286.97 s** |

*Source: 原論文 Table 1（p.10）。*

- **Generation Quality：** 上述結果顯示，HiDiffusion 在改善生成影像品質的同時，也提升了 Image-Text Alignment。
- **Inference Efficiency：** 上述兩組實驗分別達到 1.96× 與 2.68× 的推論速度；相較於 ScaleCrafter、DemoFusion 等高解析度生成方法，原論文亦報告明顯的速度優勢。

## 1.5 Motivation of Our Additional Experiment

MSW-MSA 透過 Window-based Attention 降低高解析度影像生成的運算成本，但單次 Attention Operation 主要在各個 Window 內部進行資訊交換。

為了兼顧生成品質與推論效率，HiDiffusion 採用兩項設計：

- **Large Window Attention：** 使用較大的 Attention Windows，以保留更廣泛的空間資訊。
- **Shifted Windows across Timesteps：** 在不同 Denoising Timesteps 中改變 Windows 的位置，使原本位於不同 Windows 的特徵有機會進行資訊交換。

雖然原論文顯示 MSW-MSA 能有效加速生成並維持整體影像品質，但主文並未特別針對需要長距離結構連續性的物件進行獨立分析。

因此，本次額外實驗希望探討，**即使 MSW-MSA 已透過 Shifted Windows 促進跨區域資訊交換，當生成物件需要橫跨影像中的不同區域並維持長距離結構一致性（Long-Range Structural Consistency）時，是否仍能維持生成品質及推論效率優勢。**

### Our Testing Scenarios

我們設計兩種結構情境：

| Scene | Local Structure | Long-Range Structure |
|---|---|---|
| Bridge | Small wooden footbridge | Long suspension bridge |
| Train | Single train carriage | Long multi-carriage train |
| Ship | Small fishing boat | Long container ship |
| Building | Detached house | Row of connected houses |
| Staircase | Short staircase | Long hillside staircase |

### Comparison Methods

| Method | RAU-Net | MSW-MSA |
|---|:---:|:---:|
| Original SD | ✗ | ✗ |
| RAU-Net Only | ✓ | ✗ |
| Full HiDiffusion | ✓ | ✓ |

透過比較 RAU-Net Only 與 Full HiDiffusion，進一步觀察加入 MSW-MSA 後，在不同結構情境下的生成品質與推論效率差異。

本次實驗不預先假定 MSW-MSA 會造成長距離結構問題，而是透過自訂 Prompts、CLIP Score、Latency 及實際生成圖片比較，探討其適用性與可能限制。其中 CLIP Score 用於評估 Image-Text Alignment，結構連續性則以生成圖片進行定性觀察。

詳細的實驗設定、程式實作及結果將於 Chapter 3 與 Chapter 4 介紹。

---

論文來源：[HiDiffusion: Unlocking Higher-Resolution Creativity and Efficiency in Pretrained Diffusion Models](https://arxiv.org/abs/2311.17528v2)（ECCV 2024；本文圖表與頁碼對應 arXiv v2）。
