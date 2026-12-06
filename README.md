# HiDiffusion — Paper Sharing

> **課程：** Image and Video Generations  
> **論文：** *HiDiffusion: Unlocking Higher-Resolution Creativity and Efficiency in Pretrained Diffusion Models*  
> **會議：** ECCV 2024（Main Conference）  
> **報告定位：** Paper Sharing + Hacker-style Experiment

## 0. Overview

### 0.1 論文與程式資源

- **Paper：** [ECCV 2024 Official Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6764_ECCV_2024_paper.php)
- **Official GitHub：** [megvii-research/HiDiffusion](https://github.com/megvii-research/HiDiffusion)
- **Project Page：** [HiDiffusion](https://hidiffusion.github.io/)
- **核心程式碼：** [hidiffusion.py](hidiffusion/hidiffusion.py)
- **官方執行範例：** [example.ipynb](example.ipynb)
- **原始官方 README：** [README_original.md](README_original.md)

### 0.2 報告目標

1. 介紹 HiDiffusion 如何在不重新訓練模型的情況下，改善高解析度影像生成的品質與推論效率。
2. 說明 HiDiffusion 的兩個核心模組（RAU-Net、MSW-MSA），包含設計動機、運作原理及對應的官方程式碼。
3. 從 MSW-MSA 的 Window-based Attention 設計出發，自行設計測試情境，探討 HiDiffusion 在需要長距離結構一致性（Long-Range Structural Consistency）的影像生成任務中，是否仍能維持生成品質及效率優勢。
4. 展示自行新增的實驗執行、評估及 Visualization 功能，並根據實際生成結果進行比較與分析。

### 0.3 額外實驗動機

HiDiffusion 透過 MSW-MSA 將部分 Global Self-Attention 替換為 Window-based Attention，以降低高解析度影像生成的運算成本。為了減少固定視窗對跨區域資訊交換的限制，MSW-MSA 進一步採用 Shifted Windows，透過改變視窗的劃分位置，促進不同區域之間的資訊交換。

然而，即使採用了 Shifted Windows，當生成的物件需要跨越多個空間區域，並維持整體結構的連續性與一致性時，例如長橋、多節列車及大型貨櫃船，HiDiffusion 是否仍能維持其生成品質與效率優勢？

因此，本次實驗設計兩種不同的結構情境：

- **Local Structure：** 具有較集中或較簡單結構的物件，例如小型木橋、單節車廂及獨立房屋。
- **Long-Range Structure：** 具有較長空間延伸或跨區域連接需求的物件，例如大型懸索橋、多節列車及連棟住宅。

透過比較 Original SD、RAU-Net Only 與 Full HiDiffusion 的生成結果，觀察 RAU-Net 與 MSW-MSA 對生成品質及推論效率的影響，其中尤其著重於加入 MSW-MSA 前後的差異。

本實驗不預先假定 Window-based Attention 會造成長距離結構問題，而是透過實際生成結果，觀察採用 Shifted Windows 的 MSW-MSA 在不同結構情境下的適用性，以及可能的速度與結構品質取捨。

### 0.4 報告章節規劃

| Chapter | 主要內容 |
|---|---|
| **[Chapter 1 — Introduction](Presentation_Guide/Chapter_1_Introduction.md)** | 原論文背景、研究動機、主要貢獻、原論文實驗成果，以及額外實驗的動機。 |
| **[Chapter 2 — Method & Code Walkthrough](Presentation_Guide/Chapter_2_Method_and_Code.md)** | RAU-Net、Switching Threshold、MSW-MSA 的運作原理，以及對應的核心程式碼講解。 |
| **[Chapter 3 — Experimental Setup & Implementation](Presentation_Guide/Chapter_3_Experimental_Setup.md)** | 自訂 Prompts、比較方法、實驗設定、評估指標、自行新增的程式碼及 Visualization 功能。 |
| **[Chapter 4 — Results & Discussion](Presentation_Guide/Chapter_4_Results_and_Discussion.md)** | 實驗數據、生成圖片比較、MSW-MSA 的影響、結果分析及結論。 |
