# Chapter 4 — Results & Discussion

本章根據最終 90 張生成圖片，分別探討三種方法的整體表現，以及 MSW-MSA 在 Local Structure 與 Long-Range Structure 情境下的品質與效率差異。以下為本組的實驗結果，並非原論文的數據。

## 4.1 Experiment 1 — Three-Method Comparison

### Quantitative Results

| Method | CLIP Score ↑ | Latency (s) ↓ | Speedup ↑ |
|---|---:|---:|---:|
| Original SD | 0.2677 | 19.734 | 1.00× |
| RAU-Net Only | 0.2788 | 18.001 | 1.10× |
| Full HiDiffusion | **0.2796** | **11.751** | **1.68×** |

每種方法包含 30 張生成圖片；Speedup 以 Original SD 的平均 Latency 為基準。

### Observations

- **RAU-Net 是整體 CLIP 增益的主要來源。** 加入 RAU-Net 後，平均 CLIP 增加 0.0111；再加入 MSW-MSA 僅增加 0.0008。前者約占 Full HiDiffusion 相對 Original SD 整體 CLIP 增益的 93%。這表示在本次逐步加入元件的比較中，圖文一致性的平均改善主要出現在 RAU-Net 階段。
- **MSW-MSA 是推論加速的主要來源。** Full HiDiffusion 相對 Original SD 共減少約 7.98 秒，其中加入 MSW-MSA 所減少的 6.25 秒約占 78%。因此，RAU-Net 與 MSW-MSA 在本次實驗中呈現不同的主要效益，與原作者分別改善結構生成及推論效率的設計方向相符。
- **整體平均的微幅增益並不代表普遍改善。** 加入 MSW-MSA 後，30 組配對中僅 12 組 CLIP 提升，顯示平均圖文一致性大致維持，但個別生成結果仍存在差異。

### Qualitative Results — Train (Long-Range, Seed 2)

![Train long-range seed 2 — three-method comparison](../outputs/paper_sharing/visualizations/three_method/train_long_range_s2.png)

Original SD 生成多列分離的紅色列車，而 RAU-Net Only 與 Full HiDiffusion 均呈現較連續的單一列車。這個案例與 RAU-Net 改善物件重複的設計目的相符，且加入 MSW-MSA 後仍可保有合理的整體結構。

然而，Original SD 的 CLIP Score（0.2969）反而高於 RAU-Net Only（0.2670）與 Full HiDiffusion（0.2608）。**CLIP 的排名與此案例的結構品質觀察並不一致**，顯示圖文語意相似度不足以單獨判斷物件數量及連接關係是否正確。

## 4.2 Experiment 2 — Local vs. Long-Range Comparison

### Quantitative Results

| Method | Local CLIP ↑ | Long-Range CLIP ↑ | Local Latency (s) ↓ | Long-Range Latency (s) ↓ |
|---|---:|---:|---:|---:|
| Original SD | 0.2734 | 0.2621 | 19.696 | 19.772 |
| RAU-Net Only | **0.2995** | 0.2581 | 17.988 | 18.015 |
| Full HiDiffusion | 0.2938 | **0.2655** | **11.738** | **11.763** |

每種情境、每種方法各包含 15 張生成圖片。

**Effect of MSW-MSA：Full HiDiffusion vs. RAU-Net Only**

| Condition | Mean Δ CLIP (Full − RAU) | CLIP Improved | Mean Latency Reduction |
|---|---:|---:|---:|
| Local | −0.0057 | 3 / 15 | 6.250 s |
| Long-Range | +0.0074 | 9 / 15 | 6.252 s |

### Observations

- **推論效率不因測試情境而明顯改變。** 加入 MSW-MSA 後，兩種情境的平均推論時間皆減少約 6.25 秒，且全部 30 組同 Prompt、同 Seed 配對均獲得加速。在固定解析度與推論步數下，這與 Window Attention 主要透過限制 Attention 運算範圍來降低成本的設計相符。
- **未出現預期的 Long-Range 特異性退化。** 若長距離結構特別容易受到 Window-based Attention 的限制，原先預期加入 MSW-MSA 後可能在 Long-Range 情境觀察到較大的品質下降。然而，CLIP 結果並未呈現此趨勢：Local 有 12/15 組下降，Long-Range 則有 9/15 組提升。這是相對 RAU-Net Only 的配對觀察，而非兩種不同 Prompt 的絕對 CLIP 分數比較。
- **MSW-MSA 的影響在效率與圖文一致性上呈現不同特性。** 兩種情境的加速幅度接近，但 CLIP 的變化方向不同，顯示其效率效益較一致，圖文一致性的變化則與測試情境有關。

### Scene-Level Analysis — Long-Range Structure

| Scene | Original SD | RAU-Net Only | Full HiDiffusion | Δ CLIP (Full − RAU) |
|---|---:|---:|---:|---:|
| Bridge | 0.2713 | **0.2771** | 0.2750 | −0.0021 |
| Train | **0.2758** | 0.2645 | 0.2617 | −0.0028 |
| Ship | 0.2279 | 0.2331 | **0.2409** | +0.0078 |
| Building | 0.2404 | 0.2343 | **0.2730** | +0.0387 |
| Staircase | **0.2952** | 0.2816 | 0.2769 | −0.0047 |

各場景為三個 Seeds 的平均 CLIP Score。

### Observations

- **Long-Range 的平均增益具有場景依賴性。** 五個場景中只有 Building 與 Ship 的平均 CLIP 提升，其餘三個略降。Building 的三個 Seeds 均提升，且平均增益明顯大於其他場景。
- **整體增益主要來自 Building，而非普遍的長距離結構改善。** 作為敏感度分析，暫時排除 Building 後，其餘四個場景的平均 Δ CLIP 約為 −0.0005（6/12 組提升），相較原本的 +0.0074 已接近零。此分析不取代完整實驗結果，而是用來檢查平均增益對單一場景的依賴程度。

綜合而言，MSW-MSA 在本次 Long-Range 測試中大致維持圖文一致性，沒有呈現跨場景的一致退化或改善；其中 Building 是較明顯的正向案例。

## 4.3 Qualitative Analysis — Local vs. Long-Range

以下圖片均為最終實驗的實際輸出，並非另外生成的示意圖。每張比較圖的上排為 Local、下排為 Long-Range，三欄依序為 Original SD、RAU-Net Only、Full HiDiffusion。

### Case 1 — Building (Seed 1): Positive Example

![Building seed 1 — local versus long-range](../outputs/paper_sharing/visualizations/local_vs_long_range/building_s1.png)

在 Long-Range 情境中，Original SD 與 RAU-Net Only 的結果更接近大型建築立面；Full HiDiffusion 則呈現較清楚的連棟住宅、屋頂及房屋單元，更符合 Prompt 所描述的連續住宅排列。

Building 在三個 Seeds 中皆有 CLIP 增益，Seed 1 的生成結果亦呈現與量化結果一致的改善。此案例顯示，採用 MSW-MSA 後仍能生成具有長距離連續排列的物件。

### Case 2 — Staircase (Seed 2): Quality Trade-off

![Staircase seed 2 — local versus long-range](../outputs/paper_sharing/visualizations/local_vs_long_range/staircase_s2.png)

在 Long-Range 情境中，RAU-Net Only 生成較規整且連續的石階；Full HiDiffusion 仍保有向上延伸的主要結構，但部分踏階較不規整。此案例的 CLIP 亦由 0.3025 降至 0.2656。

此案例呈現速度與品質之間的取捨：加入 MSW-MSA 後仍保有長距離階梯的整體延伸結構，但局部踏階的規整程度下降。

此外，Local 情境中三種方法皆未準確遵循 `three steps` 的數量要求，反映預訓練模型本身的 Prompt 遵循限制。

### Additional Examples — Bridge & Ship

以下兩個場景可視報告時間選擇是否介紹，用於補充 RAU-Net 對物件重複的改善，以及 Full HiDiffusion 保留整體結構的案例。

**Bridge (Seed 1)**

![Bridge seed 1 — local versus long-range](../outputs/paper_sharing/visualizations/local_vs_long_range/bridge_s1.png)

Original SD 的長橋場景出現多個橋狀結構；RAU-Net Only 與 Full HiDiffusion 均呈現較明確的單一跨河橋樑。

**Ship (Seed 1)**

![Ship seed 1 — local versus long-range](../outputs/paper_sharing/visualizations/local_vs_long_range/ship_s1.png)

Original SD 在兩種情境下均出現多艘船；RAU-Net Only 與 Full HiDiffusion 的主要船體較集中，Long-Range 中亦呈現貨櫃的排列結構，但船體部分可能被裁切。

## 4.4 Conclusion

本次實驗原先希望透過 Local 與 Long-Range 的對照情境，探討 MSW-MSA 將部分 Global Self-Attention 替換為 Window-based Attention 後，是否會因跨區域資訊交換受到限制，而使長距離結構更容易出現生成品質下降。

然而，實驗結果並未呈現原先關注的 Long-Range 特異性退化。加入 MSW-MSA 後，Long-Range 的平均 CLIP 並未下降，且多個生成案例仍保有合理的整體結構。雖然 Building 有較明顯的改善、Staircase 則出現局部品質下降，但整體沒有一致的退化趨勢。

本次實驗未觀察到 Long-Range 情境下具有一致性的生成品質退化，可能是因為 MSW-MSA 採用 **Large Window Attention** 保留較廣泛的空間資訊，並透過 **Shifted Windows across Denoising Timesteps** 促進跨 Window 資訊交換，使模型在降低 Attention 運算成本的同時，仍能維持長距離物件的整體結構與生成品質。

**綜合而言，MSW-MSA 在本次測試中對 Local 與 Long-Range 情境均具有一致的加速效益，且未觀察到長距離情境特有的一致品質退化。** 其對生成品質的影響則因場景而異，反映原方法在降低運算成本的同時，仍能在多個長距離結構情境下維持合理的生成結果。

---

數據來源：本組最終實驗的 `summary_results.csv`、`condition_results.csv`、`paired_differences.csv`、`paired_summary.csv` 與 `scene_results.csv`，均位於 [`outputs/paper_sharing/metrics/`](../outputs/paper_sharing/metrics/)。所有圖片均直接引用同一批最終實驗的 Visualization 輸出。
