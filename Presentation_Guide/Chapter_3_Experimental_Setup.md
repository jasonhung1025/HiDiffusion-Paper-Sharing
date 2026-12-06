# Chapter 3 — Experimental Setup & Implementation

本章介紹為了探討 MSW-MSA 在不同結構情境下的表現，我們如何設計 Prompts、安排比較實驗，以及在官方程式之外新增評估與視覺化功能。所有實驗均沿用官方 HiDiffusion 核心方法，不重新訓練模型，也不修改原始演算法。

## 3.1 Prompt Design

### Local Structure vs. Long-Range Structure

為了使兩種情境的差異更明顯，我們以相同類型的物件設計成對 Prompts，透過具體的長度、數量、連接關係與視角描述，引導模型生成不同空間延伸程度的物件。

| Design | Local Structure | Long-Range Structure |
|---|---|---|
| Spatial extent | `small`, `short` | `long`, `spanning`, `extending` |
| Object structure | `single`, `detached`, `three steps` | `many connected`, `continuous row`, `long continuous` |
| Viewing angle | 依場景指定 `side view`、`wide side-view`、`wide front-view` 或 `wide` | 同一場景盡量維持相近視角，讓整體結構容易觀察 |

例如，Train 不只使用 `long`，還加入 `many connected carriages`，明確要求多個車廂彼此連接；Building 與 Staircase 則加入 `continuous`，強調結構連續性。Bridge 使用 `spanning a wide river`，使長橋需要跨越更大的空間。Ship 使用 `many shipping containers`，強化長船及其重複排列的結構特徵。

### Actual Prompts

以下為最終實驗實際使用的十組 Prompts（粗體標示設計重點）。

| Scene | Local Structure | Long-Range Structure |
|---|---|---|
| Bridge | A **small wooden footbridge** over a garden pond, color landscape photograph. | A **long suspension bridge spanning a wide river**, color landscape photograph. |
| Train | A **single** red railway carriage, side view, color photograph. | A **long** red train with **many connected carriages**, side view, color photograph. |
| Ship | A **small fishing boat** on the blue sea, wide side-view color photograph. | A **long container ship carrying many shipping containers** on the blue sea, wide side-view color photograph. |
| Building | A **small detached** brick house surrounded by green grass, wide front-view color photograph. | A **long continuous row of connected** brick houses, wide front-view color photograph. |
| Staircase | A **short** stone staircase with **three steps** in a green garden, wide color photograph. | A **long continuous** stone staircase **extending up** a green hillside, wide color photograph. |

這些關鍵字是用來引導生成，而非保證物件一定橫跨指定數量的 Attention Windows。兩種情境的 Prompt 也存在物件形態、數量與背景差異，因此屬於探索性比較。

## 3.2 Experiments & Objectives

### Comparison Methods

| Method | RAU-Net | MSW-MSA |
|---|:---:|:---:|
| Original SD | ✗ | ✗ |
| RAU-Net Only | ✓ | ✗ |
| Full HiDiffusion | ✓ | ✓ |

### Experiment 1 — Three-Method Comparison

固定同一個 Prompt 與 Random Seed，比較三種方法的生成圖片、CLIP Score 與 Latency。

| Comparison | Objective |
|---|---|
| Original SD vs. RAU-Net Only | 觀察加入 RAU-Net 後，是否改善高解析度生成的物件重複與結構問題。 |
| RAU-Net Only vs. Full HiDiffusion | 在皆啟用 RAU-Net 的情況下，觀察加入 MSW-MSA 帶來的品質與效率差異。 |
| Original SD vs. Full HiDiffusion | 評估完整 HiDiffusion 相較於原始模型的整體改善。 |

其中 **RAU-Net Only vs. Full HiDiffusion** 為主要比較，因為它能在此設定下直接觀察加入 MSW-MSA 前後的差異。

### Experiment 2 — Local vs. Long-Range Comparison

將同一場景的 Local 與 Long-Range 情境分組，觀察三種方法的表現，尤其比較加入 MSW-MSA 後的 CLIP Score、Latency 及實際生成結構，在兩種情境下是否呈現不同的變化。

目的在於探討 MSW-MSA 的速度優勢是否仍能保留，以及是否存在與長距離結構相關的品質取捨。CLIP Score 衡量圖文語意一致性，結構連續性則透過實際圖片進行定性分析。

兩項實驗共用同一批生成結果，並非分別重新生成：**5 Scenes × 2 Conditions × 3 Seeds × 3 Methods = 90 Images**。

## 3.3 Experimental Settings

| Setting | Value |
|---|---|
| Backbone | Stable Diffusion 1.5 |
| Resolution | 1024 × 1024 |
| Scheduler / Denoising Steps | DDIM / 50 |
| CFG / DDIM Eta | 7.5 / 1.0 |
| Precision / Batch Size | FP16 / 1 |
| Random Seeds | 1, 2, 3 |
| Hardware | NVIDIA GeForce RTX 2080 Ti (11 GB VRAM) |

三種方法使用相同的 Prompt、Seed 與生成參數。Warm-up 不納入正式計時。

完整設定見 `paper_sharing/config.py` 與 `outputs/paper_sharing/experiment_settings.json`。

## 3.4 Custom Implementation

原論文使用 CLIP Score 與 Latency 評估生成品質及效率，但官方公開專案主要提供核心方法與生成範例，未見獨立的完整量化評估腳本。因此，我們在 `paper_sharing/` 中自行新增以下三項功能，沿用原始演算法與既有評估指標。以下為新增程式中的關鍵片段。

### Function 1 — Automatic Comparative Experiments

自動建立不同 Method、Prompt、Seed 的實驗組合，並使用官方 API 控制 RAU-Net 與 MSW-MSA 是否啟用，以完成三種方法的公平比較。

**`run_experiments.py` — Method Switching**

```python
if method != 'baseline':
    apply_hidiffusion(pipe, apply_raunet=True, apply_window_attn=(method == 'hidiffusion'))
```

### Function 2 — Quantitative Evaluation

自行實作兩種評估指標與相對加速倍率，供不同結構情境與方法之間的量化比較。

| Metric | Implementation |
|---|---|
| CLIP Score ↑ | 使用 CLIP ViT-L/14 計算生成影像與原始 Prompt 的 Cosine Similarity。 |
| Latency ↓ | 量測完整生成 Pipeline 的時間，不包含模型載入、Warm-up、存檔與 CLIP 評估。 |
| Speedup ↑ | Original SD 平均 Latency / 各方法平均 Latency。 |

**`evaluate_clip.py` — Image-Text Alignment**

```python
image_features = F.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)
score = float((image_features * text_cache[prompt]).sum().cpu())
```

`text_cache[prompt]` 為已正規化的文字特徵。CLIP Score 用於評估圖文語意一致性，不直接衡量長距離結構是否連續；結構品質另以生成圖片觀察。本次自訂 Prompts 缺少適用的真實影像參考集合，因此不使用 FID / pFID。

**`run_experiments.py` — Inference Latency**

```python
torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    result = pipe(prompt=prompt, negative_prompt=C['negative_prompt'],
                  height=C['height'], width=C['width'], num_inference_steps=C['steps'],
                  guidance_scale=C['guidance_scale'], eta=C['eta'], generator=generator,
                  num_images_per_prompt=1)
torch.cuda.synchronize()
latency = time.perf_counter() - start
```

### Function 3 — Automatic Visualization & Result Analysis

自動將生成圖片與評估數據整理成比較圖及統計結果，對應本次兩項實驗。

| Visualization | Purpose |
|---|---|
| Three-Method Comparison（1 × 3） | 固定 Prompt 與 Seed，並排比較三種方法。 |
| Local vs. Long-Range Comparison（2 × 3） | 對照兩種結構情境與三種方法。 |

**`visualize_results.py` — Three-Method Comparison（節錄）**

```python
for (scene,cond,seed),g in df.groupby(['scene','condition','seed'],sort=False):
    fig,axes=plt.subplots(1,3,figsize=(13,5),layout='constrained')
    for ax,m in zip(axes,METHODS): show(ax,g[g.method==m].iloc[0])
```

此外，`summarize_results.py` 自動彙整各方法、各情境及各場景的 CLIP Score、Latency 與 Speedup，並計算相同 Prompt / Seed 下的方法配對差異。

實際生成圖片、量化結果與案例分析統一留至 Chapter 4 — Results & Discussion。
