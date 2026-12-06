# Chapter 2 — Method & Code Walkthrough

本章接續 Chapter 1，介紹 HiDiffusion 的核心方法及對應程式碼，以 SD 1.5 生成 1024 × 1024 影像為例。以下直接呈現 HiDiffusion 官方原始碼的關鍵片段（省略其他分支與非核心操作）；RAU 的插值操作另外標示 Diffusers 0.27.2 的對應原始碼。所有片段均用於方法說明，並非可單獨執行的完整程式。

## 2.1 Resolution-Aware U-Net（RAU-Net）

### Core Idea

作者認為，當生成解析度超過原始訓練解析度時，Deep Blocks 接收到較大的 Feature Maps，可能難以有效整合全域結構資訊，造成 Feature Duplication，進而生成重複物件。

RAU-Net 的核心是**在建立影像結構時，讓 Deep Blocks 的 Feature Map 尺寸回到原始訓練尺度**，同時維持高解析度的輸入與輸出。作者透過兩個配對操作達成此目的：

- **RAD（Resolution-Aware Downsampler）：** 在進入 Deep Blocks 前增加下採樣倍率。
- **RAU（Resolution-Aware Upsampler）：** 在返回外層時增加上採樣倍率，恢復高解析度所需的特徵尺寸。

![Vanilla U-Net vs. RAU-Net](figures/figure_2.png)

*原論文 Figure 2（p.5）— 橘色為 RAD、RAU 的位置，藍色為特徵尺寸受到調整的 Blocks。*

以圖中的 SD 1.5 為例，直接生成 1024 × 1024 影像時，最深層 Feature Map 為 16 × 16；RAU-Net 將其調整為原始訓練時的 8 × 8。兩個操作皆不需要額外訓練參數。

### Key Code — RAD

```python
if self.timestep < self.T1:
    self.ori_stride = self.stride
    self.ori_padding = self.padding
    self.ori_dilation = self.dilation
    self.stride = (4,4)
    self.padding = (2,2)
    self.dilation = (2,2)
```

重點是將下採樣倍率由 2 調整為 4，使 Deep Blocks 回到訓練時的特徵尺度，而非重新訓練卷積權重。

### Key Code — RAU

```python
diffusion_model.num_upsamplers += 12
```

論文中的 RAU 透過插值增加上採樣倍率（本例為 4）。HiDiffusion 透過上述設定啟用指定目標尺寸的上採樣路徑；實際插值由 Diffusers 原有的 `Upsample2D.forward()` 執行：

```python
if output_size is None:
    hidden_states = F.interpolate(hidden_states, scale_factor=2.0, mode="nearest")
else:
    hidden_states = F.interpolate(hidden_states, size=output_size, mode="nearest")
```

*此段為 Diffusers 0.27.2 原始碼，並非 HiDiffusion 新增的演算法。* 重點在於恢復 RAD 壓縮的特徵尺寸；`+= 12` 不代表新增 12 層或設定 12 倍上採樣。

---

## 2.2 Switching Threshold

### Core Idea — Structure First, Details Later

RAU-Net 能改善物件重複，但額外的 Downsampling 與 Upsampling 也可能造成資訊損失。因此，作者根據 Diffusion Model 先建立結構、再生成細節的特性，提出 Switching Threshold（T₁）：

| Denoising Stage | Method | Purpose |
|---|---|---|
| Early（t &lt; T₁） | RAU-Net | 建立合理的整體結構 |
| Late（t ≥ T₁） | 恢復原始 U-Net 特徵尺度 | 保留影像細節 |

![Switching Threshold Ablation](figures/appendix_figure_5.png)

*原論文 Appendix Figure 5（p.22）— 全程不使用 RAU-Net 可能保留物件重複問題，全程使用則容易損失細節。作者選擇 T₁ = 20 作為本例的預設值。*

### Key Code — Switching Threshold

```python
'sd15_1024': {'T1_ratio': 0.4, 'T2_ratio': 0.0},
```

```python
self.T1 = int(self.max_timestep * self.T1_ratio)
if self.timestep < self.T1:
    self.ori_stride = self.stride
    self.ori_padding = self.padding
    self.ori_dilation = self.dilation
    self.stride = (4,4)
    self.padding = (2,2)
    self.dilation = (2,2)
```

以 50 個 Denoising Steps 為例，T₁ = 50 × 0.4 = 20，即前 20 步使用 RAU-Net，後 30 步恢復原始特徵尺度。此切換只針對 RAU-Net，並非停用 MSW-MSA，也不會減少總推論步數。

---

## 2.3 Modified Shifted Window Multi-head Self-Attention（MSW-MSA）

### Core Idea

作者發現 U-Net Top Blocks 的 Global Self-Attention 雖然運算成本很高，但具有明顯的 Locality。因此，MSW-MSA 將指定 Top Blocks 的 Global Self-Attention 改為 Window-based Attention，並提出兩項設計。

### Design 1 — Large Window Attention

傳統的小型 Windows 可能限制 Attention 的空間範圍，影響生成品質。作者因此選擇較大的 Windows，以兼顧生成品質與推論效率。

- **Window Size：** (H/2, W/2)，即 Feature Map 高與寬的一半（本例分為四個 Windows）。
- 若 Feature Map 有 N 個 Tokens，Attention 配對數由 N² 降至 4 × (N/4)² = N²/4。這代表該部分 Attention 的理論配對運算量降低，而非整體生成時間必然縮短四倍。

![Window Size Ablation](figures/appendix_figure_6.png)

*原論文 Appendix Figure 6（p.23）— 過小的 Windows 雖然能加速運算，但可能大幅降低影像品質，因此作者選擇較大的 Windows。*

**Key Code — Window Size**

```python
widow_size = (math.ceil(H/2), math.ceil(W/2))
```

這一行直接對應作者提出的 Large Window Attention（`widow_size` 為官方變數名稱）。接著將特徵分割為 Windows，並使用原本的 Self-Attention：

```python
norm_hidden_states = window_partition(norm_hidden_states, widow_size, shift_size, H, W)
```

```python
attn_output = self.attn1(
    norm_hidden_states,
    encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
    attention_mask=attention_mask,
    **cross_attention_kwargs,
)
```

重點是將全域 Self-Attention 改為各 Window 內的 Self-Attention，而不新增 Attention Weights。

### Design 2 — Shifted Windows across Timesteps

固定的 Window Partition 會限制不同 Windows 之間的直接資訊交換。傳統 Swin Transformer 可透過相鄰 Attention Layers 移動 Windows，但 Stable Diffusion 的 Transformer Block 只有一個 Self-Attention 模組。

因此，作者利用 Diffusion Model 反覆 Denoising 的特性，**在不同 Denoising Steps 的 Forward Pass 中隨機選擇 Window Shift**，讓原本位於不同 Windows 的特徵有機會在後續步驟進行直接資訊交換。

![Shifted Windows Illustration](figures/msw_msa_shift.png)

*自製概念示意圖 — A、B 原本位於不同 Windows，經過位移後可進入相同 Window。*

**Key Code — Random Window Shifts**

```python
rand_num = torch.rand(1)
```

以下為 Window Size 決定後的位移選擇：

```python
if rand_num <= 0.25:
    shift_size = (0,0)
if rand_num > 0.25 and rand_num <= 0.5:
    shift_size = (widow_size[0]//4, widow_size[1]//4)
if rand_num > 0.5 and rand_num <= 0.75:
    shift_size = (widow_size[0]//4*2, widow_size[1]//4*2)
if rand_num > 0.75 and rand_num <= 1:
    shift_size = (widow_size[0]//4*3, widow_size[1]//4*3)
```

```python
if type(shift_size) == list or type(shift_size) == tuple:
    if shift_size[0] > 0:
        x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
```

以上程式碼呈現作者提出的 Random Shift 策略：從四種位移量中隨機選擇，再實際移動 Window 所包含的特徵。例如 64 × 64 的 Window，候選位移為 (0, 0)、(16, 16)、(32, 32)、(48, 48)。

Large Windows 與跨步驟的 Window Shifts 共同兼顧效率與跨區域資訊交換，但並不代表單次 Attention 等同 Global Attention。這也正是本次額外實驗希望進一步觀察的問題。

---

*本章聚焦主文的核心方法及本次 SD 1.5 實驗；不展開其他 Backbone、極高解析度設定或底層張量操作。資料來源：[原論文 Section 3、Appendix B](https://arxiv.org/abs/2311.17528v2)；[官方 hidiffusion.py（Commit e9ec39a，Apache-2.0）](https://github.com/megvii-research/HiDiffusion/blob/e9ec39a58805c3c44c650e2e745c0aa600824f0e/hidiffusion/hidiffusion.py)；[Diffusers 0.27.2 — upsampling.py（Apache-2.0）](https://github.com/huggingface/diffusers/blob/v0.27.2/src/diffusers/models/upsampling.py)。*
