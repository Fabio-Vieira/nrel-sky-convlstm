# Sky Image Forecasting with ConvLSTM

![Task](https://img.shields.io/badge/Task-Image%20Forecasting-blue)
![Model](https://img.shields.io/badge/Model-ConvLSTM-green)
![Framework](https://img.shields.io/badge/Framework-TensorFlow-orange)
![Baseline](https://img.shields.io/badge/Baseline-Persistence-red)
![Metric](https://img.shields.io/badge/Metric-SSIM-purple)
![Type](https://img.shields.io/badge/Project-Applied%20ML-black)

Short-term sky image prediction is a challenging problem with direct applications in solar energy forecasting and weather nowcasting.  

This project builds a lightweight ConvLSTM model to predict future sky images and evaluates whether it can outperform a strong baseline: **persistence (i.e., assuming the future looks like the present).**

---

## Why this matters

Accurate short-term forecasts of cloud movement are critical for:
- solar power generation
- energy grid stability
- real-time weather monitoring

However, this is a difficult problem because:
- cloud dynamics are highly non-linear  
- spatial and temporal dependencies interact  
- simple baselines are surprisingly strong  

In particular, the **persistence baseline** (last frame → future) performs very well at short horizons, making meaningful improvements hard to achieve.

---

## Approach

We frame this as a **sequence-to-sequence prediction problem**:

- Input: 6 past sky images  
- Output: next 2 future frames (t+1, t+2)

To model spatiotemporal dynamics, we use a **ConvLSTM architecture**, which combines:
- convolutional layers → spatial structure  
- recurrent dynamics → temporal evolution  

---

## Model

- Input shape: `(6, 128, 128, 3)`
- Output shape: `(2, 128, 128, 3)`
- Architecture:
  - stacked ConvLSTM layers
  - convolutional decoder for image reconstruction

The model is intentionally lightweight to keep the project reproducible on modest hardware.

---

## Training

- Loss: weighted hybrid, 0.6 × (1 − SSIM) + 0.3 × VGG16 perceptual loss (block3_conv3, L1 on feature maps) + 0.1 × L1
- Optimizer: Adam
- Batch size: 4
- Epochs: 30 (early stopping on validation loss, patience 5)
- Hardware: CPU (training took ~4 days)

Sky image prediction has a known problem: when the model is not sure where a cloud will move, a pixel-wise loss makes it predict the average of the possible futures, and that is a blurry image. So I combined three terms. SSIM is the main term. It compares local contrast and structure, so it penalizes blur. The perceptual term compares deep features from a pretrained VGG16, so it pushes for realistic texture and edges. The small L1 term keeps the absolute brightness and colour correct, because SSIM and perceptual features do not fully control that. The weights were a pragmatic choice to get sharper images, not the result of a formal search.

---

## Evaluation

We evaluate performance using:

- **SSIM (Structural Similarity Index)** — primary metric  
- Compared against a **persistence baseline**

Persistence is a strong and widely used baseline in short-term forecasting, making it a meaningful benchmark.

---

## Results

### Overall performance

![Summary](outputs/figures/test_metrics_summary_table.png)

The model achieves:

- **+5.1% improvement in SSIM over persistence**

---

### Per-frame performance

![Per-frame](outputs/figures/test_metrics_per_frame_table.png)

- **t+1:** +4.0% improvement  
- **t+2:** +6.3% improvement  

👉 Improvement increases with prediction horizon, suggesting the model captures temporal dynamics beyond simple persistence.

---

## Qualitative Results

### Example predictions

![Example 1](outputs/figures/prediction_example_1.png)  
![Example 2](outputs/figures/prediction_example_2.png)  
![Example 3](outputs/figures/prediction_example_3.png)

The model produces sharper and more structured predictions, especially for evolving cloud formations.

---

## Limitations

- Training performed on CPU → limited model capacity  
- Small architecture compared to production systems  
- Evaluation focused on SSIM (no domain-specific cloud metrics)  

---

## Future Work

- Train larger models on GPU  
- Extend prediction horizon  
- Explore perceptual or adversarial losses  
- Incorporate cloud segmentation or physics-informed features  

---

## How to run

Train:
```bash
python scripts/train.py
