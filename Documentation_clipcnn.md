# ML Challenge 2025: Smart Product Pricing Solution Template

**Team Name:** Royal_recruits <br>
**Team Members:** Kartikeya chikkara,
Saksham Singh,
Sidhartha Garg,
Swarnima Prasad <br>
**Submission Date:** 13-10-2025

---

## 1. Executive Summary
We built a single multimodal model that fuses vision, language, and structured product metadata to predict price. The network combines CLIP vision and text encoders (last layers lightly unfrozen), a compact CNN over images, and learned embeddings for Unit and Value; all features are fused through an MLP and regressed to log(price). We optimize a composite loss (10× MSE on log-price + SMAPE on original price) with mixed-precision training and cosine scheduling for stable convergence aligned to the leaderboard metric.

---

## 2. How to Run

1. Run `src/preprocess.ipynb` to preprocess the dataset and prepare the data.
2. Run `src/clip_cnn_bn.ipynb` to train the model and generate predictions.

---

## 3. Methodology Overview

### 2.1 Problem Analysis
Product price depends on visual cues (brand, form factor, pack size), textual signals (title, bullets, description), and structured attributes (Value, Unit). Our EDA showed a heavy right-skew in prices that becomes well-behaved after log transform, and significant missingness in some text fields (especially description and bullets), while Unit/Value are largely present and informative.

**Key Observations:**
- Price distribution is highly skewed; log(1+price) is closer to normal and preferable for regression.
- Text availability: Item Name is almost always present; Product Description ~56% missing; Bullet Points ~27–45% missing; we concatenate available fields.
- Unit (~98.7% present) and Value (~98.7% parseable) provide useful signals; Value shows a positive but noisy correlation with price.
- Text length and word count vary widely, motivating normalization and robust modeling.

### 2.2 Solution Strategy
We use a multimodal single-model approach that jointly learns from images, text, and structured attributes. Text and images are encoded by CLIP (partially fine-tuned: 5 Layers Unfreezed) to leverage strong pretrained representations; a lightweight CNN branch over images learns complementary local features; Unit and Value are embedded/projected and fused with CLIP features via an MLP. The model outputs log(price), which is inverted for SMAPE calculation on original scale.

**Approach Type:** Single Model (Multimodal)  
**Core Innovation:** Joint fusion of CLIP vision/text embeddings, a parallel CNN image branch, and structured Unit/Value embeddings, trained with a balanced composite loss (log-space price MSE + SMAPE on original space) to predict log space price converted back for stable optimization aligned to the leaderboard metric.

---

## 3. Model Architecture

### 3.1 Architecture Overview
High-level flow: image and text are preprocessed by CLIPProcessor; CLIPVisionModel and CLIPTextModel produce global embeddings (pooler_output). In parallel, a compact CNN extracts additional image features. Structured features (Unit, Value) are embedded/projected into the same latent space. All features are concatenated and passed through a fusion MLP, then a regression head outputs log(price).


![alt text](image.png)


### 3.2 Model Components

**Text Processing Pipeline:**
- Preprocessing steps: Extracted and Concatenate Item Name + Bullet Points 1–5 + Product Description; tokenize with CLIPProcessor (padding="max_length", truncation, max_length=77).
- Model type: CLIPTextModel (e.g., openai/clip-vit-large-patch14) with pooler_output; last 5 encoder layers unfrozen.
- Key parameters: TEXT_MAX_LENGTH=77; batch size=16; AdamW param groups (CLIP lr=1e-5, others lr=1e-4); CosineAnnealingLR; mixed precision (autocast + GradScaler).

**Image Processing Pipeline:**
- Preprocessing steps: Resize images to 224x224 and then loaded the image via PIL; CLIPProcessor → pixel_values (3×224×224). In parallel, a CNN branch consumes image tensors (normalized) and outputs a 512-d feature.
- Model type: (1) CLIPVisionModel pooler_output (last 5 encoder layers unfrozen), and (2) Custom CNN: Conv2d→BN→ReLU→MaxPool repeated 5×, Flatten→Linear(256·7·7→512)→ReLU→Dropout.
- Key parameters: IMAGE_SIZE=(224,224); CNN output dim=512; dropout≈0.2; AdamW as above.

**Structured Feature Pipeline:**
- Unit: LabelEncoder over distinct units; nn.Embedding(num_units, 8).
- Value: StandardScaler over Value; Linear(1→8) to embed.

**Fusion and Regression:**
- Concat[cnn_features, vision_embed, text_embed, unit_embed, value_embed] → Fusion MLP (Linear→LayerNorm→GELU→Dropout: 256→128→64) → Linear(64→1) → log(price).

**Training Objective & Optimization:**
- Loss: 10× MSE(pred_log, log_price) + SMAPE(exp(pred_log)−1, price).
- Optimizer: AdamW with two param groups (CLIP vs. others); Scheduler: CosineAnnealingLR; Gradient Accumulation=2; Mixed Precision (autocast + GradScaler).


---


## 4. Model Performance

### 4.1 Validation Results
- **SMAPE Score:** 40.8818 (over 3% val set)
- **Val MSE (using log scale prices):** 0.4226


## 5. Conclusion
We proposed a multimodal price regressor that fuses CLIP vision/text representations, a lightweight CNN image branch, and structured Unit/Value features. Training in log space with a composite loss stabilizes learning while directly reflecting leaderboard SMAPE. Future work includes refined image normalization for the CNN branch, stronger regularization, and larger-scale pretraining/fine-tuning schedules.

---

## Appendix

### A. Code artefacts
Key files in this repository:
- `src/clip_cnn_bn.ipynb` (this is the multimodal model)
- `dataset/train_processed.csv`, `dataset/test_processed.csv` (inputs)
- `images/train/`, `images/test/` (image data)
- `models/` (saved checkpoints)
- `predictions/test_predictions_clip_cnn_bn.csv` (inference output)
- `dataset/EDA_COMBINED.md` and `dataset/eda_plots/` (comprehensive EDA)


### B. Additional Results
See `dataset/EDA_COMBINED.md` for: price distributions (raw/log), top Units, Value vs Price scatter, text length/word count histograms, word cloud, and missingness tables for train/test.

---

**Note:** This is a suggested template structure. Teams can modify and adapt the sections according to their specific solution approach while maintaining clarity and technical depth. Focus on highlighting the most important aspects of your solution.