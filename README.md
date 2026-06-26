
---

# 🚀 TiMi: Core Implementation of Multi-Grained Late-Fusion for Time-Series

> **Note:** This repository contains the **core architectural implementation** of the TiMi framework. Due to the massive size of the multi-modal datasets and pre-computed text embeddings, we only provide the decoupled model structures and the experiment pipeline.

TiMi (Time-Series Multi-Modal Integration) is a decoupled, model-agnostic late-fusion framework. It mitigates the "noise penetration" problem in multi-modal time-series forecasting by introducing a dual-channel adaptive routing mechanism and a cosine-similarity-based hard gating threshold.

## 📂 Core Repository Structure

This minimalist repository focuses on the architectural decoupling of temporal backbones and multi-modal fusion components:

```text
TiMi-Forecasting/
├── data/
│   └── dataloader.py            # Dataset class handling (x_g, y_g, text_emb)
├── models/
│   ├── backbones/               # Pure Temporal Feature Extractors (In_channels = 1 or 7)
│   │   ├── patchtst.py
│   │   ├── autoformer.py
│   │   └── itransformer.py
│   ├── fusion/                  # TiMi Arsenal
│   │   ├── semantic_gate.py     # Hard threshold & similarity alignment
│   │   ├── reprogramming.py     # Cross-attention prototype reprogramming
│   │   └── tmoe.py              # Text Mixture-of-Experts
│   └── timi_wrapper.py          # The Core Assembler (Macro Late-Fusion)
├── scripts/
│   └── full_experiment.py       # Experiment matrix runner
└── README.md

```

## ⚠️ Prerequisite: Text Embeddings Generation

**This is not a plug-and-play execution repo.** To integrate text modalities with time-series data, you **MUST** pre-compute the text embeddings before running the pipeline.

1. **Extract Narratives:** Extract the textual narratives (e.g., financial news, clinical notes) aligned with your specific time-series window.
2. **Generate Embeddings (`text_emb`):** Pass these narratives through a Large Language Model (LLM) or a dedicated embedding model (e.g., Qwen, BGE-Large, RoBERTa) to generate high-dimensional vectors.
3. **Dimension Alignment:** Ensure the output dimension matches the `TEXT_DIM` defined in the scripts (Default is `1024-d`).
4. **Data Loader Feed:** Modify your local dataset to yield the tuple `(x_g, y_g, text_emb)` so it can be correctly digested by the `TiMiWrapper`.

## 🧠 Architectural Highlights

By separating the `forward_features` and `forward_head` of traditional SOTA backbones, TiMi acts as an interceptor. It introduces:

* **Adaptive Dual-Channel Routing (Hybrid)**: Integrates both lightweight macro-bias injection (`timi_inj`) and deep micro-reprogramming (`timi_reprog`). The fusion granularity is dynamically balanced during training via learnable weights (`inj_alpha`, `reprog_alpha`).
* **Noise Margin Mechanism**: Implements a strict `0.1` cosine-similarity dead zone to physically block irrelevant or out-of-domain textual noise from contaminating the temporal representation.

## 📊 Benchmark Results

Even though the checkpoints are not uploaded, the architecture has been rigorously tested. Below is a subset of the empirical results demonstrating how TiMi enhances base models (e.g., Autoformer and PatchTST) on standard benchmark datasets.

    dataset   backbone      fusion   avg_mse  avg_mae
Agriculture   patchtst timi_reprog  0.126333 0.233220
    Climate   patchtst timi_hybrid  0.345452 0.443286
    Economy autoformer    baseline  0.469228 0.464955
     Energy   patchtst    timi_inj  0.180033 0.300587
Environment   patchtst timi_reprog  0.271584 0.383788
  Health_US autoformer    timi_inj  1.384208 0.862097
   Security   patchtst    baseline 60.011933 3.628478
 SocialGood autoformer    timi_inj  0.743077 0.424409
    Traffic autoformer timi_reprog  0.095219 0.190134


*(Note: The severe performance degradation observed when applying TiMi to **iTransformer** reveals a fundamental dimensional rejection between Channel-Independence inverted architectures and traditional late-fusion injections. This is a key finding for future multi-modal time-series research.)*

## 💡 Running the Matrix

Once you have prepared your `(x_g, y_g, text_emb)` dataset, you can execute the full ablation matrix:

```bash
python3 scripts/full_experiment.py

```

---
