# 🚀 TiMi: A Plug-and-Play Multi-Grained Late-Fusion Framework for Time-Series Forecasting

> **Note:** This project is an independent research implementation aimed at exploring multi-modal capabilities (Text + Time Series) in deep forecasting models.

TiMi (Time-Series Multi-Modal Integration) is a decoupled, model-agnostic late-fusion framework. It successfully mitigates the "noise penetration" problem in multi-modal time-series forecasting by introducing a dual-channel adaptive routing mechanism and a cosine-similarity-based hard gating threshold.

By seamlessly integrating with state-of-the-art backbones (such as PatchTST and Autoformer), TiMi significantly enhances prediction stability and accuracy without altering the core architecture of the underlying models.

## ✨ Key Features & Architectural Insights

* **Decoupled Backbone-Fusion Design**: Built with a highly modular architecture. The temporal feature extractors (`models/backbones`) and multi-modal alignment gates (`models/fusion`) are strictly isolated, enabling one-click assembly.
* **Adaptive Dual-Channel Routing (Hybrid)**: Integrates both lightweight macro-bias injection (`timi_inj`) and deep micro-reprogramming (`timi_reprog`). The fusion granularity is dynamically balanced during training via learnable weights (`inj_alpha`, `reprog_alpha`).
* **Noise Margin Mechanism**: Implements a strict `0.0` cosine-similarity dead zone to physically block irrelevant or out-of-domain textual noise from contaminating the temporal representation.
* **Deep Algorithmic Insight (The iTransformer Phenomenon)**: Thoroughly investigated the dimensional rejection between Channel Independence inverted architectures (e.g., iTransformer) and traditional multi-modal injections, contributing valuable insights to the field of temporal tokenization.

## 📂 Project Structure

```text
TiMi-Forecasting/
├── data/
│   └── dataloader.py            # Custom Dataset supporting (Time-series + Text Embeddings)
├── models/
│   ├── backbones/               # Pure Temporal Feature Extractors
│   │   ├── patchtst.py
│   │   ├── autoformer.py
│   │   └── itransformer.py
│   ├── fusion/                  # TiMi Arsenal
│   │   ├── semantic_gate.py     # Hard threshold & similarity alignment
│   │   ├── reprogramming.py     # Cross-attention prototype reprogramming
│   │   └── tmoe.py              # Text Mixture-of-Experts
│   └── timi_wrapper.py          # The Core Assembler
├── scripts/
│   └── full_experiment.py       # Time-MMD grade pipeline with resume capability
├── outputs/                     # best_hyperparams
└── README.md

```

## 📊 Benchmark Results

Extensive experiments demonstrate that TiMi drastically improves baseline performance. Below is a subset of the benchmark on the **Agriculture (H=6)** and **Traffic (H=10)** datasets.

| Dataset | Backbone | Fusion Strategy | MSE ⬇️ | MAE ⬇️ |
| --- | --- | --- | --- | --- |
| **Agriculture** | PatchTST | `baseline` | 0.0934 | 0.2067 |
| **Agriculture** | PatchTST | **`timi_inj`** | **0.0810** | **0.1953** |
| Traffic | PatchTST | `baseline` | 0.1106 | 0.1781 |
| Traffic | PatchTST | **`timi_hybrid`** | **0.0945** | **0.1585** |
| Traffic | Autoformer | `baseline` | 0.1292 | 0.2379 |
| Traffic | Autoformer | **`timi_hybrid`** | **0.0977** | **0.1948** |

> **🔥 Highlight:** TiMi achieves the most dramatic relative improvement on the **Autoformer** backbone. By treating the textual representation as an exogenous knowledge base, TiMi successfully compensates for the missing external variables during Autoformer's series decomposition, plummeting the Traffic MSE from 0.1292 to 0.0977.

## 🚀 Quick Start

### 1. Requirements

Install the necessary dependencies. Ensure you have PyTorch 2.0+ compiled with CUDA.

```bash
pip install -r requirements.txt

```

### 2. Data Preparation

Due to the size of the multi-modal text embeddings (1024-dim), the pre-processed datasets are hosted externally.

* Download the processed dataset from [Link to your Google Drive / HuggingFace Dataset]
* Place the extracted files into the `./data/` directory.

### 3. One-Click Reproducibility

The `full_experiment.py` script is designed as an industrial-grade pipeline with built-in state persistence and checkpoint recovery.

To run the full suite for a specific backbone:

```bash
python3 scripts/full_experiment.py

```

*(You can modify the `backbones` and `fusion_strategies` lists within the `main()` function to customize your experiment matrix).*

