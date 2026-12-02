# MC-STGAT-IDS: Momentum-Contrastive Spatio-Temporal Graph Attention for Multi-Domain IoT Intrusion Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Thesis PDF](https://img.shields.io/badge/Thesis-PDF-red.svg)](thesis.pdf)

> **Abstract:** Intrusion detection in heterogeneous IoT and enterprise networks faces three coupled challenges: static graph detectors miss multi-stage kill chains, standard temporal sequence models suffer low-pass dilution during volumetric DoS/DDoS bursts, and raw attention weights provide unfaithful post-hoc explanations. **MC-STGAT-IDS** unifies dynamic sliding-window graphs ($W=10\text{ s}, S=1\text{ s}, L=10$), Momentum Contrastive (**MoCo v2**) 3-layer Graph Attention pretraining, a **Temporal Fusion Transformer (TFT)** augmented with a **Dense Spatio-Temporal Highway** bypass, and a **three-tier grounded XAI** hierarchy (Attention Entropy, VSN gating, and 50-step Integrated Gradients). Evaluated under strictly chronological, leakage-free splits with a **60-second purge buffer**, MC-STGAT-IDS achieves **0.0000 FNR** ($119/119$ kill-chain attacks intercepted) and **0.33% FPR** on Gotham IoT 2025, reduces enterprise false alarms to **7.31% FPR** on NF-ToN-IoT-v3, and cuts volumetric flood miss rates from **30.54% to 1.25% FNR** on NF-BoT-IoT-v3.

---

## 1. System Architecture

MC-STGAT-IDS processes raw network telemetry through five sequential stages ($2.1\text{M}$ parameters; $12.4\text{ ms}$ single-window inference on an NVIDIA RTX 3070):

<p align="center">
  <img src="thesis/figures/redesigned/fig4_1_user_exact.png" alt="MC-STGAT-IDS End-to-End Five-Stage Pipeline Architecture" width="78%">
</p>

1. **Dynamic Graph Ingestion:** Segments flows into $10\text{ s}$ sliding windows ($S=1\text{ s}, L=10$) with $7$ node features, $10$ edge features, and $28$ graph-level structural descriptors, separated by a $60\text{ s}$ chronological purge buffer.
2. **Spatial GAT + MoCo v2 Pretraining:** A 3-layer edge-attributed GAT encoder pretrained via Momentum Contrast ($K=4{,}096$ negative queue, $\tau=0.07$) to separate minority attack families without label supervision.
3. **TFT + Dense Spatio-Temporal Highway:** Combines a Variable Selection Network (VSN), 2-layer BiGRU, and 2-head interpretable attention with a 4-conduit Dense Highway ($h_{\text{snap}}, h_{\text{max}}, h_{\text{mean}}, h_{\text{vel}}$) to prevent low-pass smoothing of burst floods.
4. **Joint Multi-Task Focal Heads:** Dual binary and multi-class focal-loss heads calibrated strictly on held-out validation partitions.
5. **Grounded 3-Tier XAI:** Treats Shannon attention entropy strictly as a temporal dispersion diagnostic, using VSN gating and 50-step Integrated Gradients for causal feature attribution.

---

## 2. Empirical Results

Evaluated against 11 baselines and ablations at identical sequence-terminal test units ($N=424$ Gotham IoT, $N=3{,}982$ NF-ToN-IoT-v3, $N=807$ NF-BoT-IoT-v3):

| Benchmark | Key Operational Challenge | MC-STGAT-IDS Performance |
| :--- | :--- | :--- |
| **Gotham IoT 2025** | Multi-stage kill chains | **0.0000 FNR** ($119/119$ caught), **0.33% FPR**, **0.9999 ROC-AUC**, **0.6754** Macro-F1 (Single) |
| **NF-ToN-IoT-v3** | Enterprise alert fatigue | **7.31% FPR** (3-seed ensemble vs. 25.81% Anomal-E), **0.9885 ROC-AUC** |
| **NF-BoT-IoT-v3** | Volumetric DoS/DDoS floods | Dense Highway cuts FNR **30.54% $\to$ 1.25%** ($\tau=0.7561$); **99.64%** caught at $\tau=0.1000$ |

<p align="center">
  <img src="thesis/figures/redesigned/fig6_1_binary_detection.png" alt="Binary F1 and ROC-AUC Across Benchmarks" width="90%">
</p>
<p align="center">
  <img src="thesis/figures/redesigned/fig6_2_threat_attribution_fpr.png" alt="Multi-Class Macro-F1 and False Alarm Rate Across Benchmarks" width="90%">
</p>

<p align="center">
  <img src="thesis/figures/redesigned/fig6_2_operational_triad.png" alt="Operational Superiority Triad Across Evaluation Benchmarks" width="90%">
</p>

<p align="center">
  <img src="thesis/figures/redesigned/fig6_4_dense_highway.png" alt="Dense Spatio-Temporal Highway Ablation on NF-BoT-IoT-v3" width="90%">
</p>

---

## 3. Repository Structure

```text
MC-STGAT-IDS/
├── thesis.pdf                          # Final compiled MSc thesis (122 pages)
├── thesis/                             # LaTeX source, chapters, and final figures
├── plots/                              # Experiment plots (baseline, comparison, ssl, xai, per_family)
├── tables/                             # LaTeX/CSV result tables
├── scripts/                            # CLI pipeline & master_result.json generator
├── master_result.json                  # Consolidated experimental metrics
├── 0_2_phase_Dataset_Explore.ipynb     # Phase 0: Exploratory data analysis
├── 1_1_phase_multi_window_graph.ipynb  # Phase 1: Multi-window graph analysis
├── 1_2_phase_graph_build.ipynb         # Phase 1: Dynamic graph construction
├── 1_3_phase_Baseline.ipynb            # Phase 1: 11-baseline evaluation
├── 2_1_phase_SSL_BYOL.ipynb            # Phase 2: Non-contrastive BYOL control
├── 2_2_phase_SSL_MOCO.ipynb            # Phase 2: MoCo v2 spatial pretraining
├── 3_1_phase_TFT_MOCO.ipynb            # Phase 3: TFT + Dense Highway (MoCo)
├── 3_1_phase_TFT_BYOL.ipynb            # Phase 3: TFT + Dense Highway (BYOL)
├── 3_2_phase_Visualization.ipynb       # Phase 3: Result visualization
├── 3_3_phase_XAI.ipynb                 # Phase 3: 3-tier grounded XAI
└── 4_1_phase_Controlled_Validation.ipynb
```

---

## 4. Quick Start & Documentation

```bash
pip install -r requirements.txt
```

- **Architecture & Pipeline:** [`ARCHITECTURE_AND_PIPELINE.md`](ARCHITECTURE_AND_PIPELINE.md)
- **Datasets & Splits:** [`DATASETS.md`](DATASETS.md)
- **Benchmarks & Metrics:** [`BENCHMARK_AND_RESULTS_REFERENCE.md`](BENCHMARK_AND_RESULTS_REFERENCE.md)
- **Environment Specs:** [`ENVIRONMENT.md`](ENVIRONMENT.md)

---

## License

This project is released under the [MIT License](LICENSE).
