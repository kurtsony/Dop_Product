<p align="center">
  <img src="https://img.shields.io/badge/Status-Active%20Development-brightgreen?style=for-the-badge" alt="Status" />
  <img src="https://img.shields.io/badge/License-Proprietary-red?style=for-the-badge" alt="License" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/CUDA-Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA" />
</p>

<h1 align="center">⚕️ Precision Pharmacovigilance</h1>

<p align="center">
  <strong>Multimodal Adverse Drug Reaction Prediction & Clinical Risk Assessment Platform</strong>
</p>

<p align="center">
  <em>By <a href="#">Dop</a> — Intelligent drug safety, reimagined.</em>
</p>

---

<p align="center">
  <a href="assets/YC%20Demo%20Video.mp4">
    <img src="https://img.shields.io/badge/▶%20Watch%20Demo-Click%20to%20Play-blue?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch Demo" />
  </a>
</p>

https://github.com/Oracledelphio/Precision_Pharmacovigilance_Product/raw/main/assets/YC%20Demo%20Video.mp4

---

## Overview

**Precision Pharmacovigilance** is a proprietary clinical intelligence platform built by **Dop** that predicts adverse drug reactions (ADRs) before they occur — tailored to individual patient profiles.

By synthesising heterogeneous biomedical data streams through a purpose-built multimodal architecture, the system produces **patient-specific ADR risk reports** with calibrated confidence estimates and clinical interpretability, enabling healthcare professionals to make informed prescribing decisions.

> [!NOTE]
> This is a **proprietary product**. All source code, models, datasets, architecture designs, and documentation are the intellectual property of Dop and are protected under copyright law. See the [License](#license) section for details.

---

## Key Capabilities

| Capability | Description |
|:---|:---|
| **Patient-Specific Risk Scoring** | Generates individualised ADR risk profiles based on patient demographics, biomarkers, and clinical history |
| **Multi-Target Classification** | Simultaneously predicts risk across 30+ adverse reaction categories with per-target calibrated thresholds |
| **Clinical Seriousness Estimation** | Assesses likelihood of severe outcomes — hospitalisation, life-threatening events, disability, or fatality |
| **Uncertainty Quantification** | Provides confidence intervals for every prediction, distinguishing what the model knows from what it doesn't |
| **Explainable Predictions** | Feature-level attribution reveals *why* a particular risk is elevated, grounded in clinically meaningful factors |
| **Clinical Report Generation** | Produces structured, physician-ready risk reports with actionable recommendations |
| **Deployment-Ready Validation** | Built-in quality gates ensure models meet minimum viable performance thresholds before clinical use |

---

## How It Works

Precision Pharmacovigilance operates on four distinct data modalities, each processed by a specialised encoder, then fused through an attention-based mechanism that captures cross-modal interactions:

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│   Modality A ─── Molecular Structure ──── Graph Encoder          │
│   Modality B ─── Patient Physiology ───── Clinical Encoder       │
│   Modality C ─── Pharmacogenomics ─────── Variant Encoder        │
│   Modality D ─── Adverse Event History ── Sequential Encoder     │
│                                                                  │
│                   ┌───────────────────┐                          │
│         ─────────►│  Cross-Modal      │                          │
│         ─────────►│  Attention Fusion │──► ADR Risk Predictions  │
│         ─────────►│                   │──► Seriousness Score     │
│         ─────────►│                   │──► Uncertainty Estimates │
│                   └───────────────────┘                          │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### Data Sources

The system integrates and harmonises data from established biomedical repositories:

- **Patient physiological data** — National-scale health surveys covering demographics, biomarkers, metabolic panels, and lifestyle indicators
- **Drug molecular profiles** — Chemical structures, physicochemical properties, and computed molecular descriptors
- **Pharmacogenomic annotations** — Gene-drug interaction data mapping genetic variants to altered drug metabolism
- **Post-market surveillance records** — Millions of real-world adverse event reports from regulatory databases

---

## Platform Components

### Prediction Engine

The core engine orchestrates the full machine learning pipeline:

- Heterogeneous data ingestion and alignment
- Modality-aware feature engineering with clinical domain knowledge
- Ensemble model training with class-balanced loss optimisation
- Per-target threshold calibration for optimal sensitivity/specificity trade-offs
- Monte Carlo uncertainty estimation for prediction confidence

### Clinical Intelligence API

A production-grade REST API enables real-time integration with clinical systems:

- **Patient input** — Accept structured patient profiles with full biomarker panels
- **Drug lookup** — Query molecular structures from an extensive drug registry
- **Risk prediction** — Return ADR probabilities, uncertainties, and seriousness scores
- **Report generation** — Generate formatted clinical risk reports on demand
- **Molecular visualisation** — Render interactive drug structure diagrams

### Clinical Dashboard

An interactive web-based dashboard provides:

- Patient profile entry with comprehensive clinical parameters
- Drug search and selection from a curated registry
- Visual ADR risk heatmaps and probability distributions
- Downloadable clinical risk reports
- Molecular structure visualisation

---

## System Requirements

| Requirement | Specification |
|:---|:---|
| **Python** | 3.10 or higher |
| **GPU** | CUDA-compatible GPU recommended (CPU fallback available) |
| **Memory** | 16 GB RAM minimum; 32 GB recommended for full dataset processing |
| **Storage** | ~5 GB for datasets, models, and outputs |

---

## Getting Started

> **Access to this platform requires authorisation from Dop.** If you have been granted access, follow the setup instructions provided separately.

### Quick Start

```bash
# Install dependencies (from the provided requirements specification)
pip install -r requirements.txt

# Start the prediction API
python api.py

# Launch the clinical dashboard (in a separate terminal)
cd frontend && npm install && npm run dev
```

The API will be available at `http://localhost:8000` and the dashboard at `http://localhost:3000`.

---

## Project Structure

```
Precision_Pharmacovigilance/
├── api.py                    # Clinical Intelligence REST API
├── main.ipynb                # Full training & evaluation pipeline
├── adr_datasets.py           # Multi-modal data processing engine
├── adr_networks.py           # Neural architecture definitions
├── adr_engine.py             # Training, evaluation & reporting engine
├── frontend/                 # Clinical dashboard (Next.js)
│   ├── app/                  # Application routes and components
│   └── public/               # Static assets
├── outputs/                  # Processed datasets
├── adr_output/               # Model outputs and clinical reports
├── final_output/             # Production model artefacts
└── LICENSE                   # Proprietary license
```

---

## Performance

The platform is validated against rigorous clinical deployment criteria:

| Metric | Requirement | Description |
|:---|:---|:---|
| **AUPRC** | ≥ 0.30 (common ADRs) / ≥ 0.15 (rare ADRs) | Area Under Precision-Recall Curve — measures ranking quality under class imbalance |
| **Sensitivity** | ≥ 0.50 (common) / ≥ 0.40 (rare) | True positive rate — ability to catch real adverse reactions |
| **PPV** | ≥ 0.25 (common ADRs) | Positive Predictive Value — precision of positive predictions |
| **Seriousness AUPRC** | ≥ 0.55 | Ability to identify cases likely to result in serious outcomes |
| **Seriousness Sensitivity** | ≥ 0.65 | Catch rate for serious adverse events |

> All thresholds are calibrated per-target on held-out validation data to optimise for clinical utility.

---

## Disclaimer

This platform is designed as a **clinical decision support tool** and is intended to supplement — not replace — professional medical judgement. All predictions are probabilistic and derived from population-level pharmacovigilance data. Clinical decisions should always incorporate the treating physician's expertise, patient history, and current clinical guidelines.

---

## License

**© 2025–2026 Dop. All Rights Reserved.**

This software is proprietary and confidential. Unauthorised copying, modification, distribution, or use of this software, in whole or in part, is **strictly prohibited** without prior written consent from Dop.

This includes, but is not limited to:
- Reproduction or duplication of source code, models, or data
- Reverse engineering, decompilation, or disassembly
- Creation of derivative works
- Use for training competing systems
- Commercial, academic, or personal use without a valid license

Violations may result in civil and criminal penalties under applicable intellectual property law.

See [`LICENSE`](LICENSE) for the full license text.

---

<p align="center">
  <strong>Dop</strong> · Building Intelligent Healthcare Infrastructure
</p>