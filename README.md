# GNN-EGS: Resolving Survival Bypasses in Parkinson’s Disease
**Official Implementation of the Entropy-based Gini-Simpson Graph Neural Network Framework**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## 1. Executive Summary: The Medical Innovation
The **GNN-EGS framework** represents a landmark shift in precision neurology. Traditional association studies (GWAS/EWAS) often fail to resolve the non-linear "dark matter" of neurodegeneration—specifically the compensatory survival bypasses that maintain neuronal health during proteostatic collapse. 



By leveraging **Information Entropy** and **Graph Neural Networks (GNN)**, this framework identifies **Diversity Hubs**—nodes like *SNCA* and the *USP30-Mfn2* axis—that exhibit high functional pleiotropy. Our "Judicial Discovery" engine rewards cellular "repentance," ensuring that these vital survival mechanisms are not discarded as statistical noise but are instead prioritized for targeted neuroprotection.

## 2. Key Scientific Pillars
* **Entropy-based Gini-Simpson (EGS) Index:** A novel metric for quantifying a node's regulatory influence across divergent biological layers.
* **Robust M-Estimation:** A variance-stabilizing kernel that neutralizes heteroscedastic noise in High-Dimensional Low Sample Size (HDLSS) clinical cohorts (e.g., PPMI, BioFIND).
* **Theorem 1 (Stochastic Dominance):** A rigorous mathematical proof ensuring that penalized p-values favor high-entropy hubs, facilitating the discovery of non-linear compensatory paths.



## 3. Repository Architecture
The repository is structured for modularity and clinical reproducibility:
```text
PD-GNN-EGS-Robust/
├── data/                   # Clinical manifolds & Graph Edges
├── src/                    # The "Law" (Core Engine)
│   ├── generate_data.py    # Simulated Multi-Omics Manifold Creation
│   ├── data_loader.py      # Interactome Data Ingestion
│   ├── manifold.py         # Huber-weighted Variance Stabilization
│   ├── model.py            # GAT-based GNN Architecture
│   ├── entropy.py          # EGS Index Computation
│   ├── pipeline.py         # Integrated Discovery Logic
│   └── run_all.py          # Global Execution Script
├── notebooks/              # The "Evidence" (Showcases)
│   └── discovery_demo.ipynb
└── requirements.txt        # Dependency Manifest