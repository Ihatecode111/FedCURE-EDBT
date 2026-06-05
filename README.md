# FedCURE: Zero-Downtime Distributed Data Repair via Regime-Aware Causal Views (EDBT 2027)

This repository contains the official core library and system middleware components for the paper **"Zero-Downtime Distributed Data Repair via Regime-Aware Causal Views"**. 

FedCURE is a distributed data repair middleware explicitly designed for heterogeneous spatiotemporal databases. It physically decouples the imputation pipeline into client-side temporal extraction (via Mamba) and server-side causal topology aggregation. This architecture enables robust noise defense and achieves $\mathcal{O}(1)$ zero-downtime evolution via Causal Materialized Views.

## 1. Repository Structure

To facilitate transparent artifact evaluation and pure structural integration, we adopt a flat, minimalist library design. The repository strictly isolates the core system contributions without complex nested directories:

* `preprocess.py` - Heterogeneous missingness mask ($\rho_k$) generation and data corruption pipeline.
* `client_mamba.py` - Linear-complexity temporal dynamic extraction and structural decoupling (Section 4.1).
* `server_robust.py` - Causality-driven robust aggregation and topological trust evaluation (Section 4.2).
* `materialized_views.py` - $\mathcal{O}(1)$ approximate query and zero-downtime evolution engine (Section 4.3).
* `requirements.txt` - Minimal dependency environment configurations.

## 2. Environment Setup

We recommend using [Anaconda](https://www.anaconda.com/) to manage the environment. The underlying system has been thoroughly tested on Ubuntu 22.04 with Python 3.9 and PyTorch 2.1.

```bash
# Clone the repository
git clone [https://github.com/lcxlwxy-droid/FedCURE.git](https://github.com/lcxlwxy-droid/FedCURE.git)
cd FedCURE

# Create and activate the conda environment
conda create -n fedcure python=3.9 -y
conda activate fedcure

# Install dependencies
pip install -r requirements.txt
```
*(Note: `mamba-ssm` requires CUDA to compile. If you are evaluating the structural codebase on a CPU-only machine, the system will automatically fallback to a dummy structural sequence block to preserve the pipeline's integrity and prevent execution crashes.)*

## 3. Data Preparation

To adhere to strict storage limits and academic data redistribution policies, we do not bundle the massive raw spatiotemporal benchmark datasets in this repository. Please obtain the datasets directly from their canonical academic sources:

* **Intel Lab Sensor Data**: [MIT CSAIL Database Group](http://db.csail.mit.edu/labdata/labdata.html)
* **UCI Electricity**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
* **Beijing Air-Quality**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

Once downloaded, place the raw files in your local data directory and utilize the `preprocess.py` module. This module automates the formatting process and rigorously injects the heterogeneous missingness masks ($\rho_k$) and block missing scenarios exactly as detailed in Section 5.1 of the paper.

## 4. Core Middleware Usage & Verification

Rather than providing a rigid, error-prone monolithic execution script that may fail across varying hardware setups, we provide the raw, decoupled middleware components. Reviewers and database practitioners can independently instantiate and verify the core mechanisms as follows.

### 4.1 Simulating Heterogeneous Corruption (Section 3.2)
Use the preprocessing module to dynamically inject dataset corruption simulating authentic wide-area IoT failures.

```python
import torch
from preprocess import HeterogeneousCorruptionInjector

injector = HeterogeneousCorruptionInjector(seed=42)
raw_data = torch.randn(100, 5) # Example: T=100 sequence length, D=5 spatial nodes

# Simulate a severely damaged edge node with 90% missingness (\rho_k = 0.9)
X_tilde_k, M_k = injector.apply_heterogeneous_corruption(raw_data, rho_k=0.9)
```

### 4.2 Client-Side: Structural-Temporal Decoupling (Section 4.1)
The edge client strictly retains temporal dynamics locally while outputting the topological skeleton for privacy-preserving federation.

```python
from client_mamba import ClientFedCURE

# Initialize the client middleware for 5 sensor nodes
client_engine = ClientFedCURE(num_nodes=5, d_model=32)

# Impute data locally (temporal extraction + causal message passing)
imputed_Z = client_engine(X_tilde_k, M_k)

# Extract the sparse Causal Skeleton S^(k) for server aggregation (O(D^2) payload)
upload_payload = client_engine.S_k 
```

### 4.3 Server-Side: Causality-Driven Robust Aggregation (Section 4.2)
The server evaluates topological violations to defend against Byzantine failures and heterogeneous structural noise.

```python
from server_robust import CausalityDrivenAggregator

# Initialize the robust aggregator with sensitivity hyperparameters
server_aggregator = CausalityDrivenAggregator(gamma1=1.0, gamma2=1.0)

# 1. Compute Topological Violation Score (\nu_k) against the global consensus
nu_k = server_aggregator.compute_causal_violation_score(upload_payload, S_global_consensus)

# 2. Calculate the robust dual-factor upload gating weight (\alpha_k)
alpha_weights = server_aggregator.compute_upload_weights(violation_scores, corruption_rates)

# 3. Safely aggregate the global causal skeleton
S_global_updated = server_aggregator.aggregate_global_skeleton(client_skeletons, alpha_weights)
```

### 4.4 System Evolution: Causal Materialized Views (Section 4.3)
Bypass the computationally prohibitive $\mathcal{O}(D^2)$ online retraining by serving pre-computed causal views to newly onboarded dynamic nodes.

```python
from materialized_views import CausalMaterializedViewEngine

view_engine = CausalMaterializedViewEngine(num_views=4, signature_dim=32)

# ... (Assume views are asynchronously materialized in cache during low-load windows) ...

# O(1) Zero-Downtime Onboarding execution: 
# The new node sends a brief state signature (e_new), and the server dispatches the exact topological prior
matched_causal_view = view_engine.approximate_view_query(e_new)
```

## 5. Acknowledgments
This middleware architecture utilizes the highly efficient state-space model implementation provided by the [Mamba](https://github.com/state-spaces/mamba) project. We gratefully acknowledge the authors and the open-source community for their foundational contributions to linear-time sequence modeling.
