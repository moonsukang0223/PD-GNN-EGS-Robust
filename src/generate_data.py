import numpy as np
import pandas as pd
import torch
from pathlib import Path

def create_pd_synthetic_data(output_path="data/", n_samples=150, n_features=1000):
    """
    Generates a synthetic Parkinson's Disease Multi-Omics manifold.
    
    The dataset includes:
    - Pathological Hubs: SNCA (High-Entropy Hub)
    - Survival Bypasses: USP30-Mfn2 Axis (Non-linear compensatory path)
    - Noise: Heteroscedastic outliers typical of clinical HDLSS cohorts.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    # Feature Names: Simulate Transcriptomics (T), Proteomics (P), and Metabolomics (M)
    feature_names = [f"T_{i}" for i in range(400)] + \
                    [f"P_{i}" for i in range(400)] + \
                    [f"M_{i}" for i in range(200)]
    
    # Initialize baseline Gaussian distribution
    X = np.random.randn(n_samples, n_features)
    
    # --- Embedding Pathological Logic ---
    # 1. SNCA (Feature 0): The trigger of proteostatic collapse
    X[:, 0] += 1.5 
    
    # 2. USP30 (Feature 10): The compensatory diversity hub
    # We use a non-linear sine-wave response to simulate a "Bypass" mechanism
    X[:, 10] = 0.7 * np.sin(X[:, 0]) + np.random.normal(0, 0.1, n_samples)
    
    # 3. Mfn2 (Feature 50): The mitochondrial stability target
    X[:, 50] = 0.5 * X[:, 10] + np.random.normal(0, 0.05, n_samples)
    
    # --- Adding Clinical Heteroscedasticity ---
    # Add impulsive outliers to test the Robust M-estimation logic
    outlier_indices = np.random.choice(n_samples, 5, replace=False)
    X[outlier_indices, :] *= 5.0
    
    # Convert to DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['Label'] = np.where(X[:, 0] > 0.5, 1, 0) # 1 = PD State, 0 = Control
    
    # Save the manifold
    df.to_csv(f"{output_path}synthetic_pd_manifold.csv", index=False)
    
    # --- Generating the Adjacency Matrix (Interactome) ---
    # Creating biological edges for the GNN
    edge_index = torch.tensor([
        [0, 10, 10, 50, 0, 200, 300], # Source
        [10, 0, 50, 10, 5, 10, 50]    # Target
    ], dtype=torch.long)
    
    torch.save(edge_index, f"{output_path}interactome_edges.pt")
    
    print(f"Success: Clinical manifold and Interactome edges saved to {output_path}")

if __name__ == "__main__":
    create_pd_synthetic_data()