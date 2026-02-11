import numpy as np
from sklearn.preprocessing import StandardScaler

def stabilize_manifold(X, modalities, delta=1.345):
    """
    Stabilizes multi-omics manifold using modality-specific 
    normalization and Huber-type weight penalization.
    """
    stabilized_X = np.zeros_like(X)
    
    # Modality-specific normalization
    for mod_indices in modalities:
        scaler = StandardScaler()
        stabilized_X[:, mod_indices] = scaler.fit_transform(X[:, mod_indices])
    
    # Sample-specific weighting (Huber-type estimator)
    median = np.median(stabilized_X, axis=0)
    diff = np.abs(stabilized_X - median)
    mad = np.median(diff, axis=0)
    
    # Robust weights to neutralize impulsive outliers
    weights = np.where(diff <= delta * mad, 1.0, (delta * mad) / (diff + 1e-9))
    return stabilized_X * weights