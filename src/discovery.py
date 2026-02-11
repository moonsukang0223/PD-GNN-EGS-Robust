import numpy as np

def robust_penalized_fdr(raw_p_values, egs_indices, residuals, lmbda=0.5):
    """
    Implementation of Theorem 1: Stochastic Dominance of Penalized P-values.
    Incorporates EGS penalty and Huber-type robust kernels.
    """
    # Robust scale estimate (MAD)
    mad = np.median(np.abs(residuals - np.median(residuals)))
    
    # Huber-type influence function
    psi_r = np.clip(residuals / (mad + 1e-9), -1, 1)
    
    # Robust Penalized P-value: P_tilde = min(1, P * exp(penalty))
    penalty = lmbda * (egs_indices / (psi_r + 1e-9))
    penalized_p = np.minimum(1.0, raw_p_values * np.exp(penalty))
    
    return penalized_p