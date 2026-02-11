def calculate_egs_index(alpha, num_nodes):
    """
    Calculates the Entropy-based Gini-Simpson index from GNN attention.
    High GS (~1) indicates a diversity hub (e.g., SNCA).
    """
    # Assuming alpha is the attention weight vector from GATConv
    # alpha shape: [num_edges, num_heads]
    
    # Aggregate squared attention per node
    # This is a simplified representation of the EGS logic
    egs_indices = []
    for node_idx in range(num_nodes):
        # Compute 1 - sum(alpha^2) for neighbors
        # (Implementation details vary based on edge_index structure)
        node_weights = alpha[node_idx] # Simplified
        gs_i = 1 - torch.sum(node_weights**2)
        egs_indices.append(gs_i)
        
    return torch.stack(egs_indices)