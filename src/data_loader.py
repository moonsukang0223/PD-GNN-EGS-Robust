import pandas as pd
import torch
from torch_geometric.data import Data

class PDDataLoader:
    """
    Gateway for ingesting clinical multi-omics manifolds.
    Translates raw CSV features and PyTorch edges into a GNN-compatible 
    interactome graph.
    """
    def __init__(self, data_path="data/"):
        self.data_path = data_path

    def load_manifold(self, manifold_file="synthetic_pd_manifold.csv", edge_file="interactome_edges.pt"):
        # Load the patient-feature matrix
        df = pd.read_csv(f"{self.data_path}{manifold_file}")
        
        # Separate features from labels (Label = PD State)
        x = torch.tensor(df.drop(columns=['Label']).values, dtype=torch.float)
        y = torch.tensor(df['Label'].values, dtype=torch.long)
        
        # Load the interactome edges
        edge_index = torch.load(f"{self.data_path}{edge_file}")
        
        # Construct the PyG Data object
        graph_data = Data(x=x, edge_index=edge_index, y=y)
        
        print(f"Ingestion Successful: {x.size(1)} nodes integrated with {edge_index.size(1)} edges.")
        return graph_data

    def get_feature_names(self, manifold_file="synthetic_pd_manifold.csv"):
        df = pd.read_csv(f"{self.data_path}{manifold_file}")
        return df.drop(columns=['Label']).columns.tolist()