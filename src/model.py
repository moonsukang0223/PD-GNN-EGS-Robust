import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class EGSGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(EGSGNN, self).__init__()
        # Graph Attention Network layers
        self.conv1 = GATConv(in_channels, hidden_channels, heads=4, concat=True)
        self.conv2 = GATConv(hidden_channels * 4, out_channels, heads=1, concat=False)

    def forward(self, x, edge_index):
        # Layer 1 with attention coefficients
        x, (edge_idx, alpha) = self.conv1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        
        # Layer 2 for final embedding
        x = self.conv2(x, edge_index)
        return x, alpha