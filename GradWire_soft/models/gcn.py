import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops


class WeightedGCNLayer(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.lin = nn.Linear(in_channels, out_channels, bias=True)

    def forward(self, x, edge_index, edge_weight):

        # -----------------------------
        # Add self loops INSIDE layer
        # -----------------------------
        edge_index, edge_weight = add_self_loops(
            edge_index,
            edge_weight,
            fill_value=1.0,
            num_nodes=x.size(0)
        )

        row, col = edge_index

        # -----------------------------
        # Degree
        # -----------------------------
        deg = torch.zeros(
            x.size(0),
            device=x.device
        )

        deg.index_add_(0, row, edge_weight)

        deg = deg.clamp(min=1e-8)

        deg_inv_sqrt = deg.pow(-0.5)

        # -----------------------------
        # Symmetric normalization
        # -----------------------------
        norm = (
            deg_inv_sqrt[row]
            * edge_weight
            * deg_inv_sqrt[col]
        )

        # -----------------------------
        # Message passing
        # -----------------------------
        messages = x[col] * norm.unsqueeze(-1)

        agg = torch.zeros_like(x)

        agg.index_add_(0, row, messages)

        # -----------------------------
        # Linear transform
        # -----------------------------
        out = self.lin(agg)

        return out


# -----------------------------
# Full GCN Model
# -----------------------------
class GCN(nn.Module):

    def __init__(self, param_dict):
        super().__init__()

        hidden = param_dict['hidden']
        dropout = param_dict['dropout']

        self.gcn1 = WeightedGCNLayer(
            param_dict['n_features'],
            hidden
        )

        self.gcn2 = WeightedGCNLayer(
            hidden,
            hidden
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden,
            param_dict['n_classes']
        )

        self.reset_parameters()

    def reset_parameters(self):

        for m in self.modules():

            if isinstance(m, nn.Linear):

                torch.nn.init.xavier_uniform_(m.weight)

                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, x, edge_index, edge_weight):

        x = self.gcn1(x, edge_index, edge_weight)

        x = F.relu(x)

        x = self.dropout(x)

        x = self.gcn2(x, edge_index, edge_weight)

        x = F.relu(x)

        x = self.dropout(x)

        x = self.fc(x)

        return x