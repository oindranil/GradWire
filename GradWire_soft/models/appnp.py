import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops


class WeightedAPPNPPropagation(nn.Module):

    def __init__(self, K, alpha):
        super().__init__()

        self.K = K
        self.alpha = alpha

    def forward(self, x, edge_index, edge_weight):

        # ---------------------------------
        # Add self loops
        # ---------------------------------
        edge_index, edge_weight = add_self_loops(
            edge_index,
            edge_weight,
            fill_value=1.0,
            num_nodes=x.size(0)
        )

        row, col = edge_index

        # ---------------------------------
        # Degree normalization
        # ---------------------------------
        deg = torch.zeros(
            x.size(0),
            device=x.device
        )

        deg.index_add_(0, row, edge_weight)

        deg = deg.clamp(min=1e-8)

        deg_inv_sqrt = deg.pow(-0.5)

        norm = (
            deg_inv_sqrt[row]
            * edge_weight
            * deg_inv_sqrt[col]
        )

        # ---------------------------------
        # Initial representation
        # ---------------------------------
        h0 = x

        # ---------------------------------
        # Propagation
        # ---------------------------------
        for _ in range(self.K):

            messages = x[col] * norm.unsqueeze(-1)

            agg = torch.zeros_like(x)

            agg.index_add_(0, row, messages)

            x = (
                (1 - self.alpha) * agg
                +
                self.alpha * h0
            )

        return x


# ---------------------------------
# Full APPNP Model
# ---------------------------------
class APPNP(nn.Module):

    def __init__(self, param_dict):
        super().__init__()

        hidden = param_dict['hidden']

        self.lin1 = nn.Linear(
            param_dict['n_features'],
            hidden
        )

        self.lin2 = nn.Linear(
            hidden,
            param_dict['n_classes']
        )

        self.dropout = param_dict['dropout']

        self.prop1 = WeightedAPPNPPropagation(
            param_dict['K'],
            param_dict['alpha']
        )

        self.reset_parameters()

    def reset_parameters(self):

        torch.nn.init.xavier_uniform_(self.lin1.weight)
        torch.nn.init.xavier_uniform_(self.lin2.weight)

        if self.lin1.bias is not None:
            self.lin1.bias.data.fill_(0.0)

        if self.lin2.bias is not None:
            self.lin2.bias.data.fill_(0.0)

    def forward(self, x, edge_index, edge_weight):

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = F.relu(self.lin1(x))

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.lin2(x)

        x = self.prop1(
            x,
            edge_index,
            edge_weight
        )

        return x