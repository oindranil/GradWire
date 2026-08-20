import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedSAGELayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        # EXACT PyG structure
        self.lin_l = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x, edge_index, edge_weight):
        row, col = edge_index

        # --- Step 1: aggregate neighbors (weighted mean) ---
        messages = x[col] * edge_weight.unsqueeze(-1)

        agg = torch.zeros_like(x)
        agg.index_add_(0, row, messages)

        deg = torch.zeros(x.size(0), device=x.device)
        deg.index_add_(0, row, edge_weight)

        deg = deg.clamp(min=1e-8)
        agg = agg / deg.unsqueeze(-1)

        # --- Step 2: apply separate linear transforms AFTER aggregation ---
        out = self.lin_l(agg) + self.lin_r(x)

        # --- Step 3: normalization (matches normalize=True) ---
        out = F.normalize(out, p=2, dim=-1)

        return out

# ----------------
# Full SAGE Model 
# ----------------
class SAGE(nn.Module):
    def __init__(self, param_dict):
        super().__init__()

        self.conv1 = WeightedSAGELayer(param_dict['n_features'], param_dict['hidden'])
        self.conv2 = WeightedSAGELayer(param_dict['hidden'], param_dict['hidden'])

        # EXACT same transition block as FairINV
        self.transition = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(param_dict['hidden']),
            nn.Dropout(param_dict['dropout'])
        )

        self.classifier = nn.Linear(param_dict['hidden'], param_dict['n_classes'])

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, x, edge_index, edge_weight):

        # Layer 1
        x = self.conv1(x, edge_index, edge_weight)

        # Transition block (same as FairINV)
        x = self.transition(x)

        # Layer 2
        x = self.conv2(x, edge_index, edge_weight)

        # Output
        x = self.classifier(x)

        return x