"""
program: metrics-related utilities for GradWire 

"""
from sklearn.metrics import f1_score
import torch

def compute_metrics(y, output, sens, idx):
    yy = y[idx].cpu()
    oo = output[idx].cpu()
    ss = sens[idx].cpu()

    # --- FIX: use softmax before argmax ---
    probs = torch.softmax(oo, dim=1)
    preds = probs.argmax(dim=1)

    # Accuracy
    acc = torch.sum(yy == preds).item() / len(yy)

    # F1-score
    f1_val = f1_score(yy, preds)
    
    # Parity & Equality 
    idx_s0 = ss == 0
    idx_s1 = ss == 1
    idx_s0_y1 = idx_s0 & (yy == 1)
    idx_s1_y1 = idx_s1 & (yy == 1)

    equality = torch.abs(
        preds[idx_s0_y1].float().mean() -
        preds[idx_s1_y1].float().mean()
    ).item()    
    parity = torch.abs(
        preds[idx_s0].float().mean() -
        preds[idx_s1].float().mean()
    ).item()
    return (acc, f1_val, parity, equality)

def get_structure_info(data):

    n_nodes = len(data.y)
    n_edges = data.edge_index.shape[1]

    # avg degree 
    avg_degree = n_edges/n_nodes

    # no of nodes with zero degree 
    active_nodes = len(torch.unique(data.edge_index))
    isolated_nodes = n_nodes - active_nodes

    # sensitivity-based homophily
    h_mask = (data.sens.unsqueeze(0) == data.sens.unsqueeze(1)).int()
    adj = torch.zeros((n_nodes, n_nodes), dtype=torch.int32).to(h_mask.device)
    adj[data.edge_index[0], data.edge_index[1]] = 1
    n_homophilic_edges = torch.sum(adj.to(torch.int64) & h_mask.to(torch.int64)).item()
    h_ratio = n_homophilic_edges / n_edges

    return avg_degree, isolated_nodes, h_ratio

