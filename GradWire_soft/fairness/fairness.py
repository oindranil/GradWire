"""
program: fairness-related utilities for GradWire 

"""
import torch
import torch.nn.functional as F

def compute_fairness_loss(loss_type, output, data, sens_attr_idx, counter_output=None):
    """
    Computes fairness loss based on type.

    Args:
        loss_type: "CF", "DFL"
        output: logits from model on original data
        data: PyG Data object
        sens_attr_idx: index of sensitive attribute in x
        counter_output: logits from counterfactual input (required for CF)

    Returns:
        scalar loss tensor
    """

    def safe_mean(x, eps=1e-8):
        if x.numel() == 0:
            return torch.tensor(0.0, device=x.device)
        return x.sum() / (x.numel() + eps)

    num_nodes = data.x.size(0)
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=data.x.device)
    train_mask[data.idx_train] = True

    Y = data.y
    sens = data.x[:, sens_attr_idx]

    group_A = (sens == 0)
    group_B = (sens == 1)

    if loss_type == "CF":
        if counter_output is None:
            raise ValueError("counter_output required for CF loss")
        return F.cross_entropy(counter_output, output.argmax(dim=1))

    # For TPR / FPR → use soft probabilities
    probs = torch.softmax(output, dim=1)[:, 1]

    qualified = (Y == 1)
    not_qualified = (Y == 0)

    if loss_type == "DFL":
        TPR_A = safe_mean(probs[train_mask & group_A & qualified])
        TPR_B = safe_mean(probs[train_mask & group_B & qualified])
        FPR_A = safe_mean(probs[train_mask & group_A & not_qualified])
        FPR_B = safe_mean(probs[train_mask & group_B & not_qualified])
        return torch.sqrt(((FPR_A - FPR_B).pow(2) + (TPR_A - TPR_B).pow(2)))
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


