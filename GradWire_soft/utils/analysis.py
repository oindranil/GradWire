"""
program: analysis routines for GradWire 

"""

import numpy as np
import pandas as pd

def get_weighted_s_homophily(
        edge_index,
        edge_weight,
        sens):
    """
    Weighted sensitive-attribute homophily.

    Returns the fraction of total edge weight
    assigned to same-sensitive-attribute edges.
    """

    src = edge_index[0]
    dst = edge_index[1]

    same_sens = (
        sens[src] ==
        sens[dst]
    ).float()

    weighted_same = (
        edge_weight * same_sens
    ).sum()

    total_weight = edge_weight.sum()

    if total_weight.item() == 0:
        return 0.0

    return (
        weighted_same /
        total_weight
    ).item()

def get_edge_stats(edge_weight, n_pos):
    """
    Compute statistics separately for
    positive edges and sampled non-edges.
    """

    pos_w = edge_weight[:n_pos]
    neg_w = edge_weight[n_pos:]

    stats = {

        # means
        "pos_mean":
            pos_w.mean().item(),

        "neg_mean":
            neg_w.mean().item(),

        # active counts
        "pos_active":
            (pos_w > 0.5).sum().item(),

        "neg_active":
            (neg_w > 0.5).sum().item(),

        # active fractions
        "pos_active_ratio":
            (pos_w > 0.5).float().mean().item(),

        "neg_active_ratio":
            (neg_w > 0.5).float().mean().item()
    }

    return stats

def get_summary_metrics(
        acc,
        f1,
        sp,
        eo):
    """
    Utility and fairness summary metrics.
    """

    utility = (
        acc + f1
    ) / 2.0

    fairness = np.sqrt(
        sp**2 +
        eo**2
    )

    return utility, fairness

def log_epoch_stats(
        history,
        epoch,
        utility,
        fairness,
        s_homophily,
        pos_l2,
        pos_mean,
        pos_std,
        neg_l2,
        neg_mean,
        neg_std):
    """
    Append one epoch worth of statistics.
    """

    history.append({
        "epoch": epoch,
        "utility": utility,
        "fairness": fairness,
        "s_homophily": s_homophily,
        "pos_l2": pos_l2,
        "pos_mean": pos_mean,
        "pos_std": pos_std,
        "neg_l2": neg_l2,
        "neg_mean": neg_mean,
        "neg_std": neg_std
    })
        
def save_history(
        history,
        filename):

    df = pd.DataFrame(history)

    df.to_csv(
        filename,
        index=False
    )
    
def plot_edge_weight_histogram(
        edge_weight,
        edge_type,
        filename):

    import numpy as np
    import matplotlib.pyplot as plt

    weights = edge_weight.detach().cpu().numpy()
    edge_type = edge_type.detach().cpu().numpy()

    pos_w = weights[edge_type == 1]
    neg_w = weights[edge_type == 0]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8, 3)
    )
    axes[0].set_xlim(0.0, 0.1)
    axes[1].set_xlim(0.9, 1.0)

    # -------------------------
    # Negative edges
    # -------------------------
    neg_bins = np.arange(
        0.0,
        0.101,
        0.01
    )

    axes[0].hist(
        neg_w,
        bins=neg_bins,
        edgecolor="black"
    )

    axes[0].set_title(
        "Negative Edges"
    )

    axes[0].set_xlabel(
        "Edge Weight"
    )

    axes[0].set_ylabel(
        "Count"
    )

    axes[0].set_xticks(
        neg_bins
    )

    # -------------------------
    # Positive edges
    # -------------------------
    pos_bins = np.arange(
        0.90,
        1.001,
        0.01
    )

    axes[1].hist(
        pos_w,
        bins=pos_bins,
        edgecolor="black"
    )

    axes[1].set_title(
        "Positive Edges"
    )

    axes[1].set_xlabel(
        "Edge Weight"
    )

    axes[1].set_xticks(
        pos_bins
    )

    fig.suptitle(
        "Final Edge Weight Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def save_edge_weights(
        edge_weight,
        edge_type,
        filename):

    np.savez(
        filename,
        edge_weight=edge_weight.detach().cpu().numpy(),
        edge_type=edge_type.detach().cpu().numpy()
    )
    
    