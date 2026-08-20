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
        n_added,
        n_deleted,
        cum_added,
        cum_deleted):
    """
    Append one epoch worth of statistics.
    """

    history.append({

        "epoch": epoch,
        "utility": utility,
        "fairness": fairness,
        "s_homophily": s_homophily,
        "n_added": n_added,
        "n_deleted" : n_deleted,
        "cum_added" : cum_added,
        "cum_deleted" : cum_deleted
    })
        

def save_history(
        history,
        filename):

    df = pd.DataFrame(history)

    df.to_csv(
        filename,
        index=False
    )