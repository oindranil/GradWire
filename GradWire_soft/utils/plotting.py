"""
program: plotting utilities for GradWire

"""
import matplotlib.pyplot as plt
import pandas as pd

# earlier version
def plot_hist(CE_hist, FAIR_hist, dataset_name, model_name, fname=None):

    fig, axes = plt.subplots(1, 2, figsize=(6, 3), dpi=600)

    # -------------------------
    # CE Loss
    # -------------------------
    axes[0].plot(CE_hist)
    axes[0].set_title("CE Loss")
    axes[0].set_xlabel("epochs")
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 1)

    # -------------------------
    # Fairness Loss
    # -------------------------
    axes[1].plot(FAIR_hist)
    axes[1].set_title("Fairness Loss")
    axes[1].set_xlabel("epochs")
    axes[1].set_ylabel("loss")
    axes[1].set_ylim(0, 0.1)

    plt.suptitle(f"{dataset_name} - {model_name}")
    plt.tight_layout()

    if fname is not None:
        plt.savefig(fname)
        plt.close()
    else:
        plt.show()
        

def plot_history(history, filename_prefix):

    df = pd.DataFrame(history)

    # ==========================================
    # Utility & Fairness
    # ==========================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4)
    )

    ax = axes[0]
    ax.plot(df["epoch"], df["utility"])
    ax.set_title("Utility")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Utility")
    ax.grid(True)

    ax = axes[1]
    ax.plot(df["epoch"], df["fairness"])
    ax.set_title("Fairness")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fairness")
    ax.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{filename_prefix}_utility_fairness.pdf",
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # Weighted Sensitive Homophily
    # ==========================================

    plt.figure(figsize=(5,4))

    plt.plot(
        df["epoch"],
        df["s_homophily"]
    )

    plt.xlabel("Epoch")
    plt.ylabel("Weighted S-Homophily")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{filename_prefix}_homophily.pdf",
        bbox_inches="tight"
    )

    plt.close()

def get_filename(param_dict):
    fname = f"{param_dict['root']}results/hist/{param_dict['dataset_name']}_{param_dict['model_name']}"
    fname += f"_{param_dict['loss']}"
    
    # backbone params
    fname += f"_{param_dict['lr_ce']}"
    fname += f"_{param_dict['gamma_ce']}"
    fname += f"_{param_dict['lr_fair']}"
    fname += f"_{param_dict['gamma_fair']}"
    fname += f"_{param_dict['hidden']}"
    fname += f"_{param_dict['dropout']}"
    fname += f"_{param_dict['lambda_fair']}"
    
    # appnp params
    fname += f"_K{param_dict['K']}"
    fname += f"_a{param_dict['alpha']}"
           
    # general params
    fname += f"_n2p{param_dict['n2p']}"
    
    fname += ".png"  
    return fname
