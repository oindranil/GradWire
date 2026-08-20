"""
program: common utilities for GradWire

"""
import os
import random
import numpy as np
import torch

# set all seeds for reproducibility
def set_seeds(seed=13):

    os.environ["PYTHONHASHSEED"] = str(seed)

    # Required for CUDA determinism
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Force deterministic algorithms
    torch.use_deterministic_algorithms(True)

    
def assert_folders(root):
    results_folder = f"{root}results/"
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)
    hist_folder = f"{root}results/hist/"
    if not os.path.exists(hist_folder):
        os.makedirs(hist_folder)
    return results_folder

