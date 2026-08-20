"""
program: common utilities for GradWire

"""
from numpy.random import seed as np_seed
from random import seed as random_seed
import torch
import os

# set all seeds for reproducibility
def set_seeds(seed=13):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random_seed(seed)
    np_seed(seed)

    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
def assert_folders(root):
    results_folder = f"{root}results/"
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)
    hist_folder = f"{root}results/hist/"
    if not os.path.exists(hist_folder):
        os.makedirs(hist_folder)
    return results_folder

