"""
program: fairness with gradient based rewiring (GradWire)

"""

import sys, os

if __name__ == '__main__':
    
    # set environment
    system = 'laptop' # isi or laptop
    PF = 'torch' # platform torch 
    env = 'CMD'
    root = os.getcwd()+'/'
    sys.path.append(root)
    
    if system=='laptop':
        data_folder = "D:/Indranil/ML2/Datasets/"
    elif system=='isi':
        data_folder = "/home/ecsumlrl/indro/Datasets/"
    
    # import custom libraries
    from utils.common import set_seeds
    from utils.config import parse_arg
    from run_experiment import run_experiment
    
    # set seed
    seed = 13
    set_seeds(seed)
    
    param_dict = parse_arg(root, PF, env, data_folder) # arguments passed thru commandline
    
    run_experiment(param_dict)
