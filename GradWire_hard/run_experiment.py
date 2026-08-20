"""
program: fairness with gradient based rewiring (GradWire)

"""

# import libraries
import pandas as pd
import numpy as np
import copy
import gc

from utils.common import set_seeds, assert_folders
from utils.plotting import get_filename, plot_history
from utils.analysis import save_history
from load import load_dataset, create_subgraph
from models.model import GradWire

def run_experiment(param_dict):
    # create dataframe to store results
    results_folder = assert_folders(param_dict['root'])
    result_cols = ['dataset', 'model', 'algo', 'loss', 
                   'lr_ce', 'weight_decay_ce', 'edge_wt_lr', 
                   'hidden', 'dropout', 'K', 'alpha', 
                   'tau', 'lambda_fair', 
                   'rewire_ratio', 'rewire_warmup', 'n2p', 'epochs', 
                   'Acc', 'F1', 'D_sp', 'D_eo', 
                   'Acc_std', 'F1_std', 'D_sp_std', 'D_eo_std']
    try:
       results_df = pd.read_csv(results_folder+'results.csv') 
    except:
        results_df = pd.DataFrame(columns = result_cols)
       
    # set up basic parameters
    model_name = param_dict['model_name']
    dataset_name = param_dict['dataset_name']
    env = param_dict['env']
    root = param_dict['root']
    
    # load dataset 
    graph_data = load_dataset(param_dict)
    #param_dict['orig_n_nodes'] = graph_data.num_nodes
    
    acc_list, f1_list, parity_list, equality_list = [], [], [], []
    
    i = 0
    valid_runs = 0   
    while valid_runs < param_dict['runs']:
        set_seeds(param_dict['seed']+i)
        sg = copy.deepcopy(graph_data)
        if dataset_name=='credit':
            sg = create_subgraph(sg, keep_ratio=0.5)
        sg = sg.to(param_dict['device'])
    
        model = GradWire(param_dict)
        model = model.to(param_dict['device'])
        
        # run GradWire training
        ANALYSIS_hist = model.run_training(sg, track_analysis=(valid_runs == 0))  
            
        if i==0 and ANALYSIS_hist is not None:        
        
            csv_file = (
                f"{results_folder}/history_"
                f"{dataset_name}_{model_name}.csv"
            )
        
            save_history(
                ANALYSIS_hist,
                csv_file
            )
        
            plot_history(
                ANALYSIS_hist,
                f"{results_folder}/history_"
                f"{dataset_name}_{model_name}"
            )

        acc_val, f1_val, parity, equality = model.evaluate(sg)
        # just to be safe, reject model crashes
        eps = 1e-4
        collapsed = (abs(parity) < eps and abs(equality) < eps)
        if collapsed:
            del model
            gc.collect()   
            i += 1
            if i>=2*param_dict['runs']:
                break
            else:
                continue
        else:    
            valid_runs += 1

            acc_list.append(acc_val)
            f1_list.append(f1_val)
            parity_list.append(parity)
            equality_list.append(equality)
            del model
            gc.collect()
            i += 1
    
            print(f"Run {valid_runs}/{param_dict['runs']}. ACC: {acc_val:.4f}, F1: {f1_val:.4f}, D_sp: {parity:.4f}, D_eo: {equality:.4f}")
            #print(f"   avg deg: {avg_degree:.1f}, 0-nodes: {isolated_nodes}, h: {h_ratio:.2f}")
        
    if len(acc_list) == 0:
        print("\nERROR: No valid runs obtained.\n")
        return

    acc_val = np.mean(acc_list)
    acc_std = np.std(acc_list)
    f1_val = np.mean(f1_list)
    f1_std = np.std(f1_list)
    parity = np.mean(parity_list)
    parity_std = np.std(parity_list)
    equality = np.mean(equality_list)
    equality_std = np.std(equality_list)
    
    print(f"\nACC: {acc_val:.4f}, F1: {f1_val:.4f}, D_sp: {parity:.4f}, D_eo: {equality:.4f}\n")
    
    results_df.loc[len(results_df)] = [dataset_name, model_name, param_dict['algo'], param_dict['loss'], 
                                   param_dict['lr_ce'], param_dict['weight_decay_ce'], param_dict['edge_wt_lr'],
                                   param_dict['hidden'], param_dict['dropout'], 
                                   param_dict['K'], param_dict['alpha'], 
                                   param_dict['tau'], param_dict['lambda_fair'],
                                   param_dict['rewire_ratio'], param_dict['rewire_warmup'],
                                   param_dict['n2p'], param_dict['epochs'], 
                                   acc_val, f1_val, parity, equality, acc_std, f1_std, parity_std, equality_std]
    results_df.to_csv(results_folder+'results.csv', index=False, float_format="%.5f")
    
    
