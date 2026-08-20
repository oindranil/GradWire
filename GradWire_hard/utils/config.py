"""
program: config utilities for GradWire 

"""
import argparse
import pandas as pd
import torch
import ast

def parse_arg(root, PF, env, data_folder):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gcn')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--env', type=str, default='CMD')
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--n_nodes', type=int)
    parser.add_argument('--n_features', type=int)
    parser.add_argument('--n_classes', type=int, default=2)
    parser.add_argument('--max_nodes', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--lr_ce', type=float, default=0.001)
    parser.add_argument('--gamma_ce', type=float, default=0.99)
    parser.add_argument('--weight_decay_ce', type=float, default=1e-5)
    parser.add_argument('--edge_wt_lr', type=float, default=0.01)
    parser.add_argument('--K', type=int, default=1.0)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--data_folder', type=str, default="D:/Indranil/ML2/Datasets/")
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--n2p', type=float, default=2.0)
    parser.add_argument('--algo', type=str, default="hard") # rewiring mode
    parser.add_argument('--loss', type=str, default='DFL')
    parser.add_argument('--tau', type=float, default=10)
    parser.add_argument('--lambda_fair', type=float, default=0.2)
    parser.add_argument('--rewire_ratio', type=float, default=0.01)
    parser.add_argument('--rewire_warmup', type=int, default=200)

    args = parser.parse_args()
    args.dataset = args.dataset.strip()
    args.model = args.model.strip()
    args.data_folder = args.data_folder.strip()
    
    param_dict = {}

    param_dict['root'] = root
    param_dict['data_folder'] = data_folder
    param_dict['env'] = env
    param_dict['model_name'] = args.model
    param_dict['dataset_name'] = args.dataset
    param_dict['algo'] = args.algo
    param_dict['loss'] = args.loss
    param_dict['seed'] = args.seed
    param_dict['n_nodes'] = args.n_nodes
    param_dict['n_features'] = args.n_features
    param_dict['n_classes'] = args.n_classes
    param_dict['max_nodes'] = args.max_nodes
    param_dict['epochs'] = args.epochs    
    param_dict['lr_ce'] = args.lr_ce
    param_dict['gamma_ce'] = args.gamma_ce
    param_dict['weight_decay_ce'] = args.weight_decay_ce
    param_dict['edge_wt_lr'] = args.edge_wt_lr
    param_dict['hidden'] = args.hidden
    param_dict['dropout'] = args.dropout
    param_dict['K'] = args.K
    param_dict['alpha'] = args.alpha
    param_dict['tau'] = args.tau
    param_dict['lambda_fair'] = args.lambda_fair
    param_dict['rewire_ratio'] = args.rewire_ratio
    param_dict['rewire_warmup'] = args.rewire_warmup
    param_dict['n2p'] = args.n2p
    param_dict['runs'] = args.runs

    if args.dataset == 'credit':
            param_dict['n_nodes'] = 30000
            param_dict['n_features'] = 13
            param_dict['n_classes'] = 2
            param_dict['emb_features'] = 13
            param_dict['sens_attr'] = "Age"
            param_dict['sens_attr_idx'] = 1
            param_dict['sens_idx'] = 1
            param_dict['predict_attr'] = 'NoDefaultNextMonth'
            param_dict['remove_cols'] = ['Single']
    elif args.dataset == 'german':
            param_dict['n_nodes'] = 1000
            param_dict['n_features'] = 27
            param_dict['n_classes'] = 2
            param_dict['emb_features'] = 27
            param_dict['sens_attr'] = "Gender"  
            param_dict['sens_attr_idx'] = 0
            param_dict['sens_idx'] = 0
            param_dict['predict_attr'] = "GoodCustomer" 
            param_dict['remove_cols'] = ['OtherLoansAtStore', 'PurposeOfLoan']
    elif args.dataset == 'bail':
            param_dict['n_nodes'] = 18876
            param_dict['n_features'] = 18
            param_dict['n_classes'] = 2
            param_dict['emb_features'] = 18
            param_dict['sens_attr'] = "WHITE" 
            param_dict['sens_attr_idx'] = 0
            param_dict['sens_idx'] = 0
            param_dict['predict_attr'] = "RECID"
            param_dict['remove_cols'] = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    param_dict['device'] = device

    return(param_dict)

# retrieve best parameters for dataset
def get_params(PF, dataset_name, model_name, root, data_folder, seed=13):
    dataset_params_fname = f"{root}params/params.csv"
    params_df = pd.read_csv(dataset_params_fname)
    params_df = params_df[params_df['dataset']==dataset_name]
    params_df = params_df[params_df['model']==model_name]
    params_df = params_df[['algo', 'loss', 'nodes', 'features', 'classes', 'sens_attr', 'sens_attr_idx', 
                           'sens_idx', 'predict_attr', 'remove_cols', 'max_nodes', 
                           'lr_ce', 'gamma_ce', 'weight_decay_ce', 'hidden', 'dropout', 
                           'K', 'alpha', 'tau', 'lambda_fair', 
                           'rewire_ratio', 'rewire_warmup', 'epochs', 'n2p', 'runs']]
    algo, loss, n_nodes, n_features, n_classes, sens_attr, sens_attr_idx, sens_idx, predict_attr, \
        remove_cols, max_nodes, lr_ce, gamma_ce, weight_decay_ce, \
        hidden, dropout, K, alpha, tau, lambda_fair, \
        rewire_ratio, rewire_warmup, epochs, n2p, runs\
            = params_df.iloc[0].values
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    param_dict = {
        'PF': PF,
        'root': root,
        'data_folder': data_folder,
        'seed': seed,
        'dataset_name': dataset_name,
        'model_name': model_name,
        'algo': algo,
        'loss': loss,
        'n_nodes': int(n_nodes),
        'n_features': int(n_features),
        'n_classes': int(n_classes),
        'sens_attr': sens_attr,
        'sens_attr_idx': sens_attr_idx,
        'sens_idx': sens_idx,
        'predict_attr': predict_attr,
        'remove_cols': ast.literal_eval(remove_cols),
        'max_nodes': int(max_nodes), 
        'lr_ce': lr_ce, 
        'gamma_ce': gamma_ce, 
        'weight_decay_ce': weight_decay_ce, 
        'hidden': int(hidden),  # no of hidden states
        'dropout': dropout,
        'K': K, 
        'alpha': alpha, 
        'tau': tau, 
        'lambda_fair': lambda_fair,
        'rewire_ratio': rewire_ratio,
        'rewire_warmup': rewire_warmup,
        'epochs': int(epochs),
        'n2p': n2p, 
        'runs': runs, 
        'device': device
        }
    return(param_dict)


