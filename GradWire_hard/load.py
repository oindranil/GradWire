"""
program: load script for fairness
author: indranil ojha

"""
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

def generate_pos_edge_index(edges, num_nodes):

    # --- Step 1: keep only canonical direction (u < v) 
    # IMPORTANT: This also gets self-loops removed
    row, col = edges[:, 0], edges[:, 1]
    mask = row < col
    edges = edges[mask]

    # --- Step 3: remove duplicates (only in canonical space)
    edges = torch.unique(edges, dim=0)

    # --- Step 4: build symmetric pairs explicitly
    rev_edges = edges[:, [1, 0]]

    # --- Step 5: concatenate (IMPORTANT: no sorting)
    all_edges = torch.cat([edges, rev_edges], dim=0)

    # --- Step 6: convert to edge_index
    pos_edge_index = all_edges.t()

    # --- Step 7: create edge_type (all 1s initially)
    K = edges.shape[0]
    edge_type = torch.ones(2 * K, dtype=torch.long)

    # --- Step 8: create rev_edge_idx for paired edges
    rev_edge_idx = torch.empty(2 * K, dtype=torch.long)
    rev_edge_idx[:K] = torch.arange(K, 2 * K)
    rev_edge_idx[K:] = torch.arange(0, K)

    return pos_edge_index, edge_type, rev_edge_idx

def generate_neg_edge_index(pos_edge_index, num_nodes, num_neg_edges, idx_nodes):

    idx_nodes = idx_nodes.cpu().numpy()

    # --- build positive edge set (for exclusion)
    pos_edge_set = set(map(tuple, pos_edge_index.t().cpu().numpy()))

    neg_edges = set()

    # --- Step 1: sample until enough neg edges
    while len(neg_edges) < num_neg_edges:

        # oversample to reduce iterations
        sample_size = int(num_neg_edges * 1.5)

        candidates = np.random.randint(0, len(idx_nodes), size=(2, sample_size))

        row = idx_nodes[candidates[0]]
        col = idx_nodes[candidates[1]]

        # enforce canonical form (u < v)
        mask = row < col
        row, col = row[mask], col[mask]

        # build candidate set
        candidate_set = set(zip(row.tolist(), col.tolist()))

        # remove overlaps with pos edges
        candidate_set = candidate_set - pos_edge_set

        # accumulate
        neg_edges.update(candidate_set)

    # --- trim to required size
    neg_edges = list(neg_edges)[:num_neg_edges]
    neg_edges = torch.tensor(neg_edges, dtype=torch.long)

    # --- Step 2: build symmetric pairs
    rev_edges = neg_edges[:, [1, 0]]
    all_edges = torch.cat([neg_edges, rev_edges], dim=0)

    neg_edge_index = all_edges.t()

    # --- Step 3: edge_type (all zeros)
    K = neg_edges.shape[0]
    edge_type = torch.zeros(2 * K, dtype=torch.long)

    # --- Step 4: rev_edge_idx (paired structure)
    rev_edge_idx = torch.empty(2 * K, dtype=torch.long)
    rev_edge_idx[:K] = torch.arange(K, 2 * K)
    rev_edge_idx[K:] = torch.arange(0, K)

    return neg_edge_index, edge_type, rev_edge_idx

def load_dataset(param_dict):
    dataset_name = param_dict['dataset_name']
    data_folder = param_dict['data_folder']

    # set dataset specific values e.g. gender
    sens_attr = param_dict['sens_attr']
    sens_idx = param_dict['sens_idx']
    predict_attr = param_dict['predict_attr']
    remove_cols = param_dict['remove_cols']
    
    # load features
    df = pd.read_csv(f"{data_folder}fairness/{dataset_name}/{dataset_name}.csv")
    header = list(df.columns)
    header.remove(predict_attr)
    header = [item for item in header if item not in remove_cols]

    # Sensitive Attribute
    if dataset_name=='german':
        df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

    features = torch.tensor(df[header].values, dtype=torch.float32)
    labels = df[predict_attr].to_numpy(copy=True)
    if dataset_name=='german':
        labels[labels == -1] = 0
    labels = torch.LongTensor(labels)

    # load edges
    edges = np.loadtxt(f'{data_folder}fairness/{dataset_name}/{dataset_name}_edges.txt').astype('int')
    edges = edges[np.lexsort(edges.T)]
    edges = torch.from_numpy(edges).long()
    
    label_idx_0 = np.where(labels==0)[0]
    label_idx_1 = np.where(labels==1)[0]
    np.random.shuffle(label_idx_0)
    np.random.shuffle(label_idx_1)
    n0, n1 = len(label_idx_0), len(label_idx_1)

    idx_train = np.append(label_idx_0[:int(n0*0.8)], label_idx_1[:int(n1*0.8)])
    idx_val = np.append(label_idx_0[int(n0*0.8):int(n0*0.9)], label_idx_1[int(n1*0.8):int(n1*0.9)])
    idx_test = np.append(label_idx_0[int(n0*0.9):], label_idx_1[int(n1*0.9):])

    sens = df[sens_attr].values.astype(int)
    sens = torch.FloatTensor(sens)
    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)
   
    # randomlyh shuffle indices
    idx_train = idx_train[torch.randperm(idx_train.shape[0])]
    idx_val = idx_val[torch.randperm(idx_val.shape[0])]
    idx_test = idx_test[torch.randperm(idx_test.shape[0])]

    min_values = features.min(axis=0)[0]
    max_values = features.max(axis=0)[0]
    norm_features = 2*(features - min_values).div(max_values-min_values) - 1
    norm_features[:, sens_idx] = features[:, sens_idx]
    features = norm_features

    # create edge_index
    num_nodes = param_dict['n_nodes']
    pos_edge_index, pos_type, pos_rev = generate_pos_edge_index(edges, num_nodes)
    num_pos_edges = pos_edge_index.shape[1]
    num_neg_edges = int(num_pos_edges * param_dict['n2p'])
    neg_edge_index, neg_type, neg_rev = generate_neg_edge_index(
                pos_edge_index, num_nodes, num_neg_edges, idx_train)
    num_neg_edges = neg_edge_index.shape[1]

    edge_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
    edge_type  = torch.cat([pos_type, neg_type]) 
    # set edge_weight
    if param_dict['algo'] == "hard":
        edge_weight = edge_type.float()
    
    elif param_dict['algo'] == "soft":
        edge_weight = torch.where(
            edge_type == 1,
            torch.tensor(1.0),
            torch.tensor(1e-6)
        )
    
    neg_rev = neg_rev + num_pos_edges # shift neg rev indices
    rev_edge = torch.cat([pos_rev, neg_rev])

    graph_data = Data(x=features, y=labels, num_nodes=num_nodes,
        edge_index=edge_index, edge_weight=edge_weight, 
        edge_type=edge_type, rev_edge=rev_edge, 
        idx_train=idx_train, idx_val=idx_val, idx_test=idx_test, sens=sens
    )

    return graph_data

def create_subgraph(data, keep_ratio=0.8):
    device = data.edge_index.device
    num_nodes = data.num_nodes

    # -----------------------------
    # 1. Sample nodes
    # -----------------------------
    num_keep = int(num_nodes * keep_ratio)
    node_idx = torch.randperm(num_nodes, device=device)[:num_keep]

    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[node_idx] = True

    # -----------------------------
    # 2. Build old -> new node mapping
    # -----------------------------
    new_node_idx = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
    new_node_idx[node_idx] = torch.arange(num_keep, device=device)

    # -----------------------------
    # 3. Filter edges (ONLY valid edges)
    # -----------------------------
    row, col = data.edge_index
    edge_mask = node_mask[row] & node_mask[col]

    edge_index_old = data.edge_index[:, edge_mask]

    # -----------------------------
    # 4. Reindex edges CORRECTLY
    # -----------------------------
    edge_index = torch.stack([
        new_node_idx[edge_index_old[0]],
        new_node_idx[edge_index_old[1]]
    ], dim=0)

    # -----------------------------
    # 5. Edge attributes
    # -----------------------------
    edge_weight = data.edge_weight[edge_mask]
    edge_type   = data.edge_type[edge_mask]

    # -----------------------------
    # 6. rev_edge remap (vectorized)
    # -----------------------------
    num_edges = data.edge_index.size(1)

    edge_id_map = torch.full((num_edges,), -1, dtype=torch.long, device=device)
    edge_id_map[edge_mask] = torch.arange(edge_mask.sum(), device=device)

    rev_edge = edge_id_map[data.rev_edge[edge_mask]]

    # -----------------------------
    # 7. Node features (IMPORTANT FIX)
    # -----------------------------
    x = data.x[node_idx]
    y = data.y[node_idx]
    sens = data.sens[node_idx]

    # -----------------------------
    # 8. Remap idx_train / val / test
    # -----------------------------
    def remap_idx(idx):
        keep = node_mask[idx]
        return new_node_idx[idx[keep]]

    idx_train = remap_idx(data.idx_train)
    idx_val   = remap_idx(data.idx_val)
    idx_test  = remap_idx(data.idx_test)

    # -----------------------------
    # 9. Build new Data
    # -----------------------------
    new_data = Data(
        x=x,
        y=y,
        sens=sens,
        edge_index=edge_index,
        edge_weight=edge_weight,
        edge_type=edge_type,
        rev_edge=rev_edge,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        num_nodes=num_keep
    )

    return new_data

