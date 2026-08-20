from models.gcn import GCN
from models.sage import SAGE
from models.appnp import APPNP
import torch
import torch.nn.functional as F
from fairness.metrics import compute_metrics
from fairness.fairness import compute_fairness_loss
from torch_geometric.utils import add_self_loops
from utils.analysis import (get_weighted_s_homophily, get_edge_stats, 
                            get_summary_metrics, log_epoch_stats)

# Define a model that uses the custom layers
class GradWire(torch.nn.Module):
    def __init__(self, param_dict):
        super(GradWire, self).__init__()
        self.dataset_name = param_dict['dataset_name']
        self.model_name = param_dict['model_name']
        self.n_nodes = param_dict['n_nodes']
        self.n_features = param_dict['n_features']
        self.sens_attr_idx = param_dict['sens_attr_idx']
        self.epochs = param_dict['epochs']
        self.device = param_dict['device']
        self.lr_ce=param_dict['lr_ce']
        self.weight_decay_ce=param_dict['weight_decay_ce']
        self.gamma_ce = param_dict['gamma_ce']
        self.edge_wt_lr=param_dict['edge_wt_lr']
        self.rewire_ratio = param_dict['rewire_ratio']
        self.rewire_warmup = param_dict['rewire_warmup']
        self.algo = param_dict['algo']
        self.loss = param_dict['loss']
        self.tau=param_dict['tau']
        self.lambda_fair = param_dict['lambda_fair']
        self.edge_weight = None
        self.fair_grad_accum = None
        # analysis purpose
        self.cum_added = 0
        self.cum_deleted = 0        
        self.last_added = 0
        self.last_deleted = 0        

        # based on model choice in args, set up model - gcn / sage / appnp
        if param_dict['model_name'] == 'gcn':
            self.submodel = GCN(param_dict)
        elif param_dict['model_name'] == 'sage':
            self.submodel = SAGE(param_dict)
        elif param_dict['model_name'] == 'appnp':
            self.submodel = APPNP(param_dict)

        self.optim_ce = torch.optim.Adam(self.submodel.parameters(), 
                     lr=self.lr_ce, weight_decay=self.weight_decay_ce)
        self.scheduler_ce = torch.optim.lr_scheduler.ExponentialLR(self.optim_ce, gamma=self.gamma_ce)       

    def _collect_analysis_stats(
            self,
            epoch,
            data,
            output,
            history):
    
        with torch.no_grad():
    
            acc, f1, sp, eo = compute_metrics(
                data.y,
                output,
                data.sens,
                data.idx_val
            )
    
            utility, fairness = get_summary_metrics(
                acc,
                f1,
                sp,
                eo
            )
    
            s_homophily = get_weighted_s_homophily(
                data.edge_index,
                self.edge_weight.detach(),
                data.sens
            )
    
            n_added = self.last_added
            n_deleted = self.last_deleted
            cum_added = self.cum_added
            cum_deleted = self.cum_deleted

            log_epoch_stats(
                history,
                epoch,
                utility,
                fairness,
                s_homophily,
                n_added,
                n_deleted,
                cum_added,
                cum_deleted
            )


    def rewire(self, data):
        
        grads = self.fair_grad_accum
        if grads is None:
            return
  
        edge_type = data.edge_type
        rev_edge = data.rev_edge
    
        # --- Step 1: pairwise averaged gradients (vectorized)
        avg_grad = (grads + grads[rev_edge]) / 2
        avg_grad = avg_grad / (avg_grad.abs().max() + 1e-8)    

        # --- Step 2: separate masks
        pos_mask = edge_type == 1
        neg_mask = edge_type == 0
    
        # --- Step 3: detect outliers (same logic as before)
        del_mask = torch.zeros_like(edge_type, dtype=torch.bool)
        add_mask = torch.zeros_like(edge_type, dtype=torch.bool)
        
        # -------------------------
        # positive edges → delete
        # -------------------------
        pos_idx = torch.where(pos_mask)[0]
        
        if len(pos_idx) > 0:
        
            pos_grads = avg_grad[pos_idx]
        
            pos_candidates = pos_idx[pos_grads > 0]
        
            if len(pos_candidates) > 0:
        
                k = max(1, int(len(pos_candidates) * self.rewire_ratio))
        
                vals = avg_grad[pos_candidates]
        
                topk_idx = torch.topk(vals, k=k).indices
        
                del_edges = pos_candidates[topk_idx]
        
                del_mask[del_edges] = True
        
        # -------------------------
        # negative edges → add
        # -------------------------
        neg_idx = torch.where(neg_mask)[0]
        
        if len(neg_idx) > 0:
        
            neg_grads = avg_grad[neg_idx]
        
            neg_candidates = neg_idx[neg_grads < 0]
        
            if len(neg_candidates) > 0:
        
                k = max(1, int(len(neg_candidates) * self.rewire_ratio))
        
                vals = avg_grad[neg_candidates]
        
                topk_idx = torch.topk(-vals, k=k).indices
        
                add_edges = neg_candidates[topk_idx]
        
                add_mask[add_edges] = True
        
        # --- Step 4: combine decisions
        new_edge_type = edge_type.clone()
    
        # delete → set to 0
        new_edge_type[del_mask] = 0
    
        # add → set to 1
        new_edge_type[add_mask] = 1
    
        # --- Step 5: enforce symmetry automatically
        new_edge_type = torch.maximum(
            new_edge_type,
            new_edge_type[rev_edge]
        )
        
        # edge statistics
        n_deleted = int(del_mask.sum().item())
        n_added = int(add_mask.sum().item())
        
        self.last_deleted = n_deleted
        self.last_added = n_added
        
        self.cum_deleted += n_deleted
        self.cum_added += n_added
        
        # --- Step 6: update both edge_type and edge_weight
        with torch.no_grad():
            data.edge_type.copy_(new_edge_type)
            self.edge_weight.copy_(
                new_edge_type.float().to(self.device)
            )

    def get_effective_graph(self, data):
    
        effective_weight = self.edge_weight
       
        if self.model_name in ["gcn", "appnp"]:
    
            return add_self_loops(
                data.edge_index,
                effective_weight,
                fill_value=1.0
            )
    
        return data.edge_index, effective_weight
    
    def run_training(self, data, track_analysis=False):    
        self.train()
        print("...training ...  0%", end="", flush=True)
    
        data = data.to(self.device)
        
        if self.edge_weight is None:
            
            init_weights = torch.where(
                data.edge_type == 1,
                torch.tensor(1.0, device=self.device),
                torch.tensor(1e-6, device=self.device)
            )
        
            self.edge_weight = torch.nn.Parameter(init_weights)
            
        if self.fair_grad_accum is None:
            self.fair_grad_accum = torch.zeros_like(self.edge_weight)
    
        if track_analysis:
            ANALYSIS_hist = []
        else:
            ANALYSIS_hist = None
    
        # counterfactual input
        counter_x = data.x.clone()
        counter_x[:, self.sens_attr_idx] = 1 - counter_x[:, self.sens_attr_idx]
    
        for epoch in range(self.epochs):
    
            if epoch % 100 == 0:
                perc_completion = int(100 * epoch / self.epochs)
                print(f"\b\b\b\b{perc_completion:>3}%", end="", flush=True)
       
            # -----------------------
            # 1. CE LOSS
            # -----------------------
            edge_index, edge_weight = self.get_effective_graph(data)
            output = self.submodel(data.x, edge_index, edge_weight)
            loss_ce = F.cross_entropy(output[data.idx_train], data.y[data.idx_train].to(self.device))
    
            # -----------------------
            # 2. FAIRNESS LOSS
            # -----------------------
            original_logits = output
            loss_type = self.loss   
            if loss_type == "CF":
                counterfactual_logits = self.submodel(counter_x, edge_index, edge_weight)
                loss_fair = compute_fairness_loss(
                    loss_type, original_logits, data, self.sens_attr_idx, counter_output=counterfactual_logits
                )
            elif loss_type == "DFL":
                loss_fair = compute_fairness_loss(
                    loss_type, original_logits, data, self.sens_attr_idx
                )

            # -----------------------
            # 3. TOTAL LOSS & BACKPROP
            # -----------------------       
            loss_total = (loss_ce + self.lambda_fair * loss_fair)

            self.optim_ce.zero_grad()
            
            loss_total.backward()
            
            self.fair_grad_accum += (
                self.edge_weight.grad.detach().clone()
            )
            
            self.optim_ce.step()
            self.scheduler_ce.step()
    
            # -----------------------
            # 4. Rewire after every tau epochs
            # -----------------------       
            if (
                epoch + 1 >= self.rewire_warmup
                and
                (epoch + 1) % self.tau == 0
            ):
        
                self.rewire(data)
                
                self.fair_grad_accum.zero_()
    
                if track_analysis:
                    self._collect_analysis_stats(
                        epoch,
                        data,
                        output,
                        ANALYSIS_hist
                    )
        print("\b\b\b\b100%")
    
        return ANALYSIS_hist

    def evaluate(self, data):
    
        self.eval()
    
        edge_index, edge_weight = self.get_effective_graph(data)
        
        with torch.no_grad():
            output = self.submodel(data.x, edge_index, edge_weight)
        
        acc_val, f1_val, parity, equality = compute_metrics(
            data.y, output, data.sens, data.idx_val
        )
    
        return (acc_val, f1_val, parity, equality)       

