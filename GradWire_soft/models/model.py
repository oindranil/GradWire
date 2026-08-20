from models.gcn import GCN
from models.sage import SAGE
from models.appnp import APPNP
import torch
import torch.nn.functional as F
from fairness.metrics import compute_metrics
from fairness.fairness import compute_fairness_loss
from utils.analysis import (get_weighted_s_homophily, get_edge_stats, 
                            get_summary_metrics, log_epoch_stats)

# Define a model that uses the custom layers
class GradWire(torch.nn.Module):
    def __init__(self, param_dict):
        super(GradWire, self).__init__()
        self.dataset_name = param_dict['dataset_name']
        self.model_name = param_dict['model_name']
        self.algo = param_dict['algo']
        self.loss = param_dict['loss']
        self.n_nodes = param_dict['n_nodes']
        self.n_features = param_dict['n_features']
        self.sens_attr_idx = param_dict['sens_attr_idx']
        self.epochs = param_dict['epochs']
        self.device = param_dict['device']
        self.lr_ce = param_dict['lr_ce']
        self.lr_fair = param_dict['lr_fair']
        self.lambda_fair = param_dict['lambda_fair']
        self.gamma_ce = param_dict['gamma_ce']
        self.gamma_fair = param_dict['gamma_fair']
        self.edge_weight = None

        # based on model choice in args, set up model - gcn / sage / appnp
        if param_dict['model_name'] == 'gcn':
            self.submodel = GCN(param_dict)
        elif param_dict['model_name'] == 'sage':
            self.submodel = SAGE(param_dict)
        elif param_dict['model_name'] == 'appnp':
            self.submodel = APPNP(param_dict)

        self.optim_CE = torch.optim.Adam(self.submodel.parameters(), lr=self.lr_ce)
        self.scheduler_CE = torch.optim.lr_scheduler.ExponentialLR(self.optim_CE, gamma=self.gamma_ce)       
   
    def _collect_analysis_stats(self, epoch, data, output, history):
    
        with torch.no_grad():
    
            acc, f1, sp, eo = compute_metrics(data.y, output, data.sens, data.idx_val)

            utility, fairness = get_summary_metrics(acc, f1, sp, eo)

            s_homophily = get_weighted_s_homophily(data.edge_index, 
                               self.edge_weight.detach(), data.sens)

            pos_mask = (data.edge_type == 1)
            neg_mask = (data.edge_type == 0)
            
            pos_w = self.edge_weight.detach()[pos_mask]
            neg_w = self.edge_weight.detach()[neg_mask]
            
            # positive-edge statistics
            pos_l2 = torch.norm(pos_w, p=2).item()
            pos_mean = pos_w.mean().item()
            pos_std = pos_w.std().item()
            
            # negative-edge statistics
            neg_l2 = torch.norm(neg_w, p=2).item()
            neg_mean = neg_w.mean().item()
            neg_std = neg_w.std().item()

            log_epoch_stats(history, epoch,
                utility, fairness, s_homophily,
                pos_l2, pos_mean, pos_std,
                neg_l2, neg_mean, neg_std,)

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
            
            self.optim_fair = torch.optim.Adam([self.edge_weight], lr=self.lr_fair)
            self.scheduler_fair = torch.optim.lr_scheduler.ExponentialLR(self.optim_fair, gamma=self.gamma_fair)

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
            edge_index, edge_weight = data.edge_index, self.edge_weight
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

            self.optim_CE.zero_grad()
            self.optim_fair.zero_grad()
            
            loss_total.backward()
            
            self.optim_CE.step()
            self.optim_fair.step()

            with torch.no_grad():            
                self.edge_weight.clamp_(1e-6, 1.0)
    
            self.scheduler_CE.step()
            self.scheduler_fair.step()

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
    
        edge_index, edge_weight = data.edge_index, self.edge_weight
        edge_weight = edge_weight.detach()
        
        with torch.no_grad():
            output = self.submodel(data.x, edge_index, edge_weight)
        
        acc_val, f1_val, parity, equality = compute_metrics(
            data.y, output, data.sens, data.idx_val
        )
    
        return (acc_val, f1_val, parity, equality)       

