from os.path import join
import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
from torch_geometric.utils import degree
from torch_geometric.nn.conv import MessagePassing

import torch_geometric as pyg
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym import register
import torch.nn.functional as F
from torch_geometric.graphgym.register import register_layer
from torch_geometric.graphgym.models.layer import LayerConfig, new_layer_config
from param_calcs import get_k_neighbourhoods
from .custom_gcn_conv import CustomGCNConv
from torch_geometric.nn.conv.gcn_conv import GCNConv

class DRewGCNconv(nn.Module):
    """
    Graph Convolutional Network (GCN) layer

    This one allows a custom edge_index to be passed in
    """

    def __init__(self, t, in_dim, out_dim, dropout, residual, bias=False, **kwargs):
        super().__init__()
        self.nu = cfg.nu if cfg.nu != -1 else float("inf")
        self.dropout = dropout
        self.residual = residual
        self.x_low_deg = []
        self.name = cfg.dataset.name
        self.filedir = join(cfg.dataset.dir, 
                            f"{cfg.dataset.threshold}_deg_rewired_indices")
        self.gnn_layer = GCNConv(in_dim, out_dim, bias=True)
        self.gnn_layer_khop = CustomGCNConv(in_dim, out_dim, bias=True)

    def get_dim_size(self, xs):
        try:
            return xs[0].shape[0]
        except:  # when doing alpha
            for x_t in xs:
                if x_t is not None:
                    return x_t.shape[0]

    def forward(self, t, xs, batch):
        # x, edge_index = batch.x, batch.edge_index
        x = torch.zeros_like(batch.x)

        if self.residual:
            x_in = xs[0]

        A = lambda k: batch.edge_index[:, batch.edge_attr == k]  # k-hop adj matrix
        idx_rewire = torch.where(batch.rewire_mask)[0]
        k_nhbs = get_k_neighbourhoods(t)

        alpha = torch.ones(len(k_nhbs)) #TODO: is alpha needed?
        alpha = F.softmax(alpha, dim=0)
        if not cfg.agg_weights.convex_combo:
            alpha = alpha * alpha.shape[0]

        for i, k in enumerate(k_nhbs):
            delay = lambda k: max(0, k - self.nu)
            # breakpoint()
            if t > 0:
                if k > 1:
                    filepath = join(self.filedir, f"{self.name}_k={k}.pt")
                    ei_khop = torch.load(filepath, map_location=cfg.device)
                    # breakpoint()
                    
                    # self.x_low_deg.append(
                    #     alpha[i] * self.gnn_layer_khop(x=xs[t - delay(k)], edge_index=ei_khop, rewire=True)[
                    #         idx_rewire
                    #     ].detach()
                    # )  # this is the UPD() -- explore other funcs?
            
                    x[idx_rewire] = x[idx_rewire] + self.gnn_layer_khop(
                        x=xs[t - delay(k)], edge_index=ei_khop, idx_rewire=idx_rewire)[idx_rewire]

                else:
                    x = x + self.gnn_layer(xs[t - delay(k)], A(1))
                    
                    # tmp = self.gnn_layer_khop(xs[t - delay(k)], A(1)).detach()
                    # x[~idx_rewire] = x[~idx_rewire] + tmp[~idx_rewire] # unwired ndoes updated here
                    # self.x_low_deg.append(tmp[idx_rewire])  # AGG(1){LDN}
                    
                    # self.x_low_deg.append(x[idx_rewire].detach())  # AGG(1){LDN}
                    # x = x + self.gnn_layer_khop(xs[t - delay(k)], A(1))    
            else:
                x = x + self.gnn_layer(xs[t - delay(k)], A(1))

        if t > 0:
            x[~idx_rewire] = xs[t][~idx_rewire] + F.relu(x[~idx_rewire]) # when to update
            x[idx_rewire] = xs[t][idx_rewire] + F.relu(x[idx_rewire])
        else:
            x = xs[t] + F.relu(x)

        # if t == 1:
        #     breakpoint()
        #     x_low_deg_sum = self.x_low_deg[0] + self.x_low_deg[1]
        #     x[idx_rewire] = x[idx_rewire] + x_low_deg_sum
            
            # breakpoint()
            # x[idx_rewire] = xs[t][idx_rewire] + self.x_low_deg[0] #TODO: JUST REMOVE THE XS!!!!

        # if t == 2:
        #     x_low_deg_sum = self.x_low_deg[0] + self.x_low_deg[1]
        #     x[idx_rewire] = xs[t][idx_rewire] + x[idx_rewire] + x_low_deg_sum
            
        # if t > 1:
        #     xs[t-2] = xs[t-2].detach()

        batch.x = F.dropout(x, p=self.dropout, training=self.training)
        if cfg.gnn.l2norm:
            batch.x = F.normalize(batch.x, p=2, dim=-1)

        if self.residual:
            batch.x = x_in + batch.x

        return batch


register_layer("drew_gcnconv", DRewGCNconv)