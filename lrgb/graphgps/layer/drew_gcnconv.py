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


class DRewGCNAll(nn.Module):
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
        self.filedir = join(cfg.dataset.dir, "k_hop_indices")
        # self.gnn_layer = pyg.nn.GCNConv(in_dim, out_dim, bias=True)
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
        
        # TODO: ADD Jumping Knowledge here
        if self.residual:
            x_in = xs[0]

        A = lambda k: batch.edge_index[:, batch.edge_attr == k]  # k-hop adj matrix

        k_nhbs = get_k_neighbourhoods(t)
        alpha = torch.ones(len(k_nhbs))
        alpha = F.softmax(alpha, dim=0)
        if not cfg.agg_weights.convex_combo:
            alpha = alpha * alpha.shape[0]

        for i, k in enumerate(k_nhbs):
            # breakpoint()
            delay = lambda k: max(0, k - self.nu)
            x = x + alpha[i] * self.gnn_layer_khop(xs[t - delay(k)], A(k))

        x = xs[t] + F.relu(x)
        batch.x = F.dropout(x, p=self.dropout, training=self.training)
        
        if cfg.gnn.l2norm:
            batch.x = F.normalize(batch.x, p=2, dim=-1)

        if t > 0:
            if self.residual:
                batch.x = x_in + batch.x

        return batch


register_layer("drew_gcnall", DRewGCNAll)
