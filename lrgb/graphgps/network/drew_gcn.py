import torch
import torch.nn as nn
from torch.nn import Parameter
import torch.nn.functional as F

import torch_geometric as pyg
from torch_geometric.nn.conv import MessagePassing

from torch_geometric.graphgym.models.layer import LayerConfig, new_layer_config
import torch_geometric.graphgym.models.head  # noqa, register module
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import FeatureEncoder, GNNPreMP
from torch_geometric.graphgym.register import register_network

from graphgps.layer.gcn_conv_layer import GCNLayer
from graphgps.layer.drew_gcnconv import DRewGCNAll
from graphgps.layer.drew_gcnconv_rewire import DRewGCNconv
from graphgps.layer.gine_conv_layer import GINEConvLayer
from graphgps.layer.gcnii_conv_layer import GCN2ConvLayer
from graphgps.layer.mlp_layer import MLPLayer
from param_calcs import get_k_neighbourhoods


class DRewGCNNetwork(torch.nn.Module):
    """
    Custom GNN (whole network) function to repla\ce 'custom_gnn' specifically for DRew-GCN.
    Utilises the drew_gcnconv layer.
    """

    def __init__(self, dim_in, dim_out):
        super().__init__()
        if cfg.dataset.node_encoder:
            self.encoder = FeatureEncoder(dim_in)
            dim_in = self.encoder.dim_in
        
        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp)
            dim_in = cfg.gnn.dim_inner
            self.encoder = torch.nn.Sequential([self.encoder, self.pre_mp])

        if not cfg.gnn.override_dim_feat:
            assert cfg.gnn.dim_inner == dim_in, "The inner and hidden dims must match."

        # TODO: Add cfg for this (cfg.gnn.rewire_layer_type)
        conv_model = DRewGCNAll
        # conv_model = DRewGCNconv
        self.model_type = cfg.gnn.layer_type
        layers = []
        if not cfg.dataset.node_encoder:
            self.num_layers = cfg.gnn.layers_mp - 1
            if cfg.gnn.override_dim_feat: 
                layers.append(conv_model(dim_in, cfg.gnn.new_dim_feat,
                                         dropout=cfg.gnn.dropout,
                                         residual=cfg.gnn.residual))
            else: 
                layers.append(conv_model(dim_in, dim_in,
                                         dropout=cfg.gnn.dropout,
                                         residual=cfg.gnn.residual))
        else:
            self.num_layers = cfg.gnn.layers_mp
        for t in range(cfg.gnn.layers_mp):
            layers.append(conv_model(t, dim_in, dim_in,
                                     dropout=cfg.gnn.dropout,
                                     residual=cfg.gnn.residual))
        self.gnn_layers = torch.nn.ModuleList(layers)
        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=cfg.gnn.dim_inner, dim_out=dim_out)

    def forward(self, batch):
        batch = self.encoder(batch)  # Encoder (+ Pre-MP)    
        xs = []
        for t in range(self.num_layers):  # Message Passing
            xs.append(batch.x)
            batch = self.gnn_layers[t](t, xs, batch)
        batch = self.post_mp(batch)  # (Post-MP +) Head
        return batch


register_network("drew_gcn", DRewGCNNetwork)
