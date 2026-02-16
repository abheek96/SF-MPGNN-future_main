import torch
import torch_geometric.graphgym.models.head  # noqa, register module
import torch.nn.functional as F
import torch_geometric.graphgym.register as register
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.models.gnn import FeatureEncoder, GNNPreMP
from torch_geometric.graphgym.register import register_network

from graphgps.layer.gcn_conv_layer import GCNLayer
from graphgps.layer.gatedgcn_layer import GatedGCNLayer
from graphgps.layer.gine_conv_layer import GINEConvLayer
from graphgps.layer.gcnii_conv_layer import GCN2ConvLayer
from graphgps.layer.mlp_layer import MLPLayer

class CustomGNN(torch.nn.Module):
    """
    GNN model that customizes the torch_geometric.graphgym.models.gnn.GNN
    to support specific handling of new conv layers.
    """

    def __init__(self, dim_in, dim_out, dim_feat=None):
        super().__init__()
        if cfg.dataset.node_encoder:
            self.encoder = FeatureEncoder(dim_in)
            dim_in = self.encoder.dim_in
            
        if cfg.gnn.layers_pre_mp > 0:
            self.pre_mp = GNNPreMP(
                dim_in, cfg.gnn.dim_inner, cfg.gnn.layers_pre_mp)
            dim_in = cfg.gnn.dim_inner

        if not cfg.gnn.override_dim_feat:
            assert cfg.gnn.dim_inner == dim_in, \
                "The inner and hidden dims must match."

        conv_model = self.build_conv_model(cfg.gnn.layer_type)
        self.model_type = cfg.gnn.layer_type

        layers = []
        if not cfg.dataset.node_encoder:
            self.num_layers = cfg.gnn.layers_mp - 1
            if cfg.gnn.override_dim_feat: 
                layers.append(conv_model(dim_in,
                                        cfg.gnn.new_dim_feat,
                                        dropout=cfg.gnn.dropout,
                                        residual=cfg.gnn.residual))
            else: 
                layers.append(conv_model(dim_feat,
                                        dim_in,
                                        dropout=cfg.gnn.dropout,
                                        residual=cfg.gnn.residual))
        else:
            self.num_layers = cfg.gnn.layers_mp
        for _ in range(self.num_layers):
            if cfg.gnn.override_dim_feat:
                layers.append(conv_model(cfg.gnn.new_dim_feat,
                                        cfg.gnn.new_dim_feat,
                                        dropout=cfg.gnn.dropout,
                                        residual=cfg.gnn.residual))
            else:
                layers.append(conv_model(dim_in,
                                        dim_in,
                                        dropout=cfg.gnn.dropout,
                                        residual=cfg.gnn.residual))
        self.gnn_layers = torch.nn.Sequential(*layers)

        GNNHead = register.head_dict[cfg.gnn.head]
        self.post_mp = GNNHead(dim_in=cfg.gnn.dim_inner, dim_out=dim_out)

    def build_conv_model(self, model_type):
        if model_type == 'gatedgcnconv':
            return GatedGCNLayer
        elif model_type == 'gineconv':
            return GINEConvLayer
        elif model_type == 'gcniiconv':
            return GCN2ConvLayer
        elif model_type == 'mlp':
            return MLPLayer
        elif model_type == 'gcn_conv':
            return GCNLayer
        else:
            raise ValueError("Model {} unavailable".format(model_type))

    def forward(self, batch):
        if self.model_type == 'gcniiconv':
            batch.x = F.dropout(batch.x, cfg.gnn.dropout, training=self.training)
            batch.x = F.relu(self.encoder(batch).x)
            batch.x0 = batch.x

        for i in range(self.num_layers):
            batch = self.gnn_layers[i](batch)
        batch = self.post_mp(batch)
        # for module in self.children():
        #     if self.model_type == 'gcniiconv':
        #         batch.x0 = batch.x # gcniiconv needs x0 for each layer
        #         breakpoint()
        #         batch = module(batch)
        #     else:
        #         batch = module(batch)
        return batch


register_network('custom_gnn', CustomGNN)
