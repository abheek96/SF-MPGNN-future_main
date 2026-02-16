# SF-GNN: Structurally Fair Message Passing Graph Neural Network with Dynamic Rewiring


## Environment setup with conda
Configured for MacOS and Linux.

### Recommended: Create python 3.11 environment 

Note that pytorch 2.6.0 is designed for cuda 12.4. 
As of running, it is executed on a machine with cuda 12.4 installed. 
The non-GPU related important packages can be installed with the requirements txt file. 


```bash
conda create -n drew python=3.11
conda activate drew
# Untested: conda install pytorch-cuda=12.4 (the version tobi built the env with on his VM) #TODO: Test that this works on e.g. server
pip install -r requirements.txt
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install torch_geometric[graphgym]==2.6.1
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
conda install openbabel fsspec rdkit -c conda-forge
```

### Hack Graphgym
With the install as above, it is necessary to hack the create_scheduler function pass (cfg instead of cfg=cfg in line 73 of graphgym/optim.py)


### Manual setup (alternative)
```bash
conda create -n drew python=3.9
conda activate drew
conda install pytorch=1.9.1 torchvision torchaudio -c pytorch -c nvidia   
conda install pyg=2.0.2 -c pyg -c conda-forge
pip install ogb
pip install performer-pytorch
pip install torchmetrics==0.7.2
conda install pandas scikit-learn
conda install openbabel fsspec rdkit -c conda-forge
pip install tensorboard
pip install tensorboardX
# Check https://www.dgl.ai/pages/start.html to install DGL based on your CUDA requirements
conda install -c dglteam dgl
conda install setuptools==58.0.4
pip install numba
pip install tabulate
```

## Example: Running GCN on Cora
```
python lrgb/main.py --cfg lrgb/base_configs/GCN/cora.yaml --repeat 1
```

## Reproducing LRGB experiments

From inside `/lrgb`, use:
```
python main.py --cfg {path_to_yaml_file}
```
All config files for LRGB experiments used in the paper are in `lrgb/configs/paper_configs`

Use custom arguments by appending the above with `{arg_name} {arg_val}`. See config files for arg options. 
E.g. to change the number of epochs append "`optim.max_epoch 100`"
