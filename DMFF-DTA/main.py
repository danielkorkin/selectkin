import numpy as np
import pandas as pd
import rdkit
import rdkit.Chem as Chem
import networkx as nx

import torch
import os
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from build_vocab import WordVocab
from utils import *

from dataset import DTADataset, DTAIndex
from features import GraphFeatureBuilder
from splits import make_split
from model import *
from torch import nn as nn


#############################################################################

CUDA = '0'
device = torch.device('cuda:'+CUDA if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
AMP = True               # bf16 autocast on CUDA (checked at startup; falls back to fp32)
LR = 1e-3
NUM_EPOCHS = 20         # upper bound; early stopping usually ends sooner
PATIENCE = 3            # stop after this many epochs without a better val MSE
seed = 0
batch_size = 128
dataset_name = 'davis'
SPLIT = 'target'         # random (upstream) | target (cold protein) | scaffold (cold drug scaffold)
NUM_WORKERS = 8          # DataLoader workers that build the graphs
FEATURE_MODE = 'auto'    # where the SMILES feature table lives: auto | gpu | cpu | recompute


#############################################################################

class DMFF(nn.Module):
    def __init__(self, embedding_dim, lstm_dim, hidden_dim, dropout_rate,
                 alpha, n_heads, bilstm_layers=2, protein_vocab=26,
                 smile_vocab=45, theta=0.5):
        super(DMFF, self).__init__()
        self.is_bidirectional = True
        # drugs
        self.theta = theta
        self.dropout = nn.Dropout(dropout_rate)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.relu = nn.ReLU()
        self.elu = nn.ELU()
        self.bilstm_layers = bilstm_layers
        self.n_heads = n_heads
        self.MGNN = GINConvNet(num_features_xd = lstm_dim * 2 + 1, n_output=hidden_dim * 2)
    
        # SMILES
        self.smiles_vocab = smile_vocab
        self.smiles_embed = nn.Embedding(smile_vocab + 1, 256, padding_idx=0)

        self.is_bidirectional = True
        self.smiles_input_fc = nn.Linear(256, lstm_dim)
        self.smiles_lstm = nn.LSTM(lstm_dim, lstm_dim, self.bilstm_layers, batch_first=True,
                                  bidirectional=self.is_bidirectional, dropout=dropout_rate)
        self.ln1 = torch.nn.LayerNorm(lstm_dim * 2)
        self.enhance1= SpatialGroupEnhance_for_1D(groups=20)
        self.out_attentions3 = LinkAttention(hidden_dim, n_heads)

        # protein
        self.protein_vocab = protein_vocab
        self.protein_embed = nn.Embedding(protein_vocab + 1, embedding_dim, padding_idx=0)
        self.is_bidirectional = True
        self.protein_input_fc = nn.Linear(embedding_dim, lstm_dim)
   
        self.protein_lstm = nn.LSTM(lstm_dim, lstm_dim, self.bilstm_layers, batch_first=True,
                                  bidirectional=self.is_bidirectional, dropout=dropout_rate)
        self.ln2 = torch.nn.LayerNorm(lstm_dim * 2)
        self.enhance2 = SpatialGroupEnhance_for_1D(groups=200)
        self.protein_head_fc = nn.Linear(lstm_dim * n_heads, lstm_dim)
        self.protein_out_fc = nn.Linear(2 * lstm_dim, hidden_dim)
        self.out_attentions2 = LinkAttention(hidden_dim, n_heads)

        # link
        self.out_attentions = LinkAttention(hidden_dim, n_heads)
        self.out_fc1 = nn.Linear(hidden_dim * 3, 256 * 8)
        self.out_fc2 = nn.Linear(256 * 8, hidden_dim * 2)

        self.fusion_graph_seq = nn.Linear(hidden_dim * 4, hidden_dim * 2)

        self.out_fc3 = nn.Linear(hidden_dim * 2, 1)
        self.layer_norm = nn.LayerNorm(lstm_dim * 2)

        # Point-wise Feed Forward Network
        self.pwff_1 = nn.Linear(hidden_dim * 3, hidden_dim * 4)
        self.pwff_2 = nn.Linear(hidden_dim * 4, hidden_dim * 3)
   
    # lengths: content tokens per row (smiles_lengths / protein_lengths); the LSTM
    # runs over <sos> + content + <eos> only, see utils.run_bilstm
    def encode_smiles(self, smiles, lengths):
        smiles = self.smiles_embed(smiles)  # B * seq len * emb_dim
        smiles = self.smiles_input_fc(smiles)  # B * seq len * lstm_dim
        smiles = self.enhance1(smiles)
        smiles = run_bilstm(self.smiles_lstm, smiles, lengths + 2)  # B * seq len * lstm_dim*2
        return self.ln1(smiles)

    def encode_protein(self, protein, lengths):
        protein = self.protein_embed(protein)  # B * tar_len * emb_dim
        protein = self.protein_input_fc(protein)  # B * tar_len * lstm_dim
        protein = self.enhance2(protein)
        protein = run_bilstm(self.protein_lstm, protein, lengths + 2)  # B * tar_len * lstm_dim *2
        return self.ln2(protein)

    def forward(self, data):
        batchsize = data.num_graphs
        smiles_lengths = data.smiles_lengths
        protein_lengths = data.protein_lengths

        smiles = self.encode_smiles(data.smiles.to(device).view(batchsize, -1), smiles_lengths)
        protein = self.encode_protein(data.protein.to(device).view(batchsize, -1), protein_lengths)

        smiles_mask = self.generate_masks(smiles, smiles_lengths, self.n_heads)  # B * head* seq len
        
        protein_mask = self.generate_masks(protein, protein_lengths, self.n_heads)  # B * head * tar_len


        smiles_out, smile_attn = self.out_attentions3(smiles, smiles_mask)  # B * lstm_dim*2
        protein_out, prot_attn = self.out_attentions2(protein, protein_mask)  # B * (lstm_dim *2)



        # drugs and proteins
        out_cat = torch.cat((smiles, protein), dim=1)  # B * head * lstm_dim *2
        out_masks = torch.cat((smiles_mask, protein_mask), dim=2)  # B * tar_len+seq_len * (lstm_dim *2)
        out_cat, out_attn = self.out_attentions(out_cat, out_masks)
        out = torch.cat([smiles_out, protein_out, out_cat], dim=-1)  # B * (rnn*2 *3)

        # Point-wise Feed Forward Network
        pwff = self.pwff_1(out)
        pwff = nn.ReLU()(pwff)
        pwff = self.dropout(pwff)  
        pwff = self.pwff_2(pwff)
        
        out = pwff + out 


        out = self.dropout(self.relu(self.out_fc1(out)))  # B * (256*8)
        out = self.dropout(self.relu(self.out_fc2(out)))  # B *  hidden_dim*2

        data.x = self.feature_builder.build_x(data)  # graph node features, see features.py
        gout = self.MGNN(data)
        out = torch.cat([gout, out], dim=-1)  # B * (hidden_dim*4)
        out = self.dropout(self.relu(self.fusion_graph_seq(out)))  # B * (hidden_dim*2)

        out = self.out_fc3(out).squeeze()

        del smiles_out, protein_out

        return out

    def generate_masks(self, adj, adj_sizes, n_heads):
        # 1 for positions < length, 0 after (vectorised form of upstream's loop)
        lengths = torch.as_tensor(adj_sizes, device=adj.device).view(-1, 1)
        out = (torch.arange(adj.shape[1], device=adj.device)[None] < lengths).float()
        return out.unsqueeze(1).expand(-1, n_heads, -1)

#############################################################################


drug_vocab = WordVocab.load_vocab('./Vocab/smiles_vocab.pkl')
target_vocab = WordVocab.load_vocab('./Vocab/protein_vocab.pkl')

tar_len = 1000
seq_len = 540

print("Building dataset...")
csv_path = f'./{dataset_name}_processed.csv'
index = DTAIndex.load_or_build(csv_path,
                               './target_contact_map_' + dataset_name + '/',
                               drug_vocab, target_vocab, seq_len=seq_len, tar_len=tar_len,
                               uniprot_col='target_key' if dataset_name == 'kiba' else 'uniprot')
dataset = DTADataset(index)

loader_kwargs = dict(num_workers=NUM_WORKERS, pin_memory=device.type == 'cuda',
                     persistent_workers=NUM_WORKERS > 0)
if NUM_WORKERS > 0 and 'fork' in torch.multiprocessing.get_all_start_methods():
    # fork shares the index with the workers; spawn/forkserver would pickle it into each one
    loader_kwargs['multiprocessing_context'] = 'fork'


# checkpoints: read the warm-up weights, write this run to its own file
os.makedirs('./Model', exist_ok=True)
load_model_path = f'./Model/{dataset_name}_{SPLIT}_warmup.pt'
model_file_name = f'./Model/{dataset_name}_{SPLIT}_dmff.pt'
if not os.path.exists(load_model_path):
    raise FileNotFoundError(f'{load_model_path} not found: run main_warm_up.py with the same '
                            f'dataset_name and SPLIT first')

AMP_DTYPE = pick_amp_dtype(device) if AMP else None

num_folds = 5
for fold in range(num_folds):
    print("Building model...")
    model = DMFF(embedding_dim=256, lstm_dim=128, hidden_dim=256, dropout_rate=0.2,
                    alpha=0.2, n_heads=8, bilstm_layers=2, protein_vocab=26,
                    smile_vocab=45, theta=0.5).to(device)

    # load the warm-up weights (the graph branch is not in them and starts fresh)
    model.load_state_dict(torch.load(load_model_path, map_location=device), strict=False)

    # replaces upstream's reset_feature: node features come from the warm-up weights
    # loaded above, frozen for the rest of training
    model.feature_builder = GraphFeatureBuilder(model, index, device, mode=FEATURE_MODE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20, eta_min=5e-4, last_epoch=-1)

    train_indices, val_indices, test_indices = make_split(index, SPLIT, csv_path, fold=fold)
    train_loader = DataLoader(torch.utils.data.Subset(dataset, train_indices), batch_size=batch_size,
                              shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(torch.utils.data.Subset(dataset, val_indices), batch_size=batch_size,
                            shuffle=False, **loader_kwargs)
    test_loader = DataLoader(torch.utils.data.Subset(dataset, test_indices), batch_size=batch_size,
                             shuffle=False, **loader_kwargs)

    best_mse = float('inf')
    best_epoch = -1
    print(f"Fold {fold+1}")

    for epoch in range(NUM_EPOCHS):
        print("No {} epoch".format(epoch))
        train(model, train_loader, optimizer, epoch, AMP_DTYPE)
        G, P = predicting(model, val_loader, AMP_DTYPE)
        val1 = get_mse(G, P)
        if val1 < best_mse:
            best_mse = val1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_file_name)
            print('mse improved at epoch ', best_epoch, '; best_mse', best_mse)
        else:
            print('current mse: ', val1, ' No improvement since epoch ', best_epoch, '; best_mse', best_mse)
            if epoch + 1 - best_epoch >= PATIENCE:
                print(f'early stopping: no improvement for {PATIENCE} epochs')
                break
        schedule.step()
    print(model_file_name)
    model.load_state_dict(torch.load(model_file_name, map_location=device))
    G, P = predicting(model, test_loader, AMP_DTYPE)
    cindex, rm2, mse = calculate_metrics_and_return(G, P, test_loader)
    break
