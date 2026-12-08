"""Lazy drug-target dataset.

Upstream built one PyG graph per row up front, and main.py then stored every
row's node features on the GPU (about 1.5 TB for BindingDB). Here every
protein and every SMILES is processed once into compact arrays (DTAIndex),
and a row's graph is assembled when it is requested. Node features (x) are
filled in per batch on the GPU by features.GraphFeatureBuilder.
"""
import os
import pickle

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data
from tqdm import tqdm

from utils import atom_dict

RDLogger.DisableLog('rdApp.*')

ATOM_TOKENS = np.array(sorted(atom_dict), dtype=np.uint8)
INDEX_VERSION = 1


def tokenize(seq, vocab, max_len):
    """Upstream's greedy 2-char/1-char tokenisation, capped so that
    <sos> + content + <eos> always fits in max_len. Upstream capped the
    content at max_len, which made long inputs max_len + 2 tokens long."""
    content = []
    flag = 0
    n = len(seq)
    while flag < n:
        if flag + 1 < n and seq[flag:flag + 2] in vocab.stoi:
            content.append(vocab.stoi[seq[flag:flag + 2]])
            flag += 2
            continue
        content.append(vocab.stoi.get(seq[flag], vocab.unk_index))
        flag += 1
    content = content[:max_len - 2]
    X = [vocab.sos_index] + content + [vocab.eos_index]
    X += [vocab.pad_index] * (max_len - len(X))
    return np.asarray(X, dtype=np.uint8), len(content)


def _ragged(chunks, dtype, width=None):
    """Concatenate arrays; chunk i is flat[offsets[i]:offsets[i+1]]."""
    offsets = np.zeros(len(chunks) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(c) for c in chunks])
    shape = (0,) if width is None else (0, width)
    flat = np.concatenate(chunks).astype(dtype) if chunks else np.zeros(shape, dtype)
    return flat, offsets


def _read_csv(path, cols):
    try:
        return pd.read_csv(path, usecols=cols, engine='pyarrow')
    except (ImportError, ValueError):
        return pd.read_csv(path, usecols=cols)


class DTAIndex:
    """Per-SMILES and per-target data stored once, plus (smiles id, target id, label) per row.

    SMILES:  sm_tokens (n_sm, seq_len) uint8, sm_len, atom token positions, bond edges.
    Targets: t_tokens (n_t, tar_len) uint8, t_len (<= tar_len - 2), contact-map edges
             cropped to the t_len residues that are graph nodes.
    Rows whose SMILES does not parse, whose token atoms do not match RDKit's atoms,
    or whose contact map is shorter than target_sequence_end are dropped (counts printed).
    """

    def __init__(self, csv_path, contact_dir, drug_vocab, target_vocab,
                 seq_len=540, tar_len=1000, uniprot_col='uniprot'):
        self.seq_len, self.tar_len = seq_len, tar_len
        cols = ['compound_iso_smiles', 'target_key', 'affinity', 'target_sequence',
                'target_sequence_start', 'target_sequence_end']
        if uniprot_col != 'target_key':
            cols.append(uniprot_col)
        df = _read_csv(csv_path, cols)

        row_sm, smiles = pd.factorize(df['compound_iso_smiles'])
        row_t, targets = pd.factorize(df['target_key'])
        y = df['affinity'].to_numpy(np.float32)
        first = df.drop_duplicates('target_key').set_index('target_key').loc[targets]
        del df

        # ---- SMILES ----
        n_sm = len(smiles)
        self.sm_tokens = np.zeros((n_sm, seq_len), dtype=np.uint8)
        self.sm_len = np.zeros(n_sm, dtype=np.int32)
        atom_pos, sm_edges = [], []
        sm_ok = np.ones(n_sm, dtype=bool)
        n_invalid = n_mismatch = 0
        empty_pos, empty_edges = np.zeros(0, np.int64), np.zeros((0, 2), np.int64)
        for i, sm in enumerate(tqdm(smiles, desc='SMILES', mininterval=5)):
            tok, self.sm_len[i] = tokenize(sm, drug_vocab, seq_len)
            self.sm_tokens[i] = tok
            mol = Chem.MolFromSmiles(sm)
            if mol is None:
                n_invalid += 1
                sm_ok[i] = False
                atom_pos.append(empty_pos); sm_edges.append(empty_edges)
                continue
            pos = np.flatnonzero(np.isin(tok, ATOM_TOKENS))
            if mol.GetNumAtoms() != len(pos):
                n_mismatch += 1
                sm_ok[i] = False
                atom_pos.append(empty_pos); sm_edges.append(empty_edges)
                continue
            # bonds in both directions plus self loops, row-major: same edges and order
            # as upstream's networkx-based smiles_to_graph
            adj = Chem.GetAdjacencyMatrix(mol) + np.eye(len(pos), dtype=np.int32)
            atom_pos.append(pos)
            sm_edges.append(np.argwhere(adj >= 0.5))
        self.atom_pos, self.atom_off = _ragged(atom_pos, np.int16)
        self.sm_edges, self.sm_edge_off = _ragged(sm_edges, np.int16, width=2)
        del atom_pos, sm_edges

        # ---- targets ----
        n_t = len(targets)
        self.t_tokens = np.zeros((n_t, tar_len), dtype=np.uint8)
        self.t_len = np.zeros(n_t, dtype=np.int32)
        t_edges = []
        t_ok = np.ones(n_t, dtype=bool)
        n_short = 0
        seqs = first['target_sequence'].to_numpy()
        starts = first['target_sequence_start'].to_numpy()
        ends = first['target_sequence_end'].to_numpy()
        uniprots = targets if uniprot_col == 'target_key' else first[uniprot_col].to_numpy()
        for i in tqdm(range(n_t), desc='targets', mininterval=5):
            self.t_tokens[i], tl = tokenize(seqs[i], target_vocab, tar_len)
            self.t_len[i] = tl
            cmap = np.load(os.path.join(contact_dir, str(uniprots[i]) + '.npy'), mmap_mode='r')
            start, end = int(starts[i]), int(ends[i])
            if cmap.shape[0] < end:
                n_short += 1
                t_ok[i] = False
                t_edges.append(empty_edges)
                continue
            # only the first tl residues are graph nodes (tl <= tar_len - 2)
            crop = np.asarray(cmap[start:start + tl, start:start + tl])
            t_edges.append(np.argwhere(crop > 0.8))
        self.t_edges, self.t_edge_off = _ragged(t_edges, np.int16, width=2)
        del t_edges

        keep = sm_ok[row_sm] & t_ok[row_t]
        print(f'SMILES:  {n_sm} unique, {n_invalid} unparsable, '
              f'{n_mismatch} with token/RDKit atom count mismatch (dropped)')
        print(f'targets: {n_t} unique, {n_short} with a contact map shorter than '
              f'target_sequence_end (dropped)')
        print(f'rows:    kept {int(keep.sum())} of {len(keep)}')
        self.row_sm = row_sm[keep].astype(np.int32)
        self.row_t = row_t[keep].astype(np.int32)
        self.y = y[keep]
        self.n_atoms = np.diff(self.atom_off).astype(np.int32)

    def __len__(self):
        return len(self.y)

    @classmethod
    def load_or_build(cls, csv_path, contact_dir, drug_vocab, target_vocab,
                      seq_len=540, tar_len=1000, uniprot_col='uniprot', cache_dir='./cache'):
        """Building takes minutes on BindingDB, so cache it; the key changes
        whenever the CSV, the contact-map folder or the lengths change."""
        st = os.stat(csv_path)
        key = (INDEX_VERSION, os.path.abspath(csv_path), st.st_size, st.st_mtime_ns,
               os.path.abspath(contact_dir), seq_len, tar_len, uniprot_col,
               len(drug_vocab), len(target_vocab))
        name = os.path.splitext(os.path.basename(csv_path))[0]
        path = os.path.join(cache_dir, f'{name}_index_{seq_len}_{tar_len}.pkl')
        if os.path.exists(path):
            with open(path, 'rb') as f:
                saved_key, index = pickle.load(f)
            if saved_key == key:
                print(f'loaded index from {path} ({len(index)} rows)')
                return index
        index = cls(csv_path, contact_dir, drug_vocab, target_vocab, seq_len, tar_len, uniprot_col)
        os.makedirs(cache_dir, exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump((key, index), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        return index


class DTADataset(torch.utils.data.Dataset):
    """One PyG graph per row, built on request.

    with_graph=False skips the edges (the warm-up model has no graph branch).
    Ids are called sm_id / t_id: PyG offsets any attribute whose name
    contains 'index' when batching.
    """

    def __init__(self, index, with_graph=True):
        self.index = index
        self.with_graph = with_graph

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ix = self.index
        s, t = int(ix.row_sm[idx]), int(ix.row_t[idx])
        tl = int(ix.t_len[t])
        data = Data(y=torch.tensor([ix.y[idx]], dtype=torch.float),
                    sm_id=s,
                    t_id=t,
                    smiles=torch.from_numpy(ix.sm_tokens[s].astype(np.int64)),
                    protein=torch.from_numpy(ix.t_tokens[t].astype(np.int64)),
                    smiles_lengths=int(ix.sm_len[s]),
                    protein_lengths=tl)
        if not self.with_graph:
            data.num_nodes = 1
            return data

        total_len = tl + int(ix.n_atoms[s])  # node id total_len is the global node
        # same edge list and order as upstream: protein contacts, drug bonds offset by tl,
        # global -> every node, every node -> global, global self loop
        ta = ix.t_edges[ix.t_edge_off[t]:ix.t_edge_off[t + 1]].astype(np.int64)
        sm = ix.sm_edges[ix.sm_edge_off[s]:ix.sm_edge_off[s + 1]].astype(np.int64) + tl
        nodes = np.arange(total_len, dtype=np.int64)
        glob = np.full(total_len, total_len, dtype=np.int64)
        com_adj = np.concatenate([
            ta, sm,
            np.stack([glob, nodes], 1),
            np.stack([nodes, glob], 1),
            np.array([[total_len, total_len]], dtype=np.int64),
        ])
        data.edge_index = torch.from_numpy(com_adj.T.copy())
        data.num_nodes = total_len + 1
        return data
