"""Train/val/test splits shared by main_warm_up.py and main.py.

Both scripts must use the same split: main.py builds its graph node features
from the warm-up weights, so warm-up must never have trained on main's test rows.

mode='random'   upstream behaviour (KFold over rows + random 10% val), kept bit-for-bit
mode='target'   cold-target: no protein appears in more than one of train/val/test
mode='scaffold' cold-scaffold: no Bemis-Murcko scaffold appears in more than one
"""
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold


def _scaffold(sm):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(sm)
    if mol is None:
        return sm  # these rows are already dropped from the index; any unique key works
    # acyclic molecules all get '' and end up in one group, as in chemprop
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_ids(csv_path, n_smiles, cache_dir='./cache'):
    """Scaffold group id per SMILES id of the index (pd.factorize order of the CSV)."""
    st = os.stat(csv_path)
    name = os.path.splitext(os.path.basename(csv_path))[0]
    path = os.path.join(cache_dir, f'{name}_scaffolds_{st.st_size}_{st.st_mtime_ns}.npy')
    if os.path.exists(path):
        return np.load(path)
    col = pd.read_csv(csv_path, usecols=['compound_iso_smiles'])['compound_iso_smiles']
    _, smiles = pd.factorize(col)
    assert len(smiles) == n_smiles, 'CSV changed since the index was built'
    print(f'computing Bemis-Murcko scaffolds for {n_smiles} SMILES...')
    ctx = mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else None)
    with ctx.Pool(os.cpu_count()) as pool:
        scaf = pool.map(_scaffold, list(smiles), chunksize=2000)
    ids = pd.factorize(pd.Series(scaf))[0].astype(np.int32)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, ids)
    return ids


def _group_folds(groups, n_folds, rng):
    """Assign whole groups to folds, largest first to the smallest fold, so fold
    sizes stay balanced; ties are broken randomly."""
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind='stable')]
    fold_of_group = np.empty(len(uniq), dtype=np.int64)
    sizes = np.zeros(n_folds, dtype=np.int64)
    for g in order:
        f = int(np.argmin(sizes))
        fold_of_group[g] = f
        sizes[f] += counts[g]
    return fold_of_group[inv]


def _group_val(train_idx, groups, val_size, rng):
    """Take whole groups (random order) from the training rows until about val_size rows."""
    uniq, inv, counts = np.unique(groups[train_idx], return_inverse=True, return_counts=True)
    chosen = np.zeros(len(uniq), dtype=bool)
    total = 0
    for g in rng.permutation(len(uniq)):
        if total >= val_size:
            break
        if total + counts[g] <= 1.05 * val_size:
            chosen[g] = True
            total += counts[g]
    is_val = chosen[inv]
    return train_idx[~is_val], train_idx[is_val]


def make_split(index, mode, csv_path=None, n_folds=5, fold=0, seed=0):
    """Return (train_idx, val_idx, test_idx) as row positions in the dataset."""
    n = len(index)
    val_size = int(n * 0.1)  # upstream: 10% of the whole dataset, taken from train
    if mode == 'random':
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        train_idx, test_idx = list(kf.split(np.arange(n)))[fold]
        perm = torch.randperm(len(train_idx), generator=torch.Generator().manual_seed(seed)).numpy()
        tr = train_idx[perm[:len(train_idx) - val_size]]
        va = train_idx[perm[len(train_idx) - val_size:]]
        return tr, va, test_idx

    if mode == 'target':
        groups = index.row_t
    elif mode == 'scaffold':
        groups = scaffold_ids(csv_path, len(index.sm_len))[index.row_sm]
    else:
        raise ValueError(f'unknown split mode {mode!r}')
    rng = np.random.default_rng(seed)
    folds = _group_folds(groups, n_folds, rng)
    test_idx = np.flatnonzero(folds == fold)
    tr, va = _group_val(np.flatnonzero(folds != fold), groups, val_size, rng)
    print(f'{mode} split: {len(np.unique(groups))} groups; '
          f'train {len(tr)}, val {len(va)}, test {len(test_idx)} rows')
    return tr, va, test_idx
