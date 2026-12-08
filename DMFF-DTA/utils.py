import contextlib
import numpy as np
import subprocess
from math import sqrt
from sklearn.metrics import average_precision_score
from scipy import stats
import random
import torch
import os
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from tqdm import tqdm

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def run_bilstm(lstm, x, lengths):
    """Run a batch_first LSTM over only the first lengths[i] positions of row i.

    Upstream ran it over the whole padded row, so the backward direction read
    every pad token before reaching the real sequence. Packing skips the
    padding (faster, and the backward states are no longer polluted).
    Positions past lengths[i] come back as zeros, keeping the (B, T, H) shape.
    lengths: tokens per row including <sos> and <eos> (content length + 2).
    """
    T = x.shape[1]
    lengths = torch.as_tensor(lengths).view(-1).to('cpu', torch.long).clamp(1, T)
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    out, _ = lstm(packed)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
    return out


def pick_amp_dtype(device, dtype=torch.bfloat16):
    """Autocast dtype for training on this device, or None for plain fp32.

    Runs a tiny packed BiLSTM forward + backward under autocast first: not
    every GPU / cuDNN build supports bf16 RNNs, and failing here is better
    than failing in the first training batch.
    """
    if device.type != 'cuda':
        print('AMP off: not on CUDA')
        return None
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        print('AMP off: this GPU has no native bf16')
        return None
    try:
        lstm = torch.nn.LSTM(16, 16, 2, batch_first=True, bidirectional=True).to(device)
        x = torch.randn(3, 7, 16, device=device, requires_grad=True)
        with torch.autocast('cuda', dtype=dtype):
            out = run_bilstm(lstm, torch.nn.functional.linear(x, torch.eye(16, device=device)), [7, 4, 2])
        out.float().sum().backward()
    except Exception as e:  # noqa: BLE001 - any failure means "don't use AMP"
        print(f'AMP off: {dtype} LSTM self-test failed ({type(e).__name__}: {e})')
        return None
    print(f'AMP on: autocast {dtype}')
    return dtype


def _autocast(amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast('cuda', dtype=amp_dtype)

def calculate_metrics_and_return(Y, P, dataset='kiba'):
    # aupr = get_aupr(Y, P)
    # cindex = get_cindex(Y, P)  # DeepDTA
    cindex = get_ci(Y, P)
    rm2 = get_rm2(Y, P)  # DeepDTA
    mse = get_mse(Y, P)

    print('metrics for ', dataset)
    # print('aupr:', aupr)
    print('cindex:', cindex)

    print('rm2:', rm2)
    print('mse:', mse)
    return cindex,rm2,mse

def train(model, train_loader, optimizer, epoch, amp_dtype=None):
    """amp_dtype: autocast dtype from pick_amp_dtype, or None for fp32.
    bf16 has fp32's exponent range, so no GradScaler is needed."""
    print('Training on {} samples...'.format(len(train_loader.dataset)))
    model.train()

    loss_fn = torch.nn.MSELoss()
    for batch_idx, data in enumerate(tqdm(train_loader)):
        data = data.to(device)
        optimizer.zero_grad()
        with _autocast(amp_dtype):
            output = model(data)
        # loss in fp32, outside autocast
        loss = loss_fn(output.float(), data.y.float().to(device))

        loss.backward()
        optimizer.step()
def predicting(model, loader, amp_dtype=None):
    model.eval()
    total_preds = []
    total_labels = []
    print('Make prediction for {} samples...'.format(len(loader.dataset)))
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            with _autocast(amp_dtype):
                output = model(data)
            total_preds.append(output.view(-1).float().cpu())  # appending, not re-concatenating every batch
            total_labels.append(data.y.view(-1).cpu())
    return torch.cat(total_labels).numpy(), torch.cat(total_preds).numpy()


def _n_tied_pairs(*cols):
    """Number of pairs equal in every given column."""
    order = np.lexsort(cols[::-1])
    s = np.stack([c[order] for c in cols])
    new = np.r_[True, (s[:, 1:] != s[:, :-1]).any(0)]
    counts = np.diff(np.r_[np.flatnonzero(new), len(order)]).astype(np.int64)
    return int((counts * (counts - 1) // 2).sum())


def _count_inversions(a):
    """Pairs i < j with a[i] > a[j] (strict), for non-negative ints; bottom-up merge
    sort where each level is counted with one vectorised searchsorted."""
    a = np.asarray(a, dtype=np.int64)
    n = len(a)
    M = int(a.max()) + 1 if n else 1
    idx = np.arange(n, dtype=np.int64)
    inv = 0
    width = 1
    while width < n:
        block = idx // (2 * width)
        key = block * M + a                  # runs of `width` are sorted; keys sort by block first
        right = (idx % (2 * width)) >= width
        left_keys = key[~right]              # globally sorted
        # for each right element: left elements in the same block with a larger value
        hi = np.searchsorted(left_keys, (block[right] + 1) * M, 'left')
        lo = np.searchsorted(left_keys, key[right], 'right')
        inv += int((hi - lo).sum())
        a = np.sort(key, kind='stable') - block * M  # merge: blocks of 2*width become sorted
        width *= 2
    return inv


def get_ci(y, f):
    """Concordance index, same definition as upstream's O(n^2) loop: over pairs with
    different y, 1 if f is ordered the same way, 0.5 if f is tied. O(n log n)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    n = len(y)
    pairs = n * (n - 1) // 2
    z = pairs - _n_tied_pairs(y)                       # pairs with y_i != y_j
    f_ties = _n_tied_pairs(f) - _n_tied_pairs(y, f)    # ... of which f is tied
    order = np.lexsort((f, y))                         # y ascending, ties in y by f ascending
    f_rank = np.unique(f, return_inverse=True)[1].ravel()
    discordant = _count_inversions(f_rank[order])      # y_i < y_j but f_i > f_j
    concordant = z - f_ties - discordant
    return (concordant + 0.5 * f_ties) / z


def get_mse(y, f):
    mse = ((y - f) ** 2).mean(axis=0)
    return mse

def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
atom_dict = {5: 'C',
             6: 'C',
             9: 'O',
             12: 'N',
             15: 'N',
             21: 'F',
             23: 'S',
             25: 'Cl',
             26: 'S',
             28: 'O',
             34: 'Br',
             36: 'P',
             37: 'I',
             39: 'Na',
             40: 'B',
             41: 'Si',
             42: 'Se',
             44: 'K',
             }



def get_aupr(Y, P, threshold=7.0):
    # print(Y.shape,P.shape)
    Y = np.where(Y >= 7.0, 1, 0)
    P = np.where(P >= 7.0, 1, 0)
    aupr = average_precision_score(Y, P)
    return aupr


def get_cindex(Y, P):
    # same quantity as get_ci (upstream had a second O(n^2) copy)
    return get_ci(Y, P) if len(np.unique(Y)) > 1 else 0


# r_squared_error / get_k / squared_error_zero: upstream's formulas, vectorised
# (upstream built [np.mean(y_obs) for y in y_obs], which is O(n^2))
def r_squared_error(y_obs, y_pred):
    y_obs = np.asarray(y_obs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    do = y_obs - y_obs.mean()
    dp = y_pred - y_pred.mean()
    mult = (dp * do).sum() ** 2
    return mult / float((do * do).sum() * (dp * dp).sum())


def get_k(y_obs, y_pred):
    y_obs = np.asarray(y_obs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return (y_obs * y_pred).sum() / float((y_pred * y_pred).sum())


def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)
    y_obs = np.asarray(y_obs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    upp = ((y_obs - k * y_pred) ** 2).sum()
    down = ((y_obs - y_obs.mean()) ** 2).sum()
    return 1 - (upp / float(down))


def get_rm2(ys_orig, ys_line):
    r2 = r_squared_error(ys_orig, ys_line)
    r02 = squared_error_zero(ys_orig, ys_line)

    return r2 * (1 - np.sqrt(np.absolute((r2 * r2) - (r02 * r02))))


def get_rmse(y, f):
    rmse = sqrt(((y - f) ** 2).mean(axis=0))
    return rmse


def get_mse(y, f):
    mse = ((y - f) ** 2).mean(axis=0)
    return mse


def get_pearson(y, f):
    rp = np.corrcoef(y, f)[0, 1]
    return rp


def get_spearman(y, f):
    rs = stats.spearmanr(y, f)[0]
    return rs


def calculate_metrics(Y, P, dataset='kiba'):
    # aupr = get_aupr(Y, P)
    cindex = get_cindex(Y, P)  # DeepDTA
    rm2 = get_rm2(Y, P)  # DeepDTA
    mse = get_mse(Y, P)
    pearson = get_pearson(Y, P)
    spearman = get_spearman(Y, P)
    rmse = get_rmse(Y, P)

    print('metrics for ', dataset)
    # print('aupr:', aupr)
    print('cindex:', cindex)

    print('rm2:', rm2)
    print('mse:', mse)
    print('pearson', pearson)
    print('spearman',spearman)