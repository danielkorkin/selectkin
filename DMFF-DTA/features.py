"""Graph node features, built per batch on the GPU.

Upstream's reset_feature ran the warm-up encoders once (epoch 0) over every
row and stored each row's node features:
    protein nodes : protein BiLSTM output at positions 1..tl
    atom nodes    : SMILES BiLSTM output at the atom token positions
    global node   : (SMILES output at <sos> + protein output at <sos>) / 2
    last column   : node type, 0 protein / 1 atom / 2 global
None of that depends on the pairing, so here it is computed once per protein
and once per SMILES with a frozen copy of the warm-up model, and each batch's
x is gathered from those tables. Values are the same float32 numbers upstream
stored, just not duplicated per row.

The SMILES table is large: stored in float16 (sm_dtype) it is about 17 GB for
BindingDB, half of float32. Values are LayerNorm outputs (small magnitudes), so
float16 keeps about 3 significant digits; they are cast back to float32 in
build_x. It is kept on the GPU if it fits, else in pinned host memory, else
the frozen SMILES encoder is run on every batch instead (more compute).
"""
import copy

import torch
from tqdm import tqdm

FEAT_DIM = 256  # lstm_dim * 2


def _host_available_bytes():
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        pass
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class GraphFeatureBuilder:
    """Attach to the model as a plain attribute (not an nn.Module), so the
    frozen copy's weights stay out of model.parameters() and state_dict.

    mode: 'auto' | 'gpu' | 'cpu' | 'recompute' (where the SMILES table goes).
    """

    def __init__(self, model, index, device, mode='auto', batch_size=512,
                 gpu_reserve_bytes=24 * 2**30, host_reserve_bytes=32 * 2**30,
                 sm_dtype=torch.float16):
        self.device = device
        self.frozen = copy.deepcopy(model).eval()
        self.frozen.requires_grad_(False)
        if hasattr(self.frozen, 'feature_builder'):
            del self.frozen.feature_builder
        self.batch_size = batch_size
        self.gpu_reserve = gpu_reserve_bytes
        self.host_reserve = host_reserve_bytes
        self.sm_dtype = sm_dtype

        ix = index
        L = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
        self.t_len = L(ix.t_len)
        self.n_atoms = L(ix.n_atoms)
        self.atom_off = L(ix.atom_off[:-1])
        prot_off = torch.zeros(len(ix.t_len) + 1, dtype=torch.long)
        prot_off[1:] = torch.cumsum(torch.as_tensor(ix.t_len, dtype=torch.long), 0)
        self.prot_off = prot_off[:-1].to(device)

        n_prot_rows = int(prot_off[-1])
        n_atom_rows = int(ix.atom_off[-1])
        prot_bytes = (n_prot_rows + len(ix.t_len)) * FEAT_DIM * 4
        sm_bytes = (n_atom_rows + len(ix.n_atoms)) * FEAT_DIM * sm_dtype.itemsize

        prot_where = self._place(prot_bytes) or 'cpu'
        print(f'protein feature table: {prot_bytes / 2**30:.1f} GiB on {prot_where}')
        self.prot_feat, self.prot_cls = self._encode_proteins(ix, n_prot_rows, prot_where)

        if mode == 'auto':
            mode = self._place(sm_bytes) or 'recompute'
        print(f'SMILES feature table: {sm_bytes / 2**30:.1f} GiB ({sm_dtype}), mode {mode}')
        self.mode = mode
        if mode == 'recompute':
            self.atom_pos = L(ix.atom_pos)
            self.sm_feat = self.sm_cls = None
        else:
            self.sm_feat, self.sm_cls = self._encode_smiles(ix, n_atom_rows, mode)
            self.frozen = None  # not needed any more

    # ------------------------------------------------------------------ setup
    def _place(self, nbytes):
        if self.device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(self.device)
            if nbytes + self.gpu_reserve < free:
                return 'gpu'
        if nbytes + self.host_reserve < _host_available_bytes():
            return 'cpu'
        return None

    def _alloc(self, rows, where, dtype=torch.float32):
        if where == 'gpu':
            return torch.empty(rows, FEAT_DIM, device=self.device, dtype=dtype)
        pin = self.device.type == 'cuda'
        try:
            return torch.empty(rows, FEAT_DIM, dtype=dtype, pin_memory=pin)
        except RuntimeError:
            return torch.empty(rows, FEAT_DIM, dtype=dtype)

    @torch.no_grad()
    def _encode_proteins(self, ix, n_rows, where):
        n = len(ix.t_len)
        feat, cls = self._alloc(n_rows, where), self._alloc(n, where)
        tar_len = ix.t_tokens.shape[1]
        ar = torch.arange(tar_len, device=self.device)
        row = 0
        bs = max(1, self.batch_size // 4)
        for b in tqdm(range(0, n, bs), desc='protein features'):
            tok = torch.as_tensor(ix.t_tokens[b:b + bs], dtype=torch.long, device=self.device)
            tl = self.t_len[b:b + bs]
            enc = self.frozen.encode_protein(tok, tl)                   # (B, tar_len, 256)
            mask = (ar[None] >= 1) & (ar[None] <= tl[:, None])           # positions 1..tl
            rows = enc[mask]                                             # target by target, in order
            feat[row:row + len(rows)].copy_(rows)
            cls[b:b + len(tok)].copy_(enc[:, 0])
            row += len(rows)
        assert row == n_rows
        return feat, cls

    @torch.no_grad()
    def _encode_smiles(self, ix, n_rows, where):
        n = len(ix.n_atoms)
        feat, cls = self._alloc(n_rows, where, self.sm_dtype), self._alloc(n, where, self.sm_dtype)
        atom_pos = torch.as_tensor(ix.atom_pos, dtype=torch.long)
        atom_off = torch.as_tensor(ix.atom_off, dtype=torch.long)
        seq_len = ix.sm_tokens.shape[1]
        bs = self.batch_size * 2
        for b in tqdm(range(0, n, bs), desc='SMILES features', mininterval=5):
            e = min(b + bs, n)
            tok = torch.as_tensor(ix.sm_tokens[b:e], dtype=torch.long, device=self.device)
            sl = torch.as_tensor(ix.sm_len[b:e], dtype=torch.long)
            enc = self.frozen.encode_smiles(tok, sl)                     # (B, seq_len, 256)
            lo, hi = int(atom_off[b]), int(atom_off[e])
            counts = atom_off[b + 1:e + 1] - atom_off[b:e]
            which = torch.repeat_interleave(torch.arange(e - b), counts)
            flat = (which * seq_len + atom_pos[lo:hi]).to(self.device)
            feat[lo:hi].copy_(enc.reshape(-1, FEAT_DIM)[flat])
            cls[b:e].copy_(enc[:, 0])
        return feat, cls

    # -------------------------------------------------------------- per batch
    def _gather(self, table, idx):
        # tables may be float16; x is float32
        if table.device == self.device:
            return table[idx].float()
        return table[idx.cpu()].to(self.device, non_blocking=True).float()

    @torch.no_grad()
    def build_x(self, data):
        """x for a PyG batch, in the node order the batch's edge_index uses."""
        dev = self.device
        B = data.num_graphs
        t = data.t_id.to(dev).view(-1)
        s = data.sm_id.to(dev).view(-1)
        tl, na = self.t_len[t], self.n_atoms[s]
        n = tl + na + 1
        N = int(data.num_nodes)
        g = torch.repeat_interleave(torch.arange(B, device=dev), n, output_size=N)
        pos = torch.arange(N, device=dev) - (torch.cumsum(n, 0) - n)[g]
        tl_g = tl[g]
        is_p = pos < tl_g
        is_g = pos == (n - 1)[g]
        is_a = ~(is_p | is_g)

        x = torch.empty(N, FEAT_DIM + 1, device=dev)
        x[is_p, :FEAT_DIM] = self._gather(self.prot_feat, self.prot_off[t][g[is_p]] + pos[is_p])
        k = (pos - tl_g)[is_a]
        ga = g[is_a]
        if self.mode == 'recompute':
            enc = self.frozen.encode_smiles(data.smiles.to(dev).view(B, -1),
                                            data.smiles_lengths).float()  # float under AMP
            x[is_a, :FEAT_DIM] = enc[ga, self.atom_pos[self.atom_off[s][ga] + k]]
            sm_cls = enc[:, 0]
        else:
            x[is_a, :FEAT_DIM] = self._gather(self.sm_feat, self.atom_off[s][ga] + k)
            sm_cls = self._gather(self.sm_cls, s)
        x[is_g, :FEAT_DIM] = (sm_cls + self._gather(self.prot_cls, t)) / 2
        x[:, FEAT_DIM] = is_a.float() + 2 * is_g.float()
        return x
