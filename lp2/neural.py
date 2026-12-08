"""Neural sequence predictors over the last 2 hours of 5-minute bins (GPU when available).

Each sample is a sequence of L = 24 bins ending at the sample time. Per bin:
    stat  60 universal numbers: per-category / per-severity log ratio to the trailing 24 h, shares, node spread,
          novelty, activity flag (same meaning on every system)
    sem   384-d unit mean MiniLM embedding of the bin's lines
    err   384-d unit mean MiniLM embedding of the bin's error-like lines
One network predicts all four horizons (15/30/60/120 min) with four sigmoid outputs.

Models
    N1_gru_stat      GRU over stat only                       (is the sequence model useful at all?)
    N1s_gru_statsem  GRU over stat + projected sem/err        (does semantics help a sequence model?)
    N2_xattn         dual-stream transformer: a statistics stream and a semantic stream, each with its own
                     positional embedding, exchange information through two cross-attention blocks
                     (stats attend to semantics and vice versa), then one self-attention layer over both
                     and a pooled head. This is the "semantic + statistical cross-attention" design.
Training: AdamW, BCE with per-horizon positive weights, early stopping on validation mean AP.
"""
from __future__ import annotations

import numpy as np

from . import common as C  # noqa: F401  (sets TMP/HF_HOME before torch import)

L = 24
HZ = (15, 30, 60, 120)


def _torch():
    import torch
    return torch


class PerBin:
    """Per-bin arrays of one system on the device."""

    def __init__(self, system: str, device):
        torch = _torch()
        z = np.load(C.FEATURES / f"{system}_perbin.npz")
        self.b0 = int(z["b0"])
        stat = np.nan_to_num(z["stat"].astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0)
        self.stat_raw = stat
        self.sem = torch.tensor(z["sem"].astype(np.float32), device=device)
        self.err = torch.tensor(z["err"].astype(np.float32), device=device)
        self.device = device
        self.stat = None

    def normalize(self, mean, std):
        torch = _torch()
        self.stat = torch.tensor((self.stat_raw - mean) / std, device=self.device)

    def windows(self, t_idx):
        """(B, L, ·) tensors for bin indices t_idx (end of window, inclusive)."""
        torch = _torch()
        t = torch.as_tensor(t_idx, device=self.device).long()
        ix = (t[:, None] + torch.arange(-L + 1, 1, device=self.device)[None, :]).clamp(min=0)
        return self.stat[ix], self.sem[ix], self.err[ix]


def build_model(kind: str, d_stat: int):
    torch = _torch()
    nn = torch.nn

    class GRUNet(nn.Module):
        def __init__(self, use_sem: bool):
            super().__init__()
            self.use_sem = use_sem
            self.ps = nn.Linear(384, 32)
            self.pe = nn.Linear(384, 32)
            d_in = d_stat + (64 if use_sem else 0)
            self.gru = nn.GRU(d_in, 64, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, len(HZ)))

        def forward(self, st, se, er):
            x = st
            if self.use_sem:
                x = torch.cat([st, self.ps(se), self.pe(er)], -1)
            h, _ = self.gru(x)
            return self.head(h[:, -1])

    class XAttn(nn.Module):
        def __init__(self, d=64, heads=4):
            super().__init__()
            self.s_in = nn.Sequential(nn.Linear(d_stat, d), nn.GELU(), nn.Linear(d, d))
            self.m_in = nn.Sequential(nn.Linear(768, d), nn.GELU(), nn.Linear(d, d))
            self.pos_s = nn.Parameter(torch.zeros(1, L, d))
            self.pos_m = nn.Parameter(torch.zeros(1, L, d))
            self.s2m = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
            self.m2s = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
            self.ln_s, self.ln_m = nn.LayerNorm(d), nn.LayerNorm(d)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 1)
            self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, len(HZ)))

        def forward(self, st, se, er):
            s = self.s_in(st) + self.pos_s
            m = self.m_in(torch.cat([se, er], -1)) + self.pos_m
            s2 = self.ln_s(s + self.s2m(s, m, m, need_weights=False)[0])   # stats query semantics
            m2 = self.ln_m(m + self.m2s(m, s, s, need_weights=False)[0])   # semantics query stats
            h = self.enc(torch.cat([s2, m2], 1))
            pooled = torch.cat([h[:, :L].mean(1), h[:, L:].mean(1)], -1)
            return self.head(pooled)

    if kind == "N1_gru_stat":
        return GRUNet(False)
    if kind == "N1s_gru_statsem":
        return GRUNet(True)
    if kind == "N2_xattn":
        return XAttn()
    raise ValueError(kind)


NEURAL = ("N1_gru_stat", "N1s_gru_statsem", "N2_xattn")


def train_predict(kind: str, src: PerBin, t_tr, Y_tr, t_va, Y_va, targets: list[tuple[PerBin, np.ndarray]],
                  seed: int = 0, max_epochs: int = 40, patience: int = 5, batch: int = 256):
    """Train on source windows; return predictions (n, 4) for each (PerBin, t_idx) in targets, plus the val ones."""
    torch = _torch()
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = src.device
    model = build_model(kind, src.stat.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = Y_tr.mean(0).clip(1e-4, None)
    pw = torch.tensor(np.minimum((1 - pos) / pos, 30.0), dtype=torch.float32, device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    Ytr = torch.tensor(Y_tr, dtype=torch.float32, device=dev)

    def predict(pb, t_idx):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(t_idx), 2048):
                out.append(torch.sigmoid(model(*pb.windows(t_idx[i:i + 2048]))).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(HZ)))

    best, best_state, bad = -1.0, None, 0
    n = len(t_tr)
    for ep in range(max_epochs):
        model.train()
        perm = np.random.permutation(n)
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            logits = model(*src.windows(t_tr[b]))
            loss = lossf(logits, Ytr[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pv = predict(src, t_va)
        aps = [average_precision_score(Y_va[:, k], pv[:, k]) for k in range(len(HZ)) if 0 < Y_va[:, k].sum() < len(Y_va)]
        score = float(np.mean(aps)) if aps else 0.0
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return predict(src, t_va), [predict(pb, t) for pb, t in targets], {"best_val_ap": best, "epochs": ep + 1}


class NeuralScorer:
    """Plugs neural models into experiments.run_rolling via `extra_scores` (trains once per fold, all horizons)."""

    def __init__(self, system: str, seeds=(0, 1)):
        torch = _torch()
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pb = PerBin(system, self.dev)
        self.seeds = seeds
        self.cache = {}

    def fns(self):
        return {k: (lambda d, tr, va, te, H, k=k: self.score(k, d, tr, va, te, H)) for k in NEURAL}

    def score(self, kind, d, tr, va, te, H):
        key = (kind, tr.size, va.size, te.size)
        if key not in self.cache:
            tb = lambda ix: (d.col("bin", ix) - self.pb.b0).astype(np.int64)  # noqa: E731
            Y = lambda ix: np.stack([d.y(h, ix) for h in HZ], 1).astype(np.float32)  # noqa: E731
            mu = self.pb.stat_raw[tb(tr)].mean(0)
            sd = self.pb.stat_raw[tb(tr)].std(0) + 1e-6
            self.pb.normalize(mu, sd)
            pv, pt = [], []
            for s in self.seeds:
                v, (t,), _ = train_predict(kind, self.pb, tb(tr), Y(tr), tb(va), Y(va), [(self.pb, tb(te))], seed=s)
                pv.append(v)
                pt.append(t)
            self.cache[key] = (np.mean(pv, 0), np.mean(pt, 0))
            C.log(f"neural {kind} fold trained")
        v, t = self.cache[key]
        k = HZ.index(H)
        return v[:, k], t[:, k]


if __name__ == "__main__":
    import argparse
    from .experiments import run_rolling
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=["bgl"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--tag", default="_neural")
    a = ap.parse_args()
    for system in a.systems:
        ns = NeuralScorer(system, seeds=tuple(a.seeds))
        run_rolling(system, horizons=(30, 60, 120), models=["__none__"], extra_scores=ns.fns(), tag=a.tag)
