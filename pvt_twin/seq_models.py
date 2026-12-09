"""Models B (LSTM / Bi-LSTM performance model) and C (LSTM autoencoder),
Chapter 3, Sections 3.7.2–3.7.3. Windows never cross a day/block boundary of the split."""
import numpy as np
import torch
import torch.nn as nn
from . import config as C

torch.set_num_threads(max(1, torch.get_num_threads()))


def windows(F, cols, L, block_col="block"):
    """Return (X[N, L, F], end_index[N]) for windows fully inside one block."""
    X = F[cols].values.astype(np.float32); blk = F[block_col].values
    idx = np.arange(L - 1, len(F))
    ok = blk[idx] == blk[idx - (L - 1)]
    idx = idx[ok]
    W = np.stack([X[i - L + 1:i + 1] for i in idx]) if len(idx) else np.zeros((0, L, len(cols)), np.float32)
    return W, idx


class Scaler:
    def fit(self, A):
        A = A.reshape(-1, A.shape[-1]); self.mu = A.mean(0); self.sd = A.std(0) + 1e-6; return self

    def t(self, A): return (A - self.mu) / self.sd

    def inv(self, A): return A * self.sd + self.mu


class PerfNet(nn.Module):
    def __init__(self, nin, nout, units, layers, dropout, bidir):
        super().__init__()
        self.rnn = nn.LSTM(nin, units, num_layers=layers, batch_first=True, bidirectional=bidir,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(units * (2 if bidir else 1), nout))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1, :])


class AE(nn.Module):
    def __init__(self, nin, units, latent, dropout):
        super().__init__()
        self.enc = nn.LSTM(nin, units, batch_first=True)
        self.to_lat = nn.Linear(units, latent)
        self.from_lat = nn.Linear(latent, units)
        self.dec = nn.LSTM(units, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units, nin)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = self.to_lat(h[-1])
        rep = self.from_lat(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        o, _ = self.dec(self.drop(rep))
        return self.out(o)


def train(net, Xtr, Ytr, Xva, Yva, lr, batch, max_epochs=200, patience=10, seed=0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr); lossf = nn.MSELoss()
    Xtr, Ytr = torch.tensor(Xtr), torch.tensor(Ytr); Xva, Yva = torch.tensor(Xva), torch.tensor(Yva)
    best, bad, state = np.inf, 0, None
    for ep in range(max_epochs):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]; opt.zero_grad()
            l = lossf(net(Xtr[b]), Ytr[b]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(lossf(net(Xva), Yva))
        if v < best - 1e-5:
            best, bad = v, 0; state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
        if verbose and ep % 10 == 0: print(ep, v)
    net.load_state_dict(state)
    return net, best, ep + 1


def predict(net, X, batch=4096):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(net(torch.tensor(X[i:i + batch])).numpy())
    return np.concatenate(out) if out else np.zeros((0,))
