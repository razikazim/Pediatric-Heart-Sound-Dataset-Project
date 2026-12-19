"""Models: per-valve gradient boosting, late fusion, and mask-aware attention fusion."""
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier

from common import SEED


# ---------------------------------------------------------------- per-valve GBT
def gbt_valve_predict(X, M, y, train_idx, test_idx, seed):
    """One gradient-boosted model per valve, trained on labelled train patients who have that valve.

    Returns P[len(test_idx), 4] with NaN where the test patient lacks that valve.
    """
    P = np.full((len(test_idx), 4), np.nan)
    for v in range(4):
        tr = np.array([i for i in train_idx if M[i, v]])
        te_has = M[test_idx, v]
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", random_state=seed)
        clf.fit(X[tr, v], y[tr].astype(int))
        if te_has.any():
            P[te_has, v] = clf.predict_proba(X[np.asarray(test_idx)[te_has], v])[:, 1]
    return P


def late_fusion(P, keep, how):
    """Combine valve-level probabilities over the kept valves. how: 'mean' or 'max'."""
    Pk = np.where(keep, P, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(Pk, 1) if how == "mean" else np.nanmax(Pk, 1)


# ---------------------------------------------------------------- attention fusion
class AttnFusion(nn.Module):
    """Shared encoder + valve embedding + masked attention pooling + classifier head."""

    def __init__(self, d, h=64, p=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p))
        self.vemb = nn.Embedding(4, h)
        self.att = nn.Linear(h, 1)
        self.head = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))

    def forward(self, x, m):                       # x (B,4,D), m (B,4) bool
        h = self.enc(x) + self.vemb.weight         # (B,4,h)
        a = self.att(torch.tanh(h)).squeeze(-1).masked_fill(~m, -1e9)
        w = torch.softmax(a, 1)
        return self.head((w.unsqueeze(-1) * h).sum(1)).squeeze(-1)


def attn_fit_predict(X, M, y, train_idx, test_idx, keeps, drop_p=0.3, seed=0,
                     epochs=60, lr=1e-3, wd=1e-2, batch=64):
    """Train on train_idx (labelled), predict test_idx under each keep-mask in `keeps`.

    keeps: dict condition_name -> bool array (len(test_idx), 4).
    drop_p: probability that each observed valve is randomly hidden during training
            (0 = no valve-dropout ablation). At least one valve always stays.
    Returns dict condition_name -> probabilities (len(test_idx),).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_idx = np.asarray(train_idx)
    test_idx = np.asarray(test_idx)

    # per-valve standardisation using training statistics; missing values -> 0 (the mean)
    mu = np.zeros((4, X.shape[2]))
    sd = np.ones((4, X.shape[2]))
    for v in range(4):
        rows = X[train_idx[M[train_idx, v]], v]
        if len(rows):
            mu[v] = np.nanmean(rows, 0)
            sd[v] = np.nanstd(rows, 0) + 1e-6
    mu = np.nan_to_num(mu)
    Xs = np.nan_to_num((X - mu[None]) / sd[None])
    Xt = torch.tensor(Xs, dtype=torch.float32)
    Mt = torch.tensor(M)

    model = AttnFusion(X.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ytr = torch.tensor(y[train_idx], dtype=torch.float32)
    pos_w = (1 - ytr.mean()) / ytr.mean()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            gi = train_idx[b]
            m = Mt[gi].clone()
            if drop_p > 0:
                hide = torch.tensor(rng.random(m.shape) < drop_p)
                m2 = m & ~hide
                empty = ~m2.any(1)
                if empty.any():                      # restore one random observed valve
                    r = torch.tensor(rng.random(m.shape)) * m
                    m2[empty, r[empty].argmax(1)] = True
                m = m2
            opt.zero_grad()
            loss = lossf(model(Xt[gi], m), ytr[b])
            loss.backward()
            opt.step()

    model.eval()
    out = {}
    with torch.no_grad():
        for name, keep in keeps.items():
            km = torch.tensor(np.asarray(keep) & M[test_idx])
            out[name] = torch.sigmoid(model(Xt[test_idx], km)).numpy()
    return out


def pooled_gbt_predict(Xp, y, train_idx, test_idx, seed):
    """Single gradient-boosted model on patient-level pooled features (used in the campaign shift test)."""
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
        class_weight="balanced", random_state=seed)
    clf.fit(Xp[train_idx], y[train_idx].astype(int))
    return clf.predict_proba(Xp[test_idx])[:, 1]
