"""NegGrad: gradient-ascent unlearning baseline (Graves et al. 2021; a standard
machine-unlearning baseline). Warm-start from the poisoned model and take a few
Adam steps that DESCEND the loss on the retained (genuine + unidentified) data and
ASCEND it on the identified fakes---pushing the model to 'forget' the identified
poison. Like retraining on cleaned data it only touches the identified fraction, so
under partial identification the unidentified remainder keeps the target promoted.
Unlike CURE it is iterative gradient descent (no closed form, no HT reweighting)."""
import time
import numpy as np
import torch

from model import BiasedMF, DEV, DT


def neggrad_recover(pm, tu, ti, tr, is_id, lam, n_items, k, epochs=40, lr=0.01,
                    alpha=1.0, val=None, seed=0):
    """Return a recovered BiasedMF. alpha scales the ascent term on identified fakes."""
    ntot = pm.n_users
    m = BiasedMF(ntot, n_items, k, lam, pm.mu)
    m.load_flat(pm.flat().clone())
    for p in (m.bu, m.bi, m.P, m.Q):
        p.requires_grad_(True)
    opt = torch.optim.Adam([m.bu, m.bi, m.P, m.Q], lr=lr)
    u = torch.as_tensor(tu, dtype=torch.long, device=DEV)
    i = torch.as_tensor(ti, dtype=torch.long, device=DEV)
    r = torch.as_tensor(tr, device=DEV, dtype=DT)
    idm = torch.as_tensor(is_id, device=DEV)
    t0 = time.time()
    for _ in range(epochs):
        opt.zero_grad()
        pred = m.mu + m.bu[u] + m.bi[i] + (m.P[u] * m.Q[i]).sum(-1)
        se = (pred - r) ** 2
        # descend on retained, ascend on identified fakes
        loss = se[~idm].mean() - alpha * se[idm].mean()
        reg = lam * 1e-4 * (m.bu.pow(2).sum() + m.bi.pow(2).sum() + m.P.pow(2).sum() + m.Q.pow(2).sum())
        (loss + reg).backward()
        opt.step()
    for p in (m.bu, m.bi, m.P, m.Q):
        p.requires_grad_(False)
    return m, time.time() - t0
