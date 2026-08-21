"""SSD (Selective Synaptic Dampening, Foster et al. AAAI 2024) and Potion (Schoepf et
al. 2024) ported to biased matrix factorization -- the retrain-free Fisher-dampening
family that, in corrective unlearning (Goel et al. TMLR 2024), removes poison from as
little as 10% of identified manipulations. This is the same-base-model head-to-head that
a reviewer will demand next to CURE / MIRROR.

Mechanism: diagonal Fisher importance of each parameter to the FORGET set S_hat vs the
FULL data D; dampen parameters disproportionately important to the forget set:
    if  I_S[j] > alpha * I_D[j]:   theta_j <- min(beta * I_D[j]/I_S[j], 1) * theta_j .
Potion = iterate this a few times (tolerant of partial identification rho<1).
"""
import numpy as np
import torch

from model import BiasedMF, DEV, DT


def _diag_fisher(model, u, i, r):
    """Per-parameter diagonal Fisher (sum of squared per-sample loss gradients) for the
    biased-MF loss l=(f-r)^2. Returns dict of tensors matching {bu,bi,P,Q}."""
    u = torch.as_tensor(u, dtype=torch.long, device=DEV)
    i = torch.as_tensor(i, dtype=torch.long, device=DEV)
    r = torch.as_tensor(r, device=DEV, dtype=DT)
    with torch.no_grad():
        e = model.mu + model.bu[u] + model.bi[i] + (model.P[u] * model.Q[i]).sum(-1) - r
        g2 = (2.0 * e) ** 2                                    # (m,)  squared bias-grad
        I_bu = torch.zeros_like(model.bu).index_add_(0, u, g2)
        I_bi = torch.zeros_like(model.bi).index_add_(0, i, g2)
        # factor grads: (dl/dp_u,d)^2 = 4 e^2 q_id^2 ; (dl/dq_i,d)^2 = 4 e^2 p_ud^2
        I_P = torch.zeros_like(model.P).index_add_(0, u, g2.unsqueeze(1) * (model.Q[i] ** 2))
        I_Q = torch.zeros_like(model.Q).index_add_(0, i, g2.unsqueeze(1) * (model.P[u] ** 2))
    return {"bu": I_bu, "bi": I_bi, "P": I_P, "Q": I_Q}


def ssd_recover(pm, tu, ti, tr, is_id, n_items, k, alpha=1.0, beta=1.0, n_steps=1):
    """SSD (n_steps=1) / Potion (n_steps>1) recovery. Dampens parameters important to the
    identified poison S_hat = (tu,ti,tr)[is_id]. Returns (recovered_model, seconds)."""
    import time
    t0 = time.time()
    m = BiasedMF(pm.n_users, n_items, k, pm.lam, pm.mu); m.load_flat(pm.flat().clone())
    su, si, sr = tu[is_id], ti[is_id], tr[is_id]
    for _ in range(n_steps):
        I_D = _diag_fisher(m, tu, ti, tr)
        I_S = _diag_fisher(m, su, si, sr)
        for name in ("bu", "bi", "P", "Q"):
            th = getattr(m, name); iS = I_S[name]; iD = I_D[name]
            sel = iS > alpha * iD                              # disproportionately-forget params
            factor = torch.clamp(beta * iD / iS.clamp(min=1e-12), max=1.0)
            th_new = torch.where(sel, factor * th, th)
            setattr(m, name, th_new)
    return m, time.time() - t0
