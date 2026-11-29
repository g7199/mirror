"""NeuMF (He et al. WWW'17) + MIRROR recovery -- the neural-generality demonstration.

MIRROR is a DATA transformation, not an ALS-specific edit: to recover ANY differentiable
pointwise recommender we (i) each round RE-FIT the caught fakes' user embeddings on
their original ratings under the current shared parameters (counterfactual live state),
(ii) replace each caught fake rating r by its mirror r_tilde = 2 f_t(u,i) - r at weight
a=(1-rho)/rho computed at that state, and (iii) warm fine-tune the native model on
retained+mirrored data with the caught rows held at the re-fit state, then re-reflect.
No Hessian, no closed form -- exactly the MF recipe with SGD in place of ALS.
Trains on explicit ratings with weighted MSE so the reflection identity holds verbatim.
"""
import numpy as np
import torch
import torch.nn as nn

from model import DEV


class NeuMF(nn.Module):
    def __init__(self, n_users, n_items, k=16, mlp=(64, 32, 16), mu=0.0):
        super().__init__()
        self.mu = mu
        self.gu = nn.Embedding(n_users, k); self.gi = nn.Embedding(n_items, k)      # GMF
        d = mlp[0] // 2
        self.mu_e = nn.Embedding(n_users, d); self.mi_e = nn.Embedding(n_items, d)  # MLP
        layers = []
        dims = list(mlp)
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(k + mlp[-1], 1)
        for m in [self.gu, self.gi, self.mu_e, self.mi_e]:
            nn.init.normal_(m.weight, std=0.01)

    def forward(self, u, i):
        g = self.gu(u) * self.gi(i)
        m = self.mlp(torch.cat([self.mu_e(u), self.mi_e(i)], -1))
        return self.mu + self.head(torch.cat([g, m], -1)).squeeze(-1)


def _fit(model, u, i, r, w=None, epochs=30, lr=3e-3, wd=1e-5, bs=4096, frozen_mask=None,
         seed=0, val=None):
    """Weighted-MSE SGD. frozen_mask (bool over users) freezes those user rows (fakes)."""
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    u = torch.as_tensor(u, dtype=torch.long, device=DEV); i = torch.as_tensor(i, dtype=torch.long, device=DEV)
    r = torch.as_tensor(r, dtype=torch.float32, device=DEV)
    w = torch.ones_like(r) if w is None else torch.as_tensor(w, dtype=torch.float32, device=DEV)
    fm = None if frozen_mask is None else torch.as_tensor(frozen_mask, dtype=torch.bool, device=DEV)
    n = len(u); best = (1e9, None)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(DEV)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            pred = model(u[idx], i[idx])
            loss = (w[idx] * (pred - r[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward()
            if fm is not None:                       # freeze caught-fake user embedding rows
                for emb in (model.gu, model.mu_e):
                    if emb.weight.grad is not None:
                        emb.weight.grad[fm] = 0.0
            opt.step()
        if val is not None:
            vr = _rmse(model, *val)
            if vr < best[0]:
                best = (vr, {k: v.detach().clone() for k, v in model.state_dict().items()})
    if val is not None and best[1] is not None:
        model.load_state_dict(best[1])
    return model


def _rmse(model, u, i, r):
    model.eval()
    with torch.no_grad():
        u = torch.as_tensor(u, dtype=torch.long, device=DEV); i = torch.as_tensor(i, dtype=torch.long, device=DEV)
        r = torch.as_tensor(r, dtype=torch.float32, device=DEV)
        v = float(torch.sqrt(torch.mean((model(u, i) - r) ** 2)))
    model.train()
    return v


def train_ncf(n_users, n_items, u, i, r, k, mu, epochs=30, seed=0, val=None):
    m = NeuMF(n_users, n_items, k, mu=mu).to(DEV)
    return _fit(m, u, i, r, epochs=epochs, seed=seed, val=val)


def mirror_recover_ncf(pm_model, n_users, n_items, tu, ti, tr, is_id, rho_eff, k, mu,
                       n_rounds=5, ft_epochs=4, lr=1e-3, seed=0, per_item_shrink=True, val=None,
                       score_stop=False, conv_tol=0.02):
    """MIRROR on NeuMF: identical recipe to the MF version, SGD fine-tuning per round."""
    import copy, time
    a = (1.0 - rho_eff) / rho_eff
    w = np.ones(len(tu), dtype=np.float64)
    if per_item_shrink:
        n_id_item = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
        ai = np.clip(a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
        w[is_id] = ai[ti[is_id]]
    else:
        w[is_id] = a
    frozen_mask = np.zeros(n_users, dtype=bool); frozen_mask[np.unique(tu[is_id])] = True
    idx_id = np.where(is_id)[0]
    m = copy.deepcopy(pm_model)
    tr = np.asarray(tr, np.float64)
    uu_id = torch.as_tensor(tu[idx_id], dtype=torch.long, device=DEV)
    ii_id = torch.as_tensor(ti[idx_id], dtype=torch.long, device=DEV)
    rr_id = torch.as_tensor(tr[idx_id], dtype=torch.float32, device=DEV)
    live_mask = torch.as_tensor(frozen_mask, dtype=torch.bool, device=DEV)
    t0 = time.time()
    prev_p = None
    for t in range(n_rounds):
        # counterfactual LIVE reflection point: re-fit the caught users' embedding
        # rows on their ORIGINAL ratings under the current shared parameters (the
        # same adaptation live/uncaught users get every pass), so the mirror force
        # stays exchangeable with the uncaught estimand at every round -- a frozen
        # reflection point lets the caught residual grow with the applied
        # correction (positive feedback) where caught mass rivals genuine mass.
        refit = torch.optim.Adam([m.gu.weight, m.mu_e.weight], lr=lr)
        m.train()
        for _ in range(ft_epochs):
            pred = m(uu_id, ii_id)
            loss = ((pred - rr_id) ** 2).mean()
            refit.zero_grad(); loss.backward()
            for emb in (m.gu, m.mu_e):      # touch ONLY the caught rows
                emb.weight.grad[~live_mask] = 0.0
            for p in (m.gi.weight, m.mi_e.weight, *m.mlp.parameters(), *m.head.parameters()):
                if p.grad is not None:
                    p.grad.zero_()
            refit.step()
        m.eval()
        with torch.no_grad():
            f_t = m(uu_id, ii_id).cpu().numpy()
        m.train()
        r_mir = tr.copy(); r_mir[idx_id] = 2.0 * f_t - tr[idx_id]
        _fit(m, tu, ti, r_mir, w=w, epochs=ft_epochs, lr=lr, frozen_mask=frozen_mask, seed=seed + t, val=None)
        # SAME stopping rule as the MF instance: stop once the caught rows'
        # predictions stop moving.
        if score_stop:
            with torch.no_grad():
                cur = m(uu_id, ii_id).detach()
            if prev_p is not None and float((cur - prev_p).abs().max()) < conv_tol:
                break
            prev_p = cur

    return m, time.time() - t0


def signed_recover_ncf(pm_model, n_users, n_items, tu, ti, tr, is_id, rho_eff, k, mu,
                       ft_epochs=20, lr=1e-3, per_item_shrink=True):
    """B1 ablation: signed-HT for NeuMF WITHOUT reflection -- put the negative weight
    -a_i directly on the caught interactions' squared-error loss. Unlike the sigmoid
    losses (BPR/BCE) whose signed force self-limits, the squared-error force a(f-r)
    GROWS unboundedly, so this should DIVERGE / overshoot (predictions leave the
    rating range), demonstrating reflection is NECESSARY for squared-error models
    even under SGD. Returns (model, secs, max_abs_pred)."""
    import copy, time
    a = (1.0 - rho_eff) / rho_eff
    w = np.ones(len(tu), dtype=np.float64)
    if per_item_shrink:
        n_id_item = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
        ai = np.clip(a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
        w[is_id] = -ai[ti[is_id]]                 # SIGNED negative weight, no reflection
    else:
        w[is_id] = -a
    frozen_mask = np.zeros(n_users, dtype=bool); frozen_mask[np.unique(tu[is_id])] = True
    m = copy.deepcopy(pm_model)
    t0 = time.time()
    _fit(m, tu, ti, np.asarray(tr, np.float64), w=w, epochs=ft_epochs, lr=lr,
         frozen_mask=frozen_mask, seed=0, val=None)
    with torch.no_grad():
        mp = float(m(torch.as_tensor(tu, dtype=torch.long, device=DEV),
                     torch.as_tensor(ti, dtype=torch.long, device=DEV)).abs().max())
    return m, time.time() - t0, mp

