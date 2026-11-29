"""Relabel-and-finetune unlearning baselines (audit B5): MIRROR IS a
relabel-then-warm-retrain unlearner whose relabel r_tilde=2f-r is PINNED by the
Horvitz-Thompson estimand. These baselines use the SAME warm-ALS machinery and
the SAME identified set S-hat, but replace the mirror relabel with the heuristic
targets from the relabel-unlearning literature, to test whether the estimand-
pinned relabel actually beats them:

  salun      -- caught ratings relabelled to RANDOM values (SalUn-style random relabel)
  badteacher -- caught ratings relabelled to a neutral 'incompetent teacher' output
                (the global mean mu; bad-teacher / incompetent-teacher distillation)
  npo        -- signed negative weight -a on caught, CLIPPED to keep the item Gram PD
                (NPO-style bounded negated loss; the non-negative-clipping remedy)
  scrub      -- SCRUB max-min: descend retained, ASCEND caught (push predictions away
                from the fitted rating), with the same PD clip as npo for stability

All fed the same S-hat, frozen caught users (freeze_mode='keep', bias channel),
same round/sweep budget as MIRROR. Returns a recovered BiasedMF."""
import numpy as np
import torch
from model import BiasedMF, train_als, rmse, DEV


def relabel_recover(pm, tu, ti, tr, is_id, rho_eff, lam, n_items, k, mode,
                    n_rounds=8, inner_iter=8, seed=0, val=None, val_tol=0.02, eps=1.0):
    ntot = pm.n_users
    frozen = np.unique(tu[is_id])
    a = (1.0 - rho_eff) / rho_eff
    tr = np.asarray(tr, dtype=np.float64)
    idx = np.where(is_id)[0]
    mu0 = pm.mu
    rmin, rmax = float(tr.min()), float(tr.max())
    rng = np.random.default_rng(seed)
    # zero the caught taste (bias channel), keep bu -- identical setup to deployed MIRROR
    tmp = BiasedMF(ntot, n_items, k, lam, mu0); tmp.load_flat(pm.flat().clone())
    fidx = torch.as_tensor(frozen, dtype=torch.long, device=DEV); tmp.P[fidx] = 0.0
    theta = tmp.flat().clone()
    w = np.ones(len(tu))
    # per-item PD clip for the signed modes: w_id >= (eps - lam - n_ret)/n_id keeps Gram PD
    if mode in ("npo", "scrub"):
        n_obs = np.bincount(ti, minlength=n_items).astype(np.float64)
        n_id = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
        lb = (eps - lam - (n_obs - n_id)) / np.maximum(n_id, 1e-9)
        wid = np.maximum(-a, lb)              # clipped negative weight, PD by construction
        w[is_id] = wid[ti[is_id]]
    m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(theta)
    base_vr = rmse(m, *val) if val is not None else None
    safe = theta.clone()
    for t in range(n_rounds):
        r_use = tr.copy()
        if mode == "salun":
            r_use[idx] = rng.uniform(rmin, rmax, size=len(idx))
        elif mode == "badteacher":
            r_use[idx] = mu0
        elif mode == "scrub":
            with torch.no_grad():
                f_t = m.predict(tu[idx], ti[idx]).cpu().numpy()
            r_use[idx] = f_t                  # target = current pred; negative weight => ascent
        # npo: keep original ratings, apply clipped negative weight (no relabel)
        m = BiasedMF(ntot, n_items, k, lam, mu0)
        train_als(m, tu, ti, r_use, np.random.default_rng(seed), n_iter=inner_iter,
                  warm_start=theta, w=w, frozen_users=frozen, freeze_mode="keep")
        theta = m.flat().clone()
        if val is not None and rmse(m, *val) > base_vr * (1.0 + val_tol):
            m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(safe); break
        safe = theta.clone()
    return m
