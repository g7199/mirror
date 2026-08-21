"""Debiased-neutralization recovery: clipped Horvitz-Thompson weights + detector.

Clipping makes the PD guarantee true *by construction*. With the zero-embedding
prior, an identified-poison interaction on item i perturbs only the bias-diagonal
(1,1) entry of that item's Gram. Requiring that entry stay >= eps after weighting,
   (n_obs_i - n_id_i) + w_id * n_id_i + lambda >= eps,
gives the per-item lower bound on the (negative) weight
   w_id,i >= (eps - lambda - (n_obs_i - n_id_i)) / n_id_i .
We set w_id,i = max( gamma*(1-1/rho), lower_bound_i ), so the debiased Gram stays
positive definite for every item regardless of how much poison concentrates on it.
"""
import numpy as np
import torch

from model import BiasedMF, train_als, rmse, DEV, DT, _solve_side


def cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, gamma, lam, n_items, k, n_iter,
                         val=None, tol=0.05, latent_rank=0, eps=1.0, seed=0):
    """Self-stabilizing recovery. The negative-weight extrapolation has variance
    (2-rho)^2 V_i that, on a very sparse and heavily-poisoned target, can make the
    warm-started weighted ALS overshoot (predictions leave the rating range). We
    guard utility: try the requested shrinkage gamma, and if the recovered model's
    validation RMSE exceeds the poisoned model's by more than `tol`, back gamma off
    geometrically toward 0 (less counteraction) until utility is restored. On the
    stable popularity-channel attacks the guard never triggers (gamma stays at rho);
    it only caps the pathological latent-leak regime. Returns (model, fclip, secs, gamma_used)."""
    import time as _t
    base_rmse = rmse(pm, *val) if val is not None else None
    g = gamma; t0 = _t.time()
    for _ in range(6):
        m, fclip, _sec = cure_recover(pm, tu, ti, tr, is_id, rho_eff, g, lam, n_items, k,
                                      n_iter, latent_rank=latent_rank, eps=eps, seed=seed)
        if val is None or base_rmse is None:
            break
        if rmse(m, *val) <= base_rmse * (1.0 + tol):
            break
        g = g * 0.5
        if g < 1e-3:
            g = 0.0
            m, fclip, _sec = cure_recover(pm, tu, ti, tr, is_id, rho_eff, g, lam, n_items, k,
                                          n_iter, latent_rank=latent_rank, eps=eps, seed=seed)
            break
    return m, fclip, _t.time() - t0, g


def ht_risk(model, tu, ti, tr, is_id, rho_eff, lam):
    """Horvitz-Thompson debiased empirical risk L_w (the objective MIRROR descends):
        L_w(theta) = sum_{non-caught} (f-r)^2 + (1 - 1/rho) sum_{caught} (f-r)^2 + lam||theta||^2.
    Pointwise-unbiased for the clean-data risk. Returned for the monotone-descent check."""
    with torch.no_grad():
        u = torch.as_tensor(tu, dtype=torch.long, device=DEV)
        i = torch.as_tensor(ti, dtype=torch.long, device=DEV)
        r = torch.as_tensor(tr, device=DEV, dtype=DT)
        res2 = (model.predict(u, i) - r) ** 2
        w = torch.ones(len(tu), device=DEV, dtype=DT)
        w[torch.as_tensor(is_id, device=DEV)] = 1.0 - 1.0 / rho_eff        # signed HT weight
        data = float((w * res2).sum())
        reg = lam * float((model.bu * model.bu).sum() + (model.bi * model.bi).sum()
                          + (model.P * model.P).sum() + (model.Q * model.Q).sum())
    return data + reg


def _shared_taste(P_fake, rank):
    """Project caught fakes' factor rows onto their top-`rank` SHARED subspace (mean +
    rank-r PCA). This keeps the coherent attack direction (a segment's common taste)
    and discards the per-fake noise (a bias attack has no shared taste -> projection
    collapses toward the mean, leaving the latent channel essentially untouched).
    rank<=0 -> zero (pure popularity channel); rank>=k -> identity (raw embeddings)."""
    if rank is None or rank >= P_fake.shape[1]:
        return P_fake
    if rank <= 0:
        return np.zeros_like(P_fake)
    mean = P_fake.mean(0, keepdims=True)
    C = P_fake - mean
    if C.shape[0] <= rank:
        return P_fake
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    Vr = Vt[:rank]
    return mean + (C @ Vr.T) @ Vr


def _score_test(m, tu, ti, tr, is_id, w_signed, w_pos, rho_eff, lam, n_items, k, alpha=1.0):
    """Statistical stopping test: per-item-block Newton decrement of the SIGNED
    HT-debiased objective, measured in the PSD mirror metric, against the
    Horvitz-Thompson sampling-noise floor.

        nu^2   = sum_i  g_i^T (G_i)^{-1} g_i ,   g_i = signed block gradient of L_w
        floor  = alpha * sum_i tr((G_i)^{-1} V_i),
        V_i    = ((1-rho)/rho^2) sum_{caught u~i} g_{u,i} g_{u,i}^T  (per-user plug-in)

    Editing past nu^2 <= floor fits detector noise, not poison: the floor grows as
    (1-rho)/rho^2, so the test stops earlier at low recall (automatic shrinkage).
    Returns (nu2, floor). Zero-embedding channel: caught fakes have phi = e1."""
    u = torch.as_tensor(tu, dtype=torch.long, device=DEV)
    i = torch.as_tensor(ti, dtype=torch.long, device=DEV)
    r = torch.as_tensor(tr, device=DEV, dtype=DT)
    idm = torch.as_tensor(is_id, device=DEV)
    d = k + 1
    with torch.no_grad():
        phi = torch.empty(len(tu), d, device=DEV, dtype=DT)
        phi[:, 0] = 1.0
        P = m.P[u].clone(); P[idm] = 0.0
        phi[:, 1:] = P
        bu = m.bu[u].clone(); bu[idm] = 0.0
        e = m.mu + bu + m.bi[i] + (P * m.Q[i]).sum(-1) - r          # residuals (zeroed fakes)
        ws = torch.as_tensor(w_signed, device=DEV, dtype=DT)
        wp = torch.as_tensor(w_pos, device=DEV, dtype=DT)
        # block gradient of L_w:  g_i = 2 sum w_signed phi e + 2 lam y_i
        g = torch.zeros(n_items, d, device=DEV, dtype=DT)
        g.index_add_(0, i, phi * (2.0 * ws * e).unsqueeze(1))
        y = torch.cat([m.bi.unsqueeze(1), m.Q], dim=1)
        g += 2.0 * lam * y
        # PSD mirror Gram G_i = sum w_pos phi phi^T + lam I
        G = torch.zeros(n_items, d, d, device=DEV, dtype=DT)
        G.index_add_(0, i, (phi * wp.unsqueeze(1)).unsqueeze(2) * phi.unsqueeze(1))
        G += lam * torch.eye(d, device=DEV, dtype=DT)
        # restrict to blocks touched by caught poison (elsewhere g ~ 0 at block optimum)
        has = torch.zeros(n_items, dtype=torch.bool, device=DEV)
        has[i[idm]] = True
        if not has.any():
            return 0.0, 0.0
        sol = torch.linalg.solve(G[has].double(), g[has].double().unsqueeze(2)).squeeze(2)
        nu2 = float((g[has].double() * sol).sum())
        # HT noise floor: V_i = c * 4 * (sum_caught e^2)_i * e1 e1^T, c=(1-rho)/rho^2
        c = (1.0 - rho_eff) / max(rho_eff ** 2, 1e-9)
        se2 = torch.zeros(n_items, device=DEV, dtype=DT)
        se2.index_add_(0, i[idm], (e[idm] ** 2))
        Ginv11 = torch.linalg.inv(G[has].double())[:, 0, 0]
        floor = float(alpha * c * 4.0 * (se2[has].double() * Ginv11).sum())
    return nu2, floor


def mirror_recover(pm, tu, ti, tr, is_id, rho_eff, lam, n_items, k, n_rounds=10,
                   inner_iter=8, mu=None, seed=0, val=None, val_tol=0.02,
                   per_item_shrink=False, freeze_mode="keep", latent_rank=None,
                   score_stop=False, conv_tol=0.02, alpha=1.0, return_trace=False,
                   reflect="live", w_id_override=None, rank_guard=None, n_gen=None,
                   val_rank_guard=None, a_cap=None, w_base=None, signed_mode=False):
    """MIRROR -- Majorize-Minimize Inverse-propensity Reflected Recovery.

    Delete each caught fake interaction and re-inject its MIRROR image -- the rating
    reflected through the COUNTERFACTUAL LIVE prediction, r_tilde = 2 f_t(u,i) - r,
    where f_t is evaluated with the caught user's block RE-FIT each round by the same
    ridge any live user gets, on its ORIGINAL ratings under the current items
    (reflect="live", the default) -- at inverse-propensity weight a = (1-rho)/rho,
    then warm-start ordinary ALS and re-reflect. Each round is an exact MM step on
    the Horvitz-Thompson-debiased risk L_w AT THAT ROUND'S SURROGATE STATE: the
    concave caught term -a (f-r)^2 is tangent-majorized by the convex
    a (f - r_tilde)^2 (item block (G0 + a M) y_{t+1} = RHS_signed + 2 a M y_t, whose
    fixed point solves the signed-HT normal equation (G0 - a M) y = RHS_signed at the
    surrogate state). Therefore

      * every ALS block Gram uses only POSITIVE weights (1 retained, a caught) => PSD
        by construction: no count clip, no spectral clip;
      * L_w decreases within each round at the round's surrogate state (per-round MM
        descent; across rounds the surrogate is re-solved -- see Prop cancel/fixed);
      * the live re-fit keeps the mirror force exchangeable with the LIVE uncaught
        estimand at every iterate (a reflection point frozen at theta_hat is
        exchangeable only at t=0 and runs away where caught mass rivals genuine item
        mass, e.g. AUSH's concentrated selected items -- reflect="frozen" keeps that
        legacy behavior for ablation).

    Where the caught-poison mass dominates (low rho / heavily-poisoned target) the
    signed system is indefinite and L_w is unbounded below; the per-round map then
    expands (factor in (1,2), never a single-solve blow-up). We stop this the elegant
    way -- EARLY STOPPING on held-out risk: return the round with the lowest validation
    RMSE. This is a standard, principled stop that both caps over-removal and rules out
    the RMSE spikes CURE needed its gamma-backoff guard for. With val=None all n_rounds
    run and the last iterate is returned (used to exhibit the signed-HT fixed point).

    rho=1 => a=0 => exact warm retrain on the non-caught set (certified clean case).
    Returns (recovered_model, elapsed_seconds, rounds_used[, risk_trace])."""
    import time
    ntot = pm.n_users
    frozen = np.unique(tu[is_id])                      # caught fake user ids
    # live + latent_rank=None = WHOLE-PARAMETER live variant: the re-fit taste
    # enters the solve feature too (latent-channel correction; Q3 ablation).
    full_taste = (reflect == "live" and latent_rank is None)
    if full_taste:
        latent_rank = k                                # no projection; refit replaces it
    a = (1.0 - rho_eff) / rho_eff                      # inverse-propensity weight (>=0)
    if a_cap is not None:
        a = min(a, float(a_cap))                        # bounded HT: cap extrapolation for stability under unknown recall
    w = np.ones(len(tu)) if w_base is None else np.asarray(w_base, dtype=np.float64).copy()
    if w_id_override is not None:
        # externally supplied per-interaction mirror weights (estimator ablations)
        w[is_id] = np.asarray(w_id_override, dtype=np.float64)[is_id]
    elif per_item_shrink:
        # per-item MSE-optimal shrinkage a_i = a*(n_id,i - rho)/(n_id,i + 1 - rho):
        # items with FEW identified fakes (uncertain / sparse) get a smaller mirror
        # weight, so the (1/rho) extrapolation injects less noise into their block.
        n_id_item = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
        ai = a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9)
        ai = np.clip(ai, 0.0, a)
        w[is_id] = ai[ti[is_id]]
    else:
        w[is_id] = a
    theta = pm.flat().clone()
    mu0 = pm.mu if mu is None else mu
    P_hat = None
    if latent_rank is not None:
        # freeze caught fakes at their SHARED low-rank taste (signal), not raw p_u (noise).
        # Keep their POISONED taste P_hat separately: the reflection point must be the
        # model's TRUE prediction (incl. the fake's latent fit), even though the solve
        # feature is the projected taste -- reflecting through the projected-taste
        # prediction biases every mirror target by the discarded latent fit and, on
        # attacks whose fit is latent-heavy (e.g. AUSH's concentrated selected items),
        # diverges the popularity channel.
        tmp = BiasedMF(ntot, n_items, k, lam, mu0); tmp.load_flat(theta)
        fidx = torch.as_tensor(frozen, dtype=torch.long, device=DEV)
        P_hat = pm.P.clone()
        Pf_lr = _shared_taste(tmp.P[fidx].cpu().numpy(), latent_rank)
        tmp.P[fidx] = torch.as_tensor(Pf_lr, device=DEV, dtype=DT)
        theta = tmp.flat().clone()
        P_res = P_hat - tmp.P                    # discarded taste (nonzero on frozen rows)
    tr = np.asarray(tr, dtype=np.float64)
    idx_id = np.where(is_id)[0]
    uu_id = torch.as_tensor(tu[idx_id], dtype=torch.long, device=DEV)
    ii_id = torch.as_tensor(ti[idx_id], dtype=torch.long, device=DEV)
    r_id_dev = torch.as_tensor(tr[idx_id], device=DEV, dtype=DT)
    trace = []
    t0 = time.time()
    m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(theta)
    base_vr = rmse(m, *val) if val is not None else None
    # ranking-level guard: watch top-K lists vs the STARTING model on sampled genuine
    # users (no gold needed); a collapse in Jaccard-to-start means the correction is
    # rewriting recommendations wholesale -> revert. Detects the list-destruction mode
    # aggregate RMSE cannot see.
    vr_users = vr_items = vr_seen_counts = vr_start = None
    if val_rank_guard is not None and val is not None and n_gen is not None:
        _vu, _vi = np.asarray(val[0]), np.asarray(val[1])
        _keep = _vu < n_gen
        _vu, _vi = _vu[_keep], _vi[_keep]
        _rngv = np.random.default_rng(54321)
        _sel = _rngv.choice(len(_vu), size=min(400, len(_vu)), replace=False)
        vr_users, vr_items = _vu[_sel], _vi[_sel]
        _cnt = np.zeros(int(tu.max()) + 1, dtype=np.int64)
        for _u in tu.tolist():
            _cnt[_u] += 1
        vr_seen_counts = _cnt[vr_users]
        vr_start = _val_rank_frac(m, vr_users, vr_items, vr_seen_counts, n_items)
    rg_users = rg_seen = rg_start = None
    if rank_guard is not None and n_gen is not None:
        _rng_g = np.random.default_rng(12345)
        rg_users = _rng_g.choice(n_gen, size=min(400, n_gen), replace=False)
        rg_seen = {}
        for _u, _i in zip(tu.tolist(), ti.tolist()):
            if _u in rg_seen: rg_seen[_u].add(_i)
            elif _u < n_gen: rg_seen[_u] = {_i}
        rg_start = _topk_lists(m, rg_users, rg_seen, n_items)
    safe_theta = theta.clone(); rounds_used = 0
    for t in range(n_rounds):
        if reflect == "live":
            # COUNTERFACTUAL LIVE reflection point. The estimand -- the uncaught
            # fakes' contribution to each item block -- is evaluated at their LIVE
            # (re-fit) user factors: uncaught users re-solve their block every ALS
            # pass and thereby shield part of their residual. A reflection point
            # frozen at theta_hat is only exchangeable with that estimand at t=0;
            # afterwards the frozen residual grows with the applied correction
            # (positive feedback) while the live one stays bounded, so the mirror
            # over-corrects exactly where caught mass rivals genuine mass (e.g.
            # AUSH's concentrated selected items). Re-fitting each caught user's
            # block by the SAME ridge on its ORIGINAL ratings under the current
            # item factors restores exchangeability at every iterate, so the
            # mirror term cancels the uncaught term identically in expectation.
            with torch.no_grad():
                resid_c = r_id_dev - mu0 - m.bi[ii_id]
                bu_fit, P_fit = _solve_side(ntot, k, lam, uu_id, ii_id, resid_c,
                                            m.bi, m.Q, None)
                m.bu[fidx] = bu_fit[fidx]
                if full_taste:
                    m.P[fidx] = P_fit[fidx]     # whole-parameter: refit taste in the solve
                else:
                    P_res[fidx] = P_fit[fidx]   # live taste enters the reflection only;
                theta = m.flat().clone()        # the solve feature stays bias-channel
        # mirror targets from the CURRENT iterate: r_tilde = 2 f_t - r on caught edges
        f_t = m.predict(tu[idx_id], ti[idx_id]).detach().cpu().numpy()
        if P_hat is not None:
            # reflect through the TRUE prediction: add back the discarded latent fit
            # p_res . q_i^{(t)}; the solve then sees target r_mir with the projected
            # feature, i.e. the exact bias-channel reflection (see note above).
            with torch.no_grad():
                latdot = (P_res[uu_id] * m.Q[ii_id]).sum(-1).cpu().numpy()
            f_t = f_t + latdot
            r_mir = tr.copy()
            r_mir[idx_id] = 2.0 * f_t - tr[idx_id] - latdot
        else:
            r_mir = tr.copy()
            r_mir[idx_id] = 2.0 * f_t - tr[idx_id]
        # mu is held fixed at the deployed model's offset (== base mean): rankings are
        # mu-invariant, and a fixed mu makes L_w a fixed objective so MM descent is
        # exactly monotone and the PD fixed point equals the signed-HT solve.
        if signed_mode:
            # MATCHED SIGNED CONTROL: identical machinery (live re-fit, a_i, mu,
            # guard, rounds); the caught term enters as -a_i on the ORIGINAL
            # rating (no reflection), with the minimal PSD floor in the solve.
            r_mir = tr.copy()
            w_signed = w.copy(); w_signed[idx_id] = -w[idx_id]
        m = BiasedMF(ntot, n_items, k, lam, mu0)
        train_als(m, tu, ti, r_mir, np.random.default_rng(seed), n_iter=inner_iter,
                  warm_start=theta, w=(w_signed if signed_mode else w),
                  frozen_users=frozen, freeze_mode=freeze_mode, psd_floor=signed_mode)
        theta = m.flat().clone()
        if return_trace:
            trace.append(ht_risk(m, tu, ti, tr, is_id, rho_eff, lam))
        # degradation guard: in the indefinite (unbounded-below) regime the iteration
        # over-removes; halt and revert to the last safe iterate if held-out RMSE spikes.
        if val is not None and rmse(m, *val) > base_vr * (1.0 + val_tol):
            m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(safe_theta)
            break
        if vr_start is not None:
            _vr_now = _val_rank_frac(m, vr_users, vr_items, vr_seen_counts, n_items)
            if _vr_now - vr_start > val_rank_guard:
                m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(safe_theta)
                break
        if rg_start is not None:
            _cur = _topk_lists(m, rg_users, rg_seen, n_items)
            _jac = float(np.mean([len(_cur[i] & rg_start[i]) / max(len(_cur[i] | rg_start[i]), 1)
                                  for i in range(len(rg_start))]))
            if _jac < rank_guard:
                m = BiasedMF(ntot, n_items, k, lam, mu0); m.load_flat(safe_theta)
                break
        safe_theta = theta.clone(); rounds_used = t + 1
        # convergence stop: in the PD regime the iteration contracts to the signed-HT
        # fixed point (Prop.), so once the mirror targets stop moving the rounds are
        # done -- T is determined automatically. (A Newton-decrement score test is
        # vacuous here: exact block solves null the realized gradient each round while
        # the caught-poison residuals permanently inflate its plug-in noise floor.)
        if score_stop:
            f_new = m.predict(tu[idx_id], ti[idx_id]).detach().cpu().numpy()
            if P_hat is not None:   # compare full reflection predictions like-for-like
                with torch.no_grad():
                    f_new = f_new + (P_res[uu_id] * m.Q[ii_id]).sum(-1).cpu().numpy()
            if t > 0 and np.max(np.abs(f_new - f_t)) < conv_tol:
                break
    secs = time.time() - t0
    return (m, secs, rounds_used, trace) if return_trace else (m, secs, rounds_used)


def cure_recover(pm, tu, ti, tr, is_id, rho_eff, gamma, lam, n_items, k, n_iter,
                 latent_rank=0, eps=1.0, seed=0):
    """Unified CURE recovery. latent_rank=0 -> bias/popularity channel only
    (zero-embedding surrogate, bias-diagonal clip). latent_rank>=1 -> also neutralize
    the latent channel via a rank-r surrogate of the identified fakes' shared taste
    subspace (spectral clip for full-Gram PD). gamma=rho_eff = shrinkage.
    Returns (recovered_model, frac_items_clipped, elapsed_seconds)."""
    import time
    ntot = pm.n_users
    frozen = np.unique(tu[is_id])
    if latent_rank <= 0:
        w, fclip = clipped_weights(tu, ti, is_id, rho_eff, gamma, lam, n_items, eps)
        warm = pm.flat().clone()
        freeze_mode = "zero"
    else:
        P_edge = pm.P[torch.as_tensor(tu, dtype=torch.long, device=DEV)].cpu().numpy()
        Pe = _lowrank_surrogate(P_edge, is_id, tu, latent_rank)
        w, fclip = spectral_clipped_weights(tu, ti, is_id, None, Pe, None, rho_eff, gamma,
                                            lam, n_items, k, eps)
        wm = BiasedMF(ntot, n_items, k, lam, pm.mu); wm.load_flat(pm.flat().clone())
        for uu in frozen:
            e = np.where((tu == uu) & is_id)[0]
            if len(e):
                wm.P[uu] = torch.as_tensor(Pe[e[0]], device=DEV, dtype=DT)
        warm = wm.flat()
        freeze_mode = "keep"
    mu_w = float((w * tr).sum() / w.sum())
    m = BiasedMF(ntot, n_items, k, lam, mu_w)
    t0 = time.time()
    train_als(m, tu, ti, tr, np.random.default_rng(seed), n_iter=n_iter,
              warm_start=warm, w=w, frozen_users=frozen, freeze_mode=freeze_mode)
    return m, fclip, time.time() - t0


def _lowrank_surrogate(P_edge, is_id, id_users_edge, rank):
    Pe = P_edge.copy()
    uid, first = np.unique(id_users_edge[is_id], return_index=True)
    Pu = P_edge[is_id][first]
    if rank >= Pu.shape[1] or len(uid) <= rank:
        return Pe
    mean = Pu.mean(0, keepdims=True)
    C = Pu - mean
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    Vr = Vt[:rank]
    Pu_lr = mean + (C @ Vr.T) @ Vr
    umap = {int(u): j for j, u in enumerate(uid)}
    for e in np.where(is_id)[0]:
        Pe[e] = Pu_lr[umap[int(id_users_edge[e])]]
    return Pe


def clipped_weights(tu, ti, is_id, rho_eff, gamma, lam, n_items, eps=1.0):
    """Bias-channel clip (zero-embedding surrogate): identified poison perturbs only
    the item bias-diagonal, so keeping it >= eps suffices for PD."""
    raw = gamma * (1.0 - 1.0 / rho_eff)              # unclipped (negative) weight
    n_obs = np.bincount(ti, minlength=n_items).astype(np.float64)
    n_id = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.where(n_id > 0, (eps - lam - (n_obs - n_id)) / np.maximum(n_id, 1e-9), raw)
    w_item = np.maximum(raw, lower)                  # clip toward stability (less negative)
    w = np.ones(len(tu))
    w[is_id] = w_item[ti[is_id]]
    n_clipped = int(np.sum((n_id > 0) & (lower > raw)))
    return w, (n_clipped / max(int(np.sum(n_id > 0)), 1))


def min_block_eigenvalue(pm, tu, ti, is_id, w, lam, n_items, k):
    """Direct PD certificate for the deployed recovery: form each item block
    A_i + lam I (zero-embedding surrogate: identified fakes contribute w * e1 e1^T,
    everyone else phi phi^T with phi=[1; p_u]) under the actual weights w, and return
    the minimum eigenvalue over all items that carry an identified-fake edge. This is
    exact (not the conservative Weyl bound of the Lemma); a positive value certifies
    every block solve is positive-definite. Used to verify stability post-recovery."""
    u = torch.as_tensor(tu, dtype=torch.long, device=DEV)
    i = torch.as_tensor(ti, dtype=torch.long, device=DEV)
    wt = torch.as_tensor(w, device=DEV, dtype=DT)
    d = k + 1
    phi = torch.empty(len(tu), d, device=DEV, dtype=DT)
    phi[:, 0] = 1.0
    P = pm.P[u].clone()
    P[torch.as_tensor(is_id, device=DEV)] = 0.0        # zero-embedding on identified fakes
    phi[:, 1:] = P
    A = torch.zeros(n_items, d, d, device=DEV, dtype=DT)
    A.index_add_(0, i, (phi * wt.unsqueeze(1)).unsqueeze(2) * phi.unsqueeze(1))
    A += lam * torch.eye(d, device=DEV, dtype=DT)
    has_id = torch.zeros(n_items, dtype=torch.bool, device=DEV)
    has_id[i[torch.as_tensor(is_id, device=DEV)]] = True
    if not has_id.any():
        return float("inf")
    return float(torch.linalg.eigvalsh(A[has_id].double()).min())


def spectral_clipped_weights(tu, ti, is_id, P_frozen_bu, P_frozen_P, id_user_of, rho_eff,
                             gamma, lam, n_items, k, eps=1.0):
    """Full-channel clip (keep-embedding): identified poison contributes a full rank-1
    term phi phi^T (phi=[1;p_u]) to each item Gram, so we require
       lambda_min(A_i + lam I) >= eps.
    Since lambda_min(G_i^pos) >= lam and w_id<0, a sufficient per-item clip is
       w_id,i >= (eps - lam) / lambda_max(M_i^id),   M_i^id = sum_{id fake u ~ i} phi_u phi_u^T.
    The identified fakes are FROZEN, so M_i^id (hence lambda_max) is constant across sweeps
    and precomputable. Returns (weights, frac_items_clipped).

    P_frozen_bu[e], P_frozen_P[e]: bias/factor of the identified-fake user on edge e
    (only used where is_id[e]); id rows are gathered from these arrays.
    """
    raw = gamma * (1.0 - 1.0 / rho_eff)
    d = k + 1
    idx = np.where(is_id)[0]
    items_id = ti[idx]
    # phi for each identified-poison interaction: [1; p_u]
    phi = np.empty((len(idx), d))
    phi[:, 0] = 1.0
    phi[:, 1:] = P_frozen_P[idx]
    phi_t = torch.as_tensor(phi)
    outer = phi_t.unsqueeze(2) * phi_t.unsqueeze(1)         # (m,d,d)
    M = torch.zeros(n_items, d, d)
    M.index_add_(0, torch.as_tensor(items_id, dtype=torch.long), outer)
    has_id = torch.zeros(n_items, dtype=torch.bool)
    has_id[torch.as_tensor(items_id, dtype=torch.long)] = True
    lam_max = torch.zeros(n_items)
    if has_id.any():
        ev = torch.linalg.eigvalsh(M[has_id])              # ascending; last = max
        lam_max[has_id] = ev[:, -1].clamp(min=1e-9)
    lam_max_np = lam_max.numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.where(lam_max_np > 0, (eps - lam) / np.maximum(lam_max_np, 1e-9), raw)
    w_item = np.maximum(raw, lower)
    w = np.ones(len(tu))
    w[is_id] = w_item[items_id]
    frac = int(np.sum((lam_max_np > 0) & (lower > raw))) / max(int(has_id.sum()), 1)
    return w, frac


# ---------------------------------------------------------------------------
# Detectors (imperfect identification for realism experiments)
# ---------------------------------------------------------------------------
def rdma_scores(n_users, train_u, train_i, train_r, n_items):
    """Rating Deviation from Mean Agreement per user -- a classic unsupervised shilling
    signal. Shilling profiles rate unpopular targets extremely, giving high RDMA."""
    item_sum = np.bincount(train_i, weights=train_r, minlength=n_items)
    item_cnt = np.bincount(train_i, minlength=n_items).astype(np.float64)
    item_mean = np.where(item_cnt > 0, item_sum / np.maximum(item_cnt, 1), train_r.mean())
    dev = np.abs(train_r - item_mean[train_i]) / np.maximum(np.log1p(item_cnt[train_i]), 1.0)
    s = np.bincount(train_u, weights=dev, minlength=n_users)
    c = np.bincount(train_u, minlength=n_users).astype(np.float64)
    return s / np.maximum(c, 1)


def score_based_identification(rng, n_users_total, n_genuine, fake_ids, train_u, train_i,
                               train_r, n_items, budget):
    """A realistic detector: flag the `budget` highest-RDMA users. Returns the identified
    set (may include genuine users = false positives) and the achieved recall over fakes."""
    scores = rdma_scores(n_users_total, train_u, train_i, train_r, n_items)
    scores = scores + rng.normal(0, 1e-6, size=scores.shape)  # tie-break
    flagged = set(np.argsort(-scores)[:budget].tolist())
    fake_set = set(int(x) for x in fake_ids)
    tp = len(flagged & fake_set)
    recall = tp / max(len(fake_set), 1)
    precision = tp / max(len(flagged), 1)
    return flagged, recall, precision


def estimate_rho_precision(train_u, train_i, train_r, n_items, n_users, budget, seed=0):
    """Estimate detector recall rho_hat and precision_hat WITHOUT the ground-truth
    fake set (audit B2: the deployed method must not use oracle recall). Fit a
    2-component mixture (genuine / fake) to the RDMA anomaly-score distribution by
    EM on log-scores; the high-mean component is 'fake'. Then, over the `budget`
    highest-scored (flagged) users:
        precision_hat = mean posterior P(fake | score) on the flagged set,
        rho_hat       = (expected fakes in flagged) / (expected total fakes).
    Returns (rho_hat, precision_hat) from data alone."""
    import numpy as _np
    s = rdma_scores(n_users, train_u, train_i, train_r, n_items)
    x = _np.log1p(_np.maximum(s, 0.0))
    x = x[_np.isfinite(x)]
    rng = _np.random.default_rng(seed)
    # 2-component 1-D Gaussian mixture via EM (fake = higher-mean component)
    lo, hi = _np.quantile(x, [0.5, 0.98])
    mu = _np.array([_np.quantile(x, 0.4), hi]); var = _np.array([x.var() + 1e-6] * 2)
    w = _np.array([0.9, 0.1])
    for _ in range(100):
        p = _np.stack([w[k] * _np.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / _np.sqrt(2 * _np.pi * var[k])
                       for k in range(2)], 1)
        p = p / _np.maximum(p.sum(1, keepdims=True), 1e-12)
        Nk = p.sum(0) + 1e-9
        mu_new = (p * x[:, None]).sum(0) / Nk
        var_new = _np.maximum((p * (x[:, None] - mu_new) ** 2).sum(0) / Nk, 1e-4)
        w_new = Nk / len(x)
        if _np.max(_np.abs(mu_new - mu)) < 1e-6:
            mu, var, w = mu_new, var_new, w_new; break
        mu, var, w = mu_new, var_new, w_new
    fk = int(_np.argmax(mu))                                   # fake component index
    post_fake = (w[fk] * _np.exp(-0.5 * (x - mu[fk]) ** 2 / var[fk]) / _np.sqrt(2 * _np.pi * var[fk]))
    denom = sum(w[k] * _np.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / _np.sqrt(2 * _np.pi * var[k]) for k in range(2))
    post_fake = post_fake / _np.maximum(denom, 1e-12)          # P(fake | score) per user
    order = _np.argsort(-s)
    flagged_idx = order[:budget]
    exp_fakes_flagged = post_fake[flagged_idx].sum()
    exp_total_fakes = post_fake.sum()
    precision_hat = float(_np.clip(exp_fakes_flagged / max(budget, 1), 1e-3, 1.0))
    rho_hat = float(_np.clip(exp_fakes_flagged / max(exp_total_fakes, 1e-9), 1e-3, 1.0))
    return rho_hat, precision_hat


def estimate_propensities(train_u, train_i, train_r, n_items, n_users, budget, seed=0):
    """Same unsupervised EM as estimate_rho_precision, but ALSO returns the per-user
    posterior P(fake | RDMA score) -- the ingredient for posterior-tilted Hajek
    weighting (false positives get small posteriors, hence small mirror weights)."""
    import numpy as _np
    s = rdma_scores(n_users, train_u, train_i, train_r, n_items)
    x = _np.log1p(_np.maximum(s, 0.0))
    lo, hi = _np.quantile(x, [0.5, 0.98])
    mu = _np.array([_np.quantile(x, 0.4), hi]); var = _np.array([x.var() + 1e-6] * 2)
    w = _np.array([0.9, 0.1])
    for _ in range(100):
        p = _np.stack([w[k] * _np.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / _np.sqrt(2 * _np.pi * var[k])
                       for k in range(2)], 1)
        p = p / _np.maximum(p.sum(1, keepdims=True), 1e-12)
        Nk = p.sum(0) + 1e-9
        mu_new = (p * x[:, None]).sum(0) / Nk
        var_new = _np.maximum((p * (x[:, None] - mu_new) ** 2).sum(0) / Nk, 1e-4)
        w_new = Nk / len(x)
        if _np.max(_np.abs(mu_new - mu)) < 1e-6:
            mu, var, w = mu_new, var_new, w_new; break
        mu, var, w = mu_new, var_new, w_new
    fk = int(_np.argmax(mu))
    post = (w[fk] * _np.exp(-0.5 * (x - mu[fk]) ** 2 / var[fk]) / _np.sqrt(2 * _np.pi * var[fk]))
    den = sum(w[k] * _np.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / _np.sqrt(2 * _np.pi * var[k]) for k in range(2))
    post = post / _np.maximum(den, 1e-12)
    order = _np.argsort(-s)
    flagged_idx = order[:budget]
    exp_f = post[flagged_idx].sum(); exp_t = post.sum()
    rho_hat = float(_np.clip(exp_f / max(exp_t, 1e-9), 1e-3, 1.0))
    prec_hat = float(_np.clip(exp_f / max(budget, 1), 1e-3, 1.0))
    return rho_hat, prec_hat, post, flagged_idx

def _topk_lists(model, users, seen_by_user, n_items, K=10):
    """Top-K index sets for the given users, seen items masked (rank-guard helper)."""
    with torch.no_grad():
        sc = model.mu + model.bu[users, None] + model.bi[None, :] + model.P[users] @ model.Q.T
    out = []
    for j, u in enumerate(users):
        row = sc[j].clone()
        seen = seen_by_user.get(int(u))
        if seen:
            row[torch.tensor(list(seen), dtype=torch.long, device=row.device)] = -float("inf")
        out.append(set(torch.topk(row, K).indices.tolist()))
    return out

def _val_rank_frac(model, users, items, seen_counts, n_items):
    """Mean rank-fraction of each user's held-out validation item (clean-side rail
    signal): destruction of genuine taste pushes these down; removing one attacked
    target barely moves them."""
    with torch.no_grad():
        sc = model.mu + model.bu[users, None] + model.bi[None, :] + model.P[users] @ model.Q.T
        tv = sc[torch.arange(len(users)), torch.as_tensor(items, dtype=torch.long, device=sc.device)]
        greater = (sc > tv[:, None]).sum(1).double()
    ncand = np.maximum(n_items - seen_counts, 1)
    return float((greater.cpu().numpy() / ncand).mean())


def mirror_xf(pm, tu, ti, tr, is_id, rho_eff, lam, n_items, k, seed=0,
              n_rounds=8, inner_iter=8, mu=None, val=None, val_tol=0.02):
    """MIRROR-XF: cross-fitted reflection (the sample-split construction).

    Folds are assigned to ALL users PRE-detection (hash of user id, seed-free).
    The nuisance state eta_{-k} for fold k is a full deployed-MIRROR run that
    (i) mirrors only the OTHER fold's caught interactions and (ii) leaves every
    fold-k profile in place RAW -- i.e. fold-k records are processed invariantly
    to their catch indicators, so eta_{-k} is measurable w.r.t. the profiles and
    the detection labels OUTSIDE fold k. Within a pre-fixed fold, a uniform
    rho-catch restricted to that fold is still a uniform rho-catch, so the
    inverse-propensity weight is unchanged.

    Final model: ONE ordinary weighted warm training in which every caught
    (u,i) carries the mirror target computed at its OWN fold's nuisance state
    (live re-fit of u's block under eta_{-k(u)}'s items), at weight a_i; caught
    user blocks are held at their nuisance re-fit. The correction force of this
    solve is conditionally design-unbiased for the uncaught force POINTWISE in
    theta (fold-k indicators are independent of eta_{-k}); the returned model is
    the solution of this realized positive-weight cross-fitted system."""
    import numpy as _np
    ntot = pm.n_users
    users = _np.arange(ntot)
    foldA_user = (users % 2 == 0)                       # pre-detection, id-parity fold
    idA = is_id & foldA_user[tu]
    idB = is_id & ~foldA_user[tu]
    # nuisance states: deployed MIRROR with only the other fold's catches marked.
    # A single fold's catches are a uniform (rho/2)-sample of ALL fakes, so the
    # nuisance run uses rho_eff/2 -- its mirrors stand in for the WHOLE uncaught
    # force and the nuisance state sits at (approximately) the corrected level,
    # while remaining measurable w.r.t. the opposite fold's labels only.
    etaB, _, _ = mirror_recover(pm, tu, ti, tr, idB, rho_eff / 2.0, lam, n_items, k,
                                n_rounds=n_rounds, inner_iter=inner_iter, seed=seed,
                                val=val, val_tol=val_tol, per_item_shrink=True,
                                latent_rank=0, score_stop=True)   # for fold A
    etaA, _, _ = mirror_recover(pm, tu, ti, tr, idA, rho_eff / 2.0, lam, n_items, k,
                                n_rounds=n_rounds, inner_iter=inner_iter, seed=seed,
                                val=val, val_tol=val_tol, per_item_shrink=True,
                                latent_rank=0, score_stop=True)   # for fold B
    # cross-fitted mirror targets: fold-k users reflected at eta_{-k}'s live re-fit
    r_mir = tr.copy()
    a = (1.0 - rho_eff) / rho_eff
    n_id_item = _np.bincount(ti[is_id], minlength=n_items).astype(_np.float64)
    ai = _np.clip(a * (n_id_item - rho_eff) / _np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
    w = _np.ones(len(tu)); w[is_id] = ai[ti[is_id]]
    final = BiasedMF(ntot, n_items, k, lam, pm.mu if mu is None else mu)
    final.load_flat(pm.flat().clone())
    frozen_all = _np.unique(tu[is_id])
    for eta, sel in [(etaB, idA), (etaA, idB)]:
        if not sel.any():
            continue
        uu = torch.as_tensor(tu[sel], dtype=torch.long, device=DEV)
        ii = torch.as_tensor(ti[sel], dtype=torch.long, device=DEV)
        rr = torch.as_tensor(_np.asarray(tr[sel], dtype=_np.float64), device=DEV, dtype=DT)
        with torch.no_grad():
            # live re-fit of the fold's caught users under eta's items
            resid = rr - eta.mu - eta.bi[ii]
            bu_fit, P_fit = _solve_side(ntot, k, lam, uu, ii, resid, eta.bi, eta.Q, None)
            f = eta.mu + bu_fit[uu] + eta.bi[ii] + (P_fit[uu] * eta.Q[ii]).sum(-1)
            r_mir[sel] = (2.0 * f - rr).cpu().numpy()
            # final solve keeps the caught blocks at their nuisance re-fit
            fidx = torch.unique(uu)
            final.bu[fidx] = bu_fit[fidx]
            final.P[fidx] = P_fit[fidx]
    train_als(final, tu, ti, r_mir, _np.random.default_rng(seed), n_iter=inner_iter * 2,
              warm_start=final.flat().clone(), w=w, frozen_users=frozen_all,
              freeze_mode="keep")
    return final
