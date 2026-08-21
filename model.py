"""Biased matrix factorization trained by exact ALS (closed-form ridge blocks).

Objective (mu fixed to global train mean; theta = {b_u, b_i, P, Q}):

    L(theta) = sum_{(u,i) in D} ( mu + b_u + b_i + <p_u,q_i> - r_ui )^2
               + lam * ( ||b_u||^2 + ||b_i||^2 + ||P||_F^2 + ||Q||_F^2 )

ALS alternately solves each user block x_u=[b_u;p_u] and item block y_i=[b_i;q_i]
as ridge regressions, which are the exact block minimizers, so at convergence
the full gradient of L vanishes (a genuine stationary point) — a precondition
for the influence-function analysis in influence.py.
"""

import os
import numpy as np
import torch

# Device / dtype: default CPU float64 (exact stationary point for influence functions).
# Set CURE_DEVICE=cuda to run the (weighted-)ALS and metrics on GPU in float32
# (RTX float64 is crippled); float32 recovers the clean model to numerical tolerance.
DEV = torch.device(os.environ.get("CURE_DEVICE", "cpu"))
DT = torch.float32 if DEV.type == "cuda" else torch.float64
torch.set_default_dtype(torch.float64)  # numpy-parsed arrays stay f64; model tensors use DT


def _z(*shape):
    return torch.zeros(*shape, device=DEV, dtype=DT)


class BiasedMF:
    def __init__(self, n_users, n_items, k, lam, mu):
        self.n_users, self.n_items, self.k, self.lam, self.mu = n_users, n_items, k, lam, mu
        self.bu = _z(n_users)
        self.bi = _z(n_items)
        self.P = _z(n_users, k)
        self.Q = _z(n_items, k)

    # ---- parameter (de)serialization for influence step ----
    def flat(self):
        return torch.cat([self.bu, self.bi, self.P.reshape(-1), self.Q.reshape(-1)]).clone()

    def load_flat(self, v):
        nu, ni, k = self.n_users, self.n_items, self.k
        v = torch.as_tensor(v, device=DEV, dtype=DT)
        o = 0
        self.bu = v[o:o + nu].clone(); o += nu
        self.bi = v[o:o + ni].clone(); o += ni
        self.P = v[o:o + nu * k].reshape(nu, k).clone(); o += nu * k
        self.Q = v[o:o + ni * k].reshape(ni, k).clone()

    def predict(self, u, i):
        u = torch.as_tensor(u, dtype=torch.long, device=DEV)
        i = torch.as_tensor(i, dtype=torch.long, device=DEV)
        return self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(-1)


def _init(model, rng, scale=0.1):
    model.P = torch.as_tensor(rng.normal(0, scale, (model.n_users, model.k)), device=DEV, dtype=DT)
    model.Q = torch.as_tensor(rng.normal(0, scale, (model.n_items, model.k)), device=DEV, dtype=DT)
    model.bu = _z(model.n_users)
    model.bi = _z(model.n_items)


def _solve_side(n_ent, k, lam, idx_ent, idx_opp, resid, bias_opp, feat_opp, w=None,
                psd_floor=False):
    """Solve every entity block [b; f] of one side via (sum_u w_u phi phi^T + lam I) x = sum_u w_u phi y.

    idx_ent[e] -> entity id of interaction e; idx_opp[e] -> opposite id.
    target y_e = resid_e (= r - mu - bias_opp[idx_opp]).  feature = [1, feat_opp[idx_opp]].
    Optional per-interaction weights w (None = all ones) implement the
    Horvitz-Thompson debiasing used by the neutralization method.
    Accumulates normal equations by scatter-add over interactions (vectorized).
    """
    d = k + 1
    A = _z(n_ent, d, d)
    y = _z(n_ent, d)
    m = len(idx_ent)
    # Accumulate the normal equations in chunks so the (m,d,d) outer products never
    # materialize all at once -- this keeps memory O(chunk*d^2) and lets ALS scale to
    # tens of millions of interactions (e.g. ML-20M) on a single GPU.
    chunk = int(os.environ.get("CURE_ALS_CHUNK", 2_000_000))
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        ie = idx_ent[s:e]
        phi = torch.empty(e - s, d, device=DEV, dtype=DT)
        phi[:, 0] = 1.0
        phi[:, 1:] = feat_opp[idx_opp[s:e]]
        wphi = phi if w is None else phi * w[s:e].unsqueeze(1)
        A.index_add_(0, ie, wphi.unsqueeze(2) * phi.unsqueeze(1))
        y.index_add_(0, ie, wphi * resid[s:e].unsqueeze(1))
    A += lam * torch.eye(d, device=DEV, dtype=DT)
    if psd_floor:
        # matched-signed control: negative caught weights can make blocks
        # indefinite; the MINIMAL stabilization is an eigenvalue floor (clip
        # negative curvature to +lam) -- everything else identical to MIRROR.
        ev, Q = torch.linalg.eigh(A)
        ev = torch.clamp(ev, min=lam)
        A = Q @ torch.diag_embed(ev) @ Q.transpose(1, 2)
    x = torch.linalg.solve(A, y.unsqueeze(2)).squeeze(2)  # (n_ent, d)
    return x[:, 0].contiguous(), x[:, 1:].contiguous()


def train_als(model, u, i, r, rng, n_iter=30, val=None, patience=None, verbose=False,
              warm_start=None, w=None, frozen_users=None, freeze_mode="zero",
              psd_floor=False):
    """Exact-ALS training. If warm_start (flat theta) given, skip random init
    (used for retrain-on-cleaned-data, which converges to the same block optimum
    from any start). Early stopping only when `patience` is set; for influence
    validity the poisoned/clean models are trained WITHOUT early stopping so ALS
    reaches a genuine stationary point."""
    u = torch.as_tensor(u, dtype=torch.long, device=DEV)
    i = torch.as_tensor(i, dtype=torch.long, device=DEV)
    r = torch.as_tensor(r, device=DEV, dtype=DT)
    if w is not None:
        w = torch.as_tensor(w, device=DEV, dtype=DT)
    if warm_start is not None:
        model.load_flat(warm_start)
    else:
        _init(model, rng)
    if frozen_users is not None:
        frozen_users = torch.as_tensor(frozen_users, dtype=torch.long, device=DEV)
        if freeze_mode == "zero":
            model.bu[frozen_users] = 0.0
            model.P[frozen_users] = 0.0
        # freeze_mode == "keep": leave warm-started (poisoned) embeddings in place
        frozen_bu = model.bu[frozen_users].clone()
        frozen_P = model.P[frozen_users].clone()
    best = (np.inf, None); bad = 0
    for it in range(n_iter):
        # user side
        resid_u = r - model.mu - model.bi[i]
        model.bu, model.P = _solve_side(model.n_users, model.k, model.lam, u, i, resid_u, model.bi, model.Q, w)
        if frozen_users is not None:
            # identified fakes are held fixed (not re-solved): 'zero' drops their
            # factors (bias channel only); 'keep' retains their poisoned factors so
            # the negative weight also neutralizes their latent contribution.
            model.bu[frozen_users] = frozen_bu
            model.P[frozen_users] = frozen_P
        # item side
        resid_i = r - model.mu - model.bu[u]
        model.bi, model.Q = _solve_side(model.n_items, model.k, model.lam, i, u, resid_i, model.bu, model.P, w,
                                        psd_floor=psd_floor)
        if val is not None and verbose:
            print(f"  als it{it} val_rmse={rmse(model, *val):.4f}")
        if patience is not None and val is not None:
            vr = rmse(model, *val)
            if vr < best[0] - 1e-5:
                best = (vr, model.flat()); bad = 0
            else:
                bad += 1
            if bad >= patience:
                break
    if patience is not None and val is not None and best[1] is not None:
        model.load_flat(best[1])
    return model


def rmse(model, u, i, r):
    with torch.no_grad():
        pred = model.predict(u, i)
        r = torch.as_tensor(r, device=DEV, dtype=DT)
    return float(torch.sqrt(torch.mean((pred - r) ** 2)))


def target_hr_at_k(model, target, n_genuine, train_by_user, K=10):
    """HR@K for the target item over genuine users, ranking items unseen in train.

    train_by_user: dict user-> set(items in train). Target counted a hit if it
    ranks in the top-K of items NOT already in that user's train history.
    """
    with torch.no_grad():
        # full score matrix for genuine users: mu + bu + bi + P Q^T
        Pg = model.P[:n_genuine]
        scores = model.mu + model.bu[:n_genuine, None] + model.bi[None, :] + Pg @ model.Q.T  # (n_gen, n_items)
        hits = 0
        eval_users = 0
        tv = scores[:, target]
        for usr in range(n_genuine):
            seen = train_by_user.get(usr)
            if seen is not None and target in seen:
                continue  # target already in history: not a candidate
            row = scores[usr]
            # rank of target among unseen items
            if seen:
                mask_val = row.clone()
                seen_idx = torch.tensor(list(seen), dtype=torch.long)
                mask_val[seen_idx] = -np.inf
            else:
                mask_val = row
            # count items strictly greater than target score (among unseen, target itself unseen)
            greater = int((mask_val > tv[usr]).sum())
            if greater < K:
                hits += 1
            eval_users += 1
        return hits / max(eval_users, 1), eval_users


def mean_target_pred(model, target, n_genuine):
    with torch.no_grad():
        p = model.mu + model.bu[:n_genuine] + model.bi[target] + (model.P[:n_genuine] * model.Q[target]).sum(-1)
    return float(p.mean())


def _full_scores(model, n_gen):
    return (model.mu + model.bu[:n_gen, None] + model.bi[None, :]
            + model.P[:n_gen] @ model.Q.T)  # (n_gen, n_items)


def ranking_metrics(model, n_gen, train_u, train_i, val_u, val_i, test_u, test_i, Ks=(10,)):
    """Vectorized full-ranking leave-one-out utility on genuine users. Each user's
    held-out test item is ranked against all items not in that user's train history;
    the validation item is excluded from candidates. Returns HR@K and NDCG@K."""
    with torch.no_grad():
        scores = _full_scores(model, n_gen)                       # (n_gen, n_items)
    dv = scores.device
    # mask each user's train items (and val item) to -inf
    tu = torch.as_tensor(train_u, dtype=torch.long, device=dv)
    keep = tu < n_gen
    scores[tu[keep], torch.as_tensor(train_i, dtype=torch.long, device=dv)[keep]] = -float("inf")
    vu = torch.as_tensor(val_u, dtype=torch.long, device=dv)
    scores[vu, torch.as_tensor(val_i, dtype=torch.long, device=dv)] = -float("inf")
    tsu = torch.as_tensor(test_u, dtype=torch.long, device=dv)
    tsi = torch.as_tensor(test_i, dtype=torch.long, device=dv)
    target_scores = scores[tsu, tsi].clone()                      # (n_gen,)
    ranks = (scores[tsu] > target_scores[:, None]).sum(dim=1)     # 0-indexed rank
    out = {}
    for K in Ks:
        hit = (ranks < K).double()
        out[f"hr@{K}"] = float(hit.mean())
        out[f"ndcg@{K}"] = float((hit / torch.log2(ranks.double() + 2)).mean())
    return out


def target_rank_frac(model, target, n_gen, seen_counts, target_seen_mask):
    """Mean fractional rank of the target among each genuine user's unseen items (0=top;
    lower = more promoted). Vectorized. `seen_counts[u]`=#train items of u;
    `target_seen_mask[u]`=True if u already rated the target (excluded)."""
    with torch.no_grad():
        scores = _full_scores(model, n_gen)
    dv = scores.device
    tv = scores[:, target]
    greater = (scores > tv[:, None]).sum(dim=1).double()          # rank of target (0-indexed)
    ncand = (model.n_items - torch.as_tensor(seen_counts, dtype=torch.double, device=dv)).clamp(min=1)
    frac = greater / ncand
    keep = ~torch.as_tensor(target_seen_mask, dtype=torch.bool, device=dv)
    return float(frac[keep].mean())


def nontarget_pred_shift(model, gold_model, target, n_gen, sample_u, sample_i):
    """Mean absolute prediction change vs the clean model on NON-target (u,i) pairs
    (utility fidelity beyond RMSE). sample_u/sample_i are index arrays."""
    with torch.no_grad():
        keep = torch.as_tensor(sample_i) != target
        u = torch.as_tensor(sample_u)[keep]; i = torch.as_tensor(sample_i)[keep]
        d = model.predict(u, i) - gold_model.predict(u, i)
    return float(d.abs().mean())


def topk_overlap_with_gold(model, gold_model, n_gen, train_by_user, K=10, n_sample=500, seed=0):
    """Mean Jaccard overlap of top-K recommendation lists with the clean model over a
    random sample of genuine users (unseen-item candidates)."""
    import numpy as _np
    rng = _np.random.default_rng(seed)
    users = rng.choice(n_gen, size=min(n_sample, n_gen), replace=False)
    with torch.no_grad():
        s_m = _full_scores(model, n_gen); s_g = _full_scores(gold_model, n_gen)
    tot, n = 0.0, 0
    for u in users:
        seen = train_by_user.get(int(u))
        rm = s_m[u].clone(); rg = s_g[u].clone()
        if seen:
            idx = torch.tensor(list(seen), dtype=torch.long, device=rm.device)
            rm[idx] = -float("inf"); rg[idx] = -float("inf")
        top_m = set(torch.topk(rm, K).indices.tolist())
        top_g = set(torch.topk(rg, K).indices.tolist())
        tot += len(top_m & top_g) / len(top_m | top_g); n += 1
    return tot / max(n, 1)
