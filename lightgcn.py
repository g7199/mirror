"""Generality experiment (rebut 'MF/ALS-only'): CURE's HT-debiased recovery on a
LightGCN — a graph collaborative filter with (i) NO closed-form blocks and
(ii) message passing that propagates fake-user influence to genuine item nodes,
breaking the row-separability that the ALS derivation relies on.

Recovery here is warm-started weighted BPR fine-tuning: identified-fake positive
interactions carry the shrinkage weight w=gamma(1-1/rho) (gamma=rho), which is
NEGATIVE, so their gradient pushes the promoted target DOWN -- the SGD analogue of
the negative-weight ALS edit. Same principle, different model class and optimizer.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
DEVICE = torch.device(os.environ.get("GCN_DEVICE",
                                     "cuda" if torch.cuda.is_available() else "cpu"))


# LightGCN regularises the BASE embeddings inside the loss (He et al., 2020), scaled by
# the batch. Adam's `weight_decay` is a different object: it is L2 folded into the
# gradient and then divided by Adam's adaptive denominator, so once the BPR gradient
# goes small the decay term wins and the embeddings collapse to zero -- measured here at
# wd=1e-4 on 2 of 8 corpora outright, with 5 more within a factor of two of it. Turning
# the decay off instead overfits (BPR loss 0.03) and the model stops being reproducible
# across training seeds, which makes a top-K overlap metric meaningless. REG below is
# the reference regulariser; its value was chosen once, on held-out Recall@20 over the
# development corpora, and is fixed for every dataset and every method.
REG = float(os.environ.get("GCN_REG", 1e-2))


def _emb_l2(model, n_users, u, ipos, jneg, nb):
    """L2 on the base embeddings of the sampled triple, per LightGCN's own objective."""
    e0 = model.emb.weight
    return REG * (e0[u].pow(2).sum() + e0[ipos + n_users].pow(2).sum()
                  + e0[jneg + n_users].pow(2).sum()) / max(nb, 1)


def build_signed_adj(n_users, n_items, ui, w_edge):
    """Signed-HT adjacency: symmetric-normalized bipartite adjacency with
    PER-EDGE weights (retained 1, caught -a_i). Message passing is linear in A,
    so the propagation is an unbiased estimate of CLEAN-graph propagation; the
    signed degree also debiases (fake mass cancels in expectation) and is
    clipped at 1 for the normalization. rho=1 -> caught weight 0 = cleaned graph."""
    u = ui[:, 0]; i = ui[:, 1] + n_users
    rows = np.concatenate([u, i]); cols = np.concatenate([i, u])
    w2 = np.concatenate([w_edge, w_edge]).astype(np.float32)
    n = n_users + n_items
    deg = np.zeros(n, dtype=np.float32)
    np.add.at(deg, rows, w2)
    if os.environ.get("SIGNED_NORM", "clip") == "abs":
        # Steelman normalisation: take the degree over |w| so D^{-1/2} is always
        # well defined, instead of clipping a possibly negative signed degree at 1.
        deg_abs = np.zeros(n, dtype=np.float32)
        np.add.at(deg_abs, rows, np.abs(w2))
        dinv = np.maximum(deg_abs, 1e-6) ** -0.5
    else:
        dinv = np.maximum(deg, 1.0) ** -0.5
    vals = w2 * dinv[rows] * dinv[cols]
    idx = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32), (n, n)).coalesce().to(DEVICE)


def build_norm_adj(n_users, n_items, ui):
    """Symmetric-normalized bipartite adjacency (LightGCN) as a sparse tensor."""
    u = ui[:, 0]; i = ui[:, 1] + n_users
    rows = np.concatenate([u, i]); cols = np.concatenate([i, u])
    n = n_users + n_items
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    vals = (dinv[rows] * dinv[cols]).astype(np.float32)
    idx = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32), (n, n)).coalesce().to(DEVICE)


class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_items, dim=32, n_layers=2):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.emb = torch.nn.Embedding(n_users + n_items, dim)
        self.emb.weight.data = self.emb.weight.data.float()
        torch.nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, A):
        x = self.emb.weight
        out = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(A, x)
            out.append(x)
        e = torch.stack(out, 0).mean(0)
        return e[:self.n_users], e[self.n_users:]

    def score_all(self, A):
        eu, ei = self.propagate(A)
        return eu @ ei.T


def bpr_train(model, A, ui, n_users, n_items, rng, epochs=60, lr=0.01, wd=float(os.environ.get('GCN_WD', 0.0)),
              weights=None, warm=None, batch=4096, verbose=False):
    """Weighted BPR. `weights`[e] scales the loss of the triple drawn from positive
    interaction e (negative weight => counteractive gradient). `warm` = state_dict."""
    if warm is not None:
        model.load_state_dict(warm)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    pos_u = ui[:, 0]; pos_i = ui[:, 1]
    w = np.ones(len(ui), dtype=np.float32) if weights is None else weights
    n = len(ui)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            eidx = perm[s:s + batch]
            u = torch.tensor(pos_u[eidx], dtype=torch.long, device=DEVICE)
            ipos = torch.tensor(pos_i[eidx], dtype=torch.long, device=DEVICE)
            jneg = torch.tensor(rng.integers(0, n_items, size=len(eidx)), dtype=torch.long, device=DEVICE)
            we = torch.tensor(w[eidx], device=DEVICE)
            eu, ei = model.propagate(A)
            su = eu[u]
            spos = (su * ei[ipos]).sum(-1); sneg = (su * ei[jneg]).sum(-1)
            loss = (we * F.softplus(-(spos - sneg))).mean() \
                + _emb_l2(model, n_users, u, ipos, jneg, len(eidx))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if verbose and (ep + 1) % 20 == 0:
            print(f"    ep{ep+1} loss={tot/(n//batch+1):.4f}")
    return model


@torch.no_grad()
def target_rank_frac_gcn(model, A, target, n_users_gen, seen_by_user):
    s = model.score_all(A)[:n_users_gen]           # genuine users (device)
    dev = s.device
    tv = s[:, target]
    greater = (s > tv[:, None]).sum(1).float()
    ncand = torch.tensor([model.n_items - len(seen_by_user[u]) for u in range(n_users_gen)],
                         device=dev).float().clamp(min=1)
    keep = torch.tensor([target not in seen_by_user[u] for u in range(n_users_gen)], device=dev)
    return float((greater / ncand)[keep].mean())


@torch.no_grad()
def target_hr_gcn(model, A, target, n_users_gen, seen_by_user, K=10):
    s = model.score_all(A)[:n_users_gen].clone()
    dev = s.device
    for u in range(n_users_gen):
        if seen_by_user[u]:
            s[u, torch.tensor(list(seen_by_user[u]), dtype=torch.long, device=dev)] = -1e9
    tv = s[:, target]
    greater = (s > tv[:, None]).sum(1)
    keep = torch.tensor([target not in seen_by_user[u] for u in range(n_users_gen)], device=dev)
    return float(((greater < K) & keep).float().sum() / keep.float().sum())


@torch.no_grad()
def topk_overlap_gcn(model, A, ref_model, ref_A, n_users_gen, seen_by_user, K=10):
    """Fraction of each genuine user's clean top-K list the recovered model keeps.
    This is what separates removing the poison from breaking the recommender."""
    s = model.score_all(A)[:n_users_gen].clone()
    r = ref_model.score_all(ref_A)[:n_users_gen].clone()
    dev = s.device
    for u in range(n_users_gen):
        if seen_by_user[u]:
            ix = torch.tensor(list(seen_by_user[u]), dtype=torch.long, device=dev)
            s[u, ix] = -1e9; r[u, ix] = -1e9
    a = s.topk(K, dim=1).indices
    b = r.topk(K, dim=1).indices
    hit = (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().sum(1)
    return float((hit / K).mean())


def signed_adj_recover(pstate, ntot, n_items, pui, is_id_edge, rho_eff, rng,
                       n_rounds=5, ft_epochs=12, dim=32, layers=2, lr=0.01, wd=float(os.environ.get('GCN_WD', 0.0)),
                       batch=4096, per_item_shrink=True, signed_loss=True,
                       adj_mode="signed"):
    """Signed-HT ADJACENCY realization for message-passing models: caught edges
    stay in the graph at weight -a_i (build_signed_adj), so the propagation is an
    unbiased estimate of clean-graph propagation and -- crucially -- the graph
    keeps the pathway through which the correction reaches the UNCAUGHT fakes'
    aggregation at the target. Plus per-round live refit of caught rows, and
    (signed_loss) the direct -a_i BPR term on caught pairs. rho=1 => weight 0
    => cleaned graph, warm retraining (exact corner)."""
    a = (1.0 - rho_eff) / rho_eff
    cu = pui[is_id_edge, 0]; ci = pui[is_id_edge, 1]
    if per_item_shrink:
        n_id_item = np.bincount(ci, minlength=n_items).astype(np.float64)
        ai_item = np.clip(a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
        ai = ai_item[ci].astype(np.float32)
    else:
        ai = np.full(len(ci), a, dtype=np.float32)
    w_edge = np.ones(len(pui), dtype=np.float32)
    # adjacency treatment of caught edges: 'signed' (-a_i; REFUTED -- the bilinear
    # score lets training flip signs and re-promote) or 'conduit' (+(1-rho): a
    # positive vestige that keeps the message-passing pathway through which the
    # signed loss reaches the uncaught fakes' aggregation, vanishing at rho=1 so
    # the cleaned-graph exactness corner is preserved)
    if adj_mode == "conduit":
        w_edge[is_id_edge] = 1.0 - rho_eff
    else:
        w_edge[is_id_edge] = -ai
    A = build_signed_adj(ntot, n_items, pui, w_edge)
    rui = pui[~is_id_edge]
    m = LightGCN(ntot, n_items, dim, layers).to(DEVICE)
    m.load_state_dict(pstate)
    frozen_rows = torch.tensor(np.unique(cu), dtype=torch.long, device=DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    pu = rui[:, 0]; pi = rui[:, 1]
    nr = len(rui); nc = len(cu)
    cu_t = torch.tensor(cu, dtype=torch.long, device=DEVICE)
    ci_t = torch.tensor(ci, dtype=torch.long, device=DEVICE)
    ai_t = torch.tensor(ai, device=DEVICE)
    for rd in range(n_rounds):
        refit = torch.optim.Adam([m.emb.weight], lr=lr)
        for _ in range(4):
            cjr = torch.tensor(rng.integers(0, n_items, size=nc), dtype=torch.long, device=DEVICE)
            eu, ei = m.propagate(A)
            s = (eu[cu_t] * (ei[ci_t] - ei[cjr])).sum(-1)
            loss = F.softplus(-s).mean()
            refit.zero_grad(); loss.backward()
            g = m.emb.weight.grad
            keep = torch.zeros(g.shape[0], dtype=torch.bool, device=DEVICE)
            keep[frozen_rows] = True
            g[~keep] = 0.0
            refit.step()
        for ep in range(ft_epochs):
            perm = rng.permutation(nr)
            cperm = rng.permutation(nc)
            n_batches = max(nr // batch, 1)
            cbs = max(nc // n_batches, 1)
            for b in range(n_batches):
                eidx = perm[b * batch:(b + 1) * batch]
                u = torch.tensor(pu[eidx], dtype=torch.long, device=DEVICE)
                ipos = torch.tensor(pi[eidx], dtype=torch.long, device=DEVICE)
                jneg = torch.tensor(rng.integers(0, n_items, size=len(eidx)), dtype=torch.long, device=DEVICE)
                eu, ei = m.propagate(A)
                su = eu[u]
                s = (su * (ei[ipos] - ei[jneg])).sum(-1)
                loss = F.softplus(-s).sum()
                if signed_loss:
                    cidx = torch.tensor(cperm[b * cbs:(b + 1) * cbs], dtype=torch.long, device=DEVICE)
                    if len(cidx):
                        cjn = torch.tensor(rng.integers(0, n_items, size=len(cidx)), dtype=torch.long, device=DEVICE)
                        sm = (eu[cu_t[cidx]] * (ei[ci_t[cidx]] - ei[cjn])).sum(-1)
                        loss = loss - (ai_t[cidx] * F.softplus(-sm)).sum()
                loss = loss / len(eidx) + _emb_l2(m, ntot, u, ipos, jneg, len(eidx))
                opt.zero_grad(); loss.backward()
                if m.emb.weight.grad is not None:
                    m.emb.weight.grad[frozen_rows] = 0.0
                opt.step()
    return m, A


def hybrid_bpr_recover(pstate, ntot, n_items, pui, is_id_edge, rho_eff, rng,
                       n_rounds=5, ft_epochs=12, dim=32, layers=2, lr=0.01, wd=float(os.environ.get('GCN_WD', 0.0)),
                       batch=4096, per_item_shrink=True):
    """Direct signed-HT realization of the estimand for SGD, on the CLEANED graph:
      (i)   structural deletion: caught fakes' edges leave the adjacency;
      (ii)  each round the caught users' embedding rows are RE-FIT on their
            original edges under the current items (counterfactual live state);
      (iii) caught pairs enter the BPR loss directly at signed weight -a_i --
            under SGD no curvature is inverted, so no reflection surrogate is
            needed; the force a_i*sigma(-s) self-amplifies as s falls, where the
            per-round tangent of the quadratic mirror stays capped at its
            reflection-point value.
    rho=1 => a=0 => warm retraining on the cleaned graph (exact corner)."""
    a = (1.0 - rho_eff) / rho_eff
    cu = pui[is_id_edge, 0]; ci = pui[is_id_edge, 1]
    if per_item_shrink:
        n_id_item = np.bincount(ci, minlength=n_items).astype(np.float64)
        ai_item = np.clip(a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
        ai = ai_item[ci].astype(np.float32)
    else:
        ai = np.full(len(ci), a, dtype=np.float32)
    rui = pui[~is_id_edge]
    A_ret = build_norm_adj(ntot, n_items, rui)
    m = LightGCN(ntot, n_items, dim, layers).to(DEVICE)
    m.load_state_dict(pstate)
    frozen_rows = torch.tensor(np.unique(cu), dtype=torch.long, device=DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    pu = rui[:, 0]; pi = rui[:, 1]
    nr = len(rui); nc = len(cu)
    cu_t = torch.tensor(cu, dtype=torch.long, device=DEVICE)
    ci_t = torch.tensor(ci, dtype=torch.long, device=DEVICE)
    ai_t = torch.tensor(ai, device=DEVICE)
    for rd in range(n_rounds):
        # counterfactual LIVE state: re-fit caught rows on their original edges
        refit = torch.optim.Adam([m.emb.weight], lr=lr)
        for _ in range(4):
            cjr = torch.tensor(rng.integers(0, n_items, size=nc), dtype=torch.long, device=DEVICE)
            eu, ei = m.propagate(A_ret)
            s = (eu[cu_t] * (ei[ci_t] - ei[cjr])).sum(-1)
            loss = F.softplus(-s).mean()
            refit.zero_grad(); loss.backward()
            g = m.emb.weight.grad
            keep = torch.zeros(g.shape[0], dtype=torch.bool, device=DEVICE)
            keep[frozen_rows] = True
            g[~keep] = 0.0
            refit.step()
        for ep in range(ft_epochs):
            perm = rng.permutation(nr)
            cperm = rng.permutation(nc)
            n_batches = max(nr // batch, 1)
            cbs = max(nc // n_batches, 1)
            for b in range(n_batches):
                eidx = perm[b * batch:(b + 1) * batch]
                u = torch.tensor(pu[eidx], dtype=torch.long, device=DEVICE)
                ipos = torch.tensor(pi[eidx], dtype=torch.long, device=DEVICE)
                jneg = torch.tensor(rng.integers(0, n_items, size=len(eidx)), dtype=torch.long, device=DEVICE)
                eu, ei = m.propagate(A_ret)
                su = eu[u]
                s = (su * (ei[ipos] - ei[jneg])).sum(-1)
                loss = F.softplus(-s).sum()
                cidx = torch.tensor(cperm[b * cbs:(b + 1) * cbs], dtype=torch.long, device=DEVICE)
                if len(cidx):
                    cjn = torch.tensor(rng.integers(0, n_items, size=len(cidx)), dtype=torch.long, device=DEVICE)
                    sm = (eu[cu_t[cidx]] * (ei[ci_t[cidx]] - ei[cjn])).sum(-1)
                    loss = loss - (ai_t[cidx] * F.softplus(-sm)).sum()   # signed -a_i
                loss = loss / len(eidx) + _emb_l2(m, ntot, u, ipos, jneg, len(eidx))
                opt.zero_grad(); loss.backward()
                if m.emb.weight.grad is not None:
                    m.emb.weight.grad[frozen_rows] = 0.0
                opt.step()
        # SAME stopping rule as the MF instance.
        if score_stop and nc:
            with torch.no_grad():
                eu2, ei2 = m.propagate(A_ret)
                cur = torch.sigmoid((eu2[cu_t] * ei2[ci_t]).sum(-1)).detach()
            if prev_s is not None and float((cur - prev_s).abs().max()) < conv_tol:
                break
            prev_s = cur
    return m, A_ret


def mirror_bpr_recover(pstate, ntot, n_items, pui, is_id_edge, rho_eff, rng,
                       n_rounds=5, ft_epochs=12, dim=32, layers=2, lr=0.01, wd=float(os.environ.get('GCN_WD', 0.0)),
                       batch=4096, per_item_shrink=True, mode="logit",
                       adj_mode="delete", score_stop=False, conv_tol=0.02, n_gen=None,
                       w_edge_override=None):
    """MIRROR for BPR/LightGCN -- the data-space reflected debiasing, verbatim:
      (i)  structural deletion: caught fakes' edges leave the adjacency;
      (ii) each round their user embeddings are RE-FIT on their original edges
           under the current items (counterfactual live state), then held fixed
           within the round's fine-tune;
      (iii) each round, every caught (u,i) pair is re-injected as a REFLECTED
            quadratic in the BPR score s = f(u,i)-f(u,j):  0.25*a_i*(s - s_tilde)^2,
            s_tilde = s_t - 2*sigma(-s_t)  (the convex-loss mirror: any c>0 gives a
            valid tangent majorizer of -a*l by Bregman nonnegativity; c=aL, L=1/4);
      (iv) warm fine-tune on retained BPR + mirror terms; re-reflect.
    Weight a_i = a*(n_id,i - rho)/(n_id,i + 1 - rho), a=(1-rho)/rho (per-item shrink).
    Total budget = n_rounds*ft_epochs epochs (set equal to the retrain baseline's)."""
    a = (1.0 - rho_eff) / rho_eff
    cu = pui[is_id_edge, 0]; ci = pui[is_id_edge, 1]
    if per_item_shrink:
        n_id_item = np.bincount(ci, minlength=n_items).astype(np.float64)
        ai_item = np.clip(a * (n_id_item - rho_eff) / np.maximum(n_id_item + 1.0 - rho_eff, 1e-9), 0.0, a)
        ai = ai_item[ci].astype(np.float32)
    else:
        ai = np.full(len(ci), a, dtype=np.float32)
    rui = pui[~is_id_edge]
    if adj_mode == "conduit":
        # GRAPH-SIDE PATCH (the one model-specific deviation): deleting a caught
        # edge also severs the message-passing pathway through which the mirror
        # force reaches the uncaught fakes' aggregation. Keep it as a positive
        # vestige of weight 1-rho, vanishing at rho=1 so the cleaned-graph corner
        # is preserved. The LOSS side is the unified live label reflection.
        _w = np.ones(len(pui), dtype=np.float32)
        _w[is_id_edge] = 1.0 - rho_eff
        A_ret = build_signed_adj(ntot, n_items, pui, _w)
    else:
        A_ret = build_norm_adj(ntot, n_items, rui)
    m = LightGCN(ntot, n_items, dim, layers).to(DEVICE)
    m.load_state_dict(pstate)
    frozen_rows = torch.tensor(np.unique(cu), dtype=torch.long, device=DEVICE)
    _ret = np.ones(ntot, dtype=bool); _ret[np.unique(cu)] = False
    ret_rows = torch.tensor(np.where(_ret)[0], dtype=torch.long, device=DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    pu = rui[:, 0]; pi = rui[:, 1]
    nr = len(rui); nc = len(cu)
    cu_t = torch.tensor(cu, dtype=torch.long, device=DEVICE)
    ci_t = torch.tensor(ci, dtype=torch.long, device=DEVICE)
    if w_edge_override is not None:
        # deployment: per-caught-edge weight = operator estimate (a(rho_hat)*q_u,
        # confined to the pushed item's flagged edges), in cu/ci order.
        ai = np.asarray(w_edge_override, dtype=np.float32)
    ai_t = torch.tensor(np.asarray(ai, dtype=np.float32), device=DEVICE)
    prev_s = None
    for rd in range(n_rounds):
        # counterfactual LIVE reflection point: re-fit the caught users' embedding
        # rows on their ORIGINAL positive edges under the current item embeddings
        # (the adaptation any live user gets), so the mirror force stays
        # exchangeable with the uncaught estimand at every round.
        refit = torch.optim.Adam([m.emb.weight], lr=lr)
        for _ in range(4):
            cjr = torch.tensor(rng.integers(0, n_items, size=nc), dtype=torch.long, device=DEVICE)
            eu, ei = m.propagate(A_ret)
            s = (eu[cu_t] * (ei[ci_t] - ei[cjr])).sum(-1)
            loss = F.softplus(-s).mean()
            refit.zero_grad(); loss.backward()
            g = m.emb.weight.grad
            keep = torch.zeros(g.shape[0], dtype=torch.bool, device=DEVICE)
            keep[frozen_rows] = True
            g[~keep] = 0.0                       # touch ONLY the caught user rows
            refit.step()
        # reflect: fix one negative per caught pair and the mirrored score target
        cj = torch.tensor(rng.integers(0, n_items, size=nc), dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            eu, ei = m.propagate(A_ret)
            s_t = (eu[cu_t] * (ei[ci_t] - ei[cj])).sum(-1)
            if mode not in ("label", "label_cov"):
                s_til = s_t - 2.0 * torch.sigmoid(-s_t)
            if mode == "label_cov":
                # The channel constraint of Sec. 4, in the same form as the other two
                # instances: score the mirrored pair at C h_u rather than h_u, with C
                # the covariance of the RETAINED population's propagated embeddings,
                # normalised by its top eigenvalue. Retained = every row the detector
                # did not flag, which still contains the fakes it missed -- the operator
                # cannot separate those, and neither may we. MF is the rank-one case.
                Hg = eu[ret_rows]
                Cg = (Hg.T @ Hg) / Hg.shape[0]
                # d x d with d the embedding width, so the eigendecomposition is free;
                # do it on CPU because cuSOLVER cannot always get a handle when several
                # runs share one card, and a failure there kills the whole sweep.
                Cg = Cg / torch.linalg.eigvalsh(Cg.cpu()).max().to(Cg.device).clamp_min(1e-9)
        for ep in range(ft_epochs):
            perm = rng.permutation(nr)
            cperm = rng.permutation(nc)
            n_batches = max(nr // batch, 1)
            cbs = max(nc // n_batches, 1)
            for b in range(n_batches):
                eidx = perm[b * batch:(b + 1) * batch]
                u = torch.tensor(pu[eidx], dtype=torch.long, device=DEVICE)
                ipos = torch.tensor(pi[eidx], dtype=torch.long, device=DEVICE)
                jneg = torch.tensor(rng.integers(0, n_items, size=len(eidx)), dtype=torch.long, device=DEVICE)
                eu, ei = m.propagate(A_ret)
                su = eu[u]
                s = (su * (ei[ipos] - ei[jneg])).sum(-1)
                # SUM-consistent weighting: mirror pairs enter with per-interaction
                # weight a_i on the same scale as retained BPR pairs (weight 1) --
                # both sums share the retained-batch normalizer.
                loss = F.softplus(-s).sum()
                cidx = torch.tensor(cperm[b * cbs:(b + 1) * cbs], dtype=torch.long, device=DEVICE)
                if len(cidx):
                    sm = (eu[cu_t[cidx]] * (ei[ci_t[cidx]] - ei[cj[cidx]])).sum(-1)
                    if mode == "signed":
                        # The signed realisation, run through this same function so the
                        # only thing that differs from the reflection is how the caught
                        # term is expressed: a negative weight on the caught pair's own
                        # loss, instead of a positive weight on its mirror label.
                        loss = loss - (ai_t[cidx] * F.softplus(-sm)).sum()
                    elif mode in ("label", "label_cov"):
                        # LIVE label reflection, refreshed every step (unified arm).
                        # Under "label_cov" the caught user's propagated embedding is
                        # first mapped through C, so the gradient this term puts on the
                        # item lies in the directions the genuine population occupies.
                        smc = sm if mode == "label" else (
                            (eu[cu_t[cidx]] @ Cg) * (ei[ci_t[cidx]] - ei[cj[cidx]])).sum(-1)
                        y_liv = torch.clamp(2.0 * torch.sigmoid(smc.detach()) - 1.0, 0.0, 1.0)
                        bcel = F.binary_cross_entropy_with_logits(smc, y_liv, reduction="none")
                        loss = loss + (ai_t[cidx] * bcel).sum()
                    else:
                        loss = loss + (0.25 * ai_t[cidx] * (sm - s_til[cidx]) ** 2).sum()
                loss = loss / len(eidx) + _emb_l2(m, ntot, u, ipos, jneg, len(eidx))
                opt.zero_grad(); loss.backward()
                if m.emb.weight.grad is not None:
                    m.emb.weight.grad[frozen_rows] = 0.0
                opt.step()
        # SAME stopping rule as the MF instance.
        if score_stop and nc:
            with torch.no_grad():
                eu2, ei2 = m.propagate(A_ret)
                cur = torch.sigmoid((eu2[cu_t] * ei2[ci_t]).sum(-1)).detach()
            if prev_s is not None and float((cur - prev_s).abs().max()) < conv_tol:
                break
            prev_s = cur
    return m, A_ret
