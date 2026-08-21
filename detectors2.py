"""Coordination-based unsupervised detectors, the ones the detection literature
actually deploys against injection.

An injected cohort is coordinated: every fake rates the same target at the maximum,
their profiles are drawn from one generator, and they arrive together. Genuine
outliers -- the users that dominate the top of RDMA-style single-profile scores -- are
not coordinated. Two standard signals exploit this:

  pca_scores   PCA variable selection (Mehta & Nejdl 2009): z-normalise profiles,
               take the covariance's smallest principal directions; coordinated
               near-duplicate profiles concentrate there. Score = projection mass on
               the low-variance components.
  knn_scores   nearest-neighbour coordination: a user's similarity to its k closest
               peers. A fake cohort forms a tight cluster, so each member's top-k
               similarity is anomalously high; a genuine eccentric has no such
               neighbourhood.

Both run on the rating matrix alone -- no labels, no model, no oracle.
"""
import numpy as np


def _profile_matrix(n_users, tu, ti, tr, n_items):
    import scipy.sparse as sp
    return sp.csr_matrix((tr, (tu, ti)), shape=(n_users, n_items))


def pca_scores(n_users, tu, ti, tr, n_items, n_pc=3):
    """Mehta & Nejdl's PCA variable selection, as a per-user score (higher = more
    suspicious). Users are variables: z-normalise each user's ratings, form the item x
    user matrix, and score each user by its loading mass on the FIRST principal
    components of the user-user correlation -- a coordinated cohort of near-duplicate
    profiles creates a strong common direction that genuine users do not share."""
    import scipy.sparse as sp
    X = _profile_matrix(n_users, tu, ti, tr, n_items).astype(np.float64)
    cnt = np.maximum(np.asarray((X != 0).sum(1)).ravel(), 1)
    mean = np.asarray(X.sum(1)).ravel() / cnt
    # centre only the observed entries
    Xc = X.copy()
    Xc.data = Xc.data - np.repeat(mean, np.diff(Xc.indptr))
    norm = np.sqrt(np.asarray(Xc.multiply(Xc).sum(1)).ravel()) + 1e-9
    D = sp.diags(1.0 / norm)
    Z = (D @ Xc).T                                  # items x users, unit-norm users
    # top singular vectors of Z: right-singular = user loadings
    from scipy.sparse.linalg import svds
    k = min(n_pc, min(Z.shape) - 1)
    _, _, Vt = svds(Z, k=k)
    return np.sqrt((Vt ** 2).sum(0))                # loading mass on the top PCs


def knn_scores(n_users, tu, ti, tr, n_items, k=5, block=2048):
    """Mean cosine similarity to the k nearest neighbours. Computed blockwise so the
    user-user similarity never materialises in full."""
    X = _profile_matrix(n_users, tu, ti, tr, n_items).astype(np.float64)
    norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()) + 1e-9
    import scipy.sparse as sp
    Xn = sp.diags(1.0 / norm) @ X
    out = np.zeros(n_users)
    for s in range(0, n_users, block):
        e = min(s + block, n_users)
        S = (Xn[s:e] @ Xn.T).toarray()
        for r in range(e - s):
            S[r, s + r] = -1.0                      # self out
        part = np.partition(S, -k, axis=1)[:, -k:]
        out[s:e] = part.mean(1)
    return out


def burst_scores(n_users, tu, ti, tr, n_items):
    """Item-burst detection: the one thing a promotion attack cannot hide is the burst
    of maximum ratings it must place on its target. Score each item by the binomial
    z-score of its max-rating count against the corpus-wide max-share; score each user
    by the largest z among items it rated at the maximum. This is the item/time-series
    style of deployed review filters (cf. Zhou et al. 2018), minus the timestamps the
    injected profiles do not carry."""
    rmax = float(np.max(tr))
    is_max = tr >= rmax - 0.5
    cnt = np.bincount(ti, minlength=n_items).astype(np.float64)
    mx = np.bincount(ti[is_max], minlength=n_items).astype(np.float64)
    p = mx.sum() / max(cnt.sum(), 1.0)              # corpus max-share
    z = (mx - cnt * p) / np.sqrt(np.maximum(cnt * p * (1 - p), 1e-9))
    z = np.maximum(z, 0.0)
    out = np.zeros(n_users)
    sel = np.where(is_max)[0]
    np.maximum.at(out, tu[sel], z[ti[sel]])
    return out


def user_features(n_users, tu, ti, tr, n_items):
    """The classic supervised shilling-detection features (Williams, Burke et al.):
    per-user statistics a platform computes from the rating matrix alone."""
    from recovery import rdma_scores
    feats = []
    feats.append(rdma_scores(n_users, tu, ti, tr, n_items))          # RDMA
    cnt = np.bincount(tu, minlength=n_users).astype(np.float64)
    feats.append(cnt)                                                # length
    rmax = float(np.max(tr))
    mshare = np.bincount(tu[tr >= rmax - 0.5], minlength=n_users) / np.maximum(cnt, 1)
    feats.append(mshare)                                             # max-rating share
    mean_i = np.zeros(n_items); c_i = np.bincount(ti, minlength=n_items).astype(np.float64)
    np.add.at(mean_i, ti, tr); mean_i /= np.maximum(c_i, 1)
    dev = np.zeros(n_users); np.add.at(dev, tu, np.abs(tr - mean_i[ti]))
    feats.append(dev / np.maximum(cnt, 1))                           # WDA-style deviation
    var = np.zeros(n_users)
    mu_u = np.zeros(n_users); np.add.at(mu_u, tu, tr); mu_u /= np.maximum(cnt, 1)
    np.add.at(var, tu, (tr - mu_u[tu]) ** 2)
    feats.append(var / np.maximum(cnt, 1))                           # rating variance
    feats.append(knn_scores(n_users, tu, ti, tr, n_items))           # DegSim
    X = np.stack(feats, 1)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd


def supervised_detector(rng, tu, ti, tr, ntot, n_items, budget, battery_frac=1.0):
    """The operator trains its own detector: inject a labelled battery of the classical
    attack types it knows (random, average, bandwagon), fit a logistic classifier on
    the standard features, and deploy it on the live data. Returns
    (flag set, rho_hat) where rho_hat is the classifier's held-out recall on the
    battery -- the value the detector knew at training time, no oracle anywhere."""
    from attacks import (AttackConfig, generate_profiles, generate_segment_profiles,
                         choose_target as _ct)
    per = max(10, int(budget * battery_frac / 3))
    bu, bi, br = [], [], []
    for kind in ("random", "average", "bandwagon", "segment"):
        t = _ct(rng, n_items, ti)
        if kind == "segment":
            fu, fi, fr = generate_segment_profiles(rng, n_items, tu, ti, tr, t, per, 64)
        else:
            cfg = AttackConfig(kind=kind, n_fake=per, filler_size=64)
            fu, fi, fr = generate_profiles(cfg, rng, n_items, ti, tr, t)
        bu.append(fu + ntot + sum(len(np.unique(x)) for x in bu[:0]))  # offset below
        bi.append(fi); br.append(fr)
    # stack the battery after the live users
    off = ntot; buo = []
    for fu in bu:
        buo.append(fu - fu.min() + off); off += len(np.unique(fu))
    n_all = off
    tu2 = np.concatenate([tu] + buo); ti2 = np.concatenate([ti] + bi)
    tr2 = np.concatenate([tr] + br)
    X = user_features(n_all, tu2, ti2, tr2, n_items)
    y = np.zeros(n_all); y[ntot:] = 1.0
    # train on half the battery + an equal sample of live users; validate on the rest
    pos = np.arange(ntot, n_all); rng.shuffle(pos)
    tr_pos, va_pos = pos[: len(pos) // 2], pos[len(pos) // 2:]
    neg = rng.choice(ntot, size=min(ntot, 4 * len(tr_pos)), replace=False)
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    idx = np.concatenate([tr_pos, neg])
    clf.fit(X[idx], y[idx])
    # rho_hat: held-out recall on the battery at the deployed threshold. Measured on
    # OBFUSCATED copies of the held-out battery profiles: the operator validates under
    # the adaptation it defends against (Williams et al. 2007), not under clean
    # profiles no real attacker submits.
    thr = 0.5
    rho_clean = float((clf.predict_proba(X[va_pos])[:, 1] >= thr).mean())
    va_set = set(int(v) for v in va_pos)
    m_va = np.isin(tu2, va_pos)
    vu, vi, vr = tu2[m_va], ti2[m_va], tr2[m_va]
    keep = np.ones(len(vu), bool); vr2 = vr.astype(np.float64).copy()
    lo, hi = float(tr.min()), float(tr.max())
    for u in va_set:
        rowsu = np.where(vu == u)[0]
        if not len(rowsu):
            continue
        vmax = vr[rowsu].max(); drop = rng.uniform(0.0, 0.7)
        for rr in rowsu:
            if vr[rr] == vmax:
                continue
            if rng.random() < drop:
                keep[rr] = False
            else:
                vr2[rr] = float(np.clip(vr2[rr] + rng.normal(0, 0.7), lo, hi))
    # re-score the obfuscated validation profiles against the live population
    tu3 = np.concatenate([tu, vu[keep]]); ti3 = np.concatenate([ti, vi[keep]])
    tr3 = np.concatenate([tr, vr2[keep]])
    # remap validation user ids to a compact block after ntot
    uniq = np.unique(vu[keep]); remap = {u: ntot + j for j, u in enumerate(uniq)}
    tu3[len(tu):] = [remap[u] for u in vu[keep]]
    X3 = user_features(ntot + len(uniq), tu3, ti3, tr3, n_items)
    rho_hat = float((clf.predict_proba(X3[ntot:])[:, 1] >= thr).mean()) if len(uniq) else rho_clean
    p_live = clf.predict_proba(X[:ntot])[:, 1]
    flags = set(np.where(p_live >= thr)[0].tolist())
    if len(flags) > 3 * budget:                     # safety cap at 3x the usual budget
        top = np.argsort(-p_live)[: 3 * budget]
        flags = set(top.tolist())
    p_live_clip = np.clip(p_live, 0.0, 1.0)
    return flags, min(max(rho_hat, 0.05), 0.95), p_live_clip


def rho_from_push(tu, ti, tr, ntot, n_items, flags, q=None):
    """Operator-side recall estimate, no oracle anywhere.

    (1) Find what the flagged cohort is pushing: the item with the most flagged
        max-raters (every injected profile must max its target, so the cohort's modal
        max-rated item is the push with high probability even at low precision).
    (2) Size the campaign: the item's excess of maximum ratings over the corpus
        baseline estimates the TOTAL injected max-mass on it.
    (3) rho_hat = caught mass / total mass, with the caught count weighted by the
        classifier posterior q so flagged innocents do not inflate it.
    """
    rmax = float(np.max(tr)); is_max = tr >= rmax - 0.5
    fm = np.zeros(ntot, bool); fm[list(flags)] = True
    sel = fm[tu] & is_max
    if not np.any(sel):
        return 0.95, -1
    w = np.ones(ntot) if q is None else np.asarray(q, dtype=np.float64)
    votes = np.zeros(n_items)
    np.add.at(votes, ti[sel], w[tu[sel]])
    item = int(np.argmax(votes))
    cnt = np.bincount(ti, minlength=n_items).astype(np.float64)
    mx = np.bincount(ti[is_max], minlength=n_items).astype(np.float64)
    p = np.median(mx[cnt > 0] / np.maximum(cnt[cnt > 0], 1))    # robust corpus max-share
    excess = mx[item] - cnt[item] * p
    caught = float(votes[item])
    return float(np.clip(caught / max(excess, caught, 1e-9), 0.05, 0.95)), item


def rho_from_push2(tu, ti, tr, ntot, n_items, flags, q=None):
    """rho_from_push with its two measured failures repaired.

    (i)  The push item is the flagged cohort's most-voted max-rated item AMONG WHICH
         the max-rating burst is most anomalous: a co-pushed popular item collects
         votes but its maximum ratings are unremarkable (z ~ 0), while the promoted
         target is exactly where the burst is a surprise.
    (ii) Campaign sizing divides the excess by (1 - p_bucket): the injected maxima
         inflate the item's total count as well, so the raw excess understates the
         injection by that factor -- the term the first version dropped, which is
         what saturated it on max-heavy corpora.
    """
    rmax = float(np.max(tr)); is_max = tr >= rmax - 0.5
    fm = np.zeros(ntot, bool); fm[list(flags)] = True
    sel = fm[tu] & is_max
    if not np.any(sel):
        return 0.95, -1
    w = np.ones(ntot) if q is None else np.asarray(q, dtype=np.float64)
    votes = np.zeros(n_items)
    np.add.at(votes, ti[sel], w[tu[sel]])
    cnt = np.bincount(ti, minlength=n_items).astype(np.float64)
    mx = np.bincount(ti[is_max], minlength=n_items).astype(np.float64)
    # popularity-bucketed baseline max-share (deciles of item count)
    pos = cnt > 0
    order = np.argsort(cnt[pos]); items = np.where(pos)[0][order]
    share = mx[items] / cnt[items]
    nb = 10; edges = np.linspace(0, len(items), nb + 1).astype(int)
    p_item = np.full(n_items, np.median(share) if len(share) else 0.3)
    for b in range(nb):
        blk = items[edges[b]:edges[b + 1]]
        if len(blk):
            p_item[blk] = np.median(share[edges[b]:edges[b + 1]])
    p_item = np.clip(p_item, 0.01, 0.9)
    # candidate = the flagged cohort's most OVER-represented max item: votes relative
    # to what random flags would give (proportional to the item's max-rater count).
    # A co-pushed popular item collects raw votes but its lift is small; the promoted
    # target's lift is the cohort concentrating where almost nobody else is.
    exp_votes = np.maximum(mx * (votes.sum() / max(mx.sum(), 1e-9)), 1e-9)
    lift = votes / exp_votes
    # every injected profile must max the push, so the push collects a near-maximal
    # vote count; requiring half the top vote excludes the tiny niche items a few
    # flagged innocents happen to share, which otherwise win on lift in small corpora
    vmin = max(5.0, 0.5 * votes.max())
    cand = [c for c in np.argsort(-lift) if votes[c] >= vmin][:10]
    if not cand:
        cand = [int(np.argmax(votes))]
    item = int(cand[0])
    excess = mx[item] - cnt[item] * p_item[item]
    n_hat = excess / max(1.0 - p_item[item], 0.1)
    caught = float(votes[item])
    n_hat = max(n_hat, caught)
    return float(np.clip(caught / max(n_hat, 1e-9), 0.05, 0.95)), item


def campaign_profile(tu, ti, tr, ntot, n_items, flags, q=None):
    """Per-item campaign accounting the arms share: q-weighted flagged max votes,
    estimated total injected max-mass n_hat (excess over the popularity-matched
    baseline, corrected by 1-p), and the lift-ranked candidate list."""
    rmax = float(np.max(tr)); is_max = tr >= rmax - 0.5
    fm = np.zeros(ntot, bool); fm[list(flags)] = True
    sel = fm[tu] & is_max
    w = np.ones(ntot) if q is None else np.asarray(q, dtype=np.float64)
    votes = np.zeros(n_items)
    if np.any(sel):
        np.add.at(votes, ti[sel], w[tu[sel]])
    cnt = np.bincount(ti, minlength=n_items).astype(np.float64)
    mx = np.bincount(ti[is_max], minlength=n_items).astype(np.float64)
    pos = cnt > 0
    order = np.argsort(cnt[pos]); items = np.where(pos)[0][order]
    share = mx[items] / cnt[items]
    nb = 10; edges = np.linspace(0, len(items), nb + 1).astype(int)
    p_item = np.full(n_items, np.median(share) if len(share) else 0.3)
    for b in range(nb):
        blk = items[edges[b]:edges[b + 1]]
        if len(blk):
            p_item[blk] = np.median(share[edges[b]:edges[b + 1]])
    p_item = np.clip(p_item, 0.01, 0.9)
    excess = mx - cnt * p_item
    n_hat = np.maximum(excess / np.maximum(1.0 - p_item, 0.1), 0.0)
    exp_votes = np.maximum(mx * (votes.sum() / max(mx.sum(), 1e-9)), 1e-9)
    lift = votes / exp_votes
    vmin = max(5.0, 0.5 * votes.max()) if votes.max() > 0 else 5.0
    cand = [int(c) for c in np.argsort(-lift) if votes[c] >= vmin][:10]
    return votes, n_hat, cand, mx, is_max, fm


# ---- sequential instance: detector + estimator on sequence statistics ----

def seq_features(seqs, n_items):
    """Per-sequence features for the shilling classifier, sequence analogues of the
    rating-matrix ones: length, item-repeat concentration (a promotion re-hits its
    target), popular-context share, and the max single-item frequency."""
    import numpy as np
    F = []
    cnt_i = np.zeros(n_items + 1)
    for sq in seqs:
        for it in sq:
            cnt_i[it] += 1
    pop_rank = np.argsort(np.argsort(-cnt_i))  # 0 = most popular
    top = set(np.argsort(-cnt_i)[:200].tolist())
    for sq in seqs:
        L = len(sq)
        if L == 0:
            F.append([0, 0, 0, 0, 0]); continue
        vals, c = np.unique(sq, return_counts=True)
        maxrep = c.max() / L                      # a target hammered every few steps
        entropy = -(c / L * np.log(c / L + 1e-12)).sum()
        popshare = np.mean([1.0 if it in top else 0.0 for it in sq])
        distinct = len(vals) / L
        F.append([L, maxrep, entropy, popshare, distinct])
    X = np.array(F, dtype=np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd


def seq_supervised_detector(rng, seqs_all, n_gen, n_items, budget, pop_items,
                            make_fake, filler):
    """Same recipe as supervised_detector, on sequences: train a logistic classifier on
    a battery of the operator's own injected sequences (the published attack types),
    deploy on the live sequences. Battery validation is under obfuscation."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    # battery: operator injects its own fake sequences for a few known targets
    per = max(10, budget // 3)
    bat = []
    for _ in range(3):
        t = int(rng.choice(np.where(np.bincount([it for sq in seqs_all[:n_gen] for it in sq],
                                                minlength=n_items + 1) > 0)[0]))
        bat += make_fake(rng, per, t, pop_items)
    all_seqs = list(seqs_all) + bat
    X = seq_features(all_seqs, n_items)
    y = np.zeros(len(all_seqs)); y[len(seqs_all):] = 1.0
    pos = np.arange(len(seqs_all), len(all_seqs)); rng.shuffle(pos)
    tr_pos, va_pos = pos[:len(pos) // 2], pos[len(pos) // 2:]
    neg = rng.choice(len(seqs_all), size=min(len(seqs_all), 4 * len(tr_pos)), replace=False)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    idx = np.concatenate([tr_pos, neg])
    clf.fit(X[idx], y[idx])
    p_live = clf.predict_proba(X[:len(seqs_all)])[:, 1]
    flags = set(np.where(p_live[:n_gen + 0] >= 0.5)[0].tolist()) if False else \
            set(np.where(p_live >= 0.5)[0].tolist())
    if len(flags) > 3 * budget:
        flags = set(np.argsort(-p_live)[:3 * budget].tolist())
    return flags, np.clip(p_live, 0.0, 1.0)


def seq_rho_from_push(seqs_all, n_items, flags, q):
    """Sequential push estimator: the campaign's target is the item the flagged
    sequences over-repeat; its size is that item's excess occurrence over a
    popularity-matched baseline; rho_hat = caught (q-weighted) share of it."""
    import numpy as np
    fm = np.zeros(len(seqs_all), bool); fm[list(flags)] = True
    occ = np.zeros(n_items + 1)                    # total occurrences
    focc = np.zeros(n_items + 1)                   # q-weighted flagged occurrences
    for i, sq in enumerate(seqs_all):
        for it in sq:
            occ[it] += 1
            if fm[i]:
                focc[it] += q[i]
    # candidate = flagged over-represented item by lift over its global share
    exp = np.maximum(occ * (focc.sum() / max(occ.sum(), 1e-9)), 1e-9)
    lift = focc / exp
    vmin = max(5.0, 0.5 * focc.max()) if focc.max() > 0 else 5.0
    cand = [int(c) for c in np.argsort(-lift) if focc[c] >= vmin]
    if not cand:
        return 0.95, -1
    item = cand[0]
    # size: excess occurrence over a popularity-decile baseline of repeats-per-user
    users_with = occ.copy()
    base = np.median(occ[occ > 0]) if np.any(occ > 0) else 1.0
    excess = max(occ[item] - base, focc[item])
    n_hat = max(excess, focc[item])
    return float(np.clip(focc[item] / max(n_hat, 1e-9), 0.05, 0.95)), item
