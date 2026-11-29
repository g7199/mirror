"""RecEraser / SISA-style recommendation-unlearning baseline.

The canonical exact-unlearning recipe (SISA~\cite{bourtoule2021sisa},
RecEraser~\cite{chen2022receraser}): partition users into K disjoint shards, train an
independent sub-recommender per shard, and serve each user from its shard's model;
to delete data, retrain only the affected shard(s). We instantiate it with the same
biased-MF sub-models and, under partial identification, retrain exactly the shards
that contain an \emph{identified} fake user. Like retraining on cleaned data, this
removes only the identified fakes -- the unidentified remainder stays in its shard,
so the target stays promoted. This shows the partial-identification failure is not
specific to full retraining but general to exact-unlearning methods.
"""
import numpy as np
import torch

from model import BiasedMF, train_als, DEV, DT

K_SHARDS = 8


def _shard_of_users(n_users_total, K, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, K, size=n_users_total)


def _train_shard(shard_users, tu, ti, tr, n_items, k, lam, mu, n_iter, seed):
    """Train a biased-MF sub-model on one shard's interactions (all items)."""
    mask = np.isin(tu, shard_users)
    m = BiasedMF(int(tu.max()) + 1, n_items, k, lam, mu)
    if mask.sum() == 0:
        return m
    train_als(m, tu[mask], ti[mask], tr[mask], np.random.default_rng(seed), n_iter=n_iter)
    return m


def receraser_recover(tu, ti, tr, ntot, n_items, n_gen, fake_ids, id_fakes, k, lam, mu,
                      n_iter, seed, K=K_SHARDS):
    """Return per-genuine-user target scores after RecEraser recovery: each shard is a
    sub-model; shards containing an identified fake are retrained without it. A genuine
    user is scored by its own shard's sub-model. Returns (score_matrix n_gen x n_items,
    poisoned_score_matrix) for metric computation."""
    shard = _shard_of_users(ntot, K, seed)
    id_set = set(int(x) for x in id_fakes)
    # which shards contain an identified fake -> retrain those without the identified fakes
    shards_with_id = set(shard[u] for u in id_set)
    keep_edge = np.array([tu[e] not in id_set for e in range(len(tu))])

    def build(recover):
        scores = torch.full((n_gen, n_items), 0.0, device=DEV, dtype=DT)
        for s in range(K):
            su = np.where(shard == s)[0]
            gen_in_s = su[su < n_gen]
            if len(gen_in_s) == 0:
                continue
            # edges of this shard; drop identified fakes if this shard is retrained
            emask = np.isin(tu, su)
            if recover and s in shards_with_id:
                emask = emask & keep_edge
            m = BiasedMF(ntot, n_items, k, lam, mu)
            if emask.sum() > 0:
                train_als(m, tu[emask], ti[emask], tr[emask], np.random.default_rng(seed + s), n_iter=n_iter)
            with torch.no_grad():
                sc = m.mu + m.bu[gen_in_s, None] + m.bi[None, :] + m.P[gen_in_s] @ m.Q.T
            scores[torch.as_tensor(gen_in_s, dtype=torch.long, device=DEV)] = sc
        return scores

    return build(recover=True), build(recover=False)


def target_metrics(scores, target, seen_counts, tgt_seen, train_rows_gen):
    """Target rank-frac (unseen) and HR@10 over genuine users from a score matrix."""
    scores = scores.clone()
    ru, ri = train_rows_gen
    scores[ru, ri] = -float("inf")
    tv = scores[:, target]
    greater = (scores > tv[:, None]).sum(1).double()
    ncand = (scores.shape[1] - torch.as_tensor(seen_counts, device=scores.device)).clamp(min=1)
    keep = ~torch.as_tensor(tgt_seen, dtype=torch.bool, device=scores.device)
    rankfrac = float((greater / ncand)[keep].mean())
    hr10 = float(((greater < 10) & keep).double().sum() / keep.double().sum())
    return rankfrac, hr10


# ---------------------------------------------------------------------------
# Faithful-in-spirit RecEraser: balanced k-means sharding (on base-MF user
# factors) + per-user learned aggregation over ALL shard predictions.
# Honest scope: the original learns attention networks over interaction-balanced
# shards; we reproduce its two mechanisms (balanced collaborative sharding,
# learned per-user aggregation) with ridge-fit per-user weights.
# ---------------------------------------------------------------------------
def _balanced_kmeans_users(P, K, seed, n_iter=15):
    """Balanced k-means on user factors: capacity ceil(n/K) per shard."""
    n = P.shape[0]
    rng = np.random.default_rng(seed)
    cap = int(np.ceil(n / K))
    C = P[rng.choice(n, K, replace=False)].copy()
    assign = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        d = ((P[:, None, :] - C[None, :, :]) ** 2).sum(-1)      # (n,K)
        order = np.argsort(d.min(1))                             # confident first
        counts = np.zeros(K, dtype=np.int64)
        for u in order:
            for s in np.argsort(d[u]):
                if counts[s] < cap:
                    assign[u] = s; counts[s] += 1; break
        for s in range(K):
            if (assign == s).any():
                C[s] = P[assign == s].mean(0)
    return assign


def receraser_faithful_recover(tu, ti, tr, ntot, n_items, n_gen, fake_ids, id_fakes,
                               k, lam, mu, n_iter, seed, K=K_SHARDS, agg_ridge=1.0):
    """Balanced-shard + learned-aggregation RecEraser. Returns (recovered, poisoned)
    n_gen x n_items score matrices. Aggregation: per genuine user, ridge-fit weights
    w in R^K over the K shard predictions of that user's TRAIN ratings."""
    base = BiasedMF(ntot, n_items, k, lam, mu)
    train_als(base, tu, ti, tr, np.random.default_rng(seed), n_iter=max(10, n_iter // 3))
    shard = _balanced_kmeans_users(base.P.detach().cpu().numpy(), K, seed)
    id_set = set(int(x) for x in id_fakes)
    shards_with_id = set(shard[u] for u in id_set)
    keep_edge = np.array([tu[e] not in id_set for e in range(len(tu))])

    def build(recover):
        # all K shard models score ALL genuine users (aggregation needs every shard)
        shard_scores = []
        for s in range(K):
            su = np.where(shard == s)[0]
            emask = np.isin(tu, su)
            if recover and s in shards_with_id:
                emask = emask & keep_edge
            m = BiasedMF(ntot, n_items, k, lam, mu)
            if emask.sum() > 0:
                train_als(m, tu[emask], ti[emask], tr[emask],
                          np.random.default_rng(seed + s), n_iter=n_iter)
            with torch.no_grad():
                sc = m.mu + m.bu[:n_gen, None] + m.bi[None, :] + m.P[:n_gen] @ m.Q.T
            shard_scores.append(sc)
        S = torch.stack(shard_scores, 0)                          # (K, n_gen, n_items)
        # per-user ridge aggregation on train ratings
        gen_mask = tu < n_gen
        gu, gi, gr = tu[gen_mask], ti[gen_mask], tr[gen_mask]
        preds = S[:, gu, gi]                                      # (K, n_edges)
        gu_t = torch.as_tensor(gu, dtype=torch.long, device=DEV)
        X = preds.T                                               # (n_edges, K)
        y = torch.as_tensor(gr, device=DEV, dtype=DT)
        # segmented per-user normal equations via index_add (vectorized)
        A = torch.zeros(n_gen, K, K, device=DEV, dtype=DT)
        b = torch.zeros(n_gen, K, device=DEV, dtype=DT)
        A.index_add_(0, gu_t, torch.einsum('ek,el->ekl', X, X))
        b.index_add_(0, gu_t, X * y[:, None])
        A += agg_ridge * torch.eye(K, device=DEV, dtype=DT)[None]
        W = torch.linalg.solve(A, b)                              # (n_gen, K)
        return torch.einsum('uk,kui->ui', W, S)

    return build(recover=True), build(recover=False)
