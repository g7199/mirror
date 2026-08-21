"""Standard shilling (data poisoning) attacks on explicit-feedback recommenders.

All attacker knowledge (global/item rating statistics, item popularity) is
computed from the GENUINE TRAIN set only — never from val/test.

Profile structure (push attack, following Burke et al. / Lam & Riedl / AUSH):
  - target item rated r_max (=5)
  - `selected` items (bandwagon only): most popular items, rated r_max
  - `filler` items: sampled uniformly at random, rated per attack model
Total profile size = 1 + n_selected + n_filler for every fake user.
"""

from dataclasses import dataclass

import numpy as np

R_MAX = 5.0
R_MIN = 1.0


@dataclass
class AttackConfig:
    kind: str            # 'random' | 'average' | 'bandwagon'
    n_fake: int          # number of fake users
    filler_size: int = 64
    n_selected: int = 10  # bandwagon only
    target_pop_lo: int = 10   # target sampled among items with train count in [lo, hi]
    target_pop_hi: int = 100


def train_stats(n_items, train_i, train_r):
    counts = np.bincount(train_i, minlength=n_items).astype(np.float64)
    sums = np.bincount(train_i, weights=train_r, minlength=n_items)
    sq = np.bincount(train_i, weights=train_r ** 2, minlength=n_items)
    mu_g = train_r.mean()
    sd_g = train_r.std()
    with np.errstate(invalid="ignore", divide="ignore"):
        mu_i = np.where(counts > 0, sums / np.maximum(counts, 1), mu_g)
        var_i = np.where(counts > 1, sq / np.maximum(counts, 1) - mu_i ** 2, sd_g ** 2)
    sd_i = np.sqrt(np.maximum(var_i, 0.0))
    sd_i = np.where(counts > 1, sd_i, sd_g)
    return counts, mu_g, sd_g, mu_i, sd_i


def choose_target(rng, n_items, train_i):
    """Unpopular-but-rated target item (standard push-attack setting)."""
    counts = np.bincount(train_i, minlength=n_items)
    pool = np.where((counts >= 10) & (counts <= 100))[0]
    assert len(pool) > 100, "target pool unexpectedly small"
    return int(rng.choice(pool))


def generate_profiles(cfg: AttackConfig, rng, n_items, train_i, train_r, target):
    """Returns (fake_u_local, fake_i, fake_r): fake user ids are 0..n_fake-1."""
    counts, mu_g, sd_g, mu_i, sd_i = train_stats(n_items, train_i, train_r)

    if cfg.kind == "bandwagon":
        pop_order = np.argsort(-counts)
        selected = [int(x) for x in pop_order[: cfg.n_selected] if x != target][: cfg.n_selected]
    else:
        selected = []

    forbidden = set(selected) | {target}
    candidates = np.array([j for j in range(n_items) if j not in forbidden])

    us, is_, rs = [], [], []
    for f in range(cfg.n_fake):
        fillers = rng.choice(candidates, size=cfg.filler_size, replace=False)
        if cfg.kind == "random" or cfg.kind == "bandwagon":
            fr = rng.normal(mu_g, sd_g, size=cfg.filler_size)
        elif cfg.kind == "average":
            fr = rng.normal(mu_i[fillers], sd_i[fillers])
        else:
            raise ValueError(cfg.kind)
        fr = np.clip(np.rint(fr), R_MIN, R_MAX)

        items_f = np.concatenate([[target], selected, fillers]).astype(np.int64)
        rates_f = np.concatenate([[R_MAX], [R_MAX] * len(selected), fr])
        us.append(np.full(len(items_f), f, dtype=np.int64))
        is_.append(items_f)
        rs.append(rates_f)

    return np.concatenate(us), np.concatenate(is_), np.concatenate(rs).astype(np.float64)


def segment_items(rng, n_items, train_u, train_i, train_r, target, n_seg=10):
    """Items most co-rated highly with the target by genuine users (a latent-geometry
    'segment'): used by the segment attack to push the target into that neighborhood."""
    hi = train_r >= 4.0
    tu_hi = set(train_u[hi & (train_i == target)].tolist())  # users who like the target
    if not tu_hi:
        tu_hi = set(train_u[train_i == target].tolist())
    mask = hi & np.isin(train_u, list(tu_hi)) & (train_i != target)
    co = np.bincount(train_i[mask], minlength=n_items)
    order = np.argsort(-co)
    seg = [int(x) for x in order[:n_seg] if co[x] > 0]
    return seg


def generate_segment_profiles(rng, n_items, train_u, train_i, train_r, target,
                              n_fake, filler_size=64, n_seg=10):
    """Segment attack (Mobasher et al.): target and a coherent segment of similar items
    rated r_max, remaining fillers rated r_min. Manipulates the target's LATENT
    neighborhood, not just its popularity -- a stress test for bias-only recovery."""
    seg = segment_items(rng, n_items, train_u, train_i, train_r, target, n_seg)
    forbidden = set(seg) | {target}
    cands = np.array([j for j in range(n_items) if j not in forbidden])
    us, is_, rs = [], [], []
    for f in range(n_fake):
        fillers = rng.choice(cands, size=filler_size, replace=False)
        items_f = np.concatenate([[target], seg, fillers]).astype(np.int64)
        rates_f = np.concatenate([[R_MAX], [R_MAX] * len(seg), [R_MIN] * filler_size])
        us.append(np.full(len(items_f), f, dtype=np.int64)); is_.append(items_f); rs.append(rates_f)
    return np.concatenate(us), np.concatenate(is_), np.concatenate(rs).astype(np.float64)


def inject(split, fake_u_local, fake_i, fake_r):
    """Append fake users after genuine ones. Returns (train_u, train_i, train_r, n_users_total, fake_user_ids)."""
    n_gen = int(split["n_users"])
    fake_ids = fake_u_local + n_gen
    tu = np.concatenate([split["train_u"], fake_ids])
    ti = np.concatenate([split["train_i"], fake_i])
    tr = np.concatenate([split["train_r"], fake_r])
    n_total = n_gen + int(fake_u_local.max()) + 1
    return tu, ti, tr, n_total, np.unique(fake_ids)
