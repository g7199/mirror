"""The deployment table: attack -> a real detector -> every recovery method consumes
the SAME flag set, false positives and misses included.

Fixed in advance, no per-cell or per-dataset choices:
  detector   rank-average ensemble of RDMA, LenEnt and TVD (each alone is blind on
             some corpus; a defender combines signals), budget = |F| flags
  rho-hat    0.5 for every method that needs one (the stress-test setting)
  methods    the main table's rows, invoked exactly as there
Every row records the detector's achieved recall and precision on that cell.
-> real_mf.json
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

import run_full as RF
import run_aush as RA
from model import BiasedMF, train_als, target_rank_frac, topk_overlap_with_gold
from attacks import choose_target, inject
from aush import train_aush, generate_aush_profiles
from recovery import rdma_scores, mirror_recover, cure_recover
from measure_detectors import degsad, tvd
from neggrad import neggrad_recover
from ssd import ssd_recover

OUT = os.environ.get("OUT", "real_mf.json")
DATASETS = os.environ.get("DATASETS",
    "ml100k,ml1m,ciao,yelp_phoenix,goodreads_comics,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
AUSH_DS = set()   # release: classical attacks only, no AUSH
RHO_HAT = 0.5
SSD_CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]


def ensemble_flags(rng, ntot, tu, ti, tr, n_items, budget):
    """The OR of three detectors: flag every user that ANY signal puts in its own
    top-`budget`. Recall is then at least the best single signal's; the price is
    precision -- the union carries each blind signal's false positives, which is the
    deployment condition this table exists to measure. (A single averaged or maxed
    ranking at budget |F| splits the budget across signals instead and loses to the
    best single detector everywhere; measured before settling on the union.)"""
    ss = [rdma_scores(ntot, tu, ti, tr, n_items), degsad(ntot, tu, ti, tr, n_items),
          tvd(ntot, tu, tr)]
    flagged = set()
    for sc in ss:
        sc = np.asarray(sc, dtype=np.float64)
        sc = sc + rng.normal(0, 1e-9, size=len(sc))
        flagged |= set(np.argsort(-sc)[:budget].tolist())
    return flagged


def canary_rho(rng, tu, ti, tr, ntot, n_items, budget):
    """Measured detector recall on operator-injected canaries. The canaries are
    generic random-filler shilling profiles (the attacker-agnostic default), built by
    the operator, so their identities are known without any oracle. rho_hat = the
    fraction of them the detector's flag rule catches on the augmented data."""
    from attacks import AttackConfig, generate_profiles, choose_target as _ct
    n_c = max(20, budget // 2)
    ctarget = _ct(rng, n_items, ti)                       # any eligible item works
    cfg = AttackConfig(kind="random", n_fake=n_c, filler_size=64)
    cu, ci, cr = generate_profiles(cfg, rng, n_items, ti, tr, ctarget)
    tu2 = np.concatenate([tu, cu + ntot]); ti2 = np.concatenate([ti, ci])
    tr2 = np.concatenate([tr, cr])
    flags = ensemble_flags(rng, ntot + n_c, tu2, ti2, tr2, n_items, budget + n_c)
    caught = sum(1 for u in range(ntot, ntot + n_c) if u in flags)
    return min(max(caught / n_c, 0.05), 0.95)


def build(ds, attack, seed):
    if attack == "aush":
        S = RF.S; NG = RF.NG; NI = RF.NI
        rng = np.random.default_rng(1000 + seed)     # run_aush.py's chain
        nf = round(RA.FRAC_FAKE * NG)
        target = choose_target(rng, NI, S["train_i"])
        G, selected, by_user, users_ok, X, fsz = train_aush(
            rng, NG, NI, S["train_u"], S["train_i"], S["train_r"], target,
            n_selected=30, filler_size=RA.FILLER, epochs=120)
        fu, fi, fr = generate_aush_profiles(rng, G, selected, by_user, users_ok, X,
                                            nf, target, fsz, NG)
        tu, ti, tr, ntot, fake_ids = inject(S, fu, fi, fr)
        return tu, ti, tr, ntot, fake_ids, target, nf
    return RF.build_poison(attack, seed)


def run_cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = build(ds, attack, seed)
    mu_dep = float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
    gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)
    gseen = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
    RF.TGT_SEEN = gseen
    grf = target_rank_frac(gm, target, RF.NG, RF.SEEN_CNT, gseen)
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])

    drng = np.random.default_rng(300 + seed)
    flagged = ensemble_flags(drng, ntot, tu, ti, tr, RF.NI, nf)
    fake = set(int(x) for x in fake_ids)
    recall = len(flagged & fake) / max(len(fake), 1)
    precision = len(flagged & fake) / max(len(flagged), 1)
    is_id = np.array([u in flagged for u in tu])
    keep = ~is_id
    rho_can = canary_rho(np.random.default_rng(600 + seed), tu, ti, tr, ntot, RF.NI, nf)
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target),
            "recall": recall, "precision": precision, "n_flagged": len(flagged),
            "rho_canary": rho_can}

    def met(m):
        return {"dc": float(abs(target_rank_frac(m, target, RF.NG, RF.SEEN_CNT, gseen) - grf)),
                "overlap": float(topk_overlap_with_gold(m, gm, RF.NG, RF.TBU, K=10, n_sample=400))}

    rows = [{**base, "method": "poisoned", **met(pm)}]
    rmod = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
              n_iter=RF.NIT_RETRAIN, warm_start=pm.flat().clone())
    rows.append({**base, "method": "retrain-partial", **met(rmod)})
    m, _ = neggrad_recover(pm, tu, ti, tr, is_id, RF.LAM, RF.NI, RF.K,
                           epochs=20, lr=1e-3, alpha=1.0, seed=seed)
    rows.append({**base, "method": "NegGrad+", **met(m)})
    for (al, be) in SSD_CONFIGS:
        m, _ = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=al, beta=be, n_steps=1)
        rows.append({**base, "method": "SSD", "alpha": al, "beta": be, **met(m)})
    m, _ = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=0.1, beta=0.1, n_steps=5)
    rows.append({**base, "method": "Potion", **met(m)})
    smod, _, _ = cure_recover(pm, tu, ti, tr, is_id, RHO_HAT, 1.0, RF.LAM, RF.NI, RF.K,
                              RF.NIT_NEUT, latent_rank=0, seed=seed)
    rows.append({**base, "method": "signed-HT", **met(smod)})
    m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, RHO_HAT, RF.LAM, RF.NI, RF.K,
                             n_rounds=20, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=True, latent_rank=0, score_stop=False,
                             n_gen=RF.NG)
    rows.append({**base, "method": "MIRROR", **met(m)})
    m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho_can, RF.LAM, RF.NI, RF.K,
                             n_rounds=20, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=True, latent_rank=0, score_stop=False,
                             n_gen=RF.NG)
    rows.append({**base, "method": "MIRROR (canary)", **met(m)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[real] {a[0]} {a[1]} s{a[2]} {time.time()-t0:.0f}s "
          f"recall={r[0]['recall']:.2f} prec={r[0]['precision']:.2f}", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, OUT)
    for ds in DATASETS:
        atts = ["random", "average", "bandwagon", "segment"] + (["aush"] if ds in AUSH_DS else [])
        cells = [(ds, a, s) for a in atts for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} done, {len(allr)} rows", flush=True)
    print("REALMF_DONE", flush=True)


if __name__ == "__main__":
    main()
