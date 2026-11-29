"""Target-participation sweep: how much of the method's strength comes from the
threat model's convenient corner (EVERY fake rates the target, all profiles the
same size, so the caught target count is deterministic)?

Two knobs, swept independently at rho=0.5 with the deployed MIRROR:
  (a) participation p in {1.00, 0.75, 0.50, 0.25}: each fake rates the target
      INDEPENDENTLY with probability p.  Identification stays uniform over fake
      profiles, so caught and missed cohorts remain exchangeable -- representativeness
      HOLDS -- but the caught target count is now random (its HT variance is no
      longer zero), which is exactly the corner the analysis exploits.
  (b) heterogeneous profile sizes: filler count drawn uniformly from
      [FILLER/2, 3*FILLER/2] per fake instead of a constant.
Arms per cell: poisoned / retrain_partial / mirror.  -> participation.json
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from attacks import AttackConfig, choose_target, generate_profiles, inject
from model import BiasedMF, train_als
from recovery import mirror_recover

DATASETS = os.environ.get("PT_DATASETS", "ml100k,ml1m,amazon_vg").split(",")
SEEDS = [int(x) for x in os.environ.get("PT_SEEDS", "0,1,2,3,4").split(",")]
PARTS = [float(x) for x in os.environ.get("PT_PARTS", "1.0,0.75,0.5,0.25").split(",")]
RHO = 0.5
N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))


def build(seed, part, hetero):
    """Standard average-attack profiles, then (a) drop the target rating from a
    (1-part) fraction of fakes, (b) optionally vary filler counts per fake."""
    rng = np.random.default_rng(1000 + seed)
    nf = round(RF.FRAC_FAKE * RF.NG)
    target = choose_target(rng, RF.NI, RF.S["train_i"])
    cfg = AttackConfig(kind="average", n_fake=nf, filler_size=RF.FILLER)
    fu, fi, fr = generate_profiles(cfg, rng, RF.NI, RF.S["train_i"], RF.S["train_r"], target)
    keep = np.ones(len(fu), dtype=bool)
    if part < 1.0:                       # independent target participation
        rates_target = rng.random(nf) < part
        tgt_rows = fi == target
        for u in range(nf):
            if not rates_target[u]:
                keep &= ~(tgt_rows & (fu == u))
    if hetero:                           # heterogeneous profile sizes
        lo, hi = RF.FILLER // 2, (3 * RF.FILLER) // 2
        want = rng.integers(lo, hi + 1, size=nf)
        for u in range(nf):
            rows = np.where((fu == u) & (fi != target) & keep)[0]
            if len(rows) > want[u]:
                drop = rng.choice(rows, size=len(rows) - want[u], replace=False)
                keep[drop] = False
    fu, fi, fr = fu[keep], fi[keep], fr[keep]
    tu, ti, tr, ntot, fake_ids = inject(RF.S, fu, fi, fr)
    return tu, ti, tr, ntot, fake_ids, target, nf


def run_cell(ds, part, hetero, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = build(seed, part, hetero)
    mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" \
        else float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
    gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)
    RF.TGT_SEEN = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
    with torch.no_grad():
        RF.GTP_TEST = gm.predict(RF.TEST_U, RF.TEST_I)
        gSm = RF._masked_scores(gm)
        srng = np.random.default_rng(9 + seed)
        RF.SAMPLE_UTOPK = torch.as_tensor(srng.choice(RF.NG, size=min(400, RF.NG), replace=False), dtype=torch.long, device=gSm.device)
        RF.GOLD_TOPK = torch.topk(gSm[RF.SAMPLE_UTOPK], 10, dim=1).indices.tolist()
        idxs = srng.choice(len(RF.S["test_u"]), size=min(3000, len(RF.S["test_u"])), replace=False)
        RF.SAMPLE_U = torch.as_tensor(RF.S["test_u"][idxs], dtype=torch.long, device=gSm.device)
        RF.SAMPLE_I = torch.as_tensor(RF.S["test_i"][idxs], dtype=torch.long, device=gSm.device)
        RF.GTP_SAMPLE = gm.predict(RF.SAMPLE_U, RF.SAMPLE_I)
    base = {"dataset": ds, "participation": part, "hetero": bool(hetero),
            "seed": seed, "target": int(target)}
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
    idrng = np.random.default_rng(7000 + 100 * seed + 50)
    n_id = max(1, int(round(RHO * nf)))
    idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_id = np.array([u in idf for u in tu]); rho_eff = n_id / nf
    rows = [{**base, "method": "poisoned", **RF.fast_all_metrics(pm, target)}]
    keep = ~is_id
    rm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(rm, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
              n_iter=RF.NIT_RETRAIN, warm_start=pm.flat())
    rows.append({**base, "method": "retrain_partial", **RF.fast_all_metrics(rm, target)})
    m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K,
                             n_rounds=N_ROUNDS, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=True, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1",
                             n_gen=RF.NG)
    rows.append({**base, "method": "mirror", **RF.fast_all_metrics(m, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    d = {x["method"]: x for x in r}
    print(f"[part] {a[0]} p={a[1]} het={a[2]} s{a[3]} pois {d['poisoned']['target_hr10']:.2f} "
          f"retr {d['retrain_partial']['target_hr10']:.2f} mir {d['mirror']['target_hr10']:.2f}"
          f"/ov{d['mirror']['topk_overlap_gold']:.2f} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, os.environ.get("OUT", "participation.json"))
    for ds in DATASETS:
        cells = [(ds, p, False, s) for p in PARTS for s in SEEDS]
        cells += [(ds, 1.0, True, s) for s in SEEDS]        # heterogeneous-size arm
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} {len(allr)}", flush=True)
    print(f"[done] {len(allr)}", flush=True)


if __name__ == "__main__":
    main()
