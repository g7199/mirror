"""S1 empirical check: MIRROR-XF (cross-fitted reflection, theorem-grade construction)
vs deployed MIRROR on the main grid at rho=0.5. Expect negligible loss. -> xf.json"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from model import BiasedMF, train_als
from recovery import mirror_recover

RHO = 0.5
SEEDS = [int(x) for x in os.environ.get("MT_SEEDS", "0,1,2,3,4").split(",")]
DATASETS = os.environ.get("MT_DATASETS", "ml1m,ml100k,amazon_vg,yelp_phoenix,goodreads_comics").split(",")
N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))


def run_cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
    mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" else float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
    gm = BiasedMF(RF.NG, RF.NI, RF.K, RF.LAM, RF.MU); gm.load_flat(RF.GOLD)  # gold keeps genuine mu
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
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target)}
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
    idrng = np.random.default_rng(7000 + 100 * seed + int(RHO * 100))
    n_id = max(1, int(round(RHO * nf)))
    idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_id = np.array([u in idf for u in tu]); rho_eff = n_id / nf
    rows = []
    common = dict(n_rounds=N_ROUNDS, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                  per_item_shrink=True, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1", n_gen=RF.NG)
    m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K, **common)
    rows.append({**base, "rho": RHO, "method": "mirror", **RF.fast_all_metrics(m, target)})
    sm, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K,
                              signed_mode=True, **common)
    rows.append({**base, "rho": RHO, "method": "signed_matched", **RF.fast_all_metrics(sm, target)})
    keep = ~is_id
    rmod = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
              n_iter=RF.NIT_RETRAIN, warm_start=pm.flat().clone())
    rows.append({**base, "rho": RHO, "method": "retrain_partial", **RF.fast_all_metrics(rmod, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    mi = [x for x in r if x["method"] == "mirror"][0]
    sg = [x for x in r if x["method"] == "signed_matched"][0]
    rt = [x for x in r if x["method"] == "retrain_partial"][0]
    print(f"[mt] {a[0]} {a[1]} s{a[2]} mirror {mi['target_hr10']:.2f}/{mi['topk_overlap_gold']:.2f} "
          f"signedM {sg['target_hr10']:.2f}/{sg['topk_overlap_gold']:.2f} "
          f"retrain {rt['target_hr10']:.2f} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, os.environ.get("OUT", "matched.json"))
    for ds in DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, a, s) for a in RF.ATTACKS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} {len(allr)}", flush=True)
    print(f"[done] {len(allr)}", flush=True)


if __name__ == "__main__":
    main()
