"""SSD / Potion baseline grid on the 5 datasets (same poison/identification as run_mirror).
Runs a small (alpha,beta) grid per cell and keeps ALL configs; analysis picks SSD's
best-removal config per cell (a favorable, non-strawman comparison). -> ssd.json.
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from model import BiasedMF, train_als, rmse
from ssd import ssd_recover

CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]  # (alpha, beta)
POTION_STEPS = 5
OUT = os.environ.get("OUT", "ssd.json")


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
    rows = []
    for rho in RF.RHOS:
        idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
        n_id = max(1, int(round(rho * nf)))
        id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
        is_id = np.array([u in id_fakes for u in tu])
        for (al, be) in CONFIGS:
            m, sec = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=al, beta=be, n_steps=1)
            rows.append({**base, "rho": rho, "method": "ssd", "alpha": al, "beta": be, "t_recover": sec,
                         **RF.fast_all_metrics(m, target)})
        # Potion (iterate the best-active config)
        m, sec = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=0.1, beta=0.1, n_steps=POTION_STEPS)
        rows.append({**base, "rho": rho, "method": "potion", "alpha": 0.1, "beta": 0.1, "t_recover": sec,
                     **RF.fast_all_metrics(m, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[ssd] {a[0]} {a[1]} seed{a[2]} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, OUT)
    for ds in RF.DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, a, s) for a in RF.ATTACKS for s in RF.SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} done, {len(allr)} rows", flush=True)
    print(f"[done] {len(allr)} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
