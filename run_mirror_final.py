"""Deployed MIRROR (guarded, per-item shrinkage) final grid: one mirror_recover call per
cell with val-RMSE early stopping -- the actual method's numbers. Also poisoned/gold/
retrain_partial/cure on the same poison. -> mirror_final.json."""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from model import BiasedMF, train_als, rmse
from recovery import cure_recover_guarded, mirror_recover

N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))
INNER = int(os.environ.get("MIRROR_INNER", 8))
VTOL = float(os.environ.get("MIRROR_VTOL", 0.02))
_lr = os.environ.get("LATENT_RANK", "0")
LATENT_RANK = None if _lr.lower() == "none" else int(_lr)
OUT = os.environ.get("OUT", "mirror_final.json")
SHRINK = os.environ.get("MIRROR_SHRINK", "1") != "0"   # 0 = MIRROR-Exact (unshrunk, theory-backed)


def run_cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
    mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" else float(np.asarray(tr, dtype=np.float64).mean())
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
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target)}
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
    rows = [{**base, "rho": None, "method": "gold", "val_rmse": None, **RF.fast_all_metrics(gm, target)},
            {**base, "rho": None, "method": "poisoned", "val_rmse": rmse(pm, *val), **RF.fast_all_metrics(pm, target)}]
    theta_star = pm.flat()
    for rho in RF.RHOS:
        idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
        n_id = max(1, int(round(rho * nf)))
        id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
        is_id = np.array([u in id_fakes for u in tu]); rho_eff = n_id / nf
        keep = ~is_id
        rmod = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
        t0 = time.time()
        train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed), n_iter=RF.NIT_RETRAIN, warm_start=theta_star)
        rows.append({**base, "rho": rho, "method": "retrain_partial", "t_recover": time.time() - t0,
                     "val_rmse": rmse(rmod, *val), **RF.fast_all_metrics(rmod, target)})
        mc, fclip, tc, gu = cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, rho_eff, RF.LAM, RF.NI, RF.K, RF.NIT_NEUT, val=val, tol=0.05, eps=RF.EPS, seed=seed)
        rows.append({**base, "rho": rho, "method": "cure", "gamma_used": float(gu), "t_recover": tc,
                     "val_rmse": rmse(mc, *val), **RF.fast_all_metrics(mc, target)})
        mm, secs, rounds = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K,
                                          n_rounds=N_ROUNDS, inner_iter=INNER, seed=seed, val=val,
                                          val_tol=VTOL, per_item_shrink=SHRINK, latent_rank=LATENT_RANK,
                                          score_stop=os.environ.get("MF_STOP", "1") == "1",
                                          val_rank_guard=(float(os.environ.get("VAL_RANK_GUARD", "0")) or None),
                                          n_gen=RF.NG,
                                          a_cap=(float(os.environ.get("A_CAP","0")) or None))
        rows.append({**base, "rho": rho, "method": "mirror", "rounds": rounds, "t_recover": secs,
                     "val_rmse": rmse(mm, *val), **RF.fast_all_metrics(mm, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[final] {a[0]} {a[1]} seed{a[2]} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, OUT)
    for ds in RF.DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, a, s) for a in RF.ATTACKS for s in RF.SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4)), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} done, {len(allr)} rows", flush=True)
    print(f"[done] {len(allr)} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
