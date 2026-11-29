"""Round-2 review fixes needing compute (rho=0.5, Table-1 protocol):
  (1) Potion-style iterated SSD over the SAME (alpha,beta) grid as SSD, per-cell best
      -> removes the SSD-vs-Potion tuning asymmetry (M9).
  (2) NegGrad small (lr, epochs, alpha) grid, per-cell best-removal (M11).
  (3) signed-HT with the SAME per-item shrinkage a_i as MIRROR (clip only where the
      count clip binds) -> deconfounds the Q3 'placement matters' ablation (M17).
  (4) signed-HT guard tolerance aligned at 2% (M-minor 7).
-> round2fix.json
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from model import BiasedMF, train_als, rmse
from ssd import ssd_recover
from neggrad import neggrad_recover
from recovery import cure_recover_guarded

POTION_CONFIGS = [(0.1, 0.1), (0.1, 1.0), (1.0, 0.1), (1.0, 1.0)]
NEG_CONFIGS = [(0.001, 20, 1.0), (0.001, 40, 1.0), (0.003, 20, 1.0), (0.001, 20, 2.0)]


def signed_ai_recover(pm, tu, ti, tr, is_id, rho_eff, lam, n_items, k, n_iter, eps=1.0, seed=0):
    """Signed-HT weighted ALS with MIRROR's per-item shrinkage a_i in place of the
    global gamma=rho: w_id,i = max(-a_i, count-clip lower bound)."""
    a = (1.0 - rho_eff) / rho_eff
    n_obs = np.bincount(ti, minlength=n_items).astype(np.float64)
    n_id = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
    ai = np.clip(a * (n_id - rho_eff) / np.maximum(n_id + 1.0 - rho_eff, 1e-9), 0.0, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        lower = np.where(n_id > 0, (eps - lam - (n_obs - n_id)) / np.maximum(n_id, 1e-9), 0.0)
    w_item = np.maximum(-ai, lower)
    w = np.ones(len(tu)); w[is_id] = w_item[ti[is_id]]
    frozen = np.unique(tu[is_id])
    mu_w = float((w * tr).sum() / w.sum())
    m = BiasedMF(pm.n_users, n_items, k, lam, mu_w)
    train_als(m, tu, ti, tr, np.random.default_rng(seed), n_iter=n_iter,
              warm_start=pm.flat().clone(), w=w, frozen_users=frozen, freeze_mode="zero")
    return m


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
    rho = 0.5
    idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
    n_id = max(1, int(round(rho * nf)))
    id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_id = np.array([u in id_fakes for u in tu]); rho_eff = n_id / nf
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
    base = {"dataset": ds, "attack": attack, "seed": seed, "rho": rho, "target": int(target)}
    rows = []
    for (al, be) in POTION_CONFIGS:
        m, _ = ssd_recover(pm, tu, ti, tr, is_id, RF.NI, RF.K, alpha=al, beta=be, n_steps=5)
        rows.append({**base, "method": "potion", "alpha": al, "beta": be, **RF.fast_all_metrics(m, target)})
    for (lr, ep, alp) in NEG_CONFIGS:
        m, _secs = neggrad_recover(pm, tu, ti, tr, is_id, RF.LAM, RF.NI, RF.K, epochs=ep, lr=lr,
                                   alpha=alp, val=val, seed=seed)
        rows.append({**base, "method": "neggrad", "lr": lr, "ep": ep, "ng_alpha": alp,
                     **RF.fast_all_metrics(m, target)})
    m = signed_ai_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K, RF.NIT_NEUT, eps=RF.EPS, seed=seed)
    rows.append({**base, "method": "signed_ai", **RF.fast_all_metrics(m, target)})
    m, fclip, tc, gu = cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, rho_eff, RF.LAM,
                                            RF.NI, RF.K, RF.NIT_NEUT, val=val, tol=0.02,
                                            eps=RF.EPS, seed=seed)
    rows.append({**base, "method": "cure_tol2", "gamma_used": float(gu), **RF.fast_all_metrics(m, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[r2fix] {a[0]} {a[1]} s{a[2]} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, os.environ.get("OUT", "round2fix.json"))
    for ds in RF.DATASETS:
        cells = [(ds, a, s) for a in RF.ATTACKS for s in RF.SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} {len(allr)}", flush=True)
    print(f"[done] {len(allr)}", flush=True)


if __name__ == "__main__":
    main()
