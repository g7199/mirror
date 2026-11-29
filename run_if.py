"""Influence-function baseline (honest comparison, reviewer request).
Same poisoned models / identified sets as run_full (same seeds), on ml1m + ml100k.
Reports 1-step IF and 3-step iterated IF: target metrics, utility, runtime.
Uses exact autograd HVP + damped CG (influence.py). Expensive -> fewer configs."""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

from data import load_split
from model import (BiasedMF, train_als, rmse, target_hr_at_k, target_rank_frac,
                   topk_overlap_with_gold, ranking_metrics)
from attacks import AttackConfig, choose_target, generate_profiles, generate_segment_profiles, inject
from influence import influence_recover, iterative_neutralize

K, LAM = 16, 20.0
DAMP = float(os.environ.get("DAMP", 10.0))
CGMAX = int(os.environ.get("CGMAX", 300))
NIT_TRAIN = int(os.environ.get("NIT_TRAIN", 150))
FRAC_FAKE, FILLER = 0.03, 64
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
ATTACKS = ["random", "average", "bandwagon", "segment"]
RHOS = [float(x) for x in os.environ.get("RHOS", "0.25,0.5,0.75,1.0").split(",")]
DATASETS = os.environ.get("DATASETS", "ml1m,ml100k").split(",")
OUT = os.environ.get("OUT", "if_baseline.json")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

S = MU = NG = NI = TBU = GOLD = SEENC = None


def _init(ds):
    global S, MU, NG, NI, TBU, GOLD, SEENC
    torch.set_num_threads(8)
    S = load_split(ds); NG = int(S["n_users"]); NI = int(S["n_items"]); MU = float(S["train_r"].mean())
    TBU = {}
    for u, i in zip(S["train_u"].tolist(), S["train_i"].tolist()):
        TBU.setdefault(u, set()).add(i)
    SEENC = np.array([len(TBU.get(u, ())) for u in range(NG)])
    GOLD = torch.as_tensor(np.load(os.path.join(RESULTS, f"gold_{ds}.npz"))["genuine_flat"])


def _poison(attack, seed):
    rng = np.random.default_rng(1000 + seed); nf = round(FRAC_FAKE * NG)
    target = choose_target(rng, NI, S["train_i"])
    if attack == "segment":
        fu, fi, fr = generate_segment_profiles(rng, NI, S["train_u"], S["train_i"], S["train_r"], target, nf, FILLER)
    else:
        fu, fi, fr = generate_profiles(AttackConfig(attack, nf, FILLER), rng, NI, S["train_i"], S["train_r"], target)
    tu, ti, tr, ntot, fake_ids = inject(S, fu, fi, fr)
    return tu, ti, tr, ntot, fake_ids, target, nf


def _met(m, target, gm):
    seen = np.array([target in TBU.get(u, ()) for u in range(NG)])
    hr, _ = target_hr_at_k(m, target, NG, TBU, K=10)
    return {"target_hr10": hr, "target_rankfrac": target_rank_frac(m, target, NG, SEENC, seen),
            "topk_overlap_gold": topk_overlap_with_gold(m, gm, NG, TBU, 10, 400),
            "gen_ndcg10": ranking_metrics(m, NG, S["train_u"], S["train_i"], S["val_u"], S["val_i"], S["test_u"], S["test_i"])["ndcg@10"],
            "test_rmse": rmse(m, S["test_u"], S["test_i"], S["test_r"])}


def cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = _poison(attack, seed)
    mu_dep = MU if os.environ.get("MU_MODE", "poisoned") == "genuine" else float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, NI, K, LAM, mu_dep); train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=NIT_TRAIN)
    ts = pm.flat()
    gm = BiasedMF(NG, NI, K, LAM, MU); gm.load_flat(GOLD)  # gold keeps genuine mu
    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target)}
    rows = []
    for rho in RHOS:
        idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
        n_id = max(1, int(round(rho * nf)))
        id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
        mask = np.array([u in id_fakes for u in tu])
        S_hat = (tu[mask], ti[mask], tr[mask]); rho_eff = mask.sum() / len(fake_ids)
        # 1-step IF
        t0 = time.time()
        rec = influence_recover(pm, ts, (tu, ti, tr), S_hat, max(rho_eff, 1e-3), damping=DAMP, cg_maxiter=CGMAX)
        t1 = time.time() - t0
        m1 = BiasedMF(ntot, NI, K, LAM, mu_dep); m1.load_flat(rec["theta_neutralize"])
        rows.append({**base, "rho": rho, "method": "if_1step", "t_recover": t1, **_met(m1, target, gm)})
        # faithful IFRU (Zhang et al. 2023): plain influence-unlearn of the identified set
        # (theta + H^{-1} g_hat); for MF the spillover term is null, so this IS IFRU.
        mifru = BiasedMF(ntot, NI, K, LAM, mu_dep); mifru.load_flat(rec["theta_unlearn"])
        rows.append({**base, "rho": rho, "method": "ifru", "t_recover": t1, **_met(mifru, target, gm)})
        # 3-step iterated IF (optional; slow)
        if os.environ.get("SKIP_ITER3", "0") != "1":
            t0 = time.time()
            th, _ = iterative_neutralize(pm, ts, (tu, ti, tr), S_hat, max(rho_eff, 1e-3), damping=DAMP, n_steps=3, cg_maxiter=CGMAX)
            t2 = time.time() - t0
            mi = BiasedMF(ntot, NI, K, LAM, mu_dep); mi.load_flat(th)
            rows.append({**base, "rho": rho, "method": "if_iter3", "t_recover": t2, **_met(mi, target, gm)})
    return rows


def _star(a):
    _init(a[0]); t0 = time.time(); r = cell(*a)
    print(f"[if] {a[0]} {a[1]} seed{a[2]} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    cells = [(ds, a, s) for ds in DATASETS for a in ATTACKS for s in SEEDS]
    allr = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_star, cells):
            allr.extend(r)
    json.dump(allr, open(os.path.join(RESULTS, OUT), "w"), indent=2)
    print(f"[done] {len(allr)} rows", flush=True)


if __name__ == "__main__":
    main()
