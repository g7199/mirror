"""Run the relabel-and-finetune baselines (SalUn/bad-teacher/NPO/SCRUB) + DITaR-style
false-positive prune on the Table-1 grid at rho=0.5, same S-hat as MIRROR, same budget.
-> relabel.json. Tests whether MIRROR's estimand-pinned relabel beats heuristic ones."""
import json, os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
import run_full as RF
from model import BiasedMF, train_als
from relabel_baselines import relabel_recover
N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))

MODES = ["salun", "badteacher", "npo", "scrub"]
OUT = os.environ.get("OUT", "relabel.json")


def run_cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
    mu_dep = RF.MU if os.environ.get("MU_MODE","poisoned")=="genuine" else float(np.asarray(tr, dtype=np.float64).mean())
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
    rows = []
    rho = 0.5
    idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
    n_id = max(1, int(round(rho * nf)))
    id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_id = np.array([u in id_fakes for u in tu]); rho_eff = n_id / nf
    for mode in MODES:
        m = relabel_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K, mode,
                            n_rounds=N_ROUNDS, inner_iter=8, seed=seed, val=val, val_tol=0.02)
        rows.append({**base, "rho": rho, "method": mode, **RF.fast_all_metrics(m, target)})
    return rows


def _star(a):
    RF._init(a[0]); r = run_cell(*a)
    print(f"[relabel] {a[0]} {a[1]} s{a[2]}", flush=True)
    return r


def main():
    allr = []
    for ds in RF.DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, at, s) for at in RF.ATTACKS for s in RF.SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3)), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(os.path.join(RF.RESULTS, OUT), "w"), indent=2)
        print(f"[checkpoint] {ds}: {len(allr)} rows", flush=True)
    print(f"[done] {len(allr)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
