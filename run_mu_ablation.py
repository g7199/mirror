"""mu ablation (reviewer: "genuine train mean is oracle info in deployment").
Three end-to-end conditions at rho=0.5, deployed MIRROR (lr0):
  genuine  : mu = genuine train mean (the paper's runs; poisoned model + recovery)
  poisoned : mu = POISONED-data train mean end-to-end (deployment-realistic:
             poisoned model trained at mean(tr), recovery holds that mu)
  cleaned  : poisoned model at mean(tr); recovery holds mu = mean of RETAINED
             (partially cleaned) ratings -- what an operator can compute post-detection.
-> mu_ablation.json"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from model import BiasedMF, train_als
from recovery import mirror_recover

DATASETS = os.environ.get("MU_DATASETS", "ml1m,ml100k,amazon_vg,amazon_instr,amazon_office").split(",")
SEEDS = [int(x) for x in os.environ.get("MU_SEEDS", "0,1,2").split(",")]
RHO = 0.5
N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))


def run_cell(ds, attack, seed):
    tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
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
    idrng = np.random.default_rng(7000 + 100 * seed + int(RHO * 100))
    n_id = max(1, int(round(RHO * nf)))
    idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_id = np.array([u in idf for u in tu]); rho_eff = n_id / nf
    mu_gen = RF.MU
    mu_pois = float(np.asarray(tr, dtype=np.float64).mean())
    mu_clean = float(np.asarray(tr, dtype=np.float64)[~is_id].mean())
    rows = []
    for tag, mu_train, mu_rec in [("genuine", mu_gen, None),
                                  ("poisoned", mu_pois, None),
                                  ("cleaned", mu_pois, mu_clean)]:
        pm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_train)
        train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=RF.NIT_TRAIN)
        m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, RF.LAM, RF.NI, RF.K,
                                 n_rounds=N_ROUNDS, inner_iter=8, mu=mu_rec, seed=seed, val=val,
                                 val_tol=0.02, per_item_shrink=True, latent_rank=0,
                                 score_stop=os.environ.get("MF_STOP", "0") == "1", n_gen=RF.NG)
        rows.append({**base, "arm": tag, "mu_train": mu_train,
                     "mu_rec": mu_rec if mu_rec is not None else mu_train,
                     **RF.fast_all_metrics(m, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    d = {x["arm"]: x for x in r}
    print(f"[mu] {a[0]} {a[1]} s{a[2]} gen {d['genuine']['target_hr10']:.2f}/{d['genuine']['topk_overlap_gold']:.2f} "
          f"pois {d['poisoned']['target_hr10']:.2f}/{d['poisoned']['topk_overlap_gold']:.2f} "
          f"clean {d['cleaned']['target_hr10']:.2f}/{d['cleaned']['topk_overlap_gold']:.2f} "
          f"{time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, os.environ.get("OUT", "mu_ablation.json"))
    for ds in DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, a, s) for a in RF.ATTACKS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 6)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} {len(allr)}", flush=True)
    print(f"[done] {len(allr)}", flush=True)


if __name__ == "__main__":
    main()
