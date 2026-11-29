"""Detector-aware SACRIFICIAL-DECOY attack: the caught and missed poison cohorts
differ SYSTEMATICALLY, violating Assumption 1 (uniform identification).

Attacker injects nf fakes rating the target r_max: half are OBVIOUS decoys
(random-attack fillers -- high RDMA, meant to be caught) and half are SUBTLE
(average-attack fillers at item means -- low RDMA, meant to be missed). The
detector catches exactly the decoy cohort; the operator runs deployed MIRROR at
rho=0.5 as if identification were uniform. Question: graceful degradation or
amplification?  Arms: poisoned / retrain-partial / mirror (deployed lr0) /
mirror_uniform (oracle uniform catch at the same rho, for contrast).
-> decoy.json"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch

import run_full as RF
from attacks import AttackConfig, choose_target, generate_profiles, inject
from model import BiasedMF, train_als
from recovery import mirror_recover

DATASETS = os.environ.get("DECOY_DATASETS", "ml100k,amazon_vg").split(",")
SEEDS = [int(x) for x in os.environ.get("DECOY_SEEDS", "0,1,2,3,4").split(",")]
RHO = 0.5
N_ROUNDS = int(os.environ.get("MIRROR_ROUNDS", 20))


def build_decoy_poison(seed):
    rng = np.random.default_rng(1000 + seed)
    nf = round(RF.FRAC_FAKE * RF.NG)
    target = choose_target(rng, RF.NI, RF.S["train_i"])
    n_dec = nf // 2
    n_sub = nf - n_dec
    cfg_d = AttackConfig(kind="random", n_fake=n_dec, filler_size=RF.FILLER)
    fu_d, fi_d, fr_d = generate_profiles(cfg_d, rng, RF.NI, RF.S["train_i"], RF.S["train_r"], target)
    cfg_s = AttackConfig(kind="average", n_fake=n_sub, filler_size=RF.FILLER)
    fu_s, fi_s, fr_s = generate_profiles(cfg_s, rng, RF.NI, RF.S["train_i"], RF.S["train_r"], target)
    fu = np.concatenate([fu_d, fu_s + n_dec])          # decoys are local users [0, n_dec)
    fi = np.concatenate([fi_d, fi_s])
    fr = np.concatenate([fr_d, fr_s])
    tu, ti, tr, ntot, fake_ids = inject(RF.S, fu, fi, fr)
    decoy_ids = np.arange(RF.NG, RF.NG + n_dec)        # injected first -> lowest fake ids
    return tu, ti, tr, ntot, fake_ids, decoy_ids, target, nf


def run_cell(ds, seed):
    tu, ti, tr, ntot, fake_ids, decoy_ids, target, nf = build_decoy_poison(seed)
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
    base = {"dataset": ds, "seed": seed, "target": int(target), "nf": int(nf)}
    val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
    rows = [{**base, "method": "poisoned", **RF.fast_all_metrics(pm, target)}]
    # DECOY catch: exactly the obvious cohort (non-representative; rho_apparent=0.5)
    dec = set(int(x) for x in decoy_ids)
    is_id = np.array([u in dec for u in tu])
    # retrain-partial on decoy catch (identical to the main pipeline's arm)
    keep = ~is_id
    rm = BiasedMF(ntot, RF.NI, RF.K, RF.LAM, mu_dep)
    train_als(rm, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
              n_iter=RF.NIT_RETRAIN, warm_start=pm.flat())
    rows.append({**base, "method": "retrain_partial", **RF.fast_all_metrics(rm, target)})
    m, _, _ = mirror_recover(pm, tu, ti, tr, is_id, RHO, RF.LAM, RF.NI, RF.K,
                             n_rounds=N_ROUNDS, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                             per_item_shrink=True, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1",
                             n_gen=RF.NG)
    rows.append({**base, "method": "mirror_decoy", **RF.fast_all_metrics(m, target)})
    # ORACLE-UNIFORM contrast: same rho, uniform catch over all fakes
    idrng = np.random.default_rng(7000 + 100 * seed + int(RHO * 100))
    n_id = max(1, int(round(RHO * nf)))
    idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
    is_idu = np.array([u in idf for u in tu])
    mu_, _, _ = mirror_recover(pm, tu, ti, tr, is_idu, n_id / nf, RF.LAM, RF.NI, RF.K,
                               n_rounds=N_ROUNDS, inner_iter=8, seed=seed, val=val, val_tol=0.02,
                               per_item_shrink=True, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1",
                               n_gen=RF.NG)
    rows.append({**base, "method": "mirror_uniform", **RF.fast_all_metrics(mu_, target)})
    return rows


def _star(a):
    RF._init(a[0]); t0 = time.time(); r = run_cell(*a)
    d = {x["method"]: x for x in r}
    print(f"[decoy] {a[0]} s{a[1]} pois {d['poisoned']['target_hr10']:.2f} "
          f"retr {d['retrain_partial']['target_hr10']:.2f}/{d['retrain_partial']['topk_overlap_gold']:.2f} "
          f"decoy {d['mirror_decoy']['target_hr10']:.2f}/{d['mirror_decoy']['topk_overlap_gold']:.2f} "
          f"unif {d['mirror_uniform']['target_hr10']:.2f}/{d['mirror_uniform']['topk_overlap_gold']:.2f} "
          f"{time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RF.RESULTS, os.environ.get("OUT", "decoy.json"))
    for ds in DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            RF.train_gold(ds)
        cells = [(ds, s) for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 5)),
                                 mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)
        print(f"[checkpoint] {ds} {len(allr)}", flush=True)
    print(f"[done] {len(allr)}", flush=True)


if __name__ == "__main__":
    main()
