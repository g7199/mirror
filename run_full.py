"""Comprehensive evaluation for the WSDM revision.

Main rho-sweep: {ml1m, ml100k} x {random, average, bandwagon, segment} x 5 seeds
x rho in {.25,.5,.75,1}. Methods: gold, poisoned, retrain-partial,
CURE(gamma=1, clipped), CURE(gamma=rho, clipped). Full metric suite + wall-clock.

Recovery weights are CLIPPED per item (recovery.clipped_weights) so the debiased
Gram stays PD, and mu is recomputed under the weighted objective (so rho=1 exactly
reproduces the clean objective).
"""
import json, os, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from data import load_split
from model import (BiasedMF, train_als, rmse, target_hr_at_k, mean_target_pred,
                   ranking_metrics, target_rank_frac, nontarget_pred_shift, topk_overlap_with_gold)
from attacks import AttackConfig, choose_target, generate_profiles, generate_segment_profiles, inject
from recovery import cure_recover, cure_recover_guarded

K, LAM = 16, 20.0
NIT_TRAIN = int(os.environ.get("NIT_TRAIN", 150))
NIT_RETRAIN = int(os.environ.get("NIT_RETRAIN", 100))
NIT_NEUT = int(os.environ.get("NIT_NEUT", 40))
FRAC_FAKE, FILLER = 0.03, 64
EPS = 1.0
SEEDS = [int(x) for x in os.environ.get("RF_SEEDS", "0,1,2,3,4").split(",")]
ATTACKS = ["random", "average", "bandwagon", "segment"]
RHOS = [0.25, 0.5, 0.75, 1.0]
DATASETS = os.environ.get("DATASETS", "ml1m,ml100k,amazon_vg").split(",")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = os.environ.get("OUT", "sweep_full.json")


def gold_path(ds):
    return os.path.join(RESULTS, f"gold_{ds}.npz")


def train_gold(ds):
    s = load_split(ds); mu = float(s["train_r"].mean())
    torch.set_num_threads(16)
    m = BiasedMF(int(s["n_users"]), int(s["n_items"]), K, LAM, mu)
    train_als(m, s["train_u"], s["train_i"], s["train_r"], np.random.default_rng(0), n_iter=NIT_TRAIN)
    np.savez(gold_path(ds), genuine_flat=m.flat().cpu().numpy(), mu=mu,
             test_rmse=rmse(m, s["test_u"], s["test_i"], s["test_r"]))


# per-worker globals
S = MU = NG = NI = None; TBU = None; GOLD = None; SEEN_CNT = None


TR_U = TR_I = VAL_U = VAL_I = TEST_U = TEST_I = TEST_R = None


def _init(ds):
    global S, MU, NG, NI, TBU, GOLD, SEEN_CNT
    global TR_U, TR_I, VAL_U, VAL_I, TEST_U, TEST_I, TEST_R
    torch.set_num_threads(8)
    S = load_split(ds); NG = int(S["n_users"]); NI = int(S["n_items"]); MU = float(S["train_r"].mean())
    TBU = {}
    for u, i in zip(S["train_u"].tolist(), S["train_i"].tolist()):
        TBU.setdefault(u, set()).add(i)
    SEEN_CNT = np.array([len(TBU.get(u, ())) for u in range(NG)])
    g = np.load(gold_path(ds)); GOLD = torch.as_tensor(g["genuine_flat"])
    from model import DEV, DT
    m = S["train_u"] < NG
    TR_U = torch.as_tensor(S["train_u"][m], dtype=torch.long, device=DEV); TR_I = torch.as_tensor(S["train_i"][m], dtype=torch.long, device=DEV)
    VAL_U = torch.as_tensor(S["val_u"], dtype=torch.long, device=DEV); VAL_I = torch.as_tensor(S["val_i"], dtype=torch.long, device=DEV)
    TEST_U = torch.as_tensor(S["test_u"], dtype=torch.long, device=DEV); TEST_I = torch.as_tensor(S["test_i"], dtype=torch.long, device=DEV)
    TEST_R = torch.as_tensor(S["test_r"], device=DEV, dtype=DT)


def _masked_scores(model):
    """Full genuine-user score matrix with each user's train items set to -inf (once)."""
    sc = (model.mu + model.bu[:NG, None] + model.bi[None, :] + model.P[:NG] @ model.Q.T)
    sc[TR_U, TR_I] = -float("inf")
    return sc


# per-cell caches (set in run_cell)
GOLD_SMASK = GOLD_TOPK = SAMPLE_UTOPK = GTP_TEST = SAMPLE_U = SAMPLE_I = GTP_SAMPLE = TGT_SEEN = None


def fast_all_metrics(model, target):
    """All target + utility metrics from ONE model score build + the per-cell gold caches."""
    with torch.no_grad():
        Sm = _masked_scores(model)                       # (NG, NI), train masked
        raw_t = model.mu + model.bu[:NG] + model.bi[target] + (model.P[:NG] * model.Q[target]).sum(-1)
        keep = ~torch.as_tensor(TGT_SEEN, dtype=torch.bool, device=Sm.device)
        greater_t = (Sm > raw_t[:, None]).sum(1)
        ncand = (NI - torch.as_tensor(SEEN_CNT, device=Sm.device)).clamp(min=1)
        rankfrac = float((greater_t.double() / ncand)[keep].mean())
        hr10 = float(((greater_t < 10) & keep).double().sum() / keep.double().sum())
        hr20 = float(((greater_t < 20) & keep).double().sum() / keep.double().sum())
        Sg = Sm.clone(); Sg[VAL_U, VAL_I] = -float("inf")
        tscore = Sm[TEST_U, TEST_I]
        ranks = (Sg[TEST_U] > tscore[:, None]).sum(1)
        hit10 = (ranks < 10).double()
        gen_hr10 = float(hit10.mean()); gen_ndcg10 = float((hit10 / torch.log2(ranks.double() + 2)).mean())
        tm = torch.topk(Sm[SAMPLE_UTOPK], 10, dim=1).indices
        ov = 0.0
        for a, b in zip(tm.tolist(), GOLD_TOPK):
            sa, sb = set(a), set(b); ov += len(sa & sb) / len(sa | sb)
        overlap = ov / len(SAMPLE_UTOPK)
        p = model.predict(TEST_U, TEST_I)
        test_rmse = float(torch.sqrt(torch.mean((p - TEST_R) ** 2)))
        pred_rmse_gold = float(torch.sqrt(torch.mean((p - GTP_TEST) ** 2)))
        keep2 = SAMPLE_I != target
        shift = float((model.predict(SAMPLE_U[keep2], SAMPLE_I[keep2]) - GTP_SAMPLE[keep2]).abs().mean())
        tgt_pred = float(raw_t.mean())
    return {"target_hr10": hr10, "target_hr20": hr20, "target_rankfrac": rankfrac,
            "target_pred": tgt_pred, "test_rmse": test_rmse, "gen_hr10": gen_hr10,
            "gen_ndcg10": gen_ndcg10, "pred_rmse_gold": pred_rmse_gold,
            "nontarget_shift": shift, "topk_overlap_gold": overlap}


def build_poison(attack, seed):
    rng = np.random.default_rng(1000 + seed)
    nf = round(FRAC_FAKE * NG)
    target = choose_target(rng, NI, S["train_i"])
    if attack == "segment":
        fu, fi, fr = generate_segment_profiles(rng, NI, S["train_u"], S["train_i"], S["train_r"],
                                               target, nf, FILLER)
    else:
        cfg = AttackConfig(kind=attack, n_fake=nf, filler_size=FILLER)
        fu, fi, fr = generate_profiles(cfg, rng, NI, S["train_i"], S["train_r"], target)
    tu, ti, tr, ntot, fake_ids = inject(S, fu, fi, fr)
    return tu, ti, tr, ntot, fake_ids, target, nf


def all_metrics(m, gold_m, target, gtp, sample_u, sample_i):
    hr10, _ = target_hr_at_k(m, target, NG, TBU, K=10)
    hr20, _ = target_hr_at_k(m, target, NG, TBU, K=20)
    tgt_seen = np.array([target in TBU.get(u, ()) for u in range(NG)])
    rk = target_rank_frac(m, target, NG, SEEN_CNT, tgt_seen)
    rank_u = ranking_metrics(m, NG, S["train_u"], S["train_i"], S["val_u"], S["val_i"],
                             S["test_u"], S["test_i"], Ks=(10,))
    with torch.no_grad():
        p = m.predict(S["test_u"], S["test_i"])
    return {
        "target_hr10": hr10, "target_hr20": hr20, "target_rankfrac": rk,
        "target_pred": mean_target_pred(m, target, NG),
        "test_rmse": rmse(m, *(S["test_u"], S["test_i"], S["test_r"])),
        "gen_hr10": rank_u["hr@10"], "gen_ndcg10": rank_u["ndcg@10"],
        "pred_rmse_gold": float(torch.sqrt(torch.mean((p - gtp) ** 2))),
        "nontarget_shift": nontarget_pred_shift(m, gold_m, target, NG, sample_u, sample_i),
        "topk_overlap_gold": topk_overlap_with_gold(m, gold_m, NG, TBU, K=10, n_sample=400),
    }


def run_cell(ds, attack, seed):
    global GOLD_SMASK, GOLD_TOPK, SAMPLE_UTOPK, GTP_TEST, SAMPLE_U, SAMPLE_I, GTP_SAMPLE, TGT_SEEN
    tu, ti, tr, ntot, fake_ids, target, nf = build_poison(attack, seed)
    # DEPLOYABLE mu: the operator can only compute the mean of the data it has
    # (poisoned). MU_MODE=genuine reproduces the earlier oracle-mean runs.
    mu_dep = MU if os.environ.get("MU_MODE", "poisoned") == "genuine" \
        else float(np.asarray(tr, dtype=np.float64).mean())
    pm = BiasedMF(ntot, NI, K, LAM, mu_dep)
    t0 = time.time(); train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=NIT_TRAIN)
    t_full = time.time() - t0
    gm = BiasedMF(NG, NI, K, LAM, MU); gm.load_flat(GOLD)

    # per-cell gold caches (computed once, reused across all methods)
    TGT_SEEN = np.array([target in TBU.get(u, ()) for u in range(NG)])
    with torch.no_grad():
        GTP_TEST = gm.predict(TEST_U, TEST_I)
        gSm = _masked_scores(gm)
        srng = np.random.default_rng(9 + seed)
        SAMPLE_UTOPK = torch.as_tensor(srng.choice(NG, size=min(400, NG), replace=False), dtype=torch.long, device=gSm.device)
        GOLD_TOPK = torch.topk(gSm[SAMPLE_UTOPK], 10, dim=1).indices.tolist()
        idxs = srng.choice(len(S["test_u"]), size=min(3000, len(S["test_u"])), replace=False)
        SAMPLE_U = torch.as_tensor(S["test_u"][idxs], dtype=torch.long, device=gSm.device)
        SAMPLE_I = torch.as_tensor(S["test_i"][idxs], dtype=torch.long, device=gSm.device)
        GTP_SAMPLE = gm.predict(SAMPLE_U, SAMPLE_I)

    base = {"dataset": ds, "attack": attack, "seed": seed, "target": int(target),
            "t_full_retrain": t_full}
    rows = [{**base, "rho": None, "method": "gold", **fast_all_metrics(gm, target)},
            {**base, "rho": None, "method": "poisoned", **fast_all_metrics(pm, target)}]
    theta_star = pm.flat()

    for rho in RHOS:
        idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
        n_id = max(1, int(round(rho * nf)))
        id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
        is_id = np.array([u in id_fakes for u in tu])
        rho_eff = n_id / nf                            # fraction of fake USERS identified

        # baseline: retrain on D \ identified (exact removal of identified fraction)
        keep = ~is_id
        rmod = BiasedMF(ntot, NI, K, LAM, mu_dep)
        tr0 = time.time()
        train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
                  n_iter=NIT_RETRAIN, warm_start=theta_star)
        t_rp = time.time() - tr0
        rows.append({**base, "rho": rho, "method": "retrain_partial", "t_recover": t_rp,
                     **fast_all_metrics(rmod, target)})

        # CURE (gamma=rho): self-stabilizing guard (backs gamma off if the negative-weight
        # extrapolation would spike validation RMSE, e.g. on a sparse latent-attack cell)
        val = (S["val_u"], S["val_i"], S["val_r"])
        m, fclip, t_rec, g_used = cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, rho_eff,
                                                       LAM, NI, K, NIT_NEUT, val=val, tol=0.05,
                                                       eps=EPS, seed=seed)
        rows.append({**base, "rho": rho, "method": "cure", "gamma": float(rho_eff),
                     "gamma_used": float(g_used), "t_recover": t_rec, "frac_items_clipped": fclip,
                     **fast_all_metrics(m, target)})
        # ablations (unguarded, to show the raw behavior of the endpoints)
        for gamma, lrank, name in [(rho_eff, 1, "cure_latent"), (1.0, 0, "cure_ht"), (0.0, 0, "cure_gamma0")]:
            m, fclip, t_rec = cure_recover(pm, tu, ti, tr, is_id, rho_eff, gamma, LAM, NI, K,
                                           NIT_NEUT, latent_rank=lrank, eps=EPS, seed=seed)
            rows.append({**base, "rho": rho, "method": name, "gamma": float(gamma),
                         "latent_rank": lrank, "t_recover": t_rec, "frac_items_clipped": fclip,
                         **fast_all_metrics(m, target)})
    return rows


def _star(a):
    _init(a[0]); t0 = time.time(); r = run_cell(*a)
    print(f"[cell] {a[0]} {a[1]} seed{a[2]} {time.time()-t0:.0f}s", flush=True)
    return r


def main():
    allr = []
    outpath = os.path.join(RESULTS, OUT)
    for ds in DATASETS:                                   # per-dataset so partials survive
        if not os.path.exists(gold_path(ds)):
            print(f"[gold] {ds}", flush=True); train_gold(ds)
        cells = [(ds, a, s) for a in ATTACKS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4)), mp_context=mp.get_context("spawn")) as ex:
            for r in ex.map(_star, cells):
                allr.extend(r)
        json.dump(allr, open(outpath, "w"), indent=2)     # checkpoint after each dataset
        print(f"[checkpoint] {ds} done, {len(allr)} rows", flush=True)
    print(f"[done] {len(allr)} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
