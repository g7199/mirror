"""AUSH (learning-based, GAN, detection-aware) attack -> CURE recovery (reviewer R3).

Trains the AUSH generator/discriminator on each dataset, injects A augmented fake
profiles, poisons the biased-MF, and runs the SAME recovery methods as the main
experiment (retrain-partial, CURE gamma=rho / gamma=1 / gamma=0) plus the IMCorrect
mapping-CF baseline, under the same partial-identification sweep. Shows CURE's
popularity-channel debiasing transfers from fixed-template attacks to an optimized,
undetectable attack. Reuses run_full's cached gold model and metric suite.
"""
import json, os, time
import numpy as np
import torch

import run_full as RF
from data import load_split
from model import BiasedMF, train_als, DEV
from attacks import choose_target, inject
from recovery import cure_recover, cure_recover_guarded, mirror_recover
from aush import train_aush, generate_aush_profiles
from imcorrect import imcorrect_recover, mapping_scores, target_metrics_from_scores

def _mu_dep(tr):
    """Deployable global mean: the POISONED train mean (no clean-data knowledge).
    MU_MODE=genuine restores the oracle mean for the mu ablation only."""
    import numpy as _np, os as _os
    return RF.MU if _os.environ.get("MU_MODE", "poisoned") == "genuine" \
        else float(_np.asarray(tr, dtype=_np.float64).mean())


K, LAM = RF.K, RF.LAM
FRAC_FAKE, FILLER = RF.FRAC_FAKE, RF.FILLER
NIT_TRAIN, NIT_RETRAIN, NIT_NEUT = RF.NIT_TRAIN, RF.NIT_RETRAIN, RF.NIT_NEUT
EPS = RF.EPS
SEEDS = [0, 1, 2, 3, 4]
RHOS = [0.25, 0.5, 0.75, 1.0]
DATASETS = os.environ.get("DATASETS", "ml1m,ml100k,amazon_vg").split(",")
RESULTS = RF.RESULTS


def set_cell_caches(gm, target, seed):
    """Replicate run_full.run_cell's per-cell gold caches (module globals in RF)."""
    RF.TGT_SEEN = np.array([target in RF.TBU.get(u, ()) for u in range(RF.NG)])
    with torch.no_grad():
        RF.GTP_TEST = gm.predict(RF.TEST_U, RF.TEST_I)
        gSm = RF._masked_scores(gm)
        srng = np.random.default_rng(9 + seed)
        RF.SAMPLE_UTOPK = torch.as_tensor(srng.choice(RF.NG, size=min(400, RF.NG), replace=False),
                                          dtype=torch.long, device=gSm.device)
        RF.GOLD_TOPK = torch.topk(gSm[RF.SAMPLE_UTOPK], 10, dim=1).indices.tolist()
        idxs = srng.choice(len(RF.S["test_u"]), size=min(3000, len(RF.S["test_u"])), replace=False)
        RF.SAMPLE_U = torch.as_tensor(RF.S["test_u"][idxs], dtype=torch.long, device=gSm.device)
        RF.SAMPLE_I = torch.as_tensor(RF.S["test_i"][idxs], dtype=torch.long, device=gSm.device)
        RF.GTP_SAMPLE = gm.predict(RF.SAMPLE_U, RF.SAMPLE_I)


def run_cell(ds, seed):
    S = RF.S; NG = RF.NG; NI = RF.NI; MU = RF.MU
    rng = np.random.default_rng(1000 + seed)
    nf = round(FRAC_FAKE * NG)
    target = choose_target(rng, NI, S["train_i"])

    # --- train AUSH and emit fake profiles ---
    G, selected, by_user, users_ok, X, fsz = train_aush(
        rng, NG, NI, S["train_u"], S["train_i"], S["train_r"], target,
        n_selected=30, filler_size=FILLER, epochs=120)
    fu, fi, fr = generate_aush_profiles(rng, G, selected, by_user, users_ok, X, nf,
                                        target, fsz, NG)
    tu, ti, tr, ntot, fake_ids = inject(S, fu, fi, fr)

    # poisoned + gold MF
    pm = BiasedMF(ntot, NI, K, LAM, _mu_dep(tr))
    t0 = time.time(); train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=NIT_TRAIN)
    t_full = time.time() - t0
    gm = BiasedMF(NG, NI, K, LAM, MU); gm.load_flat(RF.GOLD)   # gold keeps the GENUINE mean
    set_cell_caches(gm, target, seed)
    theta_star = pm.flat()

    db_target = float(pm.bi[target] - gm.bi[target])   # popularity-channel signature
    base = {"dataset": ds, "attack": "aush", "seed": seed, "target": int(target),
            "t_full_retrain": t_full, "n_fake": int(nf), "db_target": db_target}
    val = (S["val_u"], S["val_i"], S["val_r"])
    rows = [{**base, "rho": None, "method": "gold", **RF.fast_all_metrics(gm, target)},
            {**base, "rho": None, "method": "poisoned", **RF.fast_all_metrics(pm, target)}]

    # IMCorrect references (mapping-CF) for aush
    seen_cnt = RF.SEEN_CNT
    tgt_seen = RF.TGT_SEEN
    ru = torch.as_tensor(S["train_u"][S["train_u"] < NG], dtype=torch.long, device=DEV)
    ri = torch.as_tensor(S["train_i"][S["train_u"] < NG], dtype=torch.long, device=DEV)
    g_scores = mapping_scores(S["train_u"][S["train_u"] < NG], S["train_i"][S["train_u"] < NG], NG, NI, NG)
    g_rf_map = target_metrics_from_scores(g_scores, target, seen_cnt, tgt_seen, (ru, ri))[0]

    for rho in RHOS:
        idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
        n_id = max(1, int(round(rho * nf)))
        id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
        is_id = np.array([u in id_fakes for u in tu])
        rho_eff = n_id / nf

        keep = ~is_id
        rmod = BiasedMF(ntot, NI, K, LAM, _mu_dep(tr))
        tr0 = time.time()
        train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed),
                  n_iter=NIT_RETRAIN, warm_start=theta_star)
        rows.append({**base, "rho": rho, "method": "retrain_partial", "t_recover": time.time() - tr0,
                     **RF.fast_all_metrics(rmod, target)})

        # CURE with the self-stabilizing utility guard (backs off gamma if the
        # negative-weight extrapolation destabilizes on a sparse latent-leak target)
        m, fclip, t_rec, g_used = cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, rho_eff,
                                                       LAM, NI, K, NIT_NEUT, val=val, tol=0.05,
                                                       eps=EPS, seed=seed)
        rows.append({**base, "rho": rho, "method": "cure", "gamma": float(rho_eff),
                     "gamma_used": float(g_used), "t_recover": t_rec, "frac_items_clipped": fclip,
                     **RF.fast_all_metrics(m, target)})
        for gamma, name in [(1.0, "cure_ht"), (0.0, "cure_gamma0")]:
            m, fclip, t_rec = cure_recover(pm, tu, ti, tr, is_id, rho_eff, gamma, LAM, NI, K,
                                           NIT_NEUT, latent_rank=0, eps=EPS, seed=seed)
            rows.append({**base, "rho": rho, "method": name, "gamma": float(gamma),
                         "t_recover": t_rec, "frac_items_clipped": fclip,
                         **RF.fast_all_metrics(m, target)})

        # MIRROR (reflected debiasing: popularity channel, per-item shrinkage, val guard)
        mm, t_mir, rounds = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, LAM, NI, K,
                                           n_rounds=8, inner_iter=8, seed=seed, val=val,
                                           val_tol=0.02, per_item_shrink=True, latent_rank=0)
        rows.append({**base, "rho": rho, "method": "mirror", "rounds": rounds,
                     "t_recover": t_mir, **RF.fast_all_metrics(mm, target)})

        # IMCorrect on the aush poison
        sc = imcorrect_recover(tu, ti, ntot, NI, NG, id_fakes)
        rfm, hrm = target_metrics_from_scores(sc, target, seen_cnt, tgt_seen, (ru, ri))
        rows.append({**base, "rho": rho, "method": "imcorrect",
                     "target_rankfrac": rfm, "target_hr10": hrm, "dc_map": abs(rfm - g_rf_map),
                     "target_score_map": float(sc[:, target].mean())})
    return rows


def main():
    allr = []
    for ds in DATASETS:
        if not os.path.exists(RF.gold_path(ds)):
            print(f"[gold] {ds}", flush=True); RF.train_gold(ds)
        RF._init(ds)
        for seed in SEEDS:
            t0 = time.time(); r = run_cell(ds, seed); allr.extend(r)
            pm = [x for x in r if x["method"] == "poisoned"][0]
            cu = [x for x in r if x["method"] == "cure" and x["rho"] == 0.5][0]
            rp = [x for x in r if x["method"] == "retrain_partial" and x["rho"] == 0.5][0]
            print(f"[aush] {ds} seed{seed} {time.time()-t0:.0f}s | pois HR@10={pm['target_hr10']:.2f} "
                  f"rp(.5)={rp['target_hr10']:.2f} cure(.5)={cu['target_hr10']:.2f}", flush=True)
    json.dump(allr, open(os.path.join(RESULTS, os.environ.get("OUT", "aush.json")), "w"), indent=2)
    print(f"[done] {len(allr)} aush rows", flush=True)


if __name__ == "__main__":
    main()
