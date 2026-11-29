"""Large-scale check: CURE recovery on ML-20M (20M ratings, 138K users, 27K items).

The full-ranking metrics of run_full build a dense (n_gen x n_items) score matrix,
which is 15GB at this scale; here we compute the target metrics in user-chunks and
sample users for the utility metric. Reports target HR@10 / rank-percentile and the
wall-clock of CURE vs a from-scratch retrain, to show recovery holds and stays cheap
at scale. Attacks x seeds at rho=0.5 (plus rho=1.0 sanity).
"""
import json, os, time
import numpy as np
import torch

def _mu_dep(tr):
    """Deployable global mean: the POISONED train mean (no clean-data knowledge).
    The gold model always keeps the genuine mean MU."""
    import numpy as _np, os as _os
    import run_full as _RF
    return _RF.MU if _os.environ.get("MU_MODE", "poisoned") == "genuine" \
        else float(_np.asarray(tr, dtype=_np.float64).mean())


from data import load_split
from model import BiasedMF, train_als, rmse, DEV, DT
from attacks import AttackConfig, choose_target, generate_profiles, generate_segment_profiles, inject
from recovery import cure_recover, cure_recover_guarded, mirror_recover

K, LAM = 16, 20.0
NIT_TRAIN, NIT_RETRAIN, NIT_NEUT = 120, 80, 40
# Attack budget is ABSOLUTE (an attacker injects a fixed number of fake accounts),
# not a fraction of a 138K-user base: 3% would be 4155 fakes on a target with ~50
# genuine raters, which is not a realistic shilling budget. We fix it to 200,
# matching the absolute budget of the smaller datasets (ml1m 0.03*6040=181).
NF_FIXED, FILLER, EPS = 200, 64, 1.0
ATTACKS = ["average", "bandwagon", "segment"]
SEEDS = [0, 1, 2]
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CHUNK = 4000


def target_metrics(model, target, NG, train_u, train_i, seen_counts, tgt_seen):
    """Chunked over genuine users: target HR@10 and mean fractional rank among unseen items."""
    with torch.no_grad():
        Q = model.Q; bi = model.bi; tb = bi[target]; tq = Q[target]
        # build per-user train item lists lazily via a CSR-like structure on GPU is heavy;
        # instead mask by scattering -inf per chunk using the sorted train arrays.
        order = np.argsort(train_u, kind="stable")
        tu_s = train_u[order]; ti_s = train_i[order]
        greater = torch.empty(NG, device=DEV)
        for s in range(0, NG, CHUNK):
            e = min(s + CHUNK, NG)
            bu = model.bu[s:e]; P = model.P[s:e]
            sc = model.mu + bu[:, None] + bi[None, :] + P @ Q.T          # (c, NI)
            # mask this chunk's train items in one vectorized scatter (tu_s is sorted)
            a0 = int(np.searchsorted(tu_s, s)); b0 = int(np.searchsorted(tu_s, e))
            rows = torch.as_tensor(tu_s[a0:b0] - s, dtype=torch.long, device=DEV)
            cols = torch.as_tensor(ti_s[a0:b0], dtype=torch.long, device=DEV)
            sc[rows, cols] = -float("inf")
            tscore = model.mu + bu + tb + (P * tq).sum(-1)
            greater[s:e] = (sc > tscore[:, None]).sum(1).double()
        keep = ~torch.as_tensor(tgt_seen, dtype=torch.bool, device=DEV)
        ncand = (model.n_items - torch.as_tensor(seen_counts, device=DEV)).clamp(min=1)
        rankfrac = float((greater / ncand)[keep].mean())
        hr10 = float(((greater < 10) & keep).double().sum() / keep.double().sum())
    return rankfrac, hr10


def sampled_overlap(model, gold, NG, train_by_user, sample, K=10):
    with torch.no_grad():
        tot = 0.0
        for u in sample:
            seen = train_by_user.get(int(u))
            sm = model.mu + model.bu[u] + model.bi + model.Q @ model.P[u]
            sg = gold.mu + gold.bu[u] + gold.bi + gold.Q @ gold.P[u]
            if seen:
                idx = torch.as_tensor(list(seen), dtype=torch.long, device=DEV)
                sm[idx] = -float("inf"); sg[idx] = -float("inf")
            a = set(torch.topk(sm, K).indices.tolist()); b = set(torch.topk(sg, K).indices.tolist())
            tot += len(a & b) / len(a | b)
    return tot / len(sample)


def main():
    S = load_split("ml20m"); NG = int(S["n_users"]); NI = int(S["n_items"]); MU = float(S["train_r"].mean())
    val = (S["val_u"], S["val_i"], S["val_r"])
    TBU = {}
    for u, i in zip(S["train_u"].tolist(), S["train_i"].tolist()):
        TBU.setdefault(u, set()).add(i)
    seen_counts = np.array([len(TBU.get(u, ())) for u in range(NG)])
    gpath = os.path.join(RESULTS, "gold_ml20m.npz")
    if os.path.exists(gpath):
        gm = BiasedMF(NG, NI, K, LAM, MU); gm.load_flat(np.load(gpath)["genuine_flat"])
    else:
        gm = BiasedMF(NG, NI, K, LAM, MU)
        t0 = time.time(); train_als(gm, S["train_u"], S["train_i"], S["train_r"], np.random.default_rng(0), n_iter=NIT_TRAIN)
        print(f"[gold] trained in {time.time()-t0:.0f}s", flush=True)
        np.savez(gpath, genuine_flat=gm.flat().cpu().numpy())
    srng = np.random.default_rng(0); sample = srng.choice(NG, size=2000, replace=False)

    rows = []
    for attack in ATTACKS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 + seed); nf = NF_FIXED
            target = choose_target(rng, NI, S["train_i"])
            if attack == "segment":
                fu, fi, fr = generate_segment_profiles(rng, NI, S["train_u"], S["train_i"], S["train_r"], target, nf, FILLER)
            else:
                fu, fi, fr = generate_profiles(AttackConfig(kind=attack, n_fake=nf, filler_size=FILLER), rng, NI, S["train_i"], S["train_r"], target)
            tu, ti, tr, ntot, fake_ids = inject(S, fu, fi, fr)
            pm = BiasedMF(ntot, NI, K, LAM, _mu_dep(tr))
            t0 = time.time(); train_als(pm, tu, ti, tr, np.random.default_rng(seed), n_iter=NIT_TRAIN); t_full = time.time() - t0
            tgt_seen = np.array([target in TBU.get(u, ()) for u in range(NG)])
            theta = pm.flat()

            def tm(model): return target_metrics(model, target, NG, S["train_u"], S["train_i"], seen_counts, tgt_seen)
            g_rf, g_hr = tm(gm); p_rf, p_hr = tm(pm)

            for rho in [0.5, 1.0]:
                idrng = np.random.default_rng(7000 + 100 * seed + int(rho * 100))
                n_id = max(1, int(round(rho * nf))); id_f = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
                is_id = np.array([u in id_f for u in tu]); rho_eff = n_id / nf
                keep = ~is_id
                rmod = BiasedMF(ntot, NI, K, LAM, _mu_dep(tr))
                tr0 = time.time(); train_als(rmod, tu[keep], ti[keep], tr[keep], np.random.default_rng(seed), n_iter=NIT_RETRAIN, warm_start=theta); t_rp = time.time() - tr0
                r_rf, r_hr = tm(rmod)
                cm, fclip, t_cure, g_used = cure_recover_guarded(pm, tu, ti, tr, is_id, rho_eff, rho_eff, LAM, NI, K, NIT_NEUT, val=val, tol=0.05, eps=EPS, seed=seed)
                c_rf, c_hr = tm(cm)
                c_ov = sampled_overlap(cm, gm, NG, TBU, sample)
                mmod, t_mir, rounds = mirror_recover(pm, tu, ti, tr, is_id, rho_eff, LAM, NI, K,
                                                     n_rounds=8, inner_iter=8, seed=seed, val=val,
                                                     val_tol=0.02, per_item_shrink=True, latent_rank=0)
                m_rf, m_hr = tm(mmod)
                m_ov = sampled_overlap(mmod, gm, NG, TBU, sample)
                r_ov = sampled_overlap(rmod, gm, NG, TBU, sample)
                rows.append({"dataset": "ml20m", "attack": attack, "seed": seed, "rho": rho,
                             "target": int(target), "n_users": NG, "n_items": NI, "n_train": len(S["train_u"]),
                             "gold_hr10": g_hr, "gold_rf": g_rf, "poisoned_hr10": p_hr, "poisoned_rf": p_rf,
                             "retrain_hr10": r_hr, "retrain_rf": r_rf, "retrain_overlap": r_ov,
                             "cure_hr10": c_hr, "cure_rf": c_rf,
                             "cure_overlap": c_ov, "gamma_used": g_used,
                             "mirror_hr10": m_hr, "mirror_rf": m_rf, "mirror_overlap": m_ov,
                             "mirror_rounds": rounds, "t_mirror": t_mir,
                             "t_full_retrain": t_full, "t_retrain_partial": t_rp, "t_cure": t_cure})
                print(f"[scale] {attack} s{seed} rho{rho} | pois HR={p_hr:.2f} retrain HR={r_hr:.2f} CURE HR={c_hr:.2f} "
                      f"MIRROR HR={m_hr:.2f} ovl={m_ov:.2f} | t_full={t_full:.0f}s t_mir={t_mir:.0f}s ({t_mir/t_full:.2f}x)", flush=True)
    json.dump(rows, open(os.path.join(RESULTS, os.environ.get("OUT", "scale.json")), "w"), indent=2)
    print(f"[done] {len(rows)} scale rows", flush=True)


if __name__ == "__main__":
    main()
