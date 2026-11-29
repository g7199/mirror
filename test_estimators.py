"""Low-rho estimator study (rho=0.25, the variance wall): compare per-item weights
  (a) current realized-count shrinkage  a_i = a*(n_i-rho)/(n_i+1-rho)
  (b) empirical-Bayes Gamma-Poisson     a_i^EB: N_i ~ Poisson(rho*lam_i), lam_i ~ Gamma(alpha,beta)
      fit (alpha,beta) by method of moments on caught counts; posterior uncaught mass
      E[m_i - N_i | N_i] = (1-rho)*(alpha+N_i)/(beta+rho)  ->  a_i = that / N_i
  (c) unshrunk a (reference)
on ml100k + amazon_instr (+ml1m if time), 4 attacks x 3 seeds. Metrics: HR/rf/overlap."""
import os, json
import numpy as np, torch
import run_full as RF
from model import BiasedMF, train_als
from recovery import mirror_recover

DATASETS = os.environ.get("EST_DS", "ml100k,amazon_instr,ml1m").split(",")
SEEDS = [0, 1, 2]
ATTACKS = ["random", "average", "bandwagon", "segment"]
RHO = 0.25
RESULTS = RF.RESULTS


def eb_weights(ti, is_id, rho, n_items):
    """Gamma-Poisson EB posterior of uncaught mass per item -> per-interaction weight."""
    N = np.bincount(ti[is_id], minlength=n_items).astype(np.float64)
    obs = N[N > 0]
    mean, var = obs.mean(), max(obs.var(), 1e-6)
    # N_i ~ Poisson(rho*lam): E N = rho*E lam = rho*alpha/beta; Var N = rho*E lam + rho^2 Var lam
    # MoM: rho*alpha/beta = mean;  rho*mean_lam + rho^2*alpha/beta^2 = var
    exvar = max((var - mean) / (RHO ** 2), 1e-6)   # Var(lam) plug-in
    beta = (mean / RHO) / exvar
    alpha = (mean / RHO) * beta
    a_i = (1.0 - rho) * (alpha + N) / (beta + rho) / np.maximum(N, 1e-9)
    a_i = np.clip(a_i, 0.0, (1.0 - rho) / rho * 2.0)
    w = np.ones_like(ti, dtype=np.float64)
    w[is_id] = a_i[ti[is_id]]
    return w


def main():
    out = []
    for ds in DATASETS:
        RF._init(ds)
        for attack in ATTACKS:
            for seed in SEEDS:
                tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
                mu_dep = RF.MU if os.environ.get("MU_MODE", "poisoned") == "genuine" \
                    else float(np.asarray(tr, dtype=np.float64).mean())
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
                grf = RF.fast_all_metrics(gm, target)["target_rankfrac"]
                idrng = np.random.default_rng(7000 + 100 * seed + int(RHO * 100))
                n_id = max(1, int(round(RHO * nf)))
                idf = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
                is_id = np.array([u in idf for u in tu]); re = n_id / nf
                val = (RF.S["val_u"], RF.S["val_i"], RF.S["val_r"])
                base = {"dataset": ds, "attack": attack, "seed": seed, "gold_rf": grf}
                for name, kw in [("shrink", dict(per_item_shrink=True)),
                                 ("unshrunk", dict(per_item_shrink=False)),
                                 ("eb", None)]:
                    if name == "eb":
                        w = eb_weights(ti, is_id, re, RF.NI)
                        m, _, rounds = mirror_recover(pm, tu, ti, tr, is_id, re, RF.LAM, RF.NI, RF.K,
                                                      n_rounds=int(os.environ.get("MIRROR_ROUNDS", 20)), inner_iter=8, seed=seed, val=val,
                                                      val_tol=0.02, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1",
                                                      w_id_override=w)
                    else:
                        m, _, rounds = mirror_recover(pm, tu, ti, tr, is_id, re, RF.LAM, RF.NI, RF.K,
                                                      n_rounds=int(os.environ.get("MIRROR_ROUNDS", 20)), inner_iter=8, seed=seed, val=val,
                                                      val_tol=0.02, latent_rank=0, score_stop=os.environ.get("MF_STOP", "0") == "1", **kw)
                    d = RF.fast_all_metrics(m, target)
                    out.append({**base, "est": name, "rounds": rounds, "hr": d["target_hr10"],
                                "rf": d["target_rankfrac"], "ov": d["topk_overlap_gold"]})
                print(f"[{ds}/{attack}/s{seed}] " + "  ".join(
                    f"{r['est']}: HR={r['hr']:.2f} dc={abs(r['rf']-grf):.2f} ov={r['ov']:.2f}" for r in out[-3:]), flush=True)
        json.dump(out, open(os.path.join(RESULTS, "estimators.json"), "w"), indent=2)
    print("[done]", len(out), flush=True)


if __name__ == "__main__":
    main()
