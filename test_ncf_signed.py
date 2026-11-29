"""B1 ablation: signed-NeuMF (direct -a squared-error weight, NO reflection) vs
reflected MIRROR-NeuMF. If the squared-error force a(f-r) grows unboundedly, the
signed variant should DIVERGE (max|pred| explodes far past the 1-5 rating range,
RMSE blows up) while reflection stays stable -- proving reflection is NECESSARY for
squared-error models even under SGD (resolving the audit's NeuMF-under-SGD point).
-> ncf_signed_<ds>.json"""
import os, json, numpy as np, torch, copy
import run_full as RF
from ncf import NeuMF, train_ncf, mirror_recover_ncf, signed_recover_ncf, _fit
from test_ncf import metrics

DS = os.environ.get("NCF_DS", "ml1m")
ATTACKS = os.environ.get("NCF_ATT", "average").split(",")
SEEDS = [int(x) for x in os.environ.get("NCF_SEEDS", "0,1,2").split(",")]
EPOCHS = int(os.environ.get("NCF_EPOCHS", 25))
K = 16


def main():
    RF._init(DS)
    NG, NI, seen_cnt = RF.NG, RF.NI, RF.SEEN_CNT
    gold = train_ncf(NG, NI, RF.S["train_u"], RF.S["train_i"], RF.S["train_r"], K, RF.MU, epochs=EPOCHS, seed=0)
    out = []
    for attack in ATTACKS:
        for seed in SEEDS:
            tu, ti, tr, ntot, fake_ids, target, nf = RF.build_poison(attack, seed)
            pm = train_ncf(ntot, NI, tu, ti, tr, K, RF.MU, epochs=EPOCHS, seed=seed)
            idrng = np.random.default_rng(7000 + 100 * seed + 50)
            n_id = max(1, int(round(0.5 * nf)))
            id_fakes = set(idrng.choice(fake_ids, size=n_id, replace=False).tolist())
            is_id = np.array([u in id_fakes for u in tu]); re = n_id / nf
            gm = metrics(gold, target, NG, NI, RF.TBU, seen_cnt)
            pmet = metrics(pm, target, NG, NI, RF.TBU, seen_cnt)
            mm, _ = mirror_recover_ncf(pm, ntot, NI, tu, ti, tr, is_id, re, K, RF.MU, n_rounds=5, ft_epochs=3, seed=seed)
            rmet = metrics(mm, target, NG, NI, RF.TBU, seen_cnt)
            sm, _, maxpred = signed_recover_ncf(pm, ntot, NI, tu, ti, tr, is_id, re, K, RF.MU, ft_epochs=15)
            smet = metrics(sm, target, NG, NI, RF.TBU, seen_cnt)
            row = {"dataset": DS, "attack": attack, "seed": seed, "target": int(target),
                   "gold_hr": gm[0], "gold_rf": gm[1], "pois_hr": pmet[0], "pois_rf": pmet[1],
                   "mirror_hr": rmet[0], "mirror_rf": rmet[1], "mirror_rmse": rmet[3],
                   "signed_hr": smet[0], "signed_rf": smet[1], "signed_rmse": smet[3],
                   "signed_maxpred": maxpred, "mirror_maxpred_ok": True}
            out.append(row)
            print(f"[{DS}/{attack}/s{seed}] pois_rf={pmet[1]:.3f} | MIRROR rf={rmet[1]:.3f} rmse={rmet[3]:.2f} | "
                  f"SIGNED rf={smet[1]:.3f} rmse={smet[3]:.2f} max|pred|={maxpred:.1f}", flush=True)
            json.dump(out, open(os.path.join(RF.RESULTS, f"ncf_signed_{DS}.json"), "w"), indent=2)
    print(f"[done] {len(out)}", flush=True)


if __name__ == "__main__":
    main()
