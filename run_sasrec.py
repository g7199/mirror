"""SASRec sequential-generality experiment: gold / poisoned / retrain-partial /
MIRROR at rho in {0.5} (+1.0 sanity), 3 seeds. -> sasrec.json"""
import json, os, time
import numpy as np, torch
from data import load_split
from sasrec import SASRec, build_seqs, train_sasrec, mirror_sasrec, eval_sasrec, DEV

DS = os.environ.get("SR_DS", "ml100k")
SEEDS = [int(x) for x in os.environ.get("SR_SEEDS", "0,1,2").split(",")]
RHOS = [float(x) for x in os.environ.get("SR_RHOS", "0.5,1.0").split(",")]
EPOCHS = int(os.environ.get("SR_EPOCHS", 200))
MAXLEN, D = 50, 64
FRAC_FAKE, FILLER = 0.03, 31
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def make_fake_seqs(rng, n_fake, target, pop_items):
    """Sequential profile injection: popular-item context -> target as next item,
    repeated (the model learns 'popular context predicts target')."""
    out = []
    for _ in range(n_fake):
        ctx = rng.choice(pop_items, size=FILLER, replace=False).tolist()
        seq = []
        every = int(os.environ.get("TGT_EVERY", 8))
        for j, it in enumerate(ctx):
            seq.append(it + 1)
            if (j + 1) % every == 0:
                seq.append(target + 1)                    # target after popular runs
        seq.append(target + 1)
        out.append(seq)
    return out


def main():
    s = load_split(DS)
    NG, NI = int(s["n_users"]), int(s["n_items"])
    seqs_gen = build_seqs(s["train_u"], s["train_i"], NG, MAXLEN)
    test_items = [int(x) for x in s["test_i"]]
    cnt = np.bincount(s["train_i"], minlength=NI)
    pop = np.argsort(-cnt)[:200]
    rows = []
    # gold once
    g = SASRec(NI, MAXLEN, D).to(DEV)
    t0 = time.time()
    train_sasrec(g, seqs_gen, NI, np.random.default_rng(0), epochs=EPOCHS)
    print(f"[gold] {time.time()-t0:.0f}s", flush=True)
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        lo = np.where((cnt >= 10) & (cnt <= 100))[0]
        target = int(rng.choice(lo))
        nf = round(FRAC_FAKE * NG)
        fakes = make_fake_seqs(rng, nf, target, pop)
        seqs_all = seqs_gen + fakes
        is_fake = np.array([False] * NG + [True] * nf)
        pm = SASRec(NI, MAXLEN, D).to(DEV)
        train_sasrec(pm, seqs_all, NI, np.random.default_rng(seed), epochs=EPOCHS)
        gh, grf, gn, ghr = eval_sasrec(g, seqs_gen, target, test_items, NI)
        ph, prf, pn, phr = eval_sasrec(pm, seqs_gen, target, test_items, NI)
        base = {"dataset": DS, "seed": seed, "target": int(target)}
        rows += [{**base, "rho": None, "method": "gold", "tgt_hr10": gh, "tgt_rf": grf, "ndcg10": gn, "hr10": ghr},
                 {**base, "rho": None, "method": "poisoned", "tgt_hr10": ph, "tgt_rf": prf, "ndcg10": pn, "hr10": phr}]
        print(f"[{DS} s{seed}] tgt={target} gold tgtHR={gh:.3f} rf={grf:.3f} | pois tgtHR={ph:.3f} rf={prf:.3f} ndcg={pn:.3f}", flush=True)
        for rho in RHOS:
            idr = np.random.default_rng(700 + 100 * seed + int(rho * 100))
            nid = max(1, int(round(rho * nf)))
            caught_ids = set((NG + idr.choice(nf, size=nid, replace=False)).tolist())
            is_caught = np.array([i in caught_ids for i in range(NG + nf)])
            rho_eff = nid / nf
            # retrain-partial: warm fine-tune on all-minus-caught, same budget as mirror
            import copy
            rm = copy.deepcopy(pm)
            keep_seqs = [sq for i, sq in enumerate(seqs_all) if not is_caught[i]]
            train_sasrec(rm, keep_seqs, NI, np.random.default_rng(seed), epochs=40)
            rh, rrf, rn, rhr = eval_sasrec(rm, seqs_gen, target, test_items, NI)
            rows.append({**base, "rho": rho, "method": "retrain_partial", "tgt_hr10": rh, "tgt_rf": rrf, "ndcg10": rn, "hr10": rhr})
            # MIRROR (legacy logit arm + label-reflection arm)
            arms = os.environ.get("SR_ARMS", "logit,label").split(",")
            outs = {}
            for mode in arms:
                mm = mirror_sasrec(pm, seqs_all, is_caught, NI, rho_eff, np.random.default_rng(seed),
                                   n_rounds=int(os.environ.get("SR_ROUNDS", 10)), ft_epochs=4,
                                   mode=mode,
                                   score_stop=os.environ.get("SR_STOP", "0") == "1")
                mh, mrf, mn, mhr = eval_sasrec(mm, seqs_gen, target, test_items, NI)
                name = "mirror" if mode == "logit" else f"mirror_{mode}"
                rows.append({**base, "rho": rho, "method": name, "tgt_hr10": mh, "tgt_rf": mrf, "ndcg10": mn, "hr10": mhr})
                outs[mode] = (mh, mrf, mn)
            summ = " | ".join(f"{k} rf={v[1]:.3f}" for k, v in outs.items())
            print(f"  rho={rho} retrain tgtHR={rh:.3f} rf={rrf:.3f} ndcg={rn:.3f} | {summ}", flush=True)
        json.dump(rows, open(os.path.join(RESULTS, os.environ.get("SR_OUT", f"sasrec_{DS}.json")), "w"), indent=2)
    print(f"[done] {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
