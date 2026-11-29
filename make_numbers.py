"""Print every number quoted in the text of Section 6 (and the constants of Sections
4-5 that come from runs), each next to the sentence it belongs to.

    RES=paper_results python3 make_numbers.py     # the outputs behind the paper
    python3 make_numbers.py                       # your own runs in results/

A block whose inputs are absent prints the command that produces them (see run_all.sh).
"""
import numpy as np
from collections import defaultdict
import os
from paperlib import (load, have, mf_rows, acc_mf, acc_gen, pooled, series, ladder, net_runs, tci,
                      DSETS, AMAZON, DEV5, ATTACKS, RHOS, SHORT, GCN_SIGNED, SEQ_SIGNED,
                      N_USERS, RES)

M = lambda v: float(np.mean(v))


def head(t):
    print("\n== " + t)


def need(what, *pats):
    if have(*pats):
        return True
    print("   [not run] %s  (needs %s)" % (what, ", ".join(pats)))
    return False


# ------------------------------------------------------------------ RQ1: deployment
def deploy_rows():
    out = {}
    mfr = [x for x in load("real2_mf*.json", "real7_mf*.json")
           if x["dataset"] in DSETS and x.get("attack") != "aush"]
    for x in mfr:
        if x["method"] == "MIRROR (push-confined+q)":
            x["method"] = "MIRROR"
    out["MF"] = [x for x in mfr if x["method"] in
                 ("poisoned", "retrain-partial", "NegGrad+", "SSD", "Potion", "signed-HT", "MIRROR")]
    for fam, pat in (("LightGCN", "gcn_deploy_*.json"), ("SASRec", "seq_deploy_*.json")):
        rows = [x for x in load(pat) if x["dataset"] in DSETS and x.get("attack") != "aush"]
        for x in rows:
            if x["method"] == "MIRROR (deployed)":
                x["method"] = "MIRROR"
        out[fam] = rows
    return out


def rq1():
    head("RQ1  recovery with a trained detector (Table 2 text)")
    if not need("deployment", "real2_mf*.json", "real7_mf*.json", "gcn_deploy_*.json", "seq_deploy_*.json"):
        return
    D = deploy_rows()
    ck = lambda x: (x["dataset"], x.get("attack"), x["seed"])
    est, rec_all, prec_all = [], [], []
    for fam, rows in D.items():
        cell = {ck(x): x for x in rows if x["method"] == "MIRROR"}
        rec = {k: x["recall"] for k, x in cell.items()}
        rec_all += list(rec.values()); prec_all += [x["precision"] for x in cell.values()]
        est += [(x["rho_push"], x["recall"]) for x in cell.values()]

        def net(m, keep):
            d0 = M([x["dc"] for x in rows if x["method"] == "poisoned" and keep(x)])
            dm = M([x["dc"] for x in rows if x["method"] == m and keep(x)])
            om = M([x["overlap"] for x in rows if x["method"] == m and keep(x)])
            return (d0 - dm) / d0 * om
        ov = lambda m: M([x["overlap"] for x in rows if x["method"] == m])
        part = lambda x: rec[ck(x)] < 0.9
        print("   %-8s cells %3d | net, all cells: MIRROR %+.2f retrain %+.2f | "
              "partial detection (realized recall < 0.9, %d cells): MIRROR %+.2f retrain %+.2f | "
              "overlap MIRROR - no repair %+.3f | recall %.2f-%.2f"
              % (fam, len(cell), net("MIRROR", lambda x: True), net("retrain-partial", lambda x: True),
                 sum(v < 0.9 for v in rec.values()), net("MIRROR", part), net("retrain-partial", part),
                 ov("MIRROR") - ov("poisoned"), min(rec.values()), max(rec.values())))
    a, b = np.array(est).T
    print("   Table 2 caption: recall %.2f-%.2f, precision %.2f-%.2f (per cell, all three instances)"
          % (min(rec_all), max(rec_all), min(prec_all), max(prec_all)))
    print("   recall estimate vs realized recall: correlation %.2f over %d cells; "
          "mean(rho_hat - recall) %+.3f; rho_hat > recall in %.0f%% of cells"
          % (np.corrcoef(a, b)[0, 1], len(a), (a - b).mean(), 100 * (a > b).mean()))


# ------------------------------------------------------------------ robustness, scale
def robustness():
    head("Robustness and scale")
    if need("run_participation.py", "participation.json"):
        rows = [x for x in load("participation.json") if not x.get("hetero")]
        for p in sorted({x["participation"] for x in rows}, reverse=True):
            g = lambda m, k: M([x[k] for x in rows if x["participation"] == p and x["method"] == m])
            print("   participation %.2f: MIRROR HR %.3f overlap %.3f | retrain HR %.3f | poisoned HR %.3f"
                  % (p, g("mirror", "target_hr10"), g("mirror", "topk_overlap_gold"),
                     g("retrain_partial", "target_hr10"), g("poisoned", "target_hr10")))
    if need("run_decoy.py", "decoy.json"):
        rows = load("decoy.json")
        for m in ("poisoned", "retrain_partial", "mirror_decoy", "mirror_uniform"):
            print("   decoy attack %-15s HR %.3f overlap %.3f"
                  % (m, M([x["target_hr10"] for x in rows if x["method"] == m]),
                     M([x["topk_overlap_gold"] for x in rows if x["method"] == m])))
    if need("run_scale.py (ML-20M)", "scale.json"):
        rows = [x for x in load("scale.json") if x["rho"] == 0.5]
        for att in sorted({x["attack"] for x in rows}):
            r = [x for x in rows if x["attack"] == att]
            print("   ML-20M %-9s MIRROR HR %.3f | retrain-partial HR %.3f"
                  % (att, M([x["mirror_hr10"] for x in r]), M([x["retrain_hr10"] for x in r])))
        print("   ML-20M cost: %.2fx warm retraining, %.2fx retraining from scratch"
              % (M([x["t_mirror"] for x in rows]) / M([x["t_retrain_partial"] for x in rows]),
                 M([x["t_mirror"] for x in rows]) / M([x["t_full_retrain"] for x in rows])))


# ------------------------------------------------------------------ RQ2: MF controlled
FAMILY = {"ml100k": "MovieLens", "ml1m": "MovieLens", "amazon_vg23": "Amazon",
          "amazon_instr": "Amazon", "amazon_office": "Amazon", "ciao": "CiaoDVD",
          "epinions": "Epinions", "movietweetings": "MovieTweetings",
          "bookcrossing": "BookCrossing", "yelp_phoenix": "Yelp", "goodreads_comics": "Goodreads"}


def rq2():
    head("RQ2  controlled identification (MF)")
    if not need("run_mirror_final.py", "mfns_*.json"):
        return
    rows = mf_rows()
    sel = lambda m, rho=None, ds=None, k="target_hr10", att=None: [
        x[k] for x in rows if x["method"] == m and (rho is None or x.get("rho") == rho)
        and (ds is None or x["dataset"] in ds) and (att is None or x["attack"] == att)]
    print("   poisoned target HR@10: Amazon " + ", ".join("%.3f" % M(sel("poisoned", ds=[d])) for d in AMAZON)
          + " | ML-1M %.3f | ML-100K %.3f" % (M(sel("poisoned", ds=["ml1m"])), M(sel("poisoned", ds=["ml100k"]))))
    print("   retrain-partial HR@10 at rho=0.5 on Amazon: " + ", ".join("%.3f" % M(sel("retrain_partial", 0.5, [d])) for d in AMAZON))
    mi = M(sel("mirror"))
    print("   mean target HR@10 over all recalls (%d runs): MIRROR %.4f | paired reduction vs signed-HT %.3f, vs retrain-partial %.3f"
          % (len(sel("mirror")), mi, M(sel("cure")) - mi, M(sel("retrain_partial")) - mi))
    worst = max(max(M(sel("mirror", ds=[d])) - M(sel("cure", ds=[d])),
                    M(sel("mirror", ds=[d])) - M(sel("retrain_partial", ds=[d]))) for d in DSETS)
    print("   largest (MIRROR - competitor) HR difference on any of the eight datasets: %+.3f (negative = MIRROR lower everywhere)" % worst)
    dd = [M(sel("mirror", 0.5, [d], "dc")) - M(sel("retrain_partial", 0.5, [d], "dc")) for d in DEV5]
    oo = [M(sel("mirror", 0.5, [d], "overlap")) - M(sel("retrain_partial", 0.5, [d], "overlap")) for d in DEV5]
    print("   five development datasets, MIRROR - retrain at rho=0.5: dc %+.2f, t4 CI [%+.2f, %+.2f]" % tci(dd)
          + " | overlap %+.2f, t4 CI [%+.2f, %+.2f]" % tci(oo))

    print("   -- identification rate (eight corpora) --")
    for rho in RHOS:
        print("   rho=%.2f  MIRROR dc %.3f overlap %.3f HR %.3f | retrain dc %.3f overlap %.3f | signed-HT dc %.3f overlap %.3f"
              % (rho, M(sel("mirror", rho, k="dc")), M(sel("mirror", rho, k="overlap")), M(sel("mirror", rho)),
                 M(sel("retrain_partial", rho, k="dc")), M(sel("retrain_partial", rho, k="overlap")),
                 M(sel("cure", rho, k="dc")), M(sel("cure", rho, k="overlap"))))
    print("   rho=0.25 MIRROR overlap: Amazon %.2f | MovieLens %.2f"
          % (M(sel("mirror", 0.25, AMAZON, "overlap")), M(sel("mirror", 0.25, ["ml100k", "ml1m"], "overlap"))))

    print("   -- full identification (rho=1) and the two references --")
    o1 = sel("mirror", 1.0, k="overlap")
    print("   MIRROR at rho=1: max HR@10 %.3f | overlap %.2f-%.2f, mean %.2f (warm-clean ceiling)"
          % (max(sel("mirror", 1.0)), min(o1), max(o1), M(o1)))
    print("   mean overlap at rho=1 per dataset: " + ", ".join("%s %.2f" % (SHORT[d], M(sel("mirror", 1.0, [d], "overlap"))) for d in DSETS))
    warm = {(x["dataset"], x["attack"], x["seed"]): x["target_rankfrac"]
            for x in rows if x["method"] == "mirror" and x.get("rho") == 1.0}
    print("   target mean fractional rank, warm vs from-scratch reference: differs by %.3f" % M(sel("mirror", 1.0, k="dc")))
    chg = []
    for m in ("retrain_partial", "cure", "mirror"):
        for rho in (0.25, 0.5, 0.75):
            r = [x for x in rows if x["method"] == m and x.get("rho") == rho]
            chg.append(abs(M([x["dc"] for x in r]) - M([abs(x["target_rankfrac"] - warm[(x["dataset"], x["attack"], x["seed"])]) for x in r])))
    print("   largest change of any pooled dc (method x rho<1) when measured against the warm reference: %.3f" % max(chg))
    pv = {(x["dataset"], x["attack"], x["seed"]): x["val_rmse"] for x in rows if x["method"] == "poisoned"}
    ratio = [x["val_rmse"] / pv[(x["dataset"], x["attack"], x["seed"])] for x in rows if x["method"] == "mirror"]
    print("   validation RMSE of MIRROR vs poisoned over %d MF runs: at most +%.2f%%" % (len(ratio), 100 * (max(ratio) - 1)))
    gold = [x for x in rows if x["method"] == "gold"]
    for k, lab in (("gen_ndcg10", "held-out NDCG@10"), ("test_rmse", "test RMSE")):
        g = M([x[k] for x in gold])
        dev = max(abs(M([x[k] for x in rows if x["method"] == m and (m == "poisoned" or x.get("rho") == rho)]) - g)
                  for m in ("poisoned", "retrain_partial", "cure", "mirror") for rho in RHOS)
        print("   %s: largest pooled deviation from the clean model, any method/recall: %.4f" % (lab, dev))
    ns = max(M([x["nontarget_shift"] for x in rows if x["method"] == m and (m == "poisoned" or x.get("rho") == rho)])
             for m in ("poisoned", "retrain_partial", "mirror") for rho in RHOS)
    print("   non-target shift: largest pooled value (no repair / retrain / MIRROR): %.3f" % ns)
    print("   signed-HT target HR@10 at rho=0.5 (eight corpora): %.2f (no repair %.2f)" % (M(sel("cure", 0.5)), M(sel("poisoned"))))

    # held-out datasets, confirmation suite, family-level statistics
    extra = ["epinions", "movietweetings", "bookcrossing"]
    allr = mf_rows(DSETS + extra)
    got = {x["dataset"] for x in allr}
    s2 = lambda m, d, k, att=None: M([x[k] for x in allr if x["method"] == m and x["dataset"] == d
                                      and (m == "poisoned" or x.get("rho") == 0.5) and (att is None or x["attack"] == att)])
    print("   -- held-out and confirmation datasets at rho=0.5 (HR@10 / overlap) --")
    for d in ["ciao"] + [e for e in extra if e in got] + ["yelp_phoenix", "goodreads_comics"]:
        print("   %-15s MIRROR %.3f/%.2f | retrain %.3f/%.2f | no repair HR %.3f"
              % (SHORT[d], s2("mirror", d, "target_hr10"), s2("mirror", d, "overlap"),
                 s2("retrain_partial", d, "target_hr10"), s2("retrain_partial", d, "overlap"), s2("poisoned", d, "target_hr10")))
    if "epinions" in got:
        print("   Epinions MIRROR HR per attack: " + ", ".join("%s %.2f" % (a, s2("mirror", "epinions", "target_hr10", a)) for a in ATTACKS))
    missing = [e for e in extra if e not in got]
    if missing:
        print("   [not run] family-level statistics need mfns_<ds>.json for " + ", ".join(missing))
        return
    fam = defaultdict(list)
    for d in DSETS + extra:
        fam[FAMILY[d]].append((s2("mirror", d, "dc") - s2("retrain_partial", d, "dc"),
                               s2("mirror", d, "overlap") - s2("retrain_partial", d, "overlap")))
    names = sorted(fam)
    fd = np.array([M([v[0] for v in fam[f]]) for f in names]); fo = np.array([M([v[1] for v in fam[f]]) for f in names])
    for f, a, b in zip(names, fd, fo):
        print("      family %-15s dc %+.3f overlap %+.3f" % (f, a, b))
    n = len(names)
    print("   eight families, MIRROR - retrain: dc %+.2f, t7 CI [%+.2f, %+.2f]" % tci(fd)
          + " | overlap %+.2f, [%+.2f, %+.2f]" % tci(fo)
          + " | signs dc %d/%d, overlap %d/%d (two-sided sign test p=%.3f)" % ((fd < 0).sum(), n, (fo > 0).sum(), n, 2 * 0.5 ** n))
    nd = [i for i, f in enumerate(names) if f not in ("MovieLens", "Amazon")]
    print("   six families not used for development: dc %+.2f, [%+.2f, %+.2f]" % tci(fd[nd])
          + " | %d/%d (p=%.2f)" % ((fd[nd] < 0).sum(), len(nd), 2 * 0.5 ** len(nd)))


def baselines():
    head("Baseline comparison (MF, rho=0.5)")
    gold = {(x["dataset"], x["attack"], x["seed"]): x["target_rankfrac"] for x in mf_rows() if x["method"] == "gold"} \
        if have("mfns_*.json") else {}
    if need("run_receraser.py (SISA-style)", "receraser.json"):
        r = [x for x in load("receraser.json") if x.get("rho") == 0.5]
        print("   SISA-style sharding: overlap %.2f, target HR@10 %.2f (%d runs)"
              % (M([x["topk_overlap_gold"] for x in r]), M([x["target_hr10"] for x in r]), len(r)))
    if have("ifru.json"):          # no IFRU number is quoted in the paper; shown only if run
        for m in ("ifru", "if_1step"):
            r = [x for x in load("ifru.json") if x["method"] == m and x.get("rho") == 0.5]
            print("   %-9s target HR@10 %.2f, overlap %.2f (%d runs)" % (m, M([x["target_hr10"] for x in r]), M([x["topk_overlap_gold"] for x in r]), len(r)))
    if need("run_round2fix.py (signed-HT with per-item shrinkage)", "round2fix.json"):
        r = [x for x in load("round2fix.json") if x["method"] == "signed_ai"]
        print("   signed-HT with MIRROR's per-item shrinkage: target HR@10 %.2f (%d runs)" % (M([x["target_hr10"] for x in r]), len(r)))
    if have("ssd_mf.json", "neggrad_mf.json", "round2fix.json") and gold:
        # Table 3 reports SSD averaged over its grid and one configuration of NegGrad+ and
        # Potion; here each baseline instead gets its best configuration in each cell
        # (lowest target HR@10, ties to the smaller dc)
        tab = pooled(acc_mf())
        cells = defaultdict(list)
        for x in load("ssd_mf.json"):
            if x.get("method") == "ssd" and x.get("rho") == 0.5:
                cells[("SSD", x["dataset"], x["attack"], x["seed"])].append(x)
        for x in load("round2fix.json"):
            b = {"potion": "Potion", "neggrad": "NegGrad+"}.get(x["method"])
            if b:
                cells[(b, x["dataset"], x["attack"], x["seed"])].append(x)
        best = defaultdict(list)
        for (b, ds, att, seed), v in sorted(cells.items()):
            g = gold[(ds, att, seed)]
            best[b].append(min(abs(x["target_rankfrac"] - g) for x in v
                               if x["target_hr10"] == min(y["target_hr10"] for y in v)))
        print("   per-cell best configuration instead of the Table 3 setting, pooled dc: "
              + ", ".join("%s %.3f -> %.3f" % (b, tab[b][0], M(best[b])) for b in ("NegGrad+", "SSD", "Potion"))
              + " (largest change %.3f)" % max(abs(tab[b][0] - M(best[b])) for b in best))
    if need("run_relabel.py (heuristic relabeling)", "relabel.json"):
        hr = {m: M([x["target_hr10"] for x in load("relabel.json") if x["method"] == m]) for m in ("salun", "npo", "badteacher", "scrub")}
        print("   relabeling rules leave target HR@10: " + ", ".join("%s %.2f" % kv for kv in hr.items())
              + " -> %.2f-%.2f" % (min(hr.values()), max(hr.values())))
    if need("run_matched.py (fully matched signed pipeline)", "matched.json") and gold:
        fam = defaultdict(lambda: defaultdict(list))
        for x in load("matched.json"):
            k = (x["dataset"], x["attack"], x["seed"])
            fam[FAMILY[x["dataset"]]][x["method"]].append((abs(x["target_rankfrac"] - gold[k]), x["topk_overlap_gold"]))
        for f, v in sorted(fam.items()):
            g = lambda m, i: M([t[i] for t in v[m]])
            print("   matched signed, family %-10s MIRROR dc %.3f ov %.3f | matched signed dc %.3f ov %.3f"
                  % (f, g("mirror", 0), g("mirror", 1), g("signed_matched", 0), g("signed_matched", 1)))
    if need("run_mu_ablation.py", "mu_ablation.json"):
        arms = defaultdict(list)
        for x in load("mu_ablation.json"):
            arms[x["arm"]].append(x["target_hr10"])
        m = {k: M(v) for k, v in arms.items()}
        print("   global-mean ablation, target HR@10: " + ", ".join("%s %.4f" % kv for kv in sorted(m.items()))
              + " -> max |dHR| %.4f" % max(abs(a - b) for a in m.values() for b in m.values()))


# ------------------------------------------------------------------ RQ3 / RQ4
def rq3():
    head("RQ3  ablation text")
    if need("run_ladder_mf.py", "laddermf_*.json"):
        a = ladder("laddermf_*.json")
        print("   MF: no repair %.3f | one reflected round %.3f | twenty rounds %.3f"
              % (a["poisoned"][:, 0].mean(), a["reflection"][:, 0].mean(), a["+ iteration"][:, 0].mean()))
        mv = []
        for pat in ("laddermf_*.json", "laddergcn_*.json", "ladder_*.json"):
            if have(pat):
                b = ladder(pat)
                mv += [abs(b["+ shrinkage" + s][:, 0].mean() - b["reflection" + s][:, 0].mean()) for s in ("", " (free)")]
        print("   shrinkage moves dc by at most %.3f (any panel, either column)" % max(mv))
        rows = {}
        for x in load("laddermf_*.json"):
            if x["dataset"] in DSETS:
                rows[(x["dataset"], x.get("attack"), x["seed"], x.get("rho"), x["method"])] = x
        for att in ATTACKS:
            g = lambda m: M([v["dc"] for k, v in rows.items() if k[1] == att and k[4] == m])
            print("   MF, %-9s  C: dc %.3f  ->  C=I: dc %.3f   (no repair %.3f)" % (att, g("+ iteration"), g("+ iteration (free)"), g("poisoned")))
    if need("run_sasrec.py with SR_ARMS=label_cov,label (see run_all.sh)", "sasrec_*_chan.json"):
        rows = load("sasrec_*_chan.json")
        gold = {(x["dataset"], x["seed"]): x["tgt_rf"] for x in rows if x["method"] == "gold"}
        dc = {(x["dataset"], x["seed"], x["rho"], x["method"]): abs(x["tgt_rf"] - gold[(x["dataset"], x["seed"])])
              for x in rows if x["method"] not in ("gold", "poisoned") and x["dataset"] in DSETS}
        for arm, lab in (("mirror_label_cov", "constrained (C)"), ("mirror_label", "unconstrained (C=I)")):
            ks = sorted(k for k in dc if k[3] == arm)
            diff = np.array([dc[k] - dc[k[:3] + ("retrain_partial",)] for k in ks])
            comb = defaultdict(list)
            for k, v in zip(ks, diff):
                comb[(k[0], k[2])].append(v)
            print("   SASRec %-20s dc change vs warm retrain-partial %+.3f | closer in %d of %d (corpus, rate) combinations, %d of %d runs"
                  % (lab, diff.mean(), sum(M(v) < 0 for v in comb.values()), len(comb), (diff < 0).sum(), len(diff)))
    if need("run_seq_all.py", "sasrec_*_all.json"):
        rows = [x for x in load("sasrec_*_all.json") if x["dataset"] in DSETS and x.get("rho") in (0.25, 0.5, 0.75)]
        cell = defaultdict(dict)
        for x in rows:
            cell[(x["dataset"], x["seed"], x["rho"])][x["method"]] = x
        diff = defaultdict(list)
        for (d, s, r), v in cell.items():
            diff[(d, r)].append(v["MIRROR"]["dc"] - v["retrain-partial"]["dc"])
        allv = [t for v in diff.values() for t in v]
        print("   SASRec vs retrain-partial retrained from scratch: dc change %+.3f | closer in %d of %d settings"
              % (M(allv), sum(M(v) < 0 for v in diff.values()), len(diff)))
        p = np.array([x["dc"] for x in load("sasrec_*_all.json") if x["dataset"] in DSETS and x["method"] == "poisoned"])
        for m in ("MIRROR", SEQ_SIGNED):
            d = np.array([x["dc"] for x in rows if x["method"] == m]); o = np.array([x["overlap"] for x in rows if x["method"] == m])
            nv, se = net_runs(d, o, p.mean())
            print("   SASRec over rho<1, %-20s dc %.3f overlap %.3f net %+.2f +- %.2f" % (m, d.mean(), o.mean(), round(nv, 2) + 0.0, se))
    if need("run_gcn_all.py", "gcn_*_all.json"):
        rows = [x for x in load("gcn_*_all.json") if x["dataset"] in DSETS]
        p = [x for x in rows if x["method"] == "poisoned"]
        d0 = M([x["dc"] for x in p])
        print("   LightGCN no repair: dc %.3f overlap %.2f" % (d0, M([x["overlap"] for x in p])))
        for m, lab in (("signed-HT", "negative edges in propagation"), (GCN_SIGNED, "negative weight in the loss only"), ("MIRROR", "MIRROR")):
            lt = [x for x in rows if x["method"] == m and x["rho"] < 1]; one = [x for x in rows if x["method"] == m and x["rho"] == 1.0]
            d, o = M([x["dc"] for x in lt]), M([x["overlap"] for x in lt])
            print("   LightGCN %-34s rho<1: overlap %.2f dc %.2f net %+.2f | rho=1: dc %.2f"
                  % (lab, o, d, (d0 - d) / d0 * o, M([x["dc"] for x in one])))


def rq4():
    head("RQ4  cross-loss text (Figure 3 at rho=1) and NeuMF")
    if have("mfns_*.json", "gcn_*_all.json", "sasrec_*_all.json"):
        for fam in ("MF", "LightGCN", "SASRec"):
            s = series(fam)
            print("   %-9s dc at rho=.25/.5/.75/1: retrain-partial %s | MIRROR %s"
                  % (fam, " ".join("%.3f" % v for v in s["retrain-partial"]), " ".join("%.3f" % v for v in s["MIRROR"])))
    if need("test_ncf_signed.py (NeuMF)", "ncf_signed_ml1m.json"):
        r = load("ncf_signed_ml1m.json")
        print("   NeuMF, ML-1M: signed test RMSE " + ", ".join("%.1f" % x["signed_rmse"] for x in r)
              + " | largest prediction " + ", ".join("%.1e" % x["signed_maxpred"] for x in r)
              + " | reflection RMSE %.2f-%.2f" % (min(x["mirror_rmse"] for x in r), max(x["mirror_rmse"] for x in r)))


def sections_4_5():
    head("Sections 4-5  constants that come from runs")
    if have("real7_mf*.json"):
        ra = []
        for x in load("real7_mf*.json"):
            if x["method"] == "MIRROR (push-confined+q)" and x["dataset"] in DSETS and x.get("push_hit"):
                n = round(x["recall"] * round(0.03 * N_USERS[x["dataset"]]))   # caught fakes on the pushed item
                if n > 0:
                    ra.append((n - x["rho_push"]) / (n + 1 - x["rho_push"]))
        print("   per-item shrinkage on the pushed item (MF deployment, %d cells): a_i/a in [%.2f, %.3f]"
              % (len(ra), min(ra), max(ra)))
    if need("test_estimators.py (footnote: empirical-Bayes weights, rho=0.25)", "estimators.json"):
        r = load("estimators.json")
        print("   target HR@10 at rho=0.25: " + ", ".join(
            "%s %.2f" % (e, M([x["hr"] for x in r if x["est"] == e])) for e in ("shrink", "unshrunk", "eb"))
            + " (%d cells)" % (len(r) // 3))
    for f, what in (("diag_delta_e.log", "diag_delta_e.py: movement of the caught items' embeddings"),
                    ("diag_trace.log", "diag_trace.py: target logit over the rounds (first, last)")):
        path = os.path.join(RES, f)
        if not os.path.exists(path):
            print("   [not run] %s  (needs %s)" % (what, f)); continue
        lines = [l.rstrip() for l in open(path) if l.startswith("[") or l.startswith("   rd")]
        keep = lines if f == "diag_delta_e.log" else lines[:2] + lines[-1:]
        print("   " + what)
        for l in keep:
            print("      " + l.strip())


if __name__ == "__main__":
    rq1(); robustness(); rq2(); baselines(); rq3(); rq4(); sections_4_5()
