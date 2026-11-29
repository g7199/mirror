"""Print Table 2 (recovery from a real detector) as plain text, from the deployment
outputs in results/. Run after run.sh has produced them.

Each cell is dc / overlap pooled over the four attacks and the seeds:
  dc      = rank distance of the target to the clean model  (lower is better)
  overlap = top-10 list overlap with the clean model        (higher is better)
  net     = fraction of the target's displacement undone, times the overlap kept.
Every method consumes the identical detector flags.
"""
import json, glob, os
import numpy as np
from collections import defaultdict

DSETS = ["ml100k", "ml1m", "ciao", "yelp_phoenix", "goodreads_comics",
         "amazon_vg23", "amazon_instr", "amazon_office"]
SHORT = {"ml100k": "ML-100K", "ml1m": "ML-1M", "ciao": "CiaoDVD", "yelp_phoenix": "Yelp",
         "goodreads_comics": "Goodrds", "amazon_vg23": "Amz-VG",
         "amazon_instr": "Amz-Ins", "amazon_office": "Amz-Off"}
ORDER = ["poisoned", "retrain-partial", "NegGrad+", "SSD", "Potion", "signed-HT", "MIRROR"]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("RES", "results"))


def _load(*patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(os.path.join(R, pat)):
            rows += json.load(open(p))
    return rows


def _acc(rows, keep_methods, mirror_name=None):
    a = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for x in rows:
        if x.get("attack") == "aush":          # not part of the threat suite
            continue
        m = "MIRROR" if (mirror_name and x["method"] == mirror_name) else x["method"]
        if m in keep_methods and x.get("dataset") in DSETS:
            a[m][x["dataset"]][0].append(x["dc"])
            a[m][x["dataset"]][1].append(x["overlap"])
    return a


def mf():
    a = _acc(_load("real2_mf*.json"),
             {"poisoned", "retrain-partial", "NegGrad+", "SSD", "Potion", "signed-HT"})
    b = _acc(_load("real7_mf*.json"), {"MIRROR"}, mirror_name="MIRROR (push-confined+q)")
    for d, v in b["MIRROR"].items():
        a["MIRROR"][d] = v
    return a


def panel(title, a):
    out = ["=== %s ===" % title]
    cols = [SHORT[d] for d in DSETS] + ["mean", "net"]
    out.append("%-16s" % "method" + "".join("%10s" % c for c in cols))
    d0v = [v for d in DSETS for v in a["poisoned"][d][0]]
    d0 = np.mean(d0v) if d0v else float("nan")
    for m in ORDER:
        cells, allv = [], ([], [])
        for d in DSETS:
            dv, ov = a[m][d]
            if dv:
                cells.append("%.2f/%.2f" % (np.mean(dv), np.mean(ov)))
                allv[0].extend(dv); allv[1].extend(ov)
            else:
                cells.append("--")
        if allv[0]:
            dm, om = np.mean(allv[0]), np.mean(allv[1])
            cells.append("%.2f/%.2f" % (dm, om))
            cells.append("0" if m == "poisoned" else "%+.2f" % ((d0 - dm) / d0 * om))
        else:
            cells += ["--", "--"]
        out.append("%-16s" % m + "".join("%10s" % c for c in cells))
    return "\n".join(out)


if __name__ == "__main__":
    print(__doc__.strip())
    print()
    print("Table 2. Recovery from a real operator-trained detector (no oracle).")
    print(panel("squared loss (biased MF)", mf()))
    print()
    print(panel("BPR (LightGCN)", _acc(_load("gcn_deploy_*.json"), set(ORDER),
                                       mirror_name="MIRROR (deployed)")))
    print()
    print(panel("cross-entropy (SASRec)", _acc(_load("seq_deploy_*.json"), set(ORDER),
                                               mirror_name="MIRROR (deployed)")))
