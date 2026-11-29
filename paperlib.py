"""Shared loaders for the table / figure / in-text-number builders.

Every builder reads raw run outputs from one directory:

    RES=paper_results python3 make_table3.py     # the outputs behind the paper
    python3 make_table3.py                       # your own runs in results/

The directory is selected by the RES environment variable (default: results).
"""
import glob, json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, os.environ.get("RES", "results"))

DSETS = ["ml100k", "ml1m", "ciao", "yelp_phoenix", "goodreads_comics",
         "amazon_vg23", "amazon_instr", "amazon_office"]
SHORT = {"ml100k": "ML-100K", "ml1m": "ML-1M", "ciao": "CiaoDVD", "yelp_phoenix": "Yelp",
         "goodreads_comics": "Goodreads", "amazon_vg23": "Amz-VG",
         "amazon_instr": "Amz-Instr", "amazon_office": "Amz-Off",
         "epinions": "Epinions", "movietweetings": "MovieTweetings",
         "bookcrossing": "BookCrossing"}
AMAZON = ["amazon_vg23", "amazon_instr", "amazon_office"]
N_USERS = {"ml100k": 943, "ml1m": 6040, "ciao": 789, "yelp_phoenix": 3536,
           "goodreads_comics": 6594, "amazon_vg23": 11658, "amazon_instr": 3911,
           "amazon_office": 6338}                      # genuine users per corpus
DEV5 = ["ml100k", "ml1m"] + AMAZON
ORDER = ["poisoned", "retrain-partial", "NegGrad+", "SSD", "Potion", "signed-HT", "MIRROR"]
RHOS = [0.25, 0.5, 0.75, 1.0]
ATTACKS = ["random", "average", "bandwagon", "segment"]


def load(*patterns):
    rows = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(RES, pat))):
            rows += json.load(open(p))
    return rows


def have(*patterns):
    return all(glob.glob(os.path.join(RES, p)) for p in patterns)


# ---------------------------------------------------------------- MF controlled sweep
def mf_rows(dsets=DSETS):
    """run_mirror_final outputs (mfns_<ds>.json), one row per (cell, rho, method), with
    dc = |target rank - clean target rank| attached."""
    seen = {}
    for x in load("mfns_*.json"):
        if x["dataset"] in dsets:
            seen[(x["dataset"], x["attack"], x["seed"], x.get("rho"), x["method"])] = x
    rows = [seen[k] for k in sorted(seen, key=str)]
    gold = {(x["dataset"], x["attack"], x["seed"]): x["target_rankfrac"]
            for x in rows if x["method"] == "gold"}
    for x in rows:
        x["dc"] = abs(x["target_rankfrac"] - gold[(x["dataset"], x["attack"], x["seed"])])
        x["overlap"] = x.get("topk_overlap_gold")
    return rows


MF_NAME = {"poisoned": "poisoned", "retrain_partial": "retrain-partial",
           "cure": "signed-HT", "mirror": "MIRROR"}


def acc_mf(rho=0.5):
    """method -> dataset -> ([dc], [overlap]) for the MF panel of Table 3."""
    rows = mf_rows()
    gold = {(x["dataset"], x["attack"], x["seed"]): x["target_rankfrac"]
            for x in rows if x["method"] == "gold"}
    a = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for x in rows:
        m = MF_NAME.get(x["method"])
        if m and (m == "poisoned" or x.get("rho") == rho):
            a[m][x["dataset"]][0].append(x["dc"]); a[m][x["dataset"]][1].append(x["overlap"])
    # MF unlearning baselines (run_ssd.py, run_neggrad.py): SSD is averaged over its
    # (alpha, beta) grid; Potion and NegGrad+ run one configuration.
    nm = {"ssd": "SSD", "potion": "Potion", "neggrad": "NegGrad+"}
    for x in load("ssd_mf.json", "neggrad_mf.json"):
        m = nm.get(x.get("method"))
        k = (x["dataset"], x["attack"], x["seed"])
        if m and k in gold and x.get("rho") == rho:
            a[m][x["dataset"]][0].append(abs(x["target_rankfrac"] - gold[k]))
            a[m][x["dataset"]][1].append(x["topk_overlap_gold"])
    return a


def acc_gen(pattern, signed, rho=0.5):
    """Same accumulator for the graph / sequential sweeps (run_gcn_all, run_seq_all).
    `signed` names the signed realisation that stands in the signed-HT row."""
    a = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for x in load(pattern):
        if x["dataset"] not in DSETS:
            continue
        m = x["method"]
        if m == signed:
            m = "signed-HT"
        elif m.startswith("signed-HT"):
            continue
        if m == "poisoned" or x.get("rho") == rho:
            a[m][x["dataset"]][0].append(x["dc"]); a[m][x["dataset"]][1].append(x["overlap"])
    return a


GCN_SIGNED, SEQ_SIGNED = "signed-HT (loss only)", "signed-HT (matched)"


def pooled(a):
    """method -> (mean dc, mean overlap, net); net = (dc0 - dc) / dc0 * overlap with
    dc0 the pooled no-repair dc, as in every table."""
    d0 = float(np.mean([v for ds in DSETS for v in a["poisoned"][ds][0]]))
    out = {}
    for m in ORDER:
        dv = [v for ds in DSETS for v in a[m][ds][0]]
        ov = [v for ds in DSETS for v in a[m][ds][1]]
        if dv:
            dm, om = float(np.mean(dv)), float(np.mean(ov))
            out[m] = (dm, om, 0.0 if m == "poisoned" else (d0 - dm) / d0 * om)
    return out


def series(family):
    """dc against rho for Figure 3: {method: [dc at each rho]}, poisoned flat."""
    out = {}
    if family == "MF":
        rows = mf_rows()
        acc = defaultdict(lambda: defaultdict(list))
        for x in rows:
            if x["method"] in MF_NAME:
                acc[MF_NAME[x["method"]]][x.get("rho")].append(x["dc"])
    else:
        pat, signed = (("gcn_*_all.json", GCN_SIGNED) if family == "LightGCN"
                       else ("sasrec_*_all.json", SEQ_SIGNED))
        acc = defaultdict(lambda: defaultdict(list))
        for x in load(pat):
            if x["dataset"] not in DSETS:
                continue
            m = "signed-HT" if x["method"] == signed else x["method"]
            if m in ("poisoned", "retrain-partial", "signed-HT", "MIRROR"):
                acc[m][x.get("rho")].append(x["dc"])
    d0 = float(np.mean(acc["poisoned"][None]))
    for m, per in acc.items():
        out[m] = [d0] * 4 if m == "poisoned" else [float(np.mean(per[q])) for q in RHOS]
    return out


# ---------------------------------------------------------------- ablation ladder
RUNGS = ["reflection", "+ shrinkage", "+ iteration"]


def ladder(pattern):
    """Deduplicated ladder cells -> {method: [(dc, overlap), ...]} in a fixed order."""
    seen = {}
    for x in load(pattern):
        if x["dataset"] in DSETS and x["method"] != "(no channel)":
            seen[(x["dataset"], str(x.get("attack")), x["seed"], str(x.get("rho")), x["method"])] = x
    out = defaultdict(list)
    for k in sorted(seen):
        out[k[4]].append((seen[k]["dc"], seen[k]["overlap"]))
    return {m: np.asarray(v, dtype=float) for m, v in out.items()}


def net_runs(d, o, d0):
    """Per-run net against a pooled no-repair dc, net_i = (d0 - dc_i) / d0 * overlap_i:
    its mean and standard error over runs (Table 4 and the +- quoted in the text)."""
    net = (d0 - np.asarray(d, dtype=float)) / d0 * np.asarray(o, dtype=float)
    return float(net.mean()), float(net.std(ddof=1) / np.sqrt(len(net)))


def tci(x, level=0.975):
    """Mean and two-sided 95% t interval of a 1-D sample."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(level, len(x) - 1)
    return float(m), float(m - t * se), float(m + t * se)
