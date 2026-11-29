"""Print Table 4 (cumulative ablation): each rung with the mirror scored at C h_u
(C = unflagged context covariance) and at h_u (C = I).

Pooled over the eight corpora, seeds and rho in {0.25, 0.5, 0.75}. net is computed per
run against the panel's pooled no-repair dc, net_i = (dc0 - dc_i) / dc0 * overlap_i, and
averaged; the +- is its standard error over runs.

Inputs: laddermf_<ds>.json (run_ladder_mf), laddergcn_<ds>.json (run_ladder_gcn),
        ladder_<ds>.json (run_ladder).
"""
from paperlib import ladder, net_runs, RUNGS

PANELS = [("squared loss (biased MF)", "laddermf_*.json"),
          ("BPR (LightGCN)", "laddergcn_*.json"),
          ("cross-entropy (SASRec)", "ladder_*.json")]


def panel(pattern):
    a = ladder(pattern)
    d0 = float(a["poisoned"][:, 0].mean())
    rows, ovs = [], []
    for r in RUNGS:
        cells = []
        for key in (r, r + " (free)"):
            d, o = a[key][:, 0], a[key][:, 1]
            cells.append((float(d.mean()),) + net_runs(d, o, d0))
            ovs.append(float(o.mean()))
        rows.append((r, cells))
    return d0, rows, max(ovs) - min(ovs), len(a[RUNGS[0]])


if __name__ == "__main__":
    print("Table 4 -- cumulative ablation (dc, net +- standard error over runs)")
    print("%-14s %28s %28s" % ("", "C = unflagged covariance", "C = I"))
    spread = 0.0
    for label, pat in PANELS:
        d0, rows, sp, n = panel(pat)
        spread = max(spread, sp)
        print("%s   no repair: dc %.3f   (%d runs per entry)" % (label, d0, n))
        for r, cells in rows:
            print("  %-12s" % r + "".join(
                "   %.3f  %+.2f +- %.2f      " % (d, round(net, 2) + 0.0, se) for d, net, se in cells))
    print("top-10 overlap varies by at most %.2f within a panel" % spread)
