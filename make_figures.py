"""Draw Figure 2 (dc against recall per attack, eight MF corpora) and Figure 3 (dc
against recall per loss instance), and print the plotted values.

Both read the same raw outputs as Table 3 (see paperlib.py), so figures and table
cannot disagree. Writes figures/fig_main.pdf and figures/fig_three.pdf.
"""
import os
import numpy as np
from paperlib import mf_rows, series, RHOS, ATTACKS, HERE

RH = RHOS
KEYS = ["poisoned", "retrain-partial", "signed-HT", "MIRROR"]


def fig2_values():
    rows = mf_rows()
    out = {}
    for att in ATTACKS:
        sub = [x for x in rows if x["attack"] == att]
        out[att] = {"poisoned": float(np.mean([x["dc"] for x in sub if x["method"] == "poisoned"]))}
        for meth, lab in (("mirror", "MIRROR"), ("cure", "signed-HT"),
                          ("retrain_partial", "retrain-partial")):
            out[att][lab] = [float(np.mean([x["dc"] for x in sub
                                            if x["method"] == meth and x["rho"] == r])) for r in RH]
    return out


def main():
    f2 = fig2_values()
    f3 = {fam: series(fam) for fam in ("MF", "LightGCN", "SASRec")}
    print("Figure 2 -- dc vs rho per attack (eight MF corpora), rho = .25 .5 .75 1")
    for att, v in f2.items():
        print("  %-10s no repair %.3f" % (att, v["poisoned"]))
        for lab in ("MIRROR", "signed-HT", "retrain-partial"):
            print("     %-16s %s" % (lab, " ".join("%.3f" % t for t in v[lab])))
    print("Figure 3 -- dc vs rho per loss instance, rho = .25 .5 .75 1")
    for fam, v in f3.items():
        for k in KEYS:
            print("  %-9s %-16s %s" % (fam, k, " ".join("%.3f" % t for t in v[k])))
    if os.environ.get("NOPLOT") == "1":
        return
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    import figstyle
    figstyle.use()
    C = figstyle.C
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

    # ---- Figure 2
    S2 = [("MIRROR", "MIRROR", C["mirror"], "-", "o"),
          ("signed-HT", "signed-HT", C["signed"], (0, (3, 1.4, 1, 1.4)), "s"),
          ("retrain-partial", "retrain-part.", C["retrain"], (0, (5, 2)), "^")]
    fig, axes = plt.subplots(1, 4, figsize=(3.34, 1.10), sharey=True)
    for j, att in enumerate(ATTACKS):
        ax = axes[j]
        ax.axhline(f2[att]["poisoned"], color=C["poisoned"], ls=(0, (1, 1.6)), lw=1.0, zorder=1)
        for key, lab, col, ls, mk in S2:
            ax.plot(RH, f2[att][key], color=col, ls=ls, marker=mk, ms=2.2, mew=0,
                    lw=1.4 if key == "MIRROR" else 1.0, zorder=4 if key == "MIRROR" else 3,
                    clip_on=False, label=lab if j == 0 else None)
        ax.set_title(att, fontsize=7, pad=3)
        ax.set_xticks(RH); ax.set_xticklabels([".25", ".5", ".75", "1"], fontsize=6)
        ax.tick_params(axis="y", labelsize=6, length=2)
        ax.tick_params(axis="x", length=2, pad=1)
        ax.set_ylim(-0.02, 0.72); ax.set_xlim(0.22, 1.03)
        if j == 0:
            ax.set_ylabel(r"$\mathrm{dc}$", fontsize=7, labelpad=2)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6])
    fig.text(0.55, 0.005, r"identified fraction $\rho$", fontsize=7, ha="center")
    h, l = axes[0].get_legend_handles_labels()
    h.append(mlines.Line2D([], [], color="black", ls=":", lw=0.9)); l.append("no repair")
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=5.6, frameon=False,
               handlelength=1.9, columnspacing=0.9, handletextpad=0.4,
               bbox_to_anchor=(0.53, 1.035))
    fig.tight_layout(rect=(0, 0.06, 1, 0.845), w_pad=0.5)
    figstyle.finish(fig, os.path.join(HERE, "figures", "fig_main.pdf"))

    # ---- Figure 3
    S3 = {"poisoned": figstyle.STYLE["poisoned"], "retrain-partial": figstyle.STYLE["retrain"],
          "signed-HT": figstyle.STYLE["signed"], "MIRROR": figstyle.STYLE["mirror"]}
    fig, axes = plt.subplots(1, 3, figsize=(3.34, 1.62), sharey=True)
    for ax, (title, rows) in zip(axes, f3.items()):
        for key in KEYS:
            c, ls, lab = S3[key]
            ax.plot(RH, rows[key], ls=ls, color=c, marker="o", ms=2.2, mew=0,
                    lw=1.4 if key == "MIRROR" else 1.1, zorder=3 if key == "MIRROR" else 2,
                    label=lab, clip_on=False)
        ax.set_title(title, pad=3, fontsize=8)
        ax.set_xticks(RH); ax.set_xticklabels([".25", ".5", ".75", "1"], fontsize=6.5)
        ax.set_xlim(0.22, 1.03); ax.set_ylim(bottom=0)
        ax.margins(y=0.12)
        ax.tick_params(axis="both", pad=1.5)
    axes[1].set_xlabel(r"identified fraction $\rho$", labelpad=1.5)
    axes[0].set_ylabel(r"distance, $\mathrm{dc}$", labelpad=2)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=2, handlelength=1.7,
               borderaxespad=0.0, columnspacing=1.3, handletextpad=0.5, frameon=False)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.20, 1, 1))
    figstyle.finish(fig, os.path.join(HERE, "figures", "fig_three.pdf"))


if __name__ == "__main__":
    main()
