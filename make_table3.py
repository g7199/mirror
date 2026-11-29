"""Print Table 3 (controlled identification at rho = 0.5): for each loss instance, the
dc / overlap pooled over the eight corpora and the net score.

Inputs (RES directory, see paperlib.py):
  MF        mfns_<ds>.json (run_mirror_final), ssd_mf.json (run_ssd),
            neggrad_mf.json (run_neggrad)
  LightGCN  gcn_<ds>_all.json   (run_gcn_all)
  SASRec    sasrec_<ds>_all.json (run_seq_all)
"""
from paperlib import acc_mf, acc_gen, pooled, ORDER, GCN_SIGNED, SEQ_SIGNED

INST = [("squared loss (MF)", acc_mf()),
        ("BPR (LightGCN)", acc_gen("gcn_*_all.json", GCN_SIGNED)),
        ("cross-entropy (SASRec)", acc_gen("sasrec_*_all.json", SEQ_SIGNED))]

if __name__ == "__main__":
    P = [pooled(a) for _, a in INST]
    print("Table 3 -- partial identification at rho=0.5, pooled over eight corpora")
    print("%-18s" % "method" + "".join("%26s" % lab for lab, _ in INST))
    print("%-18s" % "" + "".join("%17s%9s" % ("dc/ov", "net") for _ in INST))
    for m in ORDER:
        line = "%-18s" % m
        for pk in P:
            if m not in pk:
                line += "%17s%9s" % ("--", "--"); continue
            dm, om, nv = pk[m]
            line += "%17s%9s" % ("%.2f/%.2f" % (dm, om), "0" if m == "poisoned" else "%+.2f" % nv)
        print(line)
