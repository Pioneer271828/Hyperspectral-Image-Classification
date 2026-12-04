"""Editable manuscript exhibits generated from the independently recounted numbers."""
from statistics import mean

from evidence import ARMS, EXPERIMENTS, HEADS, NORMS, SEEDS

ARM = dict(zip(ARMS, ("Full", "Important", "Low weight", "Random 67242", "Random 67243"), strict=True))
NORM = {"retained": "Retained", "fixed_row_mass": "Fixed row mass"}
HEAD = {"fused":"Fused", "graph":"Graph", "cnn":"CNN"}
H1 = "Table H1. Real five-tile Xuzhou 2 × 2 tests on a shared RTX 4090. Each arm runs one warmup, 12 warm and four cold scans of the same 3,920 pixels per head. Values are milliseconds. Forward includes construction where enabled. Cold is time to first publication. [W]"
H2 = "Table H2. Warm full-transaction contrasts within the same rotated round. Delta is second arm minus first. Ratio is the median of first divided by second. A win is a shorter transaction in the second arm. [W]"
H3 = "Table H3. Device telemetry in warm graph-replay transactions. Entry and exit are separate medians. Share divides their sum by the arm’s median full transaction. Each transaction makes two entry calls and one exit call to nvidia-smi. [W]"
I1 = "Table I1. WP06 compact journal engineering benchmark on RTX 4090 GPU 5. The synthetic fixture covers 10 arms and separates resumed reads, stage time and independent full-history audit time. Change is relative to legacy. [Y]"
I2 = "Table I2. Pavia University regular development readout. Each cell is fused / graph / CNN correct out of 45 per head. All arms use full frozen A2 for validation and select step 150. The same validation points recur in every arm and model seed. [Z]"
I3 = "Table I3. Pavia University matched contrasts in overall accuracy. Entries are important minus control, mean percentage points across three paired model seeds. The subset contains the same 33 directly reached points per seed. The regular readout uses full A2. Both diagnostics use arm-specific A2 at step 150. [Z]"
I4 = "Table I4. Per-class recall numerators for the important arm with retained row weight. Cells list seeds 64 / 512 / 2048. All uses regular full-A2 validation. Direct uses arm-specific A2. The evidence archive contains the remaining per-class contrasts. [Z]"
I5 = "Table I5. Pavia University real compact training and recovery. Each seed has 10 arms, 30 prefix and 120 resumed updates per arm, and zero-update completion and replay. Bytes count unique committed storage within each arm. [Z]"


def exhibit(caption, widths, headings, data):
    return caption, widths, [headings, *data]


def tables(timings, paired, engineering, counts, deltas, storage):
    yield exhibit(H1, (2340,1250,915,880,930,940,1190,1345),
                  ("Factorial arm", "Warm full p50 / p95", "Forward p50", "Build p50", "Load p50",
                   "Guard p50", "Graph check p50", "Cold first p50"),
                  [(arm, f"{m['warm_parent_p50_ms']:.2f} / {m['warm_parent_p95_ms']:.2f}",
                    f"{m['warm_elapsed_p50_ms']:.2f}", f"{m['warm_graph_p50_ms']:.2f}",
                    f"{m['warm_load_p50_ms']:.2f}", f"{m['warm_model_guard_p50_ms']:.2f}",
                    f"{m['warm_graph_val_p50_ms']:.2f}", f"{m['cold_first_pub_p50_ms']:.2f}")
                   for name, arms in EXPERIMENTS.items() for arm in arms for m in [timings[name,arm]]])
    yield exhibit(H2, (1940,2230,2190,1190,1110,1130),
                  ("Factorial", "First arm", "Second arm", "Delta (ms)", "Ratio (×)", "Wins / 12"),
                  [(k, a, b, f"{d:+.2f}", f"{s:.3f}", str(n)) for (k,a,b),(d,s,n) in paired.items()])
    yield exhibit(H3, (2370,1450,1450,1450,1690,1380),
                  ("Graph arm", "Entry (ms)", "Exit (ms)", "Sum (ms)", "Full p50 (ms)", "Share"),
                  [(arm, f"{m['entry']:.1f}", f"{m['exit']:.1f}", f"{m['telemetry']:.1f}",
                    f"{m['warm_parent_p50_ms']:.2f}", f"{m['telemetry_pct']:.1f}%")
                   for arm in EXPERIMENTS["graph-replay"] for m in [timings["graph-replay",arm]]])
    keys = ("total_bytes","max_atomic_write_bytes","restore_read_bytes","restore_seconds","run_seconds","audit_seconds")
    labels = ("Committed storage (B)","Max atomic write (B)","Restored read volume (B)",
              "Restore time (s)","All stages (s)","Full-history audit (s)")
    yield exhibit(I1, (3850,2110,2110,1720), ("Measure","Legacy","Compact","Change"),
                  [(label, f"{a:,}" if k.endswith("bytes") else f"{a:.4f}",
                    f"{b:,}" if k.endswith("bytes") else f"{b:.4f}", f"{d:+.2f}%")
                   for k,label in zip(keys,labels,strict=True) for a,b,d in [engineering["gpu5",k]]])

    def triplet(seed, norm, arm):
        return " / ".join(str(sum(counts[seed,norm,arm,"last",h,c] for c in range(1,10))) for h in HEADS)

    yield exhibit(I2, (810,1480,1500,1500,1500,1500,1500),
                  ("Seed","Row mass",*(ARM[a] for a in ARMS)),
                  [(str(seed),NORM[norm],*(triplet(seed,norm,a) for a in ARMS))
                   for seed in SEEDS for norm in NORMS])
    yield exhibit(I3, (2530,1670,1270,1440,1440,1440),
                  ("Readout / support","Row mass","Head","Low weight","Random 67242","Random 67243"),
                  [(label, NORM[norm], HEAD[h],
                    *(f"{v:+.3f}" if abs(v)>1e-8 else "0.000" for v in
                      (100*mean(deltas[norm,mode,h,a])/n for a in ARMS[2:])))
                   for mode,label,n in (("last","Regular / 45",45),("diagnostic_all","Arm A2 / 45",45),
                                        ("diagnostic_direct","Direct / 33",33))
                   for norm in NORMS for h in HEADS])
    direct = (5,4,4,4,4,4,0,3,5)

    def by_seed(class_id, head, mode):
        if mode == "diagnostic_direct" and not direct[class_id-1]:
            return "N/A"
        return " / ".join(str(counts[s,"retained","important",mode,head,class_id]) for s in SEEDS)

    yield exhibit(I4, (750,780,1150,1150,1150,910,1300,1300,1300),
                  ("Class","All n","All fused","All graph","All CNN","Direct n","Direct fused","Direct graph","Direct CNN"),
                  [(str(c),"5",*(by_seed(c,h,"last") for h in HEADS),str(direct[c-1]),
                    *(by_seed(c,h,"diagnostic_direct") for h in HEADS)) for c in range(1,10)])
    yield exhibit(I5, (1420,1530,1570,1440,1690,2140),
                  ("Seed","Updates","Commits","Re-entry","Prefix exact","Committed B"),
                  [(str(seed),"1,500","110","0","10 / 10",f"{storage[seed]:,}") for seed in SEEDS] +
                  [("Total","4,500","330","0","30 / 30",f"{sum(storage.values()):,}")])
