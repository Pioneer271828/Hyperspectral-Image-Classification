"""Scoped English edits and figures for Paper 1 Word 008."""

DATE = "4 December 2026"

ABSTRACT = (
    "We study region-relative pixel residuals and auxiliary supervision in a hyperspectral pixel–region classifier. "
    "The residual and an unconstrained projection of the same regional context represent the same linear function family. "
    "Under fused-only supervision in the historical three-scene experiment, the residual increased equal-scene test "
    "overall accuracy by [[formula]] percentage points (mean ± sample SD, three paired model seeds). The gain reversed "
    "when HongHu was omitted. An exact-capacity pointwise comparison on the checkpoint-selection development role gave "
    "+0.4206 points for the residual, while Pavia University class 3 lost 3.0303 points of recall and failed the "
    "prespecified protection criterion. A separate Pavia University fixed-graph retraining study completed 4,500 "
    "updates across 30 matched arms. Preferential deletion of high-weight edges produced no consistent fused accuracy "
    "loss on 45 shared development points or the 33 directly reached points. In a five-tile Xuzhou deployment study, "
    "cached INT8 forward latency was 110.75 ms versus 237.02 ms with INT8 graph rebuilding. Device telemetry accounted "
    "for 50.7%–60.2% of full-transaction latency by arm. Evidence is limited to the frozen transductive roles, the released "
    "development bank and the authenticated deployment capsule."
)

SCOPE_FROZEN = (
    "WP08 replaced edges within a fixed neighbor budget on frozen Pavia University and Xuzhou models. In Pavia "
    "University, the distant random arm yielded one more correct fused decision and the spectral arm two more correct "
    "graph decisions, each out of 135 repeated observations. Xuzhou correct counts were unchanged across arms. HongHu "
    "had zero eligible replacement slots in this replay. In separate controlled two-hop tasks with equal training budgets, "
    "the graph and fused heads each scored 36/72 after WP06 cut the only informative path, versus 72/72 when it remained. "
    "With WP08 they each scored 72/72 after informative reconnection, versus 36/72 with a same-distance uninformative source. "
    "These tests establish a role for a reachable informative source under their controlled conditions. The real-scene "
    "replacement studies held weights fixed. Later Pavia University fixed-deletion retraining tests a distinct intervention "
    "on the released development bank. [U,V,Z]"
)

LIMIT = (
    "The five-tile Xuzhou 2 × 2 deployment studies use a shared RTX 4090 and preserve authenticated endpoint hashes "
    "within each execution route. The comparisons establish runtime for this capsule and transaction boundary. The physical "
    "compaction factorial and isolated donor readout remain controlled synthetic evidence. Completed Pavia University "
    "fixed-graph retraining covers the released development bank and one fixed update schedule. Model seeds reuse the "
    "same labels and spatial blocks. Independent spatial confirmation and cross-sensor accuracy remain open. [P,Q,M,W,Y,Z]"
)

DISCUSSION = (
    "Frozen M3 and WP06 interventions show that the graph path consumes assignments and support and can change "
    "decisions while leaving the CNN unchanged. Pavia University fixed-graph retraining supplies a real development "
    "contrast whose fused endpoint is largely tied across matched deletion arms at 150 updates. These experiments "
    "vary support under different objectives, layouts and model states from the S2 residual comparison. The historical "
    "J2 boundary analysis found a HongHu width-one fused boundary effect of [[formula]] pp and had no eligible "
    "Pavia University boundary pixels under its sparse-label rule. Unlabeled zero cannot serve as background. The "
    "results support no universal boundary-restoration mechanism. [M,G,D,Z]"
)

CONCLUSION = (
    "The historical S2 residual result depends on the evaluated scenes, and the S2-scale exact-capacity comparison "
    "fails the protected class-3 recall criterion despite a +0.4206 pp selected-development gain. Short-budget "
    "same-context controls give a negative mean residual contrast while fixed-state mappings verify functional "
    "equivalence. The separate Pavia University retraining shows no consistent fused accuracy penalty from high-weight "
    "edge deletion under the frozen 150-step design. On the authenticated Xuzhou capsule, bounded replay removes "
    "warm graph construction and reduces INT8 forward time to 110.75 ms. Its warm full transaction remains about "
    "1.21 s because transaction instrumentation and safeguards persist. A common-cost comparison of the S2 accuracy "
    "recipes, full-scale same-context controls and independent spatial confirmation remain open. [H,S,D,W,Z]"
)

VERSION = (
    "Word version 008 extends the accepted version 007 with the real five-tile Xuzhou factorials, an embedded "
    "vector Figure 4, WP06 compact-journal engineering and released Pavia University fixed-graph retraining."
)

FIGURE = (
    "Figure 4. Deployment and checkpoint-journal benchmarks from version 007. Panel (a) decomposes the earlier "
    "five-tile Xuzhou full-transaction timing experiment (Table F1). Panel (b) shows the synthetic WP08 checkpoint "
    "depth fixtures (Table G2). The later Xuzhou factorials and real Pavia University journal results appear in "
    "Appendices H and I. [P,M,W,Y,Z]"
)
FIGURE_ALT = (
    "Two panels show the earlier Xuzhou warm full-transaction cost by deployment arm and legacy versus compact "
    "checkpoint sizes and audit times for three synthetic WP08 journal depths."
)

WP10 = (
    "On the same authenticated five-tile Xuzhou capsule, we ran two rotated 2 × 2 factorials covering FP32 versus "
    "CUDA INT8, crossed first with reload versus residency and then with rebuilding versus bounded frozen-graph replay. "
    "Each factorial contains one warmup, 12 warm and four cold scans per arm (136 total). Each scan processes 3,920 "
    "pixels per head. The 15 tile–head probability digests were stable within each qualified execution route. The "
    "archived V5 fused, graph and CNN counts remained 17/45, 25/45 and 8/45 with five points per class. The scans "
    "performed zero label reads, query reads, calibration updates or optimizer updates. [W]",
    "In the residency factorial, median per-scan model load fell from 53.60 ms (FP32) and 79.35 ms (INT8) to zero. "
    "The resident model guards cost 15.96–16.88 ms. Relative to FP32 reload, the median within-round full-transaction "
    "delta was −39.49 ms for FP32 residency (7/12 wins), −2.37 ms for INT8 reload (6/12) and −49.83 ms for INT8 "
    "residency (6/12). Arm medians and paired medians describe different summaries of the same rotated observations. [W]",
    "In the graph factorial, five builds per warm scan became five reuses. Median graph construction time fell from "
    "151.54 ms in FP32 and 159.78 ms in INT8 to zero, with 427,820 B of cache tensors and 35.76–37.21 ms of graph "
    "validation. INT8 forward fell from 237.02 to 110.75 ms (2.14×). Warm INT8 reuse took 1,209.98 ms per full "
    "transaction and was +73.35 ms slower at the paired median versus FP32 rebuilding (4/12 wins). Two entry and one "
    "exit nvidia-smi calls account for 50.7%–60.2% of the warm full transaction across the four graph arms. "
    "The benchmark report originally summarized this overhead as approximately 55%–65%. Table H3 uses the raw "
    "receipts to divide the sum of each arm’s entry and exit medians by its full-transaction median. [W]"
)

WP06 = (
    "The opt-in WP06 journal binds the same compact format to the plan, independent approval and each arm. In the "
    "10-arm synthetic RTX 4090 GPU 5 fixture, it reduced committed bytes by 39.92%, resume reads by 90.16% and "
    "restore time by 82.64% versus the legacy format. Completed states matched the uninterrupted reference. "
    "The ENOSPC trial discarded uncommitted work and recovered exactly on retry. Full-history audit time was "
    "8.7095 s for legacy and 8.6760 s for compact. [Y]",
    "Pavia University then used the released development bank with Q-weighted centroid distance binning. Per seed, "
    "150/150 exposures from 30 unique train tiles and 41/41 development tiles meet the fixed four-edge contract. "
    "Each seed pairs a full graph, importance and low-weight deletion, and random masks 67242 and 67243 under "
    "retained and fixed-row-mass normalization. Seeds 64, 512 and 2048 share the same 45 labeled validation "
    "locations (five per class). The three runs measure model-seed variation on that fixed bank. The three-scene "
    "feasibility audit still places Xuzhou and HongHu on the shared full-graph fallback. [Y,Z]",
    "All 30 real arms trained for 150 steps and selected the final step by fusion development NLL. In the regular "
    "full-A2 readout, 16/18 fused comparisons between the importance arm and the three matched deletion controls "
    "tie in correct counts. In seed 64 with retained weight, class 8 is 3/5 for importance versus 2/5 for low weight. "
    "In seed 512 with fixed row mass, class 3 is 0/5 for importance versus 1/5 for random mask 67242. The same class "
    "change (0/4 versus 1/4) is the sole fused difference among 18 comparisons on 33 directly reached points. "
    "Class 7 has zero support in that subset. Tables I2–I4 report all three heads. The paired results provide no "
    "consistent high-weight deletion penalty at this training budget. [Z]",
    "The 30 real arms produced 330 compact commits occupying 240,845,905 B. All completion re-entries added zero "
    "updates. An independent full-history scan verified every commit and reproduced both three-head endpoints. "
    "Independent replays of each step-30 checkpoint restored model, Adam and RNG state exactly and reproduced "
    "three-head validation summaries over all 41 development tiles. The archived engineering savings compare "
    "legacy and compact formats on a synthetic fixture. The real run measures compact storage directly. [Y,Z]"
)

PROVENANCE = (
    "W records the real Xuzhou two-factor benchmarks and independent audit (c6c9085776f44c6dc64a1a19757dcba23ecfa905). "
    "Y records the WP06 journal adaptation, GPU 5 fixture and zero-update three-scene feasibility (84faa03ab413324b337d3fd1f525fbda451afde4). "
    "Z records the separately signed Pavia University run and Issue 543 recovery audit "
    "(producer 84faa03ab413324b337d3fd1f525fbda451afde4, replay tool 8a39eca8545c63a1e33b305b2790ccd9ae9880fb). "
    "The accompanying evidence package contains the per-arm and per-class receipts and their SHA-256 pins."
)
