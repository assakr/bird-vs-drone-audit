"""collect_review.py - tables for the reviewer-driven checks (rev. 6).

Reads eval_v2.json files written by tools/evaluate_v2.py and writes runs/REVIEW_TABLES.md:
  1. every ablation / decomposition run scored on the clean VALIDATION split
     (eval_v2_val) next to its test score (eval_v2_test), with the rank on each split;
  2. repeated runs (seed 0/unseeded, 1, 2) of B0, C3 and A7 on test and validation,
     with Welch 95% intervals for the differences B0 - A7 and C3 - A7.
"""
import json, math, statistics as st
from pathlib import Path

RUNS = Path("runs")
ABL = ["A0_plain", "A1_p2", "A2_p2_msfe", "A3_p2_msfe_cbam", "A4_p2_msfe_cbam_bff", "A5_full_ciou", "A6_full_wiou",
       "B0_plain_sa", "B1_p2_sa", "B2_p2_msfe_sa", "B3_p2_msfe_cbam_sa", "B4_p2_msfe_cbam_bff_sa", "B5_full_ciou_sa",
       "A7_full_wiou_scaleaware", "C1_sa_obj1", "C2_sa_single_cell", "C3_sa_all_levels"]
SEED_GROUPS = ["B0_plain_sa", "C3_sa_all_levels", "A7_full_wiou_scaleaware"]


def get(run, split):
    f = RUNS / run / f"eval_v2_{split}" / "eval_v2.json"
    if not f.exists():
        return None
    r = json.load(open(f))["overall"]
    return 100 * r["mAP50"], 100 * r["mAP50_95"]


def tcrit(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:   # small table fallback
        tab = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 8: 2.31, 10: 2.23}
        return tab.get(int(df), 2.0)


def welch(a, b):
    """95% Welch interval for mean(a) - mean(b)."""
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    d = st.mean(a) - st.mean(b)
    return d, d - tcrit(df) * se, d + tcrit(df) * se


lines = ["## 1. Ablation runs on the clean validation split and on the test split", "",
         "| Run | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 |", "|---|---|---|---|---|"]
for run in ABL:
    v, t = get(run, "val"), get(run, "test")
    f = lambda x, i: f"{x[i]:.1f}" if x else "-"
    lines.append(f"| {run} | {f(v, 0)} | {f(v, 1)} | {f(t, 0)} | {f(t, 1)} |")

lines += ["", "## 2. Repeated runs (mean ± sample std)", "",
          "| Config | Runs | Test mAP50 | Test mAP50-95 | Val mAP50 | Val mAP50-95 |", "|---|---|---|---|---|---|"]
seeds = {}
for base in SEED_GROUPS:
    names = [base, f"{base}_s1", f"{base}_s2"]
    seeds[base] = {s: [x for x in (get(n, s) for n in names) if x] for s in ("test", "val")}
    def ms(xs, i):
        if not xs:
            return "-"
        v = [x[i] for x in xs]
        return f"{st.mean(v):.1f} ± {st.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f} (n=1)"
    lines.append(f"| {base} | {len(seeds[base]['test'])} | {ms(seeds[base]['test'], 0)} | {ms(seeds[base]['test'], 1)}"
                 f" | {ms(seeds[base]['val'], 0)} | {ms(seeds[base]['val'], 1)} |")
lines += [""]
for a in ("B0_plain_sa", "C3_sa_all_levels"):
    for s in ("test", "val"):
        A = [x[0] for x in seeds[a][s]]; B = [x[0] for x in seeds["A7_full_wiou_scaleaware"][s]]
        if len(A) > 1 and len(B) > 1:
            d, lo, hi = welch(A, B)
            lines.append(f"{a} - A7, {s} mAP50: {d:+.1f} points (Welch 95% interval {lo:+.1f} to {hi:+.1f})")
(RUNS / "REVIEW_TABLES.md").write_text("\n".join(lines) + "\n")
json.dump(seeds, open(RUNS / "review_seeds.json", "w"), indent=1)
print("\n".join(lines))
