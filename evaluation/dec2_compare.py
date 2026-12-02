"""Dec 2 analysis: summary table, paired seed differences, McNemar tests, targeted-class recall.

Run from the repo root:  python -m evaluation.dec2_compare
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, ttest_rel

METRICS = Path("results/dec2_metrics")
EXPS = ["E1_baseline", "E2_uniform", "E3_static_cgda"]
SEEDS = [42, 123, 2026]
PAIRS = [("E1_baseline", "E2_uniform"), ("E1_baseline", "E3_static_cgda"), ("E2_uniform", "E3_static_cgda")]


def load(exp: str, seed: int) -> dict:
    return json.loads((METRICS / f"dec2_{exp}_seed{seed}.json").read_text())


def mcnemar_p(y: np.ndarray, pa: np.ndarray, pb: np.ndarray):
    """Exact McNemar on per-image correctness; returns (only A right, only B right, p)."""
    a, b = pa == y, pb == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return n01, n10, binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0


def main():
    runs = {e: [load(e, s) for s in SEEDS] for e in EXPS}
    out = {"summary": {}, "paired": {}, "mcnemar": {}, "targeted_recall": {}}

    print("\n== Mean ± SD over seeds (%) ==")
    for e, rs in runs.items():
        row = {}
        for split in ["val", "test"]:
            for key in ["accuracy", "macro_f1"]:
                v = np.array([r[split][key] for r in rs]) * 100
                row[f"{split}_{key}"] = [float(v.mean()), float(v.std(ddof=1))]
        out["summary"][e] = row
        print(f"{e:16s} " + "  ".join(f"{k}={m:.2f}±{s:.2f}" for k, (m, s) in row.items()))

    print("\n== Paired test differences, B - A (points) ==")
    for a, b in PAIRS:
        out["paired"][f"{b}-{a}"] = {}
        for key in ["accuracy", "macro_f1"]:
            va = np.array([r["test"][key] for r in runs[a]]); vb = np.array([r["test"][key] for r in runs[b]])
            d = (vb - va) * 100
            p = float(ttest_rel(vb, va).pvalue)
            out["paired"][f"{b}-{a}"][key] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "p": p}
            print(f"{b} - {a} test {key}: {d.mean():+.2f} ± {d.std(ddof=1):.2f}  (paired t p={p:.3f})")

    # Test labels in loader order (same for every run); needs the GTSRB data, so run this on Kaggle.
    from data_utils.gtsrb import load_samples
    y = np.array([lab for _, lab in load_samples("data", "test")])

    print("\n== McNemar per seed (n_A_only, n_B_only, p) ==")
    for a, b in PAIRS:
        res = [mcnemar_p(y, np.array(ra["test"]["pred"]), np.array(rb["test"]["pred"]))
               for ra, rb in zip(runs[a], runs[b])]
        out["mcnemar"][f"{b}-{a}"] = res
        print(f"{b} vs {a}: " + "  ".join(f"s{s}:({n01},{n10},p={p:.3f})" for s, (n01, n10, p) in zip(SEEDS, res)))

    boosted = [int(c) for c, p in runs["E3_static_cgda"][0]["class_probs"].items() if p > 0.5]
    print(f"\n== Mean test recall on boosted classes {boosted} (%) ==")
    for e, rs in runs.items():
        rec = np.array([[r["test"]["per_class_recall"][c] for c in boosted] for r in rs]).mean(0) * 100
        out["targeted_recall"][e] = {"classes": boosted, "per_class": rec.tolist(), "mean": float(rec.mean())}
        print(f"{e:16s} mean={rec.mean():.2f}  " + " ".join(f"{c}:{v:.1f}" for c, v in zip(boosted, rec)))

    # Does val difficulty predict test difficulty? (justifies or undermines val-guided CGDA)
    def one_minus_f1(C):
        C = np.array(C); tp = np.diag(C); d = C.sum(0) + C.sum(1)
        return 1 - 2 * tp / np.maximum(d, 1)
    rho = [spearmanr(one_minus_f1(r["val"]["confusion_matrix"]), one_minus_f1(r["test"]["confusion_matrix"]))[0]
           for r in runs["E1_baseline"]]
    out["val_test_spearman_E1"] = [float(x) for x in rho]
    print(f"\nE1 val-vs-test class difficulty Spearman per seed: {np.round(rho, 3).tolist()}")

    path = Path("results/analysis/dec2_comparison.json")
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
