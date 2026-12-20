"""Step 8. Checks on the pipeline outputs.

1. Splits: unique patients, one fold per patient per repeat, folds 0-4 all used.
2. Predictions: every patient has a prediction for every repeat, method and condition.
3. Recompute: natural-condition AUROC from the saved predictions equals results_robustness.csv.
4. Optional re-run comparison:  python 08_sanity_checks.py --other outputs_seed1
   (run the whole pipeline again with SEED=1 and OUT_DIR=outputs_seed1, then compare).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT, N_REPEATS, N_FOLDS, conditions, load_patients
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("evalmod", str(Path(__file__).with_name("06_evaluate_robustness.py")))
ev = importlib.util.module_from_spec(spec)
sys.modules["evalmod"] = ev
spec.loader.exec_module(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", help="results folder of a second run with a different SEED")
    a = ap.parse_args()
    pat = load_patients()
    ok = True

    assert pat.id.is_unique, "duplicate patient ids"
    for r in range(N_REPEATS):
        f = pat[f"fold_r{r}"]
        assert set(f.unique()) == set(range(N_FOLDS)), f"repeat {r}: folds missing"
    print("splits OK: one fold per encounter per repeat")
    assert "person" in pat.columns, "patients_splits.csv has no 'person' column: re-run step 01"
    for r in range(N_REPEATS):
        assert (pat.groupby("person")[f"fold_r{r}"].nunique() == 1).all(), f"a child is split across folds (repeat {r})"
    for col in ("holdout_2014to2015", "holdout_2015to2014"):
        side = pat[pat[col].isin(["train", "test"])].groupby("person")[col].nunique()
        assert (side == 1).all(), f"a child is on both sides of {col}"
    print(f"grouping OK: {pat.person.nunique()} children in {len(pat)} encounters; no child crosses a fold or a campaign test")

    pred = pd.read_csv(OUT / "pred_patient_cv.csv", dtype={"id": str})
    n_conds = len(conditions())
    counts = pred.groupby(["method", "repeat", "condition"]).id.nunique()
    expected = len(pat)
    bad = counts[counts != expected]
    if len(bad):
        ok = False
        print("prediction coverage problems (method, repeat, condition -> n patients):\n", bad.head(10))
    print(f"coverage: {pred.method.nunique()} methods x {N_REPEATS} repeats x {n_conds} conditions, "
          f"{'all' if not len(bad) else 'NOT all'} with {expected} patients")
    assert not pred.p.isna().any(), "NaN predictions"

    res = pd.read_csv(OUT / "results_robustness.csv")
    lab = pat.set_index("id").murmur_bin.dropna()
    nat = pred[pred.condition == "natural"].groupby(["id", "method"]).p.mean().unstack()
    for m in nat.columns:
        recomputed = ev.auroc(lab.values.astype(int), nat.loc[lab.index, m].values)
        saved = res[(res.target == "main") & (res.group == "natural_all") & (res.method == m)
                    & (res.metric == "auroc")].est.iloc[0]
        flag = "OK" if abs(recomputed - saved) < 1e-9 else "MISMATCH"
        ok &= flag == "OK"
        print(f"recompute {m:13s} saved {saved:.4f} recomputed {recomputed:.4f} {flag}")

    if a.other:
        other = pd.read_csv(Path(a.other) / "results_robustness.csv")
        keys = ["target", "group", "method", "metric"]
        mg = res.merge(other, on=keys, suffixes=("", "_other"))
        d = (mg.est - mg.est_other).abs()
        print(f"re-run comparison: max |difference| {d.max():.3f}, mean {d.mean():.3f}; "
              f"share of estimates inside the other run's 95% CI: "
              f"{((mg.est >= mg.lo_other) & (mg.est <= mg.hi_other)).mean():.2f}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
