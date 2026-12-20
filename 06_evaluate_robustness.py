"""Step 6. Robustness evaluation with child-level (cluster) bootstrap 95% confidence intervals.

Metrics: AUROC, AUPRC, and unweighted mean sensitivity (UMS = mean of sensitivity and specificity).
UMS operating point: Youden threshold chosen on each method's natural-condition predictions, then
held fixed for every removal condition of that method. This threshold is chosen on the same
out-of-fold predictions it is evaluated on, so UMS is slightly optimistic and equally so for all
methods; AUROC and AUPRC do not depend on it.

Groups:
  natural_all, natural_nvalves=1..4   real missingness pattern (patients grouped by valves recorded)
  remove1, remove2, remove3           simulated removal; metric averaged over the random draws
Targets:
  main                  Present vs Absent (Unknown excluded)
  unknown_as_present    sensitivity analysis, Unknown counted as Present

Paired differences against gbt_mean use the same bootstrap resamples.
Output: outputs/results_robustness.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_curve

from common import N_REMOVE, N_DRAWS, OUT, SEED, cluster_resamples, load_patients

BASELINE = "gbt_mean"


def auroc(y, p, t=None):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, p, t=None):
    return average_precision_score(y, p)


def ums(y, p, t):
    pred = p >= t
    return 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())


METRICS = {"auroc": auroc, "auprc": auprc, "ums": ums}


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def eval_group(y, plists, thrs, B, rng, groups):
    """plists: method -> list of probability vectors (one per random draw). Returns result rows.

    groups: child id of every row; the bootstrap resamples children, so both encounters of a child stay together."""
    n = len(y)
    idx = cluster_resamples(groups, B, rng)
    est, boot = {}, {}
    for m, pl in plists.items():
        for met, f in METRICS.items():
            est[(m, met)] = np.mean([f(y, p, thrs[m]) for p in pl])
            bs = np.full(B, np.nan)
            for b in range(B):
                yb = y[idx[b]]
                if yb.min() != yb.max():
                    bs[b] = np.mean([f(yb, p[idx[b]], thrs[m]) for p in pl])
            boot[(m, met)] = bs
    rows = []
    for (m, met), bs in boot.items():
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        row = dict(method=m, metric=met, est=est[(m, met)], lo=lo, hi=hi, n=n, n_pos=int(y.sum()))
        if m != BASELINE and (BASELINE, met) in boot:
            d = bs - boot[(BASELINE, met)]
            row.update(diff_vs_baseline=est[(m, met)] - est[(BASELINE, met)],
                       diff_lo=np.nanpercentile(d, 2.5), diff_hi=np.nanpercentile(d, 97.5))
        rows.append(row)
    return rows


def run(boot, seed, pred_path, out_path):
    rng = np.random.default_rng(seed)
    pat = load_patients()
    pred = pd.read_csv(pred_path, dtype={"id": str})
    avg = pred.groupby(["id", "method", "condition"], as_index=False).p.mean()  # mean over repeats
    P = avg.pivot_table(index="id", columns=["method", "condition"], values="p")
    methods = sorted(pred.method.unique())
    pat = pat.set_index("id")
    pat["unknown_as_present"] = pat.Murmur.map({"Absent": 0, "Present": 1, "Unknown": 1})
    targets = {"main": "murmur_bin", "unknown_as_present": "unknown_as_present"}
    all_rows = []
    for tname, col in targets.items():
        lab = pat[col].dropna()
        ids = lab.index
        y_all = lab.values.astype(int)
        thr = {m: youden(y_all, P.loc[ids, (m, "natural")].values) for m in methods}
        groups = [("natural_all", ids)]
        for nv in (1, 2, 3, 4):
            groups.append((f"natural_nvalves={nv}", ids[pat.loc[ids, "n_valves"].values == nv]))
        for gname, gids in groups:
            yg = lab.loc[gids].values.astype(int)
            if len(np.unique(yg)) < 2:
                continue
            plists = {m: [P.loc[gids, (m, "natural")].values] for m in methods}
            for r in eval_group(yg, plists, thr, boot, rng, pat.loc[gids, "person"].values):
                all_rows.append(dict(target=tname, group=gname, **r))
        for n in N_REMOVE:
            plists = {m: [P.loc[ids, (m, f"remove{n}_draw{d}")].values for d in range(N_DRAWS)] for m in methods}
            for r in eval_group(y_all, plists, thr, boot, rng, pat.loc[ids, "person"].values):
                all_rows.append(dict(target=tname, group=f"remove{n}", **r))
        print("target", tname, "done", flush=True)
    res = pd.DataFrame(all_rows)
    res.to_csv(out_path, index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500, help="bootstrap resamples (use 1000 for the paper)")
    a = ap.parse_args()
    res = run(a.boot, 12345 + SEED, OUT / "pred_patient_cv.csv", OUT / "results_robustness.csv")
    show = res[(res.target == "main") & (res.metric == "auroc")]
    print(show[["group", "method", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
