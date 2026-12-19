"""Step 4. Per-valve gradient-boosted baselines (patient murmur label predicted from one valve).

Out-of-fold predictions for every patient (including 'Unknown'-label patients, for the sensitivity
analysis); training uses labelled Present/Absent patients from the other folds only.

Outputs: outputs/valve_preds_cv.csv (id, repeat, valve, p)  and  outputs/per_valve_auroc.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import OUT, SEED, N_REPEATS, N_FOLDS, VALVES, load_features, load_patients, valve_tensor
from models import gbt_valve_predict


def main():
    pat = load_patients()
    X, M, _ = valve_tensor(pat, load_features())
    y = pat.murmur_bin.values
    rows = []
    for r in range(N_REPEATS):
        fold = pat[f"fold_r{r}"].values
        for k in range(N_FOLDS):
            tr = np.where((fold != k) & ~np.isnan(y))[0]
            te = np.where(fold == k)[0]
            P = gbt_valve_predict(X, M, y, tr, te, seed=SEED + 10 * r + k)
            for j, i in enumerate(te):
                for v in range(4):
                    if not np.isnan(P[j, v]):
                        rows.append((pat.id[i], r, VALVES[v], P[j, v]))
        print("repeat", r, "done")
    vp = pd.DataFrame(rows, columns=["id", "repeat", "valve", "p"])
    vp.to_csv(OUT / "valve_preds_cv.csv", index=False)

    lab = pat.set_index("id").murmur_bin
    out = []
    for v in VALVES:
        a = vp[vp.valve == v].groupby("id").p.mean()          # average over repeats
        a = a[a.index.map(lab).notna()]
        yy = a.index.map(lab).values.astype(int)
        out.append((v, len(a), int(yy.sum()), round(roc_auc_score(yy, a.values), 3)))
    res = pd.DataFrame(out, columns=["valve", "n_patients", "n_murmur", "auroc"])
    res.to_csv(OUT / "per_valve_auroc.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
