"""Step 5. Fusion across valves under natural missingness and simulated valve removal.

Methods written to outputs/pred_patient_cv.csv (out-of-fold, patient level):
  gbt_mean        mean of per-valve GBT probabilities over the kept valves (from step 4)
  gbt_max         max of the same
  attn_dropout    mask-aware attention fusion trained with random valve dropout (p = 0.3)
  attn_nodrop     same network trained without valve dropout (ablation)
Conditions: 'natural' plus, for each of 1, 2, 3 valves removed, 5 random draws (identical across methods).

Run time is a few minutes on CPU.
"""
import numpy as np
import pandas as pd

from common import (OUT, SEED, N_REPEATS, N_FOLDS, VALVES, conditions, load_features, load_patients,
                    removal_keep, valve_tensor)
from models import attn_fit_predict, late_fusion


def main():
    pat = load_patients()
    X, M, _ = valve_tensor(pat, load_features())
    y = pat.murmur_bin.values
    vp = pd.read_csv(OUT / "valve_preds_cv.csv", dtype={"id": str})
    pos = {pid: i for i, pid in enumerate(pat.id)}
    conds = conditions()
    chunks = []
    for r in range(N_REPEATS):
        # valve-level out-of-fold probabilities as an (n_patients, 4) matrix for this repeat
        Pm = np.full((len(pat), 4), np.nan)
        sub = vp[vp["repeat"] == r]
        Pm[sub.id.map(pos).values, sub.valve.map(VALVES.index).values] = sub.p.values
        fold = pat[f"fold_r{r}"].values
        for k in range(N_FOLDS):
            tr = np.where((fold != k) & ~np.isnan(y))[0]
            te = np.where(fold == k)[0]
            keeps = {name: (M[te] if n == 0 else removal_keep(M[te], te, n, d)) for name, n, d in conds}
            res = {}
            for name in keeps:
                res[("gbt_mean", name)] = late_fusion(Pm[te], keeps[name], "mean")
                res[("gbt_max", name)] = late_fusion(Pm[te], keeps[name], "max")
            for method, dp in (("attn_dropout", 0.3), ("attn_nodrop", 0.0)):
                out = attn_fit_predict(X, M, y, tr, te, keeps, drop_p=dp, seed=SEED + 100 * r + k)
                for name, p in out.items():
                    res[(method, name)] = p
            meta = {name: (n, d) for name, n, d in conds}
            for (method, name), p in res.items():
                chunks.append(pd.DataFrame({"id": pat.id.values[te], "repeat": r, "method": method,
                                            "condition": name, "n_remove": meta[name][0],
                                            "draw": meta[name][1], "p": p}))
            print(f"repeat {r} fold {k} done", flush=True)
    pd.concat(chunks).to_csv(OUT / "pred_patient_cv.csv", index=False)
    print("saved", OUT / "pred_patient_cv.csv")


if __name__ == "__main__":
    main()
