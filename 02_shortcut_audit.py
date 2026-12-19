"""Step 2. Shortcut audit: how well do non-audio variables predict the labels?

Logistic regression on campaign / valves present / demographics only, scored with the same
patient-level folds as the audio models. AUROC near 0.5 means little shortcut signal.
Output: outputs/shortcut_audit.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import OUT, N_REPEATS, N_FOLDS, load_patients

VALVE_COLS = ["has_AV", "has_PV", "has_TV", "has_MV", "n_valves"]
FEATURE_SETS = {
    "campaign": (["campaign"], []),
    "valves_present": ([], VALVE_COLS),
    "campaign+valves": (["campaign"], VALVE_COLS),
    "demographics (age group, sex, height, weight)": (["Age", "Sex"], ["Height", "Weight"]),
}


def cv_auc(df, target, cat, num):
    per_repeat = []
    for r in range(N_REPEATS):
        scores = []
        for k in range(N_FOLDS):
            tr, te = df[df[f"fold_r{r}"] != k], df[df[f"fold_r{r}"] == k]
            if te[target].nunique() < 2:
                continue
            pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                                     ("n", StandardScaler(), num)])
            pipe = make_pipeline(pre, LogisticRegression(max_iter=1000))
            pipe.fit(tr[cat + num], tr[target])
            scores.append(roc_auc_score(te[target], pipe.predict_proba(te[cat + num])[:, 1]))
        per_repeat.append(np.mean(scores))
    return float(np.mean(per_repeat)), float(np.std(per_repeat))


def main():
    warnings.filterwarnings("ignore")
    m = load_patients()
    m["Age"] = m.Age.fillna("missing")
    m[["Height", "Weight"]] = m[["Height", "Weight"]].fillna(m[["Height", "Weight"]].median())
    m["unknown_as_present"] = m.Murmur.map({"Absent": 0, "Present": 1, "Unknown": 1})
    targets = {
        "murmur (Present vs Absent, Unknown excluded)": (m[m.murmur_bin.notna()], "murmur_bin"),
        "murmur (Unknown counted as Present)": (m, "unknown_as_present"),
        "outcome (Abnormal vs Normal)": (m, "outcome_bin"),
    }
    rows = []
    for tname, (df, target) in targets.items():
        for sname, (cat, num) in FEATURE_SETS.items():
            mu, sd = cv_auc(df, target, cat, num)
            rows.append((tname, sname, len(df), round(mu, 3), round(sd, 3)))
    res = pd.DataFrame(rows, columns=["target", "features (no audio)", "n_patients",
                                      "cv_auc_mean", "sd_over_repeats"])
    res.to_csv(OUT / "shortcut_audit.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
