"""Step 1. Parse labels, list valves present, and make patient-level splits.

Output: outputs/patients_splits.csv
  - one row per patient (no patient appears in more than one fold per repeat)
  - fold_r0..fold_r2: 5-fold ids, stratified by murmur label x campaign x complete-valves
  - holdout_2014to2015 / holdout_2015to2014: 'train' or 'test' for the campaign shift test
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import DATA, OUT, SEED, N_REPEATS, N_FOLDS, VALVES


def parse_txt(path):
    rec = {"id": path.stem}
    for line in path.read_text().splitlines()[1:]:
        if line.startswith("#") and ": " in line:
            k, v = line[1:].split(": ", 1)
            rec[k.strip()] = np.nan if v.strip() == "nan" else v.strip()
    return rec


def main():
    meta = pd.DataFrame([parse_txt(p) for p in sorted(DATA.glob("*.txt"))])
    sites = {}
    for w in DATA.glob("*.wav"):
        pid, site = w.stem.split("_", 1)
        sites.setdefault(pid, []).append(site.split("_")[0])
    for v in VALVES:
        meta[f"has_{v}"] = meta.id.map(lambda i: int(v in sites.get(i, [])))
    meta["n_valves"] = meta[[f"has_{v}" for v in VALVES]].sum(axis=1)
    meta["n_rec"] = meta.id.map(lambda i: len(sites.get(i, [])))
    meta["murmur_bin"] = meta.Murmur.map({"Absent": 0, "Present": 1})
    meta["outcome_bin"] = meta.Outcome.map({"Normal": 0, "Abnormal": 1})
    meta["campaign"] = meta.Campaign
    for c in ("Height", "Weight"):
        meta[c] = pd.to_numeric(meta[c], errors="coerce")

    # 'Unknown' murmur label is its own stratum (few patients), others also split by campaign and completeness
    complete = np.where(meta.n_valves == 4, "c4", "inc")
    meta["stratum"] = np.where(meta.Murmur == "Unknown", "Unknown_" + meta.campaign,
                               meta.Murmur + "_" + meta.campaign + "_" + complete)
    for r in range(N_REPEATS):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=100 + r + SEED)
        meta[f"fold_r{r}"] = -1
        for k, (_, te) in enumerate(skf.split(meta, meta.stratum)):
            meta.loc[te, f"fold_r{r}"] = k
    meta["holdout_2014to2015"] = meta.campaign.map({"CC2014": "train", "CC2015": "test"})
    meta["holdout_2015to2014"] = meta.campaign.map({"CC2015": "train", "CC2014": "test"})

    assert meta.id.is_unique
    meta.to_csv(OUT / "patients_splits.csv", index=False)
    print("patients:", len(meta), "| labelled Present/Absent:", int(meta.murmur_bin.notna().sum()))
    print(pd.crosstab(meta.campaign, meta.Murmur))
    print("valves present:", meta.n_valves.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
