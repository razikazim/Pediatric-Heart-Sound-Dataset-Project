"""Step 1. Parse labels, list valves present, and make patient-level splits.

Output: outputs/patients_splits.csv
  - one row per ENCOUNTER (label file). 942 encounters belong to 872 children: 70 children attended both
    campaigns and have two encounters, linked by the "Additional ID" field. Columns person / repeat_child hold the link.
  - fold_r*: folds are grouped by child, so both encounters of a child are always in the same fold
  - fold_r0..fold_r2: 5-fold ids, stratified by murmur label x campaign x complete-valves
  - holdout_2014to2015 / holdout_2015to2014: 'train', 'test' or 'excluded' for the campaign shift test.
    Children who attended both campaigns are 'excluded' from the TEST campaign (their other-campaign encounter stays in
    training), so no test child was seen in training.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA, OUT, SEED, N_REPEATS, N_FOLDS, VALVES


def parse_txt(path):
    rec = {"id": path.stem}
    for line in path.read_text().splitlines()[1:]:
        if line.startswith("#") and ": " in line:
            k, v = line[1:].split(": ", 1)
            rec[k.strip()] = np.nan if v.strip() == "nan" else v.strip()
    return rec


def main():
    txts = sorted(DATA.glob("*.txt"))
    if not txts:
        raise SystemExit(f"No .txt label files found in '{DATA.resolve()}'. Set CIRCOR_DIR to the folder that "
                         "holds the unpacked .wav/.tsv/.txt files, e.g. $env:CIRCOR_DIR = 'D:\\Datasets\\ECG\\training_data'")
    meta = pd.DataFrame([parse_txt(p) for p in txts])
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

    # Link encounters of the same child through "Additional ID" (union-find, both directions)
    parent = {i: i for i in meta.id}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in zip(meta.id, meta["Additional ID"] if "Additional ID" in meta.columns else [np.nan] * len(meta)):
        if isinstance(b, str) and b in parent:
            parent[find(a)] = find(b)
    meta["person"] = meta.id.map(find)
    meta["n_enc_person"] = meta.groupby("person").id.transform("size")
    meta["repeat_child"] = (meta.n_enc_person > 1).astype(int)

    # 'Unknown' murmur label is its own stratum (few patients), others also split by campaign and completeness
    complete = np.where(meta.n_valves == 4, "c4", "inc")
    meta["stratum"] = np.where(meta.Murmur == "Unknown", "Unknown_" + meta.campaign,
                               meta.Murmur + "_" + meta.campaign + "_" + complete)
    for r in range(N_REPEATS):
        skf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=100 + r + SEED)
        meta[f"fold_r{r}"] = -1
        for k, (_, te) in enumerate(skf.split(meta, meta.stratum, groups=meta.person)):
            meta.loc[te, f"fold_r{r}"] = k
    meta["holdout_2014to2015"] = meta.campaign.map({"CC2014": "train", "CC2015": "test"})
    meta["holdout_2015to2014"] = meta.campaign.map({"CC2015": "train", "CC2014": "test"})
    for col in ("holdout_2014to2015", "holdout_2015to2014"):
        meta.loc[(meta[col] == "test") & (meta.repeat_child == 1), col] = "excluded"

    assert meta.id.is_unique
    for r in range(N_REPEATS):   # every child lies in exactly one fold
        assert (meta.groupby("person")[f"fold_r{r}"].nunique() == 1).all(), f"child split across folds (repeat {r})"
    for col in ("holdout_2014to2015", "holdout_2015to2014"):   # no child on both sides of a campaign test
        side = meta[meta[col].isin(["train", "test"])].groupby("person")[col].nunique()
        assert (side == 1).all(), f"child on both sides of {col}"
    meta.to_csv(OUT / "patients_splits.csv", index=False)
    print("encounters:", len(meta), "| distinct children:", meta.person.nunique(),
          "| children with 2 encounters:", int(meta[meta.repeat_child == 1].person.nunique()),
          "| labelled Present/Absent encounters:", int(meta.murmur_bin.notna().sum()))
    for col in ("holdout_2014to2015", "holdout_2015to2014"):
        print(col, meta[col].value_counts().to_dict())
    print(pd.crosstab(meta.campaign, meta.Murmur))
    print("valves present:", meta.n_valves.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
