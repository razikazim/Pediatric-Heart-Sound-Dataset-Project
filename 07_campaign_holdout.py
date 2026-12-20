"""Step 7. Campaign shift: train on one campaign, test on the other.

Methods: gbt_mean, gbt_max, attn_dropout, attn_nodrop (as in step 5, natural missingness), plus
  pooled_audio            one GBT on the mean of the observed valves' features
  pooled_audio+shortcuts  same plus the valves-present flags and the number of valves
Comparing the last two shows how much of cross-campaign performance leans on missingness patterns.
Campaign id itself cannot be a feature here (it is constant in the training campaign).

Reference columns: within-campaign AUROC from the step-5 cross-validation, restricted to the test campaign.
Attention models are trained ATTN_SEEDS times (default 5); auroc is for the seed-averaged prediction,
auroc_seed_mean / auroc_seed_sd describe the individual models.
Output: outputs/results_campaign_shift.csv
"""
import os

import numpy as np
import pandas as pd

from common import OUT, SEED, VALVES, cluster_resamples, load_features, load_patients, valve_tensor
from models import attn_fit_predict, gbt_valve_predict, late_fusion, pooled_gbt_predict

import importlib.util
import sys

spec = importlib.util.spec_from_file_location("evalmod", str(__import__("pathlib").Path(__file__).with_name("06_evaluate_robustness.py")))
ev = importlib.util.module_from_spec(spec)
sys.modules["evalmod"] = ev
spec.loader.exec_module(ev)


def bootstrap(y, p, B, rng, groups):
    idx = cluster_resamples(groups, B, rng)
    out = {}
    for name, f in (("auroc", ev.auroc), ("auprc", ev.auprc)):
        est = f(y, p)
        bs = np.array([f(y[i], p[i]) if y[i].min() != y[i].max() else np.nan for i in idx])
        out[name] = (est, *np.nanpercentile(bs, [2.5, 97.5]))
    return out


def paired_diff(y, p, q, B, rng, groups):
    """AUROC(p) - AUROC(q) on the same bootstrap resamples of the test children."""
    idx = cluster_resamples(groups, B, rng)
    d = np.array([ev.auroc(y[i], p[i]) - ev.auroc(y[i], q[i]) if y[i].min() != y[i].max() else np.nan for i in idx])
    return ev.auroc(y, p) - ev.auroc(y, q), *np.nanpercentile(d, [2.5, 97.5])


def main():
    B = 1000
    N_SEEDS = int(os.environ.get("ATTN_SEEDS", "5"))      # attention models trained per direction
    rng = np.random.default_rng(777 + SEED)
    pat = load_patients()
    X, M, _ = valve_tensor(pat, load_features())
    y = pat.murmur_bin.values
    n_valves = pat[["has_AV", "has_PV", "has_TV", "has_MV"]].values.astype(float)
    with np.errstate(all="ignore"):
        Xmean = np.nanmean(X, axis=1)                       # (n_patients, D)
    Xmean = np.where(np.isnan(Xmean), np.nanmedian(Xmean, 0), Xmean)
    Xshort = np.hstack([Xmean, n_valves, n_valves.sum(1, keepdims=True)])

    cv = pd.read_csv(OUT / "pred_patient_cv.csv", dtype={"id": str})
    cv = cv[cv.condition == "natural"].groupby(["id", "method"]).p.mean().unstack()

    rows = []
    for direction, col, test_campaign in (("CC2014->CC2015", "holdout_2014to2015", "CC2015"),
                                          ("CC2015->CC2014", "holdout_2015to2014", "CC2014")):
        tr = np.where((pat[col] == "train") & ~np.isnan(y))[0]
        te = np.where((pat[col] == "test") & ~np.isnan(y))[0]
        P = gbt_valve_predict(X, M, y, tr, te, seed=SEED)
        preds = {"gbt_mean": late_fusion(P, M[te], "mean"), "gbt_max": late_fusion(P, M[te], "max")}
        yt = y[te].astype(int)
        seed_auc = {}
        for method, dp in (("attn_dropout", 0.3), ("attn_nodrop", 0.0)):
            # a neural net trained once is one draw from a seed-dependent distribution: train several
            # and report the seed-averaged prediction plus the spread of the individual models
            per_seed = [attn_fit_predict(X, M, y, tr, te, {"natural": M[te]}, drop_p=dp, seed=SEED + 1000 * k)["natural"]
                        for k in range(N_SEEDS)]
            seed_auc[method] = [ev.auroc(yt, q) for q in per_seed]
            preds[method] = np.mean(per_seed, axis=0)
            print(f"  {direction} {method}: per-seed AUROC", np.round(seed_auc[method], 3), flush=True)
        preds["pooled_audio"] = pooled_gbt_predict(Xmean, y, tr, te, SEED)
        preds["pooled_audio+shortcuts"] = pooled_gbt_predict(Xshort, y, tr, te, SEED)
        ids = pat.id.values[te]
        for method, p in preds.items():
            res = bootstrap(yt, p, B, rng, pat.person.values[te])
            within = np.nan
            if method in cv.columns:
                w = cv.loc[ids, method].values
                within = ev.auroc(yt, w)
            if method == "gbt_mean":
                dd = (0.0, 0.0, 0.0)
            else:
                dd = paired_diff(yt, p, preds["gbt_mean"], B, rng, pat.person.values[te])
            rows.append(dict(direction=direction, method=method, n_test=len(te), n_pos=int(yt.sum()),
                             auroc=res["auroc"][0], auroc_lo=res["auroc"][1], auroc_hi=res["auroc"][2],
                             auprc=res["auprc"][0], auprc_lo=res["auprc"][1], auprc_hi=res["auprc"][2],
                             within_campaign_cv_auroc=within,
                             diff_vs_gbt_mean=dd[0], diff_lo=dd[1], diff_hi=dd[2],
                             auroc_seed_mean=np.mean(seed_auc[method]) if method in seed_auc else np.nan,
                             auroc_seed_sd=np.std(seed_auc[method], ddof=1) if method in seed_auc else np.nan))
        print(direction, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "results_campaign_shift.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
