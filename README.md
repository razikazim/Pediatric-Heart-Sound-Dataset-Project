# CirCor missing-valve murmur detection: scripts

Implements the approved plan: patient-level splits, no-audio shortcut audit, per-valve baselines,
mask-aware attention fusion with valve dropout, robustness evaluation, campaign hold-out, checks.

## Setup
    pip install -r requirements.txt
    # unpack training.rar so that training_data/ holds the .wav .hea .tsv .txt files
    export CIRCOR_DIR=/path/to/training_data
    export OUT_DIR=outputs
    bash run_all.sh

Run the numbered scripts in order if you prefer. Every script reads the outputs of the earlier ones.
Expected time on a laptop CPU: features about 1 minute, step 5 a few minutes, step 6 about 10 minutes at --boot 1000.

## What each script writes (in OUT_DIR)
| Script | Output |
|---|---|
| 01 | patients_splits.csv (labels, valves present, folds, campaign hold-out flags) |
| 02 | shortcut_audit.csv |
| 03 | features_recording.csv |
| 04 | valve_preds_cv.csv, per_valve_auroc.csv |
| 05 | pred_patient_cv.csv |
| 06 | results_robustness.csv |
| 07 | results_campaign_shift.csv |
| 08 | prints check results |

## Things to know
- Target: murmur Present vs Absent; patients labelled Unknown are never used for training or for the main
  evaluation. results_robustness.csv also has a target `unknown_as_present` for the sensitivity analysis.
- Features are recording-level summaries (log-energy in 16 bands over 25-400 Hz, plus systole/diastole
  summaries from the supplied segmentation), not 3-second windows. The plan's small CNN on log-mel windows
  is NOT implemented; the neural model here is the attention fusion network on these features.
- UMS uses a Youden threshold chosen on the same out-of-fold predictions, so it is slightly optimistic
  (the same for every method). AUROC and AUPRC are unaffected.
- Valve-level models are trained to predict the patient murmur label, so a valve far from the murmur gets a
  noisy label. Training on the per-valve "Murmur locations" field is a possible improvement.
- Re-run check: run everything again with `SEED=1 OUT_DIR=outputs_seed1`, then
  `python 08_sanity_checks.py --other outputs_seed1`.
- Scripts were syntax-checked, and the model and evaluation functions were tested on random synthetic arrays.
  The full pipeline has not been run on the CirCor data by me.
