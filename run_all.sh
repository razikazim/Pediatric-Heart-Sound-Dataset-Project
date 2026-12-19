#!/usr/bin/env bash
# Usage: CIRCOR_DIR=/path/to/training_data OUT_DIR=outputs bash run_all.sh
# Second run for the re-run check: SEED=1 OUT_DIR=outputs_seed1 bash run_all.sh
set -euo pipefail
python 01_build_patient_table_and_splits.py
python 02_shortcut_audit.py
python 03_extract_features.py
python 04_train_per_valve_baselines.py
python 05_train_fusion.py
python 06_evaluate_robustness.py --boot 1000
python 07_campaign_holdout.py
python 08_sanity_checks.py ${OTHER:+--other "$OTHER"}
