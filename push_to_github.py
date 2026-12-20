"""Copy the project's code and small result files into a clean clone of your GitHub repository and push.

Run from the folder that holds the scripts (the one with common.py):
    python push_to_github.py --dry-run     # shows what would be uploaded, changes nothing
    python push_to_github.py               # clones, copies, commits and pushes

Requirements: git installed (https://git-scm.com). The first push opens a browser window or asks you to sign in
to GitHub through Git Credential Manager. This script never sees or stores your password or token.

It uploads only an allow-list (code, README, requirements, small result CSVs, figures). It never uploads audio,
the per-recording feature table, the patient-level predictions, caches or the manuscript.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "https://github.com/razikazim/Pediatric-Heart-Sound-Dataset-Project.git"
BRANCH = "main"
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

CODE = ["common.py", "models.py", "README.md", "requirements.txt", "run_all.sh", "push_to_github.py"]
CODE_GLOB = ["[0-9][0-9]_*.py"]
EXCLUDE = {"09_make_figures.py", "10_build_manuscript.py",              # kept local on purpose
           "11_equivalence_tests.py", "12_cnn_baseline.py", "13_bmd_transfer.py"}   # Q1 work, not published yet
RESULTS = ["shortcut_audit.csv", "per_valve_auroc.csv", "results_robustness.csv", "results_campaign_shift.csv"]   # aggregate tables only; no BMD-HS audio or features
FIGURE_SUFFIXES = {".png", ".csv"}

GITIGNORE = """__pycache__/
*.pyc
*.wav
*.zip
*.rar
training_data/
outputs/features_recording.csv
outputs/pred_patient_cv.csv
outputs/*.pkl
outputs/manuscript/
outputs_seed1/
"""


def files_to_upload():
    items = []
    for name in CODE:
        if (HERE / name).exists():
            items.append((HERE / name, Path(name)))
    for pat in CODE_GLOB:
        for f in sorted(HERE.glob(pat)):
            if f.name in EXCLUDE:
                continue
            items.append((f, Path(f.name)))
    for name in RESULTS:
        f = OUT / name
        if f.exists():
            items.append((f, Path("outputs") / name))
    fig = OUT / "figures"
    if fig.exists():
        for f in sorted(fig.iterdir()):
            if f.suffix.lower() in FIGURE_SUFFIXES:
                items.append((f, Path("outputs/figures") / f.name))
    return items


def run(cmd, cwd=None):
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"Command failed with exit code {r.returncode}: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="list the files and stop")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--message", default="Add analysis code and result files")
    a = ap.parse_args()

    items = files_to_upload()
    if not items:
        sys.exit("No files found. Run this script from the folder that contains common.py.")
    print(f"{len(items)} files will be uploaded:")
    for src, dst in items:
        print("  ", dst.as_posix())
    missing = [r for r in RESULTS if not (OUT / r).exists()]
    if missing:
        print("Not found in outputs (skipped):", ", ".join(missing))
    if a.dry_run:
        print("Dry run: nothing was changed.")
        return
    if shutil.which("git") is None:
        sys.exit("git is not installed. Install it from https://git-scm.com and run this again.")

    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "repo"
        run(["git", "clone", a.repo, str(clone)])
        for src, dst in items:
            target = clone / dst
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        (clone / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
        run(["git", "add", "-A"], cwd=clone)
        st = subprocess.run(["git", "status", "--porcelain"], cwd=clone, capture_output=True, text=True).stdout
        if not st.strip():
            print("Nothing new to upload: the repository already has these files.")
            return
        run(["git", "commit", "-m", a.message], cwd=clone)
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=clone, capture_output=True,
                                text=True).stdout.strip() or BRANCH
        run(["git", "push", "origin", branch], cwd=clone)
    print("Done. Open the repository page and check the files.")
    print("Still to do on GitHub: add a LICENSE file (Add file > Create new file > LICENSE > choose a template).")


if __name__ == "__main__":
    main()