"""Step 3. Per-recording features.

For each wav: standardise, band-pass 25-400 Hz, STFT (64 ms window, 16 ms hop), 16 linear-spaced
log-energy bands over 25-400 Hz, then summarise (a) the whole recording and (b) only the frames
that the supplied segmentation labels as systole or diastole. Also S1/S2 energy, systole-minus-S1,
diastole-minus-S2, heart rate, cycles and the labelled fraction.

Output: outputs/features_recording.csv  (one row per recording)

Note: these are recording-level summary features, not 3-second windows.
"""
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, stft

from common import DATA, OUT

FS = 4000
NB = 16
NPER, HOP = 256, 64          # 15.6 Hz bins, so every 23.4 Hz band contains at least one bin
SOS = butter(4, [25, 400], btype="band", fs=FS, output="sos")
FREQS = np.fft.rfftfreq(NPER, 1 / FS)
EDGES = np.linspace(25, 400, NB + 1)
FB = np.zeros((NB, len(FREQS)))
for b in range(NB):
    FB[b] = ((FREQS >= EDGES[b]) & (FREQS < EDGES[b + 1])).astype(float)
assert (FB.sum(1) > 0).all(), "a band has no frequency bins"
FB /= FB.sum(1, keepdims=True)


def features(stem):
    sr, x = wavfile.read(f"{stem}.wav")
    assert sr == FS, f"{stem}: sampling rate {sr}"
    x = x.astype(np.float64)
    x = (x - x.mean()) / (x.std() + 1e-9)
    y = sosfiltfilt(SOS, x)
    _, t, Z = stft(y, fs=FS, nperseg=NPER, noverlap=NPER - HOP, boundary=None, padded=False)
    E = np.log(FB @ (np.abs(Z) ** 2) + 1e-8)                 # (NB, T)
    seg = pd.read_csv(f"{stem}.tsv", sep="\t", header=None).values
    lab = np.zeros(len(t), int)
    for s, e, l in seg:
        lab[(t >= s) & (t < e)] = int(l)
    o = {}
    for b in range(NB):
        o[f"all_m{b}"], o[f"all_s{b}"] = E[b].mean(), E[b].std()
    for name, l in (("sys", 2), ("dia", 4)):
        idx = lab == l
        for b in range(NB):
            o[f"{name}_m{b}"] = E[b, idx].mean() if idx.sum() > 3 else np.nan
    for b in range(NB):
        o[f"sd_diff{b}"] = o[f"sys_m{b}"] - o[f"dia_m{b}"]
    for name, l in (("s1", 1), ("s2", 3)):
        idx = lab == l
        o[f"{name}_bb"] = E[:, idx].mean() if idx.sum() > 1 else np.nan
    sys_vals = [o[f"sys_m{b}"] for b in range(NB)]
    dia_vals = [o[f"dia_m{b}"] for b in range(NB)]
    o["sys_bb"] = np.nan if np.all(np.isnan(sys_vals)) else np.nanmean(sys_vals)
    o["dia_bb"] = np.nan if np.all(np.isnan(dia_vals)) else np.nanmean(dia_vals)
    o["sys_minus_s1"] = o["sys_bb"] - o["s1_bb"]
    o["dia_minus_s2"] = o["dia_bb"] - o["s2_bb"]
    onsets = seg[seg[:, 2] == 1, 0]
    o["frac_labeled"] = (lab > 0).mean()
    o["n_cycles"] = len(onsets)
    o["hr"] = 60 / np.mean(np.diff(onsets)) if len(onsets) > 2 else np.nan
    o["dur"] = len(x) / FS
    return o


def one(path):
    from pathlib import Path
    w = Path(path)
    pid, site = w.stem.split("_", 1)
    r = features(str(w.with_suffix("")))
    r.update(rec=w.stem, id=pid, site=site.split("_")[0])
    return r


def main():
    wavs = sorted(DATA.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"No .wav files found in '{DATA.resolve()}'. Set CIRCOR_DIR to the unpacked training_data folder.")
    import os, time
    from concurrent.futures import ProcessPoolExecutor
    workers = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 1)))
    print(f"{len(wavs)} recordings, {workers} worker(s)", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, [str(w) for w in wavs], chunksize=8), 1):
            rows.append(r)
            if i % 100 == 0 or i == len(wavs):
                el = time.time() - t0
                print(f"  {i}/{len(wavs)}  {el:.0f}s elapsed, ~{el / i * (len(wavs) - i):.0f}s left", flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "features_recording.csv", index=False)
    const = [c for c in F.columns if c not in ("rec", "id", "site") and F[c].nunique() <= 1]
    print("recordings:", len(F), "| sites:", F.site.value_counts().to_dict())
    print("constant feature columns (should be empty):", const)


if __name__ == "__main__":
    main()
