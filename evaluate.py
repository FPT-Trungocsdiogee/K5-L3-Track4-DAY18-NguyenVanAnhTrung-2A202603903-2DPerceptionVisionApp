"""Measure the app's model (squeezenet_numpy.py) on data/test and write logs.

  python evaluate.py

Writes:
  docs/test-metrics-python.txt   accuracy, per-class P/R/F1, confusion matrix,
                                 agreement with MATLAB's saved test scores
  docs/test-errors-python.csv    every misclassified test image
  docs/errors/                   one example image per (true, predicted) pair,
                                 for the most frequent error pairs
"""
from __future__ import annotations

import csv
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io
from PIL import Image

from squeezenet_numpy import DEFAULT_DIR, SqueezeNet

ROOT = Path(__file__).resolve().parent
TEST = ROOT / "data" / "test"
DOCS = ROOT / "docs"
N_ERROR_EXAMPLES = 6


def main():
    model = SqueezeNet()
    names = model.class_names
    # Same order as MATLAB's imageDatastore: class folder, then file name
    files = sorted((p for p in TEST.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
                   key=lambda p: (p.parent.name, p.name))
    y_true = np.array([names.index(p.parent.name) for p in files])

    t0 = time.perf_counter()
    probs = np.stack([model.predict(Image.open(p))[2] for p in files])
    ms = 1000 * (time.perf_counter() - t0) / len(files)
    y_pred = probs.argmax(1)

    k = len(names)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    acc = tp.sum() / cm.sum()

    ml = scipy.io.loadmat(DEFAULT_DIR / "Test_Results.mat", squeeze_me=True,
                          struct_as_record=False)["testResults"]
    same = int((ml.Scores.argmax(1) == y_pred).sum()) if ml.Scores.shape == probs.shape else None

    DOCS.mkdir(exist_ok=True)
    lines = [
        f"Python test run: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "Model: squeezenet_numpy.py, weights matlab_model/SqueezeNet_Results/SqueezeNet_Backup.mat",
        f"Test set: data/test ({len(files)} images), rule: argmax (no threshold)",
        f"Speed: {ms:.1f} ms/image (CPU, NumPy, one image at a time)",
        "",
        f"Accuracy = {acc:.4f}",
        f"Macro precision / recall / F1 = {prec.mean():.4f} / {rec.mean():.4f} / {f1.mean():.4f}",
        f"MATLAB accuracy (Test_Results.mat) = {ml.Accuracy:.4f}",
        f"Same prediction as MATLAB: {same}/{len(files)}" if same is not None else "",
        "",
        "Class  Precision  Recall  F1      Support",
        *(f"{n:<6} {p:.4f}     {r:.4f}  {f:.4f}  {s}"
          for n, p, r, f, s in zip(names, prec, rec, f1, cm.sum(1))),
        "",
        "Confusion matrix (rows = true, columns = predicted)",
        "      " + " ".join(f"{n:>4}" for n in names),
        *(f"{n:>4}  " + " ".join(f"{v:>4}" for v in row) for n, row in zip(names, cm)),
    ]
    (DOCS / "test-metrics-python.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    errors = [(files[i], names[y_true[i]], names[y_pred[i]], probs[i, y_pred[i]])
              for i in np.flatnonzero(y_pred != y_true)]
    with open(DOCS / "test-errors-python.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "prob_pred"])
        w.writerows([p.relative_to(ROOT).as_posix(), t, pr, f"{c:.4f}"] for p, t, pr, c in errors)

    # One confident example for each of the most frequent error pairs
    out = DOCS / "errors"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for (t, pr), n in Counter((t, pr) for _, t, pr, _ in errors).most_common(N_ERROR_EXAMPLES):
        p, _, _, c = max((e for e in errors if e[1] == t and e[2] == pr), key=lambda e: e[3])
        shutil.copy(p, out / f"true{t}_pred{pr}_{c:.2f}_{p.name}")
        print(f"error pair true {t} -> pred {pr}: {n} images, example {p.name} ({c:.2f})")

    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
