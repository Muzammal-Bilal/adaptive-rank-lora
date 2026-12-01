"""Task metrics computed directly so runs do not depend on hub metric downloads."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


def compute_metrics(task: str, preds: np.ndarray, labels: np.ndarray, is_regression: bool) -> dict[str, float]:
    if is_regression:
        preds = preds.reshape(-1)
        # A degenerate constant prediction makes correlation undefined; report 0.
        if np.std(preds) < 1e-8 or np.std(labels) < 1e-8:
            return {"pearson": 0.0, "spearman": 0.0}
        return {
            "pearson": float(pearsonr(preds, labels)[0]),
            "spearman": float(spearmanr(preds, labels)[0]),
        }

    preds = preds.argmax(-1) if preds.ndim > 1 else preds
    out = {"accuracy": float(accuracy_score(labels, preds))}
    if task == "cola":
        out["matthews"] = float(matthews_corrcoef(labels, preds))
    elif task == "mrpc":
        out["f1"] = float(f1_score(labels, preds))
    elif task == "cb":
        out["f1_macro"] = float(f1_score(labels, preds, average="macro"))
    return out
