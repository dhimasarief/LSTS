"""HTER / AUC as in SSDG-style FAS DG evaluation (frame level).

HTER is computed at the threshold where FAR == FRR on the target test set (EER threshold), the
convention of SSDG and the methods MMDG++ compares against.  `threshold` can be given instead,
e.g. a threshold chosen on source validation data.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def evaluate(scores, labels, threshold=None):
    """scores: P(real); labels: 1 real / 0 spoof."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[i] + fnr[i]) / 2
    if threshold is None:
        threshold = thr[i]
    pred = scores >= threshold
    far = np.mean(pred[labels == 0]) if np.any(labels == 0) else 0.0      # spoof accepted as real (APCER)
    frr = np.mean(~pred[labels == 1]) if np.any(labels == 1) else 0.0     # real rejected (BPCER)
    hter = (far + frr) / 2
    tpr_at = {f: float(np.interp(f, fpr, tpr)) for f in (0.01, 0.001)}
    return {"HTER": 100 * hter, "AUC": 100 * auc, "EER": 100 * eer, "thr": float(threshold),
            "TPR@FPR=1%": 100 * tpr_at[0.01], "TPR@FPR=0.1%": 100 * tpr_at[0.001]}
