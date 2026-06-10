import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss, log_loss, confusion_matrix


def classification_metrics(y_true, probs, class_count=8):
    y_pred = np.argmax(probs, axis=1)
    metrics = {"balanced_accuracy": balanced_accuracy_score(y_true, y_pred)}
    try:
        metrics["auroc"] = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except ValueError:
        metrics["auroc"] = np.nan
    cm = confusion_matrix(y_true, y_pred, labels=list(range(class_count)))
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - (tp + fn + fp)
    metrics["sensitivity"] = np.nanmean(tp / np.maximum(tp + fn, 1))
    metrics["specificity"] = np.nanmean(tn / np.maximum(tn + fp, 1))
    metrics["nll"] = log_loss(y_true, probs, labels=list(range(class_count)))
    metrics["brier_score"] = np.mean([brier_score_loss((np.array(y_true) == k).astype(int), probs[:, k]) for k in range(class_count)])
    metrics["ece"] = expected_calibration_error(y_true, probs)
    return metrics


def expected_calibration_error(y_true, probs, n_bins=15):
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
