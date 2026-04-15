#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 19:19:07 2025

@author: hrashi4
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

# -------------------------------
# Per-class accuracy via confusion matrix
# (accuracy for class i is (TP + TN) / total, i.e., one-vs-rest accuracy)
# -------------------------------
def calc_acc_per_class(ytrue, ypred, class_names):
    # Ensure full CxC matrix even if some classes are absent in a resample
    cm = confusion_matrix(ytrue, ypred, labels=np.arange(len(class_names)))
    total = cm.sum()
    if total == 0:
        # Degenerate case safeguard
        return {i: [] for i in range(len(class_names))}

    acc_c = {c: [] for c in range(len(class_names))}
    for i, _ in enumerate(class_names):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = total - TP - FN - FP
        acc_c[i].append((TP + TN) / total)
    return acc_c


# -------------------------------
# Bootstrap 95% CI for overall accuracy and per-class accuracy
# Uses calc_acc_per_class for per-class estimates
# -------------------------------
def ci_of_multiclass_ACC(df, exp, n_classes, cnames):
    n_bootstraps=100; alpha=0.95
    
    """
    df must contain columns:
      - 'label' : int class labels in [0, n_classes-1]
      - 'pred'  : hard predictions (argmax) in the same space
    """
    labels = df['label'].to_numpy()
    y_pred = df['pred'].to_numpy()
    N = len(labels)

    # bootstrap containers
    rng = np.random.RandomState(42)
    sample_size = max(1, N - 10)  # keep your previous "N-10" style default
    acc_boot = []                                  # overall accuracy per resample
    per_class_boot = {c: [] for c in range(n_classes)}  # per-class accuracy traces

    for _ in range(n_bootstraps):
        # indices: by default, keep your prior behavior (without replacement, N-10)
        idx = rng.choice(N, size=sample_size, replace=False)

        # overall accuracy for this resample
        acc_bs = (y_pred[idx] == labels[idx]).mean()
        acc_boot.append(acc_bs)

        # per-class accuracy via your function
        per_classACC = calc_acc_per_class(labels[idx], y_pred[idx], cnames)  # dict: c -> [acc]
        for c in range(n_classes):
            vals = per_classACC.get(c, [])
            if len(vals) > 0:
                per_class_boot[c].append(vals[0])  # append the float value from your function

    # helper to compute mean and (1-alpha) percentile CI
    def summarize(bs_list):
        arr = np.asarray(bs_list, dtype=float)
        mean = arr.mean()
        lower = np.percentile(arr, (1 - alpha) / 2 * 100)
        upper = np.percentile(arr, (alpha + (1 - alpha) / 2) * 100)
        return mean, lower, upper

    # final (non-bootstrapped) accuracies
    overall_acc_final = (y_pred == labels).mean()

    full_per_class = calc_acc_per_class(labels, y_pred, cnames)  # dict: c -> [acc]
    per_class_final = {c: (full_per_class[c][0] if len(full_per_class[c]) > 0 else np.nan)
                       for c in range(n_classes)}

    # summarize CIs
    acc_CI = summarize(acc_boot) if len(acc_boot) > 0 else (np.nan, np.nan, np.nan)
    per_class_CI = {}
    for c in range(n_classes):
        if len(per_class_boot[c]) == 0:
            per_class_CI[c] = (np.nan, np.nan, np.nan)
        else:
            per_class_CI[c] = summarize(per_class_boot[c])

    # pretty print
    print(f"{exp} per-class ACC% (mean [95% CI]):")
    for c in range(n_classes):
        m, lo, hi = per_class_CI[c]
        if np.isnan(m):
            print(f"  Class {c}: NA (no samples)")
        else:
            print(f"  Class {c}: {m*100:.1f} [{lo*100:.1f}, {hi*100:.1f}]")
    m, lo, hi = acc_CI
    print(f"{exp} overall ACC%: {overall_acc_final*100:.1f} "
          f"(boot mean {m*100:.1f} [{lo*100:.1f}, {hi*100:.1f}])")

    # keep your old unpack shape for downstream code
    lowers = [per_class_CI[c][1] if not np.isnan(per_class_CI[c][0]) else np.nan
              for c in range(n_classes)]
    uppers = [per_class_CI[c][2] if not np.isnan(per_class_CI[c][0]) else np.nan
              for c in range(n_classes)]
    return per_class_final, per_class_CI, overall_acc_final, acc_CI, lowers, uppers


# -------------------------------
# CLI / Script entry
# -------------------------------
if __name__ == "__main__":
    folder    = input('Insert folder name: ')
    exp       = input('Insert experiment name: ')
    instance  = input('Insert the instance name: ')
    
    reading_path = f'../prediction/results/{folder}'
    save_path    = reading_path  # not used here, but kept for consistency
    
    if instance == 'GLS_DM_mildDR':
        class_names = ['No DM', 'DM without DR', 'Mild DR']
        n_class     = 3
    elif instance == 'GLS_DM_mildDR_RDR':
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'RDR']
        n_class     = 4
    elif instance == 'GLS_DM_DR4':
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        n_class     = 6
    else:
        raise ValueError("Unknown instance name")

    # Expect df to have columns: 'label' (int), 'pred' (int)
    df = pd.read_csv(os.path.join(reading_path, f'{exp}_test_perimg.csv'))

    per_cls, per_cls_ci, overall_acc, overall_acc_ci, ci_lb, ci_ub = ci_of_multiclass_ACC(df, exp, n_class, class_names)
    
    
    
    
    
    
    