#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 18:50:18 2025

@author: homai
"""


import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize


def plot_auroc(df, n_class, true_label_col, pred_score_cols, lb_ci, ub_ci, tit, save_dir, fout, cohorts):
    # Assuming df contains columns for true labels and predicted probabilities for each class
    true_labels = df[true_label_col]
    
    # Convert true labels to one-hot encoding (binarize)
    true_labels_bin = label_binarize(true_labels, classes=list(range(len(pred_score_cols))))

    # Initialize the plot
    plt.figure(figsize=(6, 6))

    # Plot AUROC for each class
    if n_class>2: 
        for i, pred_score_col in enumerate(pred_score_cols):
            pred_scores = df[pred_score_col]
    
            # Compute the ROC curve and AUC
            fpr, tpr, _ = roc_curve(true_labels_bin[:, i], pred_scores)
            roc_auc = auc(fpr, tpr)
    
            # Plot the ROC curve for this class
            plt.plot(fpr, tpr, lw=2, label=f'{cohorts[i]} = {roc_auc:.2f}%')
            ci_width  = ub_ci[i] - lb_ci[i]
            tpr_lower = np.clip(tpr - ci_width / 2, 0, 1)
            tpr_upper = np.clip(tpr + ci_width / 2, 0, 1)
            plt.fill_between(fpr, tpr_lower, tpr_upper, alpha=0.8)
    else:
        true_labels = df[true_label_col]
        pred_scores = df['prob_class_1']
        
        fpr, tpr, _ = roc_curve(true_labels, pred_scores)
        roc_auc = auc(fpr, tpr)        
        plt.plot(fpr, tpr, lw=2, label=f'AUROC = {roc_auc:.2f}')

    # Plot diagonal line (random classifier)
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    
    plt.title(f'ROC for {n_class} class DR classification', fontsize=12)
    plt.legend(loc='lower right', fontsize=13)
    plt.grid(alpha=0.3); plt.show()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir,f'{fout}_AUROC.png'), dpi=350, bbox_inches='tight') # , pad_inches=0.0
    plt.show()


def ci_of_binary_AUC(labels, probs, exp):
    df = pd.DataFrame()
    df['Score']   = probs
    df['target']  = labels
    
    score_temp = df.iloc[:, 0]
    score = score_temp.to_numpy()
    
    y_temp = df.iloc[:, 1]
    y = y_temp.to_numpy()
    
    auroc_list = list()
    #bootstrap resamples for CI calc
    n_bootsraps = 100
    for i in range(n_bootsraps):
        # idx = np.random.choice(np.arange(len(y)), int(len(y)/100), replace=False)
        idx = np.random.choice(np.arange(len(y)), int(len(y) - 10), replace=False)
        score_sample = score[idx]  # prediction
        y_sample = y[idx]          # target
        
        #print('AUPR: ', AUPR)
        fpr, tpr, thresholds = roc_curve(y_sample, score_sample)
        AUROC = auc(fpr, tpr)
        #print('AUROC: ', AUROC)
        auroc_list.append(AUROC)
    
    ##========================= calculate stats
    alpha = 0.95
    p = ((1.0-alpha)/2.0) * 100
    lower = max(0.0, np.percentile(auroc_list, p))
    p = (alpha+((1.0-alpha)/2.0)) * 100
    upper = min(1.0, np.percentile(auroc_list, p))
    ci_ROC = (upper-lower)
    
    fpr, tpr, thresholds = roc_curve(y, score)
    AUPR = auc(fpr, tpr)
    
    ##========================= print stats of interest
    print(f'{exp}: mean AUC [{int(alpha*100)} CI] = {np.round(np.mean(auroc_list)*100,1)} [{np.round(lower*100, 1)}, {np.round(upper*100,1)}]')
    return fpr, tpr, ci_ROC, np.round(np.mean(auroc_list)*100,2)


def ci_of_multiclass_AUC(labels, probs, exp, n_classes, n_bootstraps=100, alpha=0.95):
    # Binarize labels: (N, C)
    y_bin = label_binarize(labels, classes=np.arange(n_classes))
    
    # Containers for bootstrap AUCs
    per_class_boot = {c: [] for c in range(n_classes)}
    macro_boot = []
    rng = np.random.RandomState(42)
    
    N = len(labels)
    sample_size = N - 10  # as before
    
    for _ in range(n_bootstraps):
        idx = rng.choice(N, size=sample_size, replace=False)
        # skip degenerate resamples
        if len(np.unique(labels[idx])) < 2:
            continue
        
        # per-class AUCs
        for c in range(n_classes):
            # if no positives in this resample, skip
            if y_bin[idx, c].sum() < 1:
                continue
            auc_c = roc_auc_score(y_bin[idx, c], probs[idx, c])
            per_class_boot[c].append(auc_c)
        
        # macro AUC
        macro_boot.append(roc_auc_score(y_bin[idx], probs[idx], average="macro", multi_class="ovr"))
    
    # helper to compute stats
    def summarize(bs_list):
        arr = np.array(bs_list)
        mean = arr.mean()
        lower = np.percentile(arr, ((1-alpha)/2)*100)
        upper = np.percentile(arr, (alpha + (1-alpha)/2)*100)
        return mean, lower, upper
    
    # compute final (non-boot) AUCs
    per_class_final = {}
    for c in range(n_classes):
        try:
            per_class_final[c] = roc_auc_score(y_bin[:, c], probs[:, c])
        except ValueError:
            per_class_final[c] = np.nan
    
    try:
        macro_final = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
    except ValueError:
        macro_final = np.nan
    
    # summarize CIs
    per_class_CI = {c: summarize(per_class_boot[c]) for c in range(n_classes)}
    macro_CI = summarize(macro_boot)
    
    lowers =[]; uppers=[]
    # Print
    print(f"{exp} per-class AUC (mean [95% CI]):")
    for c in range(n_classes):
        m, lo, hi = per_class_CI[c]
        print(f"  Class {c}: {m*100:.1f} [{lo*100:.1f}, {hi*100:.1f}]")
        lowers.append(lo); uppers.append(hi)
    m, lo, hi = macro_CI
    print(f"{exp} macro-AUC%: {m*100:.1f} [{lo*100:.1f}, {hi*100:.1f}]")
    
    return per_class_final, per_class_CI, macro_final, macro_CI, lowers, uppers



if __name__ == "__main__":
    instance  = input('Insert the instance (e.g., GLS_DM_mildDR, GLS_DM_mildDR_RDR, or GLS_DM_DR4): ')
    folder    = input('Insert folder name: ')
    exp       = input('Insert experiment name: ')
    
    if instance == 'GLS_DM_mildDR':
        class_names = ['No DM', 'DM without DR', 'Mild DR']
        n_class = 3
    elif instance == 'GLS_DM_mildDR_RDR':
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'RDR']
        n_class = 4        
    elif instance == 'GLS_DM_DR4':
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        n_class = 6

    
    reading_path = f'../prediction/results/{folder}'
    save_path    = reading_path
    
    
    df = pd.read_csv(os.path.join(reading_path,f'{exp}_test_perimg.csv'))
    pred_score_cols = [f'prob_class_{i}' for i in range(n_class)]  
        
    per_cls, per_cls_ci, avg_macro_auc, avg_macro_ci, ci_lb, ci_ub = ci_of_multiclass_AUC(df['label'], df[pred_score_cols].to_numpy(), exp, n_class)
    
    plot_auroc(df, n_class, 'label', pred_score_cols, ci_lb, ci_ub, folder, save_path, exp, class_names)
    
    
