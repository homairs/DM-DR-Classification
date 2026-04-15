#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 25 12:09:27 2026

@author: hrashi4
"""


import os
import sys
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import confusion_matrix, classification_report, cohen_kappa_score



def save_txt_to_csv(read_dir, save_dir):
    df = pd.read_csv(read_dir+'.txt', sep=r"\s+", header=None)
    
    df.columns = ["de_FileName", "expert_label"]
    df.to_csv(save_dir+'.csv', index=False)
    return df


def confusion_mx(df, label_col):
    y_true = df[label_col].values
    y_pred = df['pred']
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print('Confusion Matrix:\n', cm)
    return cm


def plot_confusion_matrix(cm, class_names, save_dir, fout):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, 
                yticklabels=class_names, annot_kws={"size": 14},
                vmin=0, vmax=350)
    # ================== Highlight Off-Diagonal Errors
    # mask = np.eye(len(class_names)) == 1
    # sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', mask=mask, cbar=False)

    # ================== Normalized Confusion Matrix
    # cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)

    plt.xlabel('Predicted', fontsize=13)
    plt.ylabel('True', fontsize=13)
    # plt.title('Confusion Matrix', fontsize=12)
    plt.tight_layout()
    # plt.savefig(os.path.join(save_dir,f'{fout}_CM.png'), dpi=350, bbox_inches='tight') # , pad_inches=0.0
    # plt.show()


def per_class_stat(df, class_names, label_col):  
    y_true = df[label_col].values.astype('float64')
    y_pred = df['pred'].values.astype('float64')

    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


def class_accuracy(cm, class_names):
    # per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    # for i, name in enumerate(class_names):
    #     print(f"{name}: class-wise accuracy = {per_class_accuracy[i]:.4f}")

    total = cm.sum()
    for i, name in enumerate(class_names):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = total - TP - FN - FP
        acc_i = (TP + TN) / total
        
        print(f"{name}: per-class accuracy = {acc_i:.4f}")


def accuracy_across_class(df, label_col):        
    acc = (df[label_col] == df['pred']).mean()
    print(f"Total accuracy of model= {acc:.4%}")
    return acc


def load_df(path):
    return pd.read_csv(path)


def filter_classes(df, instnc, label_col, label):
    if instnc == 'GLS_DM_mildDR':
        class_labels_list = [0, 1, 2]
    elif instnc == 'GLS_DM_DR4' or instnc == 'GLS_DM_mildDR_RDR':
        class_labels_list = [0, 1, 2, 3, 4, 5]   
        
    print(f'=======>>>>> WE ARE RUNNING {len(class_labels_list)} CLASS CLASSIFICATION BETWEEN {instnc} classes! <<<<<========')
    df  = df[df[label_col].isin(class_labels_list)];    
    df = df.reset_index()    
    
    # =====================================
    if instnc == 'GLS_DM_mildDR_RDR':
        df[label_col]  = df[label_col].replace({4: 3, 5: 3})   
    
    # ======================================
    if label == 'expert':
        df.loc[df[label_col] == 1, label_col] = 0
        df.loc[df['pred'] == 1, 'pred'] = 0
    return df
        

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2/n
    center = (p + z**2/(2*n)) / denom
    half = (z * np.sqrt((p*(1-p) + z**2/(4*n))/n)) / denom
    return center - half, center + half


def validate_icd_vs_expert(expert_df, icd_df, save_dir):
    remove_labels = []
    titl = f'Removed {remove_labels}, combined []'
    
    icd_df = icd_df[~icd_df['label'].isin(remove_labels)]
    expert_df = expert_df[~expert_df['expert_label'].isin(remove_labels)]
    
    icd_df = icd_df.rename(columns={'label':'icd_label'})
    df     = expert_df.merge(icd_df[['de_FileName','icd_label']], on='de_FileName', how='inner', validate='1:1').dropna()

    # Collapse: 0=no DM, 1=DM no DR -> 0=no DR
    df['icd_label']    = df['icd_label'].replace({1:0, 2:0, 3:3, 4:3, 5:3})
    df['expert_label'] = df['expert_label'].replace({1:0, 2:0, 3:3, 4:3, 5:3}) 

    class_acc = df.groupby('expert_label').apply(lambda g: (g['expert_label'] == g['icd_label']).mean())
    print(f"\n\n"); print("-"*60)
    print(f"Per class accuracy (match) between expert and ICD codes= {class_acc}")

    y_true = df['expert_label'].astype(int).values  # expert as reference
    y_pred = df['icd_label'].astype(int).values     # ICD as “predicted”

    # Overall agreement
    overall = (y_true == y_pred).mean()

    # Confusion matrix (counts)
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    # label_names = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'PDR']
    label_names = ['No DR', 'RDR']
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                      index=[f"{l}" for l in label_names],
                      columns=[f"{l}" for l in label_names])
                      # index=[f"Class {l}" for l in labels],
                      # columns=[f"Class {l}" for l in labels])

    cm_percent = cm.div(cm.sum(axis=1), axis=0)
    
    annot = np.empty_like(cm.values).astype(str)
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm.iloc[i, j]
            pct   = cm_percent.iloc[i, j] * 100
    
            annot[i, j] = f"{count}\n({pct:.1f}%)"

    # Kappa (use quadratic weights for ordinal severity)
    kappa_q = cohen_kappa_score(y_true, y_pred, weights='quadratic')

    # Precision/recall per class (PPV/recall of ICD vs expert)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    # Add simple Wilson CIs for PPV by ICD stratum (since you sampled by ICD)
    ppv_ci = {}
    for k in labels:
        idx = (y_pred == k)
        n = idx.sum()
        agree = ((y_true == k) & idx).sum()
        lo, hi = wilson_ci(agree, n)
        ppv_ci[k] = {'n_icd': int(n), 'ppv': agree/n if n else np.nan, 'ppv_ci': (lo, hi)}
    
    print(f"Overall agreement= {overall*100:.1f}, kappa= {kappa_q:.1f}\n")
    print(f"Confusion matrix= {cm}\n")
    # for key, value in report.items():
    #     print(key, value)  
    
    plt.figure(figsize=(8, 6))
    # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 14}) #xticklabels=class_names, yticklabels=class_names, 
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=cm.columns, yticklabels=cm.index, cbar=True, annot_kws={"size": 15}) #xticklabels=class_names, yticklabels=class_names, 
    plt.xlabel("ICD codes", fontsize=13); plt.ylabel("Expert gradings", fontsize=13)

    # plt.tight_layout(); plt.title(titl, fontsize=12)
    plt.savefig(os.path.join(save_dir,f'expert_ICD_{titl}_CM.png'), dpi=350, bbox_inches='tight') # , pad_inches=0.0
    return df, overall.item()*100, kappa_q, cm, ppv_ci, class_acc



if __name__ == "__main__":
    
    #%%# ====================================================
    read_path     = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/'
    save_path     = read_path
    fname_grades  = 'Expert_labels'
    fname_imgs    = 'expert_labels_images.csv'

    #%%# ---------------------------------------------------------
    # expert_df = save_txt_to_csv(os.path.join(read_path, fname_grades), os.path.join(read_path, fname_grades))    
    expert_df = pd.read_csv('/Volumes/Rashidisabet/Homa/DR_prediction/dataset/Expert_labels.csv')
    icd_df    = pd.read_csv('/Volumes/Rashidisabet/Homa/DR_prediction/dataset/test_annotations_filtered.csv')

    #%%# ---------------------------------------------------------    
    expert_df, total_aggrement, kappa, cmx, ppvci, cls_acc = validate_icd_vs_expert(expert_df, icd_df, save_path.replace('dataset', 'prediction/results'))

    sys.exit()
    
    #%%# ------------------------------------------------ Initializing
    instance  = input('Insert the instance (e.g., GLS_DM_mildDR, GLS_DM_mildDR_RDR, or GLS_DM_DR4): ')
    reading_path = '/Volumes/Rashidisabet/Homa/DR_prediction/prediction/results'
    save_path    = reading_path   
    
    #%%# ------------------------------------------------ Specify the DL model prediction results
    if instance == 'GLS_DM_mildDR':
        folder = 'M4_filtered_GLS_DM_mildDR_w_weighted_LOSS'; exp = '25-07-14_16-05-06_test_perimg.csv'
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR']
    elif instance == 'GLS_DM_mildDR_RDR':
        folder =  'M6_filtered_GLS_DM_mildDR_RDR_w_weighted_LOSS'; exp = '25-08-07_13-23-38_test_perimg.csv' 
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'RDR']      
    elif instance == 'GLS_DM_DR4':
        folder =  'M5_filtered_GLS_DM_DR4_w_weighted_LOSS'; exp = '25-07-14_15-58-59_test_perimg.csv' 
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        
    res_df = res_df.rename(columns={'label':'icd_label'})
    
    #%%# ------------------------------------------------ Specify the labeling system first
    label = input('Do you want to evaluate the model using ICD labels or exper gradings? (e.g., ICD, or expert): ')
    if label == 'ICD':
        label_sys = 'icd_label'
        
        #%%# ------------------------------------------------ Compute various performance metrics given your chosen labeling system
        conf_mx = confusion_mx(res_df, label_sys)
        per_class_stat(res_df, class_names, label_sys)
        class_accuracy(conf_mx, class_names)
        tot_acc_of_model = accuracy_across_class(res_df, label_sys)
        plot_confusion_matrix(conf_mx, class_names, save_path, exp)
        
    elif label == 'expert':
        reading_path = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/Expert_labels.csv'
        expert_df = pd.read_csv(reading_path)
        merged_df = expert_df.merge(res_df[['de_FileName','icd_label', 'pred']], on='de_FileName', how='inner', validate='1:1').dropna()
        #%%# ------------------------------------------------ Fix and filter classes using expert labels
        merged_df_exp = filter_classes(merged_df, instance, 'expert_label', label)
        class_names = merged_df_exp.expert_label.unique().astype(str) #['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        
        #%%# ------------------------------------------------ Compute various performance metrics given your chosen labeling system
        print(f'\n\n --->>>>>>>>> Results using EXPERT codes as labels: \n\n\n')
        conf_mx = confusion_mx(merged_df_exp, 'expert_label')
        per_class_stat(merged_df_exp, class_names, 'expert_label')
        class_accuracy(conf_mx, class_names)
        tot_acc_of_model = accuracy_across_class(merged_df_exp, 'expert_label')
        # plot_confusion_matrix(conf_mx, class_names, save_path, exp)
        
        #%%# ------------------------------------------------ Fix and filter classes using ICD labels
        merged_df_icd = filter_classes(merged_df_exp, instance, 'icd_label', label)
        class_names = merged_df_icd.icd_label.unique().astype(str) #['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        
        #%%# ------------------------------------------------ Compute various performance metrics given your chosen labeling system
        print(f'\n\n --->>>>>>>>> Results using ICD codes as labels: \n\n\n')
        conf_mx = confusion_mx(merged_df_icd, 'icd_label')
        per_class_stat(merged_df_icd, class_names, 'icd_label')
        class_accuracy(conf_mx, class_names)
        tot_acc_of_model = accuracy_across_class(merged_df_icd, 'icd_label')
        # plot_confusion_matrix(conf_mx, class_names, save_path, exp)

    

    
    
    