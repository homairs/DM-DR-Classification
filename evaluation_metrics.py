#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 17:03:49 2025

@author: homai
"""

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import warnings; warnings.filterwarnings("ignore")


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
    plt.savefig(os.path.join(save_dir,f'{fout}_CM.png'), dpi=350, bbox_inches='tight') # , pad_inches=0.0
    plt.show()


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
        


if __name__ == "__main__":
    #%%# ------------------------------------------------ Initializing
    instance  = input('Insert the instance (e.g., GLS_DM_mildDR, GLS_DM_mildDR_RDR, or GLS_DM_DR4): ')
    folder    = input('Insert folder name: ')
    exp       = input('Insert experiment name: ')
    
    reading_path = '/Volumes/Rashidisabet/Homa/DR_prediction/prediction/results/replication_w_undiagnosedDM_in_NoDMgroup'
    save_path    = reading_path   
    
    #%%# ------------------------------------------------ Specify the DL model prediction results
    if instance == 'GLS_DM_mildDR':
        # folder   = 'M4_filtered_GLS_DM_mildDR_w_weighted_LOSS' 
        # exp      = '25-07-14_16-05-06_test_perimg.csv'
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR']
    elif instance == 'GLS_DM_mildDR_RDR':
        # folder   =  'M6_filtered_GLS_DM_mildDR_RDR_w_weighted_LOSS' # 'M4_filtered_GLS_DM_mildDR_w_weighted_LOSS' #
        # exp      =  '25-08-07_13-23-38_test_perimg.csv' 
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'RDR']      
    elif instance == 'GLS_DM_DR4':
        # folder   =  'M5_filtered_GLS_DM_DR4_w_weighted_LOSS' # 'M4_filtered_GLS_DM_mildDR_w_weighted_LOSS' #
        # exp      =  '25-07-14_15-58-59_test_perimg.csv' 
        res_df = load_df(os.path.join (reading_path, folder, exp))
        class_names = ['No DM', 'DM without DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        

    #%%# ------------------------------------------------ Compute various performance metrics given your chosen labeling system
    print(f'\n\n --->>>>>>>>> Results using ICD codes as labels: \n\n\n')
    conf_mx = confusion_mx(res_df, 'label')
    per_class_stat(res_df, class_names, 'label')
    class_accuracy(conf_mx, class_names)
    tot_acc_of_model = accuracy_across_class(res_df, 'label')
    plot_confusion_matrix(conf_mx, class_names, save_path, exp)

    
    
    
    
    