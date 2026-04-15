 #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 12 11:25:20 2023

@author: homai
"""


import os
import re
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def get_csv_files(path):
    files = os.listdir(path)
    files_list = [f for f in files if f.endswith('.csv') and not f.startswith('.')]
    return files_list

def plot_res_all_exp(dirc, trgt_src_names, col, save_dir):
    path   = os.path.join(dirc, trgt_src_names)
    files  = get_csv_files(path)
    files = [f for f in files if f.endswith('.csv') and not ('perimg' in f or 'test' in f)]
    
    columns = 4
    rows = int(len(files) / columns)  # Equivalent to math.ceil(len(files) / columns)
    print(f'Plots shape= {rows} x {columns}')
    
    fig, ax = plt.subplots(rows,columns, figsize=(columns*2.2,rows*6)); ax = ax.flatten()
    
    for idx, fname in enumerate(files):
        if idx < rows*columns:
            filepath = os.path.join(path, fname)
            df = pd.read_csv(filepath)
            plotter_one_exp(df, col, fname, ax[idx])
            num_classes = sum(df.columns.str.match(r"val_auc_cls\d+"))
            print(f'{idx}: {fname}, Number of classes= {num_classes}')
            
    orange_patch = mpatches.Patch(color='orange', label=f'Train: (max acc= {df.train_accuracies.max():.2f})')
    blue_patch   = mpatches.Patch(color='blue', label=f'Validation (max acc= {df.val_accuracies.max():.2f})')
    fig.legend(handles=[orange_patch, blue_patch], loc='lower center', ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.035), fontsize=12)
    fig.supxlabel("Epoch", fontsize=11)  # Set shared X label
    fig.supylabel(col, fontsize=11)  # Set shared Y label


    plt.tight_layout(); plt.savefig(save_dir+f'res_{trgt_src_names}_{col}.png', dpi=350, bbox_inches='tight', pad_inches=0.0)
    print('-'*50)
    

def plotter_one_exp(results, col, iexp, ax):
    tit  =  iexp
    
    ax.plot(results['epoch'], results[f'train_{col}'], c='darkorange', linewidth=1) 
    ax.plot(results['epoch'], results[f'val_{col}'], c='blue', linewidth=1)
    ax.set_title(tit, fontsize=8)

def plot_one_exp_per_class(reading_path, fname, num_class, auc_thresh):
    df = pd.read_csv(os.path.join(reading_path, fname))
    
    fig = plt.figure(figsize=(5,5))
    colr    = ['blue', 'purple', 'green', 'lime', 'red', 'darkorange', 'red']
    patches=[]; columns_to_check = []
    for icls in range(num_class):
        patches.append(mpatches.Patch(color=colr[icls], label=f'Class {icls}'))
        columns_to_check.append(f'val_auc_cls{icls}')
    model_to_save = df[df[columns_to_check].gt(auc_thresh).all(axis=1)]
    
    for icls in range(num_class):
        plt.scatter(df['epoch'], df[f'val_auc_cls{icls}'], c=colr[icls], alpha=0.1)
        plt.scatter(model_to_save['epoch'], model_to_save[f'val_auc_cls{icls}'], c=colr[icls], alpha=0.7)                 
        plt.plot(df['epoch'], df['val_macro_auroc'], color='k', alpha=0.7)                 
    
    patches.append(mpatches.Patch(color='k', label=f'Mean macro AUC'))
    # fig.legend(handles=patches, loc='lower center', ncol=num_class+1, frameon=True, bbox_to_anchor=(0.5, -0.03), fontsize=11)
    plt.legend(handles=patches, loc='lower right', fontsize=10, frameon=True)
    plt.xlabel("Epoch", fontsize=11)  # Set shared X label
    plt.ylabel('Validation AUC', fontsize=11)
    plt.title(fname, fontsize=11)
    plt.tight_layout()


def plot_res_all_exp_per_class(dirc, trgt_src_names, num_class, save_dir, auc_thresh):
    path    = os.path.join(dirc, trgt_src_names)
    files   = get_csv_files(path)
    files = [f for f in files if f.endswith('.csv') and not ('perimg' in f or 'test' in f)]
    
    columns = 4
    rows    = math.ceil(len(files) / columns)  # Equivalent to math.ceil(len(files) / columns)
    print(f'Plots shape= {rows} x {columns}')
    
    colr    = ['blue', 'purple', 'green', 'k', 'red', 'darkorange', 'red']
    patches = []; columns_to_check = []
    fig, ax = plt.subplots(rows,columns, figsize=(columns*4,rows*6), constrained_layout=True); ax = ax.flatten()
    
    for icls in range(num_class):
        columns_to_check.append(f'val_auc_cls{icls}')
        patches.append(mpatches.Patch(color=colr[icls], label=f'Class {icls}'))
    
    for idx, fname in enumerate(files):
        if idx < rows*columns:
            filepath = os.path.join(path, fname)
            df = pd.read_csv(filepath)
            
            model_to_save = df[df[columns_to_check].gt(auc_thresh).all(axis=1)]
            print(f'{idx}: {fname} has {len(model_to_save)} models above AUC threshold!')
            for icls in range(num_class):
                ax[idx].scatter(df['epoch'], df[f'val_auc_cls{icls}'], c=colr[icls], alpha=0.1)
                ax[idx].scatter(model_to_save['epoch'], model_to_save[f'val_auc_cls{icls}'], c=colr[icls], alpha=0.7)                 
                ax[idx].plot(df['epoch'], df['val_macro_auroc'], color='k', alpha=0.7)                 
            ax[idx].set_title(fname, fontsize=11)
    
    patches.append(mpatches.Patch(color='k', label=f'Mean macro AUC'))
    fig.legend(handles=patches, loc='lower center', ncol=num_class+1, frameon=True, bbox_to_anchor=(0.5, -0.035), fontsize=12)
    fig.supxlabel("Epoch", fontsize=11)  # Set shared X label
    fig.supylabel('Validation AUC', fontsize=11)  # Set shared Y label
    fig.suptitle(f'{trgt_src_names}', fontsize=11)

    # plt.savefig(save_dir+f'res_perClass_{trgt_src_names}_acc.png', dpi=300)
    print('-'*50)
    return model_to_save



if __name__ == "__main__":
    # =============================================================== only get best model 
    reading_path = '/Volumes/Rashidisabet/Homa/DR_prediction/prediction/results/replication_w_undiagnosedDM_in_NoDMgroup/'
    saving_path  = reading_path
    prefixes     = [
                    "3class_model",
                    "4class_model",
                    "6class_model",
                    ]

    for iexp_prefix in prefixes:
    #     # plot_res_all_exp(reading_path, iexp_prefix, 'losses', saving_path)
        plot_res_all_exp(reading_path, iexp_prefix, 'accuracies', saving_path)
        plot_res_all_exp(reading_path, iexp_prefix, 'macro_auroc', saving_path)
    
        # if 'GLS_DM_mildDR' in iexp_prefix and not 'GLS_DM_mildDR_RDR' in iexp_prefix:
        #     mdl_save = plot_res_all_exp_per_class(reading_path, iexp_prefix, 3, saving_path, 0.75)
        # elif 'GLS_DM_DR4' in iexp_prefix:
        #     mdl_save = plot_res_all_exp_per_class(reading_path, iexp_prefix, 6, saving_path, 0.65)
        # elif 'GLS_DM_mildDR_RDR' in iexp_prefix:
        #     mdl_save = plot_res_all_exp_per_class(reading_path, iexp_prefix, 4, saving_path, 0.69)
    
    #%%# ===== plotting only one experiment's results
    iexp         = '25-07-29_16-28-46.csv'; 
    reading_path2 = os.path.join(reading_path, 'M6_filtered_GLS_DM_mildDR_RDR_w_weighted_LOSS')
    plot_one_exp_per_class(reading_path2, iexp, 4, 0.69)
    
    
    
    
