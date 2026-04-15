#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 28 11:42:31 2025

@author: homai
"""

import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import scikit_posthocs as sp
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr


# def plot_hist(df, col, titl, ax):
#     ax.hist(df[col], color='blue', edgecolor='w')
#     ax.set_xlabel(col, fontsize=13)
#     ax.set_ylabel('Count', fontsize=13)
#     ax.set_title(f'Distribution {titl}')


# def plot_bar(df, col, titl, ax):
#     xx = df.index.astype(str)
#     yy = df['distance_GradCAM_ONH']
#     ax.bar(xx, yy, color='blue', edgecolor='w')
#     ax.set_xlabel(col, fontsize=13)
#     ax.set_ylabel('Count', fontsize=13)
#     ax.set_title(f'Distribution {titl}')


def boxplot(df, savedir, ax, patients):
    colors = ["skyblue", "salmon", "mediumseagreen", "gray", "purple", "darkorange"]    
    plt.rcParams.update({'font.size': 15})  
    sns.boxplot(x="label", y="distance_GradCAM_ONH", showfliers=False, data=df, ax=ax)
    # sns.stripplot(x="label", y="distance_GradCAM_ONH", data=df, color="black", size=3, jitter=True, ax=ax)

    # COLOR each box in the order
    for i, patch in enumerate(ax.patches[:len(colors)]):
        patch.set_facecolor(colors[i])
        patch.set_edgecolor("black")

    # compute means in the same order as the x‐ticks
    means = df.groupby("label")["distance_GradCAM_ONH"].mean()

    nfont = 18
    ax.tick_params(axis='both', which='major', labelsize=nfont)

    # annotate each box with its mean
    for x, label in enumerate(means.index):
        y = means.loc[label]+0.02
        ax.text(x, y, f"{y:.2f}", 
                ha="center", va="bottom", 
                color="black",fontweight="bold", fontsize =nfont)   # 
       
    plt.xlabel("", fontsize=nfont)
    plt.ylabel("Distance between AI saliency \nand ONH mask centroids", fontsize=nfont)
    # plt.title("Distances per Label with Individual Points")
    if patients == 'DMpatients':
        plt.xticks(ticks=[0,1,2,3,4], labels=["DM \nwithout DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"], rotation=15)
    elif patients == 'all' or patients == 'filtered':
        plt.xticks(ticks=[0,1,2,3], labels=["No DM", "DM \nwithout DR", "Mild DR", "RDR"], rotation=15)
    
    plt.tight_layout()
    # plt.savefig(os.path.join(savedir, 'boxplot_CAM-ONH_distance.png'), dpi=300)


def spearman_corr(df):
    labels = df["label"].values
    distances = df["distance_GradCAM_ONH"].values
    
    rho, p_value = spearmanr(labels, distances)
    
    print("Spearman rho:", rho)
    print("p-value:", p_value)



def pearson_corr(df):
    labels = df["label"].values
    distances = df["distance_GradCAM_ONH"].values
    
    r, p = pearsonr(labels, distances)
    
    print('-'*50); print("Pearson r:", r)
    print("p-value:", p)


def kruskal_wallis(df):
    labels = df["label"].values
    distances = df["distance_GradCAM_ONH"].values
    
    groups = [distances[labels == i] for i in np.unique(labels)]
    h_stat, p_value = stats.kruskal(*groups)

    print("Kruskal-Wallis H =", h_stat)
    print("p =", p_value)

    dunn = posthoc_Dunn_test(distances, labels)    
    print("Dunn = ", dunn)
    return dunn


def posthoc_Dunn_test(dists, labls):
    df = pd.DataFrame({'distance': dists, 'group': labls})
    
    dunn = sp.posthoc_dunn(df,
                           val_col='distance',
                           group_col='group',
                           p_adjust='bonferroni')
    return dunn


def one_way_anova(df):
    labels = df["label"].values
    distances = df["distance_GradCAM_ONH"].values
    
    # Group distances by label
    groups = [distances[labels == i] for i in np.unique(labels)]
    
    f_stat, p_value = stats.f_oneway(*groups)
    
    print("ANOVA F =", f_stat)
    print("p =", p_value)



if __name__ == "__main__":   
    cohort      = input('What cohort are you analyzing? (DM patients who developed DR, all, or filtered patients?) -- choices: "DMpatients, all, or filtered": ')
    folder_name = input('Insert folder name for the grad-cam results:')
    fname       = input('Insert *.csv file name of ONH-saliency mask distance results:') 
    fname       = fname + '.csv'
    
    if cohort == 'DMpatients':
        reading_path = '../prediction/results/visualization_disease_progression/M5_all_GLS_DM_DR4_w_weighted_LOSS/GradCAM_distance_from_ONH' 
    elif cohort == 'all':
        reading_path = '../prediction/results/visualization_CAM_all/M5_all_GLS_DM_DR4_w_weighted_LOSS/GradCAM_distance_from_ONH'   
    elif cohort == 'filtered':
        reading_path = f'../prediction/results/visualization_CAM_filtered/{folder_name}/GradCAM_distance_from_ONH/gradcam++'   
        
        
    saving_path  = reading_path
    
    cam_ONH_distance_df = pd.read_csv(os.path.join(reading_path, fname))
    cam_ONH_distance_df = cam_ONH_distance_df[cam_ONH_distance_df['distance_GradCAM_ONH']>0]
    ### cam_ONH_distance_df['img_dir'] = '../dataset/DM_DR_preGL'
    ### cam_ONH_distance_df.to_csv(os.path.join(saving_path, 'GLS_DM_DR4_all_ONHvisible.csv'), sep=',', index=False)
    
    # cam_ONH_distance_df = cam_ONH_distance_df[cam_ONH_distance_df["label"] == cam_ONH_distance_df["prediction"]].reset_index(drop=True)
    # print(f'Count of unique labels: {cam_ONH_distance_df["label"].value_counts()}')
    
    spearman_corr(cam_ONH_distance_df)
    ## pearson_corr(cam_ONH_distance_df)  # the data is not normally distributed
    dunn_vals = kruskal_wallis(cam_ONH_distance_df)
    ## one_way_anova(cam_ONH_distance_df) # the data is not normally distributed
    
    fig, ax = plt.subplots(1, 1, figsize=(9, 7))
    boxplot(cam_ONH_distance_df, saving_path, ax, cohort)
   
    cam_ONH_distance_per_label_df = cam_ONH_distance_df.groupby(by='label').agg({'distance_GradCAM_ONH':'mean'})
    # plot_bar(cam_ONH_distance_per_label_df, 'distance_GradCAM_ONH', 'per label', ax[0])


    
    
