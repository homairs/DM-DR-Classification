#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 27 12:40:37 2026

@author: hrashi4
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from scipy.stats import kruskal, spearmanr
from PIL import Image, ImageFile, ImageOps
from skimage.graph import route_through_array
from scipy.ndimage import distance_transform_edt
import warnings; warnings.filterwarnings("ignore")



def ONH_area(onh_mask):
    return np.sum(onh_mask) / onh_mask.size


def ONH_shape(onh_mask):
    coords = np.column_stack(np.nonzero(onh_mask))
    
    if len(coords) < 10:
        return np.nan
    
    cov = np.cov(coords, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    
    # sort eigenvalues
    eigvals = np.sort(eigvals)
    
    # axis ratio (minor / major)
    axis_ratio = eigvals[0] / eigvals[1]
    
    # eccentricity
    eccentricity = np.sqrt(1 - axis_ratio)
    
    return eccentricity


def blood_vessel_density(vessel_mask):
    return np.sum(vessel_mask) / vessel_mask.size


def blood_vessel_caliber(vessel_mask):
    vessel_mask = vessel_mask.astype(bool)
    
    # skeleton
    skel = skeletonize(vessel_mask)
    
    # distance transform
    dist = distance_transform_edt(vessel_mask)
    
    # radius at skeleton points
    radii = dist[skel]
    
    if len(radii) == 0:
        return np.nan
    
    diameters = 2 * radii
    
    return np.mean(diameters)


def blood_vessel_tortuosity(vessel_mask):
    from skimage.morphology import skeletonize
    import networkx as nx
    
    skel = skeletonize(vessel_mask)
    
    # get coordinates
    coords = np.column_stack(np.nonzero(skel))
    
    if len(coords) < 2:
        return np.nan
    
    # build graph (8-connectivity)
    G = nx.Graph()
    
    for y, x in coords:
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if (ny, nx_) in map(tuple, coords):
                    G.add_edge((y, x), (ny, nx_))
    
    tortuosities = []
    
    # endpoints = degree 1 nodes
    endpoints = [n for n in G.nodes if G.degree[n] == 1]
    
    for i in range(len(endpoints) - 1):
        for j in range(i + 1, len(endpoints)):
            try:
                path = nx.shortest_path(G, endpoints[i], endpoints[j])
                
                path_len = len(path)
                euclidean = np.linalg.norm(np.array(endpoints[i]) - np.array(endpoints[j]))
                
                if euclidean > 0:
                    tortuosities.append(path_len / euclidean)
            except:
                continue
    
    if len(tortuosities) == 0:
        return np.nan
    
    return np.mean(tortuosities)


def iter_df(data_df, local_path):
    data_df = data_df.reset_index() 
    res_df = pd.DataFrame()
    
    for idx, row in data_df.iterrows():
        fname          = row['de_FileName']
        # img_path     = row['img_dir'].replace('../dataset', local_path)
        
        # vess_mask_path = '../dataset/Vessel_mask' #row['Vessel_mask']#.replace('../dataset', local_path)
        vess_mask_path = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/Vessel_mask' 
        vess_mask      = Image.open(os.path.join(vess_mask_path, fname)).convert('L')
        vess_mask      = np.array(vess_mask)
        vess_mask      = vess_mask > 0
        
        ONH_mask_path  = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/ONH_mask' #row['ONH_mask_dir']#.replace('../dataset', local_path)
        ONH_mask       = Image.open(os.path.join(ONH_mask_path, fname)).convert('L')
        ONH_mask       = np.array(ONH_mask)
        ONH_mask       = ONH_mask > 0 # binarize (important!)
        
        res_df.loc[idx, 'fileName']  = fname 
        res_df.loc[idx, 'label']     = row['label']
        res_df.loc[idx, 'onh_area']  = ONH_area(ONH_mask)
        res_df.loc[idx, 'onh_shape'] = ONH_shape(ONH_mask)
        
        res_df.loc[idx, 'vess_caliber']    = blood_vessel_caliber(vess_mask)
        res_df.loc[idx, 'vess_density']    = blood_vessel_density(vess_mask)
        res_df.loc[idx, 'vess_tortuosity'] = blood_vessel_tortuosity(vess_mask)
        
        print(f"image {idx} out of {len(data_df)} images!")
        if idx % 15 ==0:
            print(res_df)
    return res_df


def sanity_check_features(feat_df, random_state, save_path):
    img_path = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset/DM_DR_preGL'
    nn = 5

    # sample per label
    feat_df = feat_df[feat_df["onh_area"] > 0.016]
    sub_feat_df = (feat_df.groupby('label', group_keys=False).apply(lambda x: x.sample(n=min(len(x), nn), random_state=random_state)).reset_index(drop=True))


    labels = sub_feat_df['label'].unique()
    label_name = ['No DM', 'DM w/o DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
    n_rows = len(labels)

    fig, axes = plt.subplots(n_rows, nn, figsize=(1.5*nn, 2.1*n_rows))
    fig.subplots_adjust(left=0, right=0.5, top=0.2, bottom=0, wspace=0.0, hspace=0.0)
    
    # handle single row edge case
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, label in enumerate(labels):
        group = sub_feat_df[sub_feat_df['label'] == label].reset_index(drop=True)

        for j in range(len(group)):
            row = group.iloc[j]

            # text = (f'Cohort={label_name[int(label)]}\n'
            #         f'OA= {row["onh_area"]:.3f}\n'
            #         f'OS= {row["onh_shape"]:.3f}\n'
            #         f'VC= {row["vess_caliber"]:.3f}\n'
            #         f'VD= {row["vess_density"]:.3f}\n'
            #         f'VT= {row["vess_tortuosity"]:.3f}')

            fname = row['fileName']
            img = Image.open(os.path.join(img_path, fname)).convert('RGB')

            axes[i, j].imshow(img)
            # axes[i, j].text(6, 135, text, color='lime', fontsize=7)
            axes[i, j].axis('off')
            axes[i, j].set_title("")  # remove titles
            axes[i, j].set_xlabel("")
            axes[i, j].set_ylabel("")

        # turn off empty slots if < nn
        for j in range(len(group), nn):
            axes[i, j].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.0, dpi=350)



def plot_feature_boxplots(data, feature_cols, save_dir):
    """
    Draw one boxplot per feature across label groups.
    """
    fig, ax = plt.subplots(1, 4, figsize=(20,3))

    df_agg = data.groupby("label")[feature_cols].agg(["median", "std"])
    for label in df_agg.index:
        print(f"\nLabel: {label}")
        for feat in feature_cols:
            m = df_agg.loc[label, (feat, "median")]
            s = df_agg.loc[label, (feat, "std")]
            print(f"{feat}: {m:.2f} ± {s:.2f}")

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    
    for idx, feat in enumerate(feature_cols):
        tmp = data[['label', feat]].dropna().copy()
        
        groups = [tmp.loc[tmp['label'] == lab, feat].values for lab in sorted(tmp['label'].unique())]
        labels = sorted(tmp['label'].unique())

        bp = ax[idx].boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False, medianprops=dict(color='k', linewidth=2))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        # ax[idx].set_xlabel('Disease label')
        ax[idx].set_xticks([0, 1, 2, 3, 4, 5], ['No DM', 'DM w/o DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR'], rotation=45)
        if 'onh' in feat:
            feat = feat.replace('_', ' '); feat = feat.replace('onh', 'ONH')
        elif 'vess' in feat:
            feat = feat.replace('_', ' '); feat = feat.replace('Vess', 'Vessel')
            
        ax[idx].set_ylabel(feat) 
        ax[idx].grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
    
    plt.tight_layout()
    plt.savefig(save_dir, dpi=350, bbox_inches='tight', pad_inches=0.0)
    print(''); print('='*60)
    return df_agg


def run_kruskal_tests(data, feature_cols):
    """
    Runs Kruskal-Wallis across all label groups for each feature.
    Returns a dataframe with H statistic and p-value.
    """
    results = []

    labels = sorted(data['label'].dropna().unique())

    for feat in feature_cols:
        tmp = data[['label', feat]].dropna().copy()
        groups = [tmp.loc[tmp['label'] == lab, feat].values for lab in labels]

        # skip if fewer than 2 non-empty groups
        nonempty_groups = [g for g in groups if len(g) > 0]
        if len(nonempty_groups) < 2:
            H_stat, p_val = np.nan, np.nan
        else:
            H_stat, p_val = kruskal(*nonempty_groups)

        results.append({
            'feature': feat,
            'kruskal_H': H_stat,
            'p_value': p_val
        })
    return pd.DataFrame(results)

def run_spearman_trend(data, feature_cols):
    """
    Computes Spearman correlation between each feature and ordinal disease label.
    rho is the effect size. Also returns p-value.
    """
    results = []

    for feat in feature_cols:
        tmp = data[['label', feat]].dropna().copy()

        if len(tmp) < 3:
            rho, p_val = np.nan, np.nan
        else:
            rho, p_val = spearmanr(tmp['label'], tmp[feat])

        results.append({
            'feature': feat,
            'spearman_rho': rho,   # effect size
            'p_value': p_val
        })

    return pd.DataFrame(results)



if __name__ == "__main__":
    path = '/Volumes/Rashidisabet/Homa/DR_prediction/dataset'   
    save = '/Volumes/Rashidisabet/Homa/DR_prediction/prediction/results'
    
    # path = '../dataset' 
    # save = '../prediction/results'
    
    df   = pd.read_csv(os.path.join(path, 'ztrain_val_test_annotations_filtered.csv'))  #test_annotations_filtered 

    #%%# ============================== Calculate features and save them in file
    # features_df = iter_df(df, path)
    ## features_df.to_csv(os.path.join(save, 'fundus_features.csv'), sep=',', index=False)
    print('Doooone :)!')

    #%%# ============================== Read the calculated features from file
    features_df = pd.read_csv(os.path.join(path, 'fundus_features_ztrain_val_test_filtered.csv'))
    
    #%%# ============================== Visuallize a couple of images and their corresponding features for sanity check
    sanity_check_features(features_df, 28, os.path.join(save, 'img_features.png'))
    #550, 2, 22
    sys.exit()

    #%%# ============================== Visuallize boxplot of features vs. disease progression
    mean_sd_feat = plot_feature_boxplots(features_df, features_df.columns.difference(["fileName", "label", "onh_area"]), os.path.join(save,'features_boxplot.png'))

    #%%# ============================== Kruskal-Wallis test for features
    kruskal_results = run_kruskal_tests(features_df, features_df.columns.difference(["fileName", "label"]))
    # print(kruskal_results)

    #%%# ============================== Spearman correlation for features vs. disease progression
    spearman_results = run_spearman_trend(features_df, features_df.columns.difference(["fileName", "label"]))
    # print(spearman_results)
    
    #%%# ==============================
    merge_res = kruskal_results.merge(spearman_results, on='feature', how='inner', validate='1:1')
    print(merge_res)
    
    
    
    
