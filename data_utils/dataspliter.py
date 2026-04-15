#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 30 13:57:06 2021

@author: homai
"""

import sys
import os

import random
import numpy as np 
import pandas as pd
from shutil import copyfile
import matplotlib.pyplot as plt

from math import floor
from sklearn.model_selection import ShuffleSplit
from sklearn.model_selection import GroupShuffleSplit

import torch
import torchvision.transforms as transforms

import warnings
warnings.filterwarnings("ignore")


def print_class_balance(df, phase):
    class_0 = df[df['label']==0]
    class_1 = df[df['label']==1]
    class_2 = df[df['label']==2]
    class_3 = df[df['label']==3]
    class_4 = df[df['label']==4]
    class_5 = df[df['label']==5]
    print(f'{phase} phase: \n#Normal (GLS)= {len(class_0)}, \n#DM= {len(class_1)}, \n#mild DR= {len(class_2)}, \n#moderate DR= {len(class_3)}, \n#severe DR= {len(class_4)}, \n#proliferative DR= {len(class_5)}')
    print("="*40)


def Data_splitter_all(val_Ratio, test_Ratio, annot_dir, savedir, fname, dt_size):
    # ========== reading annotation file
    annotations = pd.read_csv(os.path.join(annot_dir, fname)) # annotations_forHoma_Resized
    annotations['img_dir'] = "../dataset/DM_DR_preGL"
    
    # ========== get unique patinet Ids
    subjList = annotations.MRN.unique().tolist(); npatient = len(subjList)

    # ========== new version: setting seed and split data into train/val/test in 2 lines :>
    random.Random(42).shuffle(subjList)

    nn = int(npatient*(1-(val_Ratio+test_Ratio)))
    
    train_idx = subjList[0:nn]
    valid_idx = subjList[(nn+1):(nn+int(npatient*val_Ratio))]
    test_idx  = subjList[(nn+int(npatient*val_Ratio))+1:]

    # print('========================== Making sure train, validation and test sets are invariant! ==========================')
    print('1st 15 elements of train_idx', train_idx[0:15])
    print('1st 15 elements of valid_idx', valid_idx[0:15])
    print('1st 15 elements of test_idx', test_idx[0:15])
    print('='*40)

    # ========== get corresponding annotations for train/valid/test_idx lists
    train_annotations = annotations.loc[annotations['MRN'].isin(train_idx)]
    val_annotations   = annotations.loc[annotations['MRN'].isin(valid_idx)]
    test_annotations  = annotations.loc[annotations['MRN'].isin(test_idx)]

    train_annotations = train_annotations.sample(frac=1).reset_index(drop=True)
    val_annotations = val_annotations.sample(frac=1).reset_index(drop=True)
    test_annotations = test_annotations.sample(frac=1).reset_index(drop=True)

    # ========== select only columns of interest to save
    # fig, ax = plt.subplots(1,3, figsize=(12,4))
    # ax[0].hist(train_annotations['Age'], color= 'red'); ax[0].set_title('Train set')
    # ax[1].hist(val_annotations['Age'], color= 'blue');  ax[1].set_title('Validation set')
    # ax[2].hist(test_annotations['Age'], color= 'green');  ax[2].set_title('Test set')
    # plt.tight_layout(); plt.savefig(os.path.join(savedir,f'age_dist_train_val_test.png'), dpi=300)
    
    # ==========
    print_class_balance(train_annotations, 'Train')
    print_class_balance(val_annotations, 'Validation')
    print_class_balance(test_annotations, 'Test')
    
    # ========== Save train, validation, and test dataframes
    # train_annotations.to_csv(os.path.join(savedir,f'train_annotations_{dt_size}.csv'), index=False)
    # val_annotations.to_csv(os.path.join(savedir,f'val_annotations_{dt_size}.csv'), index=False)
    # test_annotations.to_csv(os.path.join(savedir,f'test_annotations_{dt_size}.csv'), index=False)  
    
    return train_annotations, val_annotations, test_annotations

    
    
if __name__=="__main__":
    csv_path  = "/Volumes/homa/Homa/DR_prediction/dataset"
    save_dir  = csv_path
    dt_size  = input('Do you want to use "all" or "filtered" data? Insert one option here:')
    csv_fname = f"ztrain_val_test_annotations_{dt_size}.csv"
    
    train_df, val_df, test_df = Data_splitter_all(0.15, 0.19, csv_path, save_dir, csv_fname, dt_size)


