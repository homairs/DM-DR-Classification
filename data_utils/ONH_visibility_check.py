#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 11:33:02 2025

@author: hrashi4
"""


import os
import sys
import csv
import cv2
import copy
import numpy as np
import pandas as pd
from PIL import Image
from skimage import io
import matplotlib.pyplot as plt
from filtering_rules import *



path       = "/Volumes/homa/Homa/DR_prediction/dataset"
save_path  = path 
csv_file   = os.path.join(path, "test_annotations_filtered.csv")
mask_folder = os.path.join(path, "ONH_mask")


out_df  = pd.DataFrame()
csv     = pd.read_csv(csv_file) 
for idx in range(len(csv_file)):
    fname = csv.loc[idx, 'de_FileName']
    label = csv.loc[idx, 'label']
    mask_path = os.path.join(mask_folder, fname)
    # mask = Image.open(mask_path).convert('L')
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    r, cx, cy = get_edge_center_of_mask(mask)
    
    kp, n_kp = BlobDetector(mask)
    do_filter_byArea = areaThresholding(mask)
    do_filter_byInertia = inertiaThresholding(mask)


    print(f'n_kp= {n_kp}, r= {r}, do_filter_byArea= {do_filter_byArea}, do_filter_byInertia= {do_filter_byInertia}')
    
    out_df.loc[idx, 'de_FileName'] = fname
    out_df.loc[idx, 'label'] = label
    out_df.loc[idx, 'blob_detector'] = n_kp
    out_df.loc[idx, 'fully_black'] = r
    out_df.loc[idx, 'do_filter_byArea'] = do_filter_byArea
    out_df.loc[idx, 'do_filter_byInertia'] = do_filter_byInertia    
    
    
out_df.to_csv(os.path.join(save_path, 'test_filtered_ONH_visibility.csv'), sep=',', index=False)





