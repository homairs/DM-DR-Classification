#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 14:53:38 2025

@author: homai
"""

import os
import sys
import random
import argparse
import warnings
import numpy as np 
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt 

from func_utils import utils
# from networks import *
import torchvision.transforms as transforms

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from torchvision import models
from data_utils.filtering_rules import *


warnings.filterwarnings("ignore")


def str_to_class(str):
    return getattr(sys.modules[__name__], str)


def image_quality_check(dataloader, model, model_dir, res_dir, pred_dir):
    if torch.cuda.is_available(): # and torch.cuda.device_count() > 1
        model = utils.load_model_weights(model, model_dir, map_location='gpu') 
    else:
        model = utils.load_model_weights(model, model_dir, map_location='cpu')
        
    model.eval()
    
    with torch.no_grad():
        for inputs, idx in tqdm(dataloader['segmentation']):
            if torch.cuda.is_available():
                inputs = inputs.cuda()
                
            outputs = model(inputs)
            # predictions = outputs["out"].cpu().numpy()   
            
            prob = F.sigmoid(outputs['out'])
            # y_pred = torch.argmax(prob,dim=1).data.cpu()
            
            y_pred = prob.data.cpu()
            y_pred[y_pred>=0.5] = 1; y_pred[y_pred<0.5] = 0
            predictions = y_pred.numpy()            
            
            # print('*'*50)
            # print('inputs: ', inputs.size())
            # print('outputs: ', outputs['out'].size())
            # print('prob: ', prob.size())
            # print('predictions after 0.5 thresholding: ', predictions.shape)
            # print('*'*50) 
            
            counter = 0
            for i in idx.numpy(): # iterate over the indices that were sampled in the current batch in __getitem__()
                file_name = dataloader['segmentation'].dataset.file.loc[i, 'de_FileName']
            
                im = Image.fromarray(predictions[counter,0,:,:]*255).convert('L')
                #im.save(pred_dir+file_name)
                counter = counter + 1
                
                image = inputs[0].cpu().numpy()
                image = np.moveaxis(image, 0, 2)

                mask = predictions[0,0,:,:].round()
                masked = np.ma.masked_where(mask==0, mask)

                filter_bad_images(masked.filled(0).astype(np.uint8)*255, file_name, os.path.join(pred_dir, 'bad_images_to_delete/'))

                # list_filtered_imgs.append(image_name)
                ##========== plot mask on top of image
                # plt.figure()
                # plt.imshow(image[:,:,0],  cmap='gray', interpolation='none')
                # plt.imshow(masked, cmap='jet',  interpolation='none', alpha=0.5)
                # plt.axis('off')
                # plt.savefig(res_dir+file_name, bbox_inches='tight')
                # plt.close("all")

            
def filter_bad_images(mask, image_name, saving_dir_bads):
    # # ------------- get center coordinate and the radu of the segmented mask
    # counter = 0; blank = 0; many_blobs = 0; by_area = 0; by_inertia = 0
    # list_filtered_imgs = pd.DataFrame()
    
    # for image_name in image_names_list.to_numpy().flatten():
    #     counter = counter + 1
        
    #     mask = cv2.imread(reading_dir_mask + image_name)
    r, cx, cy = get_edge_center_of_mask(mask)
    
    kp, n_kp = BlobDetector(mask)
    do_filter_byArea = areaThresholding(mask)
    do_filter_byInertia = inertiaThresholding(mask)
    
    
    print(f'n_kp= {n_kp}, r= {r}, do_filter_byArea= {do_filter_byArea}, do_filter_byInertia= {do_filter_byInertia}')
    if n_kp > 1:
        print('There are:', n_kp, 'blobs in image mask: ', image_name, '!')
        Image.fromarray(mask).save(saving_dir_bads+'blobs_'+image_name)
    
    elif r == -100:
        print('image mask: ', image_name, ' == fully black!')
        Image.fromarray(mask).save(saving_dir_bads+'black_'+image_name)
    
    elif do_filter_byArea:
        print('Removed by having small area, ', image_name, '!')
        Image.fromarray(mask).save(saving_dir_bads+'byArea_'+image_name)
    
    elif do_filter_byInertia:
        print('Removed by elongated shape (low inertia), ', image_name, '!')
        Image.fromarray(mask).save(saving_dir_bads+'byInertia_'+image_name)
   


