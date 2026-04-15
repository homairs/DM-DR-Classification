#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 14 16:17:29 2025

@author: hrashi4
"""

import os
import sys
import cv2
import glob
import math
import numpy as np
import pandas as pd
from tqdm import tqdm

import argparse
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torchvision import models
import torchvision.transforms as transforms

import torchvision
import torch.nn.functional as F
import warnings; warnings.filterwarnings("ignore")


# def str_to_class(str):
#     return getattr(sys.modules[__name__], str)

def calc_iou_dice(tensor1: torch.Tensor, tensor2: torch.Tensor) -> float:
    """
    Calculate Intersection over Union (IoU) between two binary tensors.
    """
    # Convert tensors to NumPy arrays
    array1 = tensor1.numpy()
    array2 = tensor2.numpy()
    
    # Compute intersection and union
    intersection = np.logical_and(array1, array2).sum()
    union = np.logical_or(array1, array2).sum()
    
    # Calculate IoU
    iou = intersection / union if union != 0 else 0
    
    dice_score = 2 * intersection / union if union != 0 else 0
    return iou, dice_score


def call_load_model(model, mdir):
    model.load_state_dict(torch.load(mdir+".pth"))
    return model


def infer_segmentation_mask(argpars, dataloader, seg_modl, model_dir, data_save_dir):  
    model = call_load_model(seg_modl, model_dir)
    model.eval()
    
    with torch.no_grad():
        for inputs, idx in tqdm(dataloader['segmentation']):     
            if torch.cuda.is_available():
                inputs = inputs.cuda()
            
            outputs = model(inputs)
            # predictions = outputs["out"].cpu().numpy()   
            
            if argpars.seg_net_archit == 'UNet':
                prob = F.sigmoid(outputs)
            else:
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
                print(f'{i}th image, batch counter: {counter}/{inputs.size()[0]} {file_name}')
                
                #im = Image.fromarray(predictions[counter,0,:,:]*255).convert('L')
                #im.save(pred_dir+file_name)
                
                image  = inputs[counter].cpu().numpy()
                image  = np.moveaxis(image, 0, 2)

                # mask   = predictions[counter,0,:,:].round()
                # masked = np.ma.masked_where(mask == 0, mask)
                
                # # # plot mask on top of image
                # plt.figure()
                # # plt.imshow(image[:,:,0],  cmap='gray', interpolation='none')
                # plt.imshow(masked, cmap='jet',  interpolation='none', alpha=0.5)
                # plt.axis('off')
                # plt.savefig(os.path.join(data_save_dir, file_name), bbox_inches='tight')
                # plt.close("all")
                
                # after thresholding
                mask = (predictions[counter,0,:,:] >= 0.5).astype(np.uint8) * 255
                mask_img = Image.fromarray(mask)     # will be mode 'L'
                mask_img.save(os.path.join(data_save_dir, file_name))
                
                counter = counter + 1
    
