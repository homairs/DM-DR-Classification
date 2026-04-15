#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 15 15:54:25 2021

@author: homai
"""

import os
import copy
import glob
import random
import argparse
import itertools
import numpy as np
import pandas as pd
from pytz import timezone
from datetime import datetime
import matplotlib.pyplot as plt 
from tzlocal import get_localzone
from os import listdir,mkdir,rmdir
from os.path import join,isdir,isfile
import warnings; warnings.filterwarnings("ignore")

import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import torch.backends.cudnn as cudnn

from func_utils.loss import *
from fundusloader import fundus_dataset, augmentation
from train import*
from test import*
from test_maskedout_image import *
from networks import*
from TSNE_visualization import *
from external_validation import *
from data_utils.image_quality_assement import *
from inferance_segmentation_mask import *
# from plottings.plotting import*

from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score


def getOutFileName():
    now_CDT = datetime.now(timezone('America/Chicago'))
    current_time = now_CDT.strftime("%y-%m-%d_%H-%M-%S")
    return current_time


def str_to_class(str):
    return getattr(sys.modules[__name__], str)

def main_func(args):
    print('Current directory: ', os.getcwd())

    # Reading command line arguments into parser.
    parser = argparse.ArgumentParser(description = "Glaucoma prediction via classification.")

    # Filepaths
    parser.add_argument("--pAnnot", dest="annot_dir", type=str, default='../dataset/') 
    parser.add_argument("--pSaving_model", dest="save_dir_modl", type=str, default='../prediction/models/') 
    parser.add_argument("--pSaving_res", dest="save_dir_res", type=str, default='../prediction/results/') 
    
    parser.add_argument("--exp", dest="exp", type=str, choices=['GLS_DM', 'DM_DR', 'GLS_DM_DR', 'GLS_DM_mildDR', 'GLS_DM_DR4', 'DM_DR4', 'GLS_DM_mildDR_RDR'], default='GLS_DM_mildDR', help='Classification experiment')  
    parser.add_argument("--dt_size", dest="dt_size", type=str, choices=['all', 'filtered'], default='all', help='The size of data')  
    
    parser.add_argument("--AUC_saving_thresh", dest="AUC_saving_thresh", type=np.float32, default=100) #
    parser.add_argument("--lr", dest="lr", type=np.float32, default=1e-4) #
    parser.add_argument("--num_epochs", dest="num_epochs", type=int, default=2000) #
    parser.add_argument("--early_stopping", dest="early_stopping", type=int, default=500)
    parser.add_argument("--image_resize", dest="img_size", type=int, default=224)
    
    parser.add_argument("--bs_train", dest="batch_size_train", type=int, default=32)
    parser.add_argument("--bs_valid", dest="batch_size_valid", type=int, default=500)
    parser.add_argument("--bs_test", dest="batch_size_test", type=int, default=300)  
    
    parser.add_argument("--apply_CLAHE", dest="CLAHE", action='store_true')
    parser.add_argument("--apply_grayScale", dest="grayScale", action='store_true') 
    parser.add_argument("--apply_gaussianBlur", dest="gaussianBlur", action='store_true')
    
    parser.add_argument("--hflip", dest="hflip", action='store_true')
    parser.add_argument("--colorjit", dest="colorjit", action='store_true')
    parser.add_argument('--rot', default=0, type=float, help='rotation angle for augmentation')
    parser.add_argument('--trn', default=0, type=float, help='translation amount for augmentation')
    
    parser.add_argument("--net_archit", dest="net_archit", type=str, default='resnet50')  
    parser.add_argument("--seg_net_archit", dest="seg_net_archit", type=str, default='UNet')  
    parser.add_argument("--weight_decay", dest="weight_decay", type=np.float32, default=0) 

    parser.add_argument("--phase", dest="phase", type=str, default='img_quality')   
    parser.add_argument("--nworkers", dest="nworkers", type=int, default=4)   
    parser.add_argument("--ntick", dest="ntick", type=int, default=4)   
    
    in_channels = 3 # because I am using RGB images
    
    # net_number = 50 # ResNet50
    valid_acc_max = 0
    
    apply_CLAHE = False
    apply_grayScale = False
    
    # Creating Parser Object
    opts = parser.parse_args(args[1:])
    print('Saving directory = ' , opts.save_dir_res, '!')
    
    if opts.exp == 'GLS_DM' or opts.exp == 'DM_DR' :
        num_classes=2
    elif opts.exp == 'GLS_DM_DR':
        num_classes=3
    elif opts.exp == 'GLS_DM_mildDR':
        num_classes=3
    elif opts.exp == 'DM_DR4':
        num_classes=5        
    elif opts.exp == 'GLS_DM_DR4':
        num_classes=6
    elif opts.exp == 'GLS_DM_mildDR_RDR':
        num_classes=4
        
    # # ------------------------ Set seed
    cuda = True
    cudnn.benchmark = True
    
    if cuda:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(0)
        random.seed(0)
        os.environ['PYTHONHASHSEED'] = str(0)
    
    # ----------------------- get output file name
    exp_name = getOutFileName();   print(exp_name)
    outFileName = exp_name
    
  # # ------------------------ Loading dataset: get dataloader object
    if opts.dt_size == 'all':
        csv_for_normalization = f'../dataset/ztrain_val_test_annotations_all.csv'
    elif opts.dt_size == 'filtered':
        csv_for_normalization = f'../dataset/ztrain_val_test_annotations_filtered.csv'
    
    trn_trnsf, tst_trnsf = augmentation(csv_for_normalization, opts)
    dataloaders          = fundus_dataset(opts, trn_trnsf, tst_trnsf, False)
    # class_weights        = fundus_dataset(opts, trn_trnsf, tst_trnsf, True)
    
    if opts.grayScale:
        in_channels = 1
    print('in_channels: ================== ', in_channels)    

    # ------------------------ init models
    net_archit = str_to_class(opts.net_archit)
    net = net_archit(in_channels=in_channels, out_features=num_classes); #print(net)
  
    # net = networks.densenet121(in_channels=in_channels, out_features= num_classes); print(net)
    
    # ----------------------- get metrics      
    metrics = {'accuracy_py': accuracy_score}
    # metrics = {'accuracy_py': accuracy_score, 'sensitivity':recall_score, 'precision':precision_score, 'f1_score': f1_score}  #, 'auroc': roc_auc_score
    
    # ----------------------- loss function and optimizer
    # criterion = torch.nn.BCELoss()
    criterion = nn.CrossEntropyLoss() 
    # criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = torch.optim.Adam(net.parameters(), lr=opts.lr, betas=(0.9, 0.999), eps=1e-07, weight_decay=opts.weight_decay, amsgrad=False)
    
    if opts.phase == 'train':
        opts = parser.parse_args(args[1:])
        train_validation_phase(dataloaders, net, num_classes, outFileName, criterion, optimizer, opts, trn_trnsf, tst_trnsf, False, valid_acc_max, metrics=metrics, plot=True, write_csv=True)


    elif opts.phase == 'test':
       opts = parser.parse_args(args[1:])
       fileName = input("Enter the model name with '.pth' if it has it: ")

       net_archit = str_to_class(opts.net_archit)
       net = net_archit(in_channels=in_channels, out_features=num_classes); #print(net)
  
       test_metrics = {'accuracy_py': accuracy_score, 'sensitivity':recall_score, 'precision':precision_score, 'f1_score': f1_score} #, 'auroc': roc_auc_score} 
       # net = resNet50(250, num_classes, pretrained=True, changing=False)
       # net = networks.densenet121(in_channels=in_channels, out_features=num_classes)
       test_phase(opts, dataloaders, net, opts.save_dir_modl+fileName, fileName, criterion, num_classes, metrics=test_metrics, write_csv=True)

    elif opts.phase == 'tsne':
       opts = parser.parse_args(args[1:])
       fileName = input("Enter the model name with '.pth' if it has it: ")

       net_archit = str_to_class(opts.net_archit)
       net = net_archit(in_channels=in_channels, out_features=num_classes); #print(net)
  
       tsne_visualization(opts, dataloaders, fileName, net)
    
    elif opts.phase == 'external_inference':
       opts = parser.parse_args(args[1:])
       fileName = input("Enter the model name with '.pth' if it has it: ")
        
       net_archit = str_to_class(opts.net_archit)
       net = net_archit(in_channels=in_channels, out_features=num_classes); #print(net)
       
       del dataloaders
       instance = input("Insert your choice of instance: AMD, MESSIDOR-2, IDRiD, or Kaggle?")
       dataloaders = fundus_external_val_dataset(instance, opts)
        
       # test_metrics = {'accuracy_py': accuracy_score, 'sensitivity':recall_score, 'precision':precision_score, 'f1_score': f1_score, 'auroc': roc_auc_score} 
       external_inference(instance, opts, dataloaders, net, opts.save_dir_modl+fileName, fileName, criterion, num_classes, write_csv=True)
    
    elif opts.phase == 'test_blurry_images':
       opts = parser.parse_args(args[1:])
       fileName = input("Enter the model name with '.pth' if it has it: ")
       masked_region = input("Enter the region you want to mask on image (choices= ONH, Vessel, ONHVessel, allButONHVessel, uniform): ")
       how_blurry = input("How blurry do you want the images? (choices= none, low, medium, high): ")

       net_archit = str_to_class(opts.net_archit)
       net = net_archit(in_channels=in_channels, out_features=num_classes); #print(net)
  
       test_metrics = {'accuracy_py': accuracy_score, 'sensitivity':recall_score, 'precision':precision_score, 'f1_score': f1_score} #, 'auroc': roc_auc_score} 
  
       dataloaders = fundus_blurred_mask_image(opts, masked_region, how_blurry)
       
       test_maskedImage(opts, dataloaders, net, opts.save_dir_modl+fileName, fileName, criterion, num_classes, masked_region, how_blurry, metrics=test_metrics, write_csv=True)        
    
    
    elif opts.phase == 'segmentation_mask':
        opts = parser.parse_args(args[1:])
        data_foldeName  = input("Insert the name of the folder you want your results to be saved in with '/':") # 'visualization_CAM/'
        # ============= initialize the model   
        if opts.seg_net_archit == 'deeplabv3_ResNet50':
            model_fileName = '22-03-05_23-24_DeepLabV3_lr0.001_B32'
            in_channels=1
        elif opts.seg_net_archit == 'UNet':
            model_fileName = '23-03-28_23-46_UNet_lr0.001_B32'
            in_channels=1
            
        seg_net_archit = str_to_class(opts.seg_net_archit)
        seg_model      = seg_net_archit(in_channels=in_channels, out_features=1); print(seg_model)
       
        del dataloaders
        dataloader = fundus_img_quality_check_dataset(opts)    
    
        ##=========== ONH segmentation model:  str_to_clss: 'deeplabv3_ResNet50',  22-03-05_23-24_DeepLabV3_lr0.001_B32, in_chanel: 3 (RGB), img_size = 256
        ##=========== Vessel segmentation model: 23-03-28_23-46_UNet_lr0.001_B32, in_chanel: 1 (greenChannel), img_size = 224
    
        print(os.path.join(opts.save_dir_modl, model_fileName))
        infer_segmentation_mask(opts, dataloader, seg_model, os.path.join(opts.save_dir_modl, model_fileName), os.path.join(opts.annot_dir, data_foldeName))
        
    elif opts.phase == 'img_quality':
        opts = parser.parse_args(args[1:])
        fileName = input("Enter the model name with '.pth' if it has it: ")
         
        net_archit = str_to_class(opts.net_archit)
        net = net_archit(in_channels=in_channels, out_features=1); #print(net)
        
        del dataloaders
        dataloaders = fundus_img_quality_check_dataset(opts)
        
        image_quality_check(dataloaders, net, opts.save_dir_modl+fileName, opts.save_dir_res+fileName, os.path.join(opts.annot_dir, 'Vessel_mask'))
       
    elif opts.phase == 'plot':
        opts = parser.parse_args(args[1:])
        fileName = input("Enter the file name of the model that you want to plot: ") 
       
        results = pd.read_csv(opts.save_dir_res+fileName+'.csv')
        loss_plotter(results, net.__class__.__name__, opts, fileName)
        metric_plot(results, net.__class__.__name__, opts, fileName, metrics)

        get_conMx_roc(net, num_classes, dataloaders,  'test', opts.save_dir_modl+fileName, opts.save_dir_res+fileName)
         
        
    
if __name__ == "__main__":
    main_func(sys.argv)  
    
    
    
    
    
    
    