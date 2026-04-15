#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 28 21:55:40 2025

@author: homai
"""

import os
import sys
import cv2
import glob
import math
import numpy as np
import pandas as pd

import argparse
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torchvision import models
from pytorch_grad_cam import GradCAM, \
    ScoreCAM, \
    GradCAMPlusPlus, \
    AblationCAM, \
    XGradCAM, \
    EigenCAM, \
    EigenGradCAM, \
    LayerCAM, \
    FullGrad
from pytorch_grad_cam import GuidedBackpropReLUModel
from pytorch_grad_cam.utils.image import show_cam_on_image, \
    deprocess_image, \
    preprocess_image, \
    preprocess_mask
import torchvision.transforms as transforms

import torchvision
import torch.nn.functional as F
from model import *
import warnings; warnings.filterwarnings("ignore")

from fundus_data import *
from networks import *


def str_to_class(str):
    return getattr(sys.modules[__name__], str)


def calc_iou_dice(tensor1: torch.Tensor, tensor2: torch.Tensor):
    """
    Calculate Intersection over Union (IoU) and Dice coefficient
    between two binary torch tensors (0/1).
    Returns (iou, dice).
    """
    # Convert to NumPy boolean arrays
    array1 = tensor1.cpu().numpy().astype(bool)
    array2 = tensor2.cpu().numpy().astype(bool)
    
    # Compute intersection and union
    intersection = np.logical_and(array1, array2).sum()
    union        = np.logical_or(array1,  array2).sum()
    area1        = array1.sum()
    area2        = array2.sum()
    
    # IoU
    iou  = intersection / union if union != 0 else 0.0
    # Correct Dice
    dice = (2 * intersection) / (area1 + area2) if (area1 + area2) != 0 else 0.0
    
    return iou, dice

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-cuda', action='store_true', default=False,
                        help='Use NVIDIA GPU acceleration')

    parser.add_argument("--archit", dest="archit", type=str, default='resnet50', choices=['resnet18', 'resnet50', 'resnet101'])
    parser.add_argument("--seg_archit", dest="seg_archit", type=str, default='deeplabv3_ResNet50', choices=['deeplabv3_ResNet50'])
    
    parser.add_argument("--exp", dest="exp", type=str, choices=['GLS_DM', 'DM_DR', 'GLS_DM_DR', 'GLS_DM_mildDR', 'GLS_DM_DR4'], default='GLS_DM_mildDR', help='Classification experiment')  
    parser.add_argument("--dt_size", dest="dt_size", type=str, choices=['all', 'filtered'], default='all', help='The size of data')  
    
    parser.add_argument("--CL_method", dest="CL_method", type=str, default='DA', choices=['DA', 'SO'])
    parser.add_argument("--iou_thresh", dest="iou_thresh", type=float, default=0.6)
    parser.add_argument('--dilation', default=False, action='store_true',help='Applies elliptical dilation to the ONH mask')

    parser.add_argument("--pSaving_model", dest="save_dir_modl", type=str, default='../../prediction/models/') 
    parser.add_argument("--pSaving_res", dest="save_dir_res", type=str, default='../../prediction/results/') 
    
    parser.add_argument('--aug_smooth', action='store_true',help='Apply test time augmentation to smooth the CAM')
    parser.add_argument('--eigen_smooth',action='store_true',help='Reduce noise by taking the first principle componenet'
        'of cam_weights*activations')
    
    parser.add_argument('--method', type=str, default='gradcam',
                        choices=['gradcam', 'gradcam++',
                                 'scorecam', 'xgradcam',
                                 'ablationcam', 'eigencam',
                                 'eigengradcam', 'layercam', 'fullgrad'],
                        help='Can be gradcam/gradcam++/scorecam/xgradcam'
                             '/ablationcam/eigencam/eigengradcam/layercam')
    
    parser.add_argument("--image_resize", dest="img_size", type=int, default=224)

    parser.add_argument("--separate_plot", dest="separate_plot", action='store_true')  
    parser.add_argument("--pred_mask", dest="pred_mask", action='store_true')     
    
    
    args = parser.parse_args()
    return args


def compute_mask_center(mask_tensor):
    """
    mask_tensor: 2D torch tensor (H x W), assumed binary (0 and 1).
    Returns: tuple (y_center, x_center)
    """
    # Get indices where mask == 1
    ys, xs = torch.nonzero(mask_tensor, as_tuple=True)
    if len(ys) == 0:
        # Handle empty mask
        return None

    # Compute mean coordinates
    y_center = ys.float().mean().item()
    x_center = xs.float().mean().item()
    return (y_center, x_center)


def call_load_model(model, mdir):
    model.load_state_dict(torch.load(mdir+".pth"))
    return model


def get_classification_prediction(model, input_tensor):
    with torch.no_grad():
        model.eval()
        if cuda_use:
            input_tensor = input_tensor.cuda()
            model = model.cuda()
    
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        pred_label = torch.argmax(probs, dim=1).item()
        # pred_score = torch.max(probs).item()
        return pred_label

def get_cam_prediction(args, model, input_tensor):
    cam_algorithm = methods[args.method]
    with cam_algorithm(model=model,
                       target_layers=target_layers,
                       use_cuda=True) as cam:

        # AblationCAM and ScoreCAM have batched implementations.
        # You can override the internal batch size for faster computation.
        cam.batch_size = 32

        grayscale_cam = cam(input_tensor=input_tensor,
                            target_category=target_category,
                            aug_smooth=args.aug_smooth,
                            eigen_smooth=args.eigen_smooth)

        # Here grayscale_cam has only one image in the batch
        grayscale_cam = grayscale_cam[0, :]

        cam_image = show_cam_on_image(img, grayscale_cam, use_rgb=True)

        # cam_image is RGB encoded whereas "cv2.imwrite" requires BGR encoding.
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)

    gb_model = GuidedBackpropReLUModel(model=model, use_cuda=True)
    gb = gb_model(input_tensor, target_category=target_category)

    cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam])
    cam_gb = deprocess_image(cam_mask * gb)
    gb = deprocess_image(gb)
    return grayscale_cam



# def calc_iou_dice(tensor1: torch.Tensor, tensor2: torch.Tensor) -> tuple:
    """
    Calculate Intersection over Union (IoU) and Dice coefficient
    between two binary tensors (0/1).
    Returns (iou, dice).
    """
    array1 = tensor1.numpy().astype(bool)
    array2 = tensor2.numpy().astype(bool)
    
    intersection = np.logical_and(array1, array2).sum()
    union        = np.logical_or(array1,  array2).sum()
    area1        = array1.sum()
    area2        = array2.sum()
    
    iou = intersection / union if union != 0 else 0.0
    dice = (2 * intersection) / (area1 + area2) if (area1 + area2) != 0 else 0.0
    
    return iou, dice



if __name__ == '__main__':
    """ python cam.py -annot_dir <path_to_image>
    Example usage of loading an image, and computing:
        1. CAM
        2. Guided Back Propagation
        3. Combining both
    """

    args = get_args()
    cuda_use = False
    if torch.cuda.is_available():
        cuda_use = True
        print('Using GPU!')
    else:
        cuda_use =False
        print('Using CPU!')
    
    methods = \
        {"gradcam": GradCAM,
         "scorecam": ScoreCAM,
         "gradcam++": GradCAMPlusPlus,
         "ablationcam": AblationCAM,
         "xgradcam": XGradCAM,
         "eigencam": EigenCAM,
         "eigengradcam": EigenGradCAM,
         "layercam": LayerCAM,
         "fullgrad": FullGrad}
    
    # ============= initialize the model
    if args.CL_method == 'DA' and args.archit == 'resnet50':
        model = ResNet50Model()
    elif args.CL_method == 'DA' and args.archit == 'resnet18':
        model = ResNet18Model() 
    elif args.CL_method=='SO' and args.archit == 'resnet50':
        model = my_resnet50(in_channels=3, out_features=2)
    elif args.CL_method=='SO' and args.archit == 'resnet18':
        model = my_resnet18(in_channels=3, out_features=2)           
        
    # ----------------------- get the name of the model you want to load
    # =============
    if args.exp == 'GLS_DM' or args.exp == 'DM_DR' :
        num_classes=2
    elif args.exp == 'GLS_DM_DR':
        num_classes=3
    elif args.exp == 'GLS_DM_mildDR':
        num_classes=3
    elif args.exp == 'GLS_DM_DR4':
        num_classes=6
    
    # in_channels=1 if opts.grayScale else 3
    in_channels=3
    # ============= initialize the model   
    net_archit = str_to_class(args.archit)
    model = net_archit(in_channels=in_channels, out_features=num_classes)
       
    seg_net_archit = str_to_class(args.seg_archit)
    seg_model = seg_net_archit(in_channels=1, out_features=1); #print(net)
    
    # ----------------------- get the name of the model you want to load
    foldeName  = input("Insert the name of the folder you want your results to be saved in with '/':") # 'visualization_CAM/'
    fileName   = input("Enter the model name without '.pth': ")
    
    model      = call_load_model(model, os.path.join(args.save_dir_modl, fileName))
    # print(f'{args.archit} model loaded!')
    
    
    # Choose the target layer you want to compute the visualization for. Usually this will be the last convolutional layer in the model.
    # Some common choices can be: Resnet18 and 50: model.layer4[-1], VGG, densenet161: model.features[-1], mnasnet1_0: model.layers[-1]
    # You can print the model to help chose the layer. You can pass a list with several target layers, in that case the CAMs will be computed per layer and then aggregated.
    # You can also try selecting all layers of a certain type, with e.g:
    # from pytorch_grad_cam.utils.find_layers import find_layer_types_recursive
    # find_layer_types_recursive(model, [torch.nn.ReLU])
    
    target_layers = [model.layer4[-1]]

    idx = -1
    data_file1  = pd.read_csv(os.path.join('../../prediction/results/visualization_disease_progression/6class_model/GradCAM_distance_from_ONH', f'GLS_DM_DR4_all_ONHvisible.csv'))
    data_file1  = data_file1.rename(columns={"fileName": "de_FileName"})
    data_file2  = pd.read_csv(os.path.join('../../dataset/', f'DM_patients_who_got_DR.csv'))
    
    data_file = pd.merge(data_file1, data_file2[["de_FileName", "MRN"]], on=["de_FileName"], how="left")
    # data_file.to_csv('../../prediction/results/visualization_disease_progression/M5_all_GLS_DM_DR4_w_weighted_LOSS/GradCAM_distance_from_ONH/DM_patients_who_got_DR_visibleONH_v2.csv', sep=',', index=False)
    print(data_file.head(50))
    
    
    f_mu, f_sd = get_mean_sd_to_normalize_fundus(os.path.join('../../dataset/', f'ztrain_val_test_annotations_{args.dt_size}.csv'), args.img_size) 
    
    # ============== tweak the labels
    if args.exp == 'GLS_DM_mildDR':
        class_labels_list = [0, 1, 2]
    elif args.exp == 'GLS_DM_DR4':
        class_labels_list = [0, 1, 2, 3, 4, 5]
    data_file = data_file[data_file['label'].isin(class_labels_list)];  data_file = data_file.reset_index()
    # ============== 

    res_df = pd.DataFrame()
    # res_df.loc[idx, 'model_name']   = fileName
    
    MRN_list = list(data_file.MRN.unique())
    # for idx in range(len(data_file)-1):
    idx = -1        
    for pt_id in MRN_list:
        stacked_ipt_averagemasks = []
        ipt_datafile = data_file[data_file['MRN'] == pt_id]
        exam_dates    = list(ipt_datafile.ExamDate.unique()) 
        idate_label = []
        for idate in exam_dates:
            idx += 1
            res_df.loc[idx, 'MRN']   = pt_id
            res_df.loc[idx, 'exam_dates'] = idate
            ipt_iexamdate_masks = []
            ipt_day_datafile = ipt_datafile[ipt_datafile['ExamDate'] == idate]
            res_df.loc[idx, 'label'] = int(np.unique(ipt_day_datafile['label'])[0])
            idate_label.append(int(np.unique(ipt_day_datafile['label'])[0]))
            res_df.loc[idx, 'de_FileName'] = ", ".join(ipt_day_datafile['de_FileName'].astype(str))
            for img_name in ipt_day_datafile['de_FileName']:
                label = int(ipt_day_datafile[ipt_day_datafile['de_FileName'] == img_name]['label'].values[0])
                
                img_dir = ipt_day_datafile["img_dir"].unique()[0]
                img_dir = "../" + img_dir
                print(f'{idx}: MRN: {pt_id}, label= {label}, Date: {idate}, fName: {img_name}')
                # ------------------------------------------===========================================================
                # print(os.path.join(img_dir, img_name))    
                img  = cv2.imread(os.path.join(img_dir, img_name), 1)[:, :, ::-1]
                img  = cv2.resize(img, (args.img_size,args.img_size))    
                img  = np.float32(img) / 255

                # input_tensor = preprocess_image(img, mean=[0.5, 0.5, 0.5], std=[0.2, 0.2, 0.2])
                input_tensor = preprocess_image(img, mean=f_mu, std=f_sd)
    
                # ================= this part could be commented: it calculates the model's prediction
                # pred_label = get_classification_prediction(model, input_tensor)
                
                # ------------------------------------------===========================================================
                target_category = [label] #[1 for _ in range(len(input_tensor))] # None #[25] 
    
                # Using the with statement ensures the context is freed, and you can
                # recreate different CAM objects in a loop.
                grayscale_cam = get_cam_prediction(args, model, input_tensor)    
                
                binary_gradcam_mask = torch.tensor((grayscale_cam > args.iou_thresh).astype(np.float32))
                ipt_iexamdate_masks.append(binary_gradcam_mask)
            
            # Stack into (N, H, W) tensor
            masks_stack = torch.stack(ipt_iexamdate_masks)
            # Compute mean mask
            ipt_iexamdate_average_mask = masks_stack.mean(dim=0)
            
            stacked_ipt_averagemasks.append(ipt_iexamdate_average_mask)
            
        # -------------------------------------- Save grad-cam images
        saving_dir = os.path.join(args.save_dir_res, foldeName, args.method)
        if not os.path.exists(saving_dir):
            os.makedirs(saving_dir)    
        
        # -------------------------------------- Create figure with 4 subplots in 1 row
        num_masks = len(stacked_ipt_averagemasks)
        print(f'# masks: {num_masks}')
        fig, axes = plt.subplots(1, num_masks, figsize=(4*num_masks, 4))
        
        # -------------------------------------- If there's only 1 mask, axes won't be a list, so wrap it
        if num_masks == 1:
            axes = [axes]
        
        # center_gradcams =[]
        for jj, avg_mask in enumerate(stacked_ipt_averagemasks):
            ax = axes[jj]
            ax.imshow(avg_mask.cpu().numpy(), cmap='gray')
            
            if jj < num_masks - 1:
                iou_value, dice_value = calc_iou_dice(
                                                        stacked_ipt_averagemasks[jj].cpu(),
                                                        stacked_ipt_averagemasks[jj+1].cpu())

                res_df.loc[idx, f'iou_gcam_date_{jj}_{jj+1}']  = iou_value
                res_df.loc[idx, f'dice_gcam_date_{jj}_{jj+1}'] = dice_value

            
            ax.text(10, 20, f'gt={idate_label[jj]}', color='lime', fontsize=14, fontweight='bold')
            # center_gradcams.append(compute_mask_center(avg_mask))
            ax.set_title(f"Average Mask {jj}")
            ax.axis("off")
        
        plt.tight_layout()
        plt.savefig(os.path.join(saving_dir, f'MRN{pt_id}_DMDR_GradCAM.png'), bbox_inches='tight')
        plt.close("all")
    
        # -------------------------------------- mask_tensor is already a tensor
        # if num_masks == 2:
        #     center1 = center_gradcams[0]
        #     center2 = center_gradcams[1]
        
        #     if center1 is not None and center2 is not None:
        #         dy = center1[0] - center2[0]
        #         dx = center1[1] - center2[1]
        #         distance = math.sqrt(dy**2 + dx**2)
        #         print("Distance between centers:", distance)
        #         res_df.loc[idx, 'distance_GradCAM_ONH'] = distance
        #     else:
        #         print("One or both masks are empty; cannot compute distance.")
        #         res_df.loc[idx, 'distance_GradCAM_ONH'] = -100
            
    
    res_df['experiment']        = args.exp
    res_df['cam_iou_threshold'] = args.iou_thresh
    res_df.to_csv(os.path.join(saving_dir, 'DiseaseProgression_'+args.exp+'_'+args.dt_size+'_'+str(args.iou_thresh)+'.csv'), index=False, sep=',')

    
    
    