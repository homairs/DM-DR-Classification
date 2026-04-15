#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 10 15:50:40 2025

@author: homai

Updated to use Integrated Gradients for class-specific attributions and ensure consistent device handling
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import argparse
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torchvision import models
from captum.attr import IntegratedGradients
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

from model import *
import warnings; warnings.filterwarnings("ignore")
from fundus_data import *
from networks import *


def str_to_class(name: str):
    return getattr(sys.modules[__name__], name)


def calc_iou_dice(tensor1: torch.Tensor, tensor2: torch.Tensor) -> float:
    array1 = tensor1.numpy()
    array2 = tensor2.numpy()
    intersection = np.logical_and(array1, array2).sum()
    union = np.logical_or(array1, array2).sum()
    iou = intersection / union if union != 0 else 0
    dice = 2 * intersection / union if union != 0 else 0
    return iou, dice


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-cuda', action='store_true', default=False,
                        help='Use NVIDIA GPU acceleration')
    parser.add_argument("--archit", dest="archit", type=str, default='resnet50',
                        choices=['resnet18','resnet50','resnet101','densenet121'])
    parser.add_argument("--exp", dest="exp", type=str,
                        choices=['GLS_DM','DM_DR','GLS_DM_DR','GLS_DM_mildDR','GLS_DM_DR4'],
                        default='GLS_DM_mildDR', help='Classification experiment')
    parser.add_argument("--dt_size", dest="dt_size", type=str,
                        choices=['all','filtered'], default='all',
                        help='The size of data')
    parser.add_argument("--save_dir_modl", dest="save_dir_modl", type=str,
                        default='../../prediction/models/')
    parser.add_argument("--save_dir_res", dest="save_dir_res", type=str,
                        default='../../prediction/results/')
    parser.add_argument("--image_resize", dest="img_size", type=int, default=224)
    args = parser.parse_args()
    return args


def call_load_model(model, mdir, fileName):
    model_path = os.path.join(mdir, fileName + ".pth")
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    return model


if __name__ == '__main__':
    args = get_args()
    # Determine device
    use_cuda = torch.cuda.is_available() and args.use_cuda
    device = torch.device('cuda' if use_cuda else 'cpu')
    print(f"Using {'GPU' if use_cuda else 'CPU'} ({device})!")

    # Determine number of classes
    if args.exp in ['GLS_DM','DM_DR']:
        num_classes = 2
    elif args.exp in ['GLS_DM_DR','GLS_DM_mildDR']:
        num_classes = 3
    else:
        num_classes = 6

    # Initialize model
    net_archit = str_to_class(args.archit)
    model = net_archit(in_channels=3, out_features=num_classes)
    model = call_load_model(model, args.save_dir_modl, input("Enter model name (without .pth): "))
    model.to(device)
    model.eval()

    # Prepare data
    csv_path = f'../../dataset/test_annotations_{args.dt_size}_correct_predictions.csv'
    data_file = pd.read_csv(csv_path)
    f_mu, f_sd = get_mean_sd_to_normalize_fundus(
        f'../../dataset/ztrain_val_test_annotations_{args.dt_size}.csv', args.img_size)
    if args.exp == 'GLS_DM_mildDR':
        class_labels_list = [0,1,2]
    elif args.exp == 'GLS_DM_DR4':
        class_labels_list = [0,1,2,3,4,5]
    else:
        class_labels_list = list(range(num_classes))
    data_file = data_file[data_file['label'].isin(class_labels_list)].reset_index()

    # Setup Integrated Gradients
    ig = IntegratedGradients(model)

    # Create output directory
    foldeName = input("Insert save folder (with '/'): ")
    ig_dir = os.path.join(args.save_dir_res, foldeName, 'integrated_gradients')
    os.makedirs(ig_dir, exist_ok=True)

    # Loop through test images
    for idx, row in data_file.iterrows():
        img_name = row['de_FileName']
        label = int(row['label'])
        img_path = os.path.join('..', row['img_dir'], img_name)
        print(f"Processing {idx}: {img_name}, label={label}")

        # Load and preprocess
        img = cv2.imread(img_path)[:, :, ::-1]
        img_resized = cv2.resize(img, (args.img_size, args.img_size))
        img_norm = np.float32(img_resized) / 255.0
        input_tensor = preprocess_image(img_norm, mean=f_mu, std=f_sd).to(device)

        # Integrated Gradients attribution
        baseline = torch.zeros_like(input_tensor).to(device)
        attributions = ig.attribute(
            input_tensor,
            baselines=baseline,
            target=label,
            n_steps=50
        )
        # Aggregate across channels and normalize
        # attr = attributions[0].permute(1,2,0).cpu().detach().numpy()
        # attr = np.sum(np.abs(attr), axis=-1)
        # attr = (attr - attr.min()) / (attr.max() - attr.min() + 1e-8)
        
        # ensure mask is 2-D: attributions[0] is (3,H,W)
        mask = attributions[0].cpu().detach().numpy()        # (3, H, W)
        mask = np.abs(mask).sum(axis=0)                     # → (H, W)
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

        # Overlay on image
        # ig_overlay = show_cam_on_image(img_norm, attr)
        
        # now mask is (H, W) and will broadcast correctly
        ig_overlay = show_cam_on_image(img_norm, mask)
        ig_bgr = cv2.cvtColor(ig_overlay, cv2.COLOR_RGB2BGR)

        # Save figure (Original + IG side-by-side)
        fig, ax = plt.subplots(1,2, figsize=(6,3))
        ax[0].imshow(img_resized)
        ax[0].set_title('Original')
        ax[0].axis('off')
        ax[1].imshow(cv2.cvtColor(ig_bgr, cv2.COLOR_BGR2RGB))
        ax[1].set_title('Integrated Gradients')
        ax[1].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(ig_dir, img_name), bbox_inches='tight')
        plt.close()

    print('Integrated Gradients maps saved to', ig_dir)
