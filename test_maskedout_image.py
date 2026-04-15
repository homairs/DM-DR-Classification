#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 13:53:05 2025

@author: hrashi4
"""

import os
import sys
import csv
import cv2
import copy
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

from func_utils import utils
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve
# from func_utils.performance_funcs import*


def accuracy(predictions, labels):
    # _, preds = torch.max(predictions, dim=1)
    return (torch.tensor(torch.sum(predictions == labels).item())) #/ len(preds)))*100


def test_maskedImage(argpars, dataloaders, model, model_name_dir, fileName, criterion, n_classes, mask_name, how_blurry, metrics, write_csv=False):

    print(' '); print('--------- Testing phase ---------'); print('='*60); 
    phase = argpars.phase
    print(phase)
    
    # Loading trained model 
    model_dir = model_name_dir
    # model = _cuda_enabled(model, model_name_dir)

    if torch.cuda.is_available(): # and torch.cuda.device_count() > 1
        model = utils.load_model_weights(model, model_name_dir, map_location='gpu') 
    else:
        model = utils.load_model_weights(model, model_name_dir, map_location='cpu')

    print('loaded the model!')
    model.eval()

    # batch loss and accuracy 
    batch_loss = 0.0
    batch_wighted_ncorrect = 0
    inputs_size = 0
    counter = 0 
    
    field_names = [f'{phase}_losses', f'{phase}_accuracies'] + [f'{phase}_{m}' for m in metrics.keys()]
    batch_summary = {a: [] for a in field_names}
    
    result = pd.DataFrame()
    out_res = []
    
    outFileName = fileName
    nn= 3; saved=0
    with open(os.path.join(argpars.save_dir_res,outFileName.replace('.pth',f'_test_blurred_{mask_name}_{how_blurry}.csv')), 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=field_names)
        writer.writeheader()
    
    with torch.no_grad():
        for inputs, targets, img_fName in dataloaders[phase]:
            counter = counter + 1
            # ------------------- moving data to gpu, if available
            if torch.cuda.is_available():
                inputs, targets = inputs.cuda(), targets.cuda()                
            
            if saved < nn:
                fig, axes = plt.subplots(1, 3, figsize=(4, 12));   # wider layout for horizontal strip
                to_pil = ToPILImage()
                
                for i in range(nn):
                    print(f'Saving {i}/{nn} images to check the blurred image!')
                    lag = 139
                    img_tensor = inputs[i + lag].cpu()  # C×H×W
                    pil_img = to_pil(img_tensor)
                    print(f'Image {i}: {img_fName[i+lag]}')
                    axes[i].imshow(pil_img)
                    axes[i].axis('off')
                
            #         ## out_path = os.path.join(argpars.save_dir_res, fname)
            #         ## pil_img.save(out_path)
                    
                    saved += 1
                    if saved >= nn:
                        break
                
                plt.tight_layout()
                out_path = os.path.join(argpars.save_dir_res, f"{argpars.exp}_{phase}_{mask_name}_{how_blurry}.png")
                plt.savefig(out_path, dpi=300, bbox_inches='tight')
                plt.close()
            
                sys.exit()
            
            outputs = model(inputs)
            # print("target min/max:", targets.min().item(), targets.max().item())
            # print("model output shape:", outputs.shape)

            loss = criterion(outputs, targets)

            prob    = F.softmax(outputs, dim=1) # Apply softmax to get the class probabilities
            y_pred  = torch.argmax(prob, dim=1) # Get the predicted class by selecting the class with the highest probability
            y_pred  = y_pred.data.cpu()   
            
            out_res.append([targets.cpu(), y_pred, prob.cpu().tolist(), img_fName])
            # out_res.append([targets, y_pred, img_fName])
            
            # result['prob_col1'] = prob[:,0].cpu().numpy()
            # result['prob_col2'] = prob[:,1].cpu().numpy()
            # result['prediction'] = y_pred.numpy()
            # result['target'] = targets.cpu().numpy()
            # ------------------- batch loss and accuracy
            batch_loss += loss.item() * inputs.size(0)                   
            batch_wighted_ncorrect += accuracy(y_pred, targets.cpu())  #torch.sum(torch.max(outputs, dim=1)[1] == targets).item()            
            
            print(counter, ': out of ', inputs.size(0), ' images! => batch acc = ', accuracy(y_pred, targets.cpu()).item()/inputs.size(0))
            inputs_size += inputs.size(0)
                    
            for name, metric in metrics.items():
                labls = np.unique(targets.data.cpu().numpy())
                if name == 'accuracy_py':
                    batch_summary[f'{phase}_{name}'].append(metric(targets.data.cpu().numpy(), y_pred.data.cpu().numpy()))             
                if (name == 'sensitivity' or name == 'precision' or name == 'f1_score'):
                    batch_summary[f'{phase}_{name}'].append(metric(targets.data.cpu().numpy(), y_pred.data.cpu().numpy(), average="macro"))
                if name == 'auroc':
                    batch_summary[f'{phase}_{name}'].append(metric(targets.data.cpu().numpy(), prob.data.cpu().numpy(), average="macro", multi_class="ovr"))
                    
    # ------------------- epoch loss and accuracy
    test_loss = float(batch_loss/inputs_size)
    test_acc = float(batch_wighted_ncorrect.double()/inputs_size)
    
    batch_summary[f'{phase}_losses'] = test_loss 
    batch_summary[f'{phase}_accuracies'] = test_acc
    
    
    # with open(os.path.join(argpars.save_dir_res,outFileName.replace('.pth',f'_test_perimg.csv')), mode='w', newline='') as file:
    #     writer = csv.writer(file)

    #     writer.writerow(['label', 'pred', 'de_FileName'])
    #     # Iterate over each tuple in the list
    #     for targets, y_pred, img_fName in out_res:
    #         # Ensure both lists are of the same length
    #         length = min(len(targets), len(y_pred), len(img_fName))

    #         # Write each pair of elements to the CSV file
    #         for i in range(length):
    #             writer.writerow([targets[i].item(), y_pred[i].item(), img_fName[i]])
    
    with open(os.path.join(argpars.save_dir_res,outFileName.replace('.pth',f'_test_blurred_{mask_name}_{how_blurry}_perimg.csv')), mode='w', newline='') as file:
        writer = csv.writer(file)
    
        # Determine number of classes dynamically
        num_classes = len(out_res[0][2][0])  # Get number of classes from first sample probabilities
    
        # Create dynamic CSV header
        header = ['label', 'pred'] + [f'prob_class_{i}' for i in range(num_classes)] + ['de_FileName', 'exp', 'dt_size'] 
        writer.writerow(header)
    
        # Iterate over stored results
        for targets, y_pred, probs, img_fName in out_res:
            for i in range(len(targets)):
                row = [targets[i].item(), y_pred[i].item()] + probs[i] + [img_fName[i], argpars.exp, argpars.dt_size]
                writer.writerow(row)
    
    
    for field in field_names[2:]:
        batch_summary[field] = np.mean(batch_summary[field])
    
    print(batch_summary)
    print("Test: loss: {:.3f} acc: {:.3f}.".format(test_loss, test_acc))

    # result.to_csv(os.path.join(argpars.save_dir_res,outFileName+'_for_CI_calculation_cleanTest.csv'), sep=',', index=False)
    with open(os.path.join(argpars.save_dir_res,outFileName.replace('.pth',f'_test_blurred_{mask_name}_{how_blurry}.csv')), 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=field_names)
        writer.writerow(batch_summary)




        