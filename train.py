import os
import sys
import csv
import cv2
import copy
import time
import torch
#torch.backends.cudnn.benchmark = True
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import torch.nn as nn
import torch.nn.functional as F

from func_utils import utils
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize


def accuracy(predictions, labels):
    # _, preds = torch.max(predictions, dim=1)
    return (torch.tensor(torch.sum(predictions == labels).item())) #/ len(preds)))*100

def update_per_class_accuracy(predictions, labels, correct_per_class, total_per_class):
    for cls in range(correct_per_class.size(0)):
        cls_mask = (labels == cls)
        total_per_class[cls] += cls_mask.sum()
        correct_per_class[cls] += (predictions[cls_mask] == labels[cls_mask]).sum()


def call_load_model(model, model_dir):
    if torch.cuda.is_available(): # and torch.cuda.device_count() > 1
        model = utils.load_model_weights(model, model_dir, map_location='gpu') 
    else:
        model = utils.load_model_weights(model, model_dir, map_location='cpu')
    return model


def train_validation_phase(dataloaders, model, nclasses, model_name, criterion, optimizer, argpars, train_trnsf, test_trnsf, loading_model, best_acc, metrics, plot=False, write_csv=True):
    # [f'train_{m}' for m in metrics.keys()] + [f'val_{m}' for m in metrics.keys()] 
    field_names = ['epoch', 'train_losses', 'val_losses', 'train_accuracies', 'val_accuracies', 'train_macro_auroc', 'val_macro_auroc'] +[f'val_auc_cls{ci}' for ci in range(nclasses)] + ['best_model_epoch_number', 'nEpoch', 'early_stopping', 'batch_size_train', 'lr', 'weight_decay', 'exp', 'dt_size','img_size','CLAHE', 'grayscale', 'GaussianBlur','loss_func', 'opt_solver', 'net_archit', 'repeat_train_data','train_trnsform','test_trnsform', 'auc_thresh_saving']

    with open(argpars.save_dir_res+model_name+'.csv', 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=field_names)
        writer.writeheader()
        
    auc_thresh = argpars.AUC_saving_thresh
    best_acc = 0.0
    best_auc = 0.0
    best_acc_threshold = 0
    best_acc_train = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    unimproved_epochs = 0

    min_epochs = 50

    print('Start training the model!')
    # graph plotting variables
    train_accuracies, val_accuracies = [], []
    train_losses, val_losses = [], []
    best_model_epoch_number = 0

    start_time = time.time()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); print(device)

    if loading_model:
        print('========= In '+argpars.phase+': Loading model: '+ model_name+' =========')
        model = call_load_model(model, argpars.save_dir_modl+model_name)
        # model.load_state_dict(torch.load(argpars.save_dir_modl+model_name))
    
    for epoch in range(argpars.num_epochs):
        print("\nEpoch {}/{}: ".format(epoch+1, argpars.num_epochs), end=""); print('\n')
        
        batch_summary = {a: [] for a in field_names}
        epoch_auroc = 0.0

        # each epoch has a training and validation phase
        for phase in ["train", "val"]:
            all_targets = []
            all_probs = []
            
            # correct_per_class = torch.zeros(nclasses, dtype=torch.long)
            # total_per_class = torch.zeros(nclasses, dtype=torch.long)
            
            # setting model phase
            model.train()
            if phase == "val": model.eval()

            # batch loss and accuracy 
            batch_loss = 0.0
            batch_accuracy = 0
            for classi in range(nclasses):
                per_class_acc  = 0
                
            inputs_size = 0
            i =0
            
            for inputs, targets, _ in dataloaders[phase]:
                i = i +1
                
                # ------------------- moving data to gpu, if available
                if torch.cuda.is_available():
                    inputs, targets = inputs.cuda(), targets.cuda()
                    # plt.imshow(inputs)
                # print(f'target type= {targets.dtype}, min= {targets.min()}, max= {targets.max()}')            # should be torch.int64
                # ------------------- clearning gradients
                optimizer.zero_grad()
                
                # ------------------- track history if only in train
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                                        
                    prob = F.softmax(outputs, dim=1) # Apply softmax to get the class probabilities
                    
                    y_pred = torch.argmax(prob, dim=1) # Get the predicted class by selecting the class with the highest probability
                    y_pred  = y_pred.data.cpu()     
                    
                    all_targets.append(targets.detach().cpu())
                    all_probs.append(prob.detach().cpu())
                # ------------------- backward pass + optimize (only for training phase)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                # ------------------- batch loss and accuracy
                # if phase == 'val': print(f"Running validation batch {i}, loss: {loss.item()}")
                batch_loss += loss.item() * inputs.size(0)
                batch_accuracy += accuracy(y_pred, targets.cpu()) #torch.sum(torch.max(outputs, dim=1)[1] == targets).item()
                # update_per_class_accuracy(y_pred, targets.cpu(), correct_per_class, total_per_class)

                inputs_size += inputs.size(0)
            # ------------------- epoch loss and accuracy
            epoch_loss = batch_loss/inputs_size
            epoch_accuracy = batch_accuracy.double()/inputs_size
            print(f"{phase} loss: {epoch_loss:.3f} acc: {epoch_accuracy:.3f}. ", end=""); print(' ')
            # -------------------- auc calculation per class         
            # Stack all batches
            all_targets_tensor = torch.cat(all_targets)  # shape [N]
            all_probs_tensor = torch.cat(all_probs)      # shape [N, num_classes]
            
            # Binarize labels
            y_true_bin = label_binarize(all_targets_tensor.numpy(), classes=np.arange(nclasses))  # shape [N, C]
            y_prob = all_probs_tensor.numpy()  # shape [N, C]
            
            epoch_per_class_auroc = []
            for i in range(nclasses):
                if y_true_bin[:, i].sum() == 0:
                    epoch_per_class_auroc.append(np.nan)
                else:
                    try:
                        auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
                        epoch_per_class_auroc.append(auc)
                    except ValueError:
                        epoch_per_class_auroc.append(np.nan)

            epoch_per_class_auroc = np.array(epoch_per_class_auroc)  # shape [num_classes]              
            # -------------------- auc calculation across all classes
            try:
                epoch_auroc = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
            except ValueError:
                epoch_auroc = np.nan
            # --------------------
            print(f"{phase} loss: {epoch_loss:.3f} auc: {epoch_auroc:.3f}. ", end=""); print(' ')
            
            batch_summary['epoch']                = epoch
            batch_summary[f'{phase}_losses']      = epoch_loss 
            batch_summary[f'{phase}_accuracies']  = epoch_accuracy.item() 
            batch_summary[f'{phase}_macro_auroc'] = epoch_auroc
            
            if phase == "val":
                # epoch_per_class_accuracy = (correct_per_class.float() / total_per_class.clamp(min=1).float()) * 100
                # epoch_per_class_accuracy = torch.full((nclasses,), float('nan')) # ===> make sures to insert nan if a class is not present in a batch, to not get 0 aaucrayc from that

                # nonzero_mask = total_per_class > 0
                # epoch_per_class_accuracy[nonzero_mask] = (correct_per_class[nonzero_mask].float() / total_per_class[nonzero_mask].float()) * 100
 
                # for cls_idx, acc in enumerate(epoch_per_class_accuracy):
                #     batch_summary[f'{phase}_acc_cls{cls_idx}'] = acc.item()
                    
                for cls_idx, auc in enumerate(epoch_per_class_auroc):
                    batch_summary[f'{phase}_auc_cls{cls_idx}'] = auc#.item()

            # model checkpoint. mointoring best accuracy
            if phase == "val" and epoch_accuracy >= best_acc:
            # if phase == "val" and np.all(epoch_per_class_auroc[~np.isnan(epoch_per_class_auroc)] > auc_thresh): # torch.all(epoch_per_class_auroc > auc_thresh)
            
            # if phase == "val" and epoch_auroc >= best_auc and np.all(epoch_per_class_auroc[~np.isnan(epoch_per_class_auroc)] > auc_thresh): # torch.all(epoch_per_class_auroc > auc_thresh)
                print(f" *----------------> saving model. Per class AUC= {epoch_per_class_auroc}")
                # best_auc                = epoch_auroc
                best_acc                = epoch_accuracy
                best_loss               = epoch_loss
                best_model_epoch_number = epoch
                best_model_wts          = copy.deepcopy(model)
                unimproved_epochs       = 0
                
                utils.save_model(best_model_wts, argpars.save_dir_modl+model_name)

            elif phase == "val" and not (epoch_accuracy > best_acc) and (epoch > min_epochs):
            # elif phase == "val" and not (epoch_auroc >= best_auc) or not (np.all(epoch_per_class_auroc[~np.isnan(epoch_per_class_auroc)] > auc_thresh)) and (epoch > min_epochs): #torch.all(epoch_per_class_auroc > auc_thresh)
                unimproved_epochs += 1
            
            
        for field in field_names[5+nclasses:]:
            batch_summary[field] = np.mean(batch_summary[field])      
        
        # Writing train results to csv file
        if(write_csv): 
            batch_summary['best_model_epoch_number'] = best_model_epoch_number

            batch_summary['nEpoch'] = argpars.num_epochs
            batch_summary['early_stopping'] = argpars.early_stopping
            batch_summary['batch_size_train'] = argpars.batch_size_train
            batch_summary['lr']= argpars.lr
            batch_summary['weight_decay'] = argpars.weight_decay
            batch_summary['exp'] = argpars.exp
            batch_summary['dt_size'] = argpars.dt_size            
            batch_summary['img_size'] = argpars.img_size
            batch_summary['CLAHE'] = argpars.CLAHE
            batch_summary['grayscale'] = argpars.grayScale
            batch_summary['GaussianBlur'] = argpars.gaussianBlur
            batch_summary['loss_func'] = 'Focal' #'CrossEntropy'
            batch_summary['opt_solver'] = 'Adam'
            batch_summary['net_archit'] = argpars.net_archit
            batch_summary['train_trnsform'] = train_trnsf
            batch_summary['test_trnsform'] = test_trnsf
            batch_summary['auc_thresh_saving'] = auc_thresh
            
            # results.to_csv(argpars.save_dir_res+model_name+'.csv', sep=',', index=False)

        if epoch % 2 == 0:
            with open(argpars.save_dir_res+model_name+'.csv', 'a', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=field_names)
                writer.writerow(batch_summary)

        # early stopping
        if(unimproved_epochs >= argpars.early_stopping and epoch > min_epochs):  
            print(f"\nEarly stopping. val loss not improved for {argpars.early_stopping} epochs")
            return 0
        # unimproved_epochs += 1
        print('unimproved_epochs= ', unimproved_epochs)

    # print(f"Time taken: {time.time() - start_time:.3f} seconds")
    print(f"Val: loss: {best_loss:.3f} ac=uc: {best_auc:.3f}.")
    

    with open(argpars.save_dir_res+model_name+'.csv', 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=field_names)
        writer.writerow(batch_summary)
    utils.save_model(best_model_wts, argpars.save_dir_modl+model_name)
    


