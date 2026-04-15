#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 22 08:23:56 2024

@author: homai
"""


import os
import sys
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import WeightedRandomSampler

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

class CustomDataset(Dataset):
    def __init__(self, img_siz, file: str, transf = None):
        self.img_siz   = img_siz
        self.file      = file
        self.transf    = transf
        
    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        label = self.file.loc[idx, 'label']
        img_path = os.path.join(self.file.loc[idx, 'img_dir'], self.file.loc[idx, 'de_FileName'])   
        img = Image.open(img_path).convert('RGB') # .convert('L')
        # if self.img_siz != 224:
            
        img = img.resize((self.img_siz, self.img_siz)) 
        if self.transf:
            img = self.transf(img)
        return img, label, self.file.loc[idx, 'de_FileName']


def get_mean_sd_to_normalize_fundus(data_file_path, args):
    # Define a transform for Fundus data
    in_channels = 1 if args.grayScale else 3
    transform_fundus = transforms.Compose([
                                            transforms.Resize((args.img_size,args.img_size)),
                                            transforms.ToTensor(),
                                          ])

    Fun_dataset = CustomDataset(img_siz=args.img_size, file= data_file_path, transf= transform_fundus)  
    dataloader  = torch.utils.data.DataLoader(dataset=Fun_dataset, batch_size=32, num_workers=0)
    
    mean = torch.zeros(in_channels)
    sd = torch.zeros(in_channels)
    total_samples = 0
    
    for batch in dataloader:
        data, _, _ = batch
        batch_samples = data.size(0)
        data = data.view(batch_samples, in_channels, -1)
        mean += data.mean(2).sum(0)
        sd += data.std(2).sum(0)
        total_samples += batch_samples
    
    mean /= total_samples
    sd /= total_samples
    
    print(f'Mean of fundus data= {mean}, and SD= {sd}')
    # Mean of fundus data= tensor([0.5631, 0.3653, 0.2102]), and SD= tensor([0.1670, 0.1395, 0.0856])
    return mean, sd


def augmentation(path, args):
    df = pd.read_csv(path)
    # =====================================
    # print('================>>>>> WE ARE RUNNING 2 CLASS CLASSIFICATION BETWEEN GLS AND DM <<<<<================')
    # df = df[df['label'] != 2]; df = df.reset_index()
    # =====================================
    mu, sd   = get_mean_sd_to_normalize_fundus(df, args) 
    
    img_trnsf_train = transforms.Compose([])    

    if args.hflip:
        img_trnsf_train.transforms.append(transforms.RandomHorizontalFlip())
    if args.colorjit:
        img_trnsf_train.transforms.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0, hue=0))
        
    img_trnsf_train.transforms.append(transforms.RandomAffine(degrees=(args.rot,args.rot), translate=(args.trn, args.trn)))
    img_trnsf_train.transforms.append(transforms.ToTensor())
    img_trnsf_train.transforms.append(transforms.Normalize(mu, sd))
    # ====== 
    img_trnsf_test  = transforms.Compose([
                                           transforms.Resize((args.img_size,args.img_size)),
                                           transforms.ToTensor(),
                                           # transforms.Normalize(mu, sd)
                                         ])
    return img_trnsf_train, img_trnsf_test


def fundus_dataset(args, train_trnsf, test_trnsf, only_class_weights):
    path = '../dataset/'
    
    undiag_dm_pts  = pd.read_csv(os.path.join(path, 'undiagnosed_DM_inNoDMCohort.csv'))
    
    print(f'{args.dt_size} data is being used')
    datafile_train = pd.read_csv(os.path.join(path, f'train_annotations_{args.dt_size}.csv'))
    datafile_val   = pd.read_csv(os.path.join(path, f'val_annotations_{args.dt_size}.csv'))
    datafile_test  = pd.read_csv(os.path.join(path, f'test_annotations_{args.dt_size}.csv')) 

    # =====================================
    datafile_train = datafile_train[~datafile_train['MRN'].isin(undiag_dm_pts['MRN'])]
    datafile_val   = datafile_val[~datafile_val['MRN'].isin(undiag_dm_pts['MRN'])]
    datafile_test  = datafile_test[~datafile_test['MRN'].isin(undiag_dm_pts['MRN'])]            

    # =====================================    
    # if args.exp == 'GLS_DM':
    #     class_labels_list = [0, 1]
    # elif args.exp == 'DM_DR':
    #     class_labels_list = [1, 2]
    # elif args.exp == 'GLS_DM_DR':
    #     class_labels_list = [0, 1, 2]
    if args.exp == 'GLS_DM_mildDR':
        class_labels_list = [0, 1, 2]
    elif args.exp == 'DM_DR4':
        class_labels_list = [1, 2, 3, 4, 5]
    elif args.exp == 'GLS_DM_DR4' or args.exp == 'GLS_DM_mildDR_RDR':
        class_labels_list = [0, 1, 2, 3, 4, 5]   
        
    print(f'=======>>>>> WE ARE RUNNING {len(class_labels_list)} CLASS CLASSIFICATION BETWEEN {args.exp} classes! <<<<<========')
    datafile_train = datafile_train[datafile_train['label'].isin(class_labels_list)];  datafile_train = datafile_train.reset_index()
    datafile_val   = datafile_val[datafile_val['label'].isin(class_labels_list)];      datafile_val = datafile_val.reset_index()
    datafile_test  = datafile_test[datafile_test['label'].isin(class_labels_list)];    datafile_test = datafile_test.reset_index()    
    # =====================================
    if args.exp == 'DM_DR':
        datafile_train['label'] = datafile_train['label'].replace({1: 0, 2: 1})
        datafile_val['label']   = datafile_val['label'].replace({1: 0, 2: 1})        
        datafile_test['label']  = datafile_test['label'].replace({1: 0, 2: 1})   
    elif args.exp == 'GLS_DM_mildDR_RDR':
        datafile_train['label'] = datafile_train['label'].replace({4: 3, 5: 3})
        datafile_val['label']   = datafile_val['label'].replace({4: 3, 5: 3})        
        datafile_test['label']  = datafile_test['label'].replace({4: 3, 5: 3})   
              
    print(datafile_train.label.unique())
   # =====================================
    for aclass in class_labels_list:
        print(f'{aclass}-class: ', len(datafile_train[datafile_train['label']==aclass]))
        
    # =====================================
    dataset_train  = CustomDataset(img_siz=args.img_size, file= datafile_train, transf= train_trnsf)  
    dataset_val    = CustomDataset(img_siz=args.img_size, file= datafile_val,  transf= test_trnsf)
    dataset_test   = CustomDataset(img_siz=args.img_size, file= datafile_test,  transf= test_trnsf) 
    
    # ====================================== Weight the loss due to data imbalance
    labels = dataset_train.file['label'].values
    
    # Count how many samples per class
    class_sample_counts = np.bincount(labels)
    class_weights = 1. / class_sample_counts
    print(class_sample_counts)
    
    # Assign weight to each sample
    sample_weights = class_weights[labels]
    if only_class_weights:
        return sample_weights
    
    
    # Create the sampler
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    # ======================================    
    train_loader   = torch.utils.data.DataLoader(dataset=dataset_train, batch_size=args.batch_size_train, sampler=sampler, drop_last= True, num_workers=0) # shuffle=True,  
    vall_oader     = torch.utils.data.DataLoader(dataset=dataset_val,  batch_size=300, shuffle=False, num_workers=0)
    testl_oader    = torch.utils.data.DataLoader(dataset=dataset_test,  batch_size=500, shuffle=False, num_workers=0)
    
    print(f'Train dataset length = {len(train_loader.dataset)}')
    print(f'Val dataset length = {len(vall_oader.dataset)}')
    print(f'Test dataset length = {len(testl_oader.dataset)}')
    return {'train': train_loader, 'val': vall_oader, 'test': testl_oader}


def fundus_external_val_dataset(instance, args):
    path  = '../dataset'
    
    if instance == 'AMD':
        fname = f'AMD_metadata_IODA-viewer_exist_on_IODA_labeled_cleaned.csv'
    elif instance == 'MESSIDOR-2':
        fname = f'Messidor2_annotations.csv'
    elif instance == 'IDRiD':
        fname = f'IDRID_annotations.csv'
    elif instance == 'Kaggle':
        fname = f'Kaggle_annotations.csv'        
    
    datafile_test = pd.read_csv(os.path.join(path, fname))
    
    _, test_trnsf = augmentation(os.path.join(path, fname), args)
    print(test_trnsf)
    
    dataset    = CustomDataset(img_siz=args.img_size, file= datafile_test, transf= test_trnsf) 
    dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=100, shuffle=False, num_workers=0)
    return {'external_inference': dataloader}


def fundus_test_dataset(args):
    path  = '../dataset'
    fname = f'test_annotations_{args.dt_size}.csv'
    
    datafile_test = pd.read_csv(os.path.join(path, fname))
    
    _, test_trnsf = augmentation(os.path.join(path, fname), args)
    print(test_trnsf)
    
    dataset    = CustomDataset(img_siz=args.img_size, file= datafile_test, transf= test_trnsf) 
    dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=100, shuffle=False, num_workers=0)
    return {'test': dataloader}



class CustomDataset_segmnt(Dataset):
    def __init__(self, img_siz, grayscale, model, file: str, transf = None):
        self.img_siz   = img_siz
        self.file      = file
        self.transf    = transf
        self.grayscale = grayscale
        self.model     = model
        
    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        label = self.file.loc[idx, 'label']
        img_path = os.path.join(self.file.loc[idx, 'img_dir'], self.file.loc[idx, 'de_FileName'])   
        if self.grayscale and self.model=='UNet': # using greenChannel    
            img = Image.open(img_path).convert('RGB') 
            img_arr = np.array(img)   
            img_arr = img_arr[:,:,1]
            img = Image.fromarray(img_arr) # Took the greenchannel only from a RGB image

        elif self.grayscale and self.model=='deeplabv3_ResNet50': # using greenChannel
            img = Image.open(img_path).convert('L') 

        else:
            img = Image.open(img_path).convert('RGB') 

        img = img.resize((self.img_siz, self.img_siz)) 
    
        if self.transf:
            img = self.transf(img)
            
        return img, idx
    

def fundus_img_quality_check_dataset(args):
    path  = '../dataset'
    fname = f'ztrain_val_test_annotations_{args.dt_size}.csv'
    
    datafile_test = pd.read_csv(os.path.join(path, fname))
    
    _, test_trnsf = augmentation(os.path.join(path, fname), args)
    print(test_trnsf)
    
    print(f'Img size= {args.img_size}, gray scale= {args.grayScale}')
    dataset    = CustomDataset_segmnt(img_siz=args.img_size, grayscale= args.grayScale, model= args.seg_net_archit, file= datafile_test, transf= test_trnsf) 
    dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=100, shuffle=False, num_workers=0)
    return {'segmentation': dataloader}


class CustomDatasetMaskBlur(Dataset):   
    def __init__(self, img_siz, file: str, mask_name: str, blur_level:str, transf = None):
        self.img_siz    = img_siz
        self.file       = file
        self.mask_name  = mask_name
        self.transf     = transf
        self.blur_level = blur_level
        
    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        label = self.file.loc[idx, 'label']
        img_path = os.path.join(self.file.loc[idx, 'img_dir'], self.file.loc[idx, 'de_FileName'])   
        img = Image.open(img_path).convert('RGB') # .convert('L')
        
        if self.mask_name == 'ONH':
            msk_path = os.path.join('../dataset/ONH_mask', self.file.loc[idx, 'de_FileName'])
            mask = Image.open(msk_path).convert('L')    # single‐channel mask
        elif self.mask_name == 'Vessel':
            msk_path = os.path.join('../dataset/Vessel_mask', self.file.loc[idx, 'de_FileName'])
            mask = Image.open(msk_path).convert('L')    # single‐channel mask
        # elif self.mask_name == 'allButONHVessel':
        #     ONH_msk_path  = os.path.join('../dataset/ONH_mask', self.file.loc[idx, 'de_FileName'])
        #     Vess_msk_path = os.path.join('../dataset/Vessel_mask', self.file.loc[idx, 'de_FileName'])
            
        #     ONH_msk  = Image.open(ONH_msk_path).convert('L')
        #     Vess_msk = Image.open(Vess_msk_path).convert('L')
            
        #     onh_np  = np.array(ONH_msk)
        #     vess_np = np.array(Vess_msk)
            
        #     # Ensure binary masks
        #     onh_bin  = (onh_np > 127).astype(np.uint8)
        #     vess_bin = (vess_np > 127).astype(np.uint8)
            
        #     # Combine ONH and vessel
        #     combined_mask = (onh_bin | vess_bin).astype(np.uint8)
            
        #     # Invert: 1 everywhere except ONH+vessel
        #     inverted_mask = (1 - combined_mask).astype(np.uint8)
            
        #     mask = Image.fromarray(inverted_mask * 255)  # back to 0-255 scale                
        elif self.mask_name == 'uniform':
            # Full-image perturbation: mask = all ones (255)
            # Match the *original* image size; you'll resize later for consistency
            w, h = img.size
            mask = Image.new('L', (w, h), 255)
        else:
            ONH_msk_path  = os.path.join('../dataset/ONH_mask', self.file.loc[idx, 'de_FileName'])
            Vess_msk_path = os.path.join('../dataset/Vessel_mask', self.file.loc[idx, 'de_FileName'])
            
            ONH_msk  = Image.open(ONH_msk_path).convert('L')    # single‐channel mask
            Vess_msk = Image.open(Vess_msk_path).convert('L')    # single‐channel mask
           
            onh_np  = np.array(ONH_msk)
            vess_np = np.array(Vess_msk)
            
            # Ensure binary: threshold to get 0 or 1
            onh_bin  = (onh_np > 127).astype(np.uint8)
            vess_bin = (vess_np > 127).astype(np.uint8)
            
            # Combine with logical AND
            combined_mask = (onh_bin | vess_bin).astype(np.uint8)
            
            # Optional: Convert back to PIL image
            mask = Image.fromarray(combined_mask * 255)  # scale to 0-255 for viewing/saving
    
        img = img.resize((self.img_siz, self.img_siz)) 
        mask = mask.resize((self.img_siz, self.img_siz)) 
        
        # img = apply_gaussian_blur(img, mask, self.blur_level)
        
        img = apply_gaussian_noise(img, mask, self.blur_level)
        
        if self.transf:
            img = self.transf(img)
        return img, label, self.file.loc[idx, 'de_FileName']



def apply_gaussian_blur(img, mask, blur_level):
    mask_np = np.array(mask)
    # Threshold the mask to be binary (0 or 1)
    mask_bin = (mask_np > 127).astype(np.uint8)
    mask_3ch = np.repeat(mask_bin[:, :, np.newaxis], 3, axis=2)

    # Apply Gaussian blur to the image
    if blur_level == 'low':
        img_np = np.array(img)
        blurred_img = cv2.GaussianBlur(img_np, (9, 9), 0)

        blended  = np.where(mask_3ch == 1, blurred_img, img_np).astype(np.uint8)
        img = Image.fromarray(blended)
    elif blur_level == 'medium':
        img_np = np.array(img)
        blurred_img = cv2.GaussianBlur(img_np, (27, 27), 0)

        blended  = np.where(mask_3ch == 1, blurred_img, img_np).astype(np.uint8)
        img = Image.fromarray(blended)
    elif blur_level == 'high':
        img_np = np.array(img)
        blurred_img = cv2.GaussianBlur(img_np, (81, 81), 0)

        blended  = np.where(mask_3ch == 1, blurred_img, img_np).astype(np.uint8)
        img = Image.fromarray(blended)
    else:
        pass
    return img


def apply_gaussian_noise(img, mask, blur_level):
    mask_np = np.array(mask)
    # Threshold the mask to be binary (0 or 1)
    mask_bin = (mask_np > 127).astype(np.uint8)
    mask_3ch = np.repeat(mask_bin[:, :, np.newaxis], 3, axis=2)
    
    if blur_level == 'low': 
        mean=0; std=25
        img_np = np.array(img)
        noise = np.random.normal(mean, std, img_np.shape).astype(np.float32)
        mask_3ch = np.repeat(mask_bin[:, :, np.newaxis], 3, axis=2)
        noisy_img = img_np.astype(np.float32)
        noisy_img = np.where(mask_3ch == 1, noisy_img + noise, noisy_img)
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
    elif blur_level == 'medium':
        mean=30; std=50
        img_np = np.array(img)
        noise = np.random.normal(mean, std, img_np.shape).astype(np.float32)
        mask_3ch = np.repeat(mask_bin[:, :, np.newaxis], 3, axis=2)
        noisy_img = img_np.astype(np.float32)
        noisy_img = np.where(mask_3ch == 1, noisy_img + noise, noisy_img)
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
    elif blur_level == 'high':
        mean=60; std=100
        img_np = np.array(img)
        noise = np.random.normal(mean, std, img_np.shape).astype(np.float32)
        mask_3ch = np.repeat(mask_bin[:, :, np.newaxis], 3, axis=2)
        noisy_img = img_np.astype(np.float32)
        noisy_img = np.where(mask_3ch == 1, noisy_img + noise, noisy_img)
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)        
    else:
        noisy_img = img
    noisy_img = Image.fromarray(noisy_img)
    return noisy_img


def fundus_blurred_mask_image(args, mask_name, blur_level):
    path  = '../dataset'
    fname = f'test_annotations_{args.dt_size}.csv'
    
    datafile_test = pd.read_csv(os.path.join(path, fname))
    
    if args.exp == 'GLS_DM_mildDR':
        class_labels_list = [0, 1, 2]
    elif args.exp == 'DM_DR4':
        class_labels_list = [1, 2, 3, 4, 5]
    elif args.exp == 'GLS_DM_DR4' or args.exp == 'GLS_DM_mildDR_RDR':
        class_labels_list = [0, 1, 2, 3, 4, 5]
    
    
    datafile_test  = datafile_test[datafile_test['label'].isin(class_labels_list)];  
    datafile_test = datafile_test.reset_index()  
    
    if args.exp == 'GLS_DM_mildDR_RDR':
        datafile_test['label']  = datafile_test['label'].replace({4: 3, 5: 3})   
              
    _, test_trnsf = augmentation(os.path.join(path, f'ztrain_val_test_annotations_{args.dt_size}.csv'), args)
    print(test_trnsf)
    
    print(f'Img size= {args.img_size}')
    dataset    = CustomDatasetMaskBlur(img_siz=args.img_size, file= datafile_test, mask_name= mask_name, blur_level= blur_level, transf= test_trnsf) 
    dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=200, shuffle=False, num_workers=0)
    return {'test_blurry_images': dataloader}

