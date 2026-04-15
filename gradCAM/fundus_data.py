#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 11 11:45:33 2024

@author: homai
"""


import os
import sys
import pandas as pd
from PIL import Image, ImageFile, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

class CustomDataset(Dataset):
    def __init__(self, img_siz, file: str, transform = None):
        self.img_siz   = img_siz
        self.file      = file
        self.transform = transform
        
    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        label = self.file.loc[idx, 'label']
        img_path = os.path.join('../'+self.file.loc[idx, 'img_dir'], self.file.loc[idx, 'de_FileName'])   
    
        img = Image.open(img_path).convert('RGB') # .convert('L')
        # if self.img_siz != 224:
        img = img.resize((self.img_siz, self.img_siz)) 
        
        if self.transform:
           img = self.transform(img) # fig2 =plt.figure(); plt.imshow(img.permute(1, 2, 0)); plt.title('transformed image: '+str(img.size()))
        return (img, label) 

def fundus_dataset(img_sz, path, transf):
    datafile  = pd.read_csv(path) # 'test_annotations.csv'
    print(len(datafile))
    dataset   = CustomDataset(img_siz=img_sz, file= datafile, transform= transf)    
    return dataset


def get_mean_sd_to_normalize_fundus(data_file_path, img_siz):
    # Define a transform for Fundus data
    transform_fundus = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    Fun_dataset = fundus_dataset(img_siz, data_file_path, transform_fundus)
    dataloader  = torch.utils.data.DataLoader(dataset=Fun_dataset, batch_size=32, num_workers=0)
    
    
    mean = torch.zeros(3)
    sd = torch.zeros(3)
    total_samples = 0
    
    for batch in dataloader:
        data, _ = batch
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        sd += data.std(2).sum(0)
        total_samples += batch_samples
    
    mean /= total_samples
    sd /= total_samples
    
    print(f'Mean of fundus data= {mean}, and SD= {sd}')
    # Mean of fundus data= tensor([0.5631, 0.3653, 0.2102]), and SD= tensor([0.1670, 0.1395, 0.0856])
    return mean, sd
