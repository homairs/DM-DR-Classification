#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 13 15:57:38 2023

@author: homai
"""

import csv
import random
import numpy as np


def get_Glaucoma_bash_script(instance, data_size):
    learning_rate   = [0.001, 0.003, 0.0001]
    epochs          = 2000
    early_stop      = 15
    img_size        = 224
    batch_train     = [32, 64, 128]
    model_name      = ['resnet18', 'resnet50', 'resnet101', 'densenet121']
    wd              = [0, 0.0005, 0.0001, 0.00005, 0.00001]
    rotation        = [0, 90, 180, 270]
    translation     = [0.1, 0.15, 0.2, 0.3]
    phase           = 'train'
    
    str_list = []
    with open(instance+'.sh', 'w', newline='') as csvfile:
      spamwriter = csv.writer(csvfile, delimiter=',')  
        
      for ii in range(42): #50
        lr             = np.random.choice(learning_rate)
        num_epochs     = epochs
        early_stopping = early_stop
        image_resize   = img_size
        bs_train       = np.random.choice(batch_train)
        rot            = np.random.choice(rotation)
        trn            = np.random.choice(translation)
        
        p_apply_gaussianBlur = random.random()
        p_hflip              = random.random()
        p_cjiter             = random.random()

        net_archit     = np.random.choice(model_name)
        weight_decay   = np.random.choice(wd)
        phase          = phase
     
        string_out = 'python main.py --lr {} --num_epochs {} --early_stopping {} --image_resize {} --bs_train {} --net_archit {} --rot {} --trn {} --weight_decay {} --phase {} --exp {} --dt_size {}'.format(lr, num_epochs, early_stopping, image_resize, bs_train, net_archit, rot, trn, weight_decay, phase, instance, data_size)
     
            
        if p_hflip > 0.5:
            hflip = ' --hflip'
            string_out += hflip

        if p_cjiter > 0.6:
            colorjit = ' --colorjit'
            string_out += colorjit

        str_list.append(string_out)
    
      for line in str_list:
          csvfile.write(line)
          csvfile.write('\n')
           
    return str_list
      

def save_HP_exp_in_file(name, str_HP_list):
    # Assuming str_list contains 40 lines
    max_line = 6
    
    for i in range(0, len(str_HP_list), max_line):
        filename = f"{name}_{i//max_line}.sh"  # Create filenames like batch_1.txt, batch_2.txt, etc.
        with open(filename, "w") as csvfile:
            for line in str_HP_list[i:i+max_line]:  # Get 10 lines at a time
                csvfile.write(line + '\n')

    
if __name__ == "__main__":    
    intsance = input('Enter instance argument:')
    dt_size  = input('Do you want to use "all" or "filtered" data? Insert one option here:')
    HP_str_list = get_Glaucoma_bash_script(intsance, dt_size)
    save_HP_exp_in_file(intsance, HP_str_list)
        


