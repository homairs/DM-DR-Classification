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


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-cuda', action='store_true', default=False,
                        help='Use NVIDIA GPU acceleration')

    parser.add_argument("--archit", dest="archit", type=str, default='resnet50', choices=['resnet18', 'resnet50', 'resnet101', 'densenet121'])
    parser.add_argument("--seg_archit", dest="seg_archit", type=str, default='deeplabv3_ResNet50', choices=['deeplabv3_ResNet50'])
    
    parser.add_argument("--exp", dest="exp", type=str, choices=['GLS_DM', 'DM_DR', 'GLS_DM_DR', 'GLS_DM_mildDR', 'GLS_DM_DR4', 'GLS_DM_mildDR_RDR'], default='GLS_DM_mildDR', help='Classification experiment')  
    parser.add_argument("--dt_size", dest="dt_size", type=str, choices=['all', 'filtered'], default='all', help='The size of data')  
    
    parser.add_argument("--iou_thresh", dest="iou_thresh", type=float, nargs='+', default=[0.6])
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


def get_ONH_mask(img_dir, seg_modl, model_dir):  
    img_gray = cv2.imread(img_dir, cv2.IMREAD_GRAYSCALE)
    image    = cv2.resize(img_gray, (256, 256))
    image    = torch.tensor(image).unsqueeze(0).unsqueeze(0) / 255.0  # shape (1,1,H,W)
    image    = image.float()  
    
    model = call_load_model(seg_modl, model_dir)
    model.eval()
    
    with torch.no_grad():
        if torch.cuda.is_available():
            image = image.cuda()
        outputs = model(image)
        prob = torch.sigmoid(outputs['out'])
        y_pred = (prob >= 0.5).float().cpu().numpy()   # (1,1,H,W) in {0,1}
        mask = y_pred[0, 0, :, :]                      # HxW in {0,1}
        # IMPORTANT: return a plain ndarray (uint8), not a MaskedArray
        return (mask * 1).astype(np.uint8)


def call_load_model(model, mdir):
    model.load_state_dict(torch.load(mdir+".pth"))
    return model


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
    elif args.exp == 'GLS_DM_mildDR_RDR':
        num_classes=4       
    
    # in_channels=1 if opts.grayScale else 3
    in_channels=3
    # ============= initialize the model   
    net_archit = str_to_class(args.archit)
    model = net_archit(in_channels=in_channels, out_features=num_classes); print(model)
       
    seg_net_archit = str_to_class(args.seg_archit)
    seg_model = seg_net_archit(in_channels=1, out_features=1); #print(net)
    
    # ----------------------- get the name of the model you want to load
    foldeName  = input("Insert the name of the folder you want your results to be saved in with '/':") # 'visualization_CAM/'
    fileName   = input("Enter the model name without '.pth': ")
    
    model      = call_load_model(model, os.path.join(args.save_dir_modl, fileName))
    print(f'{args.archit} model loaded!')
    
    
    # Choose the target layer you want to compute the visualization for. Usually this will be the last convolutional layer in the model.
    # Some common choices can be: Resnet18 and 50: model.layer4[-1], VGG, densenet161: model.features[-1], mnasnet1_0: model.layers[-1]
    # You can print the model to help chose the layer. You can pass a list with several target layers, in that case the CAMs will be computed per layer and then aggregated.
    # You can also try selecting all layers of a certain type, with e.g:
    # from pytorch_grad_cam.utils.find_layers import find_layer_types_recursive
    # find_layer_types_recursive(model, [torch.nn.ReLU])
    
    if 'resnet' in args.archit:
        target_layers = [model.layer4[-1]]
    elif 'densenet' in args.archit:
        # target_layers = [model.features.norm5]
        # target_layers = [model.features.denseblock4[-1]]
        target_layers = [list(model.features.denseblock4.children())[-1]]
        

    idx = -1
    data_file  = pd.read_csv(os.path.join('../../dataset/', f'test_annotations_{args.dt_size}.csv')) # DM_patients_who_got_DR.csv    
    f_mu, f_sd = get_mean_sd_to_normalize_fundus(os.path.join('../../dataset/', f'ztrain_val_test_annotations_{args.dt_size}.csv'), args.img_size) 
    
    # ============== tweak the labels
    if args.exp == 'GLS_DM_mildDR':
        class_labels_list = [0, 1, 2]
        data_file = data_file[data_file['label'].isin(class_labels_list)];  data_file = data_file.reset_index()
    elif args.exp == 'GLS_DM_DR4':
        class_labels_list = [0, 1, 2, 3, 4, 5]
        data_file = data_file[data_file['label'].isin(class_labels_list)];  data_file = data_file.reset_index()    
    elif args.exp == 'GLS_DM_mildDR_RDR':
        class_labels_list = [0, 1, 2, 3, 4, 5]
        data_file = data_file[data_file['label'].isin(class_labels_list)];  data_file = data_file.reset_index()    
        data_file['label']  = data_file['label'].replace({4: 3, 5: 3})   
    
    # ============== 

    res_df = pd.DataFrame()
    res_df.loc[idx, 'model_name']   = fileName
    for idx in range(len(data_file)-1):
        idx = idx + 1
        MrN      = data_file.loc[idx, 'MRN']
        img_name = data_file.loc[idx, 'de_FileName']
        label    = data_file.loc[idx, 'label']
        img_dir  = data_file.loc[idx, 'img_dir']
        ExamDate = data_file.loc[idx, 'ExamDate']
        img_dir = '../'+img_dir
        print(f'{img_name}, {label}, {img_dir}')
        # ------------------------------------------===========================================================
        print(os.path.join(img_dir, img_name))    
        img  = cv2.imread(os.path.join(img_dir, img_name), 1)[:, :, ::-1]
        img  = cv2.resize(img, (args.img_size,args.img_size))    
        img  = np.float32(img) / 255
        
        # mask = cv2.imread(os.path.join(img_dir.replace('image', 'mask'), img_name), cv2.IMREAD_GRAYSCALE)  # Read as grayscale
        # mask = cv2.resize(mask, (args.img_size,args.img_size))    
        # mask = np.float32(mask) / 255
        
        # mask = get_ONH_mask(os.path.join(img_dir, img_name), seg_model, os.path.join(args.save_dir_modl, '22-03-05_23-24_DeepLabV3_lr0.001_B32'))
        mask = cv2.imread(os.path.join('../../dataset/ONH_mask', img_name), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)  # now only 0 and 1
        mask = cv2.resize(mask, (args.img_size, args.img_size))
        
        #----------- dilate the mask
        if args.dilation:
            N = 50  # Number of pixels to dilate around the ONH border
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (N, N))  # Elliptical kernel
            mask   = cv2.dilate(mask, kernel, iterations=1)

        ## input_tensor = preprocess_image(img, mean=[0.5, 0.5, 0.5], std=[0.2, 0.2, 0.2])
        input_tensor = preprocess_image(img, mean=f_mu, std=f_sd)
        mask_tensor  = preprocess_mask(mask).squeeze()
    
        # ================= this part could be commented: it calculates the model's prediction
        with torch.no_grad():
            model.eval()
            if cuda_use:
                input_tensor = input_tensor.cuda()
                model = model.cuda()
        
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            pred_label = torch.argmax(probs, dim=1).item()
            # pred_score = torch.max(probs).item()
        # ------------------------------------------===========================================================
        # If None, returns the map for the highest scoring category.
        # Otherwise, targets the requested category.
        target_category = [label] #[1 for _ in range(len(input_tensor))] # None #[25] 
       
        if idx % 500 ==0:
            print('Getting CAM for image ', idx, ': ', img_name, ', target_category=', target_category)
    
    
        # Using the with statement ensures the context is freed, and you can
        # recreate different CAM objects in a loop.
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
    
        # -------------------------------------- Save grad-cam images
        saving_dir = os.path.join(args.save_dir_res, foldeName, args.method)
        if not os.path.exists(saving_dir):
            os.makedirs(saving_dir)    
        
        # fig, ax1 = plt.subplots(1, 2, sharex=True, sharey=True)
        # ax1[0].imshow(img); ax1[0].set_title('Original', fontsize=10)
        # ax1[0].text(10, 20, str(label), color='red', fontsize=11, fontweight='bold')
        # ax1[1].imshow(cv2.cvtColor(cam_image, cv2.COLOR_BGR2RGB)); ax1[1].set_title(args.method, fontsize=10)
        
        # ax1[0].axis('off'); ax1[1].axis('off'); 
        # plt.tight_layout(); plt.savefig(saving_dir+img_name, bbox_inches='tight'); plt.close("all")
        
        res_df.loc[idx, 'MRN']        = MrN
        res_df.loc[idx, 'fileName']   = img_name
        res_df.loc[idx, 'label']      = label
        res_df.loc[idx, 'prediction'] = pred_label
        res_df.loc[idx, 'ExamDate'] = ExamDate
        iou_value = -1; dice_value    = -1
        # for iou_thrsh in args.iou_thresh:
        binary_gradcam_mask = torch.tensor((grayscale_cam > 0.6).astype(np.float32))
        
        # -------------------------------------- Create figure with 4 subplots in 1 row
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # 1: Original Image
        axes[0].imshow(img)
        axes[0].set_title("Original", fontsize=10)
        axes[0].axis("off")
        
        # 2: Grad-CAM overlay
        axes[1].imshow(cv2.cvtColor(cam_image, cv2.COLOR_BGR2RGB))
        axes[1].set_title(args.method, fontsize=10)
        axes[1].text(10, 20, f'gt={label}, p={pred_label}', color='red', fontsize=11, fontweight='bold')
        axes[1].axis("off")
        
        # 3: ONH segmentation mask
        axes[2].imshow(mask_tensor.cpu().numpy(), cmap='gray')
        axes[2].set_title("ONH Mask", fontsize=10)
        axes[2].axis("off")
        
        # 4: Binarized Grad-CAM mask
        axes[3].imshow(binary_gradcam_mask.cpu().numpy(), cmap='gray')
        axes[3].set_title("Binarized Grad-CAM", fontsize=10)
        axes[3].axis("off")
        
        plt.tight_layout()
        plt.savefig(os.path.join(saving_dir, img_name), bbox_inches='tight')
        plt.close("all")

        # -------------------------------------- mask_tensor is already a tensor
        center_mask    = compute_mask_center(mask_tensor)
        center_gradcam = compute_mask_center(binary_gradcam_mask)

        if center_mask is not None and center_gradcam is not None:
            dy = center_mask[0] - center_gradcam[0]
            dx = center_mask[1] - center_gradcam[1]
            distance = math.sqrt(dy**2 + dx**2)
            print("Distance between centers:", distance)
            res_df.loc[idx, f'distance_GradCAM_ONH']   = distance
        else:
            print(f"center_mask={center_mask}, center_gradcam={center_gradcam}. One of the masks is empty; cannot compute distance.")
            res_df.loc[idx, f'distance_GradCAM_ONH']   = -100
        print('-'*60)
    res_df.loc[idx, 'experiment']   = args.exp 
    res_df.to_csv(os.path.join(saving_dir, args.exp+'_'+args.dt_size+'.csv'), index=False, sep=',')
    # print(f'Mean IoU = {res_df.IoU.mean()}, Mean Dice = {res_df.Dice.mean()}')

    non_numeric_columns = ['fileName', 'model_name', 'experiment']
    numeric_df = res_df.drop(columns=non_numeric_columns)

    mean_per_column = numeric_df.mean()
    print(mean_per_column)
    
    
    