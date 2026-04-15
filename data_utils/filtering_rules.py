#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 21 19:55:53 2021

@author: homai


This script crops an image based on huristic rules that they filter outlier predicted segmentations.
"""

import os
import sys
import cv2
import argparse
import numpy as np
import pandas as pd
from skimage import io
from PIL import Image
import matplotlib.pyplot as plt 


def convexity(img): # basically img is mask
    # convert image to grayscale image
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = img  # already grayscale
    
    # convert the grayscale image to binary image
    ret,thresh = cv2.threshold(gray_image, 0, 255, 0)
    #find contours
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # print("There are " + str(len(contours)), "contours. Unique intensity values = ", np.unique(thresh))   # Find Number of contours
    
    if cv2.isContourConvex(contours[0]):
        return True
    else:
        return False


def BlobDetector(img): # basically img is mask
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img  # already grayscale
    
    
    # blurred = cv2.medianBlur(gray, 9)
    # _filter = cv2.bilateralFilter(blurred, 5, 75, 75)
    # adap_thresh = cv2.adaptiveThreshold(_filter,
    #                                     255,
    #                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    #                                     cv2.THRESH_BINARY_INV,
    #                                     21, 0)
    
    # element = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)) 
    # dilated = cv2.dilate(adap_thresh, element, iterations=1)
    
    # blob detection
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10 # grayscale intensity
    params.maxThreshold = 250 # grayscale intensity

    params.filterByArea = False
    params.filterByCircularity = False 
    params.filterByColor = False
    params.filterByConvexity = False
    params.filterByInertia = False
    
    det = cv2.SimpleBlobDetector_create(params)
    keypts = det.detect(gray)
    
    im_with_keypoints = cv2.drawKeypoints(gray,
                                          keypts,
                                          np.array([]),
                                          (0, 0, 255),
                                          cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    res = cv2.drawKeypoints(img,
                            keypts,
                            np.array([]),
                            (10, 40, 200),
                            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    n_kp = 0
    for kp in keypts:
        # print("(%f,%f)"%(kp.pt[0],kp.pt[1]))
        n_kp+=1
        cv2.rectangle(res,(int(kp.pt[0]),int(kp.pt[1])),(int(kp.pt[0])+5,int(kp.pt[1])+5),(10,40,200),-1)
    
    # cv2.imshow("Keypoints", im_with_keypoints)
    # cv2.imshow("RES", res)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    
    return keypts, n_kp


def areaThresholding(img): # basically img is mask
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img  # already grayscale
    
    xdim, ydim = img.shape[0], img.shape[1]
    
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 250
    
    params.minArea = 0.02*xdim*ydim
    params.maxArea = 0.4*xdim*ydim
    
    params.filterByArea = True
    params.filterByCircularity = False 
    params.filterByColor = False
    params.filterByConvexity = False
    params.filterByInertia = False
    
    det = cv2.SimpleBlobDetector_create(params)
    keypts = det.detect(gray)
    
    n_kp = 0
    for kp in keypts: # If the mask happened to have multi-blobs, we first check area of each blob
        n_kp+=1
    if n_kp >0: # if after filtering by area, we still found a blob, then we should keep that blob (no filtering)
        return False 
    else:
        return True
    

def inertiaThresholding(img):
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img  # already grayscale
    
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 250
    
    params.filterByArea = False
    params.filterByCircularity = False 
    params.filterByColor = False
    params.filterByConvexity = False
    params.filterByInertia = True
    
    params.minInertiaRatio = 0.25
    params.maxInertiaRatio = 1
    
    det = cv2.SimpleBlobDetector_create(params)
    keypts = det.detect(gray)
    
    n_kp = 0
    for kp in keypts:
        n_kp+=1
    if n_kp >0: # if after filtering by inertia, we still found a blob, then we should keep that blob (no filtering)
        return False 
    else:
        return True


def get_edge_center_of_mask(image): # basically img is mask
    # since mask has values of either 0 or 255, minVal and maxVal threasholds are set to 10 and 100
    # edges = cv2.Canny(image, 5, 100, L2gradient=True) # apply threshold or canny edge detection on a gray scale image
    # instead of Canny edge detection, we use threasholding
    
    # convert image to grayscale image
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image  # already grayscale


    # convert the grayscale image to binary image
    gray_image = gray_image.astype(np.uint8)  # ensure correct dtype
    ret, thresh = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY)

    # ret, thresh = cv2.threshold(gray_image, 120, 255, cv2.THRESH_BINARY_INV) # for REFUGE dataset as the masks are inverse of other datasets (OD is black and background is white)
    
    #find contours
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # print("There are " + str(len(contours)), "contours. Unique intensity values = ", np.unique(thresh))   # Find Number of contours

    cv2.drawContours(image, contours, 0, (10, 40, 255), 6) # BGR
    # cv2.imshow('Contours', image); cv2.waitKey(0)
    
    if len(contours)>0:
        # Calculate image moments of the detected contour
        # M = cv2.moments(contours[0])
        # print("center X : '{}'".format(round(M['m10'] / M['m00']))+", center Y : '{}'".format(round(M['m01'] / M['m00'])))
        (cx, cy), radius = cv2.minEnclosingCircle(contours[0]) # in next lines I literally calculate cx, cy rather than using this cx, cy
        
        # Draw a circle based centered at centroid coordinates: (round(M['m10'] / M['m00']), round(M['m01'] / M['m00']))
        cv2.circle(image, (round(cx), round(cy)), 5, (10, 40, 255), -1)
        # plot_edge_center_of_mask(image)
     
        return int(radius), int(cx), int(cy)
    else:
        return -100, -100, -100


def plot_edge_center_of_mask(image): # basically img is mask
    cv2.imshow("outline contour & centroid", image) # Show image
    cv2.waitKey(0) # Wait until a key is pressed
    cv2.destroyAllWindows() # Destroy all created windows


# def thresholding(img):
#     # calculate moments of binary image
#     M = cv2.moments(thresh)
#     cx = int(M['m10']/M['m00'])
#     cy = int(M['m01']/M['m00'])







