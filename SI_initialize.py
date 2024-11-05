# -*- coding: utf-8 -*-
"""
Created on Mon Sep 16 11:05:43 2024

@author: jbren
"""
from pip._internal import main as pipmain


class init():
    def __init__(self):
        #location where dicom files are stored
        self.image_dir=r'G:\.shortcut-targets-by-id\1rqdS4dEkreySEvOAVOM_G6DOxt7nSgSh\MRI_quality'
        #place where neural networks are stored
        self.ModelRoot=r'H:\My Drive\T2trained_ADC-0-255-Sorted-15-overlap-ReAligned2\AB'
        #place where logistic regression models are stored
        self.ModelDirectory=r'C:\Users\jbren\Documents\Documents\QCMRI' 
        self.T2IncNextModel=self.ModelRoot+r'\out_CORN-Inception'
        self.T2ConvNextModel=self.ModelRoot+r'\out_CORN-CONVNEXT-164-8-19-24-ASAM'
        self.ADCIncNextModel=self.ModelRoot+r'\out_CORN-Inception'
        self.ADCConvNextModel=self.ModelRoot+r'\out_CORN-CONVNEXT-164-8-19-24-ASAM'
        self.out=r'C:\Users\jbren\Documents\Documents\QCMRI'            
        self.target_b_value = 1200
        self.write_mode=2
        self.Num_Mid_Slices=15
        self.num_classes=3
       
        self.threshold=0.5 

        try:
            import pydicom
        except ImportError:
            print("pydicom package not found. Installing...")
            pipmain(['install', 'pydicom'])
            print("pydicom package installed successfully.")
            
        try:
            import torch
        except ImportError:
            print("torch package not found. Installing...")
            pipmain(['install', 'torch'])
            print("torch package installed successfully.")
        try:
            import torchvision
        except ImportError:
            print("torch package not found. Installing...")
            pipmain(['install', 'torchvision'])
            print("torchvision package installed successfully.")
        try:
            import cv2
        except ImportError:
            print("cv2 package not found. Installing...")
            pipmain(['install', 'opencv-python'])
            print("cv2 package installed successfully.")
        try:
            import png
        except ImportError:
            print("png package not found. Installing...")
            pipmain(['install', '"pypng'])
            print("png package installed successfully.")
                

            
            
            