# -*- coding: utf-8 -*-
"""
Created on Fri Aug 23 19:30:09 2024

@author: jbren
"""


from torchvision import models, transforms
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

import cv2
from PIL import Image
import torch.nn.functional as F
import SI_initialize

import pickle
init=SI_initialize.init()

class CLAHE(object):
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        img = np.array(img)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)

        if img.ndim == 2:  # Single channel image
            img = clahe.apply(img)
        elif img.ndim == 3:  # Multi-channel image
            img = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            img[:, :, 0] = clahe.apply(img[:, :, 0])
            img = cv2.cvtColor(img, cv2.COLOR_LAB2RGB)
        else:
            raise ValueError(f"Unsupported image shape: {img.shape}")
        img = Image.fromarray(img)
        return img
    
class Score():    
    def load_data(self,img_folder, model_type):
        """
        Loads and preprocesses images from a folder.
        
        Args:
            img_folder (str): Path to image directory
            model_type (str): Either 'Inception' (299x299) or 'ConvNext' (224x224)
        Returns:
            List of 3 channel color images in tensor format 
        """
        # Set image size based on model type
        img_size = (299, 299) if model_type == 'Inception' else (224, 224)
        
        # Define transforms
        transform = transforms.Compose([
            CLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.ToTensor(),
            transforms.CenterCrop(164),
            transforms.Resize(img_size),
            transforms.Normalize([0.485, 0.456, 0.406], 
                              [0.229, 0.224, 0.225])
        ])
        
        try:
            # Get all image files from the folder
            image_files = [f for f in os.listdir(img_folder) 
                         if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            images = []
            for img_file in image_files:
                img_path = os.path.join(img_folder, img_file)
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img)
                images.append(img_tensor)
            
            return images
            
        except Exception as e:
            print(f"Error loading images from {img_folder}: {str(e)}")
            return None    
        
    def load_model(self,site,ModelType,mode):
        if ModelType=='ConvNext':    
            model = models.convnext_tiny()
            num_ftrs = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(num_ftrs, init.num_classes - 1)
            if mode=='T2':
                model_loc=init.T2ConvNextModel+'\\'+site+'_best_2.pth'
            if mode=='ADC':
                model_loc=init.ADCConvNextModel+'\\'+site+'_best_2.pth'
            model.load_state_dict(torch.load(model_loc,map_location=torch.device('cpu'),weights_only=True))
        if ModelType=='Inception':    
            model = models.inception_v3(pretrained=True)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, init.num_classes - 1)
            if mode=='T2':
                model_loc=init.T2IncNextModel+'\\'+site+'_best_2.pth'
            if mode=='ADC':
                model_loc=init.ADCIncNextModel+'\\'+site+'_best_2.pth'
            print(model_loc)
            model.load_state_dict(torch.load(model_loc,map_location=torch.device('cpu'),weights_only=True))
        model.eval()
        return model
    

    
    def EvalScans(self,images, model):
        """
        Evaluates a list of image tensors and returns their predictions.
        
        Args:
            images: List of preprocessed image tensors
            model: Trained model for evaluation
        
        Returns:
            list of tuples: [(pred, predB), ...]
        """
        results = []
        
        # Set model to evaluation mode
        model.eval()
        model.aux_logits = False
        
        with torch.no_grad():
            for img_tensor in images:
                # Add batch dimension if not present
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.unsqueeze(0)
                
                # Get predictions
                outputs = model(img_tensor)
                prob = F.sigmoid(outputs)
                predA = float(prob[0,0])  # Convert tensor to float
                predB = float(prob[0,1])
                pred=(predA+predB)/2
                # Store results
                results.append((pred))        
        return results
    
    def BuildModel(self,ImgRoot,init,mode):
        self.conv_results={}
        self.inc_results={}
        #resolve overlapping predictions
        sites = {
            'Bladder': (0, 4),    # Results[0:4]
            'Prostate': (4, 8),   # Results[4:8]
            'Rectum': (8, 14)     # Results[8:14]
        }
        
        for site, (start_idx, end_idx) in sites.items():
            img_folder = f"{ImgRoot}//{site}"
            ConvNextImages = self.load_data(img_folder, 'ConvNext')
            IncImages = self.load_data(img_folder, 'Inception')
            # Get predictions from both models
            conv_model = self.load_model(site, 'ConvNext', mode)
            inc_model = self.load_model(site, 'Inception', mode)
            
            conv_preds = self.EvalScans(ConvNextImages, conv_model)
            inc_preds = self.EvalScans(IncImages, inc_model)
            for i in range(start_idx, end_idx):
                self.conv_results[f'Pred{i}Sum'] = conv_preds[i - start_idx]
                self.inc_results[f'Pred{i}Sum'] = inc_preds[i - start_idx]
                        
            # Create DataFrame with predictions
            predictions = {
                'ConvNext': self.conv_results,
                'Inception': self.inc_results
            }
            
            df = pd.DataFrame.from_dict(predictions, orient='index')
            df.to_csv(f"{ImgRoot}//{mode}.csv")
        return df
