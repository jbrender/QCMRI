# -*- coding: utf-8 -*-
# =============================================================================
# # processes DICOM files from MRI scans  and converts 
# them to PNG format with standardized dimensions and proper scaling.
# =============================================================================

import os
# import sys
# import subprocess
# import pathlib
#from scipy.ndimage import zoom
from pydicom.pixel_data_handlers.util import apply_voi_lut,apply_modality_lut
#from pydicom.dataset.Dataset import decompress
# import numpy as np
# import subprocess
# import imageio as iio
import matplotlib.pyplot as plt
import SI_initialize
import cv2 as cv
import png
import pydicom
import numpy as np
from PIL import Image 
init=SI_initialize.init()

def resize_dicom_fov(dcm, img, desired_fov=(180,180)):
    """
    Resizes a DICOM image to a consistent FOV, preserving pixel spacing and slice thickness.

    Args:
        dcm: dicom object
        desired_fov (tuple): Desired FOV in millimeters the format (width, height).

    Returns:
        dcm: resized DICOM object
    """

    pixel_spacing = dcm[0x0028, 0x0030].value
    if isinstance(pixel_spacing, pydicom.multival.MultiValue):
        pixel_spacing = [float(val) for val in pixel_spacing]
    else:
        pixel_spacing = [float(pixel_spacing)] * 2  # Assume single value for both dimensions
    xFOV= dcm.Columns*pixel_spacing[0]
    yFOV=  dcm.Rows*pixel_spacing[1]
    x_scale =desired_fov[0] / xFOV 
    y_scale = desired_fov[1] / yFOV
    # Desired FOV is larger: zoom in and crop
    if x_scale < 1 and y_scale < 1 :
        w_start = int((dcm.Columns*x_scale) / 2) 
        h_start = int((dcm.Rows*y_scale) / 2)
        cropped = img[int(img.shape[0]/2)-w_start:int(img.shape[0]/2)+w_start,int(img.shape[1]/2)-h_start:int(img.shape[1]/2)+h_start ]
        zoomed = cv.resize(cropped, img.shape)

    # Desired FOV is larger: zoom out and pad with zeros
    elif x_scale > 1 and y_scale > 1:
        desired_sz=(int(dcm.Columns*x_scale),int(dcm.Columns*y_scale))
        zoomed = np.zeros(desired_sz)
        zoomed[int(zoomed.shape[0]/2-img.shape[0]/2):int(zoomed.shape[0]/2+img.shape[0]/2),int(zoomed.shape[1]/2-img.shape[1]/2):int(zoomed.shape[1]/2+img.shape[1]/2) ]=img
        zoomed = cv.resize(zoomed, (dcm.Columns,dcm.Rows))
    else:
        zoomed=img
    return zoomed



def philips_pixel_value(dcm):
    SI = dcm[0x2005, 0x100D].value  # Scale Intercept
    SS = dcm[0x2005, 0x100E].value  # Scale Slope

    PV = dcm.pixel_array  # Stored pixel values 
    FP = (PV - SI) / SS   # Floating point pixel values

    img=apply_window(FP)
    return img

def apply_window(img, vmin=0, vmax=255):
    img_normalized = cv.normalize(img, None, vmin, vmax, cv.NORM_MINMAX)
    return img_normalized

def normalize(dcm):
    if 'Philips' not in dcm.Manufacturer:
        if 'RescaleSlope' in dcm:
            ImgArray = apply_modality_lut(dcm.pixel_array, dcm)
        else:
            ImgArray = dcm.pixel_array
        try:

            ImgArray =apply_window(ImgArray)
        except:
            pass #return dcm.pixel_array
    else:  # Philips
        ImgArray = dcm.pixel_array    
        try:
            ImgArray=philips_pixel_value(dcm)  
        except:
            ImgArray =apply_window(ImgArray)
        
    ImgDim = ImgArray.shape
    ImgArray = np.reshape(ImgArray, ImgDim)
    return ImgArray    
    
def Dicom2Image(DCMobject, Norm='Window',Resize='Yes',Color='Yes',desired_fov=(164,164),ImgSz=256,border='N'):
    if type(DCMobject) == str:
        dcm = pydicom.dcmread(DCMobject)
    else:
        dcm=DCMobject
    img = np.array(dcm.pixel_array)    
    if Norm=='Window':
        img=normalize(dcm)
  
    if Resize=='Yes':
        img=resize_dicom_fov(dcm,img, desired_fov)
    if Color=='Yes':
        img = cv.cvtColor(np.float32(img), cv.COLOR_GRAY2RGB)                
    if ImgSz!=0:
        img = cv.resize(img, (ImgSz, ImgSz), interpolation = cv.INTER_AREA)
    return img

def WritePng(filename,outfile,ImgSz=256):
    img=Dicom2Image(filename,Norm='Window',ImgSz=ImgSz).astype(np.uint8)
    imgfile=os.path.basename(outfile)
    img_pil = Image.fromarray(img)
    img_pil.save(outfile)
    
