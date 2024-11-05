# -*- coding: utf-8 -*-
"""
Created on Tue Sep 17 23:00:56 2024

@author: jbren
"""

import SI_DICOM2PNG 
import os

def WriteFiles(dcm,OutFolder,StudyID,mode,init):   
    FileRoot=OutFolder+'\\'+StudyID+'\\'+mode
    i=0
    if os.path.exists(FileRoot+'\\Bladder\\')==False:
        os.makedirs(FileRoot+'\\Bladder\\')  
        
    if os.path.exists(FileRoot+'\\Prostate\\')==False:
        os.makedirs(FileRoot+'\\Prostate\\') 
        
    if os.path.exists(FileRoot+'\\Rectum\\')==False:
        os.makedirs(FileRoot+'\\Rectum\\') 
    
    while i < (init.Num_Mid_Slices-1):
        DICOMSource=getattr(dcm, str(i))
        if i<6:
            outfile= FileRoot+'\\Bladder\\'+str(i)+'.png'
            SI_DICOM2PNG.WritePng(DICOMSource,outfile,ImgSz=256)
        if i>3 and i<9:
            outfile= FileRoot+'\\Prostate\\'+str(i)+'.png'
            SI_DICOM2PNG.WritePng(DICOMSource,outfile,ImgSz=256)
        
        if i>7:
            outfile= FileRoot+'\\Rectum\\'+str(i)+'.png'
            SI_DICOM2PNG.WritePng(DICOMSource,outfile,ImgSz=256)            
        i=i+1  
        

                

