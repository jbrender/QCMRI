# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 13:18:09 2024

@author: jbren
"""
T2path=r"G:\.shortcut-targets-by-id\1rqdS4dEkreySEvOAVOM_G6DOxt7nSgSh\MRI_quality\PROS1291A\2014-05__Studies\PROS1291A_1291_MR_2014-05-05_131038_MRI.Prostate=A_T2W.TSE.axial_n35__00000"
ADCpath=r"G:\.shortcut-targets-by-id\1rqdS4dEkreySEvOAVOM_G6DOxt7nSgSh\MRI_quality\PROS1291A\2014-05__Studies\PROS1291A_1291_MR_2014-05-05_131038_MRI.Prostate=A_dWIP.ADC.200.500.1000.SENSE_"
StudyID='1291_A'

import SI_initialize
import SI_RetrieveFiles
import SI_WriteImageDataset
import SI_ScoreImages
import SI_FileSelecter
import SI_Regression
init=SI_initialize.init()

# class StoreRegression:
    
#Write T2 images
T2path=SI_FileSelecter.select_directory()
T2scans=SI_RetrieveFiles.GetFiles(T2path)
T2dcm=SI_RetrieveFiles.SortScans(T2scans)
SI_WriteImageDataset.WriteFiles(T2dcm,init.out,StudyID,'T2',init)
#Score individual T2 images
s=SI_ScoreImages.Score()
T2df=s.BuildModel(r'C:\Users\jbren\Documents\Documents\QCMRI\1291_A\T2',init,'T2')

#Score regression model from scores of individual images
T2IncModel=SI_Regression.LoadRegressionModel(init,'T2','Inception','Individual')
T2inc=SI_Regression.EvaluateModel(init,StudyID,'T2','Inception','Individual')
T2ConvModel=SI_Regression.LoadRegressionModel(init,'T2','ConvNext','Individual')
T2Conv=SI_Regression.EvaluateModel(init,StudyID,'T2','ConvNext','Individual')

#Build final score by combining the results from the two neural networks
T2Model=SI_Regression.LoadRegressionModel(init,'T2','ConvNext','Ensemble') #ModelType is a placeholder - not used
T2=SI_Regression.EvaluateModel(init,StudyID,'T2','ConvNext','Ensemble') #ModelType is a placeholder - not used

#Write ADC images
ADCpath=SI_FileSelecter.select_directory()
ADCscans=SI_RetrieveFiles.GetFiles(ADCpath)
ADCdcm=SI_RetrieveFiles.SortScans(ADCscans)
SI_WriteImageDataset.WriteFiles(ADCdcm,init.out,StudyID,'ADC',init)

#Score ADC images
s=SI_ScoreImages.Score()
ADCdf=s.BuildModel(r'C:\Users\jbren\Documents\Documents\QCMRI\1291_A\ADC',init,'ADC')

#Score regression model from scores of individual images
ADCIncModel=SI_Regression.LoadRegressionModel(init,'ADC','Inception','Individual')
ADCinc=SI_Regression.EvaluateModel(init,StudyID,'ADC','Inception','Individual')
ADCConvModel=SI_Regression.LoadRegressionModel(init,'ADC','ConvNext','Individual')
ADCConv=SI_Regression.EvaluateModel(init,StudyID,'ADC','ConvNext','Individual')

#Build final score by combining the results from the two neural networks
ADCModel=SI_Regression.LoadRegressionModel(init,'ADC','ConvNext','Ensemble') #ModelType is a placeholder - not used
ADC=SI_Regression.EvaluateModel(init,StudyID,'ADC','ConvNext','Ensemble') #ModelType is a placeholder - not used

FinalModel=SI_Regression.LoadRegressionModel(init,'ADC','ConvNext','Combined') #Mode and ModelType is a placeholder - not used
FinalScore=SI_Regression.EvaluateModel(init,StudyID,'ADC','ConvNext','Combined')

