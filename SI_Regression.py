# -*- coding: utf-8 -*-
"""
Created on Fri Nov  1 14:50:48 2024

@author: jbren
"""

import pickle
import os
from typing import List
from sklearn.linear_model import LogisticRegression
import SI_initialize
init=SI_initialize.init()
Pred=['Pred0Sum','Pred1Sum','Pred2Sum','Pred3Sum','Pred4Sum','Pred5Sum','Pred6Sum','Pred7Sum','Pred8Sum','Pred9Sum','Pred10Sum','Pred11Sum','Pred12Sum','Pred13Sum']

class StudyResults:
    def __init__(self):
        self.pred: List[float] = [0.0] * 14  # Pred0 to Pred13
        self.T2_Inception_LR13: float = 0.0
        self.T2_ConvNext_LR13: float = 0.0
        self.ADC_Inception_LR13: float = 0.0
        self.ADC_ConvNext_LR13: float = 0.0
        self.FinalScore: float=0.0
        
def save_results(results: StudyResults, init, StudyID: str):
    file_path = f"{init.out}/{StudyID}/study_results.pkl"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(results, f)

def load_results(init, StudyID: str):
    file_path = f"{init.out}/{StudyID}/study_results.pkl"
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    return StudyResults()

def LoadRegressionModel(init, Mode: str, ModelType: str, Type: str):
    if Type == 'Individual':
        PklFile = f"{init.ModelDirectory}/{Mode}_{ModelType}_LR13.pkl"
    elif Type == 'Ensemble':
        PklFile = f"{init.ModelDirectory}/Ensemble {Mode}.pkl"
    elif Type == 'Combined':
        PklFile = f"{init.ModelDirectory}/Ensemble .pkl"
    
    with open(PklFile, 'rb') as file:
        return pickle.load(file)

def EvaluateModel(init, StudyID: str, Mode: str, ModelType: str, Type: str):
    """
Evaluate models and update DataFrame with predictions.
 
Args:
     init: initialization object with file locations
     StudyID: study identifier
     Mode: 'T2' or 'ADC'
     ModelType: 'Inception' or 'ConvNext'
     Type: 'Individual'
     'Ensemble'
     'Combined'
     
# Usage in main script:   
    # Get individual model predictions and update DataFrame
    T2inc = SI_Regression.EvaluateModel(init, StudyID, 'T2', 'Inception', 'Individual')
    T2Conv = SI_Regression.EvaluateModel(init, StudyID, 'T2', 'ConvNext', 'Individual')
"""
    results = load_results(init, StudyID)
    Model = LoadRegressionModel(init, Mode, ModelType, Type)
    
    if Type == 'Individual':
        X = [results.pred]
        y_pred = Model.predict_proba(X)[:, 0]
        
        if Mode == 'T2':
            if ModelType == 'Inception':
                results.T2_Inception_LR13 = y_pred[0]
            else:
                results.T2_ConvNext_LR13 = y_pred[0]
        else:  # ADC
            if ModelType == 'Inception':
                results.ADC_Inception_LR13 = y_pred[0]
            else:
                results.ADC_ConvNext_LR13 = y_pred[0]
        
        save_results(results, init, StudyID)
    
    elif Type == 'Ensemble':
        if Mode == 'T2':
            X = [[results.T2_Inception_LR13, results.T2_ConvNext_LR13]]
        else:  # ADC
            X = [[results.ADC_Inception_LR13, results.ADC_ConvNext_LR13]]
        
        y_pred = Model.predict_proba(X)[:, 0]
    
    elif Type == 'Combined':
        X = [[
            results.T2_Inception_LR13,
            results.T2_ConvNext_LR13,
            results.ADC_Inception_LR13,
            results.ADC_ConvNext_LR13
        ]]
        y_pred = Model.predict_proba(X)[:, 0]
        print(f"Probability of low quality is {y_pred[0]}")
    
    return y_pred[0]