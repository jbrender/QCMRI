# -*- coding: utf-8 -*-
"""
Created on Mon Jan 5 00:42:54 2026

@author: jbren

Refactored to optimize performance (O(N) iteration) and fix metadata column indexing.
Added constraint: Mode 2 logic is driven by cfg.Num_Mid_Slices.
"""

import os
import pandas as pd
import DI_DICOM2PNG 
import DI_initialize

# Initialize configuration at module level
cfg = DI_initialize.cfg()

def WriteFiles(dfTrain, dfTest, modality, fold):
    """
    Write train/test CSVs and PNG images organized by organ and QC label.
    Logic optimized to iterate through patients once and apply slice rules internally.

    Parameters:
    -----------
    dfTrain : DataFrame
        Training data
    dfTest : DataFrame
        Test data
    modality : str
        Modality type ('T2', 'ADC', or 'DWI')
    fold : int
        Current fold number
    """

    # Construct results path: DL_PNG_PATH/DATE_STR/modality
    results = os.path.join(cfg.dl_png_path, cfg.date_str, modality)

    print(f'FOLD {fold} | Modality: {modality} | Write Mode: {cfg.write_mode}')
    print(f'Path: {results}')
    print('--------------------------------')

    # Write Metadata CSVs
    os.makedirs(os.path.join(results, cfg.Split), exist_ok=True)
    dfTrain.to_csv(os.path.join(results, cfg.Split, f'Fold{fold}_Train_{cfg.date_str}.csv'), index=False)
    dfTest.to_csv(os.path.join(results, cfg.Split, f'Fold{fold}_Test_{cfg.date_str}.csv'), index=False)

    # Get organ definitions from config
    if cfg.write_mode not in cfg.slice_rules:
        print(f"Error: Write mode {cfg.write_mode} not found in slice_rules.")
        return
        
    organs = list(cfg.slice_rules[cfg.write_mode].keys())

    # Setup class labels based on write mode
    if cfg.write_mode == 0:
        labels = ['Pass', 'Fail']
        qc_col = 'ADC_QC_Binary'
        label_map = {1: 'Pass', 0: 'Fail'}
    else:
        labels = [str(i) for i in range(cfg.num_classes)]
        qc_col = 'ADC_QC'
        label_map = {i: str(i) for i in range(cfg.num_classes)}

    # Read the max slices directly from the configuration object
    max_slices = cfg.Num_Mid_Slices

    # Prepare data for unified iteration
    datasets = {
        'Train': dfTrain,
        'Test': dfTest
    }

    # Iterate through datasets (Train/Test)
    for split_name, df in datasets.items():
        if df.empty:
            continue
            
        print(f"Processing {split_name} set ({len(df)} records)...")

        # Top-level iteration: Patient-by-Patient (Optimized)
        for _, row in df.iterrows():
            study_name = row['StudyName']
            qc_val = row[qc_col]
            label = label_map.get(qc_val, 'Unknown')

            # Process each slice for this patient based on cfg.Num_Mid_Slices
            for i in range(max_slices):
                slice_col = f'qc_slice_{i}' 
                
                # Check if column exists and has a valid path
                if slice_col not in row or pd.isna(row[slice_col]) or row[slice_col] == '':
                    continue

                # Identify which organ(s) this slice belongs to based on cfg rules
                for organ in organs:
                    slice_ranges = cfg.slice_rules[cfg.write_mode][organ]
                    
                    # Check if slice index 'i' falls within the organ's defined [start, stop) ranges
                    if any(start <= i < stop for start, stop in slice_ranges):
                        target_dir = os.path.join(results, cfg.Split, organ, f'Fold{fold}', split_name, label)
                        
                        if not os.path.exists(target_dir):
                            os.makedirs(target_dir, exist_ok=True)

                        dest_file = os.path.join(target_dir, f"{study_name}-{i}.png")
                        
                        # Note: DI_DICOM2PNG.WritePng defaults to Color='Yes' (RGB) internally
                        DI_DICOM2PNG.WritePng(row[slice_col], dest_file)

    print(f"Fold {fold} write complete.\n")