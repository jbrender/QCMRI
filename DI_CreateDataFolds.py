# -*- coding: utf-8 -*-
## @file DI_CreateDataFolds.py
#  @brief Generates stratified cross-validation folds and dataset splits for model training.
#
#  @details
#  ### General Description
#  This script orchestrates the data splitting process for the training and validation of the MRI QC model.
#  It loads technical metadata and QC scores, performs a high-level split into a "Test/Train" set and a 
#  held-out "Validation" set, and then subdivides the "Test/Train" set into K-folds.
#
#  ### Usage
#  This module is designed to be imported and called from external pipeline scripts:
#  @code
#  import DI_CreateDataFolds
#  DI_CreateDataFolds.run(
#      T2dfScored=T2_dataframe,
#      ADCdfScored=ADC_dataframe,
#      DWIdfScored=DWI_dataframe,
#      write_pngs=True,
#      use_sorted_data='none',
#      SplitMode='AB',
#      style='DF'
#  )
#  @endcode
#
#  ### Splitting Logic
#  1. **Data Loading**: Accepts pre-loaded dataframes from previous pipeline step.
#  2. **Primary Split (@ref SplitData)**: 
#     - **Validation Set**: 20% of **Site A (External)** patients are held out strictly for validation.
#     - **Train/Test Pool**: The remaining 80% of Site A + **100% of Site B (Internal)**.
#  3. **K-Fold Generation (@ref CreateDataFolds)**:
#     - **Testing**: The test fold is filtered to contain **only Site A** (External).
#     - **Training**: The training fold contains the remaining Site A + all Site B.
#  4. **Dataset Writing (@ref WriteDataframe)**:
#     - Calls `WriteFiles` to physically create the directory structures and PNG files.
#
#  ### Sorted Dataset Logic
#  The `use_sorted_data` parameter controls the inclusion of a "sorted" external reference corpus:
#  - **'none'** (default): Sorted data is excluded entirely.
#  - **'train'**: Sorted data is added **only** to the Training folds (post-split augmentation).
#  - **'all'**: Sorted data is treated as **Site A** and merged BEFORE splitting, allowing it to be 
#    split proportionally (80/20) across Train/Test pool and Validation, then subdivided into K-folds.
#
#  ### Inputs
#  - **Active DataFrames**: `T2dfScored`, `ADCdfScored`, `DWIdfScored` (passed as parameters).
#  - **Optional Sorted Data**: `T2dfSorted`, `ADCdfSorted` (External reference corpus, loaded on demand).
#
#  ### Outputs
#  - **Metadata (CSV)**: Fold-specific training/testing lists saved in `T2out`/`ADCout`.
#  - **Image Dataset (PNG)**: If `write_pngs=True`, generates a nested folder structure:
#    `[Root] / [SplitMode] / [ROI] / Fold[X] / [Train|Test] / [Class] / [StudyID-Slice].png`
#    - **ROIs**: Bladder (Slices 0-2), Prostate (Slices 3-6), Rectum (Slices 7+).
#    - **Class**: 0/1/2 (based on QC score) or Pass/Fail.
#
#  @author jbren
#  @date Created on Sun Jan 4 17:44:57 2026

import os
import pandas as pd
import MRI2Dicom
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import StratifiedKFold
import DI_WriteFiles
from DI_initialize import cfg as DIInit

# -----------------------------------------------------------------------------
# Global Configuration
# -----------------------------------------------------------------------------

cfg = DIInit()

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------

def LoadSortedData(use_sorted='none'):
	"""
	Loads the sorted external reference corpus dataframes.
	
	Parameters:
		use_sorted: 'none', 'train', or 'all'
	
	Returns:
		Tuple (dfT2Sorted, dfADCSorted) or (empty, empty) if 'none'
	"""
	if use_sorted == 'none':
		print("Sorted data usage: DISABLED")
		return pd.DataFrame(), pd.DataFrame()
	
	print(f"Sorted data usage: {use_sorted.upper()}")
	
	# Load sorted data using the legacy approach from MRIDataSplit_Strat-10.py
	m_sorted = MRI2Dicom.MRIdf()
	m_sorted.GetSortedDf()
	
	# Load score key
	scores = pd.read_csv(
		r'C:\Users\jbren\OneDrive\Documents\sorted\sorted\key.csv',
		dtype={'StudyName': object, 'Score': int}
	)
	
	# Process T2 Sorted
	m_sorted.SortedT2df['StudyName'] = m_sorted.SortedT2df['StudyName'].astype(str).str[-2:]
	dfT2Sorted = pd.merge(scores, m_sorted.SortedT2df, how='inner', sort=False, on=['StudyName'])
	dfT2Sorted['ADC_QC'] = dfT2Sorted['Score']
	dfT2Sorted['Site'] = 'A'  # Mark as external/Site A for splitting logic
	
	# Process ADC Sorted
	m_sorted.SortedADCdf['StudyName'] = m_sorted.SortedADCdf['StudyName'].astype(str).str[-2:]
	dfADCSorted = pd.merge(scores, m_sorted.SortedADCdf, how='inner', sort=False, on=['StudyName'])
	dfADCSorted['ADC_QC'] = dfADCSorted['Score']
	dfADCSorted['Site'] = 'A'  # Mark as external/Site A for splitting logic
	
	print(f"Loaded {len(dfT2Sorted)} T2 sorted records, {len(dfADCSorted)} ADC sorted records")
	
	return dfT2Sorted, dfADCSorted


def UnderSample(df):
	Y = df['ADC_QC_Binary']
	rus = RandomUnderSampler(
		sampling_strategy='auto',
		random_state=0,
		replacement=True
	)
	df, y = rus.fit_resample(df, Y)
	return df


def SplitData(df, SplitMode='AB', dfsample='All', write_mode=1):
	"""
	Splits the data according to the requirement:
	1. Validation Set: 20% of Site A (External) ONLY.
	2. Train/Test Pool: Remaining 80% of Site A + 100% of Site B (Internal).
	"""
	
	df_A = df[df['Site'] == 'A'].copy()
	df_B = df[df['Site'] == 'B'].copy()

	if df_A.empty:
		raise ValueError("No Site A (External) data found to create Validation split.")

	unique_study_data_A = df_A.groupby('StudyID')['ADC_QC'].first().reset_index()

	train_pool_ids_A, val_ids_A = train_test_split(
		unique_study_data_A['StudyID'],
		test_size=0.2,
		stratify=unique_study_data_A['ADC_QC'],
		random_state=42
	)
	# Identify IDs in Site B that were selected for the Site A Validation set
	contaminated_ids = df_B[df_B['StudyID'].isin(val_ids_A)]['StudyID'].unique()
	if len(contaminated_ids) > 0:
		print(f"REPORT: Eliminating {len(contaminated_ids)} Site B records sharing IDs with Validation.")
		df_B = df_B[~df_B['StudyID'].isin(contaminated_ids)]
		
	df_val = df_A[df_A['StudyID'].isin(val_ids_A)].copy()
	df_A_pool = df_A[df_A['StudyID'].isin(train_pool_ids_A)].copy()
	df_test_train = pd.concat([df_A_pool, df_B], ignore_index=True)
	
	val_sites = df_val['Site'].unique()
	if len(val_sites) > 1 or 'A' not in val_sites:
		print(f"CRITICAL ERROR: Validation set contains non-Site A data: {val_sites}")

	print(f"Validation Set (A only): {len(df_val)} records")
	print(f"Train/Test Pool (Mixed A+B): {len(df_test_train)} records")
	overlapping_ids = df_val[df_val['StudyID'].isin(df_test_train['StudyID'])]['StudyID'].unique()
	
	if len(overlapping_ids) > 0:
		print("CRITICAL ERROR: Validation set is contaminated with Test/Train pool data!")
		print(f"Contaminated StudyIDs (Shared across Site A/B): {overlapping_ids.tolist()}")
		
	return df_test_train, df_val


def SaveCsv(dfTest, dfVal, SplitMode, dftype, paths, date_str):
	if dftype == 'T2':
		root = paths['T2out']
	elif dftype == 'ADC':
		root = paths['ADCout']
	elif dftype == 'DWI':
		root = paths['DWIout']

	out_dir = os.path.join(root, SplitMode)
	os.makedirs(out_dir, exist_ok=True)

	dfTest.to_csv(
		os.path.join(out_dir, f"{dftype}dfTestTrain-{date_str}.csv"),
		index=False
	)
	dfVal.to_csv(
		os.path.join(out_dir, f"{dftype}dfVal-{date_str}.csv"),
		index=False
	)


def CreateDataFolds(df, SplitMode, dftype, paths, date_str, kfolds, dfSorted=None, use_sorted='none'):
	"""
	Creates K-fold splits with optional sorted data augmentation.
	
	Parameters:
		use_sorted: 'none', 'train', or 'all'
			- 'train': Sorted data added to training folds only (post-split augmentation)
			- 'all': Sorted data was already merged before split (no action needed here)
	"""
	dfTest = {}
	dfTrain = {}

	for fold in range(kfolds):
		# Filter based on the 'Fold' column assigned in the run() function
		fold_train = df[df['Fold'] != fold].copy()
		fold_test = df[df['Fold'] == fold].copy()
		
		fold_test_A = fold_test[fold_test['Site'] == 'A']
		
		# Apply sorted data augmentation ONLY for 'train' mode (post-split)
		if use_sorted == 'train' and dfSorted is not None and not dfSorted.empty:
			fold_train = pd.concat([fold_train, dfSorted], ignore_index=True)
			print(f"  Fold {fold}: Added {len(dfSorted)} sorted records to training set")
		
		dfTrain[str(fold)] = fold_train
		dfTest[str(fold)] = fold_test_A

		print(f"Fold {fold}:")
		print(f"Train set shape: {dfTrain[str(fold)].shape}, Test set shape: {dfTest[str(fold)].shape}")
		print(f"Train set StudyIDs: {dfTrain[str(fold)]['StudyName'].nunique()}")
		print(f"Test set StudyIDs: {dfTest[str(fold)]['StudyName'].nunique()}")

		overlap = dfTrain[str(fold)]['StudyID'].isin(dfTest[str(fold)]['StudyID']).any()
		if overlap:
			print(f"Fold {fold} is contaminated with test set")
		else:
			print(f"Fold {fold} is clean")
			
		test_sites = dfTest[str(fold)]['Site'].unique()
		if len(test_sites) > 0 and (len(test_sites) > 1 or 'A' not in test_sites):
			 print(f"Fold {fold} Test Set contains non-Site A data: {test_sites}")
		
		print("---")

		SaveCsv(dfTrain[str(fold)], dfTest[str(fold)], SplitMode, dftype, paths, date_str)
		
		# Check for contamination with current test fold
		if use_sorted == 'train' and dfSorted is not None and not dfSorted.empty:
			test_ids = fold_test['StudyID'].unique()
			sorted_overlap = dfSorted[dfSorted['StudyID'].isin(test_ids)]['StudyID'].unique()
			if len(sorted_overlap) > 0:
					print(f"WARNING: Fold {fold} - Removing {len(sorted_overlap)} sorted records overlapping with test")
			dfSorted = dfSorted[~dfSorted['StudyID'].isin(test_ids)]

	fold_train = pd.concat([fold_train, dfSorted], ignore_index=True)
	return dfTest, dfTrain


def WriteDataframe(dfTest, dfTrain, dfSorted, dftype, write_mode, SplitMode, paths, kfolds, write_pngs=True):
	"""
	Orchestrates writing the actual image datasets to disk.
	write_pngs: If False, skips file writing (metadata only).
	"""
	if dftype == 'T2':
		root = paths['T2out']
	elif dftype == 'ADC':
		root = paths['ADCout']
	elif dftype == 'DWI':
		root = paths['DWIout']
	
	if not write_pngs:
		print(f"Skipping dataset image write for {dftype} (write_pngs=False)")
		return

	fold = 0
	if write_pngs:
		while fold < kfolds:
			print('Writing ' + dftype + '-> ' + root + '\\\\' + SplitMode)
			DI_WriteFiles.WriteFiles(dfTrain[str(fold)], dfTest[str(fold)], dftype, fold)
	
			fold = fold + 1


# -----------------------------------------------------------------------------
# Main Function 
# -----------------------------------------------------------------------------

def run(T2dfScored, ADCdfScored, DWIdfScored, write_pngs=True, use_sorted_data='none', SplitMode='AB', style='DF'):
	"""
	Main execution function for creating data folds.
	
	Parameters:
		T2dfScored (pd.DataFrame): T2 scored dataframe from previous pipeline step
		ADCdfScored (pd.DataFrame): ADC scored dataframe from previous pipeline step
		DWIdfScored (pd.DataFrame): DWI scored dataframe from previous pipeline step
		write_pngs (bool): If True, generates PNG images; if False, CSV metadata only
		use_sorted_data (str): 'none' | 'train' | 'all'
			- 'none': No sorted data (default)
			- 'train': Add sorted data to training folds only (post-split augmentation)
			- 'all': Merge sorted data BEFORE split (treated as Site A, split 80/20)
		SplitMode (str): Split mode ('AB', 'A', 'B', 'ABhalf')
		style (str): Dataset style key ('DF', 'legacy', etc.) - must match DI_initialize.py
	"""
	print(f"\n{'='*60}")
	print("DI_CreateDataFolds Execution")
	print(f"{'='*60}")
	print(f"Dataset Style: {style}")
	print(f"Write PNGs: {write_pngs}")
	print(f"Use Sorted Data: {use_sorted_data}")
	print(f"SplitMode: {SplitMode}")
	print(f"{'='*60}\n")
	
	# Extract dataset-specific paths from config
	if style not in cfg.dataset_paths:
		raise ValueError(f"Unknown dataset style '{style}'. Available: {list(cfg.dataset_paths.keys())}")
	
	paths = cfg.dataset_paths[style]
	
	# Get global parameters
	kfolds = cfg.kfolds
	date_str = cfg.date_str
	write_mode = cfg.write_mode
	
	# Load sorted data if requested
	dfT2Sorted, dfADCSorted = LoadSortedData(use_sorted=use_sorted_data)
	
	# For 'all' mode: Merge sorted data BEFORE the split (early merge)
	if use_sorted_data == 'all':
		if not dfT2Sorted.empty:
			print(f"Merging {len(dfT2Sorted)} T2 sorted records into main dataset (pre-split)")
			T2dfScored = pd.concat([T2dfScored, dfT2Sorted], ignore_index=True)
		if not dfADCSorted.empty:
			print(f"Merging {len(dfADCSorted)} ADC sorted records into main dataset (pre-split)")
			ADCdfScored = pd.concat([ADCdfScored, dfADCSorted], ignore_index=True)
		
		# After merging, clear the sorted dataframes to prevent double-addition
		dfT2Sorted = pd.DataFrame()
		dfADCSorted = pd.DataFrame()
		
		#eliminate the no map and double map (ambiguous) entries
		ADCdfScored = ADCdfScored[ADCdfScored['qc_slice_0'].notna() & (ADCdfScored['qc_slice_0'] != '')]
		T2dfScored = T2dfScored[T2dfScored['qc_slice_0'].notna() & (T2dfScored['qc_slice_0'] != '')]
	# Merge T2 and ADC scored data on common fields
	df = pd.merge(
		ADCdfScored[['StudyName', 'ADC_QC', 'Site', 'StudyID']],
		T2dfScored[['StudyName', 'ADC_QC', 'Site', 'StudyID']],
		how='inner',
		sort=False,
		on=['StudyName', 'ADC_QC', 'Site', 'StudyID']
		
	)
	
	# Shuffle rows
	df = df.sample(frac=1).reset_index(drop=True)
	
	# 	# Create primary split (Train/Test pool vs Validation)
	# If use_sorted='all', sorted data is now included in df and will be split
	dfTestIDPool, dfValID = SplitData(df, SplitMode=SplitMode)

	# 2. MASTER FOLD ASSIGNMENT
	unique_pool_studies = dfTestIDPool.groupby('StudyID')['ADC_QC'].first().reset_index()
	sgkf = StratifiedGroupKFold(n_splits=kfolds, shuffle=True, random_state=3)
	
	unique_pool_studies['Fold'] = -1
	X_p, y_p, g_p = unique_pool_studies.drop(['ADC_QC', 'StudyID'], axis=1), unique_pool_studies['ADC_QC'], unique_pool_studies['StudyID']

	for fold, (_, test_idx) in enumerate(sgkf.split(X_p, y_p, groups=g_p)):
		unique_pool_studies.loc[test_idx, 'Fold'] = fold
	
	fold_assignments = unique_pool_studies[['StudyID', 'Fold']]

	# Per-modality train/val splits
	T2TestTrain = pd.merge(T2dfScored, dfTestIDPool[['StudyID']], how='inner', on='StudyID')
	T2TestTrain = pd.merge(T2TestTrain, fold_assignments, how='inner', on='StudyID')

	ADCTestTrain = pd.merge(ADCdfScored, dfTestIDPool[['StudyID']], how='inner', on='StudyID')
	ADCTestTrain = pd.merge(ADCTestTrain, fold_assignments, how='inner', on='StudyID')

	T2Val = pd.merge(
		T2dfScored,
		dfValID,
		how='inner',
		sort=False,
		on=['StudyName', 'StudyID', 'ADC_QC', 'Site']
	)

	ADCVal = pd.merge(
		ADCdfScored,
		dfValID,
		how='inner',
		sort=False,
		on=['StudyName', 'StudyID', 'ADC_QC', 'Site']
	)

	SaveCsv(T2TestTrain, T2Val, SplitMode, 'T2', paths, date_str)
	SaveCsv(ADCTestTrain, ADCVal, SplitMode, 'ADC', paths, date_str)

	# Create K-folds with sorted data handling
	# For 'train' mode: dfT2Sorted/dfADCSorted will be added to training folds
	# For 'all' mode: sorted data is already in T2TestTrain/ADCTestTrain, so dfT2Sorted/dfADCSorted are empty
	dfT2Test, dfT2Train = CreateDataFolds(
		T2TestTrain, SplitMode, 'T2', paths, date_str, kfolds,
		dfSorted=dfT2Sorted, 
		use_sorted=use_sorted_data
	)
	dfADCTest, dfADCTrain = CreateDataFolds(
		ADCTestTrain, SplitMode, 'ADC', paths, date_str, kfolds,
		dfSorted=dfADCSorted, 
		use_sorted=use_sorted_data
	)
	
	# Write datasets (PNGs)
	# These calls write ALL K-fold train/test pngs via internal loop in WriteDataframe()
	WriteDataframe(dfT2Test, dfT2Train, dfT2Sorted, 'T2', write_mode, SplitMode, paths, kfolds, write_pngs=write_pngs)
	WriteDataframe(dfADCTest, dfADCTrain, dfADCSorted, 'ADC', write_mode, SplitMode, paths, kfolds, write_pngs=write_pngs)

	# Write the validation set (separate from K-folds)
	if write_pngs:
		empty_df = pd.DataFrame(columns=T2Val.columns)
		DI_WriteFiles.WriteFiles(T2Val, empty_df, 'T2', 'Val')
		DI_WriteFiles.WriteFiles(ADCVal, empty_df, 'ADC', 'Val')
	else:
		print("Skipping Validation set image write (write_pngs=False)")
	
	print(f"\n{'='*60}")
	print("DI_CreateDataFolds Execution Complete")
	print(f"{'='*60}\n")