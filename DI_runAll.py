# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 01:15:43 2025

@author: jbren
"""

import DI_MRIclean
import DI_MRIDataFrame
import DI_initialize
import DI_CreateDataFolds

# def RunPipeline():
"""
Executes the MRI processing pipeline sequentially for each configured dataset:
1. Directory Scanning & Sorting (SortMRI)
2. Metadata Extraction (MRIDataFrame)
3. CSV Export (SaveDfs)
4. Data Fold Creation (CreateDataFolds)
"""
print("--- Starting MRI Processing Pipeline ---")

cfg = DI_initialize.cfg()

# --- Legacy dataset pass ---
# if 'legacy' in cfg.datasets:
# 	print("\n=== Processing LEGACY dataset ===")
# 	legacy_meta = cfg.datasets['legacy']
# 	legacy_image_dir = legacy_meta.get('image_dir', cfg.image_dir)
# 	
# 	# Step 1: Sort DICOM directories
# 	sorter_legacy = DI_MRIclean.SortMRI(image_dir=legacy_image_dir, style='legacy')
# 	sorter_legacy.run()
# 	
# 	# Step 2: Extract metadata and attach scores
# 	legacy_processor = DI_MRIDataFrame.MRIDataFrame(style='legacy')
# 	legacy_processor.ProcessAll(sorter_legacy, modality='All', montage='False')
# 	
# 	# Step 3: Save dataframes to CSV
# 	legacy_processor.SaveDfs()
	
	# Step 4: Create data folds
	# For 'legacy' style: use scored dataframes (populated by AttachScores in ProcessAll)
# 	DI_CreateDataFolds.run(
# 		T2dfScored=legacy_processor.T2dfScored,
# 		ADCdfScored=legacy_processor.ADCdfScored,
# 		DWIdfScored=legacy_processor.DWIdfScored,
# 		write_pngs=True,
# 		use_sorted_data='none',
# 		SplitMode='AB',
# 		style='legacy'
# 	)
# 	
# 	# --- New DF dataset pass ---
if 'DF' in cfg.datasets:
		print("\n=== Processing NEW DF dataset ===")
		df_meta = cfg.datasets['DF']
		df_image_dir = df_meta.get('image_dir', cfg.image_dir)
		
		# Step 1: Sort DICOM directories
		sorter_df = DI_MRIclean.SortMRI(image_dir=df_image_dir, style='DF')
		sorter_df.run()
		
		# Step 2: Extract metadata
		df_processor = DI_MRIDataFrame.MRIDataFrame(style='DF')
		df_processor.ProcessAll(sorter_df, modality='All', montage='True')
		
		# Step 3: Save dataframes to CSV
		df_processor.SaveDfs()
		
# 		# Step 4: Create data folds
# 		# For 'DF' style: use raw dataframes (no scoring in ProcessAll)
# 		DI_CreateDataFolds.run(
# 			T2dfScored=df_processor.T2df,
# 			ADCdfScored=df_processor.ADCdf,
# 			DWIdfScored=df_processor.DWIdf,
# 			write_pngs=False,
# 			use_sorted_data='none',
# 			SplitMode='AB',
# 			style='DF'
# 		)
# 	
print("\n--- Pipeline Execution Complete ---")

# RunPipeline()