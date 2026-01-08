# -*- coding: utf-8 -*-

# =============================================================================
# USER: CHANGE ONLY THE TWO PATHS DIRECTLY BELOW.
# Set BASE_DIR to where you want all outputs/models.
# Set DICOM_DIR to where your raw DICOM studies live (single‑study / default).
# =============================================================================

BASE_DIR = r'C:\Users\jbren\Documents\QCMRI_DI'
DICOM_DIR = r'C:\Users\jbren\Documents\diskD\deidentified dicom files'

# =============================================================================
# Initialization script for the prostate MRI QC / deep learning pipeline.
#
# This script:
# - Uses BASE_DIR and DICOM_DIR (set above) to configure the pipeline.
# - Builds a folder hierarchy under BASE_DIR:
#
#   BASE_DIR/
#     Output/
#       <DatasetName>/   (for each configured dataset)
#         Dataframe/
#         ImagePngs/
#         Montage/T2, ADC, DWI/
#         Midslice/T2, ADC, DWI/
#         T2/, ADC/, DWI/
#     Model/
#       Weights/
#       Models/
#
# - Ensures all required directories for all datasets exist (or creates them).
# - Ensures required Python packages are installed via pip.
# =============================================================================

import os
import sys
from pip._internal import main as pipmain
from datetime import datetime

# ===== PIPELINE PARAMETERS (Development only – DO NOT CHANGE UNLESS NEEDED) ==

TARGET_B_VALUE = 1400
KFOLDS = 5
WRITE_MODE = 2
NUM_MID_SLICES = 10
SPLIT = 'A'
DATE_STR = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
BATCH_SZ = 50
NUM_CLASSES = 3
THRESHOLD = 0.4304
COMPUTE_GLOBAL_HISTOGRAMS = True
# Slice-routing rules: per WRITE_MODE, per organ -> list of ranges.
# Use half-open intervals [start, stop) like Python range().
# Encodes boundary logic (e.g., Mode 2 overlaps) directly in config.
SLICE_RULES = {
    0: {  # binary, legacy fixed 10 slices
        'Bladder': [(0, 3)],
        'Prostate': [(3, 7)],
        'Rectum': [(7, 10)],
    },
    1: {  # 3-class, legacy fixed 10 slices
        'Bladder': [(0, 3)],
        'Prostate': [(3, 7)],
        'Rectum': [(7, 10)],
    },
    2: {  # 3-class, overlaps allowed intentionally (dynamic max based on NUM_MID_SLICES)
        'Bladder': [(0, 6)],
        'Prostate': [(4, 9)],
        'Rectum': [(8, NUM_MID_SLICES)], 
    }
}
# MODE:
# 'single'   -> user-oriented, rating a single DICOM study (uses DICOM_DIR directly)
# 'dataframe' -> dev mode, building dataframes for one or more datasets
MODE = 'dataframe'
SCORES_PATH=r'C:\Users\jbren\Documents\QCMRI_DI\nih outside NIH quality scores .csv'
DL_PNG_PATH=r'I:\My Drive'

# Configured datasets:
# key: style identifier used in code (e.g. 'legacy', 'DF')
# value: dict with dataset folder name under Output and image root
DATASETS = {
	# Legacy scored A/B cohort
	'legacy': {
		'name': 'LegacyAB',
		'image_dir': r'C:\Users\jbren\Documents\MRI_quality'
	},
	# New de-identified cohort
	'DF': {
		'name': 'NewC',
		'image_dir': r'C:\Users\jbren\Documents\diskD\deidentified dicom files',
	},
}

# ===== DERIVED PATHS (GLOBAL, AUTO) ==================================

# Top-level output root
OUTPUT_DIR = os.path.join(BASE_DIR, 'Output')

# Model hierarchy (no modality split inside Models/)
MODEL_DIR = os.path.join(BASE_DIR, 'Model')
WEIGHTS_DIR = os.path.join(MODEL_DIR, 'Weights')
MODELS_DIR = os.path.join(MODEL_DIR, 'Models')

# ===== PACKAGES (IMPORT NAME -> PIP NAME) ============================

REQUIRED_PACKAGES = {
	'pydicom': 'pydicom',
	'torch': 'torch',
	'torchvision': 'torchvision',
	'PIL': 'Pillow',  # PIL import, Pillow pip package
	'sklearn': 'scikit-learn',
	'imblearn': 'imbalanced-learn',
	'skimage': 'scikit-image',
	'cv2': 'opencv-python',
	'matplotlib': 'matplotlib',
}


def _ensure_package(import_name, pip_name):
	try:
		__import__(import_name)
	except ImportError:
		print(f"{import_name} not found. Installing '{pip_name}' via pip...")
		try:
			pipmain(['install', pip_name])
			__import__(import_name)
			print(f"{import_name} ({pip_name}) installed successfully.")
		except Exception as e:
			print(f"ERROR: Failed to install '{pip_name}': {e}")
			sys.exit(1)


def _ensure_dir(path):
	"""Ensure directory exists; create it or exit on failure."""
	try:
		if not os.path.isdir(path):
			os.makedirs(path, exist_ok=True)
	except Exception as e:
		print(f"ERROR: Could not create directory '{path}': {e}")
		sys.exit(1)


class cfg:

	def __init__(self):
		# User roots
		self.base_dir = BASE_DIR
		self.image_dir = DICOM_DIR  # default single-study root
		self.scores_path= SCORES_PATH
		self.dl_png_path= DL_PNG_PATH
		# Mode and dataset metadata
		self.mode = MODE
		self.datasets = DATASETS  # style -> {name, image_dir}

		# Global output roots
		self.output_dir = OUTPUT_DIR

		# Models (no modality split)
		self.model_dir = MODEL_DIR
		self.weights_dir = WEIGHTS_DIR
		self.models_dir = MODELS_DIR

		# Dataset-specific paths: style -> dict of paths
		self.dataset_paths = {}

		for style_key, meta in self.datasets.items():
			dataset_name = meta['name']
			dataset_root = os.path.join(self.output_dir, dataset_name)

			df_dir = os.path.join(dataset_root, 'Dataframe')
			imagepngs_dir = os.path.join(dataset_root, 'ImagePngs')

			montage_dir = os.path.join(dataset_root, 'Montage')
			mids_dir = os.path.join(dataset_root, 'Midslice')

			montage_T2_dir = os.path.join(montage_dir, 'T2')
			montage_ADC_dir = os.path.join(montage_dir, 'ADC')
			montage_DWI_dir = os.path.join(montage_dir, 'DWI')
			
			histogram_dir = os.path.join(dataset_root, 'Histograms')
			histogram_T2_dir = os.path.join(histogram_dir, 'T2')
			histogram_ADC_dir = os.path.join(histogram_dir, 'ADC')
			histogram_DWI_dir = os.path.join(histogram_dir, 'DWI')

			mids_T2_dir = os.path.join(mids_dir, 'T2')
			mids_ADC_dir = os.path.join(mids_dir, 'ADC')
			mids_DWI_dir = os.path.join(mids_dir, 'DWI')

			T2_out_dir = os.path.join(dataset_root, 'T2')
			ADC_out_dir = os.path.join(dataset_root, 'ADC')
			DWI_out_dir = os.path.join(dataset_root, 'DWI')

			paths = {
				'root': dataset_root,
				'df_dir': df_dir,
				'imagepngs_dir': imagepngs_dir,
				'montage_dir': montage_dir,
				'mids_dir': mids_dir,
				'montage_T2_dir': montage_T2_dir,
				'montage_ADC_dir': montage_ADC_dir,
				'montage_DWI_dir': montage_DWI_dir,
				'histogram_dir': histogram_dir,
				'histogram_T2_dir': histogram_T2_dir,
				'histogram_ADC_dir': histogram_ADC_dir,
				'histogram_DWI_dir': histogram_DWI_dir,
				'mids_T2_dir': mids_T2_dir,
				'mids_ADC_dir': mids_ADC_dir,
				'mids_DWI_dir': mids_DWI_dir,
				'T2out': T2_out_dir,
				'ADCout': ADC_out_dir,
				'DWIout': DWI_out_dir,
			}
			self.dataset_paths[style_key] = paths

		# Parameters
		self.compute_global_histograms = COMPUTE_GLOBAL_HISTOGRAMS
		self.target_b_value = TARGET_B_VALUE
		self.kfolds = KFOLDS
		self.write_mode = WRITE_MODE
		self.Num_Mid_Slices = NUM_MID_SLICES
		self.Split = SPLIT
		self.date_str = DATE_STR
		self.BatchSz = BATCH_SZ
		self.num_classes = NUM_CLASSES
		self.threshold = THRESHOLD
		self.slice_rules = SLICE_RULES
		# Check default DICOM location for single-study mode
		if not os.path.isdir(self.image_dir):
			print(f"ERROR: DICOM directory does not exist: {self.image_dir}")
			sys.exit(1)

		# Ensure global dirs
		for d in [
			self.base_dir,
			self.output_dir,
			self.model_dir,
			self.weights_dir,
			self.models_dir,
			self.dl_png_path,
		]:
			_ensure_dir(d)

		# Ensure all dataset-specific dirs
		for style_key, paths in self.dataset_paths.items():
			for d in paths.values():
				_ensure_dir(d)

		# Ensure packages
		for import_name, pip_name in REQUIRED_PACKAGES.items():
			_ensure_package(import_name, pip_name)