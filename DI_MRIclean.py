# -*- coding: utf-8 -*-


## @file DI_MRIclean.py
#  @brief Organizes and validates raw MRI directory structures for downstream processing.
#
#  @details
#  ### General Description
#  This script is the first processing step in the pipeline. It scans a root directory 
#  to identify study folders and sorts their subdirectories into specific modalities 
#  (T2, ADC, DWI). It handles different folder hierarchies ('styles') and flags 
#  ambiguous or missing data.
#
#  ### Directory Structure Assumptions
#  The script behavior depends on the `style` parameter:
#
#  **1. DF Style (Default)**
#  Assumes a nested structure: `Root/StudyID/Date/Series`
#  - **StudyID**: Extracted from the `StudyID` folder name (parent of `Date`).
#  - **Date**: The immediate subdirectory of `StudyID`. Used as the primary key.
#  - **Series**: Immediate subdirectories of `Date` (e.g., `Root/12345/20251117/T2_AX`).
#
#  **2. Legacy Style**
#  Assumes a flatter structure: `Root/StudyKey/Useless/Series`
#  - **StudyKey**: The immediate subdirectory of `Root`. Used as the primary key.
#  - **Series**: Located exactly two levels down from `StudyKey` (grandchildren).
#  - **Site**: Derived downstream (in `DI_MRIDataFrame`) from the `StudyKey` suffix.
#
#  ### How it Works
#  The process is executed via the `run()` method:
#  1. **@ref scan_studies**: 
#     - Iterates through the root directory based on the selected `style`.
#     - Validates folder names (e.g., checks for 8-digit dates in DF style).
#     - Populates `study_dict` with valid paths and `flagged_studies` with invalid ones.
#  2. **@ref sort_series**:
#     - inspects subdirectories for each valid study.
#     - Classifies series into T2, ADC, or DWI based on keyword matching (e.g., 'ADC', 'APPARENT', 'AX T2').
#     - Populates `*right_map` (valid), `*no_map` (missing), and `*two_maps` (duplicate).
#
#  ### Outputs (Class Attributes)
#  The `SortMRI` object populates these dictionaries for use by `DI_MRIDataFrame`:
#  - **Valid Maps** (`T2right_map`, etc.): `{Key: Path}` for studies with exactly one valid series.
#  - **Missing Maps** (`T2no_map`, etc.): Studies with zero matching series.
#  - **Ambiguous Maps** (`T2two_maps`, etc.): Studies with >1 matching series.
#
#  @author jbren
#  @date Created on Sat Jan 3 14:54:29 2026

import DI_initialize
from pathlib import Path
from collections import Counter


class SortMRI:

	def __init__(self, image_dir=None, style='DF'):
		"""
		style : 'DF' (default, new dataset layout)
		reserved for future 'legacy' mode if needed.
		"""
		self.style = style

		if image_dir:
			self.image_dir = Path(image_dir)
		else:
			cfg = DI_initialize.cfg()
			# Prefer a dataset-specific image_dir if defined for this style; otherwise default
			dataset_meta = cfg.datasets.get(self.style, {})
			image_dir = dataset_meta.get('image_dir', cfg.image_dir)
			self.image_dir = Path(image_dir)

		# ADC maps
		self.ADCno_map = {}
		self.ADCtwo_maps = {}
		self.ADCright_map = {}

		# T2 maps
		self.T2no_map = {}
		self.T2two_maps = {}
		self.T2right_map = {}

		# DWI maps
		self.DWIno_map = {}
		self.DWItwo_maps = {}
		self.DWIright_map = {}

		self.study_dict = {}
		self.full_dict = {}
		self.flagged_studies = {}

	def scan_studies(self):
		"""Step 1: Find all potential study directories and flag non‑conforming ones."""
		print(f"Scanning for studies in: {self.image_dir}...")

		self.full_dict = {}
		self.study_dict = {}
		self.flagged_studies = {}

		if self.style == 'DF':
			# DF-style scanning: study_dir / date_dir
			study_dirs = [p for p in self.image_dir.iterdir() if p.is_dir()]
			for study_dir in study_dirs:
				date_dirs = [p for p in study_dir.iterdir() if p.is_dir()]
				for date_dir in date_dirs:
					# key: date folder name (e.g. '20251117')
					key = date_dir.name
					self.full_dict[key] = date_dir

			# Filter: 8‑digit date OR has subfolders
			filtered_dict = {}
			flagged = {}
			for key, study in self.full_dict.items():
				has_subdirs = any(x.is_dir() for x in study.iterdir())
				is_date_format = len(study.name) == 8 and study.name.isdigit()
				if is_date_format or has_subdirs:
					filtered_dict[key] = study
				else:
					flagged[key] = study

			self.study_dict = filtered_dict
			self.flagged_studies = flagged

			# Optional: report duplicated date folder names (across studies)
			date_names = [p.name for p in self.study_dict.values()]
			date_counts = Counter(date_names)
			duplicate_dates = {d: c for d, c in date_counts.items() if c > 1}
			if duplicate_dates:
				print(f"\nNote: {len(duplicate_dates)} date folder names appear under multiple studies:")
				for date_name, count in duplicate_dates.items():
					print(f" Date '{date_name}' appears {count} times:")
					for key, path in self.study_dict.items():
						if path.name == date_name:
							print(f" - {key}: {path}")

		elif self.style == 'legacy':
			# Legacy-style scanning:
			# 1. Find the study name (Level 1 folders: Root \ StudyKey)
			root = Path(self.image_dir)
			
			if not root.exists():
				print(f"Error: {root} does not exist.")
				return

			# Treat every immediate subdirectory as a Study
			subdirs = [p for p in root.iterdir() if p.is_dir()]
			
			for p in subdirs:
				self.study_dict[p.name] = p
				self.full_dict[p.name] = p

		else:
			print(f"WARNING: style '{self.style}' is not implemented; defaulting to DF-style scanning.")
			self.style = 'DF'
			return self.scan_studies()

		print(f"Total potential studies (full_dict): {len(self.full_dict)}")
		print(f"Studies passing filter (study_dict): {len(self.study_dict)}")
		print(f"Flagged (non‑matching) studies: {len(self.flagged_studies)}")
		if self.flagged_studies:
			print("\n⚠ Flagged study folders (may be empty or malformed):")
			for key, path in self.flagged_studies.items():
				print(f" {key}: {path}")

	def sort_series(self):
		"""Step 2: Classify images within the found studies"""
		if not self.study_dict:
			print("No studies found. Did you run scan_studies()?")
			return

		adc_dict, t2_dict, dwi_dict = {}, {}, {}

		for study_id, study_path in self.study_dict.items():
			
			if self.style == 'legacy':
				# Step 3: Search the full file paths for the correct modality
				# Pattern: Study \ Useless \ Series
				# We look for folders exactly 2 levels down (Grandchildren)
				series_dirs = [p for p in study_path.glob("*/*") if p.is_dir()]
			else:
				# DF style: expect series to be immediate subfolders
				series_dirs = [x for x in study_path.iterdir() if x.is_dir()]

			# ADC logic
			adc_dict[study_id] = [
				str(s) for s in series_dirs
				if 'ADC' in s.name.upper() or 'APPARENT' in s.name.upper()
			]

			# T2 logic: prioritize "ax" + "t2"
			t2_explicit = [
				str(s) for s in series_dirs
				if 'AX' in s.name.upper() and 'T2' in s.name.upper()
			]

			if t2_explicit:
				t2_dict[study_id] = t2_explicit
			else:
				t2_dict[study_id] = [
					str(s) for s in series_dirs
					if 'T2' in s.name.upper()
				]

			# DWI logic
			dwi_dict[study_id] = [
				str(s) for s in series_dirs
				if 'DWI' in s.name.upper() and 'ADC' not in s.name.upper()
			]

		self.ADCno_map = {key: val for key, val in adc_dict.items() if len(val) < 1}
		self.ADCtwo_maps = {key: val for key, val in adc_dict.items() if len(val) > 1}
		self.ADCright_map = {key: val[0] for key, val in adc_dict.items() if len(val) == 1}

		self.T2no_map = {key: val for key, val in t2_dict.items() if len(val) < 1}
		self.T2two_maps = {key: val for key, val in t2_dict.items() if len(val) > 1}
		self.T2right_map = {key: val[0] for key, val in t2_dict.items() if len(val) == 1}

		self.DWIno_map = {key: val for key, val in dwi_dict.items() if len(val) < 1}
		self.DWItwo_maps = {key: val for key, val in dwi_dict.items() if len(val) > 1}
		self.DWIright_map = {key: val[0] for key, val in dwi_dict.items() if len(val) == 1}

	def run(self):
		self.scan_studies()
		self.sort_series()
		self._print_summary()

	def _print_summary(self):
		print(f"\n✓ ADC: {len(self.ADCright_map)} correct, {len(self.ADCno_map)} missing, {len(self.ADCtwo_maps)} duplicates")
		print(f"✓ T2: {len(self.T2right_map)} correct, {len(self.T2no_map)} missing, {len(self.T2two_maps)} duplicates")
		print(f"✓ DWI: {len(self.DWIright_map)} correct, {len(self.DWIno_map)} missing, {len(self.DWItwo_maps)} duplicates")
		print(f"⚑ Flagged studies needing manual review")