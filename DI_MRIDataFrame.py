# -*- coding: utf-8 -*-
## @file DI_MRIDataFrame.py
#  @brief Central aggregation and reporting module for the MRI QC Pipeline.
#
#  @details
#  ### General Description
#  This script acts as the central data aggregation module. It converts sorted lists of 
#  DICOM directories (provided by a sorter object) into structured Pandas DataFrames. 
#  It performs metadata extraction, runs PI-RADS compliance checks on every series, 
#  generates summary statistics, and optionally creates visual montages.
#
#  ### How it Works
#  The script is primarily driven by the @ref ProcessAll method.
#  1. **Configuration**: Initializes output paths based on the `style` ('legacy' or 'DF').
#  2. **Iteration**: Loops through modalities (T2, ADC, DWI).
#  3. **Extraction**: Calls @ref Dicom2Df to read DICOM headers using `DI_ReadDicom`.
#  4. **Validation**: Runs `DI_PiradsCompliance` to validate geometry against reference standards.
#  5. **Visualization**: Optionally generates 4x4 PNG montages using `DI_DICOM2PNG`.
#  6. **Scoring**: If `style='legacy'`, merges technical data with external QC scores via `AttachScores`.
#  7. **Export**: Writes processed dataframes to CSVs via `SaveDfs`.
#
#  ### Dependencies & Subsidiary Scripts
#  - **DI_ReadDicom**: Extracts sorted slice paths and geometric attributes.
#  - **DI_PiradsCompliance**: Validates geometry/acquisition parameters.
#  - **SI_QCUtilities**: Handles file system scanning (`GetFiles`).
#  - **DI_DICOM2PNG**: Generates the .png montages.
#  - **DI_initialize**: Provides the global configuration object (`cfg`).
#
#  ### Inputs
#  The class relies on two primary inputs:
#  - **cfg (Initialization Object)**: Contains `dataset_paths`, `date_str`, `Num_Mid_Slices`, and `scores_path`.
#  - **mri_sorter (Sorter Object)**: Passed to `ProcessAll`. Contains:
#     - `*right_map`: Dictionary of `{StudyKey: FolderPath}`.
#     - `*no_map`: List of missing studies.
#     - `*two_maps`: List of ambiguous studies.
#
#  ### Outputs
#  - **CSVs**: `T2df_*.csv`, `ADCdf_*.csv`, `DWIdf_*.csv` (and `*Scored_*.csv` in legacy mode).
#  - **Images**: 4x4 PNG montages (if `montage='True'`).
#
#  @author jbren
#  @date Created on Mon Dec 29 00:34:11 2025
import pandas as pd
from pathlib import Path
import os
import DI_ReadDicom
import SI_QCUtilities
import DI_initialize
import DI_PiradsCompliance
import DI_DICOM2PNG
# import DF_MRIclean_sorted # for building sorted T2/ADC maps

class MRIDataFrame:

	def __init__(self, style='DF'):
		"""
		style: dataset/style key matching cfg.dataset_paths (e.g. 'legacy', 'DF')
		"""
		# Load global config
		self.cfg = DI_initialize.cfg()
		self.style = style

		if self.style not in self.cfg.dataset_paths:
			raise ValueError(f"Unknown style '{self.style}'. Available: {list(self.cfg.dataset_paths.keys())}")

		# Per-style dataset paths
		paths = self.cfg.dataset_paths[self.style]

		# Store commonly used paths
		self.dataset_root = paths['root']
		self.df_dir = paths['df_dir']
		self.imagepngs_dir = paths['imagepngs_dir']
		self.montage_T2_dir = paths['montage_T2_dir']
		self.montage_ADC_dir = paths['montage_ADC_dir']
		self.montage_DWI_dir = paths['montage_DWI_dir']
		self.mids_T2_dir = paths['mids_T2_dir']
		self.mids_ADC_dir = paths['mids_ADC_dir']
		self.mids_DWI_dir = paths['mids_DWI_dir']
		self.T2out = paths['T2out']
		self.ADCout = paths['ADCout']
		self.DWIout = paths['DWIout']

		# Dataframe output paths for this dataset/style
		self.T2dfpath = os.path.join(self.df_dir, f"T2df_{self.cfg.date_str}.csv")
		self.ADCdfpath = os.path.join(self.df_dir, f"ADCdf_{self.cfg.date_str}.csv")
		self.DWIdfpath = os.path.join(self.df_dir, f"DWIdf_{self.cfg.date_str}.csv")

		# Raw modality dataframes (per study/series)
		self.T2df = pd.DataFrame()
		self.ADCdf = pd.DataFrame()
		self.DWIdf = pd.DataFrame()

		# Scored dataframes (with QC labels merged in)
		self.T2dfScored = pd.DataFrame()
		self.ADCdfScored = pd.DataFrame()
		self.DWIdfScored = pd.DataFrame()

		# Sorted modality dataframes (for sorted external corpus)
		self.SortedT2df = pd.DataFrame()
		self.SortedADCdf = pd.DataFrame()

	def Score2Binary(self, score):
		"""
		Maps a 3-point QC score (0,1,2) to binary (0 vs 1/2).
		"""
		if pd.isna(score):
			return score
		if score == 0:
			return 0
		if score == 1 or score == 2:
			return 1
		return score

	def Dicom2Df(self, right_map, no_map, two_maps, modality, ref_map=None):
		"""Converts a dictionary of validated paths to dicoms into a pandas DataFrame"""
		records = []

		for study_key, folder_path in right_map.items():
			try:
				# 1. Load DICOM files
				scans = SI_QCUtilities.GetFiles(folder_path)
				if not scans:
					continue

				# 2. Initialize DicomData class with config from cfg
				DicomData = DI_ReadDicom.Dicom(scans[0], init=self.cfg)

				# 3. Perform sorting (essential for populating self.maxB and qc_slices_by_b)
				DicomData.sort_dicoms(scans)

				# Identify if a reference T2 exists for this specific study
				ref_dcm = ref_map.get(study_key) if ref_map else None

				# 4. Run PI-RADS Compliance Check
				checker = DI_PiradsCompliance.Compliance(DicomData, ref_dcm=ref_dcm, modality=modality)
				compliance_results = checker.check_compliance()
				checker.print_summary_report()

				# 5. Build the row dictionary
				row = {}
				if self.style == 'DF':
					# DF layout: .../StudyID/Date/Series
					series_dir = Path(folder_path)
					date_dir = series_dir.parent
					study_dir = date_dir.parent
					study_id = study_dir.name
					
					row['StudyName'] = study_id
					row['Site'] = 'C'
					DicomData.StudyName = study_id
					DicomData.Site = 'C'
				else:
					# Legacy behavior: derive from study_key
					row['StudyName'] = study_key
					# Site derivation for legacy: suffix of study_key (e.g. PROS1291B -> B)
					if len(study_key) > 1:
						row['Site'] = study_key[-1]
					else:
						row['Site'] = 'Unknown'
					
					DicomData.StudyName = study_key
					DicomData.Site = row['Site']

				DicomData_attrs = {
					k: v
					for k, v in DicomData.__dict__.items()
					if isinstance(v, (str, int, float, bool))
				}

				row.update(DicomData_attrs)
				row.update(compliance_results)
				records.append(row)

			except Exception as e:
				print(f"Failed to process study {study_key}: {e}")

		# Handle 'No Map' (Missing Sequence)
		for study_key in no_map:
			records.append(self._create_stub(study_key, "Missing Sequence"))

		# Handle 'Two Maps' (Ambiguous/Duplicate Sequence)
		for study_key in two_maps:
			records.append(self._create_stub(study_key, "Duplicate/Ambiguous Sequences"))

		return pd.DataFrame(records)

	def _create_stub(self, study_key, reason):
		"""Creates a row with only Site, StudyName, and a Processing Note."""
		site = 'C' if self.style == 'DF' else (study_key[-1] if len(study_key) > 0 else 'Unknown')
		return {
			'Site': site,
			'StudyName': study_key,
			'ProcessingNote': reason
		}

	def ProcessAll(self, mri_sorter, modality='All',montage='False'):
		"""Accepts a SortMRI object and populates the DataFrames."""
		modality = modality.upper()
		
		t2_cache = {}

		if modality in ['ALL', 'T2']:
			print("Processing T2 series...")
			self.T2df = self.Dicom2Df(
				mri_sorter.T2right_map,
				mri_sorter.T2no_map,
				mri_sorter.T2two_maps,
				'T2'
			)
			self.PrintGlobalSummary(self.T2df, "T2W AXIAL")
			
			# Build the cache for adjunct geometry checks
			t2_cache = self._get_t2_ref_cache(mri_sorter.T2right_map)

		if modality in ['ALL', 'ADC']:
			print("Processing ADC series...")
			self.ADCdf = self.Dicom2Df(
				mri_sorter.ADCright_map,
				mri_sorter.ADCno_map,
				mri_sorter.ADCtwo_maps,
				'ADC',
				ref_map=t2_cache
			)
			self.PrintGlobalSummary(self.ADCdf, "ADC MAPS")

		if modality in ['ALL', 'DWI']:
			print("Processing DWI series...")
			self.DWIdf = self.Dicom2Df(
				mri_sorter.DWIright_map,
				mri_sorter.DWIno_map,
				mri_sorter.DWItwo_maps,
				'DWI',
				ref_map=t2_cache
			)
			self.PrintGlobalSummary(self.DWIdf, "DWI SERIES")
		
		if montage=='True':
			self._build_montages_for_map(mri_sorter.T2right_map, 'T2')
			self._build_montages_for_map(mri_sorter.ADCright_map, 'ADC')
			self._build_montages_for_map(mri_sorter.DWIright_map, 'DWI')
		
		if self.style == 'legacy':
			self.AttachScores(scores_csv=self.cfg.scores_path)
		
		if self.cfg.compute_global_histograms:
				print(f"--- Generating Synchronized Histograms for {self.style} ---")
				
				# Define mapping for clean iteration
				targets = [
					('T2', mri_sorter.T2right_map),
					('ADC', mri_sorter.ADCright_map),
					('DWI', mri_sorter.DWIright_map)
				]
		
				for mod_name, right_map in targets:
					if modality.upper() != 'ALL' and modality.upper() != mod_name:
						continue
						
					cohort_slices = []
					# Use the specific histogram sub-directory from cfg
					hist_sub_dir = self.cfg.dataset_paths[self.style][f'histogram_{mod_name}_dir']
		
					for study_key, folder_path in right_map.items():
						scans = SI_QCUtilities.GetFiles(folder_path)
						if not scans:
							continue
						
						# Initialize and sort to get the exact slices defined in SLICE_RULES
						dcm_data = DI_ReadDicom.Dicom(scans[0], init=self.cfg)
						dcm_data.sort_dicoms(scans)
						
						study_slices = []
						for i in range(self.cfg.Num_Mid_Slices):
							p = getattr(dcm_data, f"qc_slice_{i}", None)
							if p:
								study_slices.append(p)
						
						if study_slices:
							# Individual study histogram (middle slice of the montage selection)
							study_hist_path = os.path.join(hist_sub_dir, f"{study_key}_{mod_name}_hist.png")
							DI_DICOM2PNG.PlotIntensityHistogram(study_slices[len(study_slices)//2], study_hist_path)
							
							# Collect all montage slices for the global cohort plot
							cohort_slices.extend(study_slices)
		
					# Final Global Modality Plot
					if cohort_slices:
						global_path = os.path.join(hist_sub_dir, f"GLOBAL_{self.style}_{mod_name}_Distribution.png")
						DI_DICOM2PNG.PlotGlobalModalityHistogram(
							cohort_slices, 
							global_path, 
							f"{self.style} - {mod_name} (Prostate Region)"
						)
		
		return self

	def SaveDfs(self):
		"""Saves the processed DataFrames to the dataset-specific paths."""
		export_tasks = [
			(self.T2df, self.T2dfpath, "T2"),
			(self.ADCdf, self.ADCdfpath, "ADC"),
			(self.DWIdf, self.DWIdfpath, "DWI"),
		]
		
		if self.style == 'legacy':
			export_tasks.extend([
				(self.T2dfScored, os.path.join(self.df_dir, f"T2dfScored_{self.cfg.date_str}.csv"), "T2 Scored"),
				(self.ADCdfScored, os.path.join(self.df_dir, f"ADCdfScored_{self.cfg.date_str}.csv"), "ADC Scored"),
				(self.DWIdfScored, os.path.join(self.df_dir, f"DWIdfScored_{self.cfg.date_str}.csv"), "DWI Scored"),
			])
		
		for df, path_str, label in export_tasks:
			if not df.empty:
				path = Path(path_str)
				try:
					path.parent.mkdir(parents=True, exist_ok=True)
					print(f"Saving {label} DataFrame to: {path}")
					df.to_csv(path, index=False)
				except Exception as e:
					print(f"Error saving {label} DataFrame: {e}")
			else:
				print(f"Skipping {label} save: DataFrame is empty.")

	def _get_t2_ref_cache(self, t2_right_map):
		"""
		Creates a cache of DicomData objects for T2W Axial reference series.
		Used for cross-series geometry compliance checks.
		"""
		cache = {}
		for study_key, folder_path in t2_right_map.items():
			try:
				scans = SI_QCUtilities.GetFiles(folder_path)
				if scans:
					DicomData = DI_ReadDicom.Dicom(scans[0], init=self.cfg)
					DicomData.sort_dicoms(scans)
					cache[study_key] = DicomData
			except Exception as e:
				print(f"Failed to cache reference for {study_key}: {e}")
		return cache

	def _build_montages_for_map(self, right_map, modality):
		for study_key, folder_path in right_map.items():
			try:
				if modality.upper() in ['T2', 'ADC']:
					self.BuildMontage(folder_path=folder_path, study_key=study_key, modality=modality)
				elif modality.upper() == 'DWI':
					self.BuildDWIMontages(
						folder_path=folder_path,
						study_key=study_key,
						montage_dir=self.montage_DWI_dir
					)
			except Exception as e:
				print(f"Failed to build {modality} montage(s) for {study_key}: {e}")

	def BuildMontage(self, folder_path, study_key, modality):
		"""Build montage from raw DICOM files."""
		if modality.upper() == 'T2':
			montage_dir = self.montage_T2_dir
		elif modality.upper() == 'ADC':
			montage_dir = self.montage_ADC_dir
		else:
			raise ValueError(f"Unsupported modality: {modality}")

		scans = SI_QCUtilities.GetFiles(folder_path)
		if not scans:
			return

		# Create Dicom object just to use sort_dicoms for slice ordering
		dcm = DI_ReadDicom.Dicom(scans[0], init=self.cfg)
		dcm.sort_dicoms(scans)

		# Extract the qc_slice_i attributes that sort_dicoms populated
		slice_paths = []
		for i in range(getattr(dcm, 'Num_Mid_Slices', self.cfg.Num_Mid_Slices)):
			p = getattr(dcm, f"qc_slice_{i}", None)
			if p:
				slice_paths.append(p)
		
		if not slice_paths:
			return

		# For DF style, use study ID (outer directory) in the filename; otherwise use study_key
		if self.style == 'DF':
			series_dir = Path(folder_path)
			date_dir = series_dir.parent
			study_dir = date_dir.parent
			study_id = study_dir.name
			name_part = study_id
		else:
			name_part = study_key

		out_png = os.path.join(montage_dir, f"{name_part}_{modality.upper()}_4x4.png")
		DI_DICOM2PNG.SlicesToMontage(slice_paths, out_png, grid_shape=(4, 4))

	def BuildDWIMontages(self, folder_path, study_key, montage_dir):
		"""Build per-b-value montages from raw DICOM files."""
		scans = SI_QCUtilities.GetFiles(folder_path)
		if not scans:
			return

		dcm = DI_ReadDicom.Dicom(scans[0], init=self.cfg)
		dcm.sort_dicoms(scans)

		if not getattr(dcm, 'qc_slices_by_b', None):
			return

		# Choose ID for filename: study_id for DF, study_key otherwise
		if self.style == 'DF':
			series_dir = Path(folder_path)
			date_dir = series_dir.parent
			study_dir = date_dir.parent
			name_part = study_dir.name
		else:
			name_part = study_key

		for b_val, slice_paths in dcm.qc_slices_by_b.items():
			if not slice_paths:
				continue
			
			b_tag = f"b{int(b_val)}" if b_val is not None else "bNA"
			out_png = os.path.join(montage_dir, f"{name_part}_DWI_{b_tag}_4x4.png")
			DI_DICOM2PNG.SlicesToMontage(slice_paths, out_png, grid_shape=(4, 4))

	def PrintGlobalSummary(self, df, label):
		"""Calculates the follow-rate percentage for every rule across the DataFrame."""
		if df.empty:
			print(f"No data available for {label} global summary.")
			return

		print("\n" + "#" * 55)
		print(f"GLOBAL RULE COMPLIANCE SUMMARY: {label}")
		print("#" * 55)
		
		status_cols = [c for c in df.columns if c.startswith('Status_')]
		for col in sorted(status_cols):
			rule_name = col.replace('Status_', '').replace('_', ' ')
			total_valid = len(df)
			clean_col = df[col].fillna("Missing Data")
			passed = clean_col.isin(['Optimal', 'Minimal']).sum()
			optimal = (clean_col == 'Optimal').sum()
			
			pass_pct = (passed / total_valid) * 100
			opt_pct = (optimal / total_valid) * 100
			
			print(f"{rule_name:<25}: Pass Rate: {pass_pct:>6.1f}% (Optimal: {opt_pct:>5.1f}%)")
		print("#" * 55 + "\n")

	def _derive_ids_and_site(self):
		"""
		Ensures StudyID is present.
		Site is expected to be populated by Dicom2Df.
		This method only standardizes StudyID (extracted from Name).
		"""
		for df in [self.T2df, self.ADCdf, self.DWIdf]:
			if df.empty:
				continue
			
			if 'StudyID' not in df.columns:
				try:
					df['StudyID'] = df['StudyName'].str.extract(r'(\d+)').astype(int)
				except Exception:
					df['StudyID'] = df['StudyName'].astype(str)
			
			# Fallback if Site is somehow missing (e.g. from stubs that didn't go through Dicom2Df logic correctly)
			if 'Site' not in df.columns:
				if self.style == 'DF':
					df['Site'] = 'C'
				elif self.style == 'legacy':
					df['Site'] = df['StudyName'].str[-1]
				else:
					df['Site'] = 'Unknown'

	def AttachScores(self, scores_csv=None):
		"""
		Attach quality scores from a CSV to T2/ADC/DWI dataframes, and build 
		T2dfScored, ADCdfScored, DWIdfScored with binary and 'mirror' labels.
		"""
		if scores_csv is None:
			scores_csv = getattr(self.cfg, 'score_csv', None)
		
		if scores_csv is None:
			raise ValueError("No score CSV path provided (scores_csv) and cfg.score_csv not set.")

		scores = pd.read_csv(scores_csv)
		
		# Ensure IDs and Site are present and consistent
		self._derive_ids_and_site()

		# --- T2 ---
		if not self.T2df.empty:
			tmpT2 = pd.merge(scores, self.T2df, how='inner', sort=False, on=['StudyID'])
			
			T2dfA = tmpT2[tmpT2['Site'] == 'A'].copy()
			T2dfA['T2QC'] = T2dfA['outside_PQ_T2']
			T2dfA['T2QC_Binary'] = T2dfA['T2QC'].apply(self.Score2Binary)
			T2dfA['T2QC_Mirror'] = T2dfA['nih_PQ_T2']
			T2dfA['T2QC_Mirror_Binary'] = T2dfA['T2QC_Mirror'].apply(self.Score2Binary)
			T2dfA['ADC_QC'] = T2dfA['outside_PQ_ADC']
			T2dfA['ADC_QC_Binary'] = T2dfA['ADC_QC'].apply(self.Score2Binary)
			T2dfA['ADC_QC_Mirror'] = T2dfA['nih_PQ_ADC']
			T2dfA['ADC_QC_Mirror_Binary'] = T2dfA['ADC_QC_Mirror'].apply(self.Score2Binary)
			
			T2dfA['T2_SiteChange'] = T2dfA['T2QC_Binary'] - T2dfA['T2QC_Mirror_Binary']
			T2dfA['ADC_SiteChange'] = T2dfA['ADC_QC_Binary'] - T2dfA['ADC_QC_Mirror_Binary']
			T2dfA['T2_ADC_Change'] = T2dfA['T2QC_Binary'] - T2dfA['ADC_QC_Binary']

			T2dfB = tmpT2[tmpT2['Site'] == 'B'].copy()
			T2dfB['T2QC'] = T2dfB['nih_PQ_T2']
			T2dfB['T2QC_Binary'] = T2dfB['T2QC'].apply(self.Score2Binary)
			T2dfB['T2QC_Mirror'] = T2dfB['outside_PQ_T2']
			T2dfB['T2QC_Mirror_Binary'] = T2dfB['T2QC_Mirror'].apply(self.Score2Binary)
			T2dfB['ADC_QC'] = T2dfB['nih_PQ_ADC']
			T2dfB['ADC_QC_Binary'] = T2dfB['ADC_QC'].apply(self.Score2Binary)
			T2dfB['ADC_QC_Mirror'] = T2dfB['outside_PQ_ADC']
			T2dfB['ADC_QC_Mirror_Binary'] = T2dfB['ADC_QC_Mirror'].apply(self.Score2Binary)
			
			T2dfB['T2_SiteChange'] = T2dfB['T2QC_Binary'] - T2dfB['T2QC_Mirror_Binary']
			T2dfB['ADC_SiteChange'] = T2dfB['ADC_QC_Binary'] - T2dfB['ADC_QC_Mirror_Binary']
			T2dfB['T2_ADC_Change'] = T2dfB['T2QC_Binary'] - T2dfB['ADC_QC_Binary']

			self.T2dfScored = pd.concat([T2dfA, T2dfB], ignore_index=True)

		# --- ADC ---
		if not self.ADCdf.empty:
			tmpADC = pd.merge(scores, self.ADCdf, how='inner', sort=False, on=['StudyID'])
			
			ADCdfA = tmpADC[tmpADC['Site'] == 'A'].copy()
			ADCdfA['ADC_QC'] = ADCdfA['outside_PQ_ADC']
			ADCdfA['ADC_QC_Binary'] = ADCdfA['ADC_QC'].apply(self.Score2Binary)
			ADCdfA['ADC_QC_Mirror'] = ADCdfA['nih_PQ_ADC']
			ADCdfA['ADC_QC_Mirror_Binary'] = ADCdfA['ADC_QC_Mirror'].apply(self.Score2Binary)
			ADCdfA['T2QC'] = ADCdfA['outside_PQ_T2']
			ADCdfA['T2QC_Binary'] = ADCdfA['T2QC'].apply(self.Score2Binary)
			ADCdfA['T2QC_Mirror'] = ADCdfA['nih_PQ_T2']
			ADCdfA['T2QC_Mirror_Binary'] = ADCdfA['T2QC_Mirror'].apply(self.Score2Binary)

			ADCdfB = tmpADC[tmpADC['Site'] == 'B'].copy()
			ADCdfB['ADC_QC'] = ADCdfB['nih_PQ_ADC']
			ADCdfB['ADC_QC_Binary'] = ADCdfB['ADC_QC'].apply(self.Score2Binary)
			ADCdfB['ADC_QC_Mirror'] = ADCdfB['outside_PQ_ADC']
			ADCdfB['ADC_QC_Mirror_Binary'] = ADCdfB['ADC_QC_Mirror'].apply(self.Score2Binary)
			ADCdfB['T2QC'] = ADCdfB['nih_PQ_T2']
			ADCdfB['T2QC_Binary'] = ADCdfB['T2QC'].apply(self.Score2Binary)
			ADCdfB['T2QC_Mirror'] = ADCdfB['outside_PQ_T2']
			ADCdfB['T2QC_Mirror_Binary'] = ADCdfB['T2QC_Mirror'].apply(self.Score2Binary)

			self.ADCdfScored = pd.concat([ADCdfA, ADCdfB], ignore_index=True)

		# --- DWI ---
		if not self.DWIdf.empty:
			tmpDWI = pd.merge(scores, self.DWIdf, how='inner', sort=False, on=['StudyID'])
			
			DWIdfA = tmpDWI[tmpDWI['Site'] == 'A'].copy()
			DWIdfA['ADC_QC'] = DWIdfA['outside_PQ_ADC']
			DWIdfA['ADC_QC_Binary'] = DWIdfA['ADC_QC'].apply(self.Score2Binary)
			DWIdfA['ADC_QC_Mirror'] = DWIdfA['nih_PQ_ADC']
			DWIdfA['ADC_QC_Mirror_Binary'] = DWIdfA['ADC_QC_Mirror'].apply(self.Score2Binary)
			DWIdfA['T2QC'] = DWIdfA['outside_PQ_T2']
			DWIdfA['T2QC_Binary'] = DWIdfA['T2QC'].apply(self.Score2Binary)
			DWIdfA['T2QC_Mirror'] = DWIdfA['nih_PQ_T2']
			DWIdfA['T2QC_Mirror_Binary'] = DWIdfA['T2QC_Mirror'].apply(self.Score2Binary)

			DWIdfB = tmpDWI[tmpDWI['Site'] == 'B'].copy()
			DWIdfB['ADC_QC'] = DWIdfB['nih_PQ_ADC']
			DWIdfB['ADC_QC_Binary'] = DWIdfB['ADC_QC'].apply(self.Score2Binary)
			DWIdfB['ADC_QC_Mirror'] = DWIdfB['outside_PQ_ADC']
			DWIdfB['ADC_QC_Mirror_Binary'] = DWIdfB['ADC_QC_Mirror'].apply(self.Score2Binary)
			DWIdfB['T2QC'] = DWIdfB['nih_PQ_T2']
			DWIdfB['T2QC_Binary'] = DWIdfB['T2QC'].apply(self.Score2Binary)
			DWIdfB['T2QC_Mirror'] = DWIdfB['outside_PQ_T2']
			DWIdfB['T2QC_Mirror_Binary'] = DWIdfB['T2QC_Mirror'].apply(self.Score2Binary)

			self.DWIdfScored = pd.concat([DWIdfA, DWIdfB], ignore_index=True)

	# def BuildSortedDfs(self):
	# 	"""
	# 	Construct SortedT2df and SortedADCdf analogously to MRIdf.GetSortedDf,
	# 	using the DI_* infrastructure and DF_MRIclean_sorted.SortMRI.
	# 	"""
	# 	# try:
	# 	# 	sorted_mri = DF_MRIclean_sorted.SortMRI()
	# 	# 	sorted_mri.run()
	# 	# except Exception as e:
	# 	# 	print(f"Failed to build sorted MRI maps: {e}")
	# 	# 	return
	# 	#
	# 	# # Reuse Dicom2Df for sorted T2 and ADC corpora
	# 	# try:
	# 	# 	self.SortedT2df = self.Dicom2Df(
	# 	# 		sorted_mri.T2right_map, 
	# 	# 		sorted_mri.T2no_map, 
	# 	# 		sorted_mri.T2two_maps, 
	# 	# 		'T2'
	# 	# 	)
	# 	# except Exception as e:
	# 	# 	print(f"Failed to build SortedT2df: {e}")
	# 	# 
	# 	# try:
	# 	# 	self.SortedADCdf = self.Dicom2Df(
	# 	# 		sorted_mri.ADCright_map, 
	# 	# 		sorted_mri.ADCno_map, 
	# 	# 		sorted_mri.ADCtwo_maps, 
	# 	# 		'ADC'
	# 	# 	)
	# 	# except Exception as e:
	# 	# 	print(f"Failed to build SortedADCdf: {e}")