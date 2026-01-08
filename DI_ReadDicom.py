# -*- coding: utf-8 -*-
"""
Updated on Mon Dec 29 2025
@author: jbren
"""
import pydicom
import os
import SI_QCUtilities
import re
import numpy as np


class Dicom():
	def __init__(self, scan, init=None):
		# 1. Load configuration defaults
		if init is not None:
			self.target_b_value = init.target_b_value
			self.Num_Mid_Slices = init.Num_Mid_Slices
		else:
			import DI_initialize
			default_init = DI_initialize.cfg()
			self.target_b_value = default_init.target_b_value
			self.Num_Mid_Slices = default_init.Num_Mid_Slices
			
		# 2. Basic Metadata Identification
		self.ImageType = getattr(scan, 'ImageType', [])
		self.DirName = os.path.dirname(scan.filename)
		self.ModelName = getattr(scan, 'ManufacturerModelName', '')
		self.Manufacturer = getattr(scan, 'Manufacturer', '').upper()
		self.SeriesDescription = getattr(scan, 'SeriesDescription', '').upper()
		self.ImageComments = getattr(scan, 'ImageComments', '').upper()

		self.DI_Present = False  # Denoising
		self.DI_Value = None
		self.SI_Present = False  # Sharpness/Resolution
		self.SI_Value = None
		self.FI_Present = False  # Fidelity/Data Consistency
		self.FI_Value = None
		
		raw_bw = getattr(scan, 'PixelBandwidth', None)
		self.Bandwidth = float(raw_bw) if raw_bw is not None else None

# --- Compressed Sensing Map (2 Parameters) ---
		self.CS_Present = False
		self.CS_Factor = 1.0  # Default to 1.0 (no acceleration)
		self._extract_ai_reconstruction_factors(scan)
		
	
		# 3. Geometry and Resolution
		self.Slice = float(getattr(scan, 'SliceThickness', 0.0))
		try:
			spacing = float(scan.SpacingBetweenSlices)
			self.Gap = max(0.0, spacing - self.Slice)
		except (AttributeError, TypeError, ValueError):
			self.Gap = 0.0

		# FOV and Matrix Mapping
		self.xFOV = scan.Columns * scan.PixelSpacing[1] 
		self.yFOV = scan.Rows * scan.PixelSpacing[0]

		try:
			# (0018,1310) standard format: [freq_rows, freq_cols, phase_rows, phase_cols]
			acq = scan.AcquisitionMatrix
			self.acq_freq = acq[0] if acq[0] != 0 else acq[1]
			self.acq_phase = acq[2] if acq[2] != 0 else acq[3]
		except (AttributeError, IndexError):
			self.acq_freq, self.acq_phase = scan.Columns, scan.Rows

		self.PhaseEncodingDir = getattr(scan, 'InPlanePhaseEncodingDirection', 'COL')

		# Calculate Independent Horizontal (X) and Vertical (Y) Resolution
		if self.PhaseEncodingDir == 'ROW':
			self.Direction = 'Horizontal'
			self.DirectionBinary = 1
			self.Res_Horizontal = self.xFOV / self.acq_phase if self.acq_phase else 0.0
			self.Res_Vertical = self.yFOV / self.acq_freq if self.acq_freq else 0.0
			# PI-RADS Rule Mapping: Phase is horizontal (L-R), Frequency is vertical (A-P)
			self.IPRP = self.Res_Horizontal
			self.IPRF = self.Res_Vertical
		else:
			self.Direction = 'Vertical'
			self.DirectionBinary = 0
			self.Res_Horizontal = self.xFOV / self.acq_freq if self.acq_freq else 0.0
			self.Res_Vertical = self.yFOV /self.acq_phase if self.acq_phase else 0.0
			# PI-RADS Rule Mapping: Phase is vertical (A-P), Frequency is horizontal (L-R)
			self.IPRP = self.Res_Vertical
			self.IPRF = self.Res_Horizontal

		# 4. Acquisition Parameters
		self.TR = float(getattr(scan, 'RepetitionTime', 0.0))
		self.TE = float(getattr(scan, 'EchoTime', 0.0))
		self.Train = float(getattr(scan, 'EchoTrainLength', 0.0))
		self.Field = float(getattr(scan, 'MagneticFieldStrength', 0.0))
		self.Averages = float(getattr(scan, 'NumberOfAverages', 0.0))
		# (0018,0095) Pixel Bandwidth in Hz/pixel
		self.Bandwidth = float(getattr(scan, 'PixelBandwidth', 0.0))
						 
		# 5. Spatial Orientation
		self.Orientation = getattr(scan, 'ImageOrientationPatient', None)
		self.Position = getattr(scan, 'ImagePositionPatient', None)
		
		# Calculate Anatomic Coverage (Volume Proxy in mm)
		self.Z_Coords = []
	
			

	def get_diffusion_params(self, scan):
		"""
		Robustly extracts b-value and b-vector. 
		Uses safe casting to prevent NoneType errors common in ADC/derived maps.
		"""
		b_val = None
		grad_vector = None
		manufacturer = getattr(scan, 'Manufacturer', '').upper()

		# Helper to safely convert DICOM values to float
		def safe_float(val, default=None):
			if val is None or val == '':
				return default
			try:
				return float(val)
			except (ValueError, TypeError):
				return default

		try:
			# --- 1. B-Value Extraction ---
			if (0x0018, 0x9087) in scan: # Standard
				b_val = safe_float(scan[0x0018, 0x9087].value)
			elif (0x0019, 0x100c) in scan: # Siemens
				b_val = safe_float(scan[0x0019, 0x100c].value)
			elif (0x0043, 0x1039) in scan: # GE
				val = scan[0x0043, 0x1039].value
				if hasattr(val, '__getitem__') and not isinstance(val, (str, bytes)):
					b_val = safe_float(val[0])
				else:
					match = re.search(r'(\d+)', str(val))
					b_val = safe_float(match.group(1)) if match else None
			elif (0x2001, 0x1003) in scan: # Philips
				b_val = safe_float(scan[0x2001, 0x1003].value)
				
			# --- TIER 2: Fallback String Parsing ---
			if b_val is None:
				search_fields = [
					getattr(scan, 'SeriesDescription', ''),
					getattr(scan, 'SequenceName', ''),
					getattr(scan, 'ImageComments', '')
				]
				combined_text = " ".join([str(f) for f in search_fields if f])
				matches = re.findall(r'b[=\-\s:]*(\d+)', combined_text, re.IGNORECASE)
				
				if matches:
					found_bvals = [safe_float(m) for m in matches]
					if len(found_bvals) > 1 and "GE" in self.Manufacturer:
						b_val = None 
					else:
						b_val = found_bvals[0]

			# --- 2. Gradient Vector Extraction ---
			if (0x0018, 0x9089) in scan: # Standard
				raw_grad = scan[0x0018, 0x9089].value
				if raw_grad:
					grad_vector = [safe_float(v, 0.0) for v in raw_grad]
			elif (0x0019, 0x100e) in scan: # Siemens CSA
				raw_grad = scan[0x0019, 0x100e].value
				if raw_grad:
					grad_vector = [safe_float(v, 0.0) for v in raw_grad]
			elif (0x0019, 0x10bb) in scan: # GE (split tags)
				# Use .get() safely without calling .value on the default
				grad_vector = [
					safe_float(scan.get((0x0019, 0x10bb), 0.0).value if (0x0019, 0x10bb) in scan else 0.0),
					safe_float(scan.get((0x0019, 0x10bc), 0.0).value if (0x0019, 0x10bc) in scan else 0.0),
					safe_float(scan.get((0x0019, 0x10bd), 0.0).value if (0x0019, 0x10bd) in scan else 0.0)
				]
			elif (0x2001, 0x1004) in scan: # Philips
				raw_grad = scan[0x2001, 0x1004].value
				if raw_grad:
					grad_vector = [safe_float(v, 0.0) for v in raw_grad]

			# --- 3. Coordinate Rotation ---
			orientation = getattr(scan, 'ImageOrientationPatient', None)
			if orientation and grad_vector is not None:
				row_cos = np.array(orientation[:3])
				col_cos = np.array(orientation[3:])
				slice_cos = np.cross(row_cos, col_cos)
				R = np.stack([row_cos, col_cos, slice_cos]).T
				grad_vector = np.dot(np.linalg.inv(R), np.array(grad_vector)).tolist()

		except Exception as e:
			print(f"Extraction error for {getattr(scan, 'filename', 'Unknown')}: {e}")

		return b_val, grad_vector
		
	def get_slice_provenance(self, scan):
		"""
		Determines if an individual slice is a physical acquisition or synthetic.
		"""
		img_type = [v.upper() for v in getattr(scan, 'ImageType', [])]
		series_desc = getattr(scan, 'SeriesDescription', '').upper()
		comments = getattr(scan, 'ImageComments', '').upper()
		
		# Robust flagging for calculated images
		is_synthetic = any(x in img_type for x in ['DERIVED', 'SECONDARY']) or \
						any(x in (series_desc + comments) for x in ['SYN', 'ADC', 'COMPUTED', 'CALC'])
		
		provenance = "Synthetic" if is_synthetic else "Acquired"
		
		# Extract unit mapping if available (common in ADC maps)
		units = "Unknown"
		if (0x0040, 0x9096) in scan:
			# Units defined in Real World Value Mapping
			units = "mm2/s" 
			
		return provenance, units
		
	def _extract_ai_reconstruction_factors(self,scan):
			"""Standardizes AI and CS metrics based on vendor-specific private tags."""
			
			# Calculate Total Acceleration Factor 
			# Total AF = In-plane (0018,9069) * Out-of-plane (0018,9155) 
			r_in = float(getattr(scan, 'ParallelReductionFactorInPlane', 1.0))
			r_out = float(getattr(scan, 'ParallelReductionFactorOutOfPlane', 1.0))
			total_af = r_in * r_out
			
		# --- GE HEALTHCARE: AIR Recon DL & HyperSense ---
			if "GE" in self.Manufacturer:
				# AIR Recon DL: (0043,10CA) contains numeric strength and label
				if (0x0043, 0x10ca) in scan:
					self.DI_Present = True
					self.SI_Present = True
					val = scan[0x0043, 0x10ca].value
			
					# Defensive Handling: Decode bytes if necessary
					if isinstance(val, bytes):
						val = val.decode('utf-8', 'ignore')
					
					# Multi-valued tags can be lists in pydicom
					if isinstance(val, (list, tuple)):
						val = "\\".join([str(v) for v in val])
					else:
						val = str(val)
			
					try:
						# Split "0.75\High" and take the first part 
						strength_str = val.split('\\')[0].strip()
						strength = float(strength_str)
						self.DI_Value = strength
						self.SI_Value = strength
					except (ValueError, IndexError):
						self.DI_Value = val  # Fallback to string if conversion fails
						
				# HyperSense (Compressed Sensing): (0043,1087)
				if (0x0043, 0x1087) in scan:
					self.CS_Present = True
					# HyperSense explicitly records the CS factor in this tag 
					self.CS_Factor = float(scan[0x0043, 0x1087].value)
	
			# --- SIEMENS: Deep Resolve (DRG, DRS, DRB) ---
			elif "SIEMENS" in self.Manufacturer:
				if (0x0021, 0x1175) in scan:
					dr_codes = str(scan[0x0021, 0x1175].value)
					self.DI_Present = "DRG" in dr_codes 
					self.SI_Present = "DRS" in dr_codes
					self.FI_Present = "DRB" in dr_codes # Deep Resolve Boost [cite: 140]
					self.CS_Present = "DRB" in dr_codes or "CS" in dr_codes
				
				self.CS_Factor = total_af
	
				if (0x0021, 0x1176) in scan:
					details = str(scan[0x0021, 0x1176].value)
					match = re.search(r"RelStrength=([\d\.]+)", details)
					if match:
						rel_strength = float(match.group(1))
						if self.DI_Present: self.DI_Value = rel_strength
	
			# --- PHILIPS: SmartSpeed (Adaptive-CS-Net) ---
			elif "PHILIPS" in self.Manufacturer:
				# Check for Physical Compressed Sensing 
				if "CSENSE" in getattr(scan, 'ParallelAcquisitionTechnique', ''):
					self.CS_Present = True
				self.CS_Factor = total_af

				# Unmask AI-enhanced SmartSpeed 
				if (0x2005, 0x1110) in scan:
					if "AI" in str(scan[0x2005, 0x1110].value):
						self.DI_Present = True # Flag SmartSpeed as AI activ
						self.FI_Present = True
						
			# --- CANON: AiCE & PIQE (Heuristic Mining) ---
			elif any(x in self.Manufacturer for x in ["CANON", "TOSHIBA"]):
				# Heuristic: Search Image Comments (0020,4000) and Series Description
				combined_text = f"{self.SeriesDescription} {self.ImageComments}"
				if "AICE" in combined_text:
					self.DI_Present = True
					# Map Kernel Code (0018,9315) if available as categorical value
					self.DI_Value = getattr(scan, 'ReconstructionAlgorithm', None)
					
				if any(kw in combined_text for kw in ["PIQE", "DLR", "SHARP"]):
					self.SI_Present = True
					self.SI_Value = "Sharp" if "SHARP" in combined_text else "Standard"
				
				# Heuristic check for Compressed Sensing 
				if any(kw in combined_text for kw in ["CS", "COMPRESSED"]):
					self.CS_Present = True
					self.CS_Factor = total_af
					
					
	def get_adc_parents(self, scan):
		"""
		Identifies the specific source images (parents) used to create an ADC map.
		Returns a list of UIDs and any available derivation description.
		"""
		parents = []
		derivation_desc = getattr(scan, 'DerivationDescription', '')

		# 1. Standard Source Image Sequence (0008, 2112)
		# This is the most robust link between synthetic and acquired data
		if (0x0008, 0x2112) in scan:
			referenced_images = scan[0x0008, 0x2112].value
			for item in referenced_images:
				# Use .get() to safely retrieve the UID
				ref_uid = item.get((0x0008, 0x1155), None) # ReferencedSOPInstanceUID
				if ref_uid:
					parents.append(str(ref_uid.value))

		# 2. Siemens/Vendor Specific Derivation check
		# Siemens often stores the calculation recipe in (0021, 1176)
		if not derivation_desc:
			if (0x0021, 0x1176) in scan:
				derivation_desc = str(scan[0x0021, 0x1176].value)

		# 3. Fallback: Search for text-based derivation in comments
		if not parents and not derivation_desc:
			derivation_desc = getattr(scan, 'ImageComments', '')

		return parents, derivation_desc
	
	def sort_dicoms(self, scans):
		"""
		Processes a collection of DICOMs to extract forensic metadata.
		Aggregates slice-level data into a tuple for study-level storage.
		"""
		self.Bvalues = []
		self.BvaluesAcq = []  # Forensic tracking for acquired-only b-values
		all_slices = []
		slice_metadata_list = []
		uid_to_bval_map = {}

		# First Pass: Extract basic params and build UID map
		for scan in scans:
			try:
				b_val, grad = self.get_diffusion_params(scan)
				# Unpack the (provenance, units) tuple to fix string comparison
				provenance, units = self.get_slice_provenance(scan)
				
				sop_uid = str(getattr(scan, 'SOPInstanceUID', ''))
				loc = float(scan.get('SliceLocation', 0))
				inst = int(scan.get('InstanceNumber', 0))
				
				if sop_uid:
					uid_to_bval_map[sop_uid] = b_val

				all_slices.append({
					'ds': scan,
					'b': b_val,
					'grad': tuple(grad) if grad else None,
					'loc': loc,
					'inst': inst,
					'provenance': provenance,
					'uid': sop_uid
				})

				# Track unique B-values for the entire series
				if b_val is not None:
					if b_val not in self.Bvalues:
						self.Bvalues.append(b_val)
					
					# Track only physically acquired b-values for PI-RADS Optimal scoring
					if provenance == "Acquired":
						if b_val not in self.BvaluesAcq:
							self.BvaluesAcq.append(b_val)

			except Exception as e:
				print(f"Error reading slice: {e}")

		# Second Pass: Forensic aggregation and parent-linking
		all_slices.sort(key=lambda x: x['inst'])
		
		for s in all_slices:
			parents, derivation_desc = self.get_adc_parents(s['ds'])
			
			# Map parent UIDs to their actual b-values for forensic clarity
			parent_b_values = [uid_to_bval_map.get(p_uid, "Unknown") for p_uid in parents]
			
			slice_meta = {
				'b': s['b'],
				'grad': s['grad'],
				'type': s['provenance'],
				'inst': s['inst'],
				'parents': tuple(parent_b_values),
				'desc': derivation_desc
			}
			slice_metadata_list.append(slice_meta)

		# Store the final result as a tuple for dataframe integration
		self.Slice_Metadata = tuple(slice_metadata_list)
		
		# Metadata Summaries for Compliance Script
		self.Bvalues.sort()
		self.maxB = max(self.Bvalues) if self.Bvalues else None
		
		self.BvaluesAcq.sort()
		self.maxBAcq = max(self.BvaluesAcq) if self.BvaluesAcq else None
		
		if self.Bvalues:
			self.closest_b = min(self.Bvalues, key=lambda x: abs(x - self.target_b_value))
		
		# Standard QC windowing selection
		self.qc_slices_by_b = {}
		for b in self.Bvalues:
			b_slices = [s for s in all_slices if s['b'] == b]
			if not b_slices: continue
			
			mid_idx = len(b_slices) // 2
			half_range = (self.Num_Mid_Slices - 1) // 2
			
			qc_files = []
			for i in range(self.Num_Mid_Slices):
				curr_idx = (mid_idx - half_range) + i
				if 0 <= curr_idx < len(b_slices):
					qc_files.append(b_slices[curr_idx]['ds'].filename)
			self.qc_slices_by_b[b] = qc_files

		# Volume Coverage calculation
		self.Z_Coords = sorted([s['loc'] for s in all_slices])
		if len(self.Z_Coords) > 1:
			self.TotalVolumeCoverage = abs(self.Z_Coords[-1] - self.Z_Coords[0]) + self.Slice
		else:
			self.TotalVolumeCoverage = self.Slice
			
# d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\DWI_FOCUS_b50_800_SYN1500'
# #d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\ADC (10^-6 mm²_s)'
# #d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\AX T2'
# scans=SI_QCUtilities.GetFiles(d)
# dcm=Dicom(scans[0])
# dcm.sort_dicoms(scans)