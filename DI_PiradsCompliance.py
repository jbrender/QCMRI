# -*- coding: utf-8 -*-
"""
Created on Wed Jan  7 22:45:35 2026

@author: jbren
"""

# -*- coding: utf-8 -*-
"""
Updated on Wed Jan 07 2026
PI-RADS v2.1 Compliance Module (Forensic Integrated)
@author: jbren
"""
import math
import numpy as np

class Compliance():
	def __init__(self, dcm_obj, ref_dcm=None, modality=None):
		self.dcm = dcm_obj
		self.ref = ref_dcm  # Reference T2W object for geometry alignment
		
		# Modality-driven logic
		self.modality = modality.upper() if modality else ""
		self.is_t2 = self.modality == 'T2'
		self.is_adc = self.modality == 'ADC'
		self.is_dwi = self.modality == 'DWI'
		
		# Metadata mapping from DI_ReadDicom.py
		self.field = getattr(self.dcm, 'Field', None)
		self.slice = getattr(self.dcm, 'Slice', None)
		self.gap = getattr(self.dcm, 'Gap', None)
		self.tr = getattr(self.dcm, 'TR', None)
		self.te = getattr(self.dcm, 'TE', None)
		self.etl = getattr(self.dcm, 'Train', None)
		self.total_coverage = getattr(self.dcm, 'TotalVolumeCoverage', 0.0)
		self.Bandwidth = getattr(self.dcm, 'Bandwidth', None)
		self.PhaseDir = getattr(self.dcm, 'Direction', None)
		
		# Forensic Metadata Tuple
		self.metadata = getattr(self.dcm, 'Slice_Metadata', [])
		
		# AI Reconstruction Parameters
		self.di_present = getattr(self.dcm, 'DI_Present', False)
		self.di_value = getattr(self.dcm, 'DI_Value', None)
		self.si_present = getattr(self.dcm, 'SI_Present', False)
		self.si_value = getattr(self.dcm, 'SI_Value', None)
		self.fi_present = getattr(self.dcm, 'FI_Present', False)
		self.fi_value = getattr(self.dcm, 'FI_Value', None)
		
		# Spatial attributes
		self.orientation = getattr(self.dcm, 'Orientation', None)
		self.z_coords = getattr(self.dcm, 'Z_Coords', [])
		self.num_slices = getattr(self.dcm, 'num_files', 0)
		
		# Resolution and FOV
		self.iprp = getattr(self.dcm, 'IPRP', None)
		self.iprf = getattr(self.dcm, 'IPRF', None)
		self.xfov = getattr(self.dcm, 'xFOV', None) 
		self.xfov = getattr(self.dcm, 'yFOV', None) 
		
		# B-Value Data
		self.maxB = getattr(self.dcm, 'maxB', None)
		self.maxBAcq = getattr(self.dcm, 'maxBAcq', None)  # Forensic check for acquired vs synthetic
		self.b_values = getattr(self.dcm, 'Bvalues', [])
		self.b_values_acq = getattr(self.dcm, 'BvaluesAcq', [])
		
		# Identify synthetic series (Refined logic)
		self.image_type = "".join(getattr(self.dcm, 'ImageType', [])).upper()
		# Series is synthetic if derived/secondary OR if it contains no acquired slices
		self.is_synthetic = ('DERIVED' in self.image_type or 
							 'SYN' in getattr(self.dcm, 'DirName', '').upper() or
							 not self.b_values_acq)
	def _get_status(self, value, pass_min, pass_opt, has_explicit_min=True):
		"""
		Returns (Status String, Min Points, Opt Points, Rule Weight).
		Rule Weight is 0 if data is missing, effectively skipping the rule in the denominator.
		"""
		if value is None or value == '' or value == []:
			return "Missing Data", 0, 0, 0

		weight = 1 
		if pass_opt:
			return "Optimal", 1, 1, weight
		
		if has_explicit_min:
			if pass_min:
				return "Minimal", 1, 0, weight
			else:
				return "Below Standard", 0, 0, weight
		
		return "Minimal", 1, 0, weight

	def _compare_geometry(self):
		"""
		Rule: 'Imaging planes should match or be similar to those used for T2W'
		"""
		if not self.ref or not self.orientation or not self.ref.Orientation:
			return None, False, False

		dot = sum(a*b for a, b in zip(self.orientation[:3], self.ref.Orientation[:3]))
		angle_diff = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
		thick_diff = abs(self.slice - self.ref.Slice)
		
		cov_diff = 99.0
		if self.z_coords and self.ref.Z_Coords:
			cov_diff = max(abs(self.z_coords[0] - self.ref.Z_Coords[0]), 
						   abs(self.z_coords[-1] - self.ref.Z_Coords[-1]))

		p_min = (thick_diff <= 0.5) and (angle_diff <= 5.0)
		p_opt = (thick_diff < 0.1) and (self.num_slices == self.ref.num_files) and (cov_diff <= 1.0)
		return thick_diff, p_min, p_opt

	def check_compliance(self):
		"""
		Evaluates study adherence. Separates Required and Optimal metrics for 
		correlation with radiologist-perceived quality.
		"""
		results = {}
		total_rules = 0; min_points = 0; opt_points = 0
		
		# --- AI Metrics (Informational) ---
		results['Status_AI_Denoising'] = f"{self.di_value}" if self.di_present else "Off"
		results['Status_AI_Sharpness'] = f"{self.si_value}" if self.si_present else "Off"
		results['Status_AI_Fidelity'] = f"{self.fi_value}" if self.fi_present else "Off"
		results['Status_Volume_Coverage'] = f"{self.total_coverage:.1f} mm"
		
		# --- Field Strength ---
		f_val = float(self.field) if self.field else 0.0
		st, pm, po, rw = self._get_status(self.field, f_val >= 1.5, f_val >= 3.0)
		results['Status_Field'] = st; min_points += pm; opt_points += po; total_rules += rw

		if self.is_t2:
			# T2W Rule: TR >= 3000 msec
			st_tr, pm_tr, po_tr, rw_tr = self._get_status(self.tr, self.tr >= 3000, self.tr >= 3000)
			# TE Rule: TE=80-120 ms
			st_te, pm_te, po_te, rw_te = self._get_status(self.te, (80 <= self.te <= 120), (90 <= self.te <= 110))
			results['Status_TR'], results['Status_TE'] = st_tr, st_te
			min_points += (pm_tr + pm_te); opt_points += (po_tr + po_te); total_rules += (rw_tr + rw_te)

			# T2W Rule: ETL should typically be <= 25 to prevent excessive blurring
			st_etl, pm_etl, po_etl, rw_etl = self._get_status(self.etl, self.etl <= 32, self.etl <= 20)
			results['Status_ETL'] = st_etl
			# ETL is a quality marker but often excluded from strict PI-RADS percentage; 
			opt_points += po_etl
			total_rules += rw_etl

			# T2W Rule: Slice thickness: 3mm, no gap
			st_s, pm_s, po_s, rw_s = self._get_status(self.slice, self.slice <= 3.0, self.slice == 3.0)
			st_g, pm_g, po_g, rw_g = self._get_status(self.gap, self.gap == 0, self.gap == 0)
			results['Status_Slice'], results['Status_Gap'] = st_s, st_g
			min_points += (pm_s + pm_g); opt_points += (po_s + po_g); total_rules += (rw_s + rw_g)

			# T2W Rule: Resolution <= 0.7mm (Phase) x <= 0.4mm (Freq)
			st_p, pm_p, po_p, rw_p = self._get_status(self.iprp, self.iprp <= 0.7, self.iprp <= 0.7)
			st_f, pm_f, po_f, rw_f = self._get_status(self.iprf, self.iprf <= 0.4, self.iprf <= 0.4)
			results['Status_Res_Phase'], results['Status_Res_Freq'] = st_p, st_f
			min_points += (pm_p + pm_f); opt_points += (po_p + po_f); total_rules += (rw_p + rw_f)

		elif self.is_dwi or self.is_adc:
			# DWI/ADC Rule: TR >= 3000 msec, TE <= 90 msec
			st_tr, pm_tr, po_tr, rw_tr = self._get_status(self.tr, self.tr >= 3000, self.tr >= 3000)
			st_te, pm_te, po_te, rw_te = self._get_status(self.te, self.te <= 90, self.te <= 90)
			results['Status_TR'], results['Status_TE'] = st_tr, st_te
			min_points += (pm_tr + pm_te); opt_points += (po_tr + po_te); total_rules += (rw_tr + rw_te)
			
			# DWI Quality Marker: Receiver Bandwidth (Informational/Optimal Only)
			# Higher bandwidth (> 250 Hz/px) is generally better for reducing distortion
			st_bw, pm_bw, po_bw, rw_bw = self._get_status(self.Bandwidth, True, self.Bandwidth >= 250, has_explicit_min=False)
			results['Status_Bandwidth'] = st_bw
			opt_points += po_bw
			total_rules += rw_bw

			# DWI/ADC Rule: Slice <= 4mm, no gap
			st_s, pm_s, po_s, rw_s = self._get_status(self.slice, self.slice <= 4.0, self.slice <= 3.0)
			st_g, pm_g, po_g, rw_g = self._get_status(self.gap, self.gap == 0, self.gap == 0)
			results['Status_Slice'], results['Status_Gap'] = st_s, st_g
			min_points += (pm_s + pm_g); opt_points += (po_s + po_g); total_rules += (rw_s + rw_g)

			# DWI/ADC Rule: Resolution <= 2.5mm
			st_p, pm_p, po_p, rw_p = self._get_status(self.iprp, self.iprp <= 2.5, self.iprp <= 2.0)
			st_f, pm_f, po_f, rw_f = self._get_status(self.iprf, self.iprf <= 2.5, self.iprf <= 2.0)
			results['Status_Res_Phase'], results['Status_Res_Freq'] = st_p, st_f
			min_points += (pm_p + pm_f); opt_points += (po_p + po_f); total_rules += (rw_p + rw_f)

			# DWI/ADC Specific: L-R (ROW) Phase Encoding preferred to avoid rectal gas distortion
			is_lr = (self.PhaseDir == 'Vertical')
			st_ph, pm_ph, po_ph, rw_ph = self._get_status(self.PhaseDir, is_lr, is_lr)
			results['Status_Phase_Dir'] = st_ph
			min_points += pm_ph; opt_points += po_ph; total_rules += rw_ph
			
			if self.is_dwi:
				# B-Value Compliance Rules using Forensic Tracking
				all_b = self.b_values
				acq_b = self.b_values_acq
				
				# Required Low B (0-100)
				has_low = any(0 <= b <= 100 for b in all_b)
				st_bl, pm_bl, po_bl, rw_bl = self._get_status(all_b, has_low, has_low)
				
				# Required Mid B (800-1000)
				has_mid = any(800 <= b <= 1000 for b in all_b)
				st_bm, pm_bm, po_bm, rw_bm = self._get_status(all_b, has_mid, has_mid)
				
				# Required High B (>=1400)
				# Minimal: It exists (synthetic OK). Optimal: It was physically acquired.
				has_high = (self.maxB is not None and self.maxB >= 1400)
				is_acquired_high = (self.maxBAcq is not None and self.maxBAcq >= 1400)
				st_bh, pm_bh, po_bh, rw_bh = self._get_status(self.maxB, has_high, is_acquired_high)
				
				results['Status_BVal_Low'], results['Status_BVal_Mid'] = st_bl, st_bm
				results['Status_BVal_High'] = "Minimal (Synthetic)" if (has_high and not is_acquired_high) else st_bh
				min_points += (pm_bl + pm_bm + pm_bh); opt_points += (po_bl + po_bm + po_bh); total_rules += (rw_bl + rw_bm + rw_bh)

				# Optimal: Perfusion Filter (Low B 50-100)
				# Use acq_b to ensure the physical acquisition filtered out perfusion
				if has_low:
					low_acq_bs = [b for b in acq_b if 0 <= b <= 100]
					is_filtered = all(b >= 50 for b in low_acq_bs) if low_acq_bs else False
					st_bo, pm_bo, po_bo, rw_bo = self._get_status(low_acq_bs, True, is_filtered, has_explicit_min=False)
					results['Status_LowB_Filter'] = st_bo; opt_points += po_bo; total_rules += rw_bo

			if self.is_adc and self.metadata:
				# Forensic ADC Parent Checks
				adc_meta = next((m for m in self.metadata if m['type'] == "ADC_Map"), None)
				if adc_meta:
					parents = adc_meta.get('parents', [])
					if parents and "Unknown" not in parents:
						# Optimal: Exclude b=0
						st_p0, pm_p0, po_p0, rw_p0 = self._get_status(parents, True, 0 not in parents, has_explicit_min=False)
						# Optimal: Exclude b > 1000
						st_pk, pm_pk, po_pk, rw_pk = self._get_status(parents, True, not any(p > 1000 for p in parents), has_explicit_min=False)
						results['Status_ADC_NoB0'], results['Status_ADC_NoHighB'] = st_p0, st_pk
						opt_points += (po_p0 + po_pk); total_rules += (rw_p0 + rw_pk)

		# Percentage calculation
		results['Min_Pct'] = (min_points / total_rules * 100) if total_rules > 0 else 0
		results['Opt_Pct'] = (opt_points / total_rules * 100) if total_rules > 0 else 0
		return results

	def print_summary_report(self):
		res = self.check_compliance()
		seq_name = self.modality if self.modality else "Unknown"
		print("\n" + "="*55 + f"\nPI-RADS v2.1 COMPLIANCE: {seq_name}\n" + "="*55)
		for key in sorted(res.keys()):
			if key.startswith('Status_'):
				label = key.replace('Status_', '').replace('_', ' ')
				print(f"{label:<25}: {res[key]}")
		print("-" * 55 + f"\nMinimal Score: {res['Min_Pct']:>10.1f}%\nOptimal Score: {res['Opt_Pct']:>10.1f}%\n" + "="*55 + "\n")
		
		
# import DI_ReadDicom
# import SI_QCUtilities
# #d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\DWI_FOCUS_b50_800_SYN1500'
# #d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\ADC (10^-6 mm²_s)'
# d=r'C:\Users\jbren\Documents\diskD\deidentified dicom files\1\20251117\AX T2'
# scans=SI_QCUtilities.GetFiles(d)
# dcm=DI_ReadDicom.Dicom(scans[0])
# dcm.sort_dicoms(scans)
# c=Compliance(dcm,modality='ADC')
# c.print_summary_report()