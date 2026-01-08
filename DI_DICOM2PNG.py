# -*- coding: utf-8 -*-

"""
DICOM to PNG conversion script for prostate MRI.

- Uses initialize.init() to get directory configuration and parameters.
- Reads a single DICOM file and converts it to a windowed PNG.
- Handles Philips MR scaling using RS/RI/SS consistent with dcm2niix.
- Optionally resizes images to a standard FOV and matrix size.
"""

import os
import sys
import pathlib
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import cv2 as cv
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from skimage.util import montage as sk_montage

import DI_initialize

# Instantiate configuration
cfg = DI_initialize.cfg()

# Set a default desired FOV in mm (edit if needed)
DESIRED_FOV = (180, 180)  # (width, height) in millimeters


def resize_dicom_fov(dcm, img, desired_fov=DESIRED_FOV):
    """
    Resizes a DICOM image to a consistent FOV, preserving approximate pixel spacing.

    Args:
        dcm: pydicom Dataset
        img: 2D numpy array (image data)
        desired_fov (tuple): Desired FOV in millimeters (width, height).

    Returns:
        zoomed: 2D numpy array of same matrix size as input, resampled for FOV.
    """
    pixel_spacing = dcm[0x0028, 0x0030].value

    # pixel_spacing may be MultiValue or single value
    if isinstance(pixel_spacing, pydicom.multival.MultiValue):
        pixel_spacing = [float(val) for val in pixel_spacing]
    else:
        pixel_spacing = [float(pixel_spacing)] * 2  # assume same in both dims

    xFOV = dcm.Columns * pixel_spacing[0]
    yFOV = dcm.Rows * pixel_spacing[1]

    x_scale = desired_fov[0] / xFOV
    y_scale = desired_fov[1] / yFOV

    # Desired FOV is smaller: zoom in and crop
    if x_scale < 1 and y_scale < 1:
        w_start = int((dcm.Columns * x_scale) / 2)
        h_start = int((dcm.Rows * y_scale) / 2)

        cx = img.shape[1] // 2
        cy = img.shape[0] // 2

        cropped = img[
            cy - h_start:cy + h_start,
            cx - w_start:cx + w_start
        ]
        zoomed = cv.resize(cropped, (dcm.Columns, dcm.Rows))

    # Desired FOV is larger: zoom out and pad with zeros
    elif x_scale > 1 and y_scale > 1:
        desired_sz = (int(dcm.Rows * y_scale), int(dcm.Columns * x_scale))
        zoomed = np.zeros(desired_sz, dtype=img.dtype)

        z_cy = zoomed.shape[0] // 2
        z_cx = zoomed.shape[1] // 2
        cy = img.shape[0] // 2
        cx = img.shape[1] // 2

        zoomed[
            z_cy - cy:z_cy + cy,
            z_cx - cx:z_cx + cx
        ] = img
        zoomed = cv.resize(zoomed, (dcm.Columns, dcm.Rows))

    else:
        zoomed = img

    return zoomed


def philips_display_and_fp(dcm):
    """
    Compute Philips displayed and precise floating-point values.

    Returns:
        D  : displayed values (after RS/RI)
        FP : precise floating point values (after RS/RI/SS)

    Relationships (per Philips / dcm2niix docs):
        D  = PV * RS + RI
        FP = D / (RS * SS)
    """
    PV = dcm.pixel_array.astype(np.float32)

    # Public DICOM rescale
    RS = float(getattr(dcm, 'RescaleSlope', 1.0))
    RI = float(getattr(dcm, 'RescaleIntercept', 0.0))

    # Philips private precise scaling
    try:
        SI = float(dcm[0x2005, 0x100D].value)  # ScaleIntercept (not used directly here)
        SS = float(dcm[0x2005, 0x100E].value)  # ScaleSlope
    except Exception:
        # Fallback: no private scaling; behave like standard DICOM
        SI, SS = 0.0, 1.0

    # Displayed value (D) and precise FP value (FP)
    D  = PV * RS + RI
    FP = D / (RS * SS)

    return D, FP


def apply_window(img, c, w, vmin=0, vmax=255):
    """
    Apply a linear window (center, width) scaling to img -> [vmin, vmax].
    """
    wl  = c - 0.5
    wh  = c + 0.5
    wlh = wl - (w - 1) / 2
    whh = wh + (w - 1) / 2

    below   = img <= wlh
    above   = img > whh
    between = np.logical_and(~below, ~above)

    out = img.copy()
    out[below]   = vmin
    out[above]   = vmax
    out[between] = ((img[between] - wl) / (w - 1) + 0.5) * (vmax - vmin) + vmin
    return out


def normalize(dcm):
    """
    Return a windowed 2D image array suitable for PNG (0–255).

    Non-Philips:
        - Apply modality LUT if RS/RI present.
        - Then apply window if WindowCenter/WindowWidth exist.

    Philips:
        - Use RS/RI/SS (philips_display_and_fp).
        - For PNG, window in display (D) domain, not FP.
    """
    manufacturer = getattr(dcm, 'Manufacturer', '')

    if 'Philips' not in manufacturer:
        # Standard DICOM: apply modality LUT if present, then window
        if hasattr(dcm, 'RescaleSlope'):
            ImgArray = apply_modality_lut(dcm.pixel_array, dcm)
        else:
            ImgArray = dcm.pixel_array.astype(np.float32)

        try:
            c = float(dcm.WindowCenter)
            w = float(dcm.WindowWidth)
            ImgArray = apply_window(ImgArray, c, w)
        except Exception:
            # No window info; leave in modality LUT units
            ImgArray = ImgArray.astype(np.float32)
    else:
        # Philips MR: RS/RI/SS scaling consistent with dcm2niix "precise" logic
        D, FP = philips_display_and_fp(dcm)

        # For PNG, usually window in display domain D
        try:
            c = float(dcm.WindowCenter)
            w = float(dcm.WindowWidth)
            ImgArray = apply_window(D, c, w)
        except Exception:
            ImgArray = D

        # NOTE: If you need FP for radiomics, compute/use FP separately.

    ImgArray = np.asarray(ImgArray, dtype=np.float32)
    return ImgArray


def Dicom2Image(filename,
                Norm='Window',
                Resize='Yes',
                Color='Yes',
                ImgSz=256,
                border='N'):
    """
    Convert a DICOM file or pydicom Dataset to an image array.

    Args:
        filename: path to DICOM file or pydicom Dataset.
        Norm: 'Window' to apply normalize() or anything else to use raw.
        Resize: 'Yes' to FOV-normalize, 'No' to leave as is.
        Color: 'Yes' for 3-channel RGB, 'No' for grayscale.
        ImgSz: final square image size (pixels); 0 to preserve matrix size.
        border: unused placeholder (for possible future use).

    Returns:
        img: numpy array (H, W, 3) if Color == 'Yes', else (H, W).
    """
    if isinstance(filename, str):
        dcm = pydicom.dcmread(filename)
    else:
        dcm = filename

    if Norm == 'Window':
        img = normalize(dcm)
    else:
        img = np.array(dcm.pixel_array, dtype=np.float32)
	    # Normalize to 0-255 range
        img = (img - img.min()) / (img.max() - img.min()) * 255.0
        img = np.clip(img, 0, 255)
        img = img.astype(np.uint8)
		
    if Resize == 'Yes':
        img = resize_dicom_fov(dcm, img, DESIRED_FOV)

    if Color == 'Yes':
        img = cv.cvtColor(np.float32(img), cv.COLOR_GRAY2RGB)

    if ImgSz != 0:
        img = cv.resize(img, (ImgSz, ImgSz), interpolation=cv.INTER_AREA)

    return img


def WritePng(filename, outfile, ImgSz=256):
    """
    High-level wrapper: read DICOM, normalize, resize, and write PNG.

    Args:
        filename: path to input DICOM file.
        outfile:  path to output PNG file.
        ImgSz:    final PNG width/height in pixels.
    """
    img = Dicom2Image(filename, Norm='None', ImgSz=ImgSz).astype(np.uint8)

    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    img_pil = Image.fromarray(img)
    img_pil.save(outfile)
	
def SlicesToMontage(slice_paths, out_png, grid_shape=(4, 4)):
	"""
	Build a montage from a list of slice PNGs and save to out_png.

	Assumes:
	  - slice_paths are 2D images (H, W), same size.
	  - montage_dir (parent of out_png) already exists.
	"""
	if not slice_paths:
		raise ValueError("No slice paths provided for montage.")

	# Ensure output directory already exists (per design)
	out_dir = os.path.dirname(out_png)
	if out_dir and not os.path.isdir(out_dir):
		raise FileNotFoundError(
			f"Montage directory does not exist (must be pre-created): {out_dir}"
		)

	imgs = []
	for p in slice_paths:
		# DICOM -> numpy (windowed, ImgSz=0 to keep native size)
		img = Dicom2Image(p, Norm='None', Color='No', Resize='No', ImgSz=0)
		img = img.astype(np.uint8)
		imgs.append(img)

	imgs = np.stack(imgs, axis=0)

	# Build montage; 4x4 for 15 slices + one blank
	m = sk_montage(imgs, fill=0, padding_width=0, grid_shape=grid_shape)

	Image.fromarray(m).save(out_png)
	return m

def PlotIntensityHistogram(filename, out_png, bins=256, use_normalized=False):
    """
    Generates and saves a histogram of pixel intensities.
    
    Args:
        filename: path to DICOM file or pydicom Dataset.
        out_png: path to save the resulting plot.
        bins: number of histogram bins.
        use_normalized: If True, plots the windowed 0-255 range. 
                        If False, plots raw/rescaled values.
    """
    if isinstance(filename, str):
        dcm = pydicom.dcmread(filename)
    else:
        dcm = filename

    if use_normalized:
        data = normalize(dcm).flatten()
        xlabel = "Normalized Intensity (0-255)"
    else:
        # Get raw pixels, applying Philips or Standard rescaling if possible
        if 'Philips' in getattr(dcm, 'Manufacturer', ''):
            _, data = philips_display_and_fp(dcm)
            data = data.flatten()
            xlabel = "Precise Floating Point (FP) Value"
        else:
            data = apply_modality_lut(dcm.pixel_array, dcm).flatten()
            xlabel = "Hounsfield Units / Rescaled Intensity"

    plt.figure(figsize=(8, 6))
    plt.hist(data, bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
    
    study_id = getattr(dcm, 'PatientID', 'Unknown')
    series_desc = getattr(dcm, 'SeriesDescription', 'Unknown')
    
    plt.title(f"Intensity Distribution\n{study_id} - {series_desc}")
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)

    # Ensure output directory exists
    out_dir = os.path.dirname(out_png)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    plt.savefig(out_png)
    plt.close() # Close to free memory in loops
	
def PlotGlobalModalityHistogram(image_paths, out_png, label, bins=128):
	"""
	Aggregates pixel data across a list of image paths for cohort-level distribution.
	Uses sampling to ensure efficiency on large datasets.
	"""
	if not image_paths:
		return

	all_data = []
	# Determine sampling rate: if cohort is huge, sample less per image
	sample_rate = 0.05 if len(image_paths) > 500 else 0.15

	for p in image_paths:
		try:
			dcm = pydicom.dcmread(p)
			# Standardize intensities using Philips or Standard rescaling
			if 'Philips' in getattr(dcm, 'Manufacturer', ''):
				data, _ = philips_display_and_fp(dcm)
			else:
				data = apply_modality_lut(dcm.pixel_array, dcm)
			
			flat_data = data.flatten()
			# Filter out absolute zero (background air) to keep the plot focused on tissue
			flat_data = flat_data[flat_data > 0]
			
			if len(flat_data) > 0:
				indices = np.random.choice(
					len(flat_data), 
					int(len(flat_data) * sample_rate), 
					replace=False
				)
				all_data.append(flat_data[indices])
		except Exception:
			continue

	if not all_data:
		return

	combined_data = np.concatenate(all_data)

	plt.figure(figsize=(10, 6))
	# Use log scale for frequency to visualize the tissue distribution despite high background counts
	plt.hist(combined_data, bins=bins, color='#2c7bb6', alpha=0.7, edgecolor='black', linewidth=0.5)
	plt.yscale('log')
	plt.title(f"Global Intensity Distribution: {label}\n(Log Frequency Scale)")
	plt.xlabel("Rescaled Intensity Units")
	plt.ylabel("Frequency (Log)")
	plt.grid(True, which='both', axis='y', alpha=0.3)

	os.makedirs(os.path.dirname(out_png), exist_ok=True)
	plt.savefig(out_png, dpi=150)
	plt.close()