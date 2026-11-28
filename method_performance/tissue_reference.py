from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from datetime import datetime
from pathlib import Path
import json
import sys
import traceback
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, disk, remove_small_holes, remove_small_objects
from skimage.segmentation import find_boundaries
from skimage.transform import resize
try:
    import czifile
except ImportError:
    print("\nERROR: Python package 'czifile' is required.\nInstall it with:\n\n    python -m pip install czifile\n", file=sys.stderr)
    raise
PROJECT_ROOT = Path(_sap_workspace)
RAW_DIR = PROJECT_ROOT / 'data_raw'
OUTPUT_PARENT = PROJECT_ROOT / 'data_processed' / '01_DAPI_reference'
FILES_TO_PROCESS = _sap_value('FILES_TO_PROCESS')
DAPI_CHANNEL_INDEX = _sap_value('DAPI_CHANNEL_INDEX')
WORKING_PIXEL_SIZE_UM = _sap_value('WORKING_PIXEL_SIZE_UM')
GAUSSIAN_SIGMA_UM = _sap_value('GAUSSIAN_SIGMA_UM')
THRESHOLD_SCALE = _sap_value('THRESHOLD_SCALE')
CLOSING_RADIUS_UM = _sap_value('CLOSING_RADIUS_UM')
MIN_OBJECT_AREA_UM2 = _sap_value('MIN_OBJECT_AREA_UM2')
MAX_HOLE_AREA_TO_FILL_UM2 = _sap_value('MAX_HOLE_AREA_TO_FILL_UM2')
DISPLAY_LOW_PERCENTILE = _sap_value('DISPLAY_LOW_PERCENTILE')
DISPLAY_HIGH_PERCENTILE = _sap_value('DISPLAY_HIGH_PERCENTILE')
REFERENCE_DPI = _sap_value('REFERENCE_DPI')
QC_DPI = _sap_value('QC_DPI')

def fail(message: str) -> None:
    print(f'\nERROR: {message}\n', file=sys.stderr)
    sys.exit(1)

def infer_condition(filename: str) -> str:
    name = filename.lower()
    if name.startswith('misa-') or 'misa-egfp' in name:
        return 'SNAIL'
    if name.startswith('p4-') or 'p4-egfp' in name:
        return 'SAP_P4'
    return 'UNKNOWN'

def safe_float(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan

def local_tag(tag: str) -> str:
    return tag.split('}')[-1]

def xml_to_string(metadata) -> str:
    if metadata is None:
        return ''
    if isinstance(metadata, bytes):
        return metadata.decode('utf-8', errors='replace')
    return str(metadata)

def parse_scaling_um(metadata_xml: str) -> dict[str, float]:
    out = {'pixel_size_x_um': np.nan, 'pixel_size_y_um': np.nan}
    if not metadata_xml.strip():
        return out
    try:
        root = ET.fromstring(metadata_xml)
    except Exception:
        return out
    axis_to_key = {'X': 'pixel_size_x_um', 'Y': 'pixel_size_y_um'}
    for elem in root.iter():
        if local_tag(elem.tag) != 'Distance':
            continue
        axis_id = elem.attrib.get('Id', '').strip().upper()
        if axis_id not in axis_to_key:
            continue
        value_m = None
        for child in elem.iter():
            if local_tag(child.tag) == 'Value' and child.text:
                value_m = safe_float(child.text)
                break
        if value_m is not None and np.isfinite(value_m):
            out[axis_to_key[axis_id]] = value_m * 1000000.0
    return out

def extract_channel_2d(data: np.ndarray, axes: str, channel_index: int) -> np.ndarray:
    if len(axes) != data.ndim:
        raise RuntimeError(f'axes/data mismatch: axes={axes}, data shape={data.shape}')
    indexer = []
    kept_axes = []
    for axis_name, size in zip(axes, data.shape):
        if axis_name == 'C':
            if channel_index >= size:
                raise IndexError(f'Requested channel={channel_index}, but C={size}')
            indexer.append(channel_index)
        elif axis_name in ('Y', 'X', 'Z'):
            indexer.append(slice(None))
            kept_axes.append(axis_name)
        else:
            indexer.append(0)
    arr = np.asarray(data[tuple(indexer)])
    if 'Z' in kept_axes:
        z_axis = kept_axes.index('Z')
        arr = np.max(arr, axis=z_axis)
        kept_axes.pop(z_axis)
    if arr.ndim != 2 or set(kept_axes) != {'Y', 'X'}:
        raise RuntimeError(f'Could not reduce to YX. Remaining axes={kept_axes}, shape={arr.shape}')
    if kept_axes == ['X', 'Y']:
        arr = arr.T
    return arr

def read_dapi_from_czi(path: Path):
    with czifile.CziFile(str(path)) as czi:
        axes = str(czi.axes)
        shape = tuple((int(v) for v in czi.shape))
        metadata_xml = xml_to_string(czi.metadata())
        data = np.asarray(czi.asarray())
    scaling = parse_scaling_um(metadata_xml)
    px_x = scaling['pixel_size_x_um']
    px_y = scaling['pixel_size_y_um']
    if not np.isfinite(px_x) or not np.isfinite(px_y):
        raise RuntimeError(f'XY pixel size could not be read from CZI metadata: {path.name}')
    if abs(px_x - px_y) / max(px_x, px_y) > 0.01:
        raise RuntimeError(f'Unexpected anisotropic XY sampling: {px_x} vs {px_y} um/pixel')
    dapi = extract_channel_2d(data=data, axes=axes, channel_index=DAPI_CHANNEL_INDEX)
    pixel_size_um = float((px_x + px_y) / 2.0)
    return (dapi, axes, shape, pixel_size_um)

def robust_display_limits(img: np.ndarray):
    x = np.asarray(img, dtype=np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(np.percentile(finite, DISPLAY_LOW_PERCENTILE))
    hi = float(np.percentile(finite, DISPLAY_HIGH_PERCENTILE))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)

def save_dapi_reference_png(dapi: np.ndarray, out_path: Path, title: str):
    lo, hi = robust_display_limits(dapi)
    h, w = dapi.shape
    aspect = w / max(h, 1)
    fig_w = 10.0
    fig_h = max(4.0, fig_w / max(aspect, 0.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=REFERENCE_DPI)
    ax.imshow(dapi, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_title(title, fontsize=9, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=REFERENCE_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def downsample_to_working_scale(img: np.ndarray, raw_pixel_size_um: float):
    scale = raw_pixel_size_um / WORKING_PIXEL_SIZE_UM
    out_h = max(64, int(round(img.shape[0] * scale)))
    out_w = max(64, int(round(img.shape[1] * scale)))
    small = resize(img.astype(np.float32), (out_h, out_w), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    effective_px_y = raw_pixel_size_um * img.shape[0] / out_h
    effective_px_x = raw_pixel_size_um * img.shape[1] / out_w
    effective_px = float((effective_px_x + effective_px_y) / 2.0)
    return (small, effective_px)

def build_support_mask(dapi_small: np.ndarray, working_pixel_size_um: float, threshold_scale: float):
    work = np.log1p(np.clip(dapi_small.astype(np.float32), 0, None))
    sigma_px = max(0.5, GAUSSIAN_SIGMA_UM / working_pixel_size_um)
    blurred = gaussian_filter(work, sigma=sigma_px)
    finite = blurred[np.isfinite(blurred)]
    if finite.size == 0:
        raise RuntimeError('No finite pixels available for thresholding.')
    otsu = float(threshold_otsu(finite))
    threshold = otsu * threshold_scale
    mask = blurred > threshold
    closing_radius_px = max(1, int(round(CLOSING_RADIUS_UM / working_pixel_size_um)))
    mask = binary_closing(mask, footprint=disk(closing_radius_px))
    pixel_area_um2 = working_pixel_size_um ** 2
    min_object_px = max(1, int(round(MIN_OBJECT_AREA_UM2 / pixel_area_um2)))
    max_hole_px = max(1, int(round(MAX_HOLE_AREA_TO_FILL_UM2 / pixel_area_um2)))
    mask = remove_small_objects(mask, min_size=min_object_px)
    mask = remove_small_holes(mask, area_threshold=max_hole_px)
    return (mask.astype(bool), blurred, otsu, threshold)

def upsample_mask(mask_small: np.ndarray, raw_shape: tuple[int, int]):
    mask_full = resize(mask_small.astype(np.uint8), raw_shape, order=0, preserve_range=True, anti_aliasing=False)
    return mask_full > 0.5

def save_support_overlay(dapi: np.ndarray, mask: np.ndarray, out_path: Path, title: str):
    max_preview_dim = 2200
    factor = max(1.0, max(dapi.shape) / max_preview_dim)
    if factor > 1:
        preview_shape = (int(round(dapi.shape[0] / factor)), int(round(dapi.shape[1] / factor)))
        dapi_show = resize(dapi.astype(np.float32), preview_shape, order=1, preserve_range=True, anti_aliasing=True)
        mask_show = resize(mask.astype(np.uint8), preview_shape, order=0, preserve_range=True, anti_aliasing=False) > 0.5
    else:
        dapi_show = dapi
        mask_show = mask
    lo, hi = robust_display_limits(dapi_show)
    boundary = find_boundaries(mask_show, mode='outer')
    overlay = np.zeros((mask_show.shape[0], mask_show.shape[1], 4), dtype=np.float32)
    overlay[boundary, 0] = 1.0
    overlay[boundary, 1] = 0.25
    overlay[boundary, 2] = 0.1
    overlay[boundary, 3] = 0.95
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=QC_DPI)
    ax.imshow(dapi_show, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    ax.imshow(overlay, interpolation='nearest')
    ax.set_title(title + ' | QC/reference mask only', fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=QC_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def main() -> None:
    for filename in FILES_TO_PROCESS:
        path = RAW_DIR / filename
        if not path.exists():
            fail(f'Expected large-view CZI is missing:\n{path}')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = OUTPUT_PARENT / timestamp
    reference_dir = output_dir / 'references'
    mask_dir = output_dir / 'masks_QC_only'
    qc_dir = output_dir / 'QC'
    output_dir.mkdir(parents=True, exist_ok=False)
    reference_dir.mkdir(parents=True, exist_ok=False)
    mask_dir.mkdir(parents=True, exist_ok=False)
    qc_dir.mkdir(parents=True, exist_ok=False)
    summary_rows = []
    status_rows = []
    print('=' * 78)
    print('WT Figure 1C | Step 01 DAPI spatial references')
    print('=' * 78)
    print('Output:', output_dir)
    print()
    for index, filename in enumerate(FILES_TO_PROCESS, start=1):
        path = RAW_DIR / filename
        condition = infer_condition(filename)
        print(f'[{index}/{len(FILES_TO_PROCESS)}] {filename}')
        try:
            dapi, axes, shape, pixel_size_um = read_dapi_from_czi(path)
            dapi_tif = reference_dir / f'{path.stem}_DAPI_reference.tif'
            tifffile.imwrite(dapi_tif, dapi, photometric='minisblack')
            dapi_png = reference_dir / f'{path.stem}_DAPI_reference.png'
            save_dapi_reference_png(dapi=dapi, out_path=dapi_png, title=f'{filename} | {condition} | DAPI reference')
            dapi_small, effective_working_px_um = downsample_to_working_scale(dapi, pixel_size_um)
            mask_small, blurred, otsu, threshold = build_support_mask(dapi_small, effective_working_px_um, THRESHOLD_SCALE)
            support_mask = upsample_mask(mask_small, dapi.shape)
            mask_tif = mask_dir / f'{path.stem}_DAPI_support_mask_QC_ONLY.tif'
            tifffile.imwrite(mask_tif, support_mask.astype(np.uint8) * 255, photometric='minisblack')
            overlay_png = qc_dir / f'{path.stem}_DAPI_support_overlay.png'
            save_support_overlay(dapi=dapi, mask=support_mask, out_path=overlay_png, title=f'{filename} | {THRESHOLD_SCALE:.2f}× Otsu')
            field_width_um = dapi.shape[1] * pixel_size_um
            field_height_um = dapi.shape[0] * pixel_size_um
            summary_rows.append({'filename': filename, 'condition': condition, 'axes': axes, 'shape': json.dumps(shape), 'height_px': int(dapi.shape[0]), 'width_px': int(dapi.shape[1]), 'pixel_size_um': pixel_size_um, 'field_width_um': field_width_um, 'field_height_um': field_height_um, 'field_area_mm2': field_width_um * field_height_um / 1000000.0, 'dapi_channel_index': DAPI_CHANNEL_INDEX, 'reference_dapi_tif': str(dapi_tif), 'reference_dapi_png': str(dapi_png), 'qc_support_mask_tif': str(mask_tif), 'qc_overlay_png': str(overlay_png), 'support_mask_threshold_scale': THRESHOLD_SCALE, 'support_mask_otsu': otsu, 'support_mask_threshold': threshold, 'support_mask_fraction': float(support_mask.mean()), 'support_mask_role': 'QC_REFERENCE_ONLY_NOT_SPOT_EXCLUSION'})
            status_rows.append({'filename': filename, 'condition': condition, 'status': 'OK', 'error': ''})
            print(f'    pixel={pixel_size_um:.6f} um | FOV={field_width_um:.1f} x {field_height_um:.1f} um | support={100 * support_mask.mean():.1f}%')
        except Exception as exc:
            traceback_text = traceback.format_exc()
            error_path = output_dir / f'ERROR_{path.stem}.txt'
            error_path.write_text(traceback_text, encoding='utf-8')
            status_rows.append({'filename': filename, 'condition': condition, 'status': 'ERROR', 'error': repr(exc)})
            print('    ERROR:', exc)
    summary_df = pd.DataFrame(summary_rows)
    status_df = pd.DataFrame(status_rows)
    summary_df.to_csv(output_dir / 'DAPI_reference_summary.csv', index=False, encoding='utf-8-sig')
    status_df.to_csv(output_dir / 'processing_status.csv', index=False, encoding='utf-8-sig')
    n_ok = int((status_df['status'] == 'OK').sum())
    n_error = int((status_df['status'] == 'ERROR').sum())
    run_lines = ['WT Figure 1C | Step 01 DAPI spatial reference', f'timestamp={timestamp}', f'project_root={PROJECT_ROOT}', f'raw_dir={RAW_DIR}', f'output_dir={output_dir}', f'files_to_process={FILES_TO_PROCESS}', f'n_ok={n_ok}', f'n_error={n_error}', f'dapi_channel_index={DAPI_CHANNEL_INDEX}', '', 'Current formal image set:', 'SNAIL = 3 Lpic images', 'SAP_P4 = 1 Lpic image (additional P4 Lpic data may be added later)', 'Spic images = excluded from formal ROI workflow', '', 'CRITICAL SEMANTIC RULE:', 'The DAPI support mask is QC/reference only.', 'It MUST NOT be used as a hard exclusion mask for FISH spots.', 'Low-DAPI white-matter regions, including corpus callosum, must remain', 'eligible for downstream spot quantification.', '', 'Downstream plan:', '02 = full-image AF647 spot detection for every Lpic image', '03 = anatomical ROI definition (corpus callosum vs non-corpus-callosum)', '04 = ROI-level spot counts and spots/mm^2', '', 'raw_files_modified=no', 'spot_detection=not_performed', 'roi_selection=not_performed']
    (output_dir / 'run_info.txt').write_text('\n'.join(run_lines), encoding='utf-8')
    print()
    print('=' * 78)
    print('DONE')
    print('=' * 78)
    print('OK:', n_ok)
    print('ERROR:', n_error)
    print('Output:', output_dir)
    print()
    print('Please review:')
    print('  DAPI_reference_summary.csv')
    print('  references\\*_DAPI_reference.png')
    print('  QC\\*_DAPI_support_overlay.png')
    print()
    print('Reminder: support masks are QC/reference only and will NOT be used to delete spots.')
if __name__ == '__main__':
    main()
