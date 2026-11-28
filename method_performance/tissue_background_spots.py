from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from datetime import datetime
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max
from skimage.transform import resize
try:
    import czifile
except ImportError:
    print("\nERROR: Python package 'czifile' is required.\nInstall it with:\n\n    python -m pip install czifile\n", file=sys.stderr)
    raise
PROJECT_ROOT = Path(_sap_workspace)
RAW_DIR = PROJECT_ROOT / 'data_raw'
OUTPUT_PARENT = PROJECT_ROOT / 'data_processed' / '02_spot_detection'
FILES_TO_PROCESS = _sap_value('FILES_TO_PROCESS')
FISH_CHANNEL_INDEX = _sap_value('FISH_CHANNEL_INDEX')
DAPI_CHANNEL_INDEX = _sap_value('DAPI_CHANNEL_INDEX')
SIGNAL_SIGMA_UM = _sap_value('SIGNAL_SIGMA_UM')
BACKGROUND_SIGMA_UM = _sap_value('BACKGROUND_SIGMA_UM')
MIN_SPOT_DISTANCE_UM = _sap_value('MIN_SPOT_DISTANCE_UM')
DETECTION_SNR = _sap_value('DETECTION_SNR')
EXCLUDE_BORDER_UM = _sap_value('EXCLUDE_BORDER_UM')
DISPLAY_LOW_PERCENTILE = _sap_value('DISPLAY_LOW_PERCENTILE')
DISPLAY_HIGH_PERCENTILE = _sap_value('DISPLAY_HIGH_PERCENTILE')
QC_DPI = _sap_value('QC_DPI')
MAX_SPOTS_DRAWN_OVERVIEW = _sap_value('MAX_SPOTS_DRAWN_OVERVIEW')
QC_CROP_SIZE_UM = _sap_value('QC_CROP_SIZE_UM')
QC_CROP_CENTERS = _sap_value('QC_CROP_CENTERS')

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
    mapping = {'X': 'pixel_size_x_um', 'Y': 'pixel_size_y_um'}
    for elem in root.iter():
        if local_tag(elem.tag) != 'Distance':
            continue
        axis_id = elem.attrib.get('Id', '').strip().upper()
        if axis_id not in mapping:
            continue
        for child in elem.iter():
            if local_tag(child.tag) == 'Value' and child.text:
                value_m = safe_float(child.text)
                if np.isfinite(value_m):
                    out[mapping[axis_id]] = value_m * 1000000.0
                break
    return out

def extract_channel_2d(data: np.ndarray, axes: str, channel_index: int) -> np.ndarray:
    if len(axes) != data.ndim:
        raise RuntimeError(f'axes/data mismatch: axes={axes}, shape={data.shape}')
    indexer = []
    kept_axes = []
    for axis_name, size in zip(axes, data.shape):
        if axis_name == 'C':
            if channel_index >= size:
                raise IndexError(f'Requested channel {channel_index}, but C={size}')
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
        raise RuntimeError(f'Could not reduce channel to YX; remaining axes={kept_axes}, shape={arr.shape}')
    if kept_axes == ['X', 'Y']:
        arr = arr.T
    return arr

def read_fish_from_czi(path: Path):
    with czifile.CziFile(str(path)) as czi:
        axes = str(czi.axes)
        metadata_xml = xml_to_string(czi.metadata())
        data = np.asarray(czi.asarray())
    scaling = parse_scaling_um(metadata_xml)
    px_x = scaling['pixel_size_x_um']
    px_y = scaling['pixel_size_y_um']
    if not np.isfinite(px_x) or not np.isfinite(px_y):
        raise RuntimeError(f'Could not read XY pixel size from metadata: {path.name}')
    pixel_size_um = float((px_x + px_y) / 2.0)
    fish = extract_channel_2d(data=data, axes=axes, channel_index=FISH_CHANNEL_INDEX).astype(np.float32)
    return (fish, axes, pixel_size_um)

def robust_sigma_mad(x: np.ndarray) -> tuple[float, float]:
    values = np.asarray(x, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(values))
    return (med, sigma)

def enhance_spots(raw: np.ndarray, pixel_size_um: float):
    sigma_signal_px = max(0.5, SIGNAL_SIGMA_UM / pixel_size_um)
    sigma_background_px = max(sigma_signal_px + 0.5, BACKGROUND_SIGMA_UM / pixel_size_um)
    smooth = gaussian_filter(raw, sigma=sigma_signal_px)
    background = gaussian_filter(raw, sigma=sigma_background_px)
    enhanced = smooth - background
    return (enhanced.astype(np.float32), background.astype(np.float32), sigma_signal_px, sigma_background_px)

def detect_spots(raw: np.ndarray, pixel_size_um: float, snr_threshold: float):
    enhanced, background, sigma_signal_px, sigma_background_px = enhance_spots(raw, pixel_size_um)
    center, noise_sigma = robust_sigma_mad(enhanced)
    if not np.isfinite(noise_sigma) or noise_sigma <= 0:
        raise RuntimeError('Could not estimate robust noise sigma.')
    threshold_abs = center + snr_threshold * noise_sigma
    min_distance_px = max(1, int(round(MIN_SPOT_DISTANCE_UM / pixel_size_um)))
    border_px = max(0, int(round(EXCLUDE_BORDER_UM / pixel_size_um)))
    coords_yx = peak_local_max(enhanced, min_distance=min_distance_px, threshold_abs=threshold_abs, exclude_border=border_px)
    return {'coords_yx': coords_yx, 'enhanced': enhanced, 'background': background, 'robust_center': center, 'robust_noise_sigma': noise_sigma, 'threshold_abs': threshold_abs, 'signal_sigma_px': sigma_signal_px, 'background_sigma_px': sigma_background_px, 'min_distance_px': min_distance_px, 'border_px': border_px}

def build_spot_table(filename: str, condition: str, raw: np.ndarray, pixel_size_um: float, detection: dict) -> pd.DataFrame:
    coords = detection['coords_yx']
    if len(coords) == 0:
        return pd.DataFrame(columns=['image_name', 'condition', 'spot_id', 'x_px', 'y_px', 'x_um', 'y_um', 'raw_peak_intensity', 'local_background_intensity', 'background_subtracted_peak', 'enhanced_peak', 'robust_snr'])
    y = coords[:, 0].astype(int)
    x = coords[:, 1].astype(int)
    raw_peak = raw[y, x].astype(float)
    local_bg = detection['background'][y, x].astype(float)
    enhanced_peak = detection['enhanced'][y, x].astype(float)
    robust_snr = (enhanced_peak - detection['robust_center']) / detection['robust_noise_sigma']
    return pd.DataFrame({'image_name': filename, 'condition': condition, 'spot_id': np.arange(1, len(coords) + 1), 'x_px': x, 'y_px': y, 'x_um': x * pixel_size_um, 'y_um': y * pixel_size_um, 'raw_peak_intensity': raw_peak, 'local_background_intensity': local_bg, 'background_subtracted_peak': raw_peak - local_bg, 'enhanced_peak': enhanced_peak, 'robust_snr': robust_snr})

def display_limits(img: np.ndarray):
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(np.percentile(finite, DISPLAY_LOW_PERCENTILE))
    hi = float(np.percentile(finite, DISPLAY_HIGH_PERCENTILE))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)

def save_overview_qc(raw: np.ndarray, spot_df: pd.DataFrame, out_path: Path, title: str):
    max_dim = 2400
    factor = max(1.0, max(raw.shape) / max_dim)
    if factor > 1:
        preview_shape = (int(round(raw.shape[0] / factor)), int(round(raw.shape[1] / factor)))
        image_show = resize(raw, preview_shape, order=1, preserve_range=True, anti_aliasing=True)
    else:
        image_show = raw
    lo, hi = display_limits(image_show)
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=QC_DPI)
    ax.imshow(image_show, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    if not spot_df.empty:
        draw_df = spot_df
        if len(draw_df) > MAX_SPOTS_DRAWN_OVERVIEW:
            step = int(np.ceil(len(draw_df) / MAX_SPOTS_DRAWN_OVERVIEW))
            draw_df = draw_df.iloc[::step]
        ax.scatter(draw_df['x_px'] / factor, draw_df['y_px'] / factor, s=2.0, facecolors='none', edgecolors='red', linewidths=0.25, alpha=0.65)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=QC_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def save_crop_qcs(raw: np.ndarray, spot_df: pd.DataFrame, pixel_size_um: float, out_dir: Path, filename: str):
    crop_px = max(64, int(round(QC_CROP_SIZE_UM / pixel_size_um)))
    half = crop_px // 2
    h, w = raw.shape
    for idx, (fx, fy) in enumerate(QC_CROP_CENTERS, start=1):
        cx = int(round(w * fx))
        cy = int(round(h * fy))
        x0 = max(0, cx - half)
        x1 = min(w, cx + half)
        y0 = max(0, cy - half)
        y1 = min(h, cy + half)
        crop = raw[y0:y1, x0:x1]
        sub = spot_df.loc[spot_df['x_px'].between(x0, x1 - 1) & spot_df['y_px'].between(y0, y1 - 1)].copy()
        lo, hi = display_limits(crop)
        fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=QC_DPI)
        ax.imshow(crop, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        if not sub.empty:
            ax.scatter(sub['x_px'] - x0, sub['y_px'] - y0, s=16, facecolors='none', edgecolors='red', linewidths=0.6)
        ax.set_title(f'{filename} | crop {idx} | detected={len(sub)}', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout(pad=0.35)
        out_path = out_dir / f'crop_{idx:02d}.png'
        fig.savefig(out_path, dpi=QC_DPI, bbox_inches='tight', facecolor='white')
        plt.close(fig)

def main() -> None:
    for filename in FILES_TO_PROCESS:
        path = RAW_DIR / filename
        if not path.exists():
            fail(f'Missing raw CZI:\n{path}')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = OUTPUT_PARENT / timestamp
    spot_dir = out / 'spots'
    overview_dir = out / 'QC_overview'
    crop_root = out / 'QC_crops'
    source_dir = out / 'source'
    out.mkdir(parents=True, exist_ok=False)
    spot_dir.mkdir(parents=True, exist_ok=False)
    overview_dir.mkdir(parents=True, exist_ok=False)
    crop_root.mkdir(parents=True, exist_ok=False)
    source_dir.mkdir(parents=True, exist_ok=False)
    all_spot_tables = []
    summary_rows = []
    status_rows = []
    print('=' * 80)
    print('WT Figure 1C | Step 02 full-image 488 spot detection')
    print('=' * 80)
    print('Frozen formal SNR:', DETECTION_SNR)
    print('Output:', out)
    print()
    for index, filename in enumerate(FILES_TO_PROCESS, start=1):
        path = RAW_DIR / filename
        condition = infer_condition(filename)
        print(f'[{index}/{len(FILES_TO_PROCESS)}] {filename}')
        try:
            raw, axes, pixel_size_um = read_fish_from_czi(path)
            detection = detect_spots(raw, pixel_size_um, DETECTION_SNR)
            spot_df = build_spot_table(filename=filename, condition=condition, raw=raw, pixel_size_um=pixel_size_um, detection=detection)
            spot_csv = spot_dir / f'{path.stem}_spots.csv'
            spot_df.to_csv(spot_csv, index=False, encoding='utf-8-sig')
            all_spot_tables.append(spot_df)
            image_area_mm2 = raw.shape[0] * raw.shape[1] * pixel_size_um ** 2 / 1000000.0
            n_spots = len(spot_df)
            whole_field_density = n_spots / image_area_mm2
            summary_rows.append({'image_name': filename, 'condition': condition, 'axes': axes, 'height_px': int(raw.shape[0]), 'width_px': int(raw.shape[1]), 'pixel_size_um': pixel_size_um, 'full_image_area_mm2': image_area_mm2, 'fish_channel_index': FISH_CHANNEL_INDEX, 'detection_snr': DETECTION_SNR, 'signal_sigma_um': SIGNAL_SIGMA_UM, 'background_sigma_um': BACKGROUND_SIGMA_UM, 'min_spot_distance_um': MIN_SPOT_DISTANCE_UM, 'robust_center': detection['robust_center'], 'robust_noise_sigma': detection['robust_noise_sigma'], 'absolute_enhanced_threshold': detection['threshold_abs'], 'n_detected_spots': n_spots, 'whole_field_spots_per_mm2': whole_field_density, 'spot_csv': str(spot_csv)})
            overview_path = overview_dir / f'{path.stem}_spots_overview.png'
            save_overview_qc(raw=raw, spot_df=spot_df, out_path=overview_path, title=f'{filename} | {condition} | SNR={DETECTION_SNR:.1f} | n={n_spots}')
            crop_dir = crop_root / path.stem
            crop_dir.mkdir(parents=True, exist_ok=False)
            save_crop_qcs(raw=raw, spot_df=spot_df, pixel_size_um=pixel_size_um, out_dir=crop_dir, filename=filename)
            status_rows.append({'image_name': filename, 'condition': condition, 'status': 'OK', 'error': ''})
            print(f'    px={pixel_size_um:.6f} um | spots={n_spots:,} | whole-field={whole_field_density:,.1f}/mm^2')
        except Exception as exc:
            traceback_text = traceback.format_exc()
            (out / f'ERROR_{path.stem}.txt').write_text(traceback_text, encoding='utf-8')
            status_rows.append({'image_name': filename, 'condition': condition, 'status': 'ERROR', 'error': repr(exc)})
            print('    ERROR:', exc)
    summary_df = pd.DataFrame(summary_rows)
    status_df = pd.DataFrame(status_rows)
    if all_spot_tables:
        all_spots_df = pd.concat(all_spot_tables, ignore_index=True)
    else:
        all_spots_df = pd.DataFrame()
    summary_df.to_csv(source_dir / 'detection_summary.csv', index=False, encoding='utf-8-sig')
    all_spots_df.to_csv(source_dir / 'all_spots.csv', index=False, encoding='utf-8-sig')
    status_df.to_csv(source_dir / 'processing_status.csv', index=False, encoding='utf-8-sig')
    run_lines = ['WT Figure 1C | Step 02 full-image 488 spot detection | 3 SNAIL + 3 real SAP(P4)', f'timestamp={timestamp}', f'project_root={PROJECT_ROOT}', f'raw_dir={RAW_DIR}', f'files={FILES_TO_PROCESS}', '', 'CHANNEL ORDER:', 'channel 0 = 488 / EGFP-probe signal', 'channel 1 = DAPI', f'fish_channel_index={FISH_CHANNEL_INDEX}', '', f'signal_sigma_um={SIGNAL_SIGMA_UM}', f'background_sigma_um={BACKGROUND_SIGMA_UM}', f'min_spot_distance_um={MIN_SPOT_DISTANCE_UM}', f'detection_snr={DETECTION_SNR}', f'exclude_border_um={EXCLUDE_BORDER_UM}', '', 'CRITICAL:', 'No DAPI/tissue mask was used to exclude spots.', 'All detected 488 puncta across the Lpic field are retained.', '', 'Next step after threshold freeze:', '03 anatomical ROI definition: corpus callosum vs non-corpus-callosum.', '04 count spots within equal-area ROIs and report spots/mm^2.']
    (out / 'run_info.txt').write_text('\n'.join(run_lines), encoding='utf-8')
    print()
    print('=' * 80)
    print('DONE')
    print('=' * 80)
    print('Output:', out)
    print()
    print('Review FIRST:')
    print('  QC_overview\\')
    print('  QC_crops\\')
    print()
    print('Review the red-circle QC for all six real Lpic images before proceeding to the updated ROI-definition step.')
if __name__ == '__main__':
    main()
