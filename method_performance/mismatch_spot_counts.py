from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
from datetime import datetime
import csv
import json
import traceback
import numpy as np
PROJECT_ROOT = Path(_sap_workspace)
RAW_DIR = PROJECT_ROOT / 'data_raw'
OUT_ROOT = PROJECT_ROOT / 'data_processed' / '01_spot_count'
DAPI_CHANNEL = _sap_value('DAPI_CHANNEL')
SPOT_CHANNEL = _sap_value('SPOT_CHANNEL')
SPOT_THRESHOLD = _sap_value('SPOT_THRESHOLD')
BACKGROUND_SIGMA = _sap_value('BACKGROUND_SIGMA')
MIN_SPOT_AREA = _sap_value('MIN_SPOT_AREA')
SPOT_MIN_DISTANCE = _sap_value('SPOT_MIN_DISTANCE')
MAX_SPOT_AREA = _sap_value('MAX_SPOT_AREA')
DAPI_SMOOTH_SIGMA = _sap_value('DAPI_SMOOTH_SIGMA')
MIN_NUCLEUS_AREA = _sap_value('MIN_NUCLEUS_AREA')
MAX_NUCLEUS_AREA = _sap_value('MAX_NUCLEUS_AREA')
NUCLEUS_MIN_DISTANCE = _sap_value('NUCLEUS_MIN_DISTANCE')
EXCLUDE_BORDER_NUCLEI = _sap_value('EXCLUDE_BORDER_NUCLEI')

def read_czi_as_cyx(path):
    try:
        import czifile
    except ImportError as e:
        raise ImportError('缺少 czifile。请运行：pip install czifile') from e
    with czifile.CziFile(str(path)) as czi:
        arr = czi.asarray()
        axes = str(czi.axes).upper()
    squeeze_idx = [i for i, (ax, n) in enumerate(zip(axes, arr.shape)) if ax not in ('C', 'Y', 'X') and n == 1]
    if squeeze_idx:
        arr = np.squeeze(arr, axis=tuple(squeeze_idx))
        axes = ''.join((ax for i, ax in enumerate(axes) if i not in squeeze_idx))
    if not all((ax in axes for ax in ('C', 'Y', 'X'))):
        raise ValueError(f'无法解析 CZI axes={axes}, shape={arr.shape}')
    c_idx = axes.index('C')
    y_idx = axes.index('Y')
    x_idx = axes.index('X')
    keep = {c_idx, y_idx, x_idx}
    reduce_axes = tuple((i for i in range(arr.ndim) if i not in keep))
    if reduce_axes:
        arr = np.max(arr, axis=reduce_axes)
    remaining_axes = [ax for ax in axes if ax in ('C', 'Y', 'X')]
    unique_axes = []
    for ax in remaining_axes:
        if ax not in unique_axes:
            unique_axes.append(ax)
    if set(unique_axes) != {'C', 'Y', 'X'}:
        raise ValueError(f'projection 后无法重排为 CYX：axes={axes}, remaining={unique_axes}')
    perm = (unique_axes.index('C'), unique_axes.index('Y'), unique_axes.index('X'))
    cyx = np.transpose(arr, perm)
    return cyx

def robust_uint8(arr, low=0.5, high=99.8):
    a = np.asarray(arr, dtype=np.float32)
    vals = a[np.isfinite(a)]
    if vals.size == 0:
        return np.zeros_like(a, dtype=np.uint8)
    lo, hi = np.percentile(vals, [low, high])
    if hi <= lo:
        hi = lo + 1
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    return (a * 255).astype(np.uint8)

def segment_nuclei(dapi):
    from scipy import ndimage as ndi
    from skimage import filters, morphology, segmentation, measure, feature
    img = filters.gaussian(dapi.astype(np.float32), sigma=DAPI_SMOOTH_SIGMA, preserve_range=True)
    threshold = filters.threshold_otsu(img)
    mask = img > threshold
    mask = morphology.remove_small_objects(mask, min_size=MIN_NUCLEUS_AREA)
    mask = morphology.binary_closing(mask, morphology.disk(3))
    mask = ndi.binary_fill_holes(mask)
    distance = ndi.distance_transform_edt(mask)
    coords = feature.peak_local_max(distance, min_distance=NUCLEUS_MIN_DISTANCE, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = segmentation.watershed(-distance, markers, mask=mask)
    clean = np.zeros_like(labels, dtype=np.int32)
    next_id = 1
    h, w = labels.shape
    for region in measure.regionprops(labels):
        area = region.area
        if area < MIN_NUCLEUS_AREA or area > MAX_NUCLEUS_AREA:
            continue
        if EXCLUDE_BORDER_NUCLEI:
            minr, minc, maxr, maxc = region.bbox
            if minr == 0 or minc == 0 or maxr == h or (maxc == w):
                continue
        clean[labels == region.label] = next_id
        next_id += 1
    return (clean, float(threshold))

def detect_spots(signal):
    from scipy import ndimage as ndi
    from skimage import filters, morphology, segmentation, measure, feature
    raw = signal.astype(np.float32)
    bg = filters.gaussian(raw, sigma=BACKGROUND_SIGMA, preserve_range=True)
    corrected = raw - bg
    corrected[corrected < 0] = 0
    corrected_smooth = filters.gaussian(corrected, sigma=0.7, preserve_range=True)
    mask = corrected_smooth > SPOT_THRESHOLD
    mask = morphology.remove_small_objects(mask, min_size=MIN_SPOT_AREA)
    distance = ndi.distance_transform_edt(mask)
    coords = feature.peak_local_max(distance, min_distance=SPOT_MIN_DISTANCE, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    if len(coords):
        labels = segmentation.watershed(-distance, markers, mask=mask)
    else:
        labels = measure.label(mask)
    clean = np.zeros_like(labels, dtype=np.int32)
    spot_rows = []
    next_id = 1
    for region in measure.regionprops(labels, intensity_image=raw):
        if region.area < MIN_SPOT_AREA:
            continue
        if region.area > MAX_SPOT_AREA:
            continue
        clean[labels == region.label] = next_id
        spot_rows.append({'spot_id': next_id, 'centroid_y': float(region.centroid[0]), 'centroid_x': float(region.centroid[1]), 'area_px': int(region.area), 'mean_raw_intensity': float(region.mean_intensity), 'max_raw_intensity': float(region.max_intensity)})
        next_id += 1
    return (corrected_smooth, mask, clean, spot_rows)

def save_qc(dapi, signal, nuclei_labels, spot_mask, spot_labels, out_png, title, nuclei_count, total_spots, spots_per_cell):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage import segmentation, measure
    fig, axs = plt.subplots(1, 4, figsize=(18, 5))
    axs[0].imshow(robust_uint8(dapi), cmap='gray')
    nuc_bound = segmentation.find_boundaries(nuclei_labels, mode='outer')
    axs[0].imshow(np.ma.masked_where(~nuc_bound, nuc_bound), cmap='autumn', alpha=0.8)
    axs[0].set_title(f'DAPI nuclei\nn={nuclei_count}')
    axs[0].axis('off')
    axs[1].imshow(robust_uint8(signal), cmap='gray')
    axs[1].set_title('ACTIN raw signal')
    axs[1].axis('off')
    axs[2].imshow(spot_mask, cmap='gray')
    axs[2].set_title(f'Threshold mask\nthreshold={SPOT_THRESHOLD}')
    axs[2].axis('off')
    axs[3].imshow(robust_uint8(signal), cmap='gray')
    for region in measure.regionprops(spot_labels):
        y, x = region.centroid
        axs[3].plot(x, y, marker='o', markersize=2.2, markerfacecolor='none', markeredgecolor='red', markeredgewidth=0.5)
    axs[3].set_title(f'Detected spots = {total_spots}\nspots/cell = {spots_per_cell:.2f}')
    axs[3].axis('off')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches='tight')
    plt.close(fig)

def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f'找不到 data_raw：{RAW_DIR}')
    czi_files = sorted(RAW_DIR.rglob('*.czi'))
    if not czi_files:
        raise FileNotFoundError(f'{RAW_DIR} 中没有 .czi 文件')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = OUT_ROOT / timestamp
    qc_dir = out_dir / 'qc'
    qc_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_spot_rows = []
    errors = []
    for path in czi_files:
        rel = path.relative_to(RAW_DIR)
        try:
            cyx = read_czi_as_cyx(path)
            if cyx.shape[0] <= max(DAPI_CHANNEL, SPOT_CHANNEL):
                raise ValueError(f'通道不足：shape={cyx.shape}')
            dapi = cyx[DAPI_CHANNEL]
            signal = cyx[SPOT_CHANNEL]
            nuclei_labels, dapi_threshold = segment_nuclei(dapi)
            corrected, spot_mask, spot_labels, spot_rows = detect_spots(signal)
            nuclei_count = int(nuclei_labels.max())
            total_spots = int(spot_labels.max())
            if nuclei_count > 0:
                spots_per_cell = total_spots / nuclei_count
            else:
                spots_per_cell = np.nan
            summary_rows.append({'file': str(rel), 'spot_threshold': SPOT_THRESHOLD, 'background_sigma': BACKGROUND_SIGMA, 'dapi_threshold_otsu': dapi_threshold, 'nuclei_count': nuclei_count, 'total_spots': total_spots, 'spots_per_cell': spots_per_cell})
            for row in spot_rows:
                all_spot_rows.append({'file': str(rel), **row})
            safe_name = path.stem.replace(' ', '_')
            save_qc(dapi=dapi, signal=signal, nuclei_labels=nuclei_labels, spot_mask=spot_mask, spot_labels=spot_labels, out_png=qc_dir / f'{safe_name}_QC.png', title=path.name, nuclei_count=nuclei_count, total_spots=total_spots, spots_per_cell=spots_per_cell)
        except Exception as e:
            errors.append({'file': str(rel), 'error': repr(e), 'traceback': traceback.format_exc()})
    if summary_rows:
        with open(out_dir / 'spot_count_summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    if all_spot_rows:
        with open(out_dir / 'spot_components.csv', 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_spot_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_spot_rows)
    with open(out_dir / 'errors.json', 'w', encoding='utf-8') as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)
    params = {'SPOT_THRESHOLD': SPOT_THRESHOLD, 'BACKGROUND_SIGMA': BACKGROUND_SIGMA, 'MIN_SPOT_AREA': MIN_SPOT_AREA, 'SPOT_MIN_DISTANCE': SPOT_MIN_DISTANCE, 'MAX_SPOT_AREA': MAX_SPOT_AREA, 'DAPI_CHANNEL': DAPI_CHANNEL, 'SPOT_CHANNEL': SPOT_CHANNEL, 'DAPI_SMOOTH_SIGMA': DAPI_SMOOTH_SIGMA, 'MIN_NUCLEUS_AREA': MIN_NUCLEUS_AREA, 'MAX_NUCLEUS_AREA': MAX_NUCLEUS_AREA, 'NUCLEUS_MIN_DISTANCE': NUCLEUS_MIN_DISTANCE, 'EXCLUDE_BORDER_NUCLEI': EXCLUDE_BORDER_NUCLEI}
    with open(out_dir / 'run_parameters.json', 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    print('\n=== SNAIL ACTIN matched spot counting ===')
    print(f'SPOT_THRESHOLD = {SPOT_THRESHOLD}')
    for row in summary_rows:
        print(f"{row['file']}: nuclei={row['nuclei_count']}, spots={row['total_spots']}, spots/cell={row['spots_per_cell']:.2f}")
    print(f'\n输出目录：\n{out_dir}')
    if errors:
        print(f'\n注意：有 {len(errors)} 个文件处理失败，请看 errors.json')
    else:
        print('\n全部文件处理成功。')
    print('\n先看 qc 文件夹中的 overlay。\n如果 spot 明显漏检，就降低 SPOT_THRESHOLD；\n如果背景碎点太多，就提高 SPOT_THRESHOLD。\n一旦选定阈值，3 个 sample 保持同一个数值。')
if __name__ == '__main__':
    main()
