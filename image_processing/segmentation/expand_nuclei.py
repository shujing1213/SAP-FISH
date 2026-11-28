from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage.segmentation import expand_labels, find_boundaries
EXPANSION_PIXELS_LIST = _sap_value('EXPANSION_PIXELS_LIST')
QC_ROI_SIZE = _sap_value('QC_ROI_SIZE')

def get_project_root() -> Path:
    return Path(_sap_workspace)

def read_tiff_2d(file_path: Path) -> np.ndarray:
    with tiff.TiffFile(str(file_path)) as tif:
        arr = tif.pages[0].asarray()
    if arr.ndim != 2:
        raise RuntimeError(f'读取到的第 1 页不是 2D 图像: {file_path}, shape={arr.shape}')
    return arr

def normalize_for_display(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    (lo, hi) = np.percentile(img, (1, 99.7))
    return np.clip((img - lo) / (hi - lo + 1e-08), 0, 1)

def crop_center(img: np.ndarray, size: int):
    (h, w) = img.shape
    (cy, cx) = (h // 2, w // 2)
    half = size // 2
    (y0, y1) = (max(0, cy - half), min(h, cy + half))
    (x0, x1) = (max(0, cx - half), min(w, cx + half))
    return (img[y0:y1, x0:x1], (y0, y1, x0, x1))

def main():
    project_root = get_project_root()
    seg_dir = project_root / 'data_processed' / 'segmentation'
    nuclei_path = Path(_sap_value('NUCLEUS_MASK'))
    if not nuclei_path.is_absolute():
        nuclei_path = project_root / nuclei_path
    dapi_path = seg_dir / 'ARC_1R_DAPI_for_segmentation.tif'
    if not nuclei_path.exists():
        raise FileNotFoundError('找不到 nuclei mask。请在正式配置中指定已确认的细胞核mask路径 NUCLEUS_MASK。')
    if not dapi_path.exists():
        raise FileNotFoundError('找不到 ARC_1R_DAPI_for_segmentation.tif。请先运行 tiff_cellpose.py 生成正式DAPI输入，或指定已存在的正式DAPI文件。')
    nuclei = read_tiff_2d(nuclei_path).astype(np.uint32)
    dapi = normalize_for_display(read_tiff_2d(dapi_path))
    (roi_dapi, (y0, y1, x0, x1)) = crop_center(dapi, QC_ROI_SIZE)
    print('\nExpand nuclei masks to approximate cell masks')
    print('=' * 80)
    print(f'Input nuclei mask: {nuclei_path}')
    print(f'Nuclei count: {int(nuclei.max())}')
    if EXPANSION_PIXELS_LIST != [4]:
        raise ValueError('Formal cell RNA counts require 4 px expansion')
    for px in EXPANSION_PIXELS_LIST:
        expanded = expand_labels(nuclei, distance=px).astype(np.uint32)
        out_mask = seg_dir / f'ARC_1R_cell_masks_expanded_{px}px.tif'
        tiff.imwrite(str(out_mask), expanded)
        roi_expanded = expanded[y0:y1, x0:x1]
        roi_nuclei = nuclei[y0:y1, x0:x1]
        expanded_boundary = find_boundaries(roi_expanded, mode='outer')
        nuclei_boundary = find_boundaries(roi_nuclei, mode='outer')
        (fig, ax) = plt.subplots(figsize=(8, 8), dpi=220)
        ax.imshow(roi_dapi, cmap='gray', vmin=0, vmax=0.85)
        ax.imshow(np.ma.masked_where(~expanded_boundary, expanded_boundary), cmap='spring', alpha=0.9)
        ax.imshow(np.ma.masked_where(~nuclei_boundary, nuclei_boundary), cmap='winter', alpha=0.9)
        ax.axis('off')
        ax.set_title(f'Cell mask expansion QC: {px} px\nblue=nuclei, pink=expanded cell territory', fontsize=12)
        qc_path = seg_dir / f'ARC_1R_cell_expansion_qc_{px}px.png'
        plt.savefig(qc_path, bbox_inches='tight')
        plt.close()
        print(f'{px:2d} px expansion -> {out_mask}')
        print(f'                 QC -> {qc_path}')
if __name__ == '__main__':
    main()
