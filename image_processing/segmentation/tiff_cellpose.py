from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import time
import numpy as np
import pandas as pd
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
CELLPOSE_DIAMETER = _sap_value('CELLPOSE_DIAMETER')
CELLPROB_THRESHOLD = _sap_value('CELLPROB_THRESHOLD')
FLOW_THRESHOLD = _sap_value('FLOW_THRESHOLD')
QC_ROI_SIZE = _sap_value('QC_ROI_SIZE')

def get_project_root() -> Path:
    return Path(_sap_workspace)

def read_tiff_2d(file_path: Path) -> np.ndarray:
    with tiff.TiffFile(str(file_path)) as tif:
        arr = tif.pages[0].asarray()
    if arr.ndim != 2:
        raise RuntimeError(f'读取到的第 1 页不是 2D 图像: {file_path}, shape={arr.shape}')
    return arr

def normalize_for_cellpose(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, (1, 99.7))
    return np.clip((img - lo) / (hi - lo + 1e-08), 0, 1).astype(np.float32)

def get_1r_dapi_path(project_root: Path) -> Path:
    manifest_path = project_root / 'data_processed' / 'ARC_round_manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError('找不到 ARC_round_manifest.csv。请先运行 tiff_manifest.py。')
    manifest = pd.read_csv(manifest_path)
    row = manifest[(manifest['round'] == 1) & (manifest['is_dapi'] == True)].iloc[0]
    round_folder = str(row['round_folder'])
    raw_path = Path(row['file_path'])
    registered_path = project_root / 'data_processed' / 'registered' / round_folder / f'{raw_path.stem}_aligned.TIF'
    if registered_path.exists():
        return registered_path
    return raw_path

def crop_center(img: np.ndarray, size: int):
    h, w = img.shape
    cy, cx = (h // 2, w // 2)
    half = size // 2
    y0, y1 = (max(0, cy - half), min(h, cy + half))
    x0, x1 = (max(0, cx - half), min(w, cx + half))
    return (img[y0:y1, x0:x1], (y0, y1, x0, x1))

def main():
    project_root = get_project_root()
    seg_dir = project_root / 'data_processed' / 'segmentation'
    seg_dir.mkdir(parents=True, exist_ok=True)
    dapi_path = get_1r_dapi_path(project_root)
    print('\nCellpose nuclei segmentation on 1R DAPI')
    print('=' * 80)
    print(f'Input DAPI: {dapi_path}')
    dapi_raw = read_tiff_2d(dapi_path)
    dapi_norm = normalize_for_cellpose(dapi_raw)
    tiff.imwrite(str(seg_dir / 'ARC_1R_DAPI_for_segmentation.tif'), dapi_raw.astype(dapi_raw.dtype))
    try:
        import torch
        gpu = bool(torch.cuda.is_available())
    except Exception:
        gpu = False
    try:
        from cellpose import models
    except ImportError as exc:
        raise ImportError('找不到 cellpose。请先运行: pip install cellpose') from exc
    print(f'GPU enabled: {gpu}')
    print(f'Cellpose parameters: model_type=nuclei, diameter={CELLPOSE_DIAMETER}, cellprob_threshold={CELLPROB_THRESHOLD}, flow_threshold={FLOW_THRESHOLD}')
    model = models.CellposeModel(gpu=gpu, model_type='nuclei')
    start = time.time()
    result = model.eval(dapi_norm, diameter=CELLPOSE_DIAMETER, channels=[0, 0], cellprob_threshold=CELLPROB_THRESHOLD, flow_threshold=FLOW_THRESHOLD)
    masks = result[0].astype(np.uint32)
    elapsed = time.time() - start
    n_nuclei = int(masks.max())
    print(f'Segmentation finished in {elapsed:.1f} sec')
    print(f'Nuclei count: {n_nuclei}')
    mask_path = seg_dir / 'ARC_1R_nuclei_masks.tif'
    tiff.imwrite(str(mask_path), masks)
    roi_dapi, (y0, y1, x0, x1) = crop_center(dapi_norm, QC_ROI_SIZE)
    roi_masks = masks[y0:y1, x0:x1]
    boundaries = find_boundaries(roi_masks, mode='outer')
    fig, ax = plt.subplots(figsize=(8, 8), dpi=220)
    ax.imshow(roi_dapi, cmap='gray', vmin=0, vmax=0.85)
    ax.imshow(np.ma.masked_where(~boundaries, boundaries), cmap='autumn', alpha=0.9)
    ax.axis('off')
    ax.set_title(f'1R DAPI nuclei segmentation QC\nnuclei={n_nuclei}', fontsize=12)
    qc_path = seg_dir / 'ARC_1R_nuclei_segmentation_qc.png'
    plt.savefig(qc_path, bbox_inches='tight')
    plt.close()
    print('\n输出文件:')
    print(mask_path)
    print(qc_path)
    print('下一步：如需人工修正，运行 curate_nuclei.py；接受mask后运行 expand_nuclei.py。')
if __name__ == '__main__':
    main()
