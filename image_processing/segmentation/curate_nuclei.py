from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage.draw import disk
from skimage.segmentation import find_boundaries
ADD_NUCLEUS_RADIUS_PX = _sap_value('ADD_NUCLEUS_RADIUS_PX')
ADD_OVERWRITES_EXISTING_LABELS = _sap_value('ADD_OVERWRITES_EXISTING_LABELS')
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
    lo, hi = np.percentile(img, (1, 99.7))
    return np.clip((img - lo) / (hi - lo + 1e-08), 0, 1)

def get_input_mask(project_root: Path) -> Path:
    mask_path = Path(_sap_value('NUCLEUS_MASK'))
    if not mask_path.is_absolute():
        mask_path = project_root / mask_path
    if not mask_path.is_file():
        raise FileNotFoundError(f'Explicit nuclei mask not found: {mask_path}. Set NUCLEUS_MASK to the accepted mask.')
    return mask_path


def find_dapi(project_root: Path) -> Path:
    dapi_path = project_root / 'data_processed' / 'segmentation' / 'ARC_1R_DAPI_for_segmentation.tif'
    if dapi_path.exists():
        return dapi_path
    manifest_path = project_root / 'data_processed' / 'ARC_round_manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError('找不到 ARC_round_manifest.csv。请先运行 tiff_manifest.py。')
    manifest = pd.read_csv(manifest_path)
    row = manifest[(manifest['round'] == 1) & (manifest['is_dapi'] == True)].iloc[0]
    raw_path = Path(row['file_path'])
    round_folder = str(row['round_folder'])
    registered_path = project_root / 'data_processed' / 'registered' / round_folder / f'{raw_path.stem}_aligned.TIF'
    return registered_path if registered_path.exists() else raw_path

def remove_labels_by_points(mask: np.ndarray, points_yx: np.ndarray):
    removed = []
    curated = mask.copy()
    h, w = curated.shape
    for y, x in points_yx:
        yy, xx = (int(round(y)), int(round(x)))
        if yy < 0 or yy >= h or xx < 0 or (xx >= w):
            continue
        label_id = int(curated[yy, xx])
        if label_id > 0:
            curated[curated == label_id] = 0
            removed.append(label_id)
    return (curated, removed)

def add_labels_by_points(mask: np.ndarray, points_yx: np.ndarray, radius: int, overwrite_existing: bool):
    curated = mask.copy()
    h, w = curated.shape
    next_label = int(curated.max()) + 1
    added = []
    for y, x in points_yx:
        yy, xx = (int(round(y)), int(round(x)))
        if yy < 0 or yy >= h or xx < 0 or (xx >= w):
            continue
        rr, cc = disk((yy, xx), radius=radius, shape=curated.shape)
        if overwrite_existing:
            fill_idx = np.ones_like(rr, dtype=bool)
        else:
            fill_idx = curated[rr, cc] == 0
        if np.sum(fill_idx) < 5:
            continue
        curated[rr[fill_idx], cc[fill_idx]] = next_label
        added.append({'label': next_label, 'y': yy, 'x': xx, 'radius_px': radius})
        next_label += 1
    return (curated, added)

def crop_center(img: np.ndarray, size: int):
    h, w = img.shape
    cy, cx = (h // 2, w // 2)
    half = size // 2
    y0, y1 = (max(0, cy - half), min(h, cy + half))
    x0, x1 = (max(0, cx - half), min(w, cx + half))
    return (img[y0:y1, x0:x1], (y0, y1, x0, x1))

def main():
    project_root = get_project_root()
    out_dir = project_root / 'data_processed' / 'segmentation_manual_curation'
    out_dir.mkdir(parents=True, exist_ok=True)
    dapi_path = find_dapi(project_root)
    mask_path = get_input_mask(project_root)
    dapi = read_tiff_2d(dapi_path)
    dapi_norm = normalize_for_display(dapi)
    mask = read_tiff_2d(mask_path).astype(np.uint32)
    print('\nManual nuclei mask curation')
    print('=' * 80)
    print(f'DAPI: {dapi_path}')
    print(f'Input mask: {mask_path}')
    print(f'Initial label count: {int(mask.max())}')
    print('\nNapari 操作：')
    print('- 绿色 add_missing_nuclei_centers：点击漏检细胞中心')
    print('- 红色 remove_bad_labels_centers：点击要删除的错误 label')
    print('- nuclei_mask_editable：也可以直接用 Napari labels 工具手动刷改')
    try:
        import napari
    except ImportError as exc:
        raise ImportError('找不到 napari。请先运行: pip install napari[all]') from exc
    viewer = napari.Viewer(title='ARC nuclei mask manual curation')
    viewer.add_image(dapi_norm, name='1R_DAPI', colormap='gray', contrast_limits=(0, 1))
    labels_layer = viewer.add_labels(mask, name='nuclei_mask_editable', opacity=0.35)
    add_layer = viewer.add_points(np.empty((0, 2)), name='add_missing_nuclei_centers', size=12, face_color='lime', edge_color='black', ndim=2)
    remove_layer = viewer.add_points(np.empty((0, 2)), name='remove_bad_labels_centers', size=12, face_color='red', edge_color='black', ndim=2)
    napari.run()
    curated = np.asarray(labels_layer.data, dtype=np.uint32)
    add_points = np.asarray(add_layer.data, dtype=float)
    remove_points = np.asarray(remove_layer.data, dtype=float)
    pd.DataFrame(add_points, columns=['y', 'x']).to_csv(out_dir / 'ARC_manual_add_missing_nuclei_points.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(remove_points, columns=['y', 'x']).to_csv(out_dir / 'ARC_manual_remove_bad_label_points.csv', index=False, encoding='utf-8-sig')
    curated, removed_labels = remove_labels_by_points(curated, remove_points)
    curated, added_labels = add_labels_by_points(curated, add_points, radius=ADD_NUCLEUS_RADIUS_PX, overwrite_existing=ADD_OVERWRITES_EXISTING_LABELS)
    out_mask = out_dir / 'ARC_1R_nuclei_masks_manual_curated.tif'
    tiff.imwrite(str(out_mask), curated.astype(np.uint32))
    pd.DataFrame(added_labels).to_csv(out_dir / 'ARC_manual_added_labels.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'removed_label': removed_labels}).to_csv(out_dir / 'ARC_manual_removed_labels.csv', index=False, encoding='utf-8-sig')
    roi_dapi, (y0, y1, x0, x1) = crop_center(dapi_norm, QC_ROI_SIZE)
    roi_mask = curated[y0:y1, x0:x1]
    boundaries = find_boundaries(roi_mask, mode='outer')
    fig, ax = plt.subplots(figsize=(9, 9), dpi=220)
    ax.imshow(roi_dapi, cmap='gray', vmin=0, vmax=0.85)
    ax.imshow(np.ma.masked_where(~boundaries, boundaries), cmap='autumn', alpha=0.9)
    ax.axis('off')
    ax.set_title(f'Manual curated nuclei mask QC\ninitial max label={int(mask.max())}, final max label={int(curated.max())}, added={len(added_labels)}, removed={len(removed_labels)}', fontsize=11)
    qc_path = out_dir / 'ARC_1R_nuclei_masks_manual_curated_qc.png'
    plt.savefig(qc_path, bbox_inches='tight')
    plt.close()
    print('\n完成人工修正。')
    print(f'Added labels: {len(added_labels)}')
    print(f'Removed labels: {len(removed_labels)}')
    print(f'Curated mask: {out_mask}')
    print(f'QC: {qc_path}')
    print('\n下一步：如果这个 mask 看起来合理，可以用它进入 expand_nuclei.py。')
if __name__ == '__main__':
    main()
