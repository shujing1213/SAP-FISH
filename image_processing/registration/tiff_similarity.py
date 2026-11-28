from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
from skimage.transform import estimate_transform, warp
TRANSFORM_TYPE = _sap_value('TRANSFORM_TYPE')

def get_project_root() -> Path:
    return Path(_sap_workspace)

def read_tiff_2d(file_path: Path) -> np.ndarray:
    with tiff.TiffFile(str(file_path)) as tif:
        arr = tif.pages[0].asarray()
    if arr.ndim != 2:
        raise RuntimeError(f'读取到的第 1 页不是 2D 图像: {file_path}, shape={arr.shape}')
    return arr

def save_like_input(path: Path, arr: np.ndarray, reference_dtype: np.dtype):
    if np.issubdtype(reference_dtype, np.integer):
        info = np.iinfo(reference_dtype)
        arr = np.clip(arr, info.min, info.max).astype(reference_dtype)
    else:
        arr = arr.astype(reference_dtype)
    tiff.imwrite(str(path), arr)

def get_reference_shape(manifest: pd.DataFrame):
    ref_row = manifest[(manifest['round'] == 1) & (manifest['is_dapi'] == True)].iloc[0]
    ref_img = read_tiff_2d(Path(ref_row['file_path']))
    return ref_img.shape

def estimate_manual_transform(landmark_csv: Path):
    df = pd.read_csv(landmark_csv)
    required = ['fixed_y', 'fixed_x', 'moving_y', 'moving_x']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f'{landmark_csv} 缺少列: {missing}')
    if len(df) < 3:
        raise RuntimeError(f'{landmark_csv} 至少需要 3 对点。')
    fixed_xy = df[['fixed_x', 'fixed_y']].to_numpy(dtype=float)
    moving_xy = df[['moving_x', 'moving_y']].to_numpy(dtype=float)
    tform = estimate_transform(TRANSFORM_TYPE, src=moving_xy, dst=fixed_xy)
    pred = tform(moving_xy)
    residual = np.sqrt(np.sum((pred - fixed_xy) ** 2, axis=1))
    return (tform, residual)

def apply_transform_to_image(img: np.ndarray, tform, output_shape):
    aligned = warp(img, inverse_map=tform.inverse, output_shape=output_shape, order=1, mode='constant', cval=0, preserve_range=True)
    return aligned

def main():
    project_root = get_project_root()
    data_processed = project_root / 'data_processed'
    manifest_path = data_processed / 'ARC_round_manifest.csv'
    landmark_dir = data_processed / 'landmarks_manual'
    registered_dir = data_processed / 'registered'
    table_dir = data_processed / 'registration_tables'
    if not manifest_path.exists():
        raise FileNotFoundError('找不到 ARC_round_manifest.csv。请先运行 tiff_manifest.py。')
    if not landmark_dir.exists():
        raise FileNotFoundError('找不到 landmarks_manual 文件夹。请先运行 tiff_landmarks.py。')
    registered_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    ref_shape = get_reference_shape(manifest)
    transform_records = []
    print('\n开始应用手动 landmark similarity 配准')
    print('=' * 80)
    for round_id in sorted(manifest['round'].unique()):
        round_df = manifest[manifest['round'] == round_id].copy()
        round_folder = str(round_df.iloc[0]['round_folder'])
        out_round_dir = registered_dir / round_folder
        out_round_dir.mkdir(parents=True, exist_ok=True)
        if round_id == 1:
            print(f'{round_folder:24s} reference round，直接复制为 aligned')
            for _, row in round_df.iterrows():
                in_path = Path(row['file_path'])
                img = read_tiff_2d(in_path)
                out_path = out_round_dir / f'{in_path.stem}_aligned.TIF'
                save_like_input(out_path, img, img.dtype)
            transform_records.append({'round': round_id, 'round_folder': round_folder, 'transform_type': 'identity', 'n_landmarks': 0, 'mean_residual_px': 0, 'max_residual_px': 0, 'matrix': ''})
            continue
        landmark_csv = landmark_dir / f'R{round_id}_manual_landmarks.csv'
        if not landmark_csv.exists():
            print(f'[跳过] {round_folder} 找不到 landmark CSV: {landmark_csv}')
            continue
        tform, residual = estimate_manual_transform(landmark_csv)
        print(f'{round_folder:24s} n={len(residual):2d}, mean residual={np.mean(residual):.2f}px, max={np.max(residual):.2f}px')
        for _, row in round_df.iterrows():
            in_path = Path(row['file_path'])
            img = read_tiff_2d(in_path)
            aligned = apply_transform_to_image(img, tform, ref_shape)
            out_path = out_round_dir / f'{in_path.stem}_aligned.TIF'
            save_like_input(out_path, aligned, img.dtype)
        transform_records.append({'round': round_id, 'round_folder': round_folder, 'transform_type': TRANSFORM_TYPE, 'n_landmarks': len(residual), 'mean_residual_px': float(np.mean(residual)), 'max_residual_px': float(np.max(residual)), 'matrix': np.array2string(tform.params, precision=6, separator=',')})
    out_csv = table_dir / 'ARC_manual_similarity_transforms.csv'
    pd.DataFrame(transform_records).to_csv(out_csv, index=False, encoding='utf-8-sig')
    print('\n' + '=' * 80)
    print(f'手动配准完成。transform 表保存到:\n{out_csv}')
    print('配准完成。请检查配准后的TIFF图像和变换记录。')
if __name__ == '__main__':
    main()
