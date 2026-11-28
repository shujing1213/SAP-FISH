from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import sys
from pathlib import Path
import os
import numpy as np
import SimpleITK as sitk
import tifffile as tf
import pandas as pd
from aicspylibczi import CziFile
current_dir = Path(__file__).resolve().parent
project_root = Path(_sap_workspace)
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

def get_stitched_sitk_image(czi_obj, channel_idx, pixel_size_um):
    mosaic_data = czi_obj.read_mosaic(C=channel_idx, scale_factor=1.0)
    cleaned = np.squeeze(mosaic_data)
    while cleaned.ndim > 2:
        cleaned = cleaned[0]
    cleaned = cleaned.astype(np.float32)
    sitk_img = sitk.GetImageFromArray(cleaned)
    sitk_img.SetSpacing((pixel_size_um, pixel_size_um))
    return (sitk_img, cleaned.shape)

def main():
    print('\n' + '=' * 50)
    print(' 🛠️  手动配准空间应用器 - 官方全图缝合修正版 ')
    print('=' * 50)
    data_raw_dir = project_root / 'data_raw'
    data_processed_dir = project_root / 'data_processed'
    landmarks_dir = data_processed_dir / 'landmarks'
    r1_csv = landmarks_dir / 'r1_landmarks.csv'
    r2_csv = landmarks_dir / 'r2_landmarks.csv'
    if not r1_csv.exists() or not r2_csv.exists():
        print(f'[❌] 错误：在 {landmarks_dir} 下找不到 CSV 文件！')
        return
    df_r1 = pd.read_csv(r1_csv)
    df_r2 = pd.read_csv(r2_csv)
    print(f'[-] 成功载入坐标对，共检测到 {len(df_r1)} 个有效标记。')
    pixel_size_um = 0.2071606
    fixed_landmarks_list = (df_r1[['X', 'Y']].values * pixel_size_um).flatten().tolist()
    moving_landmarks_list = (df_r2[['X', 'Y']].values * pixel_size_um).flatten().tolist()
    r1_path = data_raw_dir / '1R-19 20 9.czi'
    r2_path = data_raw_dir / '2R-13 14 15.czi'
    print('[-] 正在通过显微镜坐标引擎缝合 1R DAPI 超大图...')
    czi1 = CziFile(r1_path)
    r1_dapi_sitk, actual_shape = get_stitched_sitk_image(czi1, channel_idx=3, pixel_size_um=pixel_size_um)
    print(f' |-> 1R 全图缝合成功！真实完整尺寸: {actual_shape[1]} x {actual_shape[0]} 像素')
    print('[🔥] 正在计算 2D 几何平移与旋转矩阵...')
    initial_transform = sitk.Euler2DTransform()
    landmark_initializer = sitk.LandmarkBasedTransformInitializerFilter()
    landmark_initializer.SetFixedLandmarks(fixed_landmarks_list)
    landmark_initializer.SetMovingLandmarks(moving_landmarks_list)
    rigid_transform = landmark_initializer.Execute(initial_transform)
    print(f' |-> 旋转角度: {np.degrees(rigid_transform.GetAngle()):.2f} 度')
    print(f' |-> 水平位移 (X): {rigid_transform.GetTranslation()[0]:.2f} μm')
    print('[🔥] 正在全自动缝合并对齐 2R 的所有通道...')
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(r1_dapi_sitk)
    resampler.SetTransform(rigid_transform)
    resampler.SetDefaultPixelValue(0)
    czi2 = CziFile(r2_path)
    aligned_channels = []
    for ch in range(4):
        print(f'  |-> 正在缝合与重采样通道: {ch} ...')
        ch_sitk, _ = get_stitched_sitk_image(czi2, channel_idx=ch, pixel_size_um=pixel_size_um)
        if ch == 3:
            resampler.SetInterpolator(sitk.sitkLinear)
        else:
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        aligned_ch_np = sitk.GetArrayFromImage(resampler.Execute(ch_sitk)).astype(np.uint16)
        aligned_channels.append(np.squeeze(aligned_ch_np))
    r2_aligned_matrix = np.stack(aligned_channels, axis=0)
    registered_dir = data_processed_dir / 'registered'
    os.makedirs(registered_dir, exist_ok=True)
    save_path = registered_dir / 'round2_aligned.tif'
    print('[-] 正在向磁盘写入全尺寸 16-bit OME-TIFF 矩阵...')
    tf.imwrite(str(save_path), r2_aligned_matrix, imagej=True, metadata={'axes': 'CYX'})
    print('=' * 50)
    print(f'[✅] 浴火重生！全尺寸无损配准大图已成功导出：\n -> {save_path}')
    print('=' * 50 + '\n')
if __name__ == '__main__':
    main()
