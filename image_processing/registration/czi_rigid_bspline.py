from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile as tf
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.feature import canny
from aicspylibczi import CziFile
ROUNDS_TO_PROCESS = _sap_value('ROUNDS_TO_PROCESS')
R1_RAW_CZI_NAME = _sap_value('R1_RAW_CZI_NAME')
PIXEL_SIZE_UM = _sap_value('PIXEL_SIZE_UM')
current_dir = Path(__file__).resolve().parent
project_root = Path(_sap_workspace)
data_raw_dir = project_root / 'data_raw'
landmarks_dir = project_root / 'data_processed' / 'landmarks'
registered_dir = project_root / 'data_processed' / 'registered'
qc_dir = project_root / 'data_processed' / 'qc_visuals'
for d in [registered_dir, qc_dir]:
    os.makedirs(d, exist_ok=True)

def get_stitched_image(czi_obj, channel_idx):
    mosaic_data = czi_obj.read_mosaic(C=channel_idx, scale_factor=1.0)
    cleaned = np.squeeze(mosaic_data)
    while cleaned.ndim > 2:
        cleaned = cleaned[0]
    return cleaned.astype(np.float32)

def get_stitched_sitk(czi_obj, channel_idx):
    img_np = get_stitched_image(czi_obj, channel_idx)
    img_sitk = sitk.GetImageFromArray(img_np)
    img_sitk.SetSpacing((PIXEL_SIZE_UM, PIXEL_SIZE_UM))
    return (img_sitk, img_np)

def run_rigid_alignment(r1_sitk, czi_moving_path, csv_path, out_tif_path):
    print(f'    -> [阶段1] 正在计算刚性变换矩阵...')
    df_r1, df_m = (pd.read_csv(landmarks_dir / 'r1_landmarks.csv'), pd.read_csv(csv_path))
    fixed_pts = (df_r1[['X', 'Y']].values * PIXEL_SIZE_UM).flatten().tolist()
    moving_pts = (df_m[['X', 'Y']].values * PIXEL_SIZE_UM).flatten().tolist()
    landmark_initializer = sitk.LandmarkBasedTransformInitializerFilter()
    landmark_initializer.SetFixedLandmarks(fixed_pts)
    landmark_initializer.SetMovingLandmarks(moving_pts)
    transform = landmark_initializer.Execute(sitk.Euler2DTransform())
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(r1_sitk)
    resampler.SetTransform(transform)
    resampler.SetDefaultPixelValue(0)
    czi_m = CziFile(czi_moving_path)
    aligned_channels = []
    for ch in range(4):
        img_sitk, _ = get_stitched_sitk(czi_m, ch)
        resampler.SetInterpolator(sitk.sitkLinear if ch == 3 else sitk.sitkNearestNeighbor)
        aligned_channels.append(np.squeeze(sitk.GetArrayFromImage(resampler.Execute(img_sitk))).astype(np.uint16))
    tf.imwrite(str(out_tif_path), np.stack(aligned_channels, axis=0), imagej=True, metadata={'axes': 'CYX'})
    return transform

def run_elastic_alignment(r1_sitk, coarse_tif_path, out_tif_path):
    print(f'    -> [阶段2] 正在启动弹性网格微调 (约耗时 1-2 分钟)...')
    coarse_full = tf.imread(str(coarse_tif_path))
    sitk_moving = sitk.GetImageFromArray(np.squeeze(coarse_full[3, ...]).astype(np.float32))
    sitk_moving.SetSpacing((PIXEL_SIZE_UM, PIXEL_SIZE_UM))
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.1)
    reg.SetInterpolator(sitk.sitkLinear)
    initial_transform = sitk.BSplineTransformInitializer(r1_sitk, [15, 15])
    reg.SetInitialTransform(initial_transform, inPlace=True)
    reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-05, numberOfIterations=100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.Execute(r1_sitk, sitk_moving)
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(r1_sitk)
    resampler.SetTransform(initial_transform)
    resampler.SetDefaultPixelValue(0)
    aligned_channels = []
    for ch in range(4):
        ch_sitk = sitk.GetImageFromArray(np.squeeze(coarse_full[ch, ...]).astype(np.float32))
        ch_sitk.SetSpacing((PIXEL_SIZE_UM, PIXEL_SIZE_UM))
        resampler.SetInterpolator(sitk.sitkLinear if ch == 3 else sitk.sitkNearestNeighbor)
        aligned_channels.append(np.squeeze(sitk.GetArrayFromImage(resampler.Execute(ch_sitk))).astype(np.uint16))
    tf.imwrite(str(out_tif_path), np.stack(aligned_channels, axis=0), imagej=True, metadata={'axes': 'CYX'})

def create_qc_reports(r1_np, czi_raw_path, elastic_tif_path, round_id):
    print(f'    -> [阶段3] 正在生成 {round_id} 全维度视觉质控报告...')
    m_raw = get_stitched_image(CziFile(czi_raw_path), 3)
    m_elastic = np.squeeze(tf.imread(str(elastic_tif_path))[3, ...]).astype(np.float32)

    def align_shape(img, ref_shape):
        if img.shape == ref_shape:
            return img
        tmp = np.zeros(ref_shape, dtype=img.dtype)
        h, w = (min(ref_shape[0], img.shape[0]), min(ref_shape[1], img.shape[1]))
        tmp[:h, :w] = img[:h, :w]
        return tmp

    def norm(img):
        v1, v99 = np.percentile(img, (1, 99.5))
        return np.clip((img - v1) / (v99 - v1 + 1e-08), 0, 1)
    m_raw = norm(align_shape(m_raw, r1_np.shape))
    m_elastic = norm(align_shape(m_elastic, r1_np.shape))
    r1_norm = norm(r1_np)
    plt.rcParams['figure.dpi'] = 150
    figsize = (16, 6)
    fig, ax = plt.subplots(figsize=figsize)
    rgb = np.zeros((r1_np.shape[0], r1_np.shape[1], 3), dtype=np.float32)
    rgb[..., 0], rgb[..., 1] = (m_elastic, r1_norm)
    ax.imshow(rgb)
    ax.axis('off')
    ssim_val = ssim(r1_norm, m_elastic, data_range=1.0, win_size=11)
    f_std, m_std = (r1_norm - np.mean(r1_norm), m_elastic - np.mean(m_elastic))
    ncc_val = np.sum(f_std * m_std) / (np.sqrt(np.sum(f_std ** 2)) * np.sqrt(np.sum(m_std ** 2)) + 1e-10)
    ax.set_title(f'{round_id} AFTER Full Pipeline (Green=1R, Red={round_id} Aligned)\nGlobal: SSIM={ssim_val:.3f}, NCC={ncc_val:.3f}', fontsize=14)
    plt.savefig(qc_dir / f'{round_id}_01_overlay_after.png', bbox_inches='tight')
    plt.close()
    diff = np.abs(r1_norm - m_elastic)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(diff, cmap='hot', vmin=0, vmax=0.5)
    ax.axis('off')
    ax.set_title(f'{round_id} Absolute Intensity Difference (Mean: {np.mean(diff):.4f})', fontsize=14)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label('Deviation', rotation=270, labelpad=15)
    plt.savefig(qc_dir / f'{round_id}_02_absolute_difference.png', bbox_inches='tight')
    plt.close()

def main():
    print('\n' + '=' * 70)
    print(' 🚀 空间多组学全自动多轮配准与质控流水线 (Batch Pipeline) ')
    print('=' * 70)
    if not ROUNDS_TO_PROCESS:
        print('[!] 待处理队列为空。请在脚本顶部 ROUNDS_TO_PROCESS 列表中配置轮次信息。')
        return
    r1_path = data_raw_dir / R1_RAW_CZI_NAME
    if not r1_path.exists():
        print(f'[❌] 严重错误：找不到 1R 基准文件: {r1_path}')
        return
    print(f'[-] 正在初始化超级基准星型节点 (1R)...')
    r1_sitk, r1_np = get_stitched_sitk(CziFile(r1_path), 3)
    print(f' [✅] 1R 基准加载完毕 (尺寸: {r1_np.shape})，挂载内存以供批量复用。\n')
    for rnd in ROUNDS_TO_PROCESS:
        r_id = rnd['id']
        raw_czi = data_raw_dir / rnd['raw_czi']
        csv_path = landmarks_dir / rnd['csv']
        print('-' * 50)
        print(f' ⚙️  正在全自动处理轮次: {r_id} ')
        print('-' * 50)
        if not raw_czi.exists() or not csv_path.exists():
            print(f' [❌] 找不到 {r_id} 的原始 CZI 或 地标 CSV 文件，跳过此轮！')
            continue
        coarse_out = registered_dir / f"round{r_id.replace('R', '')}_aligned.tif"
        elastic_out = registered_dir / f"round{r_id.replace('R', '')}_elastic_aligned.tif"
        run_rigid_alignment(r1_sitk, raw_czi, csv_path, coarse_out)
        run_elastic_alignment(r1_sitk, coarse_out, elastic_out)
        create_qc_reports(r1_np, raw_czi, elastic_out, r_id)
        print(f' [✅] 轮次 {r_id} 全部流水线作业完成！\n')
    print('=' * 70)
    print(' 🎉 所有队列任务处理完毕！请前往 qc_visuals/ 查看胜利成果。')
    print('=' * 70 + '\n')
if __name__ == '__main__':
    main()
