from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import sys
from pathlib import Path
import os
import numpy as np
import SimpleITK as sitk
import tifffile as tf
from aicspylibczi import CziFile
current_dir = Path(__file__).resolve().parent
project_root = Path(_sap_workspace)
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

def get_stitched_image(czi_obj, channel_idx):
    mosaic_data = czi_obj.read_mosaic(C=channel_idx, scale_factor=1.0)
    cleaned = np.squeeze(mosaic_data)
    while cleaned.ndim > 2:
        cleaned = cleaned[0]
    return cleaned.astype(np.float32)

def command_iteration(method):
    if method.GetOptimizerIteration() % 5 == 0:
        print(f'  |-> 弹性迭代步数 {method.GetOptimizerIteration():3}: 互信息度量 = {method.GetMetricValue():.5f}')

def main():
    print('\n' + '=' * 65)
    print(' 🌊 空间多组学 - B-Spline 弹性非刚性配准引擎 ')
    print('=' * 65)
    data_raw_dir = project_root / 'data_raw'
    data_processed_dir = project_root / 'data_processed'
    registered_dir = data_processed_dir / 'registered'
    r1_path = data_raw_dir / '1R-19 20 9.czi'
    r2_coarse_path = registered_dir / 'round2_aligned.tif'
    if not r1_path.exists() or not r2_coarse_path.exists():
        print(f'[❌] 错误：缺少输入文件！')
        return
    pixel_size_um = 0.2071606
    print('[-] 正在载入 1R DAPI 作为绝对空间锚点...')
    czi1 = CziFile(r1_path)
    sitk_fixed = sitk.GetImageFromArray(get_stitched_image(czi1, 3))
    sitk_fixed.SetSpacing((pixel_size_um, pixel_size_um))
    print('[-] 正在载入 2R DAPI (粗配准版) 作为弹性变形起点...')
    r2_coarse_full = tf.imread(str(r2_coarse_path))
    sitk_moving = sitk.GetImageFromArray(np.squeeze(r2_coarse_full[3, ...]).astype(np.float32))
    sitk_moving.SetSpacing((pixel_size_um, pixel_size_um))
    print('\n[🔥] 引擎点火：开启 B-Spline 橡皮泥式网格优化...')
    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.1)
    registration_method.SetInterpolator(sitk.sitkLinear)
    transformDomainMeshSize = [15, 15]
    initial_transform = sitk.BSplineTransformInitializer(sitk_fixed, transformDomainMeshSize)
    registration_method.SetInitialTransform(initial_transform, inPlace=True)
    registration_method.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-05, numberOfIterations=100, maximumNumberOfCorrections=5, maximumNumberOfFunctionEvaluations=1000, costFunctionConvergenceFactor=10000000.0)
    registration_method.SetOptimizerScalesFromPhysicalShift()
    registration_method.AddCommand(sitk.sitkIterationEvent, lambda: command_iteration(registration_method))
    print('[-] 正在像揉面团一样微调全图每个角落... (此过程由于涉及弹性网格计算，可能需要 1-3 分钟，请耐心等待)')
    registration_method.Execute(sitk_fixed, sitk_moving)
    print(f'\n[✅] 弹性优化完成！停止原因: {registration_method.GetOptimizerStopConditionDescription()}')
    print('\n[🔥] 正在将局部弹性变形网格无缝应用到所有 4 个通道...')
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(sitk_fixed)
    resampler.SetTransform(initial_transform)
    resampler.SetDefaultPixelValue(0)
    aligned_channels = []
    for ch in range(4):
        print(f'  |-> 正在重采样弹性变形通道: {ch} ...')
        ch_sitk = sitk.GetImageFromArray(np.squeeze(r2_coarse_full[ch, ...]).astype(np.float32))
        ch_sitk.SetSpacing((pixel_size_um, pixel_size_um))
        if ch == 3:
            resampler.SetInterpolator(sitk.sitkLinear)
        else:
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        fine_aligned_np = sitk.GetArrayFromImage(resampler.Execute(ch_sitk)).astype(np.uint16)
        aligned_channels.append(np.squeeze(fine_aligned_np))
    r2_elastic_aligned_matrix = np.stack(aligned_channels, axis=0)
    save_path = registered_dir / 'round2_elastic_aligned.tif'
    print(f'\n[-] 正在向磁盘写入终极弹性形变矫正矩阵...')
    tf.imwrite(str(save_path), r2_elastic_aligned_matrix, imagej=True, metadata={'axes': 'CYX'})
    print('=' * 65)
    print(f'[🏆] 登峰造极！组织形变已被彻底修正，终极大图已输出至：\n -> {save_path}')
    print('=' * 65 + '\n')
if __name__ == '__main__':
    main()
