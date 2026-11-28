from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import sys
from pathlib import Path
import os
import numpy as np
import napari
import pandas as pd
from aicspylibczi import CziFile
current_dir = Path(__file__).resolve().parent
project_root = Path(_sap_workspace)
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
TARGET_ROUNDS = _sap_value('TARGET_ROUNDS')
R1_NAME = _sap_value('R1_NAME')

def get_stitched_image(czi_obj, channel_idx):
    mosaic_data = czi_obj.read_mosaic(C=channel_idx, scale_factor=1.0)
    cleaned = np.squeeze(mosaic_data)
    while cleaned.ndim > 2:
        cleaned = cleaned[0]
    return cleaned.astype(np.uint16)

def main():
    print('\n' + '=' * 60)
    print(' 👁️  空间多组学 - 终极并行多轮选点工作台 ')
    print('=' * 60)
    data_raw_dir = project_root / 'data_raw'
    data_processed_dir = project_root / 'data_processed'
    landmarks_dir = data_processed_dir / 'landmarks'
    os.makedirs(landmarks_dir, exist_ok=True)
    r1_path = data_raw_dir / R1_NAME
    if not r1_path.exists():
        print(f'[❌] 找不到 1R 基准: {r1_path}')
        return
    print('[-] 正在缝合 1R DAPI 绝对基准大图...')
    r1_dapi = get_stitched_image(CziFile(r1_path), 3)
    v1_1, v99_1 = np.percentile(r1_dapi, [1, 99.5])
    print('[🔥] 正在唤醒 Napari 视窗...')
    viewer = napari.Viewer(title='Multi-Round Anchoring Hub')
    viewer.dims.ndisplay = 2
    viewer.add_image(r1_dapi, name='1R_DAPI (绝对基准绿)', blending='additive', colormap='green', contrast_limits=[v1_1, v99_1])
    r1_points_layer = viewer.add_points(name='1R_Points (基准锚点)', size=40, face_color='green', edge_color='white')
    moving_points_layers = {}
    for r_id, file_name in TARGET_ROUNDS.items():
        r_path = data_raw_dir / file_name
        if not r_path.exists():
            print(f' [⚠️] 警告: 找不到 {r_id} 的文件 {file_name}，已跳过。')
            continue
        print(f'[-] 正在缝合 {r_id} DAPI...')
        r_dapi = get_stitched_image(CziFile(r_path), 3)
        v1_r, v99_r = np.percentile(r_dapi, [1, 99.5])
        viewer.add_image(r_dapi, name=f'{r_id}_DAPI (待齐红)', blending='additive', colormap='red', contrast_limits=[v1_r, v99_r], visible=False)
        pt_layer = viewer.add_points(name=f'{r_id}_Points (对应点)', size=40, face_color='red', edge_color='white')
        moving_points_layers[r_id] = pt_layer
    print('\n' + '*' * 50)
    print('💡 并行操作指南：')
    print('1. 先在 [1R_Points] 图层里，在全图的左上、右上、左下、右下、中心点上 5 个基准点。')
    print('2. 在左侧图层面板，打开 [R3_DAPI] 的小眼睛，选中 [R3_Points] 图层。')
    print('3. 【严格按 1R 的打点顺序】，在 R3 里点出对应的 5 个点。')
    print('4. 关闭 R3 的小眼睛，打开 R4，重复操作。')
    print('5. 确保每一轮的点数和顺序完全一致！完成后关闭 Napari 即可自动保存。')
    print('*' * 50 + '\n')
    napari.run()
    print('\n[💾] 正在校验并保存所有轮次的坐标...')
    r1_data = r1_points_layer.data
    if len(r1_data) < 3:
        print('[❌] 1R 基准点少于 3 个，无法计算几何矩阵，保存终止。')
        return
    pd.DataFrame(r1_data, columns=['Y', 'X']).to_csv(landmarks_dir / 'r1_landmarks.csv', index=False)
    success_count = 0
    for r_id, pt_layer in moving_points_layers.items():
        r_data = pt_layer.data
        if len(r_data) != len(r1_data):
            print(f' [❌] {r_id} 保存失败：点数 ({len(r_data)}) 与 1R ({len(r1_data)}) 不一致！')
            continue
        csv_name = f"r{r_id.replace('R', '')}_landmarks.csv"
        pd.DataFrame(r_data, columns=['Y', 'X']).to_csv(landmarks_dir / csv_name, index=False)
        print(f' [✅] {r_id} 坐标已安全落地: {csv_name}')
        success_count += 1
    print(f'\n[🏆] 并行定标完成！共生成 {success_count} 组待配准坐标。')
    print(' -> 现在可以直接去运行 05_batch_pipeline_executor.py 批量挂机处理了！\n')
if __name__ == '__main__':
    main()
