from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import re
from typing import Optional
import numpy as np
import pandas as pd
import tifffile as tiff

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

def parse_rounds(text: str, available_rounds):
    text = text.strip().lower()
    if text == '' or text == 'all':
        return [r for r in available_rounds if r != 1]
    nums = []
    for item in re.split('[,，\\\\s]+', text):
        if item:
            nums.append(int(item))
    return nums

def get_dapi_path(manifest: pd.DataFrame, round_id: int) -> Path:
    rows = manifest[(manifest['round'] == round_id) & (manifest['is_dapi'] == True)]
    if rows.empty:
        raise RuntimeError(f'manifest 中找不到 R{round_id} DAPI。')
    return Path(rows.iloc[0]['file_path'])

def pick_one_round(round_id: int, ref_img: np.ndarray, moving_img: np.ndarray, out_csv: Path, fixed_template: Optional[np.ndarray]=None):
    try:
        import napari
    except ImportError as exc:
        raise ImportError('找不到 napari。请先在 VS Code 终端安装：pip install napari[all]') from exc
    h, w = ref_img.shape
    side_by_side = np.concatenate([normalize_for_display(ref_img), normalize_for_display(moving_img)], axis=1)
    print('\n' + '=' * 80)
    print(f'开始点选 R{round_id} landmarks')
    print('左图 = 1R reference DAPI；右图 = moving round DAPI')
    fixed_template_is_provided = fixed_template is not None
    if fixed_template is None:
        print('这是第一轮或没有 fixed 模板：先点左图 fixed_points，再点右图 moving_points。')
    else:
        print('已自动载入第一轮保存的 1R fixed_points。')
        print('通常只需要选中 moving_points，在右图按相同顺序点击对应点。')
        print('即使误改 fixed_points，脚本也会忽略改动，继续使用第一轮的 1R fixed 模板。')
    print('两个图层点数必须一致，顺序必须一致。点完直接关闭 Napari 窗口。')
    print('=' * 80)
    viewer = napari.Viewer(title=f'ARC manual landmarks: R{round_id} to 1R')
    viewer.add_image(side_by_side, name=f'1R left | R{round_id} right', colormap='gray', contrast_limits=(0, 1))
    fixed_layer = viewer.add_points(name='fixed_points', data=np.empty((0, 2)) if fixed_template is None else fixed_template, size=12, face_color='lime', edge_color='black', ndim=2)
    moving_layer = viewer.add_points(name='moving_points', data=np.empty((0, 2)), size=12, face_color='magenta', edge_color='black', ndim=2)
    napari.run()
    if fixed_template_is_provided:
        fixed = np.asarray(fixed_template, dtype=float)
    else:
        fixed = np.asarray(fixed_layer.data, dtype=float)
    moving = np.asarray(moving_layer.data, dtype=float)
    if fixed.shape[0] != moving.shape[0]:
        raise RuntimeError(f'R{round_id}: fixed 点数={fixed.shape[0]}，moving 点数={moving.shape[0]}，不一致。')
    if fixed.shape[0] < 3:
        raise RuntimeError(f'R{round_id}: 至少需要 3 对点，建议 6-10 对。')
    moving_corrected = moving.copy()
    moving_corrected[:, 1] = moving_corrected[:, 1] - w
    if np.any(fixed[:, 1] > w):
        print('[警告] fixed_points 里似乎有点落在右图，请检查 CSV。')
    if np.any(moving_corrected[:, 1] < 0):
        print('[警告] moving_points 里似乎有点落在左图，请检查 CSV。')
    df = pd.DataFrame({'fixed_y': fixed[:, 0], 'fixed_x': fixed[:, 1], 'moving_y': moving_corrected[:, 0], 'moving_x': moving_corrected[:, 1]})
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'[完成] R{round_id} landmarks 已保存: {out_csv}')
    return fixed

def main():
    project_root = get_project_root()
    data_processed = project_root / 'data_processed'
    manifest_path = data_processed / 'ARC_round_manifest.csv'
    out_dir = data_processed / 'landmarks_manual'
    out_dir.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        raise FileNotFoundError('找不到 ARC_round_manifest.csv。请先运行 tiff_manifest.py。')
    manifest = pd.read_csv(manifest_path)
    available_rounds = sorted(manifest['round'].unique())
    ref_img = read_tiff_2d(get_dapi_path(manifest, 1))
    print('\n可用轮次:', available_rounds)
    text = input('请输入要点选的轮次，例如 2 或 2,3,4 或 all；直接回车=2R到最后一轮: ')
    rounds = parse_rounds(text, available_rounds)
    fixed_template = None
    for round_id in rounds:
        if round_id == 1:
            continue
        moving_img = read_tiff_2d(get_dapi_path(manifest, round_id))
        out_csv = out_dir / f'R{round_id}_manual_landmarks.csv'
        fixed_points_this_round = pick_one_round(round_id, ref_img, moving_img, out_csv, fixed_template=fixed_template)
        if fixed_template is None:
            fixed_template = fixed_points_this_round
    print('\n全部点选完成。下一步运行: tiff_similarity.py')
if __name__ == '__main__':
    main()
