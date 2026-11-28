from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile as tiff

def get_project_root() -> Path:
    return Path(_sap_workspace)

def round_number(folder_name: str) -> int:
    m = re.match('(\\d+)R', folder_name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else 999

def gene_from_filename(file_path: Path) -> str:
    stem = file_path.stem
    if '_' in stem:
        return stem.split('_', 1)[1]
    return stem

def channel_from_filename(file_path: Path) -> str:
    m = re.match('(\\d+)', file_path.stem)
    return m.group(1) if m else 'unknown'

def list_tif_files(folder: Path):
    files = []
    seen = set()
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in ['.tif', '.tiff']:
            key = p.name.lower()
            if key not in seen:
                files.append(p)
                seen.add(key)
    return sorted(files, key=lambda x: x.name.lower())

def read_tiff_first_page(file_path: Path) -> np.ndarray:
    with tiff.TiffFile(str(file_path)) as tif:
        arr = tif.pages[0].asarray()
    return arr

def main():
    project_root = get_project_root()
    data_raw = project_root / 'data_raw'
    data_processed = project_root / 'data_processed'
    manifest_path = data_processed / 'ARC_round_manifest.csv'
    folders_to_make = [data_processed, data_processed / 'registered', data_processed / 'registration_qc', data_processed / 'registration_tables', data_processed / 'quick_overview']
    for folder in folders_to_make:
        folder.mkdir(parents=True, exist_ok=True)
    if not data_raw.exists():
        raise FileNotFoundError(f'找不到 data_raw 文件夹: {data_raw}')
    round_dirs = sorted([p for p in data_raw.iterdir() if p.is_dir() and re.match('\\d+R', p.name, flags=re.IGNORECASE)], key=lambda p: round_number(p.name))
    if len(round_dirs) == 0:
        raise RuntimeError(f'在 {data_raw} 下面没有找到 1R/2R/3R... 这样的轮次文件夹。')
    records = []
    print('\n检查 ARC 原始数据结构')
    print('=' * 80)
    for round_dir in round_dirs:
        tif_files = list_tif_files(round_dir)
        if len(tif_files) == 0:
            print(f'[警告] {round_dir.name} 里面没有找到 TIFF 文件。')
            continue
        print(f'\n{round_dir.name}')
        for tif_file in tif_files:
            arr = read_tiff_first_page(tif_file)
            shape = tuple(arr.shape)
            dtype = str(arr.dtype)
            channel = channel_from_filename(tif_file)
            gene = gene_from_filename(tif_file)
            is_dapi = 'dapi' in tif_file.stem.lower() or channel == '405'
            print(f'  {tif_file.name:24s} shape={shape}, dtype={dtype}')
            if len(shape) != 2:
                print('    [注意] 这个文件不是 2D 图像。如果不是 MIP，请先在 Fiji/EVOS 做 projection。')
            records.append({'round': round_number(round_dir.name), 'round_folder': round_dir.name, 'channel': channel, 'gene': 'DAPI' if is_dapi else gene, 'is_dapi': is_dapi, 'file_name': tif_file.name, 'file_path': str(tif_file), 'shape': str(shape), 'dtype': dtype})
    manifest = pd.DataFrame(records)
    manifest.to_csv(manifest_path, index=False, encoding='utf-8-sig')
    print('\n' + '=' * 80)
    print(f'完成。manifest 已保存到:\n{manifest_path}')
    print('下一步：运行 tiff_landmarks.py 选择配准标记点。')
if __name__ == '__main__':
    main()
