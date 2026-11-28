from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from image_processing._settings import value as _sap_value
CENTROID_Y_COLUMN = _sap_value('CENTROID_Y_COLUMN')
CENTROID_X_COLUMN = _sap_value('CENTROID_X_COLUMN')

def calculate_centroid_distance(binary_mask: np.ndarray, centroid_y: np.ndarray, centroid_x: np.ndarray) -> np.ndarray:
    distance_map = ndimage.distance_transform_edt(~binary_mask)
    yy = np.rint(centroid_y).astype(int).clip(0, binary_mask.shape[0] - 1)
    xx = np.rint(centroid_x).astype(int).clip(0, binary_mask.shape[1] - 1)
    return distance_map[yy, xx]

def main():
    parser = argparse.ArgumentParser(description='Nucleus-centroid Euclidean distance to an explicitly supplied pure 3V lumen mask, in pixels.')
    parser.add_argument('--lumen-mask', type=Path, required=True)
    parser.add_argument('--cells-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    import tifffile
    mask = np.squeeze(tifffile.imread(args.lumen_mask))
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError('Expected a nonempty 2D pure lumen mask')
    cells = pd.read_csv(args.cells_csv)
    yy = pd.to_numeric(cells[CENTROID_Y_COLUMN], errors='raise').to_numpy(dtype=float)
    xx = pd.to_numeric(cells[CENTROID_X_COLUMN], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(np.r_[yy, xx]).all():
        raise ValueError('Non-finite centroid coordinates')
    output = cells[[c for c in ['sample_id', 'animal_id', 'cell_uid', 'cell_label', CENTROID_Y_COLUMN, CENTROID_X_COLUMN] if c in cells]].copy()
    output['nucleus_centroid_distance_to_v3_lumen_px'] = calculate_centroid_distance(mask > 0, yy, xx)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output.to_csv(args.output_dir / 'pure_lumen_distance_by_cell.csv', index=False, encoding='utf-8-sig')
if __name__ == '__main__':
    main()
