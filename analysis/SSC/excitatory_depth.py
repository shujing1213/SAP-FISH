import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from image_processing._settings import value as _sap_value
TARGET_MARKERS = _sap_value('TARGET_MARKERS')

def calculate_excitatory_depth(df_fish):
    df_fish_valid = df_fish.dropna(subset=['Assigned_Cell_Type']).copy()
    possible_x_cols = ['Centroid_X', 'center_x', 'x', 'X', 'X_coordinate', 'x_coord']
    x_col = None
    for col in possible_x_cols:
        if col in df_fish_valid.columns:
            x_col = col
            break
    if x_col is None:
        raise ValueError('No valid X-coordinate column was found.')
    x_max = df_fish_valid[x_col].max()
    x_min = df_fish_valid[x_col].min()
    if x_max == x_min:
        raise ValueError('All X coordinates are identical; normalized depth cannot be calculated.')
    df_fish_valid['Normalized_Depth'] = (x_max - df_fish_valid[x_col]) / (x_max - x_min)
    df_plot = df_fish_valid[df_fish_valid['Assigned_Cell_Type'].isin(TARGET_MARKERS)].copy()
    df_plot['Assigned_Cell_Type'] = pd.Categorical(df_plot['Assigned_Cell_Type'], categories=TARGET_MARKERS, ordered=True)
    return df_plot[[x_col, 'Normalized_Depth', 'Assigned_Cell_Type']].copy()

def main():
    parser = argparse.ArgumentParser(description='Original normalized cortical-depth calculation; provide the matching prepared typed cell table. No classification is recomputed.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = calculate_excitatory_depth(pd.read_csv(args.input))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output_dir / 'excitatory_depth.csv', index=False, encoding='utf-8-sig')
if __name__ == '__main__':
    main()
