import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from image_processing._settings import value as _sap_value
SUBTYPE_ORDER = _sap_value('SUBTYPE_ORDER')
DISPLAY_GROUP = _sap_value('DISPLAY_GROUP')

def calculate_inhibitory_depth(df):
    df_valid = df.dropna(subset=['Assigned_Cell_Type']).copy()
    possible_x_cols = ['Centroid_X', 'center_x', 'x', 'X', 'X_coordinate', 'x_coord']
    x_col = None
    for col in possible_x_cols:
        if col in df_valid.columns:
            x_col = col
            break
    if x_col is None:
        raise ValueError('No valid X-coordinate column was found.')
    x_min = df_valid[x_col].min()
    x_max = df_valid[x_col].max()
    if x_max == x_min:
        raise ValueError('All X coordinates are identical; normalized depth cannot be calculated.')
    df_valid['Normalized_Depth'] = (x_max - df_valid[x_col]) / (x_max - x_min)
    df_valid['Display_Subtype'] = df_valid['Assigned_Cell_Type'].astype(str).map(DISPLAY_GROUP)
    df_plot = df_valid.dropna(subset=['Display_Subtype']).copy()
    df_plot['Display_Subtype'] = pd.Categorical(df_plot['Display_Subtype'], categories=SUBTYPE_ORDER, ordered=True)
    summary_rows = []
    for subtype in SUBTYPE_ORDER:
        vals = df_plot.loc[df_plot['Display_Subtype'] == subtype, 'Normalized_Depth'].dropna()
        if len(vals) == 0:
            q1 = median = q3 = np.nan
        else:
            q1 = float(vals.quantile(0.25))
            median = float(vals.quantile(0.5))
            q3 = float(vals.quantile(0.75))
        summary_rows.append({'Subtype': subtype, 'n': int(len(vals)), 'Q1': q1, 'Median': median, 'Q3': q3})
    summary_df = pd.DataFrame(summary_rows)
    return (df_plot[[x_col, 'Normalized_Depth', 'Assigned_Cell_Type', 'Display_Subtype']].copy(), summary_df)

def main():
    parser = argparse.ArgumentParser(description='Original normalized cortical-depth calculation; provide the matching prepared typed cell table. No classification is recomputed.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = calculate_inhibitory_depth(pd.read_csv(args.input))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result[0].to_csv(args.output_dir / 'inhibitory_depth.csv', index=False, encoding='utf-8-sig')
    result[1].to_csv(args.output_dir / 'inhibitory_depth_summary.csv', index=False, encoding='utf-8-sig')
if __name__ == '__main__':
    main()
