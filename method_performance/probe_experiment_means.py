from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
REPLICATES = _sap_value('REPLICATES')

def get_probe_number(value):
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    for number in range(1, 9):
        if 'probe' + str(number) in text or text == 'p' + str(number):
            return number
    return None

def get_numeric_values(values):
    series = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    values = series.to_numpy(dtype=float)
    return values[np.isfinite(values)]

def parse_actin(raw):
    records = []
    for row in range(len(raw)):
        probe_number = get_probe_number(raw.iat[row, 1])
        if probe_number is None:
            continue
        for offset in (1, 2, 3):
            data_row = row + offset
            if data_row >= len(raw):
                continue
            sample = raw.iat[data_row, 0]
            sample = '' if pd.isna(sample) else str(sample).strip()
            if sample not in REPLICATES:
                continue
            values = get_numeric_values(raw.iloc[data_row, 1:11].tolist())
            if len(values) == 0:
                continue
            records.append({'target': 'Actin', 'probe': 'P' + str(probe_number), 'replicate': sample, 'n_measurements': int(len(values)), 'mean_spots_per_cell': float(np.mean(values)), 'median_spots_per_cell': float(np.median(values)), 'sd_spots_per_cell': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan})
    return pd.DataFrame(records)

def parse_gapdh(raw):
    records = []
    if raw.shape[1] < 25:
        return pd.DataFrame(records)
    for row in range(len(raw)):
        probe_number = get_probe_number(raw.iat[row, 15])
        if probe_number is None:
            continue
        for offset in (1, 2, 3):
            data_row = row + offset
            if data_row >= len(raw):
                continue
            sample = raw.iat[data_row, 14]
            sample = '' if pd.isna(sample) else str(sample).strip()
            if sample not in REPLICATES:
                continue
            values = get_numeric_values(raw.iloc[data_row, 15:25].tolist())
            if len(values) == 0:
                continue
            records.append({'target': 'Gapdh', 'probe': 'P' + str(probe_number), 'replicate': sample, 'n_measurements': int(len(values)), 'mean_spots_per_cell': float(np.mean(values)), 'median_spots_per_cell': float(np.median(values)), 'sd_spots_per_cell': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan})
    return pd.DataFrame(records)

def parse_s100a6(raw):
    records = []
    if raw.shape[1] < 39:
        return pd.DataFrame(records)
    for row in range(len(raw)):
        probe_number = None
        for col in range(28, 39):
            candidate = get_probe_number(raw.iat[row, col])
            if candidate is not None:
                probe_number = candidate
                break
        if probe_number is None:
            continue
        for offset in (1, 2, 3):
            data_row = row + offset
            if data_row >= len(raw):
                continue
            sample = raw.iat[data_row, 28]
            sample = '' if pd.isna(sample) else str(sample).strip()
            if sample not in REPLICATES:
                continue
            values = get_numeric_values(raw.iloc[data_row, 29:39].tolist())
            if len(values) == 0:
                continue
            records.append({'target': 'S100a6', 'probe': 'P' + str(probe_number), 'replicate': sample, 'n_measurements': int(len(values)), 'mean_spots_per_cell': float(np.mean(values)), 'median_spots_per_cell': float(np.median(values)), 'sd_spots_per_cell': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan})
    return pd.DataFrame(records)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output-dir', required=True, type=Path)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw = pd.read_excel(args.input, sheet_name=0, header=None)
    for name, func in [('Actin', parse_actin), ('Gapdh', parse_gapdh), ('S100a6', parse_s100a6)]:
        d = func(raw)
        if d.empty or d.duplicated(['probe', 'replicate']).any():
            raise ValueError('Empty/duplicate experiment table: ' + name)
        expected = {(p, r) for p in ['P' + str(i) for i in range(1, 9)] for r in REPLICATES}
        if set(zip(d.probe, d.replicate)) != expected:
            raise ValueError('Missing probe/replicate combination: ' + name)
        if not d.n_measurements.eq(10).all():
            warnings.warn(name + ': not all experiments contain 10 measurements; no imputation performed')
        d.to_csv(args.output_dir / (name + '_replicates.csv'), index=False, encoding='utf-8-sig')
if __name__ == '__main__':
    main()
