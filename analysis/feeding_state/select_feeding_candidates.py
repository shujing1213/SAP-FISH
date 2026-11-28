from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from image_processing._settings import value as _sap_value
SAMPLE_ORDER = _sap_value('SAMPLE_ORDER')
CONDITION_MAP = _sap_value('CONDITION_MAP')
HIGHCONF_PERCENTILE = _sap_value('HIGHCONF_PERCENTILE')
PPP_PRIMARY_COUNT = _sap_value('PPP_PRIMARY_COUNT')
SLC_PRIMARY_COUNT = _sap_value('SLC_PRIMARY_COUNT')
PPP_PRIMARY_DENSITY = _sap_value('PPP_PRIMARY_DENSITY')
TRUE_VALUES = _sap_value('TRUE_VALUES')
FALSE_VALUES = _sap_value('FALSE_VALUES')

def parse_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    text = series.astype('string').str.strip().str.lower()
    observed = set(text.dropna().unique())
    unknown = observed - TRUE_VALUES - FALSE_VALUES
    if unknown:
        raise ValueError('Unrecognized boolean values: ' + ', '.join(sorted(map(str, unknown))))
    return text.isin(TRUE_VALUES)

def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors='coerce')

def select_candidates(master):
    required = ['sample_id', 'condition', 'sample_cell_id', 'cell_label',
                'eligible_for_candidate_scoring', PPP_PRIMARY_COUNT,
                SLC_PRIMARY_COUNT, PPP_PRIMARY_DENSITY]
    optional = ['animal_id', 'nucleus_centroid_distance_to_v3_px',
                'nucleus_centroid_x', 'nucleus_centroid_y', 'cell_centroid_x', 'cell_centroid_y']
    master = master[required + [c for c in optional if c in master.columns]].copy()
    fatal = []
    observed_samples = set(master['sample_id'].astype(str).str.strip().str.upper())
    if observed_samples != set(SAMPLE_ORDER):
        fatal.append(f'Sample set mismatch: {sorted(observed_samples)}')
    if len(master) != 10500:
        fatal.append(f'Step01 master has {len(master)} rows; expected 10500.')
    if master['sample_cell_id'].duplicated().any():
        fatal.append('sample_cell_id is not unique.')
    for sample_id in SAMPLE_ORDER:
        expected_condition = CONDITION_MAP[sample_id]
        values = master.loc[master['sample_id'].astype(str).str.strip().str.upper() == sample_id, 'condition'].dropna().astype(str).str.strip().unique().tolist()
        if values != [expected_condition]:
            fatal.append(f'{sample_id}: condition mismatch; observed={values}')
    if fatal:
        for item in fatal:
            print('[FATAL]', item)
        raise ValueError('; '.join(fatal))
    eligible = parse_bool(master['eligible_for_candidate_scoring'])
    master['candidate_eligible'] = eligible
    for (new_col, source_col) in [('Ppp1r17_primary_count', PPP_PRIMARY_COUNT), ('Slc17a6_primary_count', SLC_PRIMARY_COUNT), ('Ppp1r17_primary_density', PPP_PRIMARY_DENSITY)]:
        master[new_col] = safe_numeric(master[source_col])
    for column in ['Ppp1r17_primary_count', 'Slc17a6_primary_count', 'Ppp1r17_primary_density']:
        bad = eligible & master[column].isna()
        if bad.any():
            fatal.append(f'{column}: {int(bad.sum())} candidate-eligible cells have NA.')
    if fatal:
        for item in fatal:
            print('[FATAL]', item)
        raise ValueError('; '.join(fatal))
    master['broad_primary_candidate'] = eligible & (master['Ppp1r17_primary_count'] > 0) & (master['Slc17a6_primary_count'] > 0)
    master['primary_Slc17a6_positive'] = eligible & (master['Slc17a6_primary_count'] > 0)
    master['Ppp1r17_primary_percentile_within_Slc17a6'] = np.nan
    for sample_id in SAMPLE_ORDER:
        sample_mask = master['sample_id'].astype(str).str.strip().str.upper() == sample_id
        idx_primary = sample_mask & master['primary_Slc17a6_positive']
        master.loc[idx_primary, 'Ppp1r17_primary_percentile_within_Slc17a6'] = master.loc[idx_primary, 'Ppp1r17_primary_density'].rank(method='average', pct=True)
    master['primary_candidate'] = master['primary_Slc17a6_positive'] & (master['Ppp1r17_primary_count'] > 0) & (master['Ppp1r17_primary_percentile_within_Slc17a6'] >= HIGHCONF_PERCENTILE)
    master['primary_reference'] = master['primary_Slc17a6_positive'] & ~master['primary_candidate']
    if (master['primary_candidate'] & ~master['broad_primary_candidate']).any():
        fatal.append('Primary high-confidence candidate is not a subset of broad co-detected pool.')
    if fatal:
        for item in fatal:
            print('[FATAL]', item)
        raise ValueError('; '.join(fatal))
    columns = ['sample_id', 'condition', 'sample_cell_id', 'cell_label']
    columns += [c for c in ['animal_id'] if c in master.columns]
    columns += ['candidate_eligible', 'Ppp1r17_primary_count', 'Slc17a6_primary_count',
                'Ppp1r17_primary_density', 'Ppp1r17_primary_percentile_within_Slc17a6',
                'broad_primary_candidate', 'primary_candidate', 'primary_reference']
    columns += [c for c in optional if c != 'animal_id' and c in master.columns]
    return master[columns].copy()

def main():
    parser = argparse.ArgumentParser(description='Formal Ppp1r17/Slc17a6 target-cell selection from a prepared six-animal cell master.')
    parser.add_argument('--master-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    labels = select_candidates(pd.read_csv(args.master_csv, low_memory=False))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    labels.to_csv(args.output_dir / 'candidate_cell_labels.csv', index=False, encoding='utf-8-sig')

if __name__ == '__main__':
    main()
