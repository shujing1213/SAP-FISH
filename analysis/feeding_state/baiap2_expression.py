from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from image_processing._settings import value as _sap_value
SAMPLE_ORDER = _sap_value('SAMPLE_ORDER')
CONDITION_MAP = _sap_value('CONDITION_MAP')
PRIMARY_COUNT = _sap_value('PRIMARY_COUNT')
PRIMARY_DENSITY = _sap_value('PRIMARY_DENSITY')
PRIMARY_LOG_DENSITY = _sap_value('PRIMARY_LOG_DENSITY')
PRIMARY_ENDPOINT = _sap_value('PRIMARY_ENDPOINT')
DENSITY_ENDPOINT = _sap_value('DENSITY_ENDPOINT')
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

def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors='coerce')

def safe_fraction(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return np.nan
    return float(numerator) / float(denominator)

def safe_mean(series: pd.Series) -> float:
    x = num(series).dropna()
    if len(x) == 0:
        return np.nan
    return float(x.mean())

def safe_median(series: pd.Series) -> float:
    x = num(series).dropna()
    if len(x) == 0:
        return np.nan
    return float(x.median())

def quantify_expression(master, labels):
    required = ['sample_id', 'condition', 'sample_cell_id', 'eligible_for_state_analysis',
                PRIMARY_COUNT, PRIMARY_DENSITY, PRIMARY_LOG_DENSITY]
    master = master[required].copy()
    label_cols = ['sample_cell_id', 'primary_candidate', 'primary_reference']
    labels = labels[label_cols].copy()
    if master.sample_cell_id.duplicated().any() or labels.sample_cell_id.duplicated().any():
        raise ValueError('Duplicate sample_cell_id')
    if set(master.sample_cell_id.astype(str)) != set(labels.sample_cell_id.astype(str)):
        raise ValueError('Cell master and target labels have different cell sets')
    if set(master.sample_id.astype(str).str.strip().str.upper()) != set(SAMPLE_ORDER):
        raise ValueError('Expected the six formal animals')
    for sample_id in SAMPLE_ORDER:
        observed = set(master.loc[master.sample_id.astype(str).str.strip().str.upper().eq(sample_id), 'condition'])
        if observed != {CONDITION_MAP[sample_id]}:
            raise ValueError(f'{sample_id}: condition mismatch')
    for column in label_cols[1:]:
        labels[column] = parse_bool(labels[column])
    master = master.merge(labels, on='sample_cell_id', how='left', validate='one_to_one')
    master['state_eligible'] = parse_bool(master['eligible_for_state_analysis'])
    for column in [PRIMARY_COUNT, PRIMARY_DENSITY, PRIMARY_LOG_DENSITY]:
        master[column] = num(master[column])
    if any(master[column].dropna().lt(0).any() for column in [PRIMARY_COUNT, PRIMARY_DENSITY]):
        raise ValueError('Negative count or density')
    fatal = []
    METHODS = {'primary': {'candidate': 'primary_candidate', 'reference': 'primary_reference', 'count': PRIMARY_COUNT, 'density': PRIMARY_DENSITY, 'log_density': PRIMARY_LOG_DENSITY}}
    population_rows = []
    effect_rows = []
    for sample_id in SAMPLE_ORDER:
        sample = master[master['sample_id'].astype(str).str.strip().str.upper() == sample_id].copy()
        for (method, cfg) in METHODS.items():
            pops = {}
            for (population, label_col) in [('candidate', cfg['candidate']), ('other_Slc17a6_pos', cfg['reference'])]:
                d = sample[sample['state_eligible'] & sample[label_col]].copy()
                count = d[cfg['count']]
                density = d[cfg['density']]
                log_density = d[cfg['log_density']]
                if count.isna().any():
                    fatal.append(f'{sample_id}/{method}/{population}: state-eligible Baiap2 count contains NA.')
                if log_density.isna().any():
                    fatal.append(f'{sample_id}/{method}/{population}: state-eligible Baiap2 log-density contains NA.')
                positive_n = int((count > 0).sum())
                metrics = {'n_cells': int(len(d)), 'positive_n': positive_n, 'positive_fraction': safe_fraction(positive_n, len(d)), 'mean_count': safe_mean(count), 'median_count': safe_median(count), 'mean_density_per_1000px': safe_mean(density), 'median_density_per_1000px': safe_median(density), 'mean_log1p_density': safe_mean(log_density), 'median_log1p_density': safe_median(log_density)}
                pops[population] = metrics
                population_rows.append({'sample_id': sample_id, 'condition': CONDITION_MAP[sample_id], 'method': method, 'population': population, **metrics})
            candidate = pops['candidate']
            reference = pops['other_Slc17a6_pos']
            effect_rows.append({'sample_id': sample_id, 'condition': CONDITION_MAP[sample_id], 'method': method, 'candidate_n': candidate['n_cells'], 'reference_n': reference['n_cells'], 'candidate_positive_fraction': candidate['positive_fraction'], 'reference_positive_fraction': reference['positive_fraction'], PRIMARY_ENDPOINT: candidate['positive_fraction'] - reference['positive_fraction'], 'candidate_mean_log1p_density': candidate['mean_log1p_density'], 'reference_mean_log1p_density': reference['mean_log1p_density'], DENSITY_ENDPOINT: candidate['mean_log1p_density'] - reference['mean_log1p_density'], 'candidate_mean_density_per_1000px': candidate['mean_density_per_1000px'], 'reference_mean_density_per_1000px': reference['mean_density_per_1000px'], 'delta_mean_density_candidate_minus_reference': candidate['mean_density_per_1000px'] - reference['mean_density_per_1000px']})
    if fatal:
        for item in fatal:
            print('[FATAL]', item)
        raise ValueError('; '.join(fatal))
    population_summary = pd.DataFrame(population_rows)
    animal_effects = pd.DataFrame(effect_rows)
    return population_summary, animal_effects

def main():
    parser = argparse.ArgumentParser(description='Formal exact-count expression quantification; animal Welch/Holm testing is in feeding_statistics.')
    parser.add_argument('--master-csv', type=Path, required=True)
    parser.add_argument('--labels-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    population, animals = quantify_expression(pd.read_csv(args.master_csv, low_memory=False),
                                              pd.read_csv(args.labels_csv, low_memory=False))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    population.to_csv(args.output_dir / 'Baiap2_population_summary.csv', index=False, encoding='utf-8-sig')
    animals.to_csv(args.output_dir / 'Baiap2_animal_effects.csv', index=False, encoding='utf-8-sig')

if __name__ == '__main__':
    main()
