from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from image_processing._settings import value as _sap_value
ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SAMPLES = _sap_value('EXPECTED_SAMPLES')
FROZEN_PROGRAMS = _sap_value('FROZEN_PROGRAMS')
NEURON_IDENTITY_GENES = _sap_value('NEURON_IDENTITY_GENES')
EPS = _sap_value('EPS')

def build_sample_balanced_summary(exact: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for program in FROZEN_PROGRAMS:
        for gene in NEURON_IDENTITY_GENES:
            current = exact.loc[exact['frozen_program_label'].astype(str).eq(program) & exact['gene'].astype(str).eq(gene)].copy()
            current = current.sort_values('sample_id')
            animals = tuple(sorted(current['sample_id'].astype(str).unique()))
            raw = pd.to_numeric(current['mean_count_per_valid_cell'], errors='coerce')
            log1p_mean = pd.to_numeric(current['log1p_mean_count_per_valid_cell'], errors='coerce')
            positive = pd.to_numeric(current['positive_cell_fraction_among_valid'], errors='coerce')
            valid_fraction = pd.to_numeric(current['valid_cell_fraction'], errors='coerce')
            rows.append({'frozen_program_label': program, 'gene': gene, 'n_animals_expected': len(EXPECTED_SAMPLES), 'n_animals_observed': len(animals), 'animals_observed': ','.join(animals), 'sample_balanced_mean_raw_count': float(raw.mean()), 'sample_balanced_median_raw_count': float(raw.median()), 'sample_balanced_mean_log1p_count': float(log1p_mean.mean()), 'sample_balanced_median_log1p_count': float(log1p_mean.median()), 'sample_balanced_mean_positive_fraction': float(positive.mean()), 'sample_balanced_median_positive_fraction': float(positive.median()), 'sample_balanced_mean_valid_fraction': float(valid_fraction.mean()), 'min_valid_fraction_across_animals': float(valid_fraction.min())})
    return pd.DataFrame(rows)

def add_within_gene_zscore(summary: pd.DataFrame) -> pd.DataFrame:
    output = summary.copy()
    output['within_gene_zscore_across_programs'] = np.nan
    for gene in NEURON_IDENTITY_GENES:
        mask = output['gene'].astype(str).eq(gene)
        values = pd.to_numeric(output.loc[mask, 'sample_balanced_mean_log1p_count'], errors='coerce')
        finite = values.notna()
        if int(finite.sum()) < 2:
            continue
        mean = float(values.loc[finite].mean())
        sd = float(values.loc[finite].std(ddof=0))
        if sd <= EPS:
            z = pd.Series(0.0, index=values.index)
        else:
            z = (values - mean) / sd
        output.loc[mask, 'within_gene_zscore_across_programs'] = z.to_numpy()
    return output

def main():
    parser = argparse.ArgumentParser(description='Formal equal-animal-weight marker means, positive fractions and gene-wise z scores from frozen PRIMARY profiles.')
    parser.add_argument('--input', type=Path, default=ROOT / 'data/ARC/frozen/cross_animal_profiles/gene_profiles/ARTICLE_PRIMARY_animal_program_gene_profiles.csv')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    profile = pd.read_csv(args.input)
    exact = profile.loc[profile['assignment'].astype(str).eq('exact')].copy()
    if set(exact.analysis_layer) != {'PRIMARY'} or set(exact.sample_id) != set(EXPECTED_SAMPLES):
        raise ValueError('Expected the frozen PRIMARY profiles from four animals')
    if set(exact.frozen_program_label) != set(FROZEN_PROGRAMS) or set(exact.gene) != set(NEURON_IDENTITY_GENES):
        raise ValueError('Expected five frozen programs and fourteen identity genes')
    if len(exact) != 280 or exact.duplicated(['sample_id', 'frozen_program_label', 'gene']).any():
        raise ValueError('Expected one row per animal/program/gene')
    balanced = add_within_gene_zscore(build_sample_balanced_summary(exact))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        balanced.to_csv(args.output_dir / 'PRIMARY_sample_balanced_marker_profiles.csv', index=False, encoding='utf-8-sig')
    print('PRIMARY: 829 neurons; 4 equally weighted animals; 5 programs; 14 genes;', len(balanced), 'summary rows')
if __name__ == '__main__':
    main()
