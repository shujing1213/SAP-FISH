import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]

def unique(frame, name):
    if frame.cell_uid.isna().any() or not frame.cell_uid.is_unique:
        raise ValueError(name + ': missing or duplicate cell_uid')
    if not all((uid.startswith(sample + '_C') for uid, sample in zip(frame.cell_uid, frame.sample_id))):
        raise ValueError(name + ': cell_uid/sample_id conflict')
    return frame.set_index('cell_uid', drop=False)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=ROOT / 'configs/matrix_inputs.json')
    ap.add_argument('--output-dir', type=Path)
    args = ap.parse_args()
    paths = json.loads(args.config.read_text(encoding='utf-8'))['ARC']
    genes = json.loads((ROOT / 'configs/gene_sets.json').read_text(encoding='utf-8'))

    def load(key):
        return pd.read_csv(ROOT / paths[key], low_memory=False)
    all_cells = unique(load('all_cells'), 'all cells')
    counts = unique(load('counts23'), 'counts23')
    counts21 = unique(load('counts21'), 'counts21')
    coverage = unique(load('coverage23'), 'coverage')
    classes = unique(load('classes'), 'classes')
    primary = unique(load('primary'), 'PRIMARY')
    extended = unique(load('extended'), 'EXTENDED')
    lumen = unique(load('lumen'), 'lumen')
    expected = {'REP1', 'REP2', 'REP3', 'REP4'}
    if set(all_cells.sample_id) != expected:
        raise ValueError('Expected the four Chow samples, not the feeding experiment')
    if (len(all_cells), len(counts), len(primary), len(extended)) != (3721, 3528, 829, 1502):
        raise ValueError('Unexpected frozen cohort size')
    if not set(primary.index).issubset(extended.index):
        raise ValueError('PRIMARY is not a subset of EXTENDED')
    for name, frame in [('counts21', counts21), ('coverage', coverage), ('classes', classes)]:
        if set(frame.index) != set(counts.index):
            raise ValueError(name + ' IDs do not match the eligible matrix')
    if set(lumen.index) != set(all_cells.index):
        raise ValueError('Lumen distances do not cover the saved full cohort')
    for frame in [counts, counts21, classes, primary, extended, lumen]:
        if not set(frame.index).issubset(all_cells.index):
            raise ValueError('Frozen ID absent from all-cell master')
        if not frame.sample_id.eq(all_cells.loc[frame.index, 'sample_id']).all():
            raise ValueError('Conflicting sample IDs')
    for group, number in [('detected23', 23), ('cell_analysis21', 21), ('neuronal_identity14', 14)]:
        if len(genes[group]) != number or not set(genes[group]).issubset(counts.columns):
            raise ValueError('Incorrect gene definition: ' + group)
    g23 = genes['detected23']
    for gene in g23:
        observed = counts[gene].dropna().to_numpy(float)
        if not (np.isfinite(observed).all() and (observed >= 0).all() and np.allclose(observed, np.round(observed))):
            raise ValueError('Invalid raw count: ' + gene)
        original = all_cells.loc[counts.index, gene + '__exact_exclusive_count_coverage_aware']
        pd.testing.assert_series_equal(counts[gene], original, check_names=False, check_dtype=False)
        fraction = coverage[gene]
        if counts.loc[fraction.lt(0.95), gene].notna().any():
            raise ValueError('Count present despite insufficient coverage: ' + gene)
    pd.testing.assert_frame_equal(counts21[genes['cell_analysis21']], counts.loc[counts21.index, genes['cell_analysis21']], check_dtype=False)
    for frame in [primary, extended]:
        if not frame.frozen_program_label.eq(classes.loc[frame.index, 'frozen_program_label']).all():
            raise ValueError('Frozen program labels disagree')
    predictions = load('loso')
    if predictions.duplicated(['analysis_layer', 'cell_uid']).any():
        raise ValueError('Duplicate within-layer LOSO prediction')
    pred = predictions.loc[predictions.analysis_layer.eq('PRIMARY')].set_index('cell_uid')
    if set(pred.index) != set(primary.index):
        raise ValueError('LOSO PRIMARY membership mismatch')
    if not pred.frozen_program_label.eq(primary.loc[pred.index, 'frozen_program_label']).all():
        raise ValueError('LOSO changed the frozen PRIMARY label')
    view = counts.copy()
    for col in ['final_broad_compartment', 'final_specific_identity_label', 'final_specific_identity_resolved', 'frozen_program_label', 'primary_article_cell', 'extended_article_cell']:
        view[col] = classes.loc[view.index, col]
    for col in ['nucleus_centroid_distance_to_v3_lumen_px', 'nucleus_centroid_y', 'nucleus_centroid_x']:
        view[col] = lumen.loc[view.index, col]
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        view.to_csv(args.output_dir / 'eligible_cells_with_frozen_labels_and_lumen.csv', index=False)
        columns = ['sample_id', 'animal_id', 'cell_uid', *genes['neuronal_identity14']]
        view[columns].to_csv(args.output_dir / 'identity14_counts_eligible.csv', index=False)
    summary = {'all_cells': len(all_cells), 'eligible_cells': len(counts), 'PRIMARY': len(primary), 'EXTENDED': len(extended), 'all_by_sample': all_cells.sample_id.value_counts().sort_index().to_dict(), 'eligible_by_sample': counts.sample_id.value_counts().sort_index().to_dict(), 'PRIMARY_by_sample': primary.sample_id.value_counts().sort_index().to_dict(), 'EXTENDED_by_sample': extended.sample_id.value_counts().sort_index().to_dict(), 'counts23_NA': int(counts[g23].isna().sum().sum()), 'counts23_zero': int(counts[g23].eq(0).sum().sum()), 'distance': 'nucleus centroid to pure 3V lumen, pixels', 'labels_recomputed': False, 'statistics_recomputed': False}
    if args.output_dir:
        (args.output_dir / 'input_check.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
if __name__ == '__main__':
    main()
