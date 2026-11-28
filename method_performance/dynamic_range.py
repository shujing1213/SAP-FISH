"""Final Hsp90ab1, Ddb1 and Txn1 cell-count and replicate-mean tables.

Independent experiments (n=3 per gene) are the summary unit.
This script does not calculate inferential statistics or render figures.
"""
from pathlib import Path
import numpy as np
import pandas as pd

FISH_RAW = {'Hsp90ab1': [[105, 77, 80, 103, 106, 74, 99, 90, 71, 67], [110, 94, 85, 83, 104, 100, 89, 99, 95, 93], [89, 87, 90, 94, 106, 95, 88, 97, 92, 103]], 'Ddb1': [[59, 31, 25, 51, 31, 38, 32, 30, 25, 26], [42, 44, 32, 49, 30, 33, 34, 27, 31, 30], [30, 24, 37, 39, 28, 21, 24, 35, 33, 27]], 'Txn1': [[6, 7, 10, 7, 9, 9, 6, 7, 10, 6], [9, 8, 7, 7, 5, 10, 10, 9, 8, 6], [8, 10, 9, 7, 11, 10, 9, 7, 5, 8]]}
REFERENCE_FPKM = {'Hsp90ab1': 2175.55, 'Ddb1': 783.78, 'Txn1': 204.96}
GENES = ['Hsp90ab1', 'Ddb1', 'Txn1']

def build_tables():
    cell_rows = []
    rep_rows = []
    for gene in GENES:
        reps = FISH_RAW[gene]
        if len(reps) != 3:
            raise ValueError(f'{gene}: expected exactly 3 independent experiments.')
        for rep_idx, values in enumerate(reps, start=1):
            rep_name = f'Rep{rep_idx}'
            values = np.asarray(values, dtype=float)
            for cell_idx, value in enumerate(values, start=1):
                cell_rows.append({'gene': gene, 'replicate': rep_name, 'replicate_number': rep_idx, 'cell_id': f'{gene}_{rep_name}_cell{cell_idx:02d}', 'spots_per_cell': float(value), 'reference_FPKM': REFERENCE_FPKM[gene]})
            rep_rows.append({'gene': gene, 'replicate': rep_name, 'replicate_number': rep_idx, 'n_cells': len(values), 'mean_spots_per_cell': float(np.mean(values)), 'median_spots_per_cell': float(np.median(values)), 'sd_spots_per_cell': float(np.std(values, ddof=1)), 'reference_FPKM': REFERENCE_FPKM[gene]})
    cell_df = pd.DataFrame(cell_rows)
    rep_df = pd.DataFrame(rep_rows)
    gene_rows = []
    for gene in GENES:
        sub = rep_df[rep_df['gene'] == gene].copy()
        rep_means = sub['mean_spots_per_cell'].to_numpy(dtype=float)
        gene_rows.append({'gene': gene, 'n_independent_experiments': len(rep_means), 'mean_of_replicate_means': float(np.mean(rep_means)), 'sd_of_replicate_means': float(np.std(rep_means, ddof=1)), 'sem_of_replicate_means': float(np.std(rep_means, ddof=1) / np.sqrt(len(rep_means))), 'reference_FPKM': REFERENCE_FPKM[gene]})
    gene_df = pd.DataFrame(gene_rows)
    return (cell_df, rep_df, gene_df)

def main():
    import argparse
    p = argparse.ArgumentParser(description='Formal Hsp90ab1/Ddb1/Txn1 count and reference-expression tables.')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    cell_df, rep_df, gene_df = build_tables()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, frame in [('cell_counts', cell_df), ('experiment_means', rep_df), ('gene_summary', gene_df)]:
            frame.to_csv(args.output_dir / (name + '.csv'), index=False)
    print(gene_df.to_string(index=False))
if __name__ == '__main__':
    main()
