import argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
GENES = ['Cux2', 'Rorb', 'Zfpm2', 'Fyb', 'Gad2', 'Gpc5', 'Aspa', 'Foxp2', 'Pdgfra', 'Pvalb', 'Tox', 'Vip', 'Grin3a', 'Kcnip1', 'Sst', 'Slc17a7', 'Slit2', 'Lamp5']

def validated_counts(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'{label} file not found: {path}')
    df = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
    required = ['Cell_ID', *GENES]
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f'{label}: missing required columns {miss} in {path}')
    if df.empty or df['Cell_ID'].isna().any() or df['Cell_ID'].duplicated().any():
        raise ValueError(f'{label}: no cells, missing cell IDs, or duplicate IDs')
    selected = df[GENES].apply(pd.to_numeric, errors='raise')
    a = selected.to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f'{label}: NA, non-finite or negative counts')
    if not np.allclose(a, np.round(a), rtol=0, atol=1e-06):
        raise ValueError(f'{label}: some inputs are not raw integer-like counts')
    df[GENES] = np.rint(a).astype(np.int64)
    return df

def calculate_gene_means(fish, umi):
    rows = []
    for gene in GENES:
        x = fish[gene].to_numpy()
        y = umi[gene].to_numpy()
        rows.append({'gene': gene, 'fish_n_cells': len(x), 'snseq_n_cells': len(y), 'fish_total_spots': int(x.sum()), 'snseq_total_UMIs': int(y.sum()), 'fish_mean_spots_per_cell': float(x.mean()), 'snseq_mean_UMIs_per_cell': float(y.mean()), 'fish_detected_cells': int((x > 0).sum()), 'snseq_detected_cells': int((y > 0).sum()), 'fish_detection_fraction': float((x > 0).mean()), 'snseq_detection_fraction': float((y > 0).mean())})
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser(description='Calculate SSC18 per-gene means from formal cell-level counts, including zeros.')
    p.add_argument('--fish-csv', type=Path, default=ROOT / 'data/SSC/SSC_expression_18genes.csv')
    p.add_argument('--umi-csv', type=Path, default=ROOT / 'data/SSC/SSC_snseq_rawUMI_18gene_cells.csv')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    means = calculate_gene_means(validated_counts(args.fish_csv, 'SAP-FISH'), validated_counts(args.umi_csv, 'snRNA-seq'))
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        means.to_csv(args.output_dir / 'SSC_18gene_mean_counts_STARmap_style.csv', index=False)
    print(means.to_string(index=False))
if __name__ == '__main__':
    main()
