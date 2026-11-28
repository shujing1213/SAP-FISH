import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=ROOT / 'configs/matrix_inputs.json')
    ap.add_argument('--output-dir', type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))['SSC']
    counts = pd.read_csv(ROOT / cfg['matrix'])
    labels = pd.read_csv(ROOT / cfg['annotations'])
    if not counts.Cell_ID.is_unique or not labels.Cell_ID.is_unique:
        raise ValueError('Duplicate SSC Cell_ID')
    if len(counts) != 3459 or set(counts.Cell_ID) != set(labels.Cell_ID):
        raise ValueError('Canonical SSC cohort/annotation ID mismatch')
    labels = labels.set_index('Cell_ID').loc[counts.Cell_ID]
    if not np.allclose(counts[['Centroid_X', 'Centroid_Y']], labels[['Centroid_X', 'Centroid_Y']], equal_nan=True):
        raise ValueError('SSC coordinate disagreement')
    genes = [c for c in counts if c not in ['Cell_ID', 'Centroid_X', 'Centroid_Y']]
    if len(genes) != 18:
        raise ValueError('Expected 18 canonical genes')
    view = counts.merge(labels.drop(columns=['Centroid_X', 'Centroid_Y']), on='Cell_ID', how='left', validate='one_to_one')
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        view.to_csv(args.output_dir / 'cells_with_frozen_annotations.csv', index=False)
    print(json.dumps({'canonical_cells': len(view), 'genes': genes, 'frozen_annotation_columns': list(labels.columns), 'classification_recomputed': False}, indent=2))
if __name__ == '__main__':
    main()
