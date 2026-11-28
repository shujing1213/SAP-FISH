from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu

def compare_frozen_counts(frame):
    d=frame.loc[frame['include_in_primary_boxplot'].eq(True)].copy()
    if len(d)!=23 or not d.gene.is_unique:
        raise ValueError('Expected the formal 23 common genes')
    return mannwhitneyu(d['fish_mean_spots_per_cell'],d['scseq_mean_UMIs_per_cell'],alternative='two-sided',method='auto')

if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    d=pd.read_csv(root/'data/ARC/publication_tables/ARC_per_gene_counts.csv')
    print(compare_frozen_counts(d))
