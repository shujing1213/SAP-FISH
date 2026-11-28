from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import argparse
from datetime import datetime
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np
import pandas as pd
from scipy import stats
ROOT = Path(_sap_workspace)
SOURCE = ROOT / 'data_processed' / '11_figure6' / '6D_02_expression_state_composition'
DESTINATION = ROOT / 'results' / 'feeding_state_statistics'
GENES = _sap_value('GENES')
STATES = _sap_value('STATES')
SCORES = _sap_value('SCORES')
REQUIRED = _sap_value('REQUIRED')

def read_inputs(zip_path: str | None):
    if zip_path:
        with ZipFile(zip_path) as z:
            members = {Path(name).name: name for name in z.namelist() if name.endswith('.csv')}
            missing = set(REQUIRED) - set(members)
            if missing:
                raise FileNotFoundError(f'Missing ZIP tables: {sorted(missing)}')
            tables = {name: pd.read_csv(io.BytesIO(z.read(members[name]))) for name in REQUIRED}
            return (tables, str(zip_path))
    local = Path(__file__).resolve().parents[2] / 'data' / 'Fasted_Refed'
    if all(((local / name).is_file() for name in REQUIRED)):
        return ({name: pd.read_csv(local / name) for name in REQUIRED}, str(local))
    candidates = sorted((p / '01_tables' for p in SOURCE.iterdir() if p.is_dir() and (p / '01_tables').is_dir()), reverse=True)
    for folder in candidates:
        if all(((folder / name).is_file() for name in REQUIRED)):
            return ({name: pd.read_csv(folder / name) for name in REQUIRED}, str(folder))
    raise FileNotFoundError(f'No complete 6D_02 table set found under {SOURCE}')

def stats_two_groups(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not (x.shape == (3,) and y.shape == (3,)) or not np.isfinite(np.r_[x, y]).all():
        raise ValueError('Requires exactly three finite animal values per condition')
    delta = float(y.mean() - x.mean())
    t = stats.ttest_ind(y, x, equal_var=False)
    return {'fasted_mean': float(x.mean()), 'refed_mean': float(y.mean()), 'refed_minus_fasted': delta, 'welch_p_two_sided': float(t.pvalue)}

def holm(pvalues: pd.Series):
    vals = np.asarray(pvalues, dtype=float)
    order = np.argsort(vals)
    adjusted = np.empty_like(vals)
    ranked = np.maximum.accumulate(vals[order] * np.arange(len(vals), 0, -1))
    adjusted[order] = np.minimum(1.0, ranked)
    return adjusted

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables-zip', type=str, default=None)
    parser.add_argument('--output-dir', type=Path, default=DESTINATION)
    args = parser.parse_args()
    tables, input_ref = read_inputs(args.tables_zip)
    cells = tables[REQUIRED[0]].copy()
    composition = tables[REQUIRED[1]].copy()
    if cells.duplicated(['gene', 'sample_id', 'sample_cell_id']).any():
        raise ValueError('Duplicate gene/sample/cell entries found')
    if set(cells['gene']) != set(GENES):
        raise ValueError('Unexpected gene set')
    if set(cells['expression_state']) != set(STATES):
        raise ValueError('Unexpected state set')
    if not (cells.assign(is_neg=cells.exact_count.eq(0))['is_neg'] == cells.expression_state.eq('Neg')).all():
        raise ValueError('Neg state does not agree with exact_count==0')
    if len(cells) != 3168 or cells.groupby('gene').sample_cell_id.nunique().to_dict() != {'Baiap2': 1584, 'Vgf': 1584}:
        raise ValueError('Unexpected total candidate cell count; manually review inputs')
    if not (composition.groupby(['gene', 'sample_id'])['state_n'].sum() == composition.groupby(['gene', 'sample_id'])['candidate_n'].first()).all():
        raise ValueError('State totals do not match candidate totals')
    cells['ordinal_state'] = cells['expression_state'].map(SCORES)
    animals = cells.groupby(['gene', 'sample_id', 'condition'], as_index=False).agg(candidate_n=('exact_count', 'size'), mean_log1p_density=('log1p_density', 'mean'), positive_fraction=('exact_count', lambda s: (s > 0).mean()), high_fraction=('ordinal_state', lambda s: (s == 3).mean()), ordinal_mean=('ordinal_state', 'mean'))
    if not (animals.groupby(['gene', 'condition']).size() == 3).all() or len(animals) != 12:
        raise ValueError('Expected 3 independent animals in each group for each gene')
    summaries = []
    endpoints = ('mean_log1p_density',)
    for metric in endpoints:
        for gene in GENES:
            d = animals[animals.gene.eq(gene)]
            x = d[d.condition.eq('Fasted')][metric].to_numpy()
            y = d[d.condition.eq('Refed')][metric].to_numpy()
            summaries.append({'metric': metric, 'gene': gene, **stats_two_groups(x, y)})
    metrics = pd.DataFrame(summaries)
    for metric in endpoints:
        mask = metrics.metric.eq(metric)
        metrics.loc[mask, 'holm_p_two_gene_family'] = holm(metrics.loc[mask, 'welch_p_two_sided'])
    output = args.output_dir / datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    animals.to_csv(output / 'Fig6_animal_means.csv', index=False, encoding='utf-8-sig')
    metrics.to_csv(output / 'Fig6_continuous_stats.csv', index=False, encoding='utf-8-sig')
    print(metrics[['gene', 'fasted_mean', 'refed_mean', 'welch_p_two_sided', 'holm_p_two_gene_family']].to_string(index=False))
if __name__ == '__main__':
    run()
