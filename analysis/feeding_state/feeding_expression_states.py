import numpy as np
import pandas as pd
LOW_QUANTILE = 1 / 3
HIGH_QUANTILE = 2 / 3

def die(message):
    raise ValueError(message)
GENE_ORDER = ['Baiap2', 'Vgf']
SAMPLE_ORDER = ['FASTED_REP1', 'FASTED_REP2', 'FASTED_REP3', 'REFED_REP2', 'REFED_REP3', 'REFED_REP4']
CONDITION_MAP = {'FASTED_REP1': 'Fasted', 'FASTED_REP2': 'Fasted', 'FASTED_REP3': 'Fasted', 'REFED_REP2': 'Refed', 'REFED_REP3': 'Refed', 'REFED_REP4': 'Refed'}
QUANTILE_METHOD = 'linear'
STATE_ORDER = ['Neg', 'Low', 'Med', 'High']

def calculate_expression_states(cell_long):
    cell_long = cell_long.copy()
    threshold_rows = []
    for gene in GENE_ORDER:
        gene_cells = cell_long[cell_long['gene'] == gene].copy()
        positive = gene_cells[gene_cells['exact_count'] > 0].copy()
        if len(positive) < 30:
            die(f'{gene}: too few positive candidate cells for stable descriptive tertiles: n={len(positive)}.')
        q1 = float(positive['log1p_density'].quantile(LOW_QUANTILE, interpolation=QUANTILE_METHOD))
        q2 = float(positive['log1p_density'].quantile(HIGH_QUANTILE, interpolation=QUANTILE_METHOD))
        if not (np.isfinite(q1) and np.isfinite(q2)):
            die(f'{gene}: non-finite tertile thresholds.')
        if q2 <= q1:
            die(f'{gene}: pooled positive-cell tertile thresholds are not strictly ordered.\nq1={q1}, q2={q2}')
        threshold_rows.append({'gene': gene, 'threshold_source': 'all six animals pooled; condition labels ignored', 'n_all_candidate_cells': int(len(gene_cells)), 'n_negative_cells': int((gene_cells['exact_count'] == 0).sum()), 'n_positive_cells': int(len(positive)), 'low_quantile': LOW_QUANTILE, 'high_quantile': HIGH_QUANTILE, 'low_med_threshold_log1p_density': q1, 'med_high_threshold_log1p_density': q2, 'quantile_interpolation': QUANTILE_METHOD})
    thresholds = pd.DataFrame(threshold_rows)
    cell_long['expression_state'] = pd.NA
    for gene in GENE_ORDER:
        threshold = thresholds[thresholds['gene'] == gene].iloc[0]
        q1 = float(threshold['low_med_threshold_log1p_density'])
        q2 = float(threshold['med_high_threshold_log1p_density'])
        gene_mask = cell_long['gene'] == gene
        neg = gene_mask & (cell_long['exact_count'] == 0)
        positive = gene_mask & (cell_long['exact_count'] > 0)
        low = positive & (cell_long['log1p_density'] <= q1)
        med = positive & (cell_long['log1p_density'] > q1) & (cell_long['log1p_density'] <= q2)
        high = positive & (cell_long['log1p_density'] > q2)
        cell_long.loc[neg, 'expression_state'] = 'Neg'
        cell_long.loc[low, 'expression_state'] = 'Low'
        cell_long.loc[med, 'expression_state'] = 'Med'
        cell_long.loc[high, 'expression_state'] = 'High'
    if cell_long['expression_state'].isna().any():
        bad = cell_long[cell_long['expression_state'].isna()]
        die('Some candidate cells were not assigned to an expression state.\n' + bad.head(20).to_string(index=False))
    cell_long['expression_state'] = pd.Categorical(cell_long['expression_state'], categories=STATE_ORDER, ordered=True)
    composition_rows = []
    for gene in GENE_ORDER:
        for sample_id in SAMPLE_ORDER:
            current = cell_long[(cell_long['gene'] == gene) & (cell_long['sample_id'] == sample_id)].copy()
            denominator = int(len(current))
            if denominator <= 0:
                die(f'{gene}/{sample_id}: no candidate cells.')
            condition = CONDITION_MAP[sample_id]
            for state in STATE_ORDER:
                n_state = int((current['expression_state'].astype(str) == state).sum())
                fraction = n_state / denominator
                composition_rows.append({'gene': gene, 'sample_id': sample_id, 'condition': condition, 'state': state, 'candidate_n': denominator, 'state_n': n_state, 'fraction': fraction, 'percent': 100.0 * fraction})
    composition = pd.DataFrame(composition_rows)
    return (cell_long, thresholds, composition)
