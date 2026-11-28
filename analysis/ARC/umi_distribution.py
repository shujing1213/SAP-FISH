import numpy as np
import pandas as pd
EXPECTED_CHOW = 5134
EXPECTED_SST_CLASS = 318
GROUPS = (('PPP_in_PPP', 'Ppp1r17', 'Ppp1r17+ neurons', 787, 568), ('SST_in_double', 'Sst', 'Ppp1r17+/Sst+ neurons', 117, 48), ('PPP_in_SST_class', 'Ppp1r17', 'SST neurons', 35, 31))
BINS = ('1 UMI', '2 UMI', '3–5', '6–10', '≥11')

def summarize(frame):
    necessary = {'cell_id', 'diet', 'neuron_class', 'Ppp1r17_UMI', 'Sst_UMI'}
    if (missing := (necessary - set(frame.columns))):
        raise ValueError(f'Source lacks columns: {sorted(missing)}')
    chow = frame.loc[frame['diet'].astype(str).str.strip().eq('Chow')].copy()
    if len(chow) != EXPECTED_CHOW:
        raise ValueError(f'Expected 5,134 Chow neurons, found {len(chow)}')
    if chow['cell_id'].isna().any() or chow['cell_id'].duplicated().any():
        raise ValueError('Missing/duplicated cell IDs')
    for gene in ('Ppp1r17', 'Sst'):
        col = f'{gene}_UMI'
        count = pd.to_numeric(chow[col], errors='coerce')
        if count.isna().any() or not np.isfinite(count.to_numpy()).all() or (count < 0).any() or (not np.array_equal(count.to_numpy(), np.floor(count.to_numpy()))):
            raise ValueError(f'Invalid raw UMI column: {col}')
        chow[col] = count.astype(int)
        flag_col = f'{gene}_positive'
        if flag_col in chow:
            flags = chow[flag_col].astype(str).str.lower().str.strip()
            if not flags.isin(['true', 'false']).all():
                raise ValueError(f'Invalid {flag_col}')
            if not np.array_equal((chow[col] > 0).to_numpy(), (flags == 'true').to_numpy()):
                raise ValueError(f'Flag and UMI disagree: {flag_col}')
    ppp = chow['Ppp1r17_UMI'] > 0
    sst = chow['Sst_UMI'] > 0
    sst_class = chow['neuron_class'].astype(str).str.strip().eq('SST')
    if int(sst_class.sum()) != EXPECTED_SST_CLASS:
        raise ValueError('SST original annotation unexpected; expected 318 Chow cells')
    subsets = {'PPP_in_PPP': chow.loc[ppp, 'Ppp1r17_UMI'], 'SST_in_double': chow.loc[ppp & sst, 'Sst_UMI'], 'PPP_in_SST_class': chow.loc[sst_class & ppp, 'Ppp1r17_UMI']}
    summary, bins = ([], [])
    for key, gene, population, expected_n, expected_one in GROUPS:
        values = subsets[key].to_numpy(dtype=int)
        one = int((values == 1).sum())
        if len(values) != expected_n or one != expected_one:
            raise ValueError(f'Incorrect source or filter for {key}: n={len(values)}, 1 UMI={one}; expected n={expected_n}, 1 UMI={expected_one}')
        sizes = [int((values == 1).sum()), int((values == 2).sum()), int(((values >= 3) & (values <= 5)).sum()), int(((values >= 6) & (values <= 10)).sum()), int((values >= 11).sum())]
        assert sum(sizes) == len(values)
        summary.append({'group': key, 'gene': gene, 'population': population, 'n_detected': len(values), 'n_1_UMI': one, 'pct_1_UMI': 100 * one / len(values), 'median_UMI': float(np.median(values))})
        for label, n in zip(BINS, sizes):
            bins.append({'group': key, 'gene': gene, 'population': population, 'UMI_bin': label, 'n_cells': n, 'n_detected': len(values), 'percentage': 100 * n / len(values)})
    return (pd.DataFrame(summary), pd.DataFrame(bins))
