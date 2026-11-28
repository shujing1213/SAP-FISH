from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
PROJECT_ROOT = Path(_sap_workspace)
STEP02_TIMESTAMP = _sap_value('STEP02_TIMESTAMP')
STEP03_TIMESTAMP = _sap_value('STEP03_TIMESTAMP')
EXPECTED_FILES = _sap_value('EXPECTED_FILES')
EXPECTED_CONDITION = _sap_value('EXPECTED_CONDITION')
REGION_ORDER = _sap_value('REGION_ORDER')
CONDITION_ORDER = _sap_value('CONDITION_ORDER')
ROI_AREA_MM2 = _sap_value('ROI_AREA_MM2')

STEP02_DIR = PROJECT_ROOT / 'data_processed' / '02_spot_detection' / STEP02_TIMESTAMP
STEP03_DIR = PROJECT_ROOT / 'data_processed' / '03_anatomical_ROI' / STEP03_TIMESTAMP
SPOT_FILE = STEP02_DIR / 'source' / 'all_spots.csv'
ROI_FILE = STEP03_DIR / 'ROI_definitions.csv'
OUTPUT_PARENT = PROJECT_ROOT / 'data_processed' / '04_ROI_spot_quantification'


def fail(message: str) -> None:
    print(f'\nERROR: {message}\n', file=sys.stderr)
    sys.exit(1)

def require_file(path: Path, label: str) -> None:
    if not path.exists():
        fail(f'{label} not found:\n{path}')

def validate_inputs(spots: pd.DataFrame, rois: pd.DataFrame) -> None:
    required_spot_cols = {'image_name', 'condition', 'x_um', 'y_um'}
    required_roi_cols = {'roi_id', 'image_name', 'condition', 'roi_class', 'roi_area_mm2', 'x0_um', 'x1_um', 'y0_um', 'y1_um'}
    missing_spot = required_spot_cols - set(spots.columns)
    missing_roi = required_roi_cols - set(rois.columns)
    if missing_spot:
        fail('all_spots.csv missing columns: ' + ', '.join(sorted(missing_spot)))
    if missing_roi:
        fail('ROI_definitions.csv missing columns: ' + ', '.join(sorted(missing_roi)))
    all_names = set(spots['image_name'].dropna().astype(str)) | set(rois['image_name'].dropna().astype(str))
    bad_sim = sorted((name for name in all_names if 'SIM' in name.upper() or 'PLACEHOLDER' in name.upper()))
    if bad_sim:
        fail('Simulated / placeholder image names detected:\n  - ' + '\n  - '.join(bad_sim))
    roi_names = set(rois['image_name'].astype(str))
    missing_expected = [name for name in EXPECTED_FILES if name not in roi_names]
    unexpected = sorted(roi_names - set(EXPECTED_FILES))
    if missing_expected:
        fail('Expected images missing from ROI table:\n  - ' + '\n  - '.join(missing_expected))
    if unexpected:
        fail('Unexpected images found in ROI table:\n  - ' + '\n  - '.join(unexpected))
    problems = []
    for filename in EXPECTED_FILES:
        sub = rois.loc[rois['image_name'].astype(str).eq(filename)]
        expected_condition = EXPECTED_CONDITION[filename]
        observed_conditions = set(sub['condition'].astype(str))
        if observed_conditions != {expected_condition}:
            problems.append(f'{filename}: condition={observed_conditions}, expected={expected_condition}')
        for roi_class in REGION_ORDER:
            n = int(sub['roi_class'].astype(str).eq(roi_class).sum())
            if n != 1:
                problems.append(f'{filename} | {roi_class}: expected 1 ROI, found {n}')
    if problems:
        fail('ROI input validation failed:\n  - ' + '\n  - '.join(problems))
    if not np.allclose(rois['roi_area_mm2'].astype(float), ROI_AREA_MM2, rtol=0, atol=1e-08):
        fail(f'Not all ROI areas equal {ROI_AREA_MM2} mm^2 (300 x 300 um).')

def quantify_rois(spots: pd.DataFrame, rois: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, roi in rois.iterrows():
        filename = str(roi['image_name'])
        image_spots = spots.loc[spots['image_name'].astype(str).eq(filename)]
        inside = (image_spots['x_um'] >= float(roi['x0_um'])) & (image_spots['x_um'] < float(roi['x1_um'])) & (image_spots['y_um'] >= float(roi['y0_um'])) & (image_spots['y_um'] < float(roi['y1_um']))
        spot_count = int(inside.sum())
        area_mm2 = float(roi['roi_area_mm2'])
        density = spot_count / area_mm2
        rows.append({'roi_id': roi['roi_id'], 'image_name': filename, 'condition': str(roi['condition']), 'roi_class': str(roi['roi_class']), 'spot_count': spot_count, 'roi_area_mm2': area_mm2, 'spots_per_mm2': density, 'log10_count_plus_1': np.log10(spot_count + 1.0)})
    quant = pd.DataFrame(rows)
    image_rank = {name: i for i, name in enumerate(EXPECTED_FILES)}
    region_rank = {'CC': 0, 'nonCC': 1}
    quant['_image_rank'] = quant['image_name'].map(image_rank)
    quant['_region_rank'] = quant['roi_class'].map(region_rank)
    quant = quant.sort_values(['_image_rank', '_region_rank']).drop(columns=['_image_rank', '_region_rank']).reset_index(drop=True)
    return quant

def summarize(quant: pd.DataFrame) -> pd.DataFrame:
    return quant.groupby(['condition', 'roi_class'], as_index=False).agg(n_images=('image_name', 'nunique'), mean_spots_per_mm2=('spots_per_mm2', 'mean'), sd_spots_per_mm2=('spots_per_mm2', 'std'), median_spots_per_mm2=('spots_per_mm2', 'median'), min_spots_per_mm2=('spots_per_mm2', 'min'), max_spots_per_mm2=('spots_per_mm2', 'max'), n_zero_ROIs=('spot_count', lambda x: int((x == 0).sum())))

def calculate_fold(summary: pd.DataFrame) -> pd.DataFrame:
    wide = summary.pivot(index='roi_class', columns='condition', values='mean_spots_per_mm2').reset_index()
    if not {'SNAIL', 'SAP_P4'}.issubset(set(wide.columns)):
        fail('Fold calculation requires both SNAIL and SAP_P4 means.')
    fold = wide[['roi_class', 'SNAIL', 'SAP_P4']].copy()
    fold = fold.rename(columns={'SNAIL': 'SNAIL_mean_spots_per_mm2', 'SAP_P4': 'SAP_P4_mean_spots_per_mm2'})
    fold['SNAIL_over_SAP_fold'] = fold['SNAIL_mean_spots_per_mm2'] / fold['SAP_P4_mean_spots_per_mm2']
    fold['_rank'] = fold['roi_class'].map({'CC': 0, 'nonCC': 1})
    return fold.sort_values('_rank').drop(columns='_rank').reset_index(drop=True)

def welch_df(x: np.ndarray, y: np.ndarray) -> float:
    nx = len(x)
    ny = len(y)
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    numerator = (vx / nx + vy / ny) ** 2
    denominator = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    if denominator <= 0:
        return np.nan
    return numerator / denominator

def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        multiplier = m - rank
        adj = min(1.0, multiplier * p[idx])
        running_max = max(running_max, adj)
        adjusted_sorted[rank] = running_max
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted.tolist()

def significance_label(p: float) -> str:
    if not np.isfinite(p):
        return 'NA'
    if p < 0.0001:
        return '****'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'

def calculate_statistics(quant: pd.DataFrame, fold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    raw_p_values = []
    for roi_class in REGION_ORDER:
        snail_sub = quant.loc[quant['roi_class'].eq(roi_class) & quant['condition'].eq('SNAIL')].copy()
        sap_sub = quant.loc[quant['roi_class'].eq(roi_class) & quant['condition'].eq('SAP_P4')].copy()
        if len(snail_sub) != 3 or len(sap_sub) != 3:
            fail(f'{roi_class}: expected n=3 per method, found SNAIL={len(snail_sub)}, SAP={len(sap_sub)}')
        x = snail_sub['log10_count_plus_1'].astype(float).to_numpy()
        y = sap_sub['log10_count_plus_1'].astype(float).to_numpy()
        result = ttest_ind(x, y, equal_var=False, alternative='two-sided')
        raw_p = float(result.pvalue)
        t_stat = float(result.statistic)
        df = float(welch_df(x, y))
        fold_value = float(fold.loc[fold['roi_class'].eq(roi_class), 'SNAIL_over_SAP_fold'].iloc[0])
        rows.append({'roi_class': roi_class, 'n_SNAIL': len(snail_sub), 'n_SAP_P4': len(sap_sub), 'SNAIL_zero_ROIs': int((snail_sub['spot_count'] == 0).sum()), 'SAP_P4_zero_ROIs': int((sap_sub['spot_count'] == 0).sum()), 'SNAIL_mean_spots_per_mm2': float(snail_sub['spots_per_mm2'].mean()), 'SAP_P4_mean_spots_per_mm2': float(sap_sub['spots_per_mm2'].mean()), 'SNAIL_over_SAP_fold': fold_value, 'test_transform': 'log10(spot_count + 1)', 'welch_t': t_stat, 'welch_df': df, 'raw_p': raw_p})
        raw_p_values.append(raw_p)
    adjusted = holm_adjust(raw_p_values)
    for row, adj_p in zip(rows, adjusted):
        row['holm_adjusted_p'] = float(adj_p)
        row['holm_significance'] = significance_label(adj_p)
    return pd.DataFrame(rows)

def main():
    require_file(SPOT_FILE, 'Formal spot table')
    require_file(ROI_FILE, 'Formal anatomical ROI definitions')
    spots=pd.read_csv(SPOT_FILE)
    rois=pd.read_csv(ROI_FILE)
    validate_inputs(spots,rois)
    quant=quantify_rois(spots,rois)
    summary=summarize(quant)
    fold=calculate_fold(summary)
    statistics=calculate_statistics(quant,fold)
    out=OUTPUT_PARENT / datetime.now().strftime('%Y%m%d_%H%M%S') / 'source'
    out.mkdir(parents=True,exist_ok=False)
    for name,frame in [('ROI_spot_quantification',quant),('group_summary',summary),('fold_reduction',fold),('statistics',statistics)]:
        frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    print(statistics.to_string(index=False))
    print('Output:',out)

if __name__=='__main__':
    main()
