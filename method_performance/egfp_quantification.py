"""
Figure 2B — EGFP-dependent SAP-FISH signal (mean-only main-figure version)

Main figure logic
-----------------
For each independent transfection experiment:
    Background = mean FISH intensity of background ROIs
    EGFP−      = mean FISH intensity of neighboring EGFP-negative cell ROIs
    EGFP+      = FISH mean intensity of the EGFP-positive cell ROI

Within each experiment:
    normalized intensity = raw mean FISH intensity / background mean

Main-figure display:
    - The three independent experiments are NOT shown separately.
    - One trajectory is drawn using the arithmetic mean normalized intensity
      across the independent experiments for Background, EGFP− and EGFP+.
    - Replicate-level values remain exported in the source-data CSV files.
    - A single overall fold-enrichment label is drawn beside EGFP+.
    - The displayed fold is calculated from the plotted means:
          mean(EGFP+) / mean(EGFP−)
      using the background-normalized replicate values.
    - No inferential p-values are generated.

This is a descriptive n = 3 independent-experiment summary.
Only SVG and PNG figure files are exported.
"""
from pathlib import Path
from datetime import datetime
from io import BytesIO
import re
import sys
import zipfile
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parent / 'data' / 'EGFP'
ROI_DIR = PROJECT_ROOT / 'fiji_ROI'
ROI_ZIP = PROJECT_ROOT / 'fiji_ROI.zip'
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / 'results' / 'EGFP'
FIG_WIDTH_MM = 70.0
FIG_HEIGHT_MM = 34.0
MM_TO_INCH = 1 / 25.4
PNG_DPI = 600
TEXT = '#333333'
LINE_GRAY = '#B5B5B5'
BACKGROUND_COLOR = '#D0D0D0'
NEGATIVE_COLOR = '#8C8C8C'
POSITIVE_COLOR = '#4C6F8C'
CATEGORY_COLORS = [BACKGROUND_COLOR, NEGATIVE_COLOR, POSITIVE_COLOR]
FONT_FAMILY = 'Arial'
AXIS_LABEL_SIZE = 6.5
TICK_SIZE = 6.0
ANNOT_SIZE = 5.6
DOT_SIZE = 26
LINE_WIDTH = 0.85

def stop(message):
    print('\nERROR:', message, '\n', file=sys.stderr)
    sys.exit(1)

def read_csv_robust_bytes(raw_bytes):
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb18030', 'latin1']
    last_error = None
    for encoding in encodings:
        try:
            return pd.read_csv(BytesIO(raw_bytes), encoding=encoding, low_memory=False)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f'Could not read CSV bytes. Last error: {last_error}')

def read_csv_robust_path(path):
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb18030', 'latin1']
    last_error = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f'Could not read CSV: {path}\nLast error: {last_error}')

def detect_rep_from_name(name):
    match = re.search('img(\\d+)_', str(name), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None

def classify_roi(label):
    label = str(label)
    if re.search('EGFPpos', label, flags=re.IGNORECASE):
        return 'EGFP_positive'
    if re.search('EGFPneg', label, flags=re.IGNORECASE):
        return 'EGFP_negative'
    if re.search(':BG_', label, flags=re.IGNORECASE):
        return 'Background'
    return 'Other'

def require_columns(df, path_label):
    required = {'Label', 'Mean'}
    missing = required.difference(df.columns)
    if missing:
        stop(f'Missing required columns {sorted(missing)} in:\n{path_label}\nAvailable columns: {list(df.columns)}')

def load_tables_from_folder():
    fish_files = sorted(ROI_DIR.glob('img*_FISH_intensity_results.csv'))
    egfp_files = sorted(ROI_DIR.glob('img*_EGFP_intensity_results.csv'))
    if not fish_files:
        return None
    tables = {}
    for path in fish_files:
        rep = detect_rep_from_name(path.name)
        if rep is None:
            continue
        tables.setdefault(rep, {})
        tables[rep]['FISH'] = read_csv_robust_path(path)
        tables[rep]['FISH_source'] = str(path)
    for path in egfp_files:
        rep = detect_rep_from_name(path.name)
        if rep is None:
            continue
        tables.setdefault(rep, {})
        tables[rep]['EGFP'] = read_csv_robust_path(path)
        tables[rep]['EGFP_source'] = str(path)
    return tables

def load_tables_from_zip():
    if not ROI_ZIP.exists():
        return None
    tables = {}
    with zipfile.ZipFile(ROI_ZIP, 'r') as zf:
        for name in zf.namelist():
            basename = Path(name).name
            if re.fullmatch('img\\d+_FISH_intensity_results\\.csv', basename, flags=re.IGNORECASE):
                rep = detect_rep_from_name(basename)
                tables.setdefault(rep, {})
                tables[rep]['FISH'] = read_csv_robust_bytes(zf.read(name))
                tables[rep]['FISH_source'] = f'{ROI_ZIP}!/{name}'
            elif re.fullmatch('img\\d+_EGFP_intensity_results\\.csv', basename, flags=re.IGNORECASE):
                rep = detect_rep_from_name(basename)
                tables.setdefault(rep, {})
                tables[rep]['EGFP'] = read_csv_robust_bytes(zf.read(name))
                tables[rep]['EGFP_source'] = f'{ROI_ZIP}!/{name}'
    return tables if tables else None

def load_all_tables():
    if ROI_DIR.exists():
        tables = load_tables_from_folder()
        if tables:
            print(f'[INPUT] Reading extracted folder: {ROI_DIR}')
            return tables
    tables = load_tables_from_zip()
    if tables:
        print(f'[INPUT] Reading ZIP directly: {ROI_ZIP}')
        return tables
    stop(f'Could not find Fiji ROI CSV tables.\nExpected either:\n  {ROI_DIR}\nor:\n  {ROI_ZIP}')

def process_tables(tables):
    roi_rows = []
    rep_rows = []
    egfp_qc_rows = []
    expected_reps = sorted(tables.keys())
    if len(expected_reps) < 2:
        stop('Fewer than two experiments were detected.')
    for rep in expected_reps:
        entry = tables[rep]
        if 'FISH' not in entry:
            stop(f'Rep{rep}: missing FISH intensity CSV.')
        if 'EGFP' not in entry:
            stop(f'Rep{rep}: missing EGFP intensity CSV.')
        fish = entry['FISH'].copy()
        egfp = entry['EGFP'].copy()
        require_columns(fish, entry['FISH_source'])
        require_columns(egfp, entry['EGFP_source'])
        fish['ROI_class'] = fish['Label'].map(classify_roi)
        egfp['ROI_class'] = egfp['Label'].map(classify_roi)
        fish['Mean'] = pd.to_numeric(fish['Mean'], errors='coerce')
        egfp['Mean'] = pd.to_numeric(egfp['Mean'], errors='coerce')
        fish = fish[fish['ROI_class'] != 'Other'].copy()
        egfp = egfp[egfp['ROI_class'] != 'Other'].copy()
        fish_pos = fish.loc[fish['ROI_class'] == 'EGFP_positive', 'Mean'].dropna()
        fish_neg = fish.loc[fish['ROI_class'] == 'EGFP_negative', 'Mean'].dropna()
        fish_bg = fish.loc[fish['ROI_class'] == 'Background', 'Mean'].dropna()
        if len(fish_pos) != 1:
            stop(f'Rep{rep}: expected exactly 1 EGFP-positive ROI in FISH CSV, found {len(fish_pos)}.')
        if len(fish_neg) < 1:
            stop(f'Rep{rep}: no EGFP-negative cell ROIs found.')
        if len(fish_bg) < 1:
            stop(f'Rep{rep}: no background ROIs found.')
        bg_mean = float(fish_bg.mean())
        neg_mean = float(fish_neg.mean())
        pos_value = float(fish_pos.iloc[0])
        if bg_mean <= 0:
            stop(f'Rep{rep}: background mean must be > 0 for ratio normalization.')
        norm_bg = 1.0
        norm_neg = neg_mean / bg_mean
        norm_pos = pos_value / bg_mean
        pos_vs_neg_fold = pos_value / neg_mean if neg_mean > 0 else np.nan
        rep_rows.append({'replicate': f'Rep{rep}', 'replicate_number': rep, 'n_EGFP_positive_ROI': len(fish_pos), 'n_EGFP_negative_ROI': len(fish_neg), 'n_background_ROI': len(fish_bg), 'FISH_background_mean': bg_mean, 'FISH_EGFP_negative_mean': neg_mean, 'FISH_EGFP_positive': pos_value, 'normalized_background': norm_bg, 'normalized_EGFP_negative': norm_neg, 'normalized_EGFP_positive': norm_pos, 'positive_vs_background_fold': norm_pos, 'positive_vs_negative_fold': pos_vs_neg_fold})
        for _, row in fish.iterrows():
            raw_mean = float(row['Mean']) if pd.notna(row['Mean']) else np.nan
            roi_rows.append({'replicate': f'Rep{rep}', 'replicate_number': rep, 'channel': 'FISH', 'ROI_class': row['ROI_class'], 'Label': row['Label'], 'Mean': raw_mean, 'normalized_to_replicate_background': raw_mean / bg_mean if np.isfinite(raw_mean) else np.nan, 'source_file': entry['FISH_source']})
        egfp_pos = egfp.loc[egfp['ROI_class'] == 'EGFP_positive', 'Mean'].dropna()
        egfp_neg = egfp.loc[egfp['ROI_class'] == 'EGFP_negative', 'Mean'].dropna()
        egfp_bg = egfp.loc[egfp['ROI_class'] == 'Background', 'Mean'].dropna()
        egfp_qc_rows.append({'replicate': f'Rep{rep}', 'replicate_number': rep, 'EGFP_positive_mean': float(egfp_pos.mean()) if len(egfp_pos) else np.nan, 'EGFP_negative_mean': float(egfp_neg.mean()) if len(egfp_neg) else np.nan, 'background_mean': float(egfp_bg.mean()) if len(egfp_bg) else np.nan, 'EGFP_positive_vs_negative_fold': float(egfp_pos.mean() / egfp_neg.mean()) if len(egfp_pos) and len(egfp_neg) and (egfp_neg.mean() > 0) else np.nan})
    roi_long = pd.DataFrame(roi_rows)
    rep_summary = pd.DataFrame(rep_rows).sort_values('replicate_number')
    egfp_qc = pd.DataFrame(egfp_qc_rows).sort_values('replicate_number')
    valid_folds = rep_summary['positive_vs_negative_fold'].dropna().to_numpy(dtype=float)
    if len(valid_folds):
        geom_mean_fold = float(np.exp(np.mean(np.log(valid_folds))))
    else:
        geom_mean_fold = np.nan
    rep_summary['geometric_mean_positive_vs_negative_fold_all_reps'] = geom_mean_fold
    return (roi_long, rep_summary, egfp_qc)

def make_mainplot_summary(rep_summary):
    """
    Summarize the three independent experiments for the mean-only main panel.

    The plotted value for each category is the arithmetic mean of the
    replicate-level normalized intensities. SD is retained in the exported
    summary table documenting the calculation, but is not drawn in the main panel.

    A single overall fold-enrichment label is also calculated for the figure:
        mean(EGFP+) / mean(EGFP−)
    using the plotted mean normalized intensities.
    """
    category_columns = {'Background': 'normalized_background', 'EGFP−': 'normalized_EGFP_negative', 'EGFP+': 'normalized_EGFP_positive'}
    rows = []
    for category, column in category_columns.items():
        values = pd.to_numeric(rep_summary[column], errors='coerce').dropna().to_numpy(dtype=float)
        rows.append({'category': category, 'source_column': column, 'n_independent_experiments': int(len(values)), 'mean_normalized_intensity': float(np.mean(values)) if len(values) else np.nan, 'sd_normalized_intensity': float(np.std(values, ddof=1)) if len(values) > 1 else np.nan, 'min_normalized_intensity': float(np.min(values)) if len(values) else np.nan, 'max_normalized_intensity': float(np.max(values)) if len(values) else np.nan})
    summary = pd.DataFrame(rows)
    neg = summary.loc[summary['category'] == 'EGFP−', 'mean_normalized_intensity'].iloc[0]
    pos = summary.loc[summary['category'] == 'EGFP+', 'mean_normalized_intensity'].iloc[0]
    overall_fold = float(pos / neg) if np.isfinite(pos) and np.isfinite(neg) and (neg > 0) else np.nan
    summary['overall_mean_positive_vs_negative_fold'] = overall_fold
    return summary

def main():
    import argparse
    p = argparse.ArgumentParser(description='Formal EGFP ROI intensity normalization.')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    roi_long, rep_summary, egfp_qc = process_tables(load_all_tables())
    summary = make_mainplot_summary(rep_summary)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, frame in [('roi_intensities', roi_long), ('experiment_means', rep_summary), ('intensity_summary', summary)]:
            frame.to_csv(args.output_dir / (name + '.csv'), index=False)
    print(summary.to_string(index=False))
if __name__ == '__main__':
    main()
