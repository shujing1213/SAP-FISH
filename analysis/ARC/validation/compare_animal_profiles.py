from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import argparse
import hashlib
import json
import math
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
PROJECT_ROOT_DEFAULT = Path(_sap_workspace)
CELL_MASTER_RELATIVE = Path('data/ARC/frozen/eligible_cell_master')
NEURON_PROGRAMS_RELATIVE = Path('data/ARC/frozen/neuronal_programs')
OUTPUT_PARENT_RELATIVE = Path('results/animal_profiles')
GENERAL_MASTER_FILENAME = _sap_value('GENERAL_MASTER_FILENAME')
PRIMARY_FILENAME = _sap_value('PRIMARY_FILENAME')
EXTENDED_FILENAME = _sap_value('EXTENDED_FILENAME')
EXPECTED_SAMPLES: Tuple[str, ...] = _sap_value('EXPECTED_SAMPLES')
FROZEN_PROGRAMS: Tuple[str, ...] = _sap_value('FROZEN_PROGRAMS')
NEURON_IDENTITY_GENES: Tuple[str, ...] = _sap_value('NEURON_IDENTITY_GENES')
EXACT_SUFFIX = _sap_value('EXACT_SUFFIX')
EXPECTED_LAYER_COUNTS = _sap_value('EXPECTED_LAYER_COUNTS')
EXPECTED_PRIMARY_COUNTS: Dict[str, Dict[str, int]] = _sap_value('EXPECTED_PRIMARY_COUNTS')
EXPECTED_EXTENDED_COUNTS: Dict[str, Dict[str, int]] = _sap_value('EXPECTED_EXTENDED_COUNTS')
EPS = _sap_value('EPS')

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Cross-animal molecular-profile reproducibility of the frozen five ARC neuronal expression programs.')
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT_DEFAULT)
    parser.add_argument('--cell-master-root', type=Path, default=None, help='Location of the final eligible-cell master tables.')
    parser.add_argument('--neuron-programs-root', type=Path, default=None, help='Location of the final neuronal-program tables.')
    parser.add_argument('--output-parent', type=Path, default=None, help='Override output parent; a new timestamp folder is always created.')
    return parser.parse_args()

def timestamp_now() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def read_csv_flexible(path: Path) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030'):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return pd.read_csv(path, low_memory=False)

def save_csv(frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, index=False, encoding='utf-8-sig')

def normalize_neuron_programs_root(path: Path) -> Path:
    path = path.expanduser()
    root = path
    required = [root / 'neuron_cohorts' / PRIMARY_FILENAME, root / 'neuron_cohorts' / EXTENDED_FILENAME]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete frozen neuronal programs root. Missing:\n' + '\n'.join(missing))
    return root

def resolve_general_master(cell_master_root: Path) -> Path:
    candidates = [cell_master_root / 'cell_data' / GENERAL_MASTER_FILENAME, cell_master_root / GENERAL_MASTER_FILENAME]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(cell_master_root.rglob(GENERAL_MASTER_FILENAME))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError('Multiple frozen general-master files found:\n' + '\n'.join((str(p) for p in matches)))
    raise FileNotFoundError(f'Could not locate {GENERAL_MASTER_FILENAME} under {cell_master_root}')

def add_check(checks: List[Dict[str, object]], category: str, check: str, passed: bool, severity: str, observed: object, expected: object, note: str='') -> None:
    checks.append({'category': category, 'check': check, 'status': 'PASS' if passed else 'FAIL' if severity == 'BLOCKING' else 'WARN', 'severity': severity, 'observed': observed, 'expected': expected, 'note': note})

def expected_flat_counts(nested: Dict[str, Dict[str, int]]) -> Dict[Tuple[str, str], int]:
    output: Dict[Tuple[str, str], int] = {}
    for (sample_id, program_counts) in nested.items():
        for (program, count) in program_counts.items():
            output[sample_id, program] = int(count)
    return output

def observed_sample_program_counts(frame: pd.DataFrame) -> Dict[Tuple[str, str], int]:
    grouped = frame.groupby(['sample_id', 'frozen_program_label'], observed=False).size()
    return {(str(sample_id), str(program)): int(count) for ((sample_id, program), count) in grouped.items()}

def validate_inputs(master: pd.DataFrame, primary: pd.DataFrame, extended: pd.DataFrame, checks: List[Dict[str, object]]) -> None:
    required_master = {'sample_id', 'cell_uid'}
    for gene in NEURON_IDENTITY_GENES:
        required_master.add(f'{gene}{EXACT_SUFFIX}')
    missing_master = sorted(required_master - set(master.columns))
    add_check(checks, 'schema', 'cell master_required_columns_present', not missing_master, 'BLOCKING', missing_master, [])
    required_layer = {'sample_id', 'cell_uid', 'frozen_program_label'}
    for (layer_name, frame) in (('PRIMARY', primary), ('EXTENDED', extended)):
        missing = sorted(required_layer - set(frame.columns))
        add_check(checks, 'schema', f'{layer_name}_required_columns_present', not missing, 'BLOCKING', missing, [])
    if missing_master:
        return
    add_check(checks, 'master', 'cell master_cell_uid_unique', bool(master['cell_uid'].astype(str).is_unique), 'BLOCKING', int(master['cell_uid'].astype(str).duplicated().sum()), 0)
    for (layer_name, frame, expected_total) in (('PRIMARY', primary, EXPECTED_LAYER_COUNTS['PRIMARY']), ('EXTENDED', extended, EXPECTED_LAYER_COUNTS['EXTENDED'])):
        if not required_layer.issubset(frame.columns):
            continue
        add_check(checks, 'layers', f'{layer_name}_cell_uid_unique', bool(frame['cell_uid'].astype(str).is_unique), 'BLOCKING', int(frame['cell_uid'].astype(str).duplicated().sum()), 0)
        add_check(checks, 'layers', f'{layer_name}_total_count', len(frame) == expected_total, 'BLOCKING', len(frame), expected_total)
        observed_samples = tuple(sorted(frame['sample_id'].astype(str).unique()))
        add_check(checks, 'layers', f'{layer_name}_contains_four_samples', set(observed_samples) == set(EXPECTED_SAMPLES), 'BLOCKING', observed_samples, EXPECTED_SAMPLES)
        observed_programs = tuple(sorted(frame['frozen_program_label'].astype(str).unique()))
        add_check(checks, 'layers', f'{layer_name}_contains_five_programs', set(observed_programs) == set(FROZEN_PROGRAMS), 'BLOCKING', observed_programs, FROZEN_PROGRAMS)
    if required_layer.issubset(primary.columns):
        observed = observed_sample_program_counts(primary)
        expected = expected_flat_counts(EXPECTED_PRIMARY_COUNTS)
        add_check(checks, 'layers', 'PRIMARY_frozen_sample_program_counts_match', observed == expected, 'BLOCKING', observed, expected)
    if required_layer.issubset(extended.columns):
        observed = observed_sample_program_counts(extended)
        expected = expected_flat_counts(EXPECTED_EXTENDED_COUNTS)
        add_check(checks, 'layers', 'EXTENDED_frozen_sample_program_counts_match', observed == expected, 'BLOCKING', observed, expected)
    if 'cell_uid' in primary.columns and 'cell_uid' in extended.columns:
        primary_ids = set(primary['cell_uid'].astype(str))
        extended_ids = set(extended['cell_uid'].astype(str))
        add_check(checks, 'layers', 'PRIMARY_subset_of_EXTENDED', primary_ids.issubset(extended_ids), 'BLOCKING', len(primary_ids - extended_ids), 0)
    master_ids = set(master['cell_uid'].astype(str))
    for (layer_name, frame) in (('PRIMARY', primary), ('EXTENDED', extended)):
        if 'cell_uid' not in frame.columns:
            continue
        missing_ids = sorted(set(frame['cell_uid'].astype(str)) - master_ids)
        add_check(checks, 'join', f'{layer_name}_all_cells_found_in_cell master', not missing_ids, 'BLOCKING', missing_ids[:20], [])
    negatives: List[str] = []
    for gene in NEURON_IDENTITY_GENES:
        for (assignment, suffix) in (('exact', EXACT_SUFFIX),):
            values = pd.to_numeric(master[f'{gene}{suffix}'], errors='coerce')
            n_negative = int((values < 0).sum())
            if n_negative:
                negatives.append(f'{gene}:{assignment}:{n_negative}')
    add_check(checks, 'values', 'no_negative_coverage_aware_counts', not negatives, 'BLOCKING', negatives, [])

def prepare_master_features(master: pd.DataFrame) -> pd.DataFrame:
    columns = ['sample_id', 'cell_uid']
    for gene in NEURON_IDENTITY_GENES:
        columns.extend([f'{gene}{EXACT_SUFFIX}'])
    output = master[columns].copy()
    output['sample_id'] = output['sample_id'].astype(str)
    output['cell_uid'] = output['cell_uid'].astype(str)
    for gene in NEURON_IDENTITY_GENES:
        for suffix in (EXACT_SUFFIX,):
            column = f'{gene}{suffix}'
            output[column] = pd.to_numeric(output[column], errors='coerce')
    return output

def attach_features(layer: pd.DataFrame, master_features: pd.DataFrame, layer_name: str) -> pd.DataFrame:
    base = layer.copy()
    base['sample_id'] = base['sample_id'].astype(str)
    base['cell_uid'] = base['cell_uid'].astype(str)
    base['frozen_program_label'] = base['frozen_program_label'].astype(str)
    feature_only = master_features.drop(columns=['sample_id'])
    output = base.merge(feature_only, on='cell_uid', how='left', validate='one_to_one')
    if len(output) != len(base):
        raise RuntimeError(f'{layer_name}: row count changed after cell master feature join')
    return output

def summarize_profiles(layer: pd.DataFrame, layer_name: str, checks: List[Dict[str, object]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for sample_id in EXPECTED_SAMPLES:
        for program in FROZEN_PROGRAMS:
            current = layer.loc[layer['sample_id'].eq(sample_id) & layer['frozen_program_label'].eq(program)].copy()
            n_program_cells = int(len(current))
            for gene in NEURON_IDENTITY_GENES:
                for (assignment, suffix) in (('exact', EXACT_SUFFIX),):
                    values = pd.to_numeric(current[f'{gene}{suffix}'], errors='coerce')
                    valid = values.notna()
                    valid_values = values.loc[valid]
                    n_valid = int(valid.sum())
                    valid_fraction = float(n_valid / n_program_cells) if n_program_cells > 0 else np.nan
                    if n_valid > 0:
                        mean_count = float(valid_values.mean())
                        median_count = float(valid_values.median())
                        positive_fraction = float((valid_values > 0).mean())
                    else:
                        mean_count = np.nan
                        median_count = np.nan
                        positive_fraction = np.nan
                    rows.append({'analysis_layer': layer_name, 'sample_id': sample_id, 'animal_id_for_analysis': sample_id, 'frozen_program_label': program, 'gene': gene, 'assignment': assignment, 'n_program_cells': n_program_cells, 'n_valid_cells': n_valid, 'valid_cell_fraction': valid_fraction, 'mean_count_per_valid_cell': mean_count, 'log1p_mean_count_per_valid_cell': float(np.log1p(mean_count)) if np.isfinite(mean_count) and mean_count >= 0 else np.nan, 'median_count_per_valid_cell': median_count, 'positive_cell_fraction_among_valid': positive_fraction})
    return pd.DataFrame(rows)

def safe_cosine(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 1:
        return np.nan
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx <= EPS or ny <= EPS:
        return np.nan
    return float(np.dot(x, y) / (nx * ny))

def make_profile_matrix(summary: pd.DataFrame, layer_name: str, assignment: str, value_column: str, program: str) -> pd.DataFrame:
    subset = summary.loc[summary['analysis_layer'].eq(layer_name) & summary['assignment'].eq(assignment) & summary['frozen_program_label'].eq(program), ['sample_id', 'gene', value_column]].copy()
    matrix = subset.pivot(index='gene', columns='sample_id', values=value_column)
    return matrix.reindex(index=list(NEURON_IDENTITY_GENES), columns=list(EXPECTED_SAMPLES))

def calculate_leave_one_animal_centroid_similarity(summary: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for layer_name in ('PRIMARY',):
        for assignment in ('exact',):
            for (scale_name, value_column) in (('log1p_mean', 'log1p_mean_count_per_valid_cell'),):
                for program in FROZEN_PROGRAMS:
                    matrix = make_profile_matrix(summary, layer_name, assignment, value_column, program)
                    for held_out in EXPECTED_SAMPLES:
                        other_samples = [s for s in EXPECTED_SAMPLES if s != held_out]
                        held = matrix[held_out]
                        centroid = matrix[other_samples].mean(axis=1, skipna=True)
                        pair = pd.concat([held.rename('held'), centroid.rename('centroid')], axis=1).dropna()
                        x = pair['held'].to_numpy(dtype=float)
                        y = pair['centroid'].to_numpy(dtype=float)
                        cosine = safe_cosine(x, y)
                        n_cells = int(summary.loc[summary['analysis_layer'].eq(layer_name) & summary['sample_id'].eq(held_out) & summary['frozen_program_label'].eq(program), 'n_program_cells'].iloc[0])
                        rows.append({'analysis_layer': layer_name, 'assignment': assignment, 'scale': scale_name, 'frozen_program_label': program, 'held_out_sample': held_out, 'other_samples_in_centroid': ','.join(other_samples), 'n_cells_held_out_program': n_cells, 'n_genes_used': int(len(pair)), 'cosine_to_other3_centroid': cosine})
    return pd.DataFrame(rows)

def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    eligible_cell_master = args.cell_master_root if args.cell_master_root is not None else repo / 'data/ARC/frozen/eligible_cell_master'
    neuronal_programs = args.neuron_programs_root if args.neuron_programs_root is not None else repo / 'data/ARC/frozen/neuronal_programs'
    master = read_csv_flexible(resolve_general_master(eligible_cell_master))
    layers = normalize_neuron_programs_root(neuronal_programs)
    primary = read_csv_flexible(layers / 'neuron_cohorts' / PRIMARY_FILENAME)
    extended = read_csv_flexible(layers / 'neuron_cohorts' / EXTENDED_FILENAME)
    checks = []
    validate_inputs(master, primary, extended, checks)
    if any((c['status'] == 'FAIL' for c in checks)):
        raise ValueError([c for c in checks if c['status'] == 'FAIL'])
    joined = attach_features(primary, prepare_master_features(master), 'PRIMARY')
    profiles = summarize_profiles(joined, 'PRIMARY', checks)
    centroid = calculate_leave_one_animal_centroid_similarity(profiles)
    output_parent = args.output_parent if args.output_parent is not None else repo / 'results/animal_profiles'
    out = output_parent / timestamp_now()
    out.mkdir(parents=True, exist_ok=False)
    save_csv(profiles, out / 'PRIMARY_exact_gene_profiles.csv')
    save_csv(centroid, out / 'PRIMARY_log1p_cosine_to_other3_centroid.csv')
    print(centroid[['frozen_program_label', 'held_out_sample', 'cosine_to_other3_centroid']].to_string(index=False))
    print('Output:', out)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
