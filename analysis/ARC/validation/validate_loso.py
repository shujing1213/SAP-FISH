from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
import argparse
import hashlib
import json
import math
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import rankdata
PROJECT_ROOT_DEFAULT = Path(_sap_workspace)
EXPRESSION_MATRICES_DIR = Path(__file__).resolve().parents[3] / 'data/ARC/frozen/gene_expression_matrices'
NEURON_PROGRAMS_DIR = Path(__file__).resolve().parents[3] / 'data/ARC/frozen/neuronal_programs'
OUTPUT_PARENT_RELATIVE = Path('results/loso')
OUTPUT_STEP_NAME = _sap_value('OUTPUT_STEP_NAME')
EXPECTED_SAMPLES: Tuple[str, ...] = _sap_value('EXPECTED_SAMPLES')
FROZEN_PROGRAMS: Tuple[str, ...] = _sap_value('FROZEN_PROGRAMS')
NEURON_IDENTITY_GENES: Tuple[str, ...] = _sap_value('NEURON_IDENTITY_GENES')
EXPLICITLY_EXCLUDED_FROM_IDENTITY: Tuple[str, ...] = _sap_value('EXPLICITLY_EXCLUDED_FROM_IDENTITY')
FISH_MIN_OBSERVED_GENES = _sap_value('FISH_MIN_OBSERVED_GENES')
EPS = _sap_value('EPS')
STRICT_FILENAME = _sap_value('STRICT_FILENAME')
PRIMARY_FILENAME = _sap_value('PRIMARY_FILENAME')
EXACT_PERCENTILE_FILENAME = _sap_value('EXACT_PERCENTILE_FILENAME')
WITHIN_PERCENTILE_FILENAME = _sap_value('WITHIN_PERCENTILE_FILENAME')

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Leave-one-sample-out validation of frozen ARC five-program neuronal labels.')
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT_DEFAULT, help='Multi-sample consensus project root.')
    parser.add_argument('--expression-matrices-root', type=Path, default=None, help='Override frozen expression matrices root. May point directly to processed expression matrices.')
    parser.add_argument('--neuron-programs-root', type=Path, default=None, help='Override frozen neuronal programs root. May point directly to processed neuronal-program tables.')
    parser.add_argument('--output-parent', type=Path, default=None, help='Override output parent. A new timestamp directory is always made.')
    return parser.parse_args()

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
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig')

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def make_unique_timestamp_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    candidate = parent / stamp
    suffix = 1
    while candidate.exists():
        candidate = parent / f'{stamp}_{suffix:02d}'
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate

def normalize_expression_matrices_root(path: Path) -> Path:
    path = path.expanduser()
    root = path
    required = [root / 'panel21_scoring' / EXACT_PERCENTILE_FILENAME, root / 'panel21_scoring' / WITHIN_PERCENTILE_FILENAME]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete expression matrices root. Missing:\n' + '\n'.join(missing))
    return root

def normalize_neuron_programs_root(path: Path) -> Path:
    path = path.expanduser()
    root = path
    required = [root / 'neuron_cohorts' / STRICT_FILENAME, root / 'neuron_cohorts' / PRIMARY_FILENAME, root / 'analysis_summary' / 'run_summary.json']
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Incomplete neuronal programs root. Missing:\n' + '\n'.join(missing))
    return root

def add_check(checks: List[Dict[str, Any]], section: str, check_name: str, passed: bool, severity: str, observed: Any, expected: Any, note: str='') -> None:
    status = 'PASS' if passed else 'FAIL' if severity == 'BLOCKING' else 'WARN'
    checks.append({'section': section, 'check_name': check_name, 'status': status, 'severity': severity, 'observed': observed, 'expected': expected, 'note': note})

def validate_unique(frame: pd.DataFrame, column: str, name: str) -> None:
    if column not in frame.columns:
        raise KeyError(f'{name} lacks required column: {column}')
    duplicated = frame[column].astype(str).duplicated()
    if duplicated.any():
        examples = frame.loc[duplicated, column].astype(str).head(10).tolist()
        raise ValueError(f'{name} contains duplicated {column}: {examples}')

def cosine_from_raw_vectors(x: np.ndarray, y: np.ndarray) -> float:
    # Centered cosine on the pairwise-observed genes (equivalent to Pearson r).
    # Historical output column names retain 'cosine' for compatibility.
    observed = np.isfinite(x) & np.isfinite(y)
    if int(observed.sum()) < FISH_MIN_OBSERVED_GENES:
        return np.nan
    xv = x[observed].astype(float)
    yv = y[observed].astype(float)
    xv = xv - np.mean(xv)
    yv = yv - np.mean(yv)
    xnorm = float(np.linalg.norm(xv))
    ynorm = float(np.linalg.norm(yv))
    if xnorm < EPS or ynorm < EPS:
        return np.nan
    return float(np.dot(xv, yv) / (xnorm * ynorm))

def spearman_from_raw_vectors(x: np.ndarray, y: np.ndarray) -> float:
    observed = np.isfinite(x) & np.isfinite(y)
    if int(observed.sum()) < FISH_MIN_OBSERVED_GENES:
        return np.nan
    xv = x[observed].astype(float)
    yv = y[observed].astype(float)
    if float(np.std(xv)) < EPS or float(np.std(yv)) < EPS:
        return np.nan
    xr = rankdata(xv, method='average')
    yr = rankdata(yv, method='average')
    xr = xr - np.mean(xr)
    yr = yr - np.mean(yr)
    denom = float(np.linalg.norm(xr) * np.linalg.norm(yr))
    if denom < EPS:
        return np.nan
    return float(np.dot(xr, yr) / denom)

def observed_gene_count(vector: np.ndarray) -> int:
    return int(np.isfinite(vector).sum())

def score_cell_against_reference(vector: np.ndarray, reference: Mapping[str, np.ndarray], metric: str) -> Tuple[Optional[str], float, float, Dict[str, float]]:
    scorer = cosine_from_raw_vectors if metric == 'cosine' else spearman_from_raw_vectors
    scores: Dict[str, float] = {}
    for program in FROZEN_PROGRAMS:
        scores[program] = scorer(vector, reference[program])
    valid = [(program, score) for (program, score) in scores.items() if np.isfinite(score)]
    if not valid:
        return (None, np.nan, np.nan, scores)
    valid.sort(key=lambda item: (-item[1], FROZEN_PROGRAMS.index(item[0])))
    (top_program, top_score) = valid[0]
    second_score = valid[1][1] if len(valid) >= 2 else np.nan
    margin = float(top_score - second_score) if np.isfinite(second_score) else np.nan
    return (top_program, float(top_score), margin, scores)

def majority_vote(votes: Sequence[Optional[str]], exact_cosine_scores: Mapping[str, float], within_cosine_scores: Mapping[str, float]) -> Tuple[Optional[str], int, int, bool]:
    valid_votes = [vote for vote in votes if vote in FROZEN_PROGRAMS]
    if not valid_votes:
        return (None, 0, 0, False)
    counts = Counter(valid_votes)
    max_count = max(counts.values())
    tied = [program for program in FROZEN_PROGRAMS if counts.get(program, 0) == max_count]
    is_tie = len(tied) > 1
    if len(tied) == 1:
        winner = tied[0]
    else:

        def tie_score(program: str) -> float:
            values = [exact_cosine_scores.get(program, np.nan), within_cosine_scores.get(program, np.nan)]
            finite = [v for v in values if np.isfinite(v)]
            return float(np.mean(finite)) if finite else -np.inf
        winner = sorted(tied, key=lambda program: (-tie_score(program), FROZEN_PROGRAMS.index(program)))[0]
    return (winner, int(max_count), len(valid_votes), is_tie)

def prepare_percentile_matrix(path: Path, name: str) -> pd.DataFrame:
    frame = read_csv_flexible(path)
    validate_unique(frame, 'cell_uid', name)
    missing_genes = [gene for gene in NEURON_IDENTITY_GENES if gene not in frame.columns]
    if missing_genes:
        raise KeyError(f'{name} missing neuronal identity genes: {missing_genes}')
    keep = ['cell_uid', 'sample_id'] + list(NEURON_IDENTITY_GENES)
    output = frame[keep].copy()
    output['cell_uid'] = output['cell_uid'].astype(str)
    output['sample_id'] = output['sample_id'].astype(str)
    for gene in NEURON_IDENTITY_GENES:
        output[gene] = pd.to_numeric(output[gene], errors='coerce')
    return output

def attach_features(layer: pd.DataFrame, percentile: pd.DataFrame, prefix: str) -> pd.DataFrame:
    validate_unique(layer, 'cell_uid', 'layer')
    indexed = percentile.set_index('cell_uid')
    missing = [uid for uid in layer['cell_uid'].astype(str) if uid not in indexed.index]
    if missing:
        raise ValueError(f'{prefix} percentile matrix missing {len(missing)} layer cells: {missing[:10]}')
    aligned = indexed.loc[layer['cell_uid'].astype(str), list(NEURON_IDENTITY_GENES)].copy()
    aligned.index = layer.index
    aligned.columns = [f'{prefix}__{gene}' for gene in NEURON_IDENTITY_GENES]
    return pd.concat([layer.copy(), aligned], axis=1)

def build_sample_balanced_reference(strict_with_features: pd.DataFrame, held_out_sample: str, prefix: str) -> Tuple[Dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    training = strict_with_features.loc[~strict_with_features['sample_id'].astype(str).eq(held_out_sample)].copy()
    feature_columns = [f'{prefix}__{gene}' for gene in NEURON_IDENTITY_GENES]
    reference: Dict[str, np.ndarray] = {}
    profile_rows: List[Dict[str, Any]] = []
    count_rows: List[Dict[str, Any]] = []
    for program in FROZEN_PROGRAMS:
        sample_centroids: List[np.ndarray] = []
        program_training = training.loc[training['frozen_program_label'].astype(str).eq(program)]
        for sample in EXPECTED_SAMPLES:
            if sample == held_out_sample:
                continue
            current = program_training.loc[program_training['sample_id'].astype(str).eq(sample)]
            count_rows.append({'held_out_sample': held_out_sample, 'feature_space': prefix, 'program': program, 'training_sample': sample, 'n_strict_training_cells': int(len(current))})
            if current.empty:
                continue
            matrix = current[feature_columns].to_numpy(dtype=float)
            centroid = np.nanmean(matrix, axis=0)
            sample_centroids.append(centroid)
            for (gene_index, gene) in enumerate(NEURON_IDENTITY_GENES):
                profile_rows.append({'held_out_sample': held_out_sample, 'feature_space': prefix, 'program': program, 'training_sample': sample, 'profile_level': 'sample_centroid', 'gene': gene, 'value': float(centroid[gene_index]) if np.isfinite(centroid[gene_index]) else np.nan})
        if not sample_centroids:
            raise RuntimeError(f'No training sample contributes STRICT cells for {program} when holding out {held_out_sample}.')
        stacked = np.vstack(sample_centroids)
        final_centroid = np.nanmean(stacked, axis=0)
        reference[program] = final_centroid
        for (gene_index, gene) in enumerate(NEURON_IDENTITY_GENES):
            profile_rows.append({'held_out_sample': held_out_sample, 'feature_space': prefix, 'program': program, 'training_sample': 'EQUAL_WEIGHT_MEAN', 'profile_level': 'LOSO_reference', 'gene': gene, 'value': float(final_centroid[gene_index]) if np.isfinite(final_centroid[gene_index]) else np.nan})
    return (reference, pd.DataFrame(profile_rows), pd.DataFrame(count_rows))

def predict_layer_for_fold(layer_name: str, held_out_sample: str, target_with_features: pd.DataFrame, exact_reference: Mapping[str, np.ndarray], within_reference: Mapping[str, np.ndarray]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target = target_with_features.loc[target_with_features['sample_id'].astype(str).eq(held_out_sample)].copy()
    exact_columns = [f'exact__{gene}' for gene in NEURON_IDENTITY_GENES]
    within_columns = [f'within1px__{gene}' for gene in NEURON_IDENTITY_GENES]
    prediction_rows: List[Dict[str, Any]] = []
    score_rows: List[Dict[str, Any]] = []
    for (_, row) in target.iterrows():
        exact_vector = row[exact_columns].to_numpy(dtype=float)
        within_vector = row[within_columns].to_numpy(dtype=float)
        (ec_program, ec_score, ec_margin, ec_scores) = score_cell_against_reference(exact_vector, exact_reference, 'cosine')
        (es_program, es_score, es_margin, es_scores) = score_cell_against_reference(exact_vector, exact_reference, 'spearman')
        (wc_program, wc_score, wc_margin, wc_scores) = score_cell_against_reference(within_vector, within_reference, 'cosine')
        (ws_program, ws_score, ws_margin, ws_scores) = score_cell_against_reference(within_vector, within_reference, 'spearman')
        votes = [ec_program, es_program, wc_program, ws_program]
        (majority_program, majority_count, valid_vote_count, vote_tie) = majority_vote(votes, ec_scores, wc_scores)
        exact_within_cosine_agree = ec_program is not None and wc_program is not None and (ec_program == wc_program)
        conservative_assigned = majority_program is not None and majority_count >= 3 and exact_within_cosine_agree and (majority_program == ec_program)
        conservative_prediction = majority_program if conservative_assigned else 'UNASSIGNED'
        frozen_label = str(row['frozen_program_label'])
        forced_prediction = majority_program if majority_program is not None else 'UNASSIGNED'
        mean_cosine = np.nanmean([ec_score, wc_score]) if np.isfinite(ec_score) or np.isfinite(wc_score) else np.nan
        min_cosine_margin = np.nanmin([ec_margin, wc_margin]) if np.isfinite(ec_margin) or np.isfinite(wc_margin) else np.nan
        prediction_rows.append({'analysis_layer': layer_name, 'held_out_sample': held_out_sample, 'cell_uid': str(row['cell_uid']), 'sample_id': str(row['sample_id']), 'animal_id': str(row.get('animal_id', '')), 'frozen_program_label': frozen_label, 'exact_observed_genes': observed_gene_count(exact_vector), 'within1px_observed_genes': observed_gene_count(within_vector), 'exact_cosine_program': ec_program, 'exact_cosine_top_score': ec_score, 'exact_cosine_margin': ec_margin, 'exact_spearman_program': es_program, 'exact_spearman_top_score': es_score, 'exact_spearman_margin': es_margin, 'within1px_cosine_program': wc_program, 'within1px_cosine_top_score': wc_score, 'within1px_cosine_margin': wc_margin, 'within1px_spearman_program': ws_program, 'within1px_spearman_top_score': ws_score, 'within1px_spearman_margin': ws_margin, 'exact_within1px_cosine_agree': bool(exact_within_cosine_agree), 'valid_vote_count': int(valid_vote_count), 'majority_vote_count': int(majority_count), 'vote_tie_before_cosine_tiebreak': bool(vote_tie), 'forced_top1_prediction': forced_prediction, 'forced_top1_correct': bool(forced_prediction == frozen_label), 'conservative_prediction': conservative_prediction, 'conservative_assigned': bool(conservative_assigned), 'conservative_correct': bool(conservative_assigned and conservative_prediction == frozen_label), 'mean_exact_within_cosine_top_score': mean_cosine, 'minimum_exact_within_cosine_margin': min_cosine_margin})
        for program in FROZEN_PROGRAMS:
            score_rows.append({'analysis_layer': layer_name, 'held_out_sample': held_out_sample, 'cell_uid': str(row['cell_uid']), 'frozen_program_label': frozen_label, 'candidate_program': program, 'exact_cosine': ec_scores.get(program, np.nan), 'exact_spearman': es_scores.get(program, np.nan), 'within1px_cosine': wc_scores.get(program, np.nan), 'within1px_spearman': ws_scores.get(program, np.nan)})
    return (pd.DataFrame(prediction_rows), pd.DataFrame(score_rows))

def safe_fraction(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else np.nan

def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    group_columns = ['analysis_layer', 'held_out_sample']
    for ((layer, held_out), frame) in predictions.groupby(group_columns, sort=False):
        n_total = len(frame)
        evaluable = frame['forced_top1_prediction'].astype(str).ne('UNASSIGNED')
        assigned = frame['conservative_assigned'].astype(bool)
        forced_correct = frame['forced_top1_correct'].astype(bool)
        conservative_correct = frame['conservative_correct'].astype(bool)
        program_recalls: List[float] = []
        for program in FROZEN_PROGRAMS:
            subset = frame.loc[frame['frozen_program_label'].astype(str).eq(program)]
            if len(subset) == 0:
                continue
            program_recalls.append(safe_fraction(int(subset['conservative_correct'].astype(bool).sum()), len(subset)))
        rows.append({'analysis_layer': layer, 'held_out_sample': held_out, 'n_cells': int(n_total), 'n_forced_top1_evaluable': int(evaluable.sum()), 'forced_top1_accuracy': safe_fraction(int((forced_correct & evaluable).sum()), int(evaluable.sum())), 'n_conservative_assigned': int(assigned.sum()), 'conservative_coverage': safe_fraction(int(assigned.sum()), n_total), 'conservative_accuracy_among_assigned': safe_fraction(int(conservative_correct.sum()), int(assigned.sum())), 'conservative_overall_recall': safe_fraction(int(conservative_correct.sum()), n_total), 'macro_program_overall_recall': float(np.mean(program_recalls)) if program_recalls else np.nan, 'exact_within1px_cosine_agreement_fraction': safe_fraction(int(frame['exact_within1px_cosine_agree'].astype(bool).sum()), n_total)})
    return pd.DataFrame(rows)

def summarize_by_program(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ((layer, held_out, program), frame) in predictions.groupby(['analysis_layer', 'held_out_sample', 'frozen_program_label'], sort=False):
        n_total = len(frame)
        assigned = frame['conservative_assigned'].astype(bool)
        conservative_correct = frame['conservative_correct'].astype(bool)
        forced_evaluable = frame['forced_top1_prediction'].astype(str).ne('UNASSIGNED')
        rows.append({'analysis_layer': layer, 'held_out_sample': held_out, 'program': program, 'n_cells': int(n_total), 'n_conservative_assigned': int(assigned.sum()), 'conservative_coverage': safe_fraction(int(assigned.sum()), n_total), 'conservative_accuracy_among_assigned': safe_fraction(int(conservative_correct.sum()), int(assigned.sum())), 'conservative_overall_recall': safe_fraction(int(conservative_correct.sum()), n_total), 'forced_top1_accuracy': safe_fraction(int((frame['forced_top1_correct'].astype(bool) & forced_evaluable).sum()), int(forced_evaluable.sum()))})
    return pd.DataFrame(rows)

def build_confusion_matrix(frame: pd.DataFrame, prediction_column: str, include_unassigned: bool) -> pd.DataFrame:
    columns = list(FROZEN_PROGRAMS)
    if include_unassigned:
        columns.append('UNASSIGNED')
    matrix = pd.DataFrame(0, index=list(FROZEN_PROGRAMS), columns=columns, dtype=int)
    for (_, row) in frame.iterrows():
        true = str(row['frozen_program_label'])
        pred = str(row[prediction_column])
        if true not in matrix.index:
            continue
        if pred not in matrix.columns:
            pred = 'UNASSIGNED' if include_unassigned else pred
        if pred in matrix.columns:
            matrix.loc[true, pred] += 1
    matrix.index.name = 'frozen_program_label'
    return matrix

def main() -> int:
    args = parse_args()
    project_root = args.project_root.expanduser()
    expression_matrices_root = normalize_expression_matrices_root(args.expression_matrices_root if args.expression_matrices_root is not None else project_root / EXPRESSION_MATRICES_DIR)
    neuron_programs_root = normalize_neuron_programs_root(args.neuron_programs_root if args.neuron_programs_root is not None else project_root / NEURON_PROGRAMS_DIR)
    output_parent = args.output_parent.expanduser() if args.output_parent is not None else project_root / OUTPUT_PARENT_RELATIVE
    timestamp_root = make_unique_timestamp_dir(output_parent)
    output_root = timestamp_root / OUTPUT_STEP_NAME
    validation_dir = output_root / 'validation'
    prediction_dir = output_root / 'predictions'
    summary_dir = output_root / 'summaries'
    confusion_dir = output_root / 'confusion_matrices'
    reference_dir = output_root / 'reference_profiles'
    report_dir = output_root / 'reports'
    for directory in (validation_dir, prediction_dir, summary_dir, confusion_dir, reference_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []
    try:
        input_paths = {'neuronal_programs_strict': neuron_programs_root / 'neuron_cohorts' / STRICT_FILENAME, 'neuronal_programs_primary': neuron_programs_root / 'neuron_cohorts' / PRIMARY_FILENAME, 'neuronal_programs_summary': neuron_programs_root / 'analysis_summary' / 'run_summary.json', 'gene_expression_matrices_exact_percentile': expression_matrices_root / 'panel21_scoring' / EXACT_PERCENTILE_FILENAME, 'gene_expression_matrices_within1px_percentile': expression_matrices_root / 'panel21_scoring' / WITHIN_PERCENTILE_FILENAME}
        manifest_rows: List[Dict[str, Any]] = []
        for (name, path) in input_paths.items():
            exists = path.is_file()
            add_check(checks, 'input', f'{name}_exists', exists, 'BLOCKING', exists, True)
            manifest_rows.append({'input_name': name, 'path': str(path), 'exists': exists, 'size_bytes': path.stat().st_size if exists else np.nan, 'sha256': file_sha256(path) if exists else ''})
        save_csv(pd.DataFrame(manifest_rows), validation_dir / 'input_manifest.csv')
        if not all((row['exists'] for row in manifest_rows)):
            raise FileNotFoundError('Required frozen inputs are missing; see input_manifest.csv')
        neuronal_programs_summary = json.loads(input_paths['neuronal_programs_summary'].read_text(encoding='utf-8'))
        upstream_status = str(neuronal_programs_summary.get('status', ''))
        add_check(checks, 'upstream', 'neuronal_programs_status_acceptable', upstream_status in {'PASS', 'PASS_WITH_WARNINGS'}, 'BLOCKING', upstream_status, 'PASS or PASS_WITH_WARNINGS')
        strict = read_csv_flexible(input_paths['neuronal_programs_strict'])
        primary = read_csv_flexible(input_paths['neuronal_programs_primary'])
        exact_pct = prepare_percentile_matrix(input_paths['gene_expression_matrices_exact_percentile'], 'exact_percentile')
        within_pct = prepare_percentile_matrix(input_paths['gene_expression_matrices_within1px_percentile'], 'within1px_percentile')
        for (name, frame) in (('STRICT', strict), ('PRIMARY', primary)):
            validate_unique(frame, 'cell_uid', name)
            required_columns = {'cell_uid', 'sample_id', 'frozen_program_label'}
            missing_columns = sorted(required_columns - set(frame.columns))
            if missing_columns:
                raise KeyError(f'{name} missing required columns: {missing_columns}')
            frame['cell_uid'] = frame['cell_uid'].astype(str)
            frame['sample_id'] = frame['sample_id'].astype(str)
            frame['frozen_program_label'] = frame['frozen_program_label'].astype(str)
            observed_samples = tuple(sorted(frame['sample_id'].unique()))
            add_check(checks, 'frozen_layers', f'{name}_contains_expected_samples', set(observed_samples) == set(EXPECTED_SAMPLES), 'BLOCKING', observed_samples, EXPECTED_SAMPLES)
            observed_programs = tuple(sorted(frame['frozen_program_label'].unique()))
            add_check(checks, 'frozen_layers', f'{name}_contains_five_frozen_programs', set(observed_programs) == set(FROZEN_PROGRAMS), 'BLOCKING', observed_programs, FROZEN_PROGRAMS)
        strict_uids = set(strict['cell_uid'])
        primary_uids = set(primary['cell_uid'])
        add_check(checks, 'frozen_layers', 'STRICT_subset_of_PRIMARY', strict_uids.issubset(primary_uids), 'BLOCKING', len(strict_uids & primary_uids), len(strict_uids))
        add_check(checks, 'feature_policy', 'identity_gene_count_is_14', len(NEURON_IDENTITY_GENES) == 14, 'BLOCKING', len(NEURON_IDENTITY_GENES), 14)
        accidental_excluded = sorted(set(NEURON_IDENTITY_GENES) & set(EXPLICITLY_EXCLUDED_FROM_IDENTITY))
        add_check(checks, 'feature_policy', 'no_excluded_gene_used_for_identity', not accidental_excluded, 'BLOCKING', accidental_excluded, [])
        if 'animal_id' in primary.columns:
            sample_animal_counts = primary.groupby('sample_id')['animal_id'].nunique(dropna=False).to_dict()
            one_animal_per_sample = all((int(value) == 1 for value in sample_animal_counts.values()))
            add_check(checks, 'metadata', 'one_animal_id_per_sample_in_PRIMARY', one_animal_per_sample, 'WARNING', sample_animal_counts, '1 animal_id per sample', 'LOSO split remains by sample_id. Confirm biological independence before manuscript inference.')
        strict_f = attach_features(strict, exact_pct, 'exact')
        strict_f = attach_features(strict_f, within_pct, 'within1px')
        primary_f = attach_features(primary, exact_pct, 'exact')
        primary_f = attach_features(primary_f, within_pct, 'within1px')
        all_prediction_frames: List[pd.DataFrame] = []
        all_score_frames: List[pd.DataFrame] = []
        all_reference_profiles: List[pd.DataFrame] = []
        all_training_counts: List[pd.DataFrame] = []
        for held_out in EXPECTED_SAMPLES:
            (exact_reference, exact_profiles, exact_counts) = build_sample_balanced_reference(strict_f, held_out, 'exact')
            (within_reference, within_profiles, within_counts) = build_sample_balanced_reference(strict_f, held_out, 'within1px')
            all_reference_profiles.extend([exact_profiles, within_profiles])
            all_training_counts.extend([exact_counts, within_counts])
            for program in FROZEN_PROGRAMS:
                exact_program_counts = exact_counts.loc[exact_counts['program'].astype(str).eq(program), 'n_strict_training_cells']
                n_training_samples_with_cells = int((exact_program_counts > 0).sum())
                add_check(checks, 'LOSO_reference', f'{held_out}_{program}_training_samples_present', n_training_samples_with_cells >= 2, 'BLOCKING', n_training_samples_with_cells, '>=2 non-held-out samples')
            (pred, scores) = predict_layer_for_fold('PRIMARY', held_out, primary_f, exact_reference, within_reference)
            all_prediction_frames.append(pred)
            all_score_frames.append(scores)
        predictions = pd.concat(all_prediction_frames, ignore_index=True)
        all_scores = pd.concat(all_score_frames, ignore_index=True)
        reference_profiles = pd.concat(all_reference_profiles, ignore_index=True)
        training_counts = pd.concat(all_training_counts, ignore_index=True)
        save_csv(predictions, prediction_dir / 'LOSO_cell_predictions.csv')
        save_csv(all_scores, prediction_dir / 'LOSO_all_program_similarity_scores.csv')
        save_csv(reference_profiles, reference_dir / 'LOSO_reference_profiles_long.csv')
        save_csv(training_counts, reference_dir / 'LOSO_STRICT_training_cell_counts.csv')
        summary = summarize_predictions(predictions)
        program_summary = summarize_by_program(predictions)
        save_csv(summary, summary_dir / 'LOSO_summary_by_layer_and_heldout_sample.csv')
        save_csv(program_summary, summary_dir / 'LOSO_program_metrics_by_layer_and_heldout_sample.csv')
        pooled_rows: List[Dict[str, Any]] = []
        for layer in ('PRIMARY',):
            current = predictions.loc[predictions['analysis_layer'].astype(str).eq(layer)]
            assigned = current['conservative_assigned'].astype(bool)
            correct = current['conservative_correct'].astype(bool)
            forced_eval = current['forced_top1_prediction'].astype(str).ne('UNASSIGNED')
            pooled_rows.append({'analysis_layer': layer, 'n_cells': int(len(current)), 'n_conservative_assigned': int(assigned.sum()), 'conservative_coverage': safe_fraction(int(assigned.sum()), len(current)), 'conservative_accuracy_among_assigned': safe_fraction(int(correct.sum()), int(assigned.sum())), 'conservative_overall_recall': safe_fraction(int(correct.sum()), len(current)), 'forced_top1_accuracy': safe_fraction(int((current['forced_top1_correct'].astype(bool) & forced_eval).sum()), int(forced_eval.sum()))})
        pooled_summary = pd.DataFrame(pooled_rows)
        save_csv(pooled_summary, summary_dir / 'LOSO_pooled_descriptive_summary.csv')
        for layer in ('PRIMARY',):
            layer_predictions = predictions.loc[predictions['analysis_layer'].astype(str).eq(layer)]
            for held_out in EXPECTED_SAMPLES:
                fold = layer_predictions.loc[layer_predictions['held_out_sample'].astype(str).eq(held_out)]
                matrix = build_confusion_matrix(fold, 'conservative_prediction', include_unassigned=True)
                save_csv(matrix.reset_index(), confusion_dir / f'{layer}_{held_out}_conservative_confusion_matrix.csv')
            pooled_matrix = build_confusion_matrix(layer_predictions, 'conservative_prediction', include_unassigned=True)
            save_csv(pooled_matrix.reset_index(), confusion_dir / f'{layer}_ALL_FOLDS_conservative_confusion_matrix.csv')
        primary_summary = summary.loc[summary['analysis_layer'].astype(str).eq('PRIMARY')]
        predicted_primary_uids = set(predictions.loc[predictions['analysis_layer'].astype(str).eq('PRIMARY'), 'cell_uid'].astype(str))
        add_check(checks, 'preservation', 'PRIMARY_all_cells_predicted_exactly_once', predicted_primary_uids == primary_uids and len(predictions.loc[predictions['analysis_layer'].eq('PRIMARY')]) == len(primary), 'BLOCKING', len(predicted_primary_uids), len(primary_uids))
        checks_frame = pd.DataFrame(checks)
        blocking_failures = int((checks_frame['severity'].astype(str).eq('BLOCKING') & checks_frame['status'].astype(str).eq('FAIL')).sum())
        warning_count = int(checks_frame['status'].astype(str).eq('WARN').sum())
        status = 'FAIL' if blocking_failures else 'PASS_WITH_WARNINGS' if warning_count else 'PASS'
        save_csv(checks_frame, validation_dir / 'LOSO_validation_checks.csv')
        summary_json = {'status': status, 'blocking_failures': blocking_failures, 'warning_count': warning_count, 'expression_matrices_root': str(expression_matrices_root), 'neuron_programs_root': str(neuron_programs_root), 'output_root': str(output_root), 'samples': list(EXPECTED_SAMPLES), 'programs': list(FROZEN_PROGRAMS), 'identity_genes': list(NEURON_IDENTITY_GENES), 'training_layer': 'STRICT', 'formal_validation_layer': 'PRIMARY', 'n_STRICT': int(len(strict)), 'n_PRIMARY': int(len(primary)), 'primary_fold_summary': primary_summary.to_dict(orient='records'), 'pooled_descriptive_summary': pooled_summary.to_dict(orient='records'), 'important_boundary': 'LOSO agreement compares held-out predictions with frozen labels; it is not an external biological ground truth. Cosine output fields use centered cosine similarity (Pearson correlation).'}
        (report_dir / 'run_summary.json').write_text(json.dumps(summary_json, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        print('=' * 78)
        print('ARC multi-sample LOSO neuronal-program validation')
        print(f'STATUS: {status}')
        print(f'Output: {output_root}')
        print(f'STRICT training cells: {len(strict)}')
        print(f'PRIMARY formal validation cells: {len(primary)}')
        print('\nPRIMARY fold summary:')
        display_columns = ['held_out_sample', 'n_cells', 'conservative_coverage', 'conservative_accuracy_among_assigned', 'conservative_overall_recall', 'forced_top1_accuracy']
        print(primary_summary[display_columns].to_string(index=False))
        print('=' * 78)
        return 0 if blocking_failures == 0 else 2
    except Exception as exc:
        traceback_text = traceback.format_exc()
        (report_dir / 'ERROR.txt').write_text(traceback_text, encoding='utf-8')
        partial_checks = pd.DataFrame(checks)
        if not partial_checks.empty:
            save_csv(partial_checks, validation_dir / 'LOSO_validation_checks_partial.csv')
        error_summary = {'status': 'FAIL', 'error': repr(exc), 'traceback_file': str(report_dir / 'ERROR.txt'), 'output_root': str(output_root)}
        (report_dir / 'run_summary.json').write_text(json.dumps(error_summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(traceback_text, file=sys.stderr)
        return 2
if __name__ == '__main__':
    raise SystemExit(main())
