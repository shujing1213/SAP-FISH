import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]

def main():
    cfg = json.loads((ROOT / 'configs/matrix_inputs.json').read_text(encoding='utf-8'))['feeding']
    folder = ROOT / cfg['directory']
    cells = pd.read_csv(folder / 'Fig6D_02_candidate_cell_expression_states.csv')
    if cells.duplicated(['gene', 'sample_id', 'sample_cell_id']).any():
        raise ValueError('Duplicate gene/sample/cell')
    if set(cells.gene) != {'Baiap2', 'Vgf'}:
        raise ValueError('Incorrect gene set')
    samples = cells[['sample_id', 'condition']].drop_duplicates()
    expected = {'FASTED_REP1', 'FASTED_REP2', 'FASTED_REP3', 'REFED_REP2', 'REFED_REP3', 'REFED_REP4'}
    if set(samples.sample_id) != expected or samples.condition.value_counts().to_dict() != {'Fasted': 3, 'Refed': 3}:
        raise ValueError('Corrected six-animal identity mismatch')
    print(json.dumps({'gene_cell_rows': len(cells), 'animals': samples.to_dict('records'), 'statistical_unit': 'animal', 'tests': 'Welch and Holm retained in feeding_statistics.py', 'statistics_recomputed': False}, indent=2))
if __name__ == '__main__':
    main()
