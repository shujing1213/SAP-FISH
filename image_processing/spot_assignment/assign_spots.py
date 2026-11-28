from typing import Sequence
import numpy as np
import pandas as pd

def reassign_spots_to_mask(spots: pd.DataFrame, mask: np.ndarray, genes: Sequence[str], cell_labels: Sequence[int]) -> pd.DataFrame:
    y = np.rint(spots['y'].to_numpy()).astype(int)
    x = np.rint(spots['x'].to_numpy()).astype(int)
    if (y < 0).any() or (y >= mask.shape[0]).any() or (x < 0).any() or (x >= mask.shape[1]).any():
        raise ValueError('Spot coordinates fall outside the mask image.')
    assigned_label = mask[y, x].astype(int)
    tmp = pd.DataFrame({'cell_label': assigned_label, 'gene': spots['gene'].astype(str).to_numpy()})
    tmp = tmp[tmp['cell_label'] > 0]
    table = tmp.groupby(['cell_label', 'gene']).size().unstack(fill_value=0).reindex(index=cell_labels, columns=genes, fill_value=0)
    table.index.name = 'cell_label'
    return table.reset_index()
