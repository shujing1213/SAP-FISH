import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.feature import blob_log
BACKGROUND_SIGMA = 8

def normalize_for_spot_detection(img: np.ndarray) -> np.ndarray:
    """
    用 rolling-background 思路扣除低频背景，再做 percentile normalization。
    返回 0-1 图像，供 blob_log 使用。
    """
    img = img.astype(np.float32)
    bg = gaussian_filter(img, sigma=BACKGROUND_SIGMA)
    img = img - bg
    img[img < 0] = 0
    lo, hi = np.percentile(img, (1, 99.8))
    return np.clip((img - lo) / (hi - lo + 1e-08), 0, 1)

def detect_spots(img: np.ndarray, params: pd.Series) -> pd.DataFrame:
    norm = normalize_for_spot_detection(img)
    blobs = blob_log(norm, min_sigma=float(params['min_sigma']), max_sigma=float(params['max_sigma']), num_sigma=int(params['num_sigma']), threshold=float(params['threshold_rel']))
    if blobs.size == 0:
        return pd.DataFrame(columns=['y', 'x', 'sigma', 'intensity'])
    spots = pd.DataFrame(blobs, columns=['y', 'x', 'sigma'])
    yy = np.clip(np.round(spots['y']).astype(int), 0, img.shape[0] - 1)
    xx = np.clip(np.round(spots['x']).astype(int), 0, img.shape[1] - 1)
    spots['intensity'] = norm[yy, xx]
    return spots.reset_index(drop=True)
