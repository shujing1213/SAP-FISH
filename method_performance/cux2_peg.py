from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu

def formal_comparison(frame):
    count=pd.to_numeric(frame['assigned_spot_count'],errors='raise')
    positive=frame.loc[count.gt(0)]
    x=positive.loc[positive.PEG35000_percent.eq(5),'assigned_spot_count']
    y=positive.loc[positive.PEG35000_percent.eq(0),'assigned_spot_count']
    return len(x),len(y),mannwhitneyu(x,y,alternative='two-sided')

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    d=pd.read_csv(root/'data/Cux2_PEG/summaries/CUX2_PEG_nucleus_level_summary.csv')
    print(formal_comparison(d))
