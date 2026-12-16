from pathlib import Path
import pandas as pd

def load_sms_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f'Dataset tidak ditemukan di lokasi: {path}')
        
    df = pd.read_csv(
        path,
        sep='\t',          
        header=None,       
        names=['label', 'text'], 
        encoding='utf-8',
    )
    
    expected_labels = {'ham', 'spam'}
    actual_labels = set(df['label'].unique())
    if not actual_labels.issubset(expected_labels):
        raise ValueError(f'Terdapat label aneh di data Anda: {actual_labels}')
        
    return df
