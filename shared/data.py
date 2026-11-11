"""Shared data code for both projects (CISC 839 + CISC 834)."""
import ast
import pandas as pd
import numpy as np
import wfdb

INFERIOR = {'IMI', 'ILMI', 'IPMI', 'IPLMI'}
ANTERIOR = {'AMI', 'ASMI', 'ALMI'}
CLASS_NAMES = ['normal', 'inferior_mi', 'anterior_mi']   # label 0, 1, 2


def label_of(codes):
    """scp_codes dict -> 0 normal, 1 inferior MI, 2 anterior MI, or None (drop)."""
    sure = {c for c, p in codes.items() if p == 100}
   
    if sure & INFERIOR and sure & ANTERIOR:
        return None
    elif sure & INFERIOR:
        return 1
    elif sure & ANTERIOR:
        return 2
    elif 'NORM' in sure:
        return 0    
    else:
        return None


def load_metadata(data_dir):
    """Read ptbxl_database.csv and keep only ECGs with one of our 3 labels."""
    df = pd.read_csv(f'{data_dir}/ptbxl_database.csv', index_col='ecg_id')
    df['scp_codes'] = df['scp_codes'].apply(ast.literal_eval)
    df['label'] = df['scp_codes'].apply(label_of)
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    return df


def split(df):
    """Official PTB-XL split: folds 1-8 train, 9 validation, 10 test."""
    return df[df.strat_fold <= 8], df[df.strat_fold == 9], df[df.strat_fold == 10]


def load_signals(df, data_dir):
    """Load 100 Hz signals for every row of df -> X (N, 12, 1000), y (N,)."""
    X = []
    for path in df['filename_lr']:
        signal, _ = wfdb.rdsamp(f'{data_dir}/{path}')
       
        X.append(signal.T)  # Transpose to get shape (12, 1000)
    X = np.array(X, dtype=np.float32)
    y = df['label'].values 
    return X, y