"""
Módulo 07: Feature Engineering Hidrológico
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

def criar_features_temporais(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['data'] = pd.to_datetime(df['data'])
    df['ano'] = df['data'].dt.year
    df['mes'] = df['data'].dt.month
    df['dia_ano'] = df['data'].dt.dayofyear
    df['dia_semana'] = df['data'].dt.dayofweek
    df['trimestre'] = df['data'].dt.quarter
    df['estacao'] = df['mes'].map({12: 'Verão', 1: 'Verão', 2: 'Verão', 3: 'Outono', 
                                    4: 'Outono', 5: 'Outono', 6: 'Inverno', 7: 'Inverno',
                                    8: 'Inverno', 9: 'Primavera', 10: 'Primavera', 11: 'Primavera'})
    return df

def criar_lags(df: pd.DataFrame, coluna: str, lags: list) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f'{coluna}_lag{lag}'] = df.groupby('estado')[coluna].shift(lag)
    return df

def criar_medias_moveis(df: pd.DataFrame, coluna: str, janelas: list) -> pd.DataFrame:
    df = df.copy()
    for j in janelas:
        df[f'{coluna}_mm{j}'] = df.groupby('estado')[coluna].transform(lambda x: x.rolling(j, min_periods=1).mean())
    return df

def feature_engineering(diretorio_entrada: str = 'dados/processados', diretorio_saida: str = 'dados/processados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 07: FEATURE ENGINEERING")
    print("=" * 60)
    
    arquivo = os.path.join(diretorio_entrada, 'vazoes_historicas_limpo.csv')
    if not os.path.exists(arquivo):
        arquivo = os.path.join('dados/brutos', 'vazoes_historicas.csv')
    
    df = pd.read_csv(arquivo)
    df = criar_features_temporais(df)
    df = criar_lags(df, 'vazao_m3s', [1, 2, 3, 7, 14, 30])
    df = criar_medias_moveis(df, 'vazao_m3s', [7, 14, 30, 90])
    
    # Features derivadas
    df['vazao_diff'] = df.groupby('estado')['vazao_m3s'].diff()
    df['vazao_pct_change'] = df.groupby('estado')['vazao_m3s'].pct_change()
    df['vazao_log'] = np.log1p(df['vazao_m3s'])
    
    df.to_csv(os.path.join(diretorio_saida, 'dados_features.csv'), index=False)
    print(f"Features criadas: {len(df.columns)} colunas")
    return {'features': df}

if __name__ == "__main__":
    feature_engineering()
