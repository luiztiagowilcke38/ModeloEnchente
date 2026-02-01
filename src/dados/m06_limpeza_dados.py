"""
Módulo 06: Limpeza de Dados
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os
from scipy import stats

def detectar_outliers_iqr(serie: pd.Series, k: float = 3.0) -> pd.Series:
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (serie < q1 - k * iqr) | (serie > q3 + k * iqr)

def preencher_falhas(df: pd.DataFrame, coluna: str, metodo: str = 'interpolacao') -> pd.Series:
    serie = df[coluna].copy()
    if metodo == 'interpolacao':
        return serie.interpolate(method='linear', limit=5)
    elif metodo == 'media_movel':
        return serie.fillna(serie.rolling(7, min_periods=1, center=True).mean())
    return serie.fillna(serie.median())

def limpar_dados(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'dados/processados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 06: LIMPEZA DE DADOS")
    print("=" * 60)
    
    arquivos = ['vazoes_historicas.csv', 'precipitacao_diaria.csv', 'dados_meteorologicos.csv']
    
    for arq in arquivos:
        caminho = os.path.join(diretorio_entrada, arq)
        if os.path.exists(caminho):
            df = pd.read_csv(caminho)
            n_original = len(df)
            
            for col in df.select_dtypes(include=[np.number]).columns:
                outliers = detectar_outliers_iqr(df[col])
                df.loc[outliers, col] = np.nan
                df[col] = preencher_falhas(df, col)
            
            df.to_csv(os.path.join(diretorio_saida, arq.replace('.csv', '_limpo.csv')), index=False)
            print(f"[OK] {arq}: {n_original} registros processados")
    
    return {'status': 'concluido'}

if __name__ == "__main__":
    limpar_dados()
