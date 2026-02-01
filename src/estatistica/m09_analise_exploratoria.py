"""
Módulo 09: Análise Exploratória de Dados
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

def estatisticas_descritivas(df: pd.DataFrame, coluna: str) -> dict:
    return {
        'media': df[coluna].mean(),
        'mediana': df[coluna].median(),
        'desvio_padrao': df[coluna].std(),
        'variancia': df[coluna].var(),
        'minimo': df[coluna].min(),
        'maximo': df[coluna].max(),
        'assimetria': stats.skew(df[coluna].dropna()),
        'curtose': stats.kurtosis(df[coluna].dropna()),
        'coef_variacao': df[coluna].std() / df[coluna].mean() * 100,
        'q25': df[coluna].quantile(0.25),
        'q75': df[coluna].quantile(0.75),
        'q95': df[coluna].quantile(0.95),
        'q99': df[coluna].quantile(0.99)
    }

def analise_sazonalidade(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['data'] = pd.to_datetime(df['data'])
    df['mes'] = df['data'].dt.month
    return df.groupby(['estado', 'mes'])['vazao_m3s'].agg(['mean', 'std', 'min', 'max']).reset_index()

def analise_exploratoria(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 09: ANÁLISE EXPLORATÓRIA")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_estado = df[df['estado'] == estado]
        est = estatisticas_descritivas(df_estado, 'vazao_m3s')
        est['estado'] = estado
        resultados.append(est)
        print(f"\n[{estado}] Vazão média: {est['media']:.1f} m³/s, "
              f"Máx: {est['maximo']:.1f} m³/s, CV: {est['coef_variacao']:.1f}%")
    
    df_stats = pd.DataFrame(resultados)
    df_stats.to_csv(os.path.join(diretorio_saida, 'estatisticas_descritivas.csv'), index=False)
    
    df_sazonal = analise_sazonalidade(df)
    df_sazonal.to_csv(os.path.join(diretorio_saida, 'analise_sazonalidade.csv'), index=False)
    
    return {'estatisticas': df_stats, 'sazonalidade': df_sazonal}

if __name__ == "__main__":
    analise_exploratoria()
