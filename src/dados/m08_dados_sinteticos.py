"""
Módulo 08: Geração de Dados Sintéticos
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(48)

def bootstrap_eventos(df: pd.DataFrame, n_amostras: int = 1000) -> pd.DataFrame:
    indices = np.random.choice(len(df), size=n_amostras, replace=True)
    return df.iloc[indices].reset_index(drop=True)

def monte_carlo_vazao(media: float, desvio: float, n: int = 10000) -> np.ndarray:
    return np.random.lognormal(np.log(media), desvio/media, n)

def gerar_cenarios_extremos(df: pd.DataFrame, percentil: float = 0.99) -> pd.DataFrame:
    limiar = df['vazao_m3s'].quantile(percentil)
    extremos = df[df['vazao_m3s'] >= limiar].copy()
    return extremos

def gerar_dados_sinteticos(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'dados/sinteticos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 08: DADOS SINTÉTICOS")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    # Bootstrap de eventos
    df_bootstrap = bootstrap_eventos(df, 5000)
    df_bootstrap.to_csv(os.path.join(diretorio_saida, 'vazoes_bootstrap.csv'), index=False)
    print(f"Bootstrap: {len(df_bootstrap)} amostras")
    
    # Monte Carlo por estado
    mc_dados = []
    for estado in ['SC', 'PR', 'RS']:
        df_estado = df[df['estado'] == estado]
        media = df_estado['vazao_m3s'].mean()
        desvio = df_estado['vazao_m3s'].std()
        vazoes_mc = monte_carlo_vazao(media, desvio, 10000)
        for v in vazoes_mc:
            mc_dados.append({'estado': estado, 'vazao_simulada_m3s': v})
    
    df_mc = pd.DataFrame(mc_dados)
    df_mc.to_csv(os.path.join(diretorio_saida, 'vazoes_montecarlo.csv'), index=False)
    print(f"Monte Carlo: {len(df_mc)} simulações")
    
    # Cenários extremos
    df_extremos = gerar_cenarios_extremos(df)
    df_extremos.to_csv(os.path.join(diretorio_saida, 'eventos_extremos.csv'), index=False)
    print(f"Eventos extremos: {len(df_extremos)}")
    
    return {'bootstrap': df_bootstrap, 'montecarlo': df_mc, 'extremos': df_extremos}

if __name__ == "__main__":
    gerar_dados_sinteticos()
