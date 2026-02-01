"""
Módulo 10: Distribuições de Probabilidade
Autor: Luiz Tiago Wilcke

Ajuste de distribuições: Gumbel, GEV, Log-Pearson III
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import os

def ajustar_gumbel(dados: np.ndarray) -> dict:
    """Ajusta distribuição Gumbel (valores extremos tipo I)"""
    loc, scale = stats.gumbel_r.fit(dados)
    ks_stat, ks_pvalue = stats.kstest(dados, 'gumbel_r', args=(loc, scale))
    return {'distribuicao': 'Gumbel', 'loc': loc, 'scale': scale, 
            'ks_statistic': ks_stat, 'ks_pvalue': ks_pvalue}

def ajustar_gev(dados: np.ndarray) -> dict:
    """Ajusta distribuição GEV (Generalized Extreme Value)"""
    c, loc, scale = stats.genextreme.fit(dados)
    ks_stat, ks_pvalue = stats.kstest(dados, 'genextreme', args=(c, loc, scale))
    return {'distribuicao': 'GEV', 'shape': c, 'loc': loc, 'scale': scale,
            'ks_statistic': ks_stat, 'ks_pvalue': ks_pvalue}

def ajustar_log_pearson3(dados: np.ndarray) -> dict:
    """Ajusta distribuição Log-Pearson Tipo III"""
    log_dados = np.log(dados[dados > 0])
    a, loc, scale = stats.pearson3.fit(log_dados)
    return {'distribuicao': 'Log-Pearson III', 'skew': a, 'loc': loc, 'scale': scale}

def ajustar_distribuicoes(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 10: DISTRIBUIÇÕES DE PROBABILIDADE")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    
    # Máximos anuais por estado
    maximos = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].max().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        dados = maximos[maximos['estado'] == estado]['vazao_m3s'].values
        
        print(f"\n[{estado}] Ajustando distribuições...")
        
        # Gumbel
        res_gumbel = ajustar_gumbel(dados)
        res_gumbel['estado'] = estado
        resultados.append(res_gumbel)
        print(f"  Gumbel: loc={res_gumbel['loc']:.2f}, scale={res_gumbel['scale']:.2f}")
        
        # GEV
        res_gev = ajustar_gev(dados)
        res_gev['estado'] = estado
        resultados.append(res_gev)
        print(f"  GEV: shape={res_gev['shape']:.3f}, loc={res_gev['loc']:.2f}")
        
        # Log-Pearson III
        res_lp3 = ajustar_log_pearson3(dados)
        res_lp3['estado'] = estado
        resultados.append(res_lp3)
        print(f"  Log-Pearson III: skew={res_lp3['skew']:.3f}")
    
    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_csv(os.path.join(diretorio_saida, 'ajuste_distribuicoes.csv'), index=False)
    
    return {'ajustes': df_resultados}

if __name__ == "__main__":
    ajustar_distribuicoes()
