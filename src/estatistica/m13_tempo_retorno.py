"""
Módulo 13: Cálculo de Tempo de Retorno
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

def calcular_vazao_tr(params_gumbel: tuple, tr: float) -> float:
    """Calcula vazão para tempo de retorno usando Gumbel"""
    loc, scale = params_gumbel
    prob = 1 - 1/tr
    return stats.gumbel_r.ppf(prob, loc=loc, scale=scale)

def intervalo_confianca(dados: np.ndarray, nivel: float = 0.95) -> tuple:
    """Calcula intervalo de confiança"""
    n = len(dados)
    media = dados.mean()
    se = dados.std() / np.sqrt(n)
    z = stats.norm.ppf((1 + nivel) / 2)
    return (media - z * se, media + z * se)

def tempo_retorno(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 13: TEMPO DE RETORNO")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    maximos = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].max().reset_index()
    
    trs = [2, 5, 10, 25, 50, 100, 200, 500]
    resultados = []
    
    for estado in ['SC', 'PR', 'RS']:
        dados = maximos[maximos['estado'] == estado]['vazao_m3s'].values
        loc, scale = stats.gumbel_r.fit(dados)
        
        print(f"\n[{estado}] Vazões por Tempo de Retorno:")
        for tr in trs:
            vazao = calcular_vazao_tr((loc, scale), tr)
            ic_inf, ic_sup = intervalo_confianca(dados)
            
            resultados.append({
                'estado': estado,
                'tempo_retorno_anos': tr,
                'vazao_m3s': round(vazao, 1),
                'ic_inferior': round(ic_inf, 1),
                'ic_superior': round(ic_sup, 1)
            })
            print(f"  TR {tr:>3} anos: {vazao:>8.1f} m³/s")
    
    df_tr = pd.DataFrame(resultados)
    df_tr.to_csv(os.path.join(diretorio_saida, 'tempo_retorno.csv'), index=False)
    
    return {'tempo_retorno': df_tr}

if __name__ == "__main__":
    tempo_retorno()
