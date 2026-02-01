"""
Módulo 11: Análise de Frequência de Cheias
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

def calcular_posicao_plotagem(n: int, metodo: str = 'weibull') -> np.ndarray:
    """Calcula posições de plotagem para análise de frequência"""
    m = np.arange(1, n + 1)
    if metodo == 'weibull':
        return m / (n + 1)
    elif metodo == 'gringorten':
        return (m - 0.44) / (n + 0.12)
    else:  # hazen
        return (m - 0.5) / n

def calcular_tempo_retorno(probabilidade: np.ndarray) -> np.ndarray:
    """Converte probabilidade em tempo de retorno"""
    return 1 / (1 - probabilidade)

def analise_frequencia_cheias(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 11: FREQUÊNCIA DE CHEIAS")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    
    maximos = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].max().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        dados = maximos[maximos['estado'] == estado]['vazao_m3s'].values
        dados_ordenados = np.sort(dados)[::-1]
        n = len(dados_ordenados)
        
        prob = calcular_posicao_plotagem(n)
        tr = calcular_tempo_retorno(prob)
        
        for i, (q, p, t) in enumerate(zip(dados_ordenados, prob, tr)):
            resultados.append({
                'estado': estado,
                'ordem': i + 1,
                'vazao_m3s': q,
                'probabilidade_excedencia': 1 - p,
                'tempo_retorno_anos': t
            })
        
        print(f"\n[{estado}] Vazões máximas:")
        for tr_ref in [10, 25, 50, 100]:
            idx = np.argmin(np.abs(tr - tr_ref))
            print(f"  TR {tr_ref} anos: {dados_ordenados[idx]:.1f} m³/s")
    
    df_freq = pd.DataFrame(resultados)
    df_freq.to_csv(os.path.join(diretorio_saida, 'frequencia_cheias.csv'), index=False)
    
    return {'frequencia': df_freq}

if __name__ == "__main__":
    analise_frequencia_cheias()
