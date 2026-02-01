"""
Módulo 14: Análise de Incertezas Monte Carlo
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

np.random.seed(140)

def monte_carlo_vazao_projeto(dados: np.ndarray, tr: float, n_sim: int = 10000) -> dict:
    """Simulação Monte Carlo para vazão de projeto"""
    loc, scale = stats.gumbel_r.fit(dados)
    
    # Incerteza nos parâmetros
    loc_sim = np.random.normal(loc, abs(loc) * 0.1, n_sim)
    scale_sim = np.abs(np.random.normal(scale, scale * 0.1, n_sim))
    
    vazoes = []
    for l, s in zip(loc_sim, scale_sim):
        prob = 1 - 1/tr
        q = stats.gumbel_r.ppf(prob, loc=l, scale=s)
        vazoes.append(q)
    
    vazoes = np.array(vazoes)
    
    return {
        'media': np.mean(vazoes),
        'mediana': np.median(vazoes),
        'desvio_padrao': np.std(vazoes),
        'p5': np.percentile(vazoes, 5),
        'p95': np.percentile(vazoes, 95),
        'coef_variacao': np.std(vazoes) / np.mean(vazoes) * 100
    }

def propagacao_incerteza(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 14: INCERTEZAS MONTE CARLO")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    maximos = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].max().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        dados = maximos[maximos['estado'] == estado]['vazao_m3s'].values
        
        print(f"\n[{estado}] Simulação Monte Carlo (10.000 iterações):")
        for tr in [50, 100]:
            res = monte_carlo_vazao_projeto(dados, tr)
            res['estado'] = estado
            res['tempo_retorno'] = tr
            resultados.append(res)
            print(f"  TR {tr}: {res['media']:.1f} ± {res['desvio_padrao']:.1f} m³/s "
                  f"(IC 90%: {res['p5']:.1f} - {res['p95']:.1f})")
    
    df_mc = pd.DataFrame(resultados)
    df_mc.to_csv(os.path.join(diretorio_saida, 'monte_carlo_incertezas.csv'), index=False)
    
    return {'monte_carlo': df_mc}

if __name__ == "__main__":
    propagacao_incerteza()
