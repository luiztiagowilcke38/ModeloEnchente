"""
Módulo 15: Testes Estatísticos Hidrológicos
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

def teste_mann_kendall(dados: np.ndarray) -> dict:
    """Teste de Mann-Kendall para tendência"""
    n = len(dados)
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += np.sign(dados[j] - dados[i])
    
    var_s = n * (n - 1) * (2 * n + 5) / 18
    
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    return {'estatistica_S': s, 'z_score': z, 'p_value': p_value,
            'tendencia': 'Crescente' if z > 0 else 'Decrescente' if z < 0 else 'Sem tendência'}

def teste_pettitt(dados: np.ndarray) -> dict:
    """Teste de Pettitt para mudança abrupta"""
    n = len(dados)
    u = np.zeros(n)
    
    for t in range(n):
        for j in range(t + 1):
            for i in range(t + 1, n):
                u[t] += np.sign(dados[i] - dados[j])
    
    k = np.argmax(np.abs(u))
    uk = np.abs(u[k])
    p_value = 2 * np.exp(-6 * uk**2 / (n**3 + n**2))
    
    return {'ponto_mudanca': k, 'estatistica_K': uk, 'p_value': min(1, p_value)}

def testes_estatisticos(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 15: TESTES ESTATÍSTICOS")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    
    # Médias anuais
    anuais = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].mean().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        dados = anuais[anuais['estado'] == estado]['vazao_m3s'].values
        
        print(f"\n[{estado}]")
        
        # Mann-Kendall
        mk = teste_mann_kendall(dados)
        print(f"  Mann-Kendall: z={mk['z_score']:.3f}, p={mk['p_value']:.4f}, {mk['tendencia']}")
        
        # Pettitt
        pt = teste_pettitt(dados)
        print(f"  Pettitt: ponto={pt['ponto_mudanca']}, K={pt['estatistica_K']:.1f}")
        
        # Kolmogorov-Smirnov (normalidade)
        ks_stat, ks_p = stats.kstest(dados, 'norm', args=(dados.mean(), dados.std()))
        print(f"  K-S normalidade: stat={ks_stat:.3f}, p={ks_p:.4f}")
        
        resultados.append({
            'estado': estado,
            'mk_z': mk['z_score'],
            'mk_p': mk['p_value'],
            'mk_tendencia': mk['tendencia'],
            'pettitt_k': pt['estatistica_K'],
            'pettitt_p': pt['p_value'],
            'ks_stat': ks_stat,
            'ks_p': ks_p
        })
    
    df_testes = pd.DataFrame(resultados)
    df_testes.to_csv(os.path.join(diretorio_saida, 'testes_estatisticos.csv'), index=False)
    
    return {'testes': df_testes}

if __name__ == "__main__":
    testes_estatisticos()
