"""
Módulo 12: Correlação Espacial
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import os

def calcular_variograma(coords: np.ndarray, valores: np.ndarray, n_bins: int = 10) -> dict:
    """Calcula variograma experimental"""
    distancias = squareform(pdist(coords))
    n = len(valores)
    
    pares_dist = []
    pares_gamma = []
    
    for i in range(n):
        for j in range(i+1, n):
            pares_dist.append(distancias[i, j])
            pares_gamma.append(0.5 * (valores[i] - valores[j])**2)
    
    pares_dist = np.array(pares_dist)
    pares_gamma = np.array(pares_gamma)
    
    bins = np.linspace(0, pares_dist.max(), n_bins + 1)
    h = []
    gamma = []
    
    for i in range(n_bins):
        mask = (pares_dist >= bins[i]) & (pares_dist < bins[i+1])
        if mask.sum() > 0:
            h.append(pares_dist[mask].mean())
            gamma.append(pares_gamma[mask].mean())
    
    return {'distancia': np.array(h), 'semivariancia': np.array(gamma)}

def moran_i(valores: np.ndarray, pesos: np.ndarray) -> float:
    """Calcula índice de Moran I"""
    n = len(valores)
    z = valores - valores.mean()
    w_sum = pesos.sum()
    
    num = n * np.sum(pesos * np.outer(z, z))
    den = w_sum * np.sum(z**2)
    
    return num / den if den != 0 else 0

def correlacao_espacial(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 12: CORRELAÇÃO ESPACIAL")
    print("=" * 60)
    
    df_estacoes = pd.read_csv(os.path.join(diretorio_entrada, 'estacoes_detalhadas.csv'))
    df_vazoes = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    # Agregar vazão média por bacia
    vazao_media = df_vazoes.groupby(['estado', 'bacia'])['vazao_m3s'].mean().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_est = df_estacoes[df_estacoes['estado'] == estado]
        
        if len(df_est) > 3:
            coords = df_est[['latitude', 'longitude']].values
            valores = np.random.lognormal(6, 0.5, len(df_est))  # Simulado
            
            vario = calcular_variograma(coords, valores)
            
            # Matriz de pesos (inverso da distância)
            dist = squareform(pdist(coords))
            np.fill_diagonal(dist, np.inf)
            pesos = 1 / dist
            pesos[np.isinf(pesos)] = 0
            
            mi = moran_i(valores, pesos)
            
            resultados.append({
                'estado': estado,
                'n_estacoes': len(df_est),
                'moran_i': mi,
                'alcance_variograma_km': vario['distancia'][-1] if len(vario['distancia']) > 0 else 0
            })
            print(f"[{estado}] Moran's I: {mi:.3f}")
    
    df_resultado = pd.DataFrame(resultados)
    df_resultado.to_csv(os.path.join(diretorio_saida, 'correlacao_espacial.csv'), index=False)
    
    return {'correlacao': df_resultado}

if __name__ == "__main__":
    correlacao_espacial()
