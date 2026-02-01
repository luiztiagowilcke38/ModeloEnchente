"""
Módulo 20: Regressão Espacial
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import os

def calcular_pesos_espaciais(coords: np.ndarray, tipo: str = 'inversa') -> np.ndarray:
    dist = cdist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    if tipo == 'inversa':
        W = 1 / dist
    else:
        W = np.exp(-dist**2 / (2 * np.median(dist)**2))
    W[np.isinf(W)] = 0
    W = W / W.sum(axis=1, keepdims=True)
    return W

def spatial_lag_model(y: np.ndarray, X: np.ndarray, W: np.ndarray) -> dict:
    """Modelo de defasagem espacial: y = ρWy + Xβ + ε"""
    n = len(y)
    Wy = W @ y
    X_aug = np.column_stack([X, Wy])
    
    beta = np.linalg.lstsq(X_aug, y, rcond=None)[0]
    y_pred = X_aug @ beta
    residuos = y - y_pred
    r2 = 1 - np.var(residuos) / np.var(y)
    
    return {'rho': beta[-1], 'beta': beta[:-1], 'r2': r2}

def regressao_espacial(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 20: REGRESSÃO ESPACIAL")
    print("=" * 60)
    
    df_est = pd.read_csv(os.path.join(diretorio_entrada, 'estacoes_detalhadas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_e = df_est[df_est['estado'] == estado].copy()
        if len(df_e) < 5:
            continue
        
        coords = df_e[['latitude', 'longitude']].values
        W = calcular_pesos_espaciais(coords)
        
        y = np.random.lognormal(6, 0.5, len(df_e))  # Vazão simulada
        X = df_e[['area_drenagem_km2', 'altitude_m']].fillna(0).values
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        
        slm = spatial_lag_model(y, X, W)
        
        resultados.append({
            'estado': estado,
            'rho_espacial': slm['rho'],
            'r2': slm['r2'],
            'n_estacoes': len(df_e)
        })
        print(f"[{estado}] ρ={slm['rho']:.3f}, R²={slm['r2']:.4f}")
    
    df_sp = pd.DataFrame(resultados)
    df_sp.to_csv(os.path.join(diretorio_saida, 'regressao_espacial.csv'), index=False)
    
    return {'espacial': df_sp}

if __name__ == "__main__":
    regressao_espacial()
