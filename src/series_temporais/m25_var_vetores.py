"""
Módulo 25: VAR - Vetores Autoregressivos
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class VARModelo:
    """Vector Autoregression simplificado"""
    def __init__(self, p=1):
        self.p = p
        
    def fit(self, Y):
        n, k = Y.shape
        X = []
        y = []
        
        for t in range(self.p, n):
            x_row = []
            for lag in range(self.p):
                x_row.extend(Y[t-lag-1])
            X.append(x_row)
            y.append(Y[t])
        
        X = np.array(X)
        y = np.array(y)
        
        self.coef = np.linalg.lstsq(X, y, rcond=None)[0]
        self.ultima_obs = Y[-self.p:]
        return self
    
    def forecast(self, steps=30):
        k = self.ultima_obs.shape[1]
        previsoes = []
        historico = list(self.ultima_obs)
        
        for _ in range(steps):
            x = np.array([historico[-lag-1] for lag in range(self.p)]).flatten()
            y_pred = x @ self.coef
            previsoes.append(y_pred)
            historico.append(y_pred)
        
        return np.array(previsoes)

def var_modelo(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 25: VAR")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df_prec = pd.read_csv(os.path.join(diretorio_entrada, 'precipitacao_diaria.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        vazao = df[df['estado'] == estado]['vazao_m3s'].values[:1000]
        precip = df_prec[df_prec['estado'] == estado]['precipitacao_mm'].values[:1000]
        
        n = min(len(vazao), len(precip))
        Y = np.column_stack([vazao[:n], precip[:n]])
        
        modelo = VARModelo(p=2)
        modelo.fit(Y)
        prev = modelo.forecast(30)
        
        resultados.append({
            'estado': estado,
            'vazao_prev_30d': prev[:, 0].mean(),
            'precip_prev_30d': prev[:, 1].mean()
        })
        print(f"[{estado}] Vazão prev.: {prev[:, 0].mean():.1f}, Precip. prev.: {prev[:, 1].mean():.1f}")
    
    df_var = pd.DataFrame(resultados)
    df_var.to_csv(os.path.join(diretorio_saida, 'var.csv'), index=False)
    
    return {'var': df_var}

if __name__ == "__main__":
    var_modelo()
