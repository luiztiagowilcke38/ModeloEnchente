"""
Módulo 26: GARCH para Volatilidade
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class GARCH11:
    """GARCH(1,1) simplificado para volatilidade de vazões"""
    def __init__(self, omega=0.01, alpha=0.1, beta=0.8):
        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        
    def fit(self, retornos):
        self.retornos = retornos
        n = len(retornos)
        self.sigma2 = np.zeros(n)
        self.sigma2[0] = np.var(retornos)
        
        for t in range(1, n):
            self.sigma2[t] = (self.omega + 
                             self.alpha * retornos[t-1]**2 + 
                             self.beta * self.sigma2[t-1])
        
        return self
    
    def forecast_volatilidade(self, steps=30):
        previsoes = np.zeros(steps)
        sigma2 = self.sigma2[-1]
        
        for t in range(steps):
            sigma2 = self.omega + (self.alpha + self.beta) * sigma2
            previsoes[t] = np.sqrt(sigma2)
        
        return previsoes

def garch_volatilidade(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 26: GARCH VOLATILIDADE")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        vazao = df[df['estado'] == estado]['vazao_m3s'].values
        retornos = np.diff(np.log(vazao + 1))
        
        modelo = GARCH11()
        modelo.fit(retornos)
        vol_prev = modelo.forecast_volatilidade(30)
        
        resultados.append({
            'estado': estado,
            'volatilidade_atual': np.sqrt(modelo.sigma2[-1]),
            'volatilidade_30d': vol_prev.mean()
        })
        print(f"[{estado}] Vol. atual: {np.sqrt(modelo.sigma2[-1]):.4f}, "
              f"Vol. 30d: {vol_prev.mean():.4f}")
    
    df_garch = pd.DataFrame(resultados)
    df_garch.to_csv(os.path.join(diretorio_saida, 'garch.csv'), index=False)
    
    return {'garch': df_garch}

if __name__ == "__main__":
    garch_volatilidade()
