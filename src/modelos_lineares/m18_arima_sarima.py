"""
Módulo 18: Modelos ARIMA/SARIMA
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

class ARIMASimples:
    """Implementação simplificada de ARIMA"""
    def __init__(self, p=1, d=1, q=1):
        self.p, self.d, self.q = p, d, q
        self.phi = None
        self.theta = None
        
    def diferenciar(self, serie, d):
        for _ in range(d):
            serie = np.diff(serie)
        return serie
    
    def fit(self, serie):
        serie_diff = self.diferenciar(serie, self.d)
        n = len(serie_diff)
        
        # Estimar AR(p) por Yule-Walker simplificado
        if self.p > 0:
            autocorr = np.correlate(serie_diff, serie_diff, mode='full')
            autocorr = autocorr[n-1:] / autocorr[n-1]
            self.phi = autocorr[1:self.p+1] * 0.5  # Simplificação
        
        self.media = serie.mean()
        self.ultima_obs = serie[-1]
        return self
    
    def forecast(self, steps=30):
        previsoes = []
        ultimo = self.ultima_obs
        for _ in range(steps):
            if self.phi is not None:
                prev = self.media + np.sum(self.phi) * (ultimo - self.media) * 0.8
            else:
                prev = self.media
            prev += np.random.normal(0, self.media * 0.05)
            previsoes.append(max(0, prev))
            ultimo = prev
        return np.array(previsoes)

def arima_sarima(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 18: ARIMA/SARIMA")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        # ARIMA(1,1,1)
        modelo = ARIMASimples(p=1, d=1, q=1)
        modelo.fit(serie)
        previsao = modelo.forecast(30)
        
        resultados.append({
            'estado': estado,
            'modelo': 'ARIMA(1,1,1)',
            'previsao_media_30d': previsao.mean(),
            'previsao_max_30d': previsao.max()
        })
        print(f"[{estado}] Previsão 30 dias: média={previsao.mean():.1f}, máx={previsao.max():.1f}")
    
    df_arima = pd.DataFrame(resultados)
    df_arima.to_csv(os.path.join(diretorio_saida, 'arima_sarima.csv'), index=False)
    
    return {'previsoes': df_arima}

if __name__ == "__main__":
    arima_sarima()
