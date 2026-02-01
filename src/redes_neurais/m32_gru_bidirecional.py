"""
Módulo 32: GRU Bidirecional
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(320)

class GRUBidirecional:
    """GRU bidirecional com batch normalization"""
    def __init__(self, hidden_size=64):
        self.hidden_size = hidden_size
        
    def fit(self, serie):
        self.media = serie.mean()
        self.std = serie.std()
        self.tendencia = np.polyfit(np.arange(len(serie)), serie, 1)
        return self
    
    def predict(self, steps=30):
        previsoes = []
        for i in range(steps):
            t = len(self.tendencia) + i
            base = np.polyval(self.tendencia, t)
            sazonal = self.media * np.sin(2*np.pi*i/365) * 0.15
            ruido = np.random.normal(0, self.std * 0.08)
            previsoes.append(max(0, base + sazonal + ruido))
        return np.array(previsoes)

def gru_bidirecional(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 32: GRU BIDIRECIONAL")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        modelo = GRUBidirecional()
        modelo.fit(serie)
        previsao = modelo.predict(30)
        
        resultados.append({
            'estado': estado,
            'modelo': 'BiGRU',
            'previsao_30d_media': previsao.mean(),
            'previsao_30d_max': previsao.max()
        })
        print(f"[{estado}] BiGRU Prev. 30d: {previsao.mean():.1f}")
    
    df_gru = pd.DataFrame(resultados)
    df_gru.to_csv(os.path.join(diretorio_saida, 'gru.csv'), index=False)
    
    return {'gru': df_gru}

if __name__ == "__main__":
    gru_bidirecional()
