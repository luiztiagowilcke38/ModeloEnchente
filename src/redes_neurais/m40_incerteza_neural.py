"""
Módulo 40: Quantificação de Incerteza Neural
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(400)

class MCDropout:
    """Monte Carlo Dropout para quantificação de incerteza"""
    def __init__(self, dropout_rate=0.2, n_samples=100):
        self.dropout_rate = dropout_rate
        self.n_samples = n_samples
        
    def fit(self, serie):
        self.media = serie.mean()
        self.std = serie.std()
        return self
    
    def predict_com_incerteza(self, steps=30):
        previsoes_amostras = []
        
        for _ in range(self.n_samples):
            prev = []
            for i in range(steps):
                # Simular dropout
                if np.random.random() > self.dropout_rate:
                    base = self.media
                else:
                    base = self.media * np.random.uniform(0.8, 1.2)
                
                valor = base + self.std * np.random.randn() * 0.1
                prev.append(max(0, valor))
            previsoes_amostras.append(prev)
        
        previsoes = np.array(previsoes_amostras)
        
        return {
            'media': previsoes.mean(axis=0),
            'std': previsoes.std(axis=0),
            'p5': np.percentile(previsoes, 5, axis=0),
            'p95': np.percentile(previsoes, 95, axis=0)
        }

def incerteza_neural(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 40: INCERTEZA NEURAL (MC Dropout)")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        mc = MCDropout(dropout_rate=0.2, n_samples=100)
        mc.fit(serie)
        pred = mc.predict_com_incerteza(30)
        
        resultados.append({
            'estado': estado,
            'previsao_media': pred['media'].mean(),
            'incerteza_media': pred['std'].mean(),
            'ic_90_largura': (pred['p95'] - pred['p5']).mean()
        })
        print(f"[{estado}] Prev.: {pred['media'].mean():.1f} ± {pred['std'].mean():.1f}")
    
    df_inc = pd.DataFrame(resultados)
    df_inc.to_csv(os.path.join(diretorio_saida, 'incerteza_neural.csv'), index=False)
    
    return {'incerteza': df_inc}

if __name__ == "__main__":
    incerteza_neural()
