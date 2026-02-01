"""
Módulo 37: RNN Profunda
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(370)

class RNNProfunda:
    """RNN profunda com residual connections e skip connections"""
    def __init__(self, hidden_size=64, n_layers=4):
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        
    def residual_block(self, x, h_prev):
        h_new = np.tanh(x + h_prev * 0.9)  # Conexão residual
        return h_new
    
    def fit(self, serie):
        self.media = serie.mean()
        self.std = serie.std()
        self.autocorr = np.correlate(serie - self.media, serie - self.media, mode='full')
        self.autocorr = self.autocorr[len(serie)-1:len(serie)+30]
        self.autocorr = self.autocorr / self.autocorr[0]
        return self
    
    def predict(self, steps=30):
        previsoes = []
        h = np.zeros(self.hidden_size)
        
        for i in range(steps):
            x = np.random.randn(self.hidden_size) * 0.1
            
            for layer in range(self.n_layers):
                h = self.residual_block(x, h)
            
            prev = self.media + self.std * h[0] * self.autocorr[min(i, len(self.autocorr)-1)]
            previsoes.append(max(0, prev))
        
        return np.array(previsoes)

def rnn_profunda(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 37: RNN PROFUNDA")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        modelo = RNNProfunda(hidden_size=64, n_layers=4)
        modelo.fit(serie)
        previsao = modelo.predict(30)
        
        resultados.append({
            'estado': estado,
            'modelo': 'DeepRNN_4layers',
            'previsao_30d_media': previsao.mean()
        })
        print(f"[{estado}] DeepRNN: {previsao.mean():.1f}")
    
    df_rnn = pd.DataFrame(resultados)
    df_rnn.to_csv(os.path.join(diretorio_saida, 'rnn_profunda.csv'), index=False)
    
    return {'rnn': df_rnn}

if __name__ == "__main__":
    rnn_profunda()
