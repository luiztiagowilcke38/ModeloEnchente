"""
Módulo 27: Modelos de Mudança de Regime
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class MarkovSwitching:
    """Modelo de mudança de regime de Markov simplificado"""
    def __init__(self, n_estados=3):
        self.n_estados = n_estados  # seca, normal, cheia
        
    def fit(self, serie):
        # Definir limiares por percentis
        self.limiares = [
            np.percentile(serie, 25),
            np.percentile(serie, 75)
        ]
        
        # Classificar estados
        estados = np.zeros(len(serie), dtype=int)
        estados[serie <= self.limiares[0]] = 0  # seca
        estados[(serie > self.limiares[0]) & (serie <= self.limiares[1])] = 1  # normal
        estados[serie > self.limiares[1]] = 2  # cheia
        
        self.estados = estados
        
        # Matriz de transição
        P = np.zeros((self.n_estados, self.n_estados))
        for t in range(1, len(estados)):
            P[estados[t-1], estados[t]] += 1
        
        P = P / P.sum(axis=1, keepdims=True)
        self.matriz_transicao = P
        
        # Médias por estado
        self.medias_estado = [serie[estados == i].mean() for i in range(self.n_estados)]
        
        return self
    
    def prever_regime(self, steps=30):
        estado_atual = self.estados[-1]
        previsoes = []
        
        for _ in range(steps):
            probs = self.matriz_transicao[estado_atual]
            estado_atual = np.random.choice(self.n_estados, p=probs)
            previsoes.append(estado_atual)
        
        return np.array(previsoes)

def mudanca_regime(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 27: MUDANÇA DE REGIME")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    regimes = ['Seca', 'Normal', 'Cheia']
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        modelo = MarkovSwitching(n_estados=3)
        modelo.fit(serie)
        
        prev_regime = modelo.prever_regime(30)
        prob_cheia = np.mean(prev_regime == 2)
        
        resultados.append({
            'estado': estado,
            'regime_atual': regimes[modelo.estados[-1]],
            'prob_cheia_30d': prob_cheia,
            'matriz_P00': modelo.matriz_transicao[0, 0],
            'matriz_P22': modelo.matriz_transicao[2, 2]
        })
        print(f"[{estado}] Regime: {regimes[modelo.estados[-1]]}, P(cheia): {prob_cheia:.2%}")
    
    df_ms = pd.DataFrame(resultados)
    df_ms.to_csv(os.path.join(diretorio_saida, 'mudanca_regime.csv'), index=False)
    
    return {'regimes': df_ms}

if __name__ == "__main__":
    mudanca_regime()
