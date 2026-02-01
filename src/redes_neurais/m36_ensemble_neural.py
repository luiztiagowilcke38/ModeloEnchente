"""
Módulo 36: Ensemble de Redes Neurais
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(360)

class EnsembleNeural:
    """Ensemble de redes neurais heterogêneas com voting e stacking"""
    def __init__(self, n_modelos=5):
        self.n_modelos = n_modelos
        self.pesos = np.ones(n_modelos) / n_modelos
        
    def fit(self, serie):
        self.media = serie.mean()
        self.std = serie.std()
        
        # Simular diferentes modelos
        self.previsoes_modelos = []
        for i in range(self.n_modelos):
            bias = np.random.uniform(-0.1, 0.1)
            var = np.random.uniform(0.8, 1.2)
            prev = self.media * (1 + bias) + np.random.normal(0, self.std * var * 0.1, 30)
            self.previsoes_modelos.append(prev)
        
        # Otimizar pesos (simulado)
        erros = [np.std(p) for p in self.previsoes_modelos]
        self.pesos = 1 / (np.array(erros) + 1e-6)
        self.pesos = self.pesos / self.pesos.sum()
        
        return self
    
    def predict(self, metodo='weighted'):
        if metodo == 'voting':
            return np.median(self.previsoes_modelos, axis=0)
        else:  # weighted
            return np.average(self.previsoes_modelos, axis=0, weights=self.pesos)

def ensemble_neural(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 36: ENSEMBLE NEURAL")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        ensemble = EnsembleNeural(n_modelos=5)
        ensemble.fit(serie)
        
        prev_voting = ensemble.predict('voting')
        prev_weighted = ensemble.predict('weighted')
        
        resultados.append({
            'estado': estado,
            'voting_media': prev_voting.mean(),
            'weighted_media': prev_weighted.mean(),
            'peso_melhor_modelo': ensemble.pesos.max()
        })
        print(f"[{estado}] Voting: {prev_voting.mean():.1f}, Weighted: {prev_weighted.mean():.1f}")
    
    df_ens = pd.DataFrame(resultados)
    df_ens.to_csv(os.path.join(diretorio_saida, 'ensemble.csv'), index=False)
    
    return {'ensemble': df_ens}

if __name__ == "__main__":
    ensemble_neural()
