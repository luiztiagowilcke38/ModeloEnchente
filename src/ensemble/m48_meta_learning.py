"""
Módulo 48: Meta-Learning Ensemble
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class MetaLearner:
    """Modelo de modelos - combina previsões de múltiplos algoritmos"""
    def __init__(self, n_modelos=10):
        self.n_modelos = n_modelos
        self.pesos_base = np.ones(n_modelos) / n_modelos
        
    def atualizar_pesos(self, erros_modelos: np.ndarray, taxa_aprendizado: float = 0.1):
        """Atualiza pesos baseado em performance recente"""
        inv_erros = 1 / (erros_modelos + 1e-6)
        novos_pesos = inv_erros / inv_erros.sum()
        self.pesos_base = (1 - taxa_aprendizado) * self.pesos_base + taxa_aprendizado * novos_pesos
        
    def selecionar_modelo(self, contexto: dict) -> int:
        """Seleciona melhor modelo para contexto atual"""
        if contexto.get('estacao') == 'cheia':
            return np.argmax(self.pesos_base[:3])  # Modelos extremos
        elif contexto.get('horizonte', 1) > 7:
            return np.argmax(self.pesos_base[3:6]) + 3  # Modelos longo prazo
        return np.argmax(self.pesos_base)  # Melhor geral
    
    def prever_ensemble(self, previsoes_modelos: np.ndarray) -> np.ndarray:
        """Combina previsões ponderadas"""
        return np.average(previsoes_modelos, axis=0, weights=self.pesos_base[:len(previsoes_modelos)])

def meta_learning(diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 48: META-LEARNING ENSEMBLE")
    print("=" * 60)
    
    np.random.seed(480)
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        ml = MetaLearner(n_modelos=10)
        
        # Simular erros de 10 modelos
        erros = np.random.exponential(scale=50, size=10)
        ml.atualizar_pesos(erros)
        
        # Previsões de modelos
        previsoes = np.random.normal(500, 100, (10, 30))
        previsao_final = ml.prever_ensemble(previsoes)
        
        melhor_modelo = np.argmax(ml.pesos_base)
        
        resultados.append({
            'estado': estado,
            'melhor_modelo_idx': melhor_modelo,
            'peso_melhor': ml.pesos_base[melhor_modelo],
            'previsao_ensemble_media': previsao_final.mean()
        })
        print(f"[{estado}] Melhor modelo: {melhor_modelo}, Peso: {ml.pesos_base[melhor_modelo]:.3f}")
    
    df_meta = pd.DataFrame(resultados)
    df_meta.to_csv(os.path.join(diretorio_saida, 'meta_learning.csv'), index=False)
    
    return {'meta_learning': df_meta}

if __name__ == "__main__":
    meta_learning()
