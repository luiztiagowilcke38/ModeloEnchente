"""
Módulo 34: Attention Mechanisms para Enchentes
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(340)

class TemporalAttention:
    """Mecanismo de atenção temporal para interpretabilidade"""
    def __init__(self, seq_len=30):
        self.seq_len = seq_len
        
    def calcular_pesos_atencao(self, serie):
        # Pesos baseados em importância temporal (eventos recentes mais importantes)
        pesos = np.exp(-np.arange(self.seq_len)[::-1] / 10)
        
        # Aumentar peso para valores extremos
        valores_recentes = serie[-self.seq_len:]
        media = np.mean(valores_recentes)
        std = np.std(valores_recentes)
        
        extremos = np.abs(valores_recentes - media) / (std + 1e-8)
        pesos_extremos = 1 + extremos * 0.5
        
        pesos_finais = pesos * pesos_extremos
        pesos_finais = pesos_finais / pesos_finais.sum()
        
        return pesos_finais
    
    def fit_predict(self, serie):
        self.pesos = self.calcular_pesos_atencao(serie)
        self.media = serie.mean()
        
        # Previsão ponderada
        valores = serie[-self.seq_len:]
        previsao = np.sum(valores * self.pesos)
        
        return previsao, self.pesos

def attention_enchentes(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 34: TEMPORAL ATTENTION")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        attn = TemporalAttention(seq_len=30)
        previsao, pesos = attn.fit_predict(serie)
        
        # Top 5 dias mais importantes
        top5_idx = np.argsort(pesos)[-5:]
        
        resultados.append({
            'estado': estado,
            'previsao': previsao,
            'peso_max': pesos.max(),
            'peso_min': pesos.min()
        })
        print(f"[{estado}] Previsão com atenção: {previsao:.1f}, Peso máx: {pesos.max():.3f}")
    
    df_attn = pd.DataFrame(resultados)
    df_attn.to_csv(os.path.join(diretorio_saida, 'attention.csv'), index=False)
    
    return {'attention': df_attn}

if __name__ == "__main__":
    attention_enchentes()
