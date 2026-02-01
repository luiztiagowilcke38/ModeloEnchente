"""
Módulo 22: Filtro de Kalman
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

class FiltroKalman:
    """Filtro de Kalman para séries de vazão"""
    def __init__(self, A=1.0, H=1.0, Q=0.01, R=0.1):
        self.A = A  # Transição de estado
        self.H = H  # Observação
        self.Q = Q  # Variância do processo
        self.R = R  # Variância da observação
        
    def filtrar(self, observacoes):
        n = len(observacoes)
        x_est = np.zeros(n)
        p_est = np.zeros(n)
        
        # Inicialização
        x_est[0] = observacoes[0]
        p_est[0] = 1.0
        
        for k in range(1, n):
            # Predição
            x_pred = self.A * x_est[k-1]
            p_pred = self.A * p_est[k-1] * self.A + self.Q
            
            # Atualização
            K = p_pred * self.H / (self.H * p_pred * self.H + self.R)
            x_est[k] = x_pred + K * (observacoes[k] - self.H * x_pred)
            p_est[k] = (1 - K * self.H) * p_pred
        
        return x_est, p_est
    
    def prever(self, ultimo_estado, ultima_variancia, steps=30):
        previsoes = np.zeros(steps)
        variancias = np.zeros(steps)
        
        x = ultimo_estado
        p = ultima_variancia
        
        for i in range(steps):
            x = self.A * x
            p = self.A * p * self.A + self.Q
            previsoes[i] = x
            variancias[i] = p
        
        return previsoes, variancias

def filtro_kalman(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 22: FILTRO DE KALMAN")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        # Normalizar para melhor desempenho
        media, std = serie.mean(), serie.std()
        serie_norm = (serie - media) / std
        
        kf = FiltroKalman(A=0.98, Q=0.01, R=0.1)
        x_filtrado, p_filtrado = kf.filtrar(serie_norm)
        
        # Desnormalizar
        x_filtrado = x_filtrado * std + media
        
        # Previsão
        prev, var = kf.prever(x_filtrado[-1]/std, p_filtrado[-1], 30)
        prev = prev * std + media
        
        rmse = np.sqrt(np.mean((serie - x_filtrado)**2))
        
        resultados.append({
            'estado': estado,
            'rmse_filtro': rmse,
            'previsao_30d_media': prev.mean(),
            'variancia_final': p_filtrado[-1]
        })
        print(f"[{estado}] RMSE: {rmse:.2f}, Prev. 30d: {prev.mean():.1f}")
    
    df_kf = pd.DataFrame(resultados)
    df_kf.to_csv(os.path.join(diretorio_saida, 'filtro_kalman.csv'), index=False)
    
    return {'kalman': df_kf}

if __name__ == "__main__":
    filtro_kalman()
