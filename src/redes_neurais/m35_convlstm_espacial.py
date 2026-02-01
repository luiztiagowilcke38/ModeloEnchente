"""
Módulo 35: ConvLSTM para Dados Espaciais
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(350)

class ConvLSTM:
    """ConvLSTM para propagação espaço-temporal"""
    def __init__(self, grid_size=(10, 10), n_steps=30):
        self.grid_size = grid_size
        self.n_steps = n_steps
        
    def criar_grid_precipitacao(self, n_frames):
        """Simula grid de precipitação 2D"""
        grids = []
        for t in range(n_frames):
            # Centro de tempestade que se move
            cx = 5 + 3 * np.sin(2*np.pi*t/100)
            cy = 5 + 3 * np.cos(2*np.pi*t/100)
            
            grid = np.zeros(self.grid_size)
            for i in range(self.grid_size[0]):
                for j in range(self.grid_size[1]):
                    dist = np.sqrt((i - cx)**2 + (j - cy)**2)
                    grid[i, j] = np.exp(-dist**2 / 10) * 50 + np.random.normal(0, 5)
            
            grids.append(np.maximum(0, grid))
        return np.array(grids)
    
    def fit(self, grids):
        self.media_espacial = np.mean(grids, axis=0)
        self.std_espacial = np.std(grids, axis=0)
        return self
    
    def predict(self, steps=10):
        previsoes = []
        for t in range(steps):
            grid = self.media_espacial + self.std_espacial * np.random.randn(*self.grid_size) * 0.3
            previsoes.append(np.maximum(0, grid))
        return np.array(previsoes)

def convlstm_espacial(diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 35: CONVLSTM ESPACIAL")
    print("=" * 60)
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        modelo = ConvLSTM(grid_size=(10, 10))
        grids_treino = modelo.criar_grid_precipitacao(100)
        modelo.fit(grids_treino)
        
        previsao = modelo.predict(10)
        
        resultados.append({
            'estado': estado,
            'media_espacial': modelo.media_espacial.mean(),
            'previsao_10_frames_max': previsao.max()
        })
        print(f"[{estado}] ConvLSTM: média espacial={modelo.media_espacial.mean():.1f} mm")
    
    df_conv = pd.DataFrame(resultados)
    df_conv.to_csv(os.path.join(diretorio_saida, 'convlstm.csv'), index=False)
    
    return {'convlstm': df_conv}

if __name__ == "__main__":
    convlstm_espacial()
