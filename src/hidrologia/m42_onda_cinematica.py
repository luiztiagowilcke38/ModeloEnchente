"""
Módulo 42: Modelo de Onda Cinemática
Autor: Luiz Tiago Wilcke

Simplificação das equações de Saint-Venant para encostas
∂A/∂t + c∂A/∂x = q
"""
import numpy as np
import pandas as pd
import os

class OndaCinematica:
    """Modelo de onda cinemática por método das características"""
    def __init__(self, L=1000, nx=50, S=0.05, n=0.05, b=1.0):
        self.L = L      # Comprimento (m)
        self.nx = nx    # Pontos espaciais
        self.dx = L / nx
        self.S = S      # Declividade
        self.n = n      # Rugosidade
        self.b = b      # Largura
        
    def celeridade(self, h):
        """Calcula celeridade da onda c = (5/3) * V"""
        V = (1/self.n) * (h ** (2/3)) * (self.S ** 0.5)
        return (5/3) * V
    
    def simular(self, precipitacao, duracao_h=1):
        """Simula escoamento superficial"""
        dt = 60  # segundos
        n_steps = int(duracao_h * 3600 / dt)
        
        h = np.zeros(self.nx)
        q_saida = []
        
        for step in range(n_steps):
            # Excesso de precipitação (mm/h -> m/s)
            i_eff = precipitacao / 1000 / 3600 if step < n_steps // 2 else 0
            
            h_new = h.copy()
            for i in range(1, self.nx):
                c = self.celeridade(max(0.001, h[i]))
                courant = c * dt / self.dx
                
                if courant < 1:
                    h_new[i] = h[i] - courant * (h[i] - h[i-1]) + i_eff * dt
                else:
                    h_new[i] = h[i-1] + i_eff * dt
            
            h_new[0] = i_eff * dt
            h = np.maximum(0, h_new)
            
            # Vazão de saída
            V = (1/self.n) * (h[-1] ** (2/3)) * (self.S ** 0.5)
            q = V * h[-1] * self.b
            q_saida.append(q)
        
        return np.array(q_saida)

def onda_cinematica(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 42: ONDA CINEMÁTICA")
    print("=" * 60)
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        declividades = {'SC': 0.08, 'PR': 0.05, 'RS': 0.03}
        
        oc = OndaCinematica(L=500, S=declividades[estado])
        q = oc.simular(precipitacao=50, duracao_h=1)
        
        resultados.append({
            'estado': estado,
            'declividade': declividades[estado],
            'vazao_pico_ls': q.max() * 1000,
            'tempo_pico_min': np.argmax(q),
            'volume_total_m3': np.sum(q) * 60
        })
        print(f"[{estado}] Qpico: {q.max()*1000:.2f} L/s, Tpico: {np.argmax(q)} min")
    
    df_oc = pd.DataFrame(resultados)
    df_oc.to_csv(os.path.join(diretorio_saida, 'onda_cinematica.csv'), index=False)
    
    return {'onda_cinematica': df_oc}

if __name__ == "__main__":
    onda_cinematica()
