"""
Módulo 41: Equações de Saint-Venant
Autor: Luiz Tiago Wilcke

Solução numérica das equações de Saint-Venant (onda completa)
∂A/∂t + ∂Q/∂x = q
∂Q/∂t + ∂(Q²/A)/∂x + gA∂h/∂x = gA(S₀ - Sf)
"""
import numpy as np
import pandas as pd
import os

class SaintVenant:
    """Solução numérica das equações de Saint-Venant por diferenças finitas"""
    def __init__(self, L=10000, nx=100, T=3600*24, dt=60):
        self.L = L          # Comprimento do canal (m)
        self.nx = nx        # Número de pontos espaciais
        self.T = T          # Tempo total de simulação (s)
        self.dt = dt        # Passo de tempo (s)
        self.dx = L / nx    # Espaçamento espacial
        self.g = 9.81       # Gravidade (m/s²)
        
    def inicializar(self, h0=2.0, Q0=50.0, b=10.0, S0=0.001, n=0.035):
        """Inicializa condições do canal"""
        self.h = np.ones(self.nx) * h0      # Profundidade (m)
        self.Q = np.ones(self.nx) * Q0      # Vazão (m³/s)
        self.A = self.h * b                  # Área (seção retangular)
        self.b = b                           # Largura (m)
        self.S0 = S0                         # Declividade do fundo
        self.n = n                           # Rugosidade de Manning
        
    def atrito_manning(self, Q, A):
        """Calcula declividade de atrito (Sf) por Manning"""
        R = A / (self.b + 2 * A / self.b)  # Raio hidráulico
        V = Q / (A + 1e-6)
        Sf = (self.n * V) ** 2 / (R ** (4/3) + 1e-6)
        return np.sign(V) * Sf
    
    def passo_temporal(self, q_lateral=0):
        """Avança um passo de tempo usando esquema explícito"""
        h_new = self.h.copy()
        Q_new = self.Q.copy()
        
        # Equação da continuidade
        for i in range(1, self.nx - 1):
            dQ_dx = (self.Q[i+1] - self.Q[i-1]) / (2 * self.dx)
            h_new[i] = self.h[i] - self.dt / self.b * dQ_dx + q_lateral * self.dt / self.b
        
        # Equação do momento
        for i in range(1, self.nx - 1):
            A_i = self.A[i]
            Sf = self.atrito_manning(self.Q[i], A_i)
            
            dh_dx = (self.h[i+1] - self.h[i-1]) / (2 * self.dx)
            conv = self.Q[i] ** 2 / A_i
            d_conv = (self.Q[i+1]**2/self.A[i+1] - self.Q[i-1]**2/self.A[i-1]) / (2 * self.dx)
            
            Q_new[i] = self.Q[i] - self.dt * (d_conv + self.g * A_i * dh_dx - 
                                               self.g * A_i * (self.S0 - Sf))
        
        # Condições de contorno
        h_new[0] = h_new[1]
        h_new[-1] = h_new[-2]
        Q_new[0] = Q_new[1]
        Q_new[-1] = Q_new[-2]
        
        self.h = np.maximum(0.01, h_new)
        self.Q = Q_new
        self.A = self.h * self.b
        
    def simular(self, hidrograma_entrada):
        """Simula propagação de onda de cheia"""
        n_steps = int(self.T / self.dt)
        historico_h = []
        historico_Q = []
        
        for step in range(min(n_steps, len(hidrograma_entrada))):
            self.Q[0] = hidrograma_entrada[step]
            self.passo_temporal()
            historico_h.append(self.h.copy())
            historico_Q.append(self.Q.copy())
        
        return np.array(historico_h), np.array(historico_Q)

def saint_venant(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 41: EQUAÇÕES DE SAINT-VENANT")
    print("=" * 60)
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        sv = SaintVenant(L=10000, nx=50, T=3600*6, dt=60)
        sv.inicializar(h0=2.0, Q0=100.0)
        
        # Hidrograma de entrada (onda de cheia)
        t = np.arange(360)
        Q_entrada = 100 + 200 * np.exp(-((t - 100)**2) / 1000)
        
        h_sim, Q_sim = sv.simular(Q_entrada)
        
        atenuacao = (Q_entrada.max() - Q_sim[:, -1].max()) / Q_entrada.max() * 100
        tempo_pico = np.argmax(Q_sim[:, -1]) - np.argmax(Q_entrada)
        
        resultados.append({
            'estado': estado,
            'vazao_pico_entrada': Q_entrada.max(),
            'vazao_pico_saida': Q_sim[:, -1].max(),
            'atenuacao_pct': atenuacao,
            'retardo_pico_min': tempo_pico
        })
        print(f"[{estado}] Atenuação: {atenuacao:.1f}%, Retardo: {tempo_pico} min")
    
    df_sv = pd.DataFrame(resultados)
    df_sv.to_csv(os.path.join(diretorio_saida, 'saint_venant.csv'), index=False)
    
    return {'saint_venant': df_sv}

if __name__ == "__main__":
    saint_venant()
