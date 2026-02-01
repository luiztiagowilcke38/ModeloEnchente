"""
Módulo 47: Infiltração de Green-Ampt
Autor: Luiz Tiago Wilcke

f(t) = Ks × [1 + (ψ × Δθ) / F(t)]
"""
import numpy as np
import pandas as pd
import os

# Parâmetros de solo típicos
SOLOS = {
    'areia': {'Ks': 117.8, 'psi': 49.5, 'theta_s': 0.437, 'theta_i': 0.12},
    'areia_franca': {'Ks': 29.9, 'psi': 61.3, 'theta_s': 0.437, 'theta_i': 0.15},
    'franco_arenoso': {'Ks': 10.9, 'psi': 110.1, 'theta_s': 0.453, 'theta_i': 0.18},
    'franco': {'Ks': 3.4, 'psi': 88.9, 'theta_s': 0.463, 'theta_i': 0.20},
    'franco_argiloso': {'Ks': 1.0, 'psi': 208.8, 'theta_s': 0.464, 'theta_i': 0.22},
    'argila': {'Ks': 0.3, 'psi': 316.3, 'theta_s': 0.475, 'theta_i': 0.25}
}

class GreenAmpt:
    """Modelo de infiltração de Green-Ampt"""
    def __init__(self, tipo_solo: str):
        params = SOLOS[tipo_solo]
        self.Ks = params['Ks']  # mm/h
        self.psi = params['psi']  # mm (sucção)
        self.theta_s = params['theta_s']  # porosidade
        self.theta_i = params['theta_i']  # umidade inicial
        self.delta_theta = self.theta_s - self.theta_i
    
    def capacidade_infiltracao(self, F: float) -> float:
        """Calcula capacidade de infiltração f(t)"""
        if F < 0.1:
            F = 0.1
        return self.Ks * (1 + (self.psi * self.delta_theta) / F)
    
    def simular(self, intensidade_mm_h: float, duracao_h: float, dt_h: float = 0.1) -> dict:
        """Simula infiltração ao longo do tempo"""
        n_steps = int(duracao_h / dt_h)
        
        F = 0  # Infiltração acumulada
        tempo = []
        f_cap = []
        f_real = []
        escoamento = []
        F_acum = []
        
        for step in range(n_steps):
            t = step * dt_h
            tempo.append(t)
            
            # Capacidade de infiltração
            f = self.capacidade_infiltracao(F)
            f_cap.append(f)
            
            # Infiltração real (mínimo entre capacidade e intensidade)
            f_atual = min(f, intensidade_mm_h)
            f_real.append(f_atual)
            
            # Escoamento superficial
            q = max(0, intensidade_mm_h - f_atual)
            escoamento.append(q)
            
            # Atualizar acumulado
            F += f_atual * dt_h
            F_acum.append(F)
        
        return {
            'tempo': np.array(tempo),
            'capacidade': np.array(f_cap),
            'infiltracao': np.array(f_real),
            'escoamento': np.array(escoamento),
            'acumulado': np.array(F_acum)
        }

def green_ampt(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 47: GREEN-AMPT (INFILTRAÇÃO)")
    print("=" * 60)
    
    # Tipos de solo predominantes por estado
    solos_estados = {
        'SC': 'franco_argiloso',
        'PR': 'franco',
        'RS': 'franco_arenoso'
    }
    
    resultados = []
    intensidade = 50  # mm/h
    duracao = 2  # h
    
    for estado, tipo_solo in solos_estados.items():
        ga = GreenAmpt(tipo_solo)
        sim = ga.simular(intensidade, duracao)
        
        resultados.append({
            'estado': estado,
            'tipo_solo': tipo_solo,
            'Ks_mm_h': ga.Ks,
            'psi_mm': ga.psi,
            'infiltracao_total_mm': sim['acumulado'][-1],
            'escoamento_total_mm': np.sum(sim['escoamento']) * 0.1,
            'tempo_ponding_h': sim['tempo'][np.argmax(sim['escoamento'] > 0)] if any(sim['escoamento'] > 0) else duracao
        })
        print(f"[{estado}] Solo: {tipo_solo}, Ks={ga.Ks:.1f} mm/h, "
              f"Infiltr.={sim['acumulado'][-1]:.1f} mm")
    
    df_ga = pd.DataFrame(resultados)
    df_ga.to_csv(os.path.join(diretorio_saida, 'green_ampt.csv'), index=False)
    
    return {'green_ampt': df_ga}

if __name__ == "__main__":
    green_ampt()
