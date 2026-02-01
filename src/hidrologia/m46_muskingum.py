"""
Módulo 46: Propagação Muskingum-Cunge
Autor: Luiz Tiago Wilcke

O₂ = C₀I₂ + C₁I₁ + C₂O₁
"""
import numpy as np
import pandas as pd
import os

class MuskingumCunge:
    """Propagação de cheias pelo método Muskingum-Cunge"""
    def __init__(self, K: float, X: float, dt: float):
        """
        K: tempo de armazenamento (h)
        X: fator de ponderação (0-0.5)
        dt: intervalo de tempo (h)
        """
        self.K = K
        self.X = X
        self.dt = dt
        self._calcular_coeficientes()
    
    def _calcular_coeficientes(self):
        """Calcula coeficientes C0, C1, C2"""
        den = 2 * self.K * (1 - self.X) + self.dt
        
        self.C0 = (self.dt - 2 * self.K * self.X) / den
        self.C1 = (self.dt + 2 * self.K * self.X) / den
        self.C2 = (2 * self.K * (1 - self.X) - self.dt) / den
        
        # Verificar soma = 1
        soma = self.C0 + self.C1 + self.C2
        if abs(soma - 1) > 0.01:
            self.C0, self.C1, self.C2 = self.C0/soma, self.C1/soma, self.C2/soma
    
    def propagar(self, hidrograma_entrada: np.ndarray, n_trechos: int = 1) -> np.ndarray:
        """Propaga hidrograma por n trechos"""
        Q = hidrograma_entrada.copy()
        
        for _ in range(n_trechos):
            Q_out = np.zeros_like(Q)
            Q_out[0] = Q[0]
            
            for t in range(1, len(Q)):
                Q_out[t] = self.C0 * Q[t] + self.C1 * Q[t-1] + self.C2 * Q_out[t-1]
            
            Q = Q_out
        
        return Q_out

def muskingum(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 46: MUSKINGUM-CUNGE")
    print("=" * 60)
    
    # Hidrograma de entrada (cheia típica)
    t = np.arange(0, 48, 1)  # 48 horas
    Q_entrada = 100 + 400 * np.exp(-((t - 12)**2) / 50)
    
    resultados = []
    
    # Parâmetros por estado
    params = {
        'SC': {'K': 3, 'X': 0.2, 'trechos': 3},
        'PR': {'K': 5, 'X': 0.15, 'trechos': 5},
        'RS': {'K': 8, 'X': 0.1, 'trechos': 8}
    }
    
    for estado, p in params.items():
        mc = MuskingumCunge(K=p['K'], X=p['X'], dt=1)
        Q_saida = mc.propagar(Q_entrada, n_trechos=p['trechos'])
        
        atenuacao = (Q_entrada.max() - Q_saida.max()) / Q_entrada.max() * 100
        retardo = np.argmax(Q_saida) - np.argmax(Q_entrada)
        
        resultados.append({
            'estado': estado,
            'K_h': p['K'],
            'X': p['X'],
            'n_trechos': p['trechos'],
            'C0': mc.C0, 'C1': mc.C1, 'C2': mc.C2,
            'Qpico_entrada': Q_entrada.max(),
            'Qpico_saida': Q_saida.max(),
            'atenuacao_pct': atenuacao,
            'retardo_h': retardo
        })
        print(f"[{estado}] Atenuação: {atenuacao:.1f}%, Retardo: {retardo}h")
    
    df_musk = pd.DataFrame(resultados)
    df_musk.to_csv(os.path.join(diretorio_saida, 'muskingum.csv'), index=False)
    
    return {'muskingum': df_musk}

if __name__ == "__main__":
    muskingum()
