"""
Módulo 43: Equação de Manning
Autor: Luiz Tiago Wilcke

V = (1/n) × R^(2/3) × S^(1/2)
Q = A × V
"""
import numpy as np
import pandas as pd
import os

# Coeficientes de rugosidade de Manning típicos
COEF_MANNING = {
    'canal_natural_limpo': 0.030,
    'canal_natural_vegetado': 0.050,
    'rio_planicie': 0.035,
    'rio_montanha': 0.040,
    'canal_concreto': 0.015,
    'galeria': 0.013
}

def calcular_raio_hidraulico(tipo_secao: str, dimensoes: dict) -> float:
    """Calcula raio hidráulico para diferentes seções"""
    if tipo_secao == 'retangular':
        b, h = dimensoes['b'], dimensoes['h']
        A = b * h
        P = b + 2 * h
    elif tipo_secao == 'trapezoidal':
        b, h, m = dimensoes['b'], dimensoes['h'], dimensoes['m']
        A = (b + m * h) * h
        P = b + 2 * h * np.sqrt(1 + m**2)
    elif tipo_secao == 'circular':
        D, h = dimensoes['D'], dimensoes['h']
        theta = 2 * np.arccos(1 - 2*h/D)
        A = D**2 / 8 * (theta - np.sin(theta))
        P = D * theta / 2
    else:
        A, P = dimensoes.get('A', 10), dimensoes.get('P', 5)
    
    return A / P if P > 0 else 0

def manning_vazao(A: float, R: float, S: float, n: float) -> float:
    """Calcula vazão pela equação de Manning"""
    V = (1/n) * (R ** (2/3)) * (S ** 0.5)
    return A * V

def manning(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 43: EQUAÇÃO DE MANNING")
    print("=" * 60)
    
    resultados = []
    
    # Cenários por estado
    cenarios = {
        'SC': {'b': 30, 'h': 3, 'S': 0.002, 'tipo': 'rio_montanha'},
        'PR': {'b': 50, 'h': 4, 'S': 0.0015, 'tipo': 'rio_planicie'},
        'RS': {'b': 80, 'h': 5, 'S': 0.001, 'tipo': 'rio_planicie'}
    }
    
    for estado, params in cenarios.items():
        n = COEF_MANNING[params['tipo']]
        A = params['b'] * params['h']
        R = calcular_raio_hidraulico('retangular', {'b': params['b'], 'h': params['h']})
        
        Q = manning_vazao(A, R, params['S'], n)
        V = Q / A
        
        # Capacidade em diferentes níveis
        niveis = np.array([0.5, 1, 2, 3, 4, 5]) * params['h'] / 3
        vazoes_nivel = []
        for h in niveis:
            A_n = params['b'] * h
            R_n = calcular_raio_hidraulico('retangular', {'b': params['b'], 'h': h})
            Q_n = manning_vazao(A_n, R_n, params['S'], n)
            vazoes_nivel.append(Q_n)
        
        resultados.append({
            'estado': estado,
            'largura_m': params['b'],
            'profundidade_m': params['h'],
            'declividade': params['S'],
            'coef_manning': n,
            'area_m2': A,
            'raio_hidraulico_m': R,
            'vazao_m3s': Q,
            'velocidade_ms': V
        })
        print(f"[{estado}] Q={Q:.1f} m³/s, V={V:.2f} m/s, n={n}")
    
    df_manning = pd.DataFrame(resultados)
    df_manning.to_csv(os.path.join(diretorio_saida, 'manning.csv'), index=False)
    
    return {'manning': df_manning}

if __name__ == "__main__":
    manning()
