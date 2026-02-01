"""
Módulo 45: Modelo SCS-CN (Chuva-Vazão)
Autor: Luiz Tiago Wilcke

Q = (P - Ia)² / (P - Ia + S)
S = (25400/CN) - 254
Ia = 0.2 × S
"""
import numpy as np
import pandas as pd
import os

# Curve Numbers típicos
CN_TABELA = {
    'floresta': {'A': 30, 'B': 55, 'C': 70, 'D': 77},
    'pastagem': {'A': 39, 'B': 61, 'C': 74, 'D': 80},
    'agricultura': {'A': 67, 'B': 78, 'C': 85, 'D': 89},
    'urbano_baixa': {'A': 77, 'B': 85, 'C': 90, 'D': 92},
    'urbano_alta': {'A': 89, 'B': 92, 'C': 94, 'D': 95}
}

def ajustar_cn_umidade(cn: float, condicao: str = 'II') -> float:
    """Ajusta CN para condições de umidade antecedente"""
    if condicao == 'I':  # Seco
        return 4.2 * cn / (10 - 0.058 * cn)
    elif condicao == 'III':  # Úmido
        return 23 * cn / (10 + 0.13 * cn)
    return cn  # Condição II (normal)

def scs_cn_escoamento(P: float, CN: float) -> dict:
    """Calcula escoamento pelo método SCS-CN"""
    S = (25400 / CN) - 254
    Ia = 0.2 * S
    
    if P <= Ia:
        Q = 0
        F = P
    else:
        Q = (P - Ia)**2 / (P - Ia + S)
        F = S * (P - Ia) / (P - Ia + S)
    
    return {
        'precipitacao_mm': P,
        'cn': CN,
        'retencao_potencial_mm': S,
        'abstracao_inicial_mm': Ia,
        'escoamento_mm': Q,
        'infiltracao_mm': F,
        'coef_escoamento': Q / P if P > 0 else 0
    }

def scs_cn(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 45: SCS-CN (CHUVA-VAZÃO)")
    print("=" * 60)
    
    # Cenários de uso do solo por estado
    uso_solo = {
        'SC': {'floresta': 0.4, 'agricultura': 0.3, 'urbano_baixa': 0.2, 'pastagem': 0.1},
        'PR': {'agricultura': 0.5, 'floresta': 0.2, 'pastagem': 0.2, 'urbano_baixa': 0.1},
        'RS': {'agricultura': 0.45, 'pastagem': 0.3, 'floresta': 0.15, 'urbano_baixa': 0.1}
    }
    
    resultados = []
    precipitacoes = [50, 100, 150, 200]  # mm
    
    for estado, usos in uso_solo.items():
        # CN ponderado (assumindo solo tipo B)
        cn_ponderado = sum(CN_TABELA[uso]['B'] * frac for uso, frac in usos.items())
        
        print(f"\n[{estado}] CN ponderado: {cn_ponderado:.0f}")
        
        for P in precipitacoes:
            res = scs_cn_escoamento(P, cn_ponderado)
            res['estado'] = estado
            resultados.append(res)
            print(f"  P={P}mm -> Q={res['escoamento_mm']:.1f}mm (C={res['coef_escoamento']:.2f})")
    
    df_cn = pd.DataFrame(resultados)
    df_cn.to_csv(os.path.join(diretorio_saida, 'scs_cn.csv'), index=False)
    
    return {'scs_cn': df_cn}

if __name__ == "__main__":
    scs_cn()
