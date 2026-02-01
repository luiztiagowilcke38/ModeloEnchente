"""
Módulo 44: Hidrograma Unitário Sintético
Autor: Luiz Tiago Wilcke

Métodos SCS e Snyder para geração de hidrogramas
"""
import numpy as np
import pandas as pd
import os

def hidrograma_scs(area_km2: float, tc_h: float, precipitacao_mm: float, 
                   cn: int = 75, dt_h: float = 0.5) -> tuple:
    """
    Hidrograma Unitário SCS
    
    tp = 0.6 × tc (tempo de pico)
    Qp = (2.08 × A) / tp (vazão de pico)
    """
    # Abstrações iniciais
    S = (25400 / cn) - 254  # mm
    Ia = 0.2 * S
    
    # Precipitação efetiva
    if precipitacao_mm > Ia:
        Pe = (precipitacao_mm - Ia)**2 / (precipitacao_mm - Ia + S)
    else:
        Pe = 0
    
    # Tempo de pico e vazão de pico
    tp = 0.6 * tc_h
    Qp = 2.08 * area_km2 / tp  # m³/s por mm de chuva efetiva
    
    # Gerar hidrograma adimensional
    t_tp = np.arange(0, 5, dt_h / tp)
    q_qp = np.where(t_tp <= 1, 
                    t_tp ** 2.5,
                    np.exp(-1.5 * (t_tp - 1)))
    
    # Escalar para valores reais
    tempo = t_tp * tp
    vazao = q_qp * Qp * Pe
    
    return tempo, vazao, {'tp': tp, 'Qp': Qp * Pe, 'Pe': Pe}

def hidrograma_snyder(area_km2: float, L_km: float, Lc_km: float,
                      Ct: float = 2.0, Cp: float = 0.6) -> dict:
    """
    Hidrograma Unitário de Snyder
    
    tp = Ct × (L × Lc)^0.3
    Qp = 2.75 × Cp × A / tp
    """
    tp = Ct * (L_km * Lc_km) ** 0.3
    Qp = 2.75 * Cp * area_km2 / tp
    
    # Duração da chuva unitária
    tr = tp / 5.5
    
    # Largura do hidrograma
    W50 = 5.87 / (Qp / area_km2) ** 1.08
    W75 = W50 / 1.75
    
    return {'tp_h': tp, 'Qp_m3s_mm': Qp, 'tr_h': tr, 'W50_h': W50, 'W75_h': W75}

def hidrograma_unitario(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 44: HIDROGRAMA UNITÁRIO")
    print("=" * 60)
    
    # Parâmetros típicos por estado
    bacias = {
        'SC': {'area': 500, 'tc': 6, 'L': 40, 'Lc': 20, 'cn': 70, 'precip': 100},
        'PR': {'area': 800, 'tc': 8, 'L': 60, 'Lc': 30, 'cn': 65, 'precip': 80},
        'RS': {'area': 1200, 'tc': 12, 'L': 80, 'Lc': 40, 'cn': 72, 'precip': 120}
    }
    
    resultados = []
    for estado, params in bacias.items():
        # SCS
        t, q, scs = hidrograma_scs(params['area'], params['tc'], 
                                    params['precip'], params['cn'])
        
        # Snyder
        snyder = hidrograma_snyder(params['area'], params['L'], params['Lc'])
        
        resultados.append({
            'estado': estado,
            'area_km2': params['area'],
            'scs_tp_h': scs['tp'],
            'scs_Qp_m3s': scs['Qp'],
            'scs_Pe_mm': scs['Pe'],
            'snyder_tp_h': snyder['tp_h'],
            'snyder_Qp_m3s_mm': snyder['Qp_m3s_mm']
        })
        print(f"[{estado}] SCS: Qp={scs['Qp']:.1f} m³/s, Snyder: tp={snyder['tp_h']:.1f}h")
    
    df_hu = pd.DataFrame(resultados)
    df_hu.to_csv(os.path.join(diretorio_saida, 'hidrograma_unitario.csv'), index=False)
    
    return {'hidrograma_unitario': df_hu}

if __name__ == "__main__":
    hidrograma_unitario()
