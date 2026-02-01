"""
Módulo 30: ARFIMA - Memória Longa
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

def estimar_hurst(serie: np.ndarray) -> float:
    """Estima expoente de Hurst por R/S Analysis"""
    n = len(serie)
    max_k = min(n // 2, 100)
    
    rs_values = []
    ns = []
    
    for k in range(10, max_k, 10):
        subseries = np.array_split(serie, n // k)
        rs_k = []
        
        for sub in subseries:
            if len(sub) < 5:
                continue
            media = np.mean(sub)
            desvios = np.cumsum(sub - media)
            R = np.max(desvios) - np.min(desvios)
            S = np.std(sub)
            if S > 0:
                rs_k.append(R / S)
        
        if rs_k:
            rs_values.append(np.mean(rs_k))
            ns.append(k)
    
    if len(rs_values) < 2:
        return 0.5
    
    # Regressão log-log
    log_n = np.log(ns)
    log_rs = np.log(rs_values)
    H = np.polyfit(log_n, log_rs, 1)[0]
    
    return max(0, min(1, H))

def estimar_d_fracionario(H: float) -> float:
    """Converte Hurst para parâmetro d do ARFIMA"""
    return H - 0.5

def arfima_memoria(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 30: ARFIMA MEMÓRIA LONGA")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        H = estimar_hurst(serie)
        d = estimar_d_fracionario(H)
        
        interpretacao = 'Memória longa' if H > 0.5 else 'Anti-persistente' if H < 0.5 else 'Random walk'
        
        resultados.append({
            'estado': estado,
            'expoente_hurst': H,
            'd_fracionario': d,
            'interpretacao': interpretacao
        })
        print(f"[{estado}] Hurst: {H:.3f}, d: {d:.3f} ({interpretacao})")
    
    df_arfima = pd.DataFrame(resultados)
    df_arfima.to_csv(os.path.join(diretorio_saida, 'arfima.csv'), index=False)
    
    return {'arfima': df_arfima}

if __name__ == "__main__":
    arfima_memoria()
