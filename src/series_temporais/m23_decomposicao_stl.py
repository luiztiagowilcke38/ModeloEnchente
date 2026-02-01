"""
Módulo 23: Decomposição STL e Wavelet
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

def decomposicao_stl(serie: np.ndarray, periodo: int = 365) -> dict:
    """Decomposição Seasonal-Trend usando LOESS simplificado"""
    n = len(serie)
    
    # Tendência (média móvel)
    tendencia = pd.Series(serie).rolling(periodo, center=True, min_periods=1).mean().values
    
    # Sazonalidade
    desazonalizado = serie - tendencia
    sazonal = np.zeros(n)
    for i in range(periodo):
        indices = np.arange(i, n, periodo)
        sazonal[indices] = np.nanmean(desazonalizado[indices])
    
    # Resíduo
    residuo = serie - tendencia - sazonal
    
    return {'tendencia': tendencia, 'sazonalidade': sazonal, 'residuo': residuo}

def transformada_wavelet(serie: np.ndarray, nivel: int = 3) -> dict:
    """Transformada wavelet de Haar simplificada"""
    resultado = {'aproximacoes': [], 'detalhes': []}
    sinal = serie.copy()
    
    for _ in range(nivel):
        n = len(sinal) // 2 * 2
        sinal = sinal[:n]
        
        # Haar wavelet
        aproximacao = (sinal[::2] + sinal[1::2]) / np.sqrt(2)
        detalhe = (sinal[::2] - sinal[1::2]) / np.sqrt(2)
        
        resultado['aproximacoes'].append(aproximacao)
        resultado['detalhes'].append(detalhe)
        sinal = aproximacao
    
    return resultado

def decomposicao_stl_wavelet(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 23: STL E WAVELET")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values[:365*3]
        
        stl = decomposicao_stl(serie)
        wav = transformada_wavelet(serie, nivel=3)
        
        var_total = np.var(serie)
        var_tendencia = np.var(stl['tendencia'])
        var_sazonal = np.var(stl['sazonalidade'])
        var_residuo = np.var(stl['residuo'])
        
        resultados.append({
            'estado': estado,
            'var_tendencia_pct': var_tendencia / var_total * 100,
            'var_sazonal_pct': var_sazonal / var_total * 100,
            'var_residuo_pct': var_residuo / var_total * 100,
            'n_niveis_wavelet': len(wav['detalhes'])
        })
        print(f"[{estado}] Tendência: {var_tendencia/var_total*100:.1f}%, "
              f"Sazonal: {var_sazonal/var_total*100:.1f}%")
    
    df_stl = pd.DataFrame(resultados)
    df_stl.to_csv(os.path.join(diretorio_saida, 'decomposicao_stl.csv'), index=False)
    
    return {'decomposicao': df_stl}

if __name__ == "__main__":
    decomposicao_stl_wavelet()
