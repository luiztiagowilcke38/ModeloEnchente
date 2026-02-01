"""
Módulo 28: Análise Espectral
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

def periodograma(serie: np.ndarray) -> tuple:
    """Calcula periodograma usando FFT"""
    n = len(serie)
    serie_centrada = serie - np.mean(serie)
    
    fft = np.fft.fft(serie_centrada)
    potencia = np.abs(fft[:n//2])**2 / n
    frequencias = np.fft.fftfreq(n)[:n//2]
    
    return frequencias, potencia

def identificar_ciclos(frequencias: np.ndarray, potencia: np.ndarray, n_ciclos: int = 5) -> list:
    """Identifica principais ciclos na série"""
    # Ignorar frequência zero
    mask = frequencias > 0
    freq = frequencias[mask]
    pot = potencia[mask]
    
    # Top N picos
    indices = np.argsort(pot)[-n_ciclos:]
    
    ciclos = []
    for idx in indices[::-1]:
        periodo = 1 / freq[idx] if freq[idx] > 0 else np.inf
        ciclos.append({'frequencia': freq[idx], 'periodo_dias': periodo, 'potencia': pot[idx]})
    
    return ciclos

def analise_espectral(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 28: ANÁLISE ESPECTRAL")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        serie = df[df['estado'] == estado]['vazao_m3s'].values
        
        freq, pot = periodograma(serie)
        ciclos = identificar_ciclos(freq, pot)
        
        print(f"\n[{estado}] Principais ciclos:")
        for i, ciclo in enumerate(ciclos[:3], 1):
            print(f"  {i}. Período: {ciclo['periodo_dias']:.1f} dias")
            resultados.append({
                'estado': estado,
                'rank': i,
                'periodo_dias': ciclo['periodo_dias'],
                'potencia': ciclo['potencia']
            })
    
    df_esp = pd.DataFrame(resultados)
    df_esp.to_csv(os.path.join(diretorio_saida, 'analise_espectral.csv'), index=False)
    
    return {'espectral': df_esp}

if __name__ == "__main__":
    analise_espectral()
