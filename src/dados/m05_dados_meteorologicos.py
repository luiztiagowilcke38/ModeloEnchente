"""
Módulo 05: Dados Meteorológicos
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(46)

def gerar_dados_meteorologicos(diretorio_saida: str = 'dados/brutos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 05: DADOS METEOROLÓGICOS")
    print("=" * 60)
    
    datas = pd.date_range('2000-01-01', '2025-12-31', freq='D')
    dados = []
    
    for estado in ['SC', 'PR', 'RS']:
        temp_base = {'SC': 18, 'PR': 17, 'RS': 16}[estado]
        for data in datas:
            mes = data.month
            dia_ano = data.dayofyear
            sazonal = np.sin(2 * np.pi * (dia_ano - 180) / 365) * 6
            dados.append({
                'data': data,
                'estado': estado,
                'temperatura_c': temp_base + sazonal + np.random.normal(0, 3),
                'temperatura_max_c': temp_base + sazonal + 5 + np.random.normal(0, 2),
                'temperatura_min_c': temp_base + sazonal - 5 + np.random.normal(0, 2),
                'umidade_relativa': np.clip(70 + np.random.normal(0, 15), 30, 100),
                'pressao_hpa': 1013 + np.random.normal(0, 5),
                'vento_ms': np.abs(np.random.normal(3, 2)),
                'direcao_vento': np.random.randint(0, 360),
                'radiacao_wm2': max(0, 200 + 150 * np.sin(2*np.pi*dia_ano/365) + np.random.normal(0, 50)),
                'evapotranspiracao_mm': max(0, 3 + 2*np.sin(2*np.pi*dia_ano/365) + np.random.normal(0, 0.5))
            })
    
    df = pd.DataFrame(dados)
    df.to_csv(os.path.join(diretorio_saida, 'dados_meteorologicos.csv'), index=False)
    print(f"Registros: {len(df):,}")
    return {'meteorologicos': df}

if __name__ == "__main__":
    gerar_dados_meteorologicos()
