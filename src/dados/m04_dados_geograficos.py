"""
Módulo 04: Dados Geográficos
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
import os

np.random.seed(45)

TIPOS_SOLO = ['Latossolo', 'Argissolo', 'Cambissolo', 'Neossolo', 'Gleissolo']
COBERTURA = ['Floresta', 'Agricultura', 'Pastagem', 'Urbano', 'Água']

def gerar_dados_geograficos(diretorio_saida: str = 'dados/brutos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 04: DADOS GEOGRÁFICOS")
    print("=" * 60)
    
    dados = []
    for estado in ['SC', 'PR', 'RS']:
        for i in range(50):
            dados.append({
                'id': f'{estado}_GRID_{i:03d}',
                'estado': estado,
                'latitude': {'SC': -27.5, 'PR': -25.0, 'RS': -30.0}[estado] + np.random.uniform(-2, 2),
                'longitude': {'SC': -50.5, 'PR': -51.0, 'RS': -52.5}[estado] + np.random.uniform(-2, 2),
                'altitude_m': np.random.uniform(10, 1200),
                'declividade_percent': np.random.uniform(0, 45),
                'area_km2': np.random.uniform(50, 500),
                'tipo_solo': np.random.choice(TIPOS_SOLO),
                'cobertura_vegetal': np.random.choice(COBERTURA),
                'permeabilidade_mm_h': np.random.uniform(5, 50),
                'cn_scs': np.random.randint(50, 95)
            })
    
    df = pd.DataFrame(dados)
    df.to_csv(os.path.join(diretorio_saida, 'dados_geograficos.csv'), index=False)
    print(f"Células geradas: {len(df)}")
    return {'geograficos': df}

if __name__ == "__main__":
    gerar_dados_geograficos()
