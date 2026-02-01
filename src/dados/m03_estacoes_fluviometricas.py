"""
Módulo 03: Estações Fluviométricas
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
import os

np.random.seed(44)

BACIAS = {
    'SC': {'Itajaí-Açu': 15500, 'Tubarão': 5600, 'Araranguá': 3000, 'Cubatão': 750, 'Itapocu': 2900},
    'PR': {'Iguaçu': 72000, 'Ivaí': 36500, 'Tibagi': 25000, 'Piquiri': 24200, 'Ribeira': 9700},
    'RS': {'Jacuí': 71600, 'Taquari': 26400, 'Caí': 5000, 'Sinos': 3800, 'Gravataí': 2000, 'Guaíba': 84800}
}

def gerar_estacoes(estado: str) -> pd.DataFrame:
    coords = {'SC': (-27.5, -50.5), 'PR': (-25.0, -51.0), 'RS': (-30.0, -52.5)}
    estacoes = []
    idx = 0
    for bacia, area in BACIAS[estado].items():
        n = max(3, int(area / 5000))
        for i in range(n):
            idx += 1
            estacoes.append({
                'codigo': f'{estado}{idx:04d}',
                'nome': f'{bacia} - Est. {i+1}',
                'estado': estado,
                'bacia': bacia,
                'latitude': coords[estado][0] + np.random.uniform(-2, 2),
                'longitude': coords[estado][1] + np.random.uniform(-2, 2),
                'altitude_m': np.random.uniform(50, 800),
                'area_drenagem_km2': area * (0.1 + 0.9 * i / n),
                'tipo': 'Fluviométrica',
                'status': 'Ativa'
            })
    return pd.DataFrame(estacoes)

def processar_estacoes_fluviometricas(diretorio_saida: str = 'dados/brutos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 03: ESTAÇÕES FLUVIOMÉTRICAS")
    print("=" * 60)
    
    dfs = [gerar_estacoes(e) for e in ['SC', 'PR', 'RS']]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(os.path.join(diretorio_saida, 'estacoes_detalhadas.csv'), index=False)
    print(f"Total: {len(df)} estações")
    return {'estacoes': df}

if __name__ == "__main__":
    processar_estacoes_fluviometricas()
