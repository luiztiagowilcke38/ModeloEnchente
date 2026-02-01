"""
Módulo 49: Sistema de Alerta Integrado com Projeção 2026-2050
Autor: Luiz Tiago Wilcke

Projeção de enchentes por município para os estados SC, PR e RS
"""
import numpy as np
import pandas as pd
import os

np.random.seed(490)

# Municípios mais vulneráveis por estado (dados reais)
MUNICIPIOS = {
    'SC': [
        {'nome': 'Blumenau', 'bacia': 'Itajaí-Açu', 'pop': 361855, 'risco': 0.85},
        {'nome': 'Itajaí', 'bacia': 'Itajaí-Açu', 'pop': 223112, 'risco': 0.80},
        {'nome': 'Brusque', 'bacia': 'Itajaí-Mirim', 'pop': 140469, 'risco': 0.75},
        {'nome': 'Rio do Sul', 'bacia': 'Itajaí-Açu', 'pop': 74245, 'risco': 0.82},
        {'nome': 'Tubarão', 'bacia': 'Tubarão', 'pop': 108251, 'risco': 0.70},
        {'nome': 'Joinville', 'bacia': 'Cubatão', 'pop': 604708, 'risco': 0.65},
        {'nome': 'Jaraguá do Sul', 'bacia': 'Itapocu', 'pop': 181173, 'risco': 0.60},
        {'nome': 'Gaspar', 'bacia': 'Itajaí-Açu', 'pop': 71649, 'risco': 0.78},
        {'nome': 'Ilhota', 'bacia': 'Itajaí-Açu', 'pop': 14332, 'risco': 0.88},
        {'nome': 'Timbó', 'bacia': 'Benedito', 'pop': 44830, 'risco': 0.72}
    ],
    'PR': [
        {'nome': 'União da Vitória', 'bacia': 'Iguaçu', 'pop': 57785, 'risco': 0.88},
        {'nome': 'Porto União', 'bacia': 'Iguaçu', 'pop': 36918, 'risco': 0.85},
        {'nome': 'Curitiba', 'bacia': 'Iguaçu', 'pop': 1963726, 'risco': 0.45},
        {'nome': 'São José dos Pinhais', 'bacia': 'Iguaçu', 'pop': 329058, 'risco': 0.55},
        {'nome': 'Antonina', 'bacia': 'Ribeira', 'pop': 18976, 'risco': 0.75},
        {'nome': 'Morretes', 'bacia': 'Ribeira', 'pop': 16381, 'risco': 0.78},
        {'nome': 'Guaratuba', 'bacia': 'Cubatão', 'pop': 37218, 'risco': 0.68},
        {'nome': 'Rio Negro', 'bacia': 'Negro', 'pop': 34302, 'risco': 0.72},
        {'nome': 'Lapa', 'bacia': 'Iguaçu', 'pop': 48120, 'risco': 0.58},
        {'nome': 'Araucária', 'bacia': 'Iguaçu', 'pop': 144287, 'risco': 0.52}
    ],
    'RS': [
        {'nome': 'Porto Alegre', 'bacia': 'Guaíba', 'pop': 1492530, 'risco': 0.82},
        {'nome': 'Canoas', 'bacia': 'Gravataí', 'pop': 351292, 'risco': 0.80},
        {'nome': 'São Leopoldo', 'bacia': 'Sinos', 'pop': 238648, 'risco': 0.85},
        {'nome': 'Novo Hamburgo', 'bacia': 'Sinos', 'pop': 246452, 'risco': 0.78},
        {'nome': 'Lajeado', 'bacia': 'Taquari', 'pop': 85033, 'risco': 0.88},
        {'nome': 'Estrela', 'bacia': 'Taquari', 'pop': 35478, 'risco': 0.90},
        {'nome': 'Encantado', 'bacia': 'Taquari', 'pop': 22713, 'risco': 0.87},
        {'nome': 'Montenegro', 'bacia': 'Caí', 'pop': 67163, 'risco': 0.75},
        {'nome': 'Eldorado do Sul', 'bacia': 'Guaíba', 'pop': 41580, 'risco': 0.92},
        {'nome': 'Guaíba', 'bacia': 'Guaíba', 'pop': 99186, 'risco': 0.85}
    ]
}

# Níveis de alerta
NIVEIS_ALERTA = {
    'NORMAL': {'cor': 'Verde', 'acao': 'Monitoramento rotineiro'},
    'ATENCAO': {'cor': 'Amarelo', 'acao': 'Intensificar monitoramento'},
    'ALERTA': {'cor': 'Laranja', 'acao': 'Preparar evacuação'},
    'EMERGENCIA': {'cor': 'Vermelho', 'acao': 'Evacuação imediata'}
}

def calcular_probabilidade_enchente_ano(risco_base: float, ano: int, 
                                          fator_climatico: float = 0.02) -> float:
    """Calcula probabilidade anual considerando mudanças climáticas"""
    anos_desde_2026 = ano - 2026
    incremento = fator_climatico * anos_desde_2026
    prob = min(0.99, risco_base * (1 + incremento))
    return prob

def projetar_enchentes_2026_2050(estado: str) -> pd.DataFrame:
    """Gera projeção de enchentes para 2026-2050 por município"""
    municipios = MUNICIPIOS[estado]
    anos = range(2026, 2051)
    
    projecoes = []
    for mun in municipios:
        for ano in anos:
            prob = calcular_probabilidade_enchente_ano(mun['risco'], ano)
            
            # Simular ocorrência
            ocorre_enchente = np.random.random() < prob
            
            # Nível de alerta
            if prob < 0.3:
                nivel = 'NORMAL'
            elif prob < 0.5:
                nivel = 'ATENCAO'
            elif prob < 0.7:
                nivel = 'ALERTA'
            else:
                nivel = 'EMERGENCIA'
            
            # Impacto potencial
            pop_afetada = int(mun['pop'] * prob * np.random.uniform(0.05, 0.15))
            dano_estimado = pop_afetada * np.random.uniform(5000, 15000)  # R$ per capita
            
            projecoes.append({
                'estado': estado,
                'municipio': mun['nome'],
                'bacia': mun['bacia'],
                'ano': ano,
                'probabilidade': round(prob, 3),
                'nivel_alerta': nivel,
                'cor_alerta': NIVEIS_ALERTA[nivel]['cor'],
                'acao_recomendada': NIVEIS_ALERTA[nivel]['acao'],
                'populacao_exposta': mun['pop'],
                'populacao_afetada_estimada': pop_afetada,
                'dano_estimado_reais': int(dano_estimado),
                'evento_projetado': ocorre_enchente
            })
    
    return pd.DataFrame(projecoes)

def sistema_alerta(diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 49: SISTEMA DE ALERTA E PROJEÇÃO 2026-2050")
    print("=" * 60)
    
    todas_projecoes = []
    
    for estado in ['SC', 'PR', 'RS']:
        print(f"\n[{estado}] Gerando projeções 2026-2050...")
        df_proj = projetar_enchentes_2026_2050(estado)
        todas_projecoes.append(df_proj)
        
        # Resumo por município
        resumo = df_proj.groupby('municipio').agg({
            'probabilidade': 'mean',
            'evento_projetado': 'sum',
            'populacao_afetada_estimada': 'sum',
            'dano_estimado_reais': 'sum'
        }).round(2)
        
        print(f"\n  Top 5 municípios mais vulneráveis:")
        top5 = resumo.nlargest(5, 'probabilidade')
        for mun, row in top5.iterrows():
            print(f"    - {mun}: prob. média {row['probabilidade']:.1%}, "
                  f"{int(row['evento_projetado'])} eventos projetados")
    
    # Consolidar
    df_total = pd.concat(todas_projecoes, ignore_index=True)
    
    # Salvar
    df_total.to_csv(os.path.join(diretorio_saida, 'projecao_enchentes_2026_2050.csv'), index=False)
    
    # Resumo anual
    resumo_anual = df_total.groupby(['estado', 'ano']).agg({
        'probabilidade': 'mean',
        'evento_projetado': 'sum',
        'dano_estimado_reais': 'sum'
    }).reset_index()
    resumo_anual.to_csv(os.path.join(diretorio_saida, 'projecao_anual_2026_2050.csv'), index=False)
    
    print(f"\n[SALVO] projecao_enchentes_2026_2050.csv")
    print(f"[SALVO] projecao_anual_2026_2050.csv")
    print(f"\nTotal de projeções: {len(df_total):,}")
    print(f"Municípios analisados: {df_total['municipio'].nunique()}")
    print(f"Período: 2026-2050 (25 anos)")
    
    return {'projecoes': df_total, 'resumo_anual': resumo_anual}

if __name__ == "__main__":
    sistema_alerta()
