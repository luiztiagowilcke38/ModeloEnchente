"""
Módulo 01: Coleta de Dados Hidrológicos
Modelo de Previsão de Enchentes - Sul do Brasil
Autor: Luiz Tiago Wilcke

Simula dados do HIDROWEB/ANA para estações fluviométricas de SC, PR e RS.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import os

# Configurações de reprodutibilidade
np.random.seed(42)

# Parâmetros hidrológicos típicos por estado (baseados em dados reais)
PARAMETROS_ESTADOS = {
    'SC': {
        'nome': 'Santa Catarina',
        'bacias_principais': ['Itajaí-Açu', 'Tubarão', 'Araranguá', 'Cubatão', 'Itapocu'],
        'vazao_media': 450.0,  # m³/s
        'vazao_maxima_historica': 5800.0,  # Enchente 2008
        'nivel_medio': 280.0,  # cm
        'precipitacao_anual': 1600.0,  # mm
        'area_drenagem_media': 12500.0,  # km²
        'n_estacoes': 45
    },
    'PR': {
        'nome': 'Paraná',
        'bacias_principais': ['Iguaçu', 'Ivaí', 'Tibagi', 'Piquiri', 'Ribeira'],
        'vazao_media': 620.0,
        'vazao_maxima_historica': 4200.0,  # Enchente 2023
        'nivel_medio': 320.0,
        'precipitacao_anual': 1550.0,
        'area_drenagem_media': 18000.0,
        'n_estacoes': 52
    },
    'RS': {
        'nome': 'Rio Grande do Sul',
        'bacias_principais': ['Jacuí', 'Taquari', 'Caí', 'Sinos', 'Gravataí', 'Guaíba'],
        'vazao_media': 850.0,
        'vazao_maxima_historica': 12000.0,  # Enchente 2024
        'nivel_medio': 380.0,
        'precipitacao_anual': 1700.0,
        'area_drenagem_media': 25000.0,
        'n_estacoes': 58
    }
}

# Eventos extremos históricos
EVENTOS_EXTREMOS = {
    'SC': [
        {'ano': 2008, 'mes': 11, 'fator_vazao': 12.0, 'descricao': 'Maior enchente histórica SC'},
        {'ano': 2011, 'mes': 1, 'fator_vazao': 6.5, 'descricao': 'Enchentes litoral norte'},
        {'ano': 2023, 'mes': 11, 'fator_vazao': 5.0, 'descricao': 'Cheias Vale do Itajaí'}
    ],
    'PR': [
        {'ano': 2023, 'mes': 10, 'fator_vazao': 7.0, 'descricao': 'Enchentes 60 cidades'},
        {'ano': 2011, 'mes': 1, 'fator_vazao': 5.5, 'descricao': 'Litoral paranaense'},
        {'ano': 2014, 'mes': 6, 'fator_vazao': 4.0, 'descricao': 'União da Vitória'}
    ],
    'RS': [
        {'ano': 2024, 'mes': 5, 'fator_vazao': 14.0, 'descricao': 'Maior tragédia climática Brasil'},
        {'ano': 2023, 'mes': 9, 'fator_vazao': 6.0, 'descricao': 'Ciclone extratropical'},
        {'ano': 2017, 'mes': 10, 'fator_vazao': 4.5, 'descricao': 'Cheias Taquari'}
    ]
}


def gerar_sazonalidade(dias: int, tipo: str = 'vazao') -> np.ndarray:
    """
    Gera componente sazonal para séries hidrológicas.
    
    Parâmetros:
    -----------
    dias : int
        Número de dias da série
    tipo : str
        'vazao' ou 'precipitacao'
    
    Retorna:
    --------
    np.ndarray
        Fator sazonal multiplicativo
    """
    t = np.arange(dias)
    
    # Sazonalidade anual (maior no inverno/primavera no Sul)
    sazonal_anual = 1 + 0.3 * np.sin(2 * np.pi * (t - 150) / 365.25)
    
    # Sazonalidade semestral (ENSO-like)
    sazonal_semestral = 1 + 0.15 * np.sin(4 * np.pi * t / 365.25)
    
    if tipo == 'precipitacao':
        # Precipitação mais variável
        sazonal_anual = 1 + 0.4 * np.sin(2 * np.pi * (t - 120) / 365.25)
    
    return sazonal_anual * sazonal_semestral


def gerar_tendencia(dias: int, taxa_anual: float = 0.005) -> np.ndarray:
    """
    Gera componente de tendência (mudanças climáticas).
    
    Parâmetros:
    -----------
    dias : int
        Número de dias
    taxa_anual : float
        Taxa de variação anual (0.005 = 0.5% ao ano)
    
    Retorna:
    --------
    np.ndarray
        Fator de tendência multiplicativo
    """
    anos = np.arange(dias) / 365.25
    return 1 + taxa_anual * anos


def gerar_eventos_extremos(datas: pd.DatetimeIndex, estado: str, 
                           vazao_base: np.ndarray) -> np.ndarray:
    """
    Adiciona eventos extremos históricos à série.
    
    Parâmetros:
    -----------
    datas : pd.DatetimeIndex
        Índice de datas
    estado : str
        Sigla do estado (SC, PR, RS)
    vazao_base : np.ndarray
        Série de vazão base
    
    Retorna:
    --------
    np.ndarray
        Série com eventos extremos incorporados
    """
    vazao_modificada = vazao_base.copy()
    eventos = EVENTOS_EXTREMOS.get(estado, [])
    
    for evento in eventos:
        # Encontrar índices do evento (duração típica: 7-15 dias)
        mask = (datas.year == evento['ano']) & (datas.month == evento['mes'])
        indices = np.where(mask)[0]
        
        if len(indices) > 0:
            # Criar hidrograma de cheia sintético
            n_dias_evento = min(15, len(indices))
            centro = len(indices) // 2
            
            for i, idx in enumerate(indices[:n_dias_evento]):
                # Forma do hidrograma (subida rápida, descida lenta)
                if i < centro:
                    fator = 1 + (evento['fator_vazao'] - 1) * (i / centro) ** 0.5
                else:
                    fator = 1 + (evento['fator_vazao'] - 1) * np.exp(-0.3 * (i - centro))
                
                if idx < len(vazao_modificada):
                    vazao_modificada[idx] *= fator
    
    return vazao_modificada


def gerar_serie_vazao(estado: str, data_inicio: str = '2000-01-01',
                      data_fim: str = '2025-12-31') -> pd.DataFrame:
    """
    Gera série temporal de vazão para um estado.
    
    Parâmetros:
    -----------
    estado : str
        Sigla do estado (SC, PR, RS)
    data_inicio : str
        Data inicial no formato 'YYYY-MM-DD'
    data_fim : str
        Data final no formato 'YYYY-MM-DD'
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame com colunas: data, vazao_m3s, nivel_cm, estado, bacia
    """
    params = PARAMETROS_ESTADOS[estado]
    
    # Gerar índice de datas
    datas = pd.date_range(start=data_inicio, end=data_fim, freq='D')
    n_dias = len(datas)
    
    # Componentes da série
    sazonalidade = gerar_sazonalidade(n_dias, 'vazao')
    tendencia = gerar_tendencia(n_dias)
    
    # Ruído autocorrelacionado (AR(1))
    ruido = np.zeros(n_dias)
    ruido[0] = np.random.normal(0, 0.1)
    phi = 0.85  # Coeficiente de autocorrelação
    
    for i in range(1, n_dias):
        ruido[i] = phi * ruido[i-1] + np.random.normal(0, 0.1)
    
    # Componente de ruído lognormal (assimetria positiva típica de vazões)
    ruido_lognormal = np.exp(ruido)
    
    # Combinar componentes
    vazao_base = params['vazao_media'] * sazonalidade * tendencia * ruido_lognormal
    
    # Adicionar eventos extremos históricos
    vazao_final = gerar_eventos_extremos(datas, estado, vazao_base)
    
    # Garantir valores positivos
    vazao_final = np.maximum(vazao_final, params['vazao_media'] * 0.05)
    
    # Gerar nível correspondente (relação não-linear típica)
    # h = a * Q^b (curva-chave simplificada)
    a = params['nivel_medio'] / (params['vazao_media'] ** 0.6)
    nivel = a * np.power(vazao_final, 0.6)
    
    # Adicionar pequena variabilidade ao nível
    nivel *= (1 + np.random.normal(0, 0.02, n_dias))
    
    # Selecionar bacia aleatoriamente para cada registro
    bacias = params['bacias_principais']
    bacia_idx = np.random.randint(0, len(bacias), n_dias)
    bacias_serie = [bacias[i] for i in bacia_idx]
    
    # Criar DataFrame
    df = pd.DataFrame({
        'data': datas,
        'vazao_m3s': np.round(vazao_final, 2),
        'nivel_cm': np.round(nivel, 1),
        'estado': estado,
        'nome_estado': params['nome'],
        'bacia': bacias_serie
    })
    
    return df


def gerar_estacoes_fluviometricas(estado: str) -> pd.DataFrame:
    """
    Gera metadados de estações fluviométricas simuladas.
    
    Parâmetros:
    -----------
    estado : str
        Sigla do estado (SC, PR, RS)
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame com informações das estações
    """
    params = PARAMETROS_ESTADOS[estado]
    n_estacoes = params['n_estacoes']
    
    # Coordenadas aproximadas por estado
    coords = {
        'SC': {'lat_min': -29.3, 'lat_max': -26.0, 'lon_min': -53.8, 'lon_max': -48.5},
        'PR': {'lat_min': -26.7, 'lat_max': -22.5, 'lon_min': -54.6, 'lon_max': -48.0},
        'RS': {'lat_min': -33.7, 'lat_max': -27.0, 'lon_min': -57.6, 'lon_max': -49.7}
    }
    
    c = coords[estado]
    
    estacoes = []
    for i in range(n_estacoes):
        bacia = np.random.choice(params['bacias_principais'])
        
        estacao = {
            'codigo': f'{estado}{str(i+1).zfill(4)}',
            'nome': f'Estação {bacia} {i+1}',
            'estado': estado,
            'bacia': bacia,
            'latitude': round(np.random.uniform(c['lat_min'], c['lat_max']), 4),
            'longitude': round(np.random.uniform(c['lon_min'], c['lon_max']), 4),
            'altitude_m': round(np.random.uniform(10, 800), 1),
            'area_drenagem_km2': round(np.random.lognormal(
                np.log(params['area_drenagem_media']), 0.8), 1),
            'ano_inicio': np.random.randint(1970, 2010),
            'tipo': np.random.choice(['Fluviométrica', 'Fluviométrica com TM']),
            'operadora': 'ANA/HIDROWEB'
        }
        estacoes.append(estacao)
    
    return pd.DataFrame(estacoes)


def coletar_dados_hidrologicos(diretorio_saida: str = 'dados/brutos') -> Dict[str, pd.DataFrame]:
    """
    Função principal: coleta (simula) dados hidrológicos para todos os estados.
    
    Parâmetros:
    -----------
    diretorio_saida : str
        Diretório para salvar os dados
    
    Retorna:
    --------
    Dict[str, pd.DataFrame]
        Dicionário com DataFrames de vazões e estações por estado
    """
    os.makedirs(diretorio_saida, exist_ok=True)
    
    resultados = {}
    todos_vazoes = []
    todas_estacoes = []
    
    print("=" * 60)
    print("MÓDULO 01: COLETA DE DADOS HIDROLÓGICOS")
    print("Simulação baseada em padrões reais HIDROWEB/ANA")
    print("=" * 60)
    
    for estado in ['SC', 'PR', 'RS']:
        params = PARAMETROS_ESTADOS[estado]
        print(f"\n[{estado}] {params['nome']}")
        print(f"  - Bacias: {', '.join(params['bacias_principais'])}")
        print(f"  - Estações: {params['n_estacoes']}")
        
        # Gerar séries de vazão
        df_vazao = gerar_serie_vazao(estado)
        todos_vazoes.append(df_vazao)
        
        # Gerar metadados de estações
        df_estacoes = gerar_estacoes_fluviometricas(estado)
        todas_estacoes.append(df_estacoes)
        
        print(f"  - Registros de vazão: {len(df_vazao):,}")
        print(f"  - Período: {df_vazao['data'].min().strftime('%Y-%m-%d')} a "
              f"{df_vazao['data'].max().strftime('%Y-%m-%d')}")
        print(f"  - Vazão média: {df_vazao['vazao_m3s'].mean():.1f} m³/s")
        print(f"  - Vazão máxima: {df_vazao['vazao_m3s'].max():.1f} m³/s")
    
    # Consolidar dados
    df_vazoes_total = pd.concat(todos_vazoes, ignore_index=True)
    df_estacoes_total = pd.concat(todas_estacoes, ignore_index=True)
    
    # Salvar arquivos
    arquivo_vazoes = os.path.join(diretorio_saida, 'vazoes_historicas.csv')
    arquivo_estacoes = os.path.join(diretorio_saida, 'estacoes_fluviometricas.csv')
    
    df_vazoes_total.to_csv(arquivo_vazoes, index=False)
    df_estacoes_total.to_csv(arquivo_estacoes, index=False)
    
    print(f"\n[SALVO] {arquivo_vazoes}")
    print(f"[SALVO] {arquivo_estacoes}")
    print(f"\nTotal de registros de vazão: {len(df_vazoes_total):,}")
    print(f"Total de estações: {len(df_estacoes_total)}")
    
    resultados['vazoes'] = df_vazoes_total
    resultados['estacoes'] = df_estacoes_total
    
    return resultados


if __name__ == "__main__":
    dados = coletar_dados_hidrologicos()
