"""
Módulo 02: Dados Pluviométricos
Modelo de Previsão de Enchentes - Sul do Brasil
Autor: Luiz Tiago Wilcke

Gera e processa dados de precipitação diária para SC, PR e RS.
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Tuple
import os

np.random.seed(43)

# Parâmetros climatológicos por estado
CLIMA_ESTADOS = {
    'SC': {
        'precipitacao_anual_mm': 1600,
        'dias_chuva_ano': 130,
        'intensidade_media_mm_h': 8.5,
        'mes_mais_chuvoso': 1,  # Janeiro
        'mes_menos_chuvoso': 8,  # Agosto
        'cv_interanual': 0.20  # Coeficiente de variação
    },
    'PR': {
        'precipitacao_anual_mm': 1550,
        'dias_chuva_ano': 125,
        'intensidade_media_mm_h': 9.0,
        'mes_mais_chuvoso': 1,
        'mes_menos_chuvoso': 7,
        'cv_interanual': 0.22
    },
    'RS': {
        'precipitacao_anual_mm': 1700,
        'dias_chuva_ano': 140,
        'intensidade_media_mm_h': 7.5,
        'mes_mais_chuvoso': 9,  # Setembro
        'mes_menos_chuvoso': 3,  # Março
        'cv_interanual': 0.25
    }
}

# Distribuição mensal típica (fração da precipitação anual)
DISTRIBUICAO_MENSAL = {
    'SC': [0.12, 0.11, 0.10, 0.07, 0.06, 0.05, 0.06, 0.07, 0.09, 0.10, 0.08, 0.09],
    'PR': [0.13, 0.12, 0.10, 0.07, 0.08, 0.06, 0.05, 0.05, 0.08, 0.10, 0.08, 0.08],
    'RS': [0.08, 0.08, 0.07, 0.08, 0.08, 0.09, 0.10, 0.09, 0.10, 0.09, 0.07, 0.07]
}


def gerar_precipitacao_diaria(estado: str, ano: int) -> np.ndarray:
    """
    Gera série diária de precipitação usando distribuição gama.
    
    Parâmetros:
    -----------
    estado : str
        Sigla do estado
    ano : int
        Ano para geração
    
    Retorna:
    --------
    np.ndarray
        Precipitação diária em mm
    """
    params = CLIMA_ESTADOS[estado]
    dist_mensal = DISTRIBUICAO_MENSAL[estado]
    
    # Verificar se é ano bissexto
    n_dias = 366 if (ano % 4 == 0 and (ano % 100 != 0 or ano % 400 == 0)) else 365
    
    precipitacao = np.zeros(n_dias)
    
    # Variação interanual (anos mais ou menos chuvosos)
    fator_anual = np.random.normal(1.0, params['cv_interanual'])
    fator_anual = max(0.5, min(1.5, fator_anual))
    
    dia_atual = 0
    for mes in range(12):
        # Número de dias no mês
        if mes in [0, 2, 4, 6, 7, 9, 11]:
            dias_mes = 31
        elif mes in [3, 5, 8, 10]:
            dias_mes = 30
        else:
            dias_mes = 29 if n_dias == 366 else 28
        
        # Precipitação esperada no mês
        precip_mes = params['precipitacao_anual_mm'] * dist_mensal[mes] * fator_anual
        
        # Probabilidade de chuva por dia
        prob_chuva = params['dias_chuva_ano'] / 365 * (dist_mensal[mes] * 12)
        prob_chuva = min(0.8, max(0.1, prob_chuva))
        
        # Gerar dias com chuva
        dias_chuva = np.random.binomial(1, prob_chuva, dias_mes)
        n_dias_chuva = max(1, dias_chuva.sum())
        
        # Distribuir precipitação nos dias de chuva (distribuição gama)
        if n_dias_chuva > 0:
            # Parâmetros da distribuição gama
            media_dia = precip_mes / n_dias_chuva
            shape = 0.8  # Assimetria típica
            scale = media_dia / shape
            
            valores_chuva = np.random.gamma(shape, scale, n_dias_chuva)
            
            # Atribuir aos dias de chuva
            idx_chuva = 0
            for i in range(dias_mes):
                if dias_chuva[i] == 1 and idx_chuva < len(valores_chuva):
                    precipitacao[dia_atual + i] = valores_chuva[idx_chuva]
                    idx_chuva += 1
        
        dia_atual += dias_mes
    
    return precipitacao[:n_dias]


def calcular_intensidade(precipitacao_diaria: np.ndarray, 
                         duracao_horas: float = 24) -> np.ndarray:
    """
    Calcula intensidade de precipitação.
    
    Parâmetros:
    -----------
    precipitacao_diaria : np.ndarray
        Precipitação em mm/dia
    duracao_horas : float
        Duração para cálculo da intensidade
    
    Retorna:
    --------
    np.ndarray
        Intensidade em mm/h
    """
    return precipitacao_diaria / duracao_horas


def calcular_acumulado_antecedente(precipitacao: np.ndarray, 
                                    janela_dias: int = 5) -> np.ndarray:
    """
    Calcula precipitação acumulada antecedente (API).
    
    Parâmetros:
    -----------
    precipitacao : np.ndarray
        Série de precipitação diária
    janela_dias : int
        Janela de dias para acumulação
    
    Retorna:
    --------
    np.ndarray
        Precipitação acumulada antecedente
    """
    n = len(precipitacao)
    api = np.zeros(n)
    
    # Fator de decaimento (típico: 0.85-0.95)
    k = 0.9
    
    for i in range(n):
        for j in range(min(i, janela_dias)):
            api[i] += precipitacao[i - j - 1] * (k ** (j + 1))
    
    return api


def gerar_serie_pluviometrica(estado: str, data_inicio: str = '2000-01-01',
                               data_fim: str = '2025-12-31') -> pd.DataFrame:
    """
    Gera série temporal completa de precipitação.
    
    Parâmetros:
    -----------
    estado : str
        Sigla do estado (SC, PR, RS)
    data_inicio : str
        Data inicial
    data_fim : str
        Data final
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame com dados pluviométricos diários
    """
    datas = pd.date_range(start=data_inicio, end=data_fim, freq='D')
    anos = datas.year.unique()
    
    # Gerar precipitação por ano
    precipitacao_total = []
    for ano in anos:
        precip_ano = gerar_precipitacao_diaria(estado, ano)
        precipitacao_total.extend(precip_ano)
    
    # Ajustar tamanho
    precipitacao = np.array(precipitacao_total[:len(datas)])
    
    # Calcular métricas derivadas
    intensidade = calcular_intensidade(precipitacao)
    api_5dias = calcular_acumulado_antecedente(precipitacao, 5)
    api_10dias = calcular_acumulado_antecedente(precipitacao, 10)
    
    # Acumulado móvel 30 dias
    acum_30d = pd.Series(precipitacao).rolling(window=30, min_periods=1).sum().values
    
    df = pd.DataFrame({
        'data': datas,
        'precipitacao_mm': np.round(precipitacao, 1),
        'intensidade_mm_h': np.round(intensidade, 2),
        'api_5dias_mm': np.round(api_5dias, 1),
        'api_10dias_mm': np.round(api_10dias, 1),
        'acumulado_30d_mm': np.round(acum_30d, 1),
        'dia_chuva': (precipitacao > 0.1).astype(int),
        'estado': estado
    })
    
    return df


def coletar_dados_pluviometricos(diretorio_saida: str = 'dados/brutos') -> Dict[str, pd.DataFrame]:
    """
    Função principal: coleta dados pluviométricos para todos os estados.
    
    Parâmetros:
    -----------
    diretorio_saida : str
        Diretório para salvar os dados
    
    Retorna:
    --------
    Dict[str, pd.DataFrame]
        Dicionário com DataFrames de precipitação
    """
    os.makedirs(diretorio_saida, exist_ok=True)
    
    print("=" * 60)
    print("MÓDULO 02: DADOS PLUVIOMÉTRICOS")
    print("Geração de séries diárias de precipitação")
    print("=" * 60)
    
    todos_dados = []
    
    for estado in ['SC', 'PR', 'RS']:
        params = CLIMA_ESTADOS[estado]
        print(f"\n[{estado}] Gerando dados pluviométricos...")
        print(f"  - Precipitação anual média: {params['precipitacao_anual_mm']} mm")
        print(f"  - Dias de chuva por ano: {params['dias_chuva_ano']}")
        
        df = gerar_serie_pluviometrica(estado)
        todos_dados.append(df)
        
        # Estatísticas
        precip_anual = df.groupby(df['data'].dt.year)['precipitacao_mm'].sum()
        print(f"  - Registros gerados: {len(df):,}")
        print(f"  - Precipitação anual média gerada: {precip_anual.mean():.0f} mm")
        print(f"  - Máximo diário: {df['precipitacao_mm'].max():.1f} mm")
    
    # Consolidar
    df_total = pd.concat(todos_dados, ignore_index=True)
    
    # Salvar
    arquivo = os.path.join(diretorio_saida, 'precipitacao_diaria.csv')
    df_total.to_csv(arquivo, index=False)
    
    print(f"\n[SALVO] {arquivo}")
    print(f"Total de registros: {len(df_total):,}")
    
    return {'precipitacao': df_total}


if __name__ == "__main__":
    dados = coletar_dados_pluviometricos()
