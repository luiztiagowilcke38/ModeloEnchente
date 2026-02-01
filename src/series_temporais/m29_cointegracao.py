"""
Módulo 29: Cointegração
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

def teste_adf_simples(serie: np.ndarray) -> dict:
    """Teste ADF simplificado para estacionariedade"""
    n = len(serie)
    diff = np.diff(serie)
    lag = serie[:-1]
    
    # Regressão: Δy = α + βy_{t-1} + ε
    X = np.column_stack([np.ones(n-1), lag])
    coef = np.linalg.lstsq(X, diff, rcond=None)[0]
    
    # Estatística t para β
    residuos = diff - X @ coef
    var_res = np.var(residuos)
    se_beta = np.sqrt(var_res / np.var(lag) / (n-2))
    t_stat = coef[1] / se_beta
    
    return {'t_statistic': t_stat, 'estacionaria': t_stat < -2.86}

def teste_johansen_simples(Y: np.ndarray) -> dict:
    """Teste de cointegração simplificado"""
    n, k = Y.shape
    
    # Diferenças
    dY = np.diff(Y, axis=0)
    
    # Regressão residual
    residuos = []
    for i in range(k):
        X = np.column_stack([Y[:-1, j] for j in range(k) if j != i])
        y = Y[:-1, i]
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        res = y - X @ beta
        residuos.append(res)
    
    # Correlação entre resíduos como proxy
    cor = np.corrcoef(residuos)[0, 1] if k == 2 else 0
    
    return {'correlacao_residuos': abs(cor), 'cointegradas': abs(cor) > 0.5}

def cointegracao(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 29: COINTEGRAÇÃO")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df_prec = pd.read_csv(os.path.join(diretorio_entrada, 'precipitacao_diaria.csv'))
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        vazao = df[df['estado'] == estado]['vazao_m3s'].values[:1000]
        precip = df_prec[df_prec['estado'] == estado]['precipitacao_mm'].values[:1000]
        
        n = min(len(vazao), len(precip))
        Y = np.column_stack([vazao[:n], precip[:n]])
        
        adf_vazao = teste_adf_simples(vazao[:n])
        johansen = teste_johansen_simples(Y)
        
        resultados.append({
            'estado': estado,
            'vazao_estacionaria': adf_vazao['estacionaria'],
            'adf_t': adf_vazao['t_statistic'],
            'cointegradas': johansen['cointegradas'],
            'cor_residuos': johansen['correlacao_residuos']
        })
        print(f"[{estado}] ADF: t={adf_vazao['t_statistic']:.2f}, "
              f"Coint.: {johansen['cointegradas']}")
    
    df_coint = pd.DataFrame(resultados)
    df_coint.to_csv(os.path.join(diretorio_saida, 'cointegracao.csv'), index=False)
    
    return {'cointegracao': df_coint}

if __name__ == "__main__":
    cointegracao()
