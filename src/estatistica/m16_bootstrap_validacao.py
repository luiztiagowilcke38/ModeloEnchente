"""
Módulo 16: Bootstrap e Validação Cruzada
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from scipy import stats
import os

np.random.seed(160)

def bootstrap_ic(dados: np.ndarray, estatistica, n_boot: int = 1000, nivel: float = 0.95) -> dict:
    """Bootstrap não-paramétrico para intervalo de confiança"""
    estimativas = []
    n = len(dados)
    
    for _ in range(n_boot):
        amostra = np.random.choice(dados, size=n, replace=True)
        estimativas.append(estatistica(amostra))
    
    estimativas = np.array(estimativas)
    alpha = 1 - nivel
    
    return {
        'estimativa_pontual': estatistica(dados),
        'ic_inferior': np.percentile(estimativas, alpha/2 * 100),
        'ic_superior': np.percentile(estimativas, (1 - alpha/2) * 100),
        'erro_padrao_boot': np.std(estimativas)
    }

def kfold_validacao(dados: np.ndarray, k: int = 5) -> dict:
    """K-fold cross-validation"""
    n = len(dados)
    indices = np.arange(n)
    np.random.shuffle(indices)
    folds = np.array_split(indices, k)
    
    erros = []
    for i in range(k):
        idx_teste = folds[i]
        idx_treino = np.concatenate([folds[j] for j in range(k) if j != i])
        
        media_treino = dados[idx_treino].mean()
        erro_fold = np.mean((dados[idx_teste] - media_treino)**2)
        erros.append(erro_fold)
    
    return {'rmse_medio': np.sqrt(np.mean(erros)), 'rmse_std': np.sqrt(np.std(erros))}

def leave_one_out(dados: np.ndarray) -> dict:
    """Leave-one-out cross-validation"""
    n = len(dados)
    erros = []
    
    for i in range(n):
        treino = np.delete(dados, i)
        teste = dados[i]
        erro = (teste - treino.mean())**2
        erros.append(erro)
    
    return {'rmse_loo': np.sqrt(np.mean(erros))}

def bootstrap_validacao(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'resultados'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 16: BOOTSTRAP E VALIDAÇÃO")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    maximos = df.groupby([df['data'].dt.year, 'estado'])['vazao_m3s'].max().reset_index()
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        dados = maximos[maximos['estado'] == estado]['vazao_m3s'].values
        
        print(f"\n[{estado}]")
        
        # Bootstrap para média
        boot_media = bootstrap_ic(dados, np.mean)
        print(f"  Bootstrap média: {boot_media['estimativa_pontual']:.1f} "
              f"IC95%: [{boot_media['ic_inferior']:.1f}, {boot_media['ic_superior']:.1f}]")
        
        # K-fold
        kf = kfold_validacao(dados)
        print(f"  5-Fold CV RMSE: {kf['rmse_medio']:.1f} ± {kf['rmse_std']:.1f}")
        
        # LOO
        loo = leave_one_out(dados)
        print(f"  Leave-One-Out RMSE: {loo['rmse_loo']:.1f}")
        
        resultados.append({
            'estado': estado,
            **boot_media,
            **kf,
            **loo
        })
    
    df_val = pd.DataFrame(resultados)
    df_val.to_csv(os.path.join(diretorio_saida, 'bootstrap_validacao.csv'), index=False)
    
    return {'validacao': df_val}

if __name__ == "__main__":
    bootstrap_validacao()
