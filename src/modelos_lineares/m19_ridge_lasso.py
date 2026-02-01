"""
Módulo 19: Ridge e Lasso
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import os

def ridge_lasso(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 19: RIDGE, LASSO, ELASTIC NET")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    df['dia_ano'] = df['data'].dt.dayofyear
    df['mes'] = df['data'].dt.month
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_est = df[df['estado'] == estado].copy()
        for lag in [1, 3, 7, 14, 30]:
            df_est[f'lag{lag}'] = df_est['vazao_m3s'].shift(lag)
        df_est = df_est.dropna()
        
        X = df_est[['dia_ano', 'mes', 'lag1', 'lag3', 'lag7', 'lag14', 'lag30']]
        y = df_est['vazao_m3s']
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        modelos = {
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5)
        }
        
        print(f"\n[{estado}]")
        for nome, modelo in modelos.items():
            scores = cross_val_score(modelo, X_scaled, y, cv=5, scoring='r2')
            modelo.fit(X_scaled, y)
            
            resultados.append({
                'estado': estado,
                'modelo': nome,
                'r2_cv_mean': scores.mean(),
                'r2_cv_std': scores.std(),
                'n_coefs_nao_zero': np.sum(np.abs(modelo.coef_) > 0.01)
            })
            print(f"  {nome}: R²={scores.mean():.4f}±{scores.std():.4f}")
    
    df_reg = pd.DataFrame(resultados)
    df_reg.to_csv(os.path.join(diretorio_saida, 'ridge_lasso.csv'), index=False)
    
    return {'regularizacao': df_reg}

if __name__ == "__main__":
    ridge_lasso()
