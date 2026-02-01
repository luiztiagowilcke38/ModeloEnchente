"""
Módulo 17: Regressão Linear Múltipla
Autor: Luiz Tiago Wilcke
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import os

def regressao_multipla(diretorio_entrada: str = 'dados/brutos', diretorio_saida: str = 'modelos'):
    os.makedirs(diretorio_saida, exist_ok=True)
    print("=" * 60)
    print("MÓDULO 17: REGRESSÃO LINEAR MÚLTIPLA")
    print("=" * 60)
    
    df = pd.read_csv(os.path.join(diretorio_entrada, 'vazoes_historicas.csv'))
    df['data'] = pd.to_datetime(df['data'])
    df['dia_ano'] = df['data'].dt.dayofyear
    df['mes'] = df['data'].dt.month
    df['ano'] = df['data'].dt.year
    
    resultados = []
    for estado in ['SC', 'PR', 'RS']:
        df_est = df[df['estado'] == estado].copy()
        df_est['vazao_lag1'] = df_est['vazao_m3s'].shift(1)
        df_est['vazao_lag7'] = df_est['vazao_m3s'].shift(7)
        df_est = df_est.dropna()
        
        X = df_est[['dia_ano', 'mes', 'vazao_lag1', 'vazao_lag7']]
        y = df_est['vazao_m3s']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        modelo = LinearRegression()
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        resultados.append({
            'estado': estado,
            'r2': r2,
            'rmse': rmse,
            'coeficientes': dict(zip(X.columns, modelo.coef_)),
            'intercepto': modelo.intercept_
        })
        print(f"[{estado}] R²: {r2:.4f}, RMSE: {rmse:.2f}")
    
    df_res = pd.DataFrame(resultados)
    df_res.to_csv(os.path.join(diretorio_saida, 'regressao_multipla.csv'), index=False)
    
    return {'modelos': resultados}

if __name__ == "__main__":
    regressao_multipla()
